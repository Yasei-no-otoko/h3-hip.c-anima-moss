#include "native_pipeline.h"
#include "native_weights.h"
#include <ATen/ATen.h>
#include <simdjson.h>
#include <array>
#include <cmath>
#include <limits>

namespace native {
namespace {
using at::Tensor;
using Pair = std::array<Tensor, 2>;
using std::string;
using std::vector;

class Parameters {
    const Weights& weights;
    const at::ScalarType model_dtype;
    const at::ScalarType compute_dtype;
    Tensor h256;

    Tensor model_param(const Tensor& w) const
    {
        TORCH_CHECK(w.is_floating_point(), "Expected a floating-point encoder parameter");
        return w.to(at::kCUDA).to(model_dtype);
    }

    Tensor rotation(const string& name)
    {
        Tensor config = weights.get(name + ".comfy_quant").contiguous();
        TORCH_CHECK(config.scalar_type() == at::kByte, "Invalid quantization metadata: ", name);
        simdjson::dom::parser parser;
        auto obj = parser.parse(string(reinterpret_cast<const char*>(config.const_data_ptr<uint8_t>()),
                                       config.numel())).get_object().value();
        TORCH_CHECK(obj["format"].get_string().value() == "int8_tensorwise" && obj["convrot"].get_bool().value()
                    && obj["convrot_groupsize"].get_int64().value() == 256, "Unsupported encoder quantization: ", name);
        if (!h256.defined()) {
            auto h4 = at::tensor({1.f, 1.f, 1.f, -1.f, 1.f, 1.f, -1.f, 1.f,
                                  1.f, -1.f, 1.f, 1.f, -1.f, 1.f, 1.f, 1.f}).reshape({4, 4}).to(at::kCUDA);
            auto h16 = at::kron(h4, h4);
            h256 = at::kron(h16, h16) / 16;
        }
        return h256;
    }

    Tensor rotate(const Tensor& x, const string& name)
    {
        TORCH_CHECK(x.size(-1) % 256 == 0, "Invalid ConvRot row width: ", name);
        return at::mm(x.reshape({-1, 256}), rotation(name)).reshape(x.sizes());
    }

    Tensor scale(const string& name, const Tensor& weight)
    {
        auto s = weights.get(name + ".weight_scale");
        TORCH_CHECK(s.is_floating_point() && s.dim() == 2 && s.size(0) == weight.size(0) && s.size(1) == 1,
                    "Expected a scale per ConvRot row: ", name);
        return s;
    }

public:
    Parameters(const Weights& weights, at::ScalarType dtype, at::ScalarType compute = at::kFloat)
        : weights(weights), model_dtype(dtype), compute_dtype(compute) {}
    Tensor param(const string& key) const { return model_param(weights.get(key)).to(compute_dtype); }

    Tensor embedding(const vector<int>& ids, const string& name)
    {
        auto w = weights.get(name + ".weight");
        auto index = at::tensor(vector<int64_t>(ids.begin(), ids.end()), at::kLong);
        auto rows = w.index_select(0, index);
        if (w.scalar_type() != at::kChar)
            return model_param(rows).to(compute_dtype);
        auto row_scale = scale(name, w).index_select(0, index).to(at::kCUDA, at::kFloat);
        // The embedding lookup returns the model dtype before the CLIP wrapper promotes to FP32.
        return rotate(rows.to(at::kCUDA).to(at::kFloat) * row_scale, name).to(model_dtype).to(compute_dtype);
    }

    Pair linear(const Pair& xs, const string& name, bool bias=false)
    {
        auto w = weights.get(name + ".weight");
        std::optional<Tensor> b = bias ? std::optional<Tensor>(param(name + ".bias")) : std::nullopt;
        if (w.scalar_type() == at::kChar) {
            // Stream each quantized weight matrix once across positive and negative prompts.
            auto wf = w.to(at::kCUDA).to(at::kFloat);
            auto sc = scale(name, w).to(at::kCUDA, at::kFloat).view({-1});
            Pair out;
            for (int j = 0; j < 2; ++j) {
                auto y = at::linear(rotate(xs[j].to(at::kFloat), name), wf).mul_(sc).to(compute_dtype);
                if (b) y.add_(*b);
                out[j] = y;
            }
            return out;
        }
        auto wf = model_param(w).to(compute_dtype);
        return {at::linear(xs[0], wf, b), at::linear(xs[1], wf, b)};
    }

    Pair norm(const Pair& xs, const string& name, bool offset=false) const
    {
        auto w = model_param(weights.get(name + ".weight"));
        // Qwen3.5's (1 + weight) is formed in model precision.
        if (offset) w = w + 1;
        auto wf = w.to(compute_dtype);
        return {at::rms_norm(xs[0], {xs[0].size(-1)}, wf, 1e-6),
                at::rms_norm(xs[1], {xs[1].size(-1)}, wf, 1e-6)};
    }
};

struct Rope {
    Tensor cos, sin;
    Rope(const Tensor& x, int dim, double theta)
    {
        auto fopt = x.options().dtype(at::kFloat);
        auto inv = at::pow(theta, at::arange(0, dim, 2, fopt) / dim).reciprocal();
        auto angle = at::outer(at::arange(x.size(0), fopt), inv).unsqueeze(0).unsqueeze(0);
        cos = angle.cos().to(x.scalar_type());
        sin = angle.sin().to(x.scalar_type());
    }

    Tensor operator()(const Tensor& x) const
    {
        const auto half = cos.size(-1);
        auto a = x.narrow(-1, 0, half), b = x.narrow(-1, half, half);
        auto rotated = at::cat({a * cos - b * sin, b * cos + a * sin}, -1);
        if (x.size(-1) == 2 * half) return rotated;
        return at::cat({rotated, x.slice(-1, 2 * half)}, -1);
    }
};

Tensor causal_mask(const Tensor& x, const vector<int>& ids, int pad)
{
    const auto min = std::numeric_limits<float>::lowest() / 4;
    vector<float> bias;
    bool leading = true, ended = false;
    for (int id : ids) {
        if (id != pad) leading = false;
        else if (!leading) ended = true;
        bias.push_back(leading || ended ? min : 0.f);
    }
    return at::full({x.size(0), x.size(0)}, min, x.options()).triu_(1) + at::tensor(bias).to(x.device());
}

Tensor attend(const Tensor& q, const Tensor& k, const Tensor& v, const std::optional<Tensor>& mask={})
{
    auto y = at::scaled_dot_product_attention(q, k, v, mask, 0., false, std::nullopt, q.size(1) != k.size(1));
    return y.transpose(1, 2).reshape({q.size(2), -1});
}

Tensor heads(const Tensor& x, int dim)
{
    return x.reshape({1, x.size(0), -1, dim}).transpose(1, 2);
}

Pair qwen_attention(Parameters& p, const Pair& xs, const string& a, const std::array<Rope, 2>& rope,
                    const Pair& mask, bool moss)
{
    int d = moss ? 256 : 128;
    auto q_lin = p.linear(xs, a + ".q_proj");
    auto k_lin = p.linear(xs, a + ".k_proj");
    auto v_lin = p.linear(xs, a + ".v_proj");
    Pair qh, kh, vh, gate;
    for (int j = 0; j < 2; ++j) {
        Tensor q = q_lin[j];
        if (moss) {
            auto qg = q.reshape({xs[j].size(0), 16, 2 * d});
            gate[j] = qg.narrow(-1, d, d).reshape({xs[j].size(0), -1});
            q = qg.narrow(-1, 0, d);
        }
        qh[j] = heads(q, d);
        kh[j] = heads(k_lin[j], d);
        vh[j] = heads(v_lin[j], d);
    }
    auto qn = p.norm(qh, a + ".q_norm", moss);
    auto kn = p.norm(kh, a + ".k_norm", moss);
    Pair ys;
    for (int j = 0; j < 2; ++j) {
        auto y = attend(rope[j](qn[j]), rope[j](kn[j]), vh[j], mask[j]);
        if (moss) y = y * gate[j].sigmoid();
        ys[j] = y;
    }
    return p.linear(ys, a + ".o_proj");
}

Tensor unit_heads(const Tensor& x)
{
    auto u = x.reshape({x.size(0), 16, 128});
    return (u / at::linalg_vector_norm(u, 2, {-1}, true).clamp_min(1e-12)).repeat_interleave(2, 1);
}

Pair delta_net(Parameters& p, const Pair& xs, const string& a)
{
    auto projs = p.linear(xs, a + ".in_proj_qkv");
    auto betas = p.linear(xs, a + ".in_proj_b");
    auto as = p.linear(xs, a + ".in_proj_a");
    auto zs = p.linear(xs, a + ".in_proj_z");
    auto kernel = p.param(a + ".conv1d.weight");
    auto a_exp = -p.param(a + ".A_log").exp();
    auto dt_bias = p.param(a + ".dt_bias");
    Pair raw_out;
    for (int j = 0; j < 2; ++j) {
        const int64_t n = xs[j].size(0);
        auto convolved = at::conv1d(projs[j].t().unsqueeze(0), kernel, {}, {1}, {kernel.size(2) - 1}, {1}, projs[j].size(1));
        auto qkv = at::silu(convolved.squeeze(0).narrow(1, 0, n).t()).split_with_sizes({2048, 2048, 4096}, -1);
        auto q = unit_heads(qkv[0]) * (1.0 / std::sqrt(128.0));
        auto k = unit_heads(qkv[1]);
        auto v = qkv[2].reshape({n, 32, 128});
        auto beta = betas[j].sigmoid().unsqueeze(-1);
        auto decay = (a_exp * at::softplus(as[j] + dt_bias)).exp().reshape({n, 32, 1, 1});

        // Per value head S is [key_dim,value_dim]. Apply the forget gate first,
        // then correct the prediction S^T k toward v; read from the updated state.
        auto state = at::zeros({32, 128, 128}, xs[j].options());
        auto out = at::empty_like(v);
        for (int64_t t = 0; t < n; ++t) {
            state.mul_(decay[t]);
            auto kt = k[t].unsqueeze(1);
            auto update = (v[t] - at::bmm(kt, state).squeeze(1)) * beta[t];
            state.baddbmm_(kt.transpose(1, 2), update.unsqueeze(1));
            out[t].copy_(at::bmm(q[t].unsqueeze(1), state).squeeze(1));
        }
        raw_out[j] = out;
    }
    auto normed = p.norm(raw_out, a + ".norm");
    Pair gated;
    for (int j = 0; j < 2; ++j)
        gated[j] = normed[j].reshape({xs[j].size(0), 4096}) * at::silu(zs[j]);
    return p.linear(gated, a + ".out_proj");
}

Pair qwen(const string& path, const vector<int> (&ids)[2], bool moss)
{
    Weights w(path);
    string root = "model.";
    if (moss && w.has("model.language_model.norm.weight")) root = "model.language_model.";
    else if (moss && w.has("language_model.norm.weight")) root = "language_model.";
    Parameters p(w, w.get(root + "norm.weight").scalar_type());
    Pair xs = {p.embedding(ids[0], root + "embed_tokens"), p.embedding(ids[1], root + "embed_tokens")};
    TORCH_CHECK(xs[0].size(1) == (moss ? 4096 : 1024) && xs[1].size(1) == xs[0].size(1),
                "Wrong text encoder hidden size: ", path);
    Pair mask = {causal_mask(xs[0], ids[0], moss ? 248044 : 151643),
                 causal_mask(xs[1], ids[1], moss ? 248044 : 151643)};
    std::array<Rope, 2> rope = {Rope(xs[0], moss ? 64 : 128, moss ? 1e7 : 1e6),
                                Rope(xs[1], moss ? 64 : 128, moss ? 1e7 : 1e6)};
    const int layers = moss ? 32 : 28;
    for (int i = 0; i < layers; ++i) {
        auto b = root + "layers." + std::to_string(i) + ".";
        auto h = p.norm(xs, b + "input_layernorm", moss);
        auto att = (moss && (i + 1) % 4 != 0) ? delta_net(p, h, b + "linear_attn")
                                             : qwen_attention(p, h, b + "self_attn", rope, mask, moss);
        for (int j = 0; j < 2; ++j) xs[j] = xs[j] + att[j];
        h = p.norm(xs, b + "post_attention_layernorm", moss);
        auto gate = p.linear(h, b + "mlp.gate_proj");
        auto up = p.linear(h, b + "mlp.up_proj");
        Pair mlp = {at::silu(gate[0]) * up[0], at::silu(gate[1]) * up[1]};
        auto down = p.linear(mlp, b + "mlp.down_proj");
        for (int j = 0; j < 2; ++j) xs[j] = xs[j] + down[j];
    }
    TORCH_CHECK(!w.has(root + "layers." + std::to_string(layers) + ".input_layernorm.weight"), "Unexpected extra encoder layer");
    return p.norm(xs, root + "norm", moss);
}

Pair adapter_attention(Parameters& p, const string& a, const Pair& xs, const Pair& context,
                       const std::array<Rope, 2>& qrope, const std::array<Rope, 2>& krope)
{
    auto q_lin = p.linear(xs, a + ".q_proj");
    auto k_lin = p.linear(context, a + ".k_proj");
    auto v_lin = p.linear(context, a + ".v_proj");
    auto qn = p.norm({heads(q_lin[0], 64), heads(q_lin[1], 64)}, a + ".q_norm");
    auto kn = p.norm({heads(k_lin[0], 64), heads(k_lin[1], 64)}, a + ".k_norm");
    Pair ys = {attend(qrope[0](qn[0]), krope[0](kn[0]), heads(v_lin[0], 64)),
               attend(qrope[1](qn[1]), krope[1](kn[1]), heads(v_lin[1], 64))};
    return p.linear(ys, a + ".o_proj");
}

Pair anima_adapter(const string& path, Pair context, const vector<int> (&t5_ids)[2], bool auto_dtype)
{
    Weights w(path);
    const auto dtype = auto_dtype ? at::kBFloat16 : at::kFloat;
    if (auto_dtype)
        for (int j = 0; j < 2; ++j) context[j] = context[j].to(dtype);
    Parameters p(w, dtype, dtype);
    string root = w.has("net.llm_adapter.embed.weight") ? "net.llm_adapter." : "llm_adapter.";
    Pair xs = {p.embedding(t5_ids[0], root + "embed"), p.embedding(t5_ids[1], root + "embed")};
    std::array<Rope, 2> target_rope = {Rope(xs[0], 64, 1e4), Rope(xs[1], 64, 1e4)};
    std::array<Rope, 2> source_rope = {Rope(context[0], 64, 1e4), Rope(context[1], 64, 1e4)};
    for (int i = 0; i < 6; ++i) {
        auto b = root + "blocks." + std::to_string(i) + ".";
        auto h = p.norm(xs, b + "norm_self_attn");
        auto sa = adapter_attention(p, b + "self_attn", h, h, target_rope, target_rope);
        for (int j = 0; j < 2; ++j) xs[j] = xs[j] + sa[j];
        h = p.norm(xs, b + "norm_cross_attn");
        auto ca = adapter_attention(p, b + "cross_attn", h, context, target_rope, source_rope);
        for (int j = 0; j < 2; ++j) xs[j] = xs[j] + ca[j];
        auto m1 = p.linear(p.norm(xs, b + "norm_mlp"), b + "mlp.0", true);
        auto m2 = p.linear({at::gelu(m1[0]), at::gelu(m1[1])}, b + "mlp.2", true);
        for (int j = 0; j < 2; ++j) xs[j] = xs[j] + m2[j];
    }
    xs = p.norm(p.linear(xs, root + "out_proj", true), root + "norm");
    for (int j = 0; j < 2; ++j)
        if (xs[j].size(0) < 512) xs[j] = at::constant_pad_nd(xs[j], {0, 0, 0, 512 - xs[j].size(0)});
    return xs;
}
}

void encode(const std::string& kind, const std::string& encoder, const std::string& denoiser,
            const std::vector<int> (&qwen_ids)[2], const std::vector<int> (&t5_ids)[2],
            std::vector<float> (&out)[2], int (&tokens)[2], bool auto_dtype)
{
    TORCH_CHECK(kind == "anima" || kind == "moss", "Unknown text encoder kind: ", kind);
    for (int j = 0; j < 2; ++j)
        TORCH_CHECK(!qwen_ids[j].empty() && (kind != "anima" || !t5_ids[j].empty()), "Missing text encoder token IDs");
    auto xs = qwen(encoder, qwen_ids, kind == "moss");
    if (kind == "anima") xs = anima_adapter(denoiser, xs, t5_ids, auto_dtype);
    else if (auto_dtype) for (int j = 0; j < 2; ++j) xs[j] = xs[j].to(at::kBFloat16);
    for (int j = 0; j < 2; ++j) {
        auto cpu = xs[j].to(at::kFloat).cpu().contiguous();
        tokens[j] = static_cast<int>(cpu.size(0));
        const float* ptr = cpu.const_data_ptr<float>();
        out[j].assign(ptr, ptr + cpu.numel());
    }
}
}
