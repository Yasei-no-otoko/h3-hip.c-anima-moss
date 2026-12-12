#include "native_pipeline.h"
#include "native_weights.h"
#include "text_encode_hip.h"
#include <ATen/ATen.h>
#include <simdjson.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <map>
#include <unordered_map>

namespace native {
namespace {
using at::Tensor;
using Pair = std::array<Tensor, 2>;
using std::string;
using std::vector;

static size_t align256(size_t v) { return (v + 255) & ~size_t(255); }

// Batch-loads a selected subset of tensors from safetensors into one 256B-aligned GPU arena
// using 16-thread parallel ReadFile.
struct LoadedArena {
    hip_te::MappedBuffer buf;
    std::unordered_map<string, std::pair<size_t, const Weights::Entry*>> slots;

    void load(const Weights& w, hip_te::FileReaderPool& reader, const vector<string>& keys,
              void* stream, bool use_mapped = false) {
        vector<std::pair<string, const Weights::Entry*>> items;
        items.reserve(keys.size());
        for (const auto& k : keys) items.emplace_back(k, &w.info(k));
        std::sort(items.begin(), items.end(),
                  [](const auto& a, const auto& b) { return a.second->start < b.second->start; });
        size_t total = 0;
        vector<hip_te::Slice> slices;
        slices.reserve(items.size());
        for (const auto& [k, e] : items) {
            slots.emplace(k, std::make_pair(total, e));
            if (e->bytes > 0)
                slices.push_back({uint64_t(e->start), total, size_t(e->bytes)});
            total = align256(total + size_t(e->bytes));
        }
        if (total == 0) return;
        if (use_mapped) {
            buf.alloc_mapped(total);
            // Split large slices into 2MB chunks for 16-thread parallelism.
            vector<hip_te::Slice> split;
            split.reserve(slices.size() * 2);
            constexpr size_t max_sl = 2 * 1024 * 1024;
            for (const auto& s : slices) {
                for (size_t off = 0; off < s.len; off += max_sl)
                    split.push_back({s.foff + off, s.dst_off + off, std::min(max_sl, s.len - off)});
            }
            reader.read_slices(split, buf.host);
        } else {
            buf.alloc_device(total);
            hip_te::upload_slices_to_device(reader, slices, total, buf.dev, stream);
        }
    }

    bool has(const string& key) const { return slots.count(key) != 0; }

    Tensor view(const string& key) const {
        auto it = slots.find(key);
        TORCH_CHECK(it != slots.end(), "Missing preloaded tensor: ", key);
        const auto& [off, e] = it->second;
        uint8_t* ptr = static_cast<uint8_t*>(buf.dev) + off;
        return at::from_blob(ptr, e->shape, at::TensorOptions().device(at::kCUDA).dtype(e->dtype));
    }

    const void* raw_dev(const string& key) const {
        auto it = slots.find(key);
        TORCH_CHECK(it != slots.end(), "Missing preloaded tensor: ", key);
        return static_cast<const uint8_t*>(buf.dev) + it->second.first;
    }
};

// Precomputed per-layer I8 slices for 2-slot double-buffered async prefetching.
struct LayerStream {
    struct LayerPlan {
        vector<hip_te::Slice> slices;
        std::unordered_map<string, std::pair<size_t, const Weights::Entry*>> slots;
    };
    hip_te::FileReaderPool& reader;
    vector<LayerPlan> plans;
    hip_te::MappedBuffer buf[2];
    void* ev[2] = {nullptr, nullptr};
    bool ev_recorded[2] = {false, false};
    int active_layer = -1;
    int active_slot = 0;

    LayerStream(const Weights& w, hip_te::FileReaderPool& r, const string& root, int layers)
        : reader(r), plans(layers) {
        size_t max_bytes = 0;
        constexpr size_t max_sl = 2 * 1024 * 1024;
        for (int i = 0; i < layers; ++i) {
            string pref = root + "layers." + std::to_string(i) + ".";
            vector<std::pair<string, const Weights::Entry*>> items;
            for (const auto& [k, e] : w.all()) {
                if (k.compare(0, pref.size(), pref) == 0 && e.dtype == at::kChar)
                    items.emplace_back(k, &e);
            }
            std::sort(items.begin(), items.end(),
                      [](const auto& a, const auto& b) { return a.second->start < b.second->start; });
            size_t off = 0;
            for (const auto& [k, e] : items) {
                plans[i].slots.emplace(k, std::make_pair(off, e));
                for (size_t pos = 0; pos < size_t(e->bytes); pos += max_sl)
                    plans[i].slices.push_back({uint64_t(e->start) + pos, off + pos,
                                               std::min(max_sl, size_t(e->bytes) - pos)});
                off = align256(off + size_t(e->bytes));
            }
            max_bytes = std::max(max_bytes, off);
        }
        if (max_bytes > 0) {
            for (int s = 0; s < 2; ++s) {
                buf[s].alloc_mapped(max_bytes);
                ev[s] = hip_te::create_event();
            }
            reader.start_read_async(plans[0].slices, buf[0].host);
        }
    }

    ~LayerStream() {
        reader.wait_async();
        for (int s = 0; s < 2; ++s) {
            if (ev_recorded[s] && ev[s]) hip_te::sync_event(ev[s]);
            if (ev[s]) hip_te::destroy_event(ev[s]);
        }
    }

    bool enabled() const { return buf[0].bytes > 0; }

    void begin_layer(int i) {
        if (!enabled()) return;
        reader.wait_async();
        active_layer = i;
        active_slot = i & 1;
        if (i + 1 < int(plans.size())) {
            int nxt = (i + 1) & 1;
            if (ev_recorded[nxt]) {
                hip_te::sync_event(ev[nxt]);
                ev_recorded[nxt] = false;
            }
            reader.start_read_async(plans[i + 1].slices, buf[nxt].host);
        }
    }

    void end_layer(void* stream) {
        if (!enabled()) return;
        hip_te::record_event(ev[active_slot], stream);
        ev_recorded[active_slot] = true;
    }

    const void* find_dev(const string& key, const Weights::Entry** out_entry = nullptr) const {
        if (active_layer < 0) return nullptr;
        const auto& slots = plans[active_layer].slots;
        auto it = slots.find(key);
        if (it == slots.end()) return nullptr;
        if (out_entry) *out_entry = it->second.second;
        return static_cast<const uint8_t*>(buf[active_slot].dev) + it->second.first;
    }
};

class Parameters {
    const Weights& weights;
    hip_te::FileReaderPool& reader;
    const LoadedArena& arena;
    const LayerStream* stream_layers;
    const at::ScalarType model_dtype;
    const at::ScalarType compute_dtype;
    void* hip_stream;
    Tensor h256;

    Tensor get_gpu(const string& key) const {
        if (arena.has(key)) return arena.view(key);
        return weights.get(key).to(at::kCUDA);
    }

    Tensor model_param(const string& key) const {
        Tensor w = get_gpu(key);
        TORCH_CHECK(w.is_floating_point(), "Expected a floating-point encoder parameter: ", key);
        return w.scalar_type() == model_dtype ? w : w.to(model_dtype);
    }

    void verify_convrot_256(const string& name) const {
        // Check metadata via FileReaderPool or preloaded arena without touching full mmap.
        const auto& e = weights.info(name + ".comfy_quant");
        TORCH_CHECK(e.dtype == at::kByte && e.bytes > 0 && e.bytes <= 4096, "Invalid quantization metadata: ", name);
        string text(size_t(e.bytes), '\0');
        reader.read_slices({{uint64_t(e.start), 0, size_t(e.bytes)}}, text.data());
        simdjson::dom::parser parser;
        auto obj = parser.parse(text).get_object().value();
        TORCH_CHECK(obj["format"].get_string().value() == "int8_tensorwise" && obj["convrot"].get_bool().value()
                    && obj["convrot_groupsize"].get_int64().value() == 256, "Unsupported encoder quantization: ", name);
    }

    Tensor rotation_h256() {
        if (!h256.defined()) {
            auto h4 = at::tensor({1.f, 1.f, 1.f, -1.f, 1.f, 1.f, -1.f, 1.f,
                                  1.f, -1.f, 1.f, 1.f, -1.f, 1.f, 1.f, 1.f}).reshape({4, 4}).to(at::kCUDA);
            auto h16 = at::kron(h4, h4);
            h256 = at::kron(h16, h16) / 16;
        }
        return h256;
    }

    Tensor rotate_f32(const Tensor& x, const string& name) {
        TORCH_CHECK(x.size(-1) % 256 == 0, "Invalid ConvRot row width: ", name);
        return at::mm(x.reshape({-1, 256}), rotation_h256()).reshape(x.sizes());
    }

public:
    Parameters(const Weights& weights, hip_te::FileReaderPool& reader, const LoadedArena& arena,
               const LayerStream* stream_layers, at::ScalarType dtype, at::ScalarType compute, void* stream)
        : weights(weights), reader(reader), arena(arena), stream_layers(stream_layers),
          model_dtype(dtype), compute_dtype(compute), hip_stream(stream) {}

    void* stream() const { return hip_stream; }

    Tensor param(const string& key) const {
        Tensor w = model_param(key);
        return w.scalar_type() == compute_dtype ? w : w.to(compute_dtype);
    }

    // Read only the requested rows directly from disk (avoids mapping 1GB embedding table).
    Tensor embedding(const vector<int>& ids, const string& name) {
        const auto& e = weights.info(name + ".weight");
        TORCH_CHECK(e.shape.size() == 2, "Expected 2D embedding: ", name);
        const int64_t vocab = e.shape[0], dim = e.shape[1];
        const size_t elem_sz = c10::elementSize(e.dtype);
        const size_t row_bytes = size_t(dim) * elem_sz;
        const size_t nrows = ids.size();
        auto host_rows = at::empty({int64_t(nrows), dim}, at::TensorOptions().dtype(e.dtype));
        vector<hip_te::Slice> slices;
        slices.reserve(nrows);
        for (size_t i = 0; i < nrows; ++i) {
            TORCH_CHECK(ids[i] >= 0 && ids[i] < vocab, "Token ID out of range: ", ids[i]);
            slices.push_back({uint64_t(e.start) + uint64_t(ids[i]) * row_bytes, i * row_bytes, row_bytes});
        }
        reader.read_slices(slices, host_rows.data_ptr());
        if (e.dtype != at::kChar) {
            auto g = host_rows.to(at::kCUDA);
            if (g.scalar_type() != model_dtype) g = g.to(model_dtype);
            return g.scalar_type() == compute_dtype ? g : g.to(compute_dtype);
        }
        verify_convrot_256(name);
        const auto& se = weights.info(name + ".weight_scale");
        TORCH_CHECK(se.shape.size() == 2 && se.shape[0] == vocab && se.shape[1] == 1,
                    "Expected a scale per ConvRot row: ", name);
        const size_t sc_elem = c10::elementSize(se.dtype);
        auto host_sc = at::empty({int64_t(nrows), 1}, at::TensorOptions().dtype(se.dtype));
        vector<hip_te::Slice> sc_slices;
        sc_slices.reserve(nrows);
        for (size_t i = 0; i < nrows; ++i)
            sc_slices.push_back({uint64_t(se.start) + uint64_t(ids[i]) * sc_elem, i * sc_elem, sc_elem});
        reader.read_slices(sc_slices, host_sc.data_ptr());
        auto row_scale = host_sc.to(at::kCUDA, at::kFloat);
        auto g = rotate_f32(host_rows.to(at::kCUDA, at::kFloat) * row_scale, name).to(model_dtype);
        return g.scalar_type() == compute_dtype ? g : g.to(compute_dtype);
    }

    Pair linear(const Pair& xs, const string& name, bool bias = false) {
        const string wkey = name + ".weight";
        const int64_t n0 = xs[0].size(0), n1 = xs[1].size(0);
        auto xcat = at::cat({xs[0], xs[1]}, 0).contiguous();
        const int m = int(n0 + n1);

        const Weights::Entry* ie = nullptr;
        const void* w_i8_dev = stream_layers ? stream_layers->find_dev(wkey, &ie) : nullptr;
        if (w_i8_dev) {
            TORCH_CHECK(ie->shape.size() == 2, "Expected 2D INT8 weight: ", wkey);
            const int n = int(ie->shape[0]), k = int(ie->shape[1]);
            Tensor sc = get_gpu(name + ".weight_scale");
            if (sc.scalar_type() != at::kFloat) sc = sc.to(at::kFloat);
            sc = sc.contiguous();
            auto xf = xcat.scalar_type() == at::kFloat ? xcat : xcat.to(at::kFloat).contiguous();
            Tensor y = at::empty({m, n}, xcat.options().dtype(at::kFloat));
            hip_te::int8_convrot_linear_f32(xf.const_data_ptr(), m, k, w_i8_dev,
                                            sc.const_data_ptr(), n, y.data_ptr(), hip_stream);
            if (compute_dtype != at::kFloat) y = y.to(compute_dtype);
            if (bias) y.add_(param(name + ".bias"));
            return {y.narrow(0, 0, n0), y.narrow(0, n0, n1)};
        }

        const auto& we = weights.info(wkey);
        if (we.dtype == at::kChar) {
            verify_convrot_256(name);
            auto w = weights.get(wkey).to(at::kCUDA);
            auto sc = get_gpu(name + ".weight_scale").to(at::kFloat).contiguous();
            const int n = int(we.shape[0]), k = int(we.shape[1]);
            auto xf = xcat.scalar_type() == at::kFloat ? xcat : xcat.to(at::kFloat).contiguous();
            Tensor y = at::empty({m, n}, xcat.options().dtype(at::kFloat));
            hip_te::int8_convrot_linear_f32(xf.const_data_ptr(), m, k, w.const_data_ptr(),
                                            sc.const_data_ptr(), n, y.data_ptr(), hip_stream);
            if (compute_dtype != at::kFloat) y = y.to(compute_dtype);
            if (bias) y.add_(param(name + ".bias"));
            return {y.narrow(0, 0, n0), y.narrow(0, n0, n1)};
        }

        auto wf = param(wkey);
        std::optional<Tensor> b = bias ? std::optional<Tensor>(param(name + ".bias")) : std::nullopt;
        auto y = at::linear(xcat, wf, b);
        return {y.narrow(0, 0, n0), y.narrow(0, n0, n1)};
    }

    Pair norm(const Pair& xs, const string& name, bool offset = false) const {
        auto w = model_param(name + ".weight");
        if (offset) w = w + 1;
        auto wf = w.scalar_type() == compute_dtype ? w : w.to(compute_dtype);
        return {at::rms_norm(xs[0], {xs[0].size(-1)}, wf, 1e-6),
                at::rms_norm(xs[1], {xs[1].size(-1)}, wf, 1e-6)};
    }
};

struct Rope {
    Tensor cos, sin;
    Rope(const Tensor& x, int dim, double theta) {
        auto fopt = x.options().dtype(at::kFloat);
        auto inv = at::pow(theta, at::arange(0, dim, 2, fopt) / dim).reciprocal();
        auto angle = at::outer(at::arange(x.size(0), fopt), inv).unsqueeze(0).unsqueeze(0);
        cos = angle.cos().to(x.scalar_type());
        sin = angle.sin().to(x.scalar_type());
    }

    Tensor operator()(const Tensor& x) const {
        const auto half = cos.size(-1);
        auto a = x.narrow(-1, 0, half), b = x.narrow(-1, half, half);
        auto rotated = at::cat({a * cos - b * sin, b * cos + a * sin}, -1);
        if (x.size(-1) == 2 * half) return rotated;
        return at::cat({rotated, x.slice(-1, 2 * half)}, -1);
    }
};

Tensor causal_mask(const Tensor& x, const vector<int>& ids, int pad) {
    // Use -1e4 for BF16 safety or lowest/4 for FP32; SDPA accepts float/bf16 additive mask.
    const float min_v = x.scalar_type() == at::kBFloat16 ? -1e4f : (std::numeric_limits<float>::lowest() / 4.f);
    vector<float> bias;
    bool leading = true, ended = false;
    for (int id : ids) {
        if (id != pad) leading = false;
        else if (!leading) ended = true;
        bias.push_back(leading || ended ? min_v : 0.f);
    }
    return (at::full({x.size(0), x.size(0)}, min_v, x.options().dtype(at::kFloat)).triu_(1) +
            at::tensor(bias).to(x.device())).to(x.scalar_type());
}

Tensor attend(const Tensor& q, const Tensor& k, const Tensor& v, const std::optional<Tensor>& mask = {}) {
    auto y = at::scaled_dot_product_attention(q, k, v, mask, 0., false, std::nullopt, q.size(1) != k.size(1));
    return y.transpose(1, 2).reshape({q.size(2), -1});
}

Tensor heads(const Tensor& x, int dim) {
    return x.reshape({1, x.size(0), -1, dim}).transpose(1, 2);
}

Pair qwen_attention(Parameters& p, const Pair& xs, const string& a, const std::array<Rope, 2>& rope,
                    const Pair& mask, bool moss) {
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

Tensor unit_heads_f32(const Tensor& x) {
    auto u = x.to(at::kFloat).reshape({x.size(0), 16, 128});
    return (u / at::linalg_vector_norm(u, 2, {-1}, true).clamp_min(1e-12)).repeat_interleave(2, 1).contiguous();
}

Pair delta_net(Parameters& p, const Pair& xs, const string& a) {
    auto projs = p.linear(xs, a + ".in_proj_qkv");
    auto betas = p.linear(xs, a + ".in_proj_b");
    auto as = p.linear(xs, a + ".in_proj_a");
    auto zs = p.linear(xs, a + ".in_proj_z");
    auto kernel = p.param(a + ".conv1d.weight");
    auto a_exp = -p.param(a + ".A_log").to(at::kFloat).exp();
    auto dt_bias = p.param(a + ".dt_bias").to(at::kFloat);
    Pair raw_out;
    for (int j = 0; j < 2; ++j) {
        const int64_t n = xs[j].size(0);
        auto convolved = at::conv1d(projs[j].t().unsqueeze(0), kernel, {}, {1}, {kernel.size(2) - 1}, {1}, projs[j].size(1));
        auto qkv = at::silu(convolved.squeeze(0).narrow(1, 0, n).t()).split_with_sizes({2048, 2048, 4096}, -1);
        auto q = (unit_heads_f32(qkv[0]) * (1.0 / std::sqrt(128.0))).contiguous();
        auto k = unit_heads_f32(qkv[1]);
        auto v = qkv[2].to(at::kFloat).reshape({n, 32, 128}).contiguous();
        auto beta = betas[j].to(at::kFloat).sigmoid().contiguous();
        auto decay = (a_exp * at::softplus(as[j].to(at::kFloat) + dt_bias)).exp().contiguous();

        auto out = at::empty_like(v);
        hip_te::delta_net_recurrent_f32(q.const_data_ptr<float>(), k.const_data_ptr<float>(),
                                        v.const_data_ptr<float>(), beta.const_data_ptr<float>(),
                                        decay.const_data_ptr<float>(), out.data_ptr<float>(),
                                        int(n), p.stream());
        raw_out[j] = out.to(xs[j].scalar_type());
    }
    auto normed = p.norm(raw_out, a + ".norm");
    Pair gated;
    for (int j = 0; j < 2; ++j)
        gated[j] = normed[j].reshape({xs[j].size(0), 4096}) * at::silu(zs[j]);
    return p.linear(gated, a + ".out_proj");
}

Pair qwen(const string& path, const vector<int> (&ids)[2], bool moss) {
    Weights w(path);
    string root = "model.";
    if (moss && w.has("model.language_model.norm.weight")) root = "model.language_model.";
    else if (moss && w.has("language_model.norm.weight")) root = "language_model.";

    const int layers = moss ? 32 : 28;
    const auto model_dt = w.info(root + "norm.weight").dtype;
    // Direct W8A32 / FP32 accumulation is both faster and higher-accuracy at small prompt token counts.
    const auto compute_dt = at::kFloat;
    void* stream = nullptr;

    hip_te::FileReaderPool reader(path, 16);

    // Preload all non-I8 language_model weights (excluding giant embed_tokens) into one GPU arena.
    vector<string> preload_keys;
    string embed_key = root + "embed_tokens.weight";
    string embed_sc_key = root + "embed_tokens.weight_scale";
    for (const auto& [k, e] : w.all()) {
        if (k.compare(0, root.size(), root) != 0) continue;
        if (k == embed_key || k == embed_sc_key) continue;
        if (e.dtype == at::kChar || e.dtype == at::kByte) continue;
        preload_keys.push_back(k);
    }
    LoadedArena arena;
    arena.load(w, reader, preload_keys, stream, /*use_mapped=*/false);

    // Verify all I8 layer comfy_quant metadata once (fast single parallel batch read).
    {
        vector<std::pair<string, const Weights::Entry*>> qmetas;
        for (const auto& [k, e] : w.all()) {
            if (k.compare(0, root.size(), root) != 0 || e.dtype != at::kByte) continue;
            if (k.size() > 12 && k.compare(k.size() - 12, 12, ".comfy_quant") == 0)
                qmetas.emplace_back(k, &e);
        }
        if (!qmetas.empty()) {
            size_t total = 0;
            vector<hip_te::Slice> qs;
            qs.reserve(qmetas.size());
            for (const auto& [k, e] : qmetas) {
                qs.push_back({uint64_t(e->start), total, size_t(e->bytes)});
                total += size_t(e->bytes);
            }
            string blob(total, '\0');
            reader.read_slices(qs, blob.data());
            simdjson::dom::parser parser;
            size_t pos = 0;
            for (const auto& [k, e] : qmetas) {
                string txt(blob.data() + pos, size_t(e->bytes));
                pos += size_t(e->bytes);
                auto obj = parser.parse(txt).get_object().value();
                TORCH_CHECK(obj["format"].get_string().value() == "int8_tensorwise" &&
                            obj["convrot"].get_bool().value() &&
                            obj["convrot_groupsize"].get_int64().value() == 256,
                            "Unsupported encoder quantization: ", k);
            }
        }
    }

    LayerStream layer_stream(w, reader, root, layers);
    Parameters p(w, reader, arena, layer_stream.enabled() ? &layer_stream : nullptr, model_dt, compute_dt, stream);

    Pair xs = {p.embedding(ids[0], root + "embed_tokens"), p.embedding(ids[1], root + "embed_tokens")};
    TORCH_CHECK(xs[0].size(1) == (moss ? 4096 : 1024) && xs[1].size(1) == xs[0].size(1),
                "Wrong text encoder hidden size: ", path);
    Pair mask = {causal_mask(xs[0], ids[0], moss ? 248044 : 151643),
                 causal_mask(xs[1], ids[1], moss ? 248044 : 151643)};
    std::array<Rope, 2> rope = {Rope(xs[0], moss ? 64 : 128, moss ? 1e7 : 1e6),
                                Rope(xs[1], moss ? 64 : 128, moss ? 1e7 : 1e6)};

    for (int i = 0; i < layers; ++i) {
        layer_stream.begin_layer(i);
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
        layer_stream.end_layer(stream);
    }
    TORCH_CHECK(!w.has(root + "layers." + std::to_string(layers) + ".input_layernorm.weight"),
                "Unexpected extra encoder layer");
    auto out = p.norm(xs, root + "norm", moss);
    hip_te::sync_stream(stream);
    return out;
}

Pair adapter_attention(Parameters& p, const string& a, const Pair& xs, const Pair& context,
                       const std::array<Rope, 2>& qrope, const std::array<Rope, 2>& krope) {
    auto q_lin = p.linear(xs, a + ".q_proj");
    auto k_lin = p.linear(context, a + ".k_proj");
    auto v_lin = p.linear(context, a + ".v_proj");
    auto qn = p.norm({heads(q_lin[0], 64), heads(q_lin[1], 64)}, a + ".q_norm");
    auto kn = p.norm({heads(k_lin[0], 64), heads(k_lin[1], 64)}, a + ".k_norm");
    Pair ys = {attend(qrope[0](qn[0]), krope[0](kn[0]), heads(v_lin[0], 64)),
               attend(qrope[1](qn[1]), krope[1](kn[1]), heads(v_lin[1], 64))};
    return p.linear(ys, a + ".o_proj");
}

Pair anima_adapter(const string& path, Pair context, const vector<int> (&t5_ids)[2], bool auto_dtype) {
    Weights w(path);
    const auto dtype = auto_dtype ? at::kBFloat16 : at::kFloat;
    for (int j = 0; j < 2; ++j)
        if (context[j].scalar_type() != dtype) context[j] = context[j].to(dtype);
    string root = w.has("net.llm_adapter.embed.weight") ? "net.llm_adapter." : "llm_adapter.";
    void* stream = nullptr;

    hip_te::FileReaderPool reader(path, 16);
    vector<string> preload_keys;
    string embed_key = root + "embed.weight";
    for (const auto& [k, e] : w.all()) {
        if (k.compare(0, root.size(), root) != 0 || k == embed_key) continue;
        preload_keys.push_back(k);
    }
    LoadedArena arena;
    arena.load(w, reader, preload_keys, stream, /*use_mapped=*/false);

    Parameters p(w, reader, arena, nullptr, dtype, dtype, stream);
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
    hip_te::sync_stream(stream);
    return xs;
}
} // namespace

void encode(const std::string& kind, const std::string& encoder, const std::string& denoiser,
            const std::vector<int> (&qwen_ids)[2], const std::vector<int> (&t5_ids)[2],
            std::vector<float> (&out)[2], int (&tokens)[2], bool auto_dtype) {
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
    hip_te::release_scratch();
}
} // namespace native
