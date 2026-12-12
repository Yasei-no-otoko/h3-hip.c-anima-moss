#include "native_pipeline.h"
#include "native_weights.h"
#include "text_encode_hip.h"
#include <ATen/ATen.h>
#include <algorithm>
#include <cmath>
#include <string>
#include <unordered_map>
#include <vector>

namespace native {
namespace {
using at::Tensor;

static size_t align256(size_t v) { return (v + 255) & ~size_t(255); }

Tensor attention(const Tensor& q, const Tensor& k, const Tensor& v)
{
    if (q.scalar_type() != at::kFloat) {
        auto q4 = q.flatten(2).transpose(1, 2).unsqueeze(1);
        auto k4 = k.flatten(2).transpose(1, 2).unsqueeze(1);
        auto v4 = v.flatten(2).transpose(1, 2).unsqueeze(1);
        return at::scaled_dot_product_attention(q4, k4, v4).squeeze(1).transpose(1, 2).contiguous().view(q.sizes());
    }
    // Stock ROCm 7.14 FP32 VAE uses split attention; keep chunked bmm for FP32 parity.
    auto query = q.flatten(2).transpose(1, 2), key = k.flatten(2), value = v.flatten(2);
    auto out = at::empty_like(value);
    int64_t n = query.size(1), step = std::max<int64_t>(1, (64 * 1024 * 1024) / n);
    for (int64_t start = 0; start < n; start += step) {
        auto count = std::min(step, n - start);
        auto logits = at::bmm(query.narrow(1, start, count), key).mul_(1.0 / std::sqrt(double(q.size(1))));
        auto probs = logits.softmax(2).transpose(1, 2);
        out.narrow(2, start, count).copy_(at::bmm(value, probs));
    }
    return out.view(q.sizes());
}

Tensor upsample(const Tensor& x)
{
    // At integer 2x, nearest and nearest-exact both duplicate each input pixel.
    return at::upsample_nearest2d(x, {2 * x.size(2), 2 * x.size(3)});
}

class Decoder {
    Weights weights;
    hip_te::MappedBuffer arena;
    std::unordered_map<std::string, std::pair<size_t, const Weights::Entry*>> slots;
    at::ScalarType dtype;

    Tensor raw_gpu(const std::string& key) const
    {
        auto it = slots.find(key);
        TORCH_CHECK(it != slots.end(), "Missing VAE weight: ", key);
        const auto& [off, e] = it->second;
        uint8_t* ptr = static_cast<uint8_t*>(arena.dev) + off;
        return at::from_blob(ptr, e->shape, at::TensorOptions().device(at::kCUDA).dtype(e->dtype));
    }

    Tensor parameter(const std::string& key) const
    {
        auto t = raw_gpu(key);
        return t.scalar_type() == dtype ? t : t.to(dtype);
    }

    Tensor conv(const Tensor& x, const std::string& key) const
    {
        auto w = raw_gpu(key + ".weight");
        // On frame zero a Wan causal convolution sees only its last temporal tap.
        if (w.dim() == 5)
            w = w.select(2, w.size(2) - 1).contiguous();
        if (w.scalar_type() != dtype)
            w = w.to(dtype);
        return at::conv2d(x, w, parameter(key + ".bias"),
                          {1, 1}, {w.size(2) / 2, w.size(3) / 2});
    }

    Tensor wan_norm(const Tensor& x, const std::string& key) const
    {
        auto norm = at::linalg_vector_norm(x, 2, {1}, true).clamp_min_(1e-12);
        auto gamma = parameter(key + ".gamma").view({1, x.size(1), 1, 1});
        return x.div(norm).mul_(std::sqrt(double(x.size(1)))).mul_(gamma);
    }

    Tensor wan_block(const Tensor& x, const std::string& key) const
    {
        auto y = conv(at::silu(wan_norm(x, key + ".residual.0")), key + ".residual.2");
        y = conv(at::silu(wan_norm(y, key + ".residual.3")), key + ".residual.6");
        return y.add_(x.size(1) == y.size(1) ? x : conv(x, key + ".shortcut"));
    }

    Tensor group_norm(const Tensor& x, const std::string& key) const
    {
        return at::group_norm(x, 32, parameter(key + ".weight"), parameter(key + ".bias"), 1e-6);
    }

    Tensor flux_block(const Tensor& x, const std::string& key) const
    {
        auto y = conv(at::silu(group_norm(x, key + ".norm1")), key + ".conv1");
        y = conv(at::silu(group_norm(y, key + ".norm2")), key + ".conv2");
        return y.add_(x.size(1) == y.size(1) ? x : conv(x, key + ".nin_shortcut"));
    }

public:
    Decoder(const std::string& path, at::ScalarType compute_dtype) : weights(path), dtype(compute_dtype)
    {
        std::vector<std::pair<std::string, const Weights::Entry*>> items;
        items.reserve(weights.all().size());
        for (const auto& [k, e] : weights.all()) {
            // Only load decoder / bn / conv2 weights (skip encoder.* to cut I/O roughly in half!).
            if (k.compare(0, 8, "encoder.") == 0 || k.compare(0, 6, "conv1.") == 0 ||
                k.compare(0, 11, "quant_conv.") == 0)
                continue;
            if (e.dtype == at::kFloat || e.dtype == at::kHalf || e.dtype == at::kBFloat16)
                items.emplace_back(k, &e);
        }
        std::sort(items.begin(), items.end(),
                  [](const auto& a, const auto& b) { return a.second->start < b.second->start; });
        size_t total = 0;
        std::vector<hip_te::Slice> slices;
        slices.reserve(items.size());
        for (const auto& [k, e] : items) {
            slots.emplace(k, std::make_pair(total, e));
            if (e->bytes > 0)
                slices.push_back({uint64_t(e->start), total, size_t(e->bytes)});
            total = align256(total + size_t(e->bytes));
        }
        if (total > 0) {
            hip_te::FileReaderPool reader(path, 16);
            arena.alloc_device(total);
            hip_te::upload_slices_to_device(reader, slices, total, arena.dev, nullptr);
        }
    }

    ~Decoder() { hip_te::sync_stream(nullptr); }

    Tensor wan(Tensor z) const
    {
        auto mean = at::tensor({-.7571f, -.7089f, -.9113f, .1075f, -.1745f, .9653f, -.1517f, 1.5508f,
                                .4134f, -.0715f, .5517f, -.3632f, -.1922f, -.9497f, .2503f, -.2921f}, at::kFloat).to(z.options());
        auto stddev = at::tensor({2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f, 2.6052f, 2.0743f,
                                  3.2687f, 2.1526f, 2.8652f, 1.5579f, 1.6382f, 1.1253f, 2.8251f, 1.9160f}, at::kFloat).to(z.options());
        z = z * stddev.view({1, 16, 1, 1}) + mean.view({1, 16, 1, 1});
        auto x = conv(conv(z, "conv2"), "decoder.conv1");
        x = wan_block(x, "decoder.middle.0");
        {
            std::string key = "decoder.middle.1";
            auto qkv = conv(wan_norm(x, key + ".norm"), key + ".to_qkv").chunk(3, 1);
            x = x + conv(attention(qkv[0], qkv[1], qkv[2]), key + ".proj");
        }
        x = wan_block(x, "decoder.middle.2");
        // A single frame has no temporal cache; time_conv never runs in this path.
        for (int level = 0; level < 4; ++level) {
            for (int block = 0; block < 3; ++block)
                x = wan_block(x, "decoder.upsamples." + std::to_string(4 * level + block));
            if (level != 3)
                x = conv(upsample(x), "decoder.upsamples." + std::to_string(4 * level + 3) + ".resample.1");
        }
        return conv(at::silu(wan_norm(x, "decoder.head.0")), "decoder.head.2");
    }

    Tensor flux(Tensor z) const
    {
        // Flux2 process_out is identity. Undo the VAE's BN on (c, patch_y, patch_x)
        // packed channels before unpacking the 2x2 patches for the post-quant conv.
        auto stddev = raw_gpu("bn.running_var").to(at::kFloat).add_(1e-4).sqrt_().to(dtype).view({1, 128, 1, 1});
        z = z * stddev + parameter("bn.running_mean").view({1, 128, 1, 1});
        auto x = conv(conv(at::pixel_shuffle(z, 2), "decoder.post_quant_conv"), "decoder.conv_in");
        x = flux_block(x, "decoder.mid.block_1");
        {
            std::string key = "decoder.mid.attn_1";
            auto y = group_norm(x, key + ".norm");
            x = x + conv(attention(conv(y, key + ".q"), conv(y, key + ".k"), conv(y, key + ".v")), key + ".proj_out");
        }
        x = flux_block(x, "decoder.mid.block_2");
        for (int level = 3; level >= 0; --level) {
            auto key = "decoder.up." + std::to_string(level);
            for (int block = 0; block < 3; ++block)
                x = flux_block(x, key + ".block." + std::to_string(block));
            if (level != 0)
                x = conv(upsample(x), key + ".upsample.conv");
        }
        return conv(at::silu(group_norm(x, "decoder.norm_out")), "decoder.conv_out");
    }
};
}

std::vector<unsigned char> decode(const std::string& kind, const std::string& vae,
                                  const std::vector<float>& latent, int h, int w, bool auto_dtype)
{
    TORCH_CHECK(kind == "anima" || kind == "moss", "Unknown decoder kind: ", kind);
    const int channels = kind == "anima" ? 16 : 128;
    TORCH_CHECK(h > 0 && w > 0 && latent.size() % channels == 0 &&
                latent.size() / channels == size_t(h) * w, "Invalid ", kind, " latent dimensions");
    // Match ComfyUI auto VAE dtypes: Wan VAE runs BF16, Flux2 VAE runs FP16.
    const at::ScalarType dtype = !auto_dtype ? at::kFloat : (kind == "anima" ? at::kBFloat16 : at::kHalf);
    auto z = at::from_blob(const_cast<float*>(latent.data()), {1, channels, h, w}, at::kFloat).to(at::kCUDA, dtype);
    Decoder decoder(vae, dtype);
    auto x = kind == "anima" ? decoder.wan(z) : decoder.flux(z);
    TORCH_CHECK(x.size(1) == 3 && at::isfinite(x).all().item<bool>(), "Invalid ", kind, " decoder output");
    auto rgb = x.to(at::kFloat).add_(1).div_(2).clamp_(0, 1).mul_(255).to(at::kByte)
        .squeeze(0).permute({1, 2, 0}).contiguous().cpu();
    auto data = rgb.const_data_ptr<unsigned char>();
    return {data, data + rgb.numel()};
}
}
