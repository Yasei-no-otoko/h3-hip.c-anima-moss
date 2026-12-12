#include "src/safetensors.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <mat.h>
#include <stdexcept>

using std::string;
using std::vector;

static void check(bool ok, const string& message)
{
    if (!ok)
        throw std::runtime_error(message);
}

static int area(int w, int h)
{
    check(w > 0 && h > 0 && w <= std::numeric_limits<int>::max() / h, "invalid matrix dimensions");
    return w * h;
}

static ncnn::Mat read_tensor(const h3::SafeTensors& file, const string& key, const vector<int>& shape, int w, int h)
{
    string error;
    auto t = file.tensor(error, key, shape);
    check(t != nullptr, error);
    check(t->elements == size_t(area(w, h)), "unexpected element count: " + key);
    ncnn::Mat m(w, h);
    check(!m.empty() && file.read(*t, 0, t->elements, m), "cannot read " + key);
    return m;
}

enum Op { Add, Residual, Modulate, Slice, Join, Silu, Gelu, Situ };

#ifdef ANIMA_MOSS_HIP
#include "hip_ops.h"
#include "native_pipeline.h"
#else
#include "shaders.h"
#include <allocator.h>
#include <command.h>
#include <gpu.h>
#include <pipeline.h>

using Tensor = ncnn::VkMat;

struct Device
{
    const ncnn::VulkanDevice* gpu;
    Device()
    {
        check(ncnn::create_gpu_instance() == 0, "Vulkan initialization failed");
        gpu = ncnn::get_gpu_device();
        check(gpu != nullptr, "no Vulkan compute device");
    }
    ~Device() { ncnn::destroy_gpu_instance(); }
    const char* name() const { return gpu->info.device_name(); }
};

class Backend
{
    ncnn::VkBlobAllocator blob;
    ncnn::VkWeightAllocator weight_allocator;
    ncnn::VkStagingAllocator staging;
    ncnn::Option opt;
    ncnn::Pipeline proj, ops, norm, attn;
    ncnn::VkCompute cmd;

    void compile(ncnn::Pipeline& pipeline, const char* src, int lx, int ly)
    {
        vector<uint32_t> code;
        check(ncnn::compile_spirv_module(src, opt, code) == 0, "GLSL compilation failed");
        pipeline.set_local_size_xyz(lx, ly, 1);
        check(pipeline.create(code.data(), code.size() * sizeof(uint32_t), {}) == 0, "pipeline creation failed");
    }

    Tensor alloc(int w, int h)
    {
        area(w, h);
        Tensor out(w, h, 4u, &blob);
        check(!out.empty(), "Vulkan allocation failed");
        return out;
    }

    void dispatch(
        ncnn::Pipeline& pipeline, const vector<Tensor>& buffers, std::initializer_list<int> args, int x, int y)
    {
        vector<ncnn::vk_constant_type> constants;
        for (int v : args)
            constants.push_back({ v });
        Tensor grid;
        grid.w = x;
        grid.h = y;
        grid.c = 1;
        cmd.record_pipeline(&pipeline, buffers, constants, grid);
    }

protected:
    Backend(const Device& device)
        : blob(device.gpu), weight_allocator(device.gpu), staging(device.gpu), proj(device.gpu), ops(device.gpu),
          norm(device.gpu), attn(device.gpu), cmd(device.gpu)
    {
        opt.vulkan_device_index = device.gpu->info.device_index();
        opt.use_vulkan_compute = true;
        opt.blob_vkallocator = &blob;
        opt.workspace_vkallocator = &blob;
        opt.staging_vkallocator = &staging;
        opt.use_fp16_storage = opt.use_fp16_packed = opt.use_fp16_arithmetic = false;
        opt.use_bf16_storage = opt.use_bf16_packed = opt.use_fp16_uniform = opt.use_packing_layout = false;
        opt.use_shader_local_memory = true;
        compile(proj, projection_shader, 8, 8);
        compile(ops, ops_shader, 64, 1);
        compile(norm, norm_shader, 64, 1);
        compile(attn, attention_shader, 128, 1);
    }
    Tensor upload_weight(ncnn::Mat m, bool matrix, const string& key)
    {
        if (matrix)
        {
            int k = m.w, n = m.h;
            check(k % 4 == 0 && n % 4 == 0, "unaligned H3 projection: " + key);
            ncnn::Mat packed(k, n);
            check(!packed.empty(), "cannot pack " + key);
            for (int i = 0; i < n; i += 4)
            {
                float* dst = packed.row(i);
                for (int j = 0; j < k; ++j)
                    for (int lane = 0; lane < 4; ++lane)
                        *dst++ = m.row(i + lane)[j];
            }
            m = packed;
        }
        // Upload persistent weights without submitting or resetting the in-flight forward.
        ncnn::VkTransfer transfer(weight_allocator.vkdev);
        auto weight_opt = opt;
        weight_opt.blob_vkallocator = &weight_allocator;
        Tensor w;
        transfer.record_upload(m, w, weight_opt, false);
        check(!w.empty() && transfer.submit_and_wait() == 0, "weight upload failed: " + key);
        return w;
    }
    Tensor point(Op op, const Tensor& a, const Tensor& b, const Tensor& c, int w, int h, int offset = 0)
    {
        Tensor y = alloc(w, h);
        dispatch(ops, { a, b, c, y }, { op, w, h, a.w, offset, b.h }, w, h);
        return y;
    }
    Tensor project(const Tensor& x, const Tensor& w)
    {
        auto y = alloc(w.h, x.h);
        dispatch(proj, { x, w, y }, { x.w, y.w, x.h, 0, 0, 1, 1 }, y.w / 4, (x.h + 3) / 4);
        return y;
    }
    Tensor normalized(const Tensor& x, const Tensor& w, int d, const Tensor& pe)
    {
        auto y = alloc(x.w, x.h);
        dispatch(norm, { x, w.empty() ? x : w, pe.empty() ? x : pe, y }, { x.w, d, !w.empty(), !pe.empty() }, 64 * (x.w / d), x.h);
        return y;
    }
    Tensor attend(const Tensor& q, const Tensor& k, const Tensor& v)
    {
        auto y = alloc(q.w, q.h);
        dispatch(attn, { q, k, v, y }, { q.w, k.h }, q.w, q.h);
        return y;
    }
public:
    void sync()
    {
        check(cmd.submit_and_wait() == 0 && cmd.reset() == 0, "Vulkan submission failed");
    }
    Tensor upload(const ncnn::Mat& m)
    {
        Tensor x;
        cmd.record_clone(m, x, opt);
        check(!x.empty(), "upload failed");
        return x;
    }
    ncnn::Mat download(const Tensor& x)
    {
        ncnn::Mat m;
        cmd.record_clone(x, m, opt);
        sync();
        check(!m.empty(), "download failed");
        return m;
    }
};
#endif

static bool is_bf16(const Tensor& x)
{
#ifdef ANIMA_MOSS_HIP
    return x.bf16;
#else
    (void)x;
    return false;
#endif
}

struct PreparedText
{
    Tensor pe, refined;
    vector<std::pair<Tensor, Tensor>> cross_kv;
    int last_copies = 1;
};

struct StepMods
{
    bool ready = false;
    vector<Tensor> anima_mods;
    Tensor moss_mod, moss_head;
};

class Model : public Backend
{
#ifdef ANIMA_MOSS_HIP
    const HipSafeTensors& file;
#else
    const h3::SafeTensors& file;
#endif
    string prefix;
    std::map<string, Tensor> weights;
    int block_count;

    Tensor weight(const string& key, int rows = 1)
    {
        auto cached = weights.find(key);
        if (cached != weights.end())
            return cached->second;
        auto it = file.tensors.find(prefix + key);
        check(it != file.tensors.end(), "missing " + prefix + key);
        const auto& dims = it->second.shape;
        check(dims.size() == 1 || dims.size() == 2, "invalid weight shape: " + key);
#ifdef ANIMA_MOSS_HIP
        if (it->second.type == HipTensorInfo::I8)
        {
            const string suffix = ".weight";
            check(key.size() > suffix.size() && key.compare(key.size() - suffix.size(), suffix.size(), suffix) == 0,
                  "unexpected INT8 tensor key: " + key);
            string base = prefix + key.substr(0, key.size() - suffix.size());
            return weights.emplace(key, upload_int8_convrot(file, it->second, base)).first->second;
        }
        int w = dims.back(), h = dims.size() == 1 ? 1 : dims.front();
        bool want_bf16 = projection_mode == 2 ||
                         (projection_mode == 1 && rows >= 256 && dims.size() == 2 &&
                          it->second.type == HipTensorInfo::BF16 && dims[1] % 32 == 0 && dims[1] >= 512 && dims[0] >= 512);
        return weights.emplace(key, upload_tensor(file, it->second, w, h, want_bf16)).first->second;
#else
        auto m = read_tensor(file, prefix + key, dims, dims.back(), dims.size() == 1 ? 1 : dims.front());
        return weights.emplace(key, upload_weight(m, dims.size() == 2, key)).first->second;
#endif
    }
    Tensor slice(const Tensor& a, int start, int w, int rows)
    {
        check(start >= 0 && w <= a.w - start && rows <= a.h, "invalid slice");
        return point(Slice, a, a, a, w, rows, start);
    }
    Tensor add(const Tensor& a, const Tensor& b)
    {
        check(b.w == a.w && (b.h == 1 || b.h == a.h), "invalid addition");
        return point(Add, a, b, b, a.w, a.h);
    }
    Tensor residual(const Tensor& x, const Tensor& y, const Tensor& mod, int i)
    {
        check(x.w == y.w && x.h == y.h && mod.h == 1 && mod.w / x.w > i, "invalid residual gate");
        return point(Residual, x, y, mod, x.w, x.h, i * x.w);
    }
    Tensor modulate(const Tensor& x, const Tensor& mod, int i)
    {
        check(mod.h == 1 && mod.w / x.w >= i + 2, "invalid modulation");
        return point(Modulate, x, mod, mod, x.w, x.h, i * x.w);
    }
    Tensor activate(const Tensor& x, Op op)
    {
        return point(op, x, x, x, x.w, x.h);
    }
    Tensor situ(const Tensor& hidden, const Tensor& gate)
    {
        check(hidden.w == gate.w && hidden.h == gate.h, "invalid SiTU inputs");
        return point(Situ, hidden, gate, gate, hidden.w, hidden.h);
    }
    Tensor linear(const Tensor& x, const string& name)
    {
        auto w = weight(name + ".weight", x.h);
        check(x.w == w.w, "projection width mismatch: " + name);
        auto y = project(x, w);
        return has(name + ".bias") ? add(y, weight(name + ".bias")) : y;
    }
    Tensor normalize(const Tensor& x, const string& name = "", int group = 0, const Tensor& pe = {})
    {
        int d = group ? group : x.w;
        check(x.w % d == 0 && (pe.empty() || (pe.w == d && pe.h == x.h)), "invalid normalization layout");
        auto w = name.empty() ? Tensor() : weight(name + ".weight");
        check(name.empty() || (w.w == d && w.h == 1), "invalid norm weight: " + name);
        return normalized(x, w, d, pe);
    }
    Tensor attention(const Tensor& q, const Tensor& k, const Tensor& v, const string& prefix, const Tensor& pe = {})
    {
        check(q.w % 128 == 0 && q.w == k.w && k.w == v.w && k.h == v.h, "invalid attention layout");
        auto qn = normalize(q, prefix + "q_norm", 128, pe);
        auto kn = normalize(k, prefix + "k_norm", 128, pe);
        return attend(qn, kn, v);
    }
    Tensor time_embedding(int d, float t, bool bf16 = false)
    {
#ifdef ANIMA_MOSS_HIP
        auto out = alloc(d, 1, bf16);
        if (bf16)
            embed_time_bf16<<<(d / 2 + 255) / 256, 256>>>(out.bptr(), d / 2, t);
        else
            embed_time<<<(d / 2 + 255) / 256, 256>>>(out.ptr(), d / 2, t);
        hip_check(hipGetLastError());
        return out;
#else
        (void)bf16;
        ncnn::Mat m(d, 1);
        for (int i = 0; i < d / 2; ++i)
        {
            float angle = t * std::exp(-std::log(10000.f) * i / (d / 2));
            m[i] = std::cos(angle);
            m[i + d / 2] = std::sin(angle);
        }
        return upload(m);
#endif
    }
    Tensor rope(int h, int w, int text, bool anima, bool text_only = false)
    {
        int image = text_only ? 0 : area(h, w);
        ncnn::Mat m(128, image + text);
        for (int r = 0; r < m.h; ++r)
        {
            float* dst = m.row(r);
            auto axis = [&](int d, double pos, double theta)
            {
                for (int j = 0; j < d; j += 2)
                {
                    double angle = pos * std::pow(theta, -double(j) / d);
                    *dst++ = float(std::cos(angle));
                    *dst++ = float(std::sin(angle));
                }
            };
            if (anima)
            {
                double theta = 10000 * std::pow(4., 42. / 40.);
                axis(44, 0, 10000);
                axis(42, r / w, theta);
                axis(42, r % w, theta);
            }
            else
            {
                axis(32, 0, 10000);
                axis(32, r < image ? text : r - image, 10000);
                axis(32, r < image ? r / w - (h - 1) * 0.5 : 0, 10000);
                axis(32, r < image ? r % w - (w - 1) * 0.5 : 0, 10000);
            }
        }
        return upload(m);
    }

public:
#ifdef ANIMA_MOSS_HIP
    Model(const HipSafeTensors& weights_file, const Device& device, string p, bool anima, int mode = 0)
        : Backend(device, mode)
        , file(weights_file)
#else
    Model(const h3::SafeTensors& weights_file, const Device& device, string p, bool anima)
        : Backend(device)
        , file(weights_file)
#endif
        , prefix(std::move(p))
    {
        string blocks = prefix + (anima ? "blocks." : "layers.");
        block_count = 0;
        for (const auto& entry : file.tensors)
        {
            if (entry.first.compare(0, blocks.size(), blocks) != 0)
                continue;
            auto end = entry.first.find('.', blocks.size());
            size_t parsed = 0;
            int i = std::stoi(entry.first.substr(blocks.size(), end - blocks.size()), &parsed);
            check(i >= 0 && i < std::numeric_limits<int>::max() && end == blocks.size() + parsed,
                "invalid block index: " + entry.first);
            block_count = std::max(block_count, i + 1);
        }
        check(block_count > 0, "missing denoiser blocks");
#ifdef ANIMA_MOSS_HIP
        preload_weights(anima);
#endif
    }
#ifdef ANIMA_MOSS_HIP
    void preload_weights(bool anima)
    {
        auto starts = [](const string& s, const char* p) { return s.compare(0, std::strlen(p), p) == 0; };
        auto ends = [](const string& s, const char* suf) {
            size_t n = std::strlen(suf);
            return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
        };
        vector<BulkSpec> specs;
        specs.reserve(file.tensors.size());
        for (const auto& entry : file.tensors)
        {
            const string& full = entry.first;
            if (full.compare(0, prefix.size(), prefix) != 0) continue;
            string key = full.substr(prefix.size());
            if (ends(key, ".comfy_quant") || ends(key, ".weight_scale") || ends(key, ".input_scale") ||
                entry.second.type == HipTensorInfo::U8) continue;
            bool keep = anima
                ? (starts(key, "blocks.") || starts(key, "x_embedder.") || starts(key, "t_embedder.") ||
                   starts(key, "t_embedding_norm.") || starts(key, "final_layer."))
                : (starts(key, "layers.") || starts(key, "text_embedder.") || starts(key, "video_embedder.") ||
                   starts(key, "time_embedding.") || starts(key, "shared_block_modulation.") ||
                   starts(key, "video_head_modulation.") || starts(key, "final_norm_video.") ||
                   starts(key, "final_linear_video."));
            if (!keep) continue;
            const auto& info = entry.second;
            const auto& dims = info.shape;
            if (dims.size() != 1 && dims.size() != 2) continue;

            BulkSpec sp;
            sp.key = key;
            sp.info = &info;
            sp.w = dims.back();
            sp.h = dims.size() == 1 ? 1 : dims.front();
            if (info.type == HipTensorInfo::I8)
            {
                check(ends(key, ".weight") && dims.size() == 2, "unexpected INT8 tensor key: " + key);
                string base = prefix + key.substr(0, key.size() - 7);
                int gs = file.parse_convrot_groupsize(base + ".comfy_quant");
                check(sp.w % gs == 0 && sp.w <= 8192 && sp.h % 4 == 0, "unsupported INT8 ConvRot dimensions: " + base);
                auto sc_it = file.tensors.find(base + ".weight_scale");
                check(sc_it != file.tensors.end() && (sc_it->second.elements == 1 || sc_it->second.elements == uint64_t(sp.h)),
                      "invalid INT8 weight_scale: " + base);
                sp.is_i8 = true;
                sp.convrot_gs = gs;
                sp.scale_info = &sc_it->second;
            }
            else if (projection_mode == 2)
            {
                sp.want_bf16 = true;
            }
            else if (projection_mode == 1)
            {
                bool small_rows = key.find("adaln_modulation") != string::npos ||
                                  starts(key, "t_embedder.") || starts(key, "time_embedding.") ||
                                  starts(key, "shared_block_modulation.") || starts(key, "video_head_modulation.") ||
                                  starts(key, "text_embedder.") ||
                                  key.find("cross_attn.k_proj") != string::npos ||
                                  key.find("cross_attn.v_proj") != string::npos;
                sp.want_bf16 = !small_rows && dims.size() == 2 && info.type == HipTensorInfo::BF16 &&
                               dims[1] % 32 == 0 && dims[1] >= 512 && dims[0] >= 512;
            }
            specs.push_back(std::move(sp));
        }
        bulk_upload_weights(file, specs, weights);
    }
    ~Model() { (void)hipStreamSynchronize(nullptr); }
#endif
    bool has(const string& key) const
    {
        return file.tensors.count(prefix + key) != 0;
    }

    Tensor anima(const Tensor& patches, int h, int w, float t, const Tensor& ctx, PreparedText* cache = nullptr,
                 StepMods* step_cache = nullptr)
    {
        auto x = linear(patches, "x_embedder.proj.1");
        auto pe = cache && !cache->pe.empty() ? cache->pe : rope(h, w, 0, true);
        if (cache) cache->pe = pe;
        Tensor lora, embedding;
        if (!step_cache || !step_cache->ready)
        {
            auto step = time_embedding(x.w, t, is_bf16(x));
            lora = linear(activate(linear(step, "t_embedder.1.linear_1"), Silu), "t_embedder.1.linear_2");
            embedding = activate(normalize(step, "t_embedding_norm"), Silu);
            if (step_cache) step_cache->anima_mods.reserve(size_t(block_count) * 3 + 1);
        }
        size_t mod_idx = 0;
        auto modulation = [&](const string& name, int chunks) -> Tensor
        {
            if (step_cache && step_cache->ready)
                return step_cache->anima_mods[mod_idx++];
            auto mod = add(linear(linear(embedding, name + ".1"), name + ".2"), slice(lora, 0, chunks * x.w, 1));
            if (step_cache) step_cache->anima_mods.push_back(mod);
            return mod;
        };
        for (int i = 0; i < block_count; ++i)
        {
            string b = "blocks." + std::to_string(i) + ".";
            for (bool cross : { false, true })
            {
                string att = cross ? "cross_attn" : "self_attn", p = b + att + ".";
                auto mod = modulation(b + "adaln_modulation_" + att, 3);
#ifdef ANIMA_MOSS_HIP
                if (x.bf16)
                {
                    auto y = norm_modulate_bf16(x, {}, mod, 0);
                    Tensor a;
                    if (cross && cache)
                    {
                        if (size_t(i) == cache->cross_kv.size())
                            cache->cross_kv.emplace_back(
                                qk_norm_rope_bf16(linear(ctx, p + "k_proj"), 0, x.w, weight(p + "k_norm.weight"), {}),
                                linear(ctx, p + "v_proj"));
                        auto& kv = cache->cross_kv[i];
                        auto qn = qk_norm_rope_bf16(linear(y, p + "q_proj"), 0, x.w, weight(p + "q_norm.weight"), {});
                        a = attend(qn, kv.first, kv.second, cache->last_copies);
                    }
                    else
                    {
                        auto src = cross ? ctx : y;
                        auto qn = qk_norm_rope_bf16(linear(y, p + "q_proj"), 0, x.w, weight(p + "q_norm.weight"), cross ? Tensor() : pe);
                        auto kn = qk_norm_rope_bf16(linear(src, p + "k_proj"), 0, x.w, weight(p + "k_norm.weight"), cross ? Tensor() : pe);
                        a = attend(qn, kn, linear(src, p + "v_proj"));
                    }
                    if (!has(p + "output_proj.bias"))
                        project_residual_bf16(x, a, weight(p + "output_proj.weight", a.h), mod, 2 * x.w);
                    else
                        x = residual(x, linear(a, p + "output_proj"), mod, 2);
                    continue;
                }
#endif
                auto y = modulate(normalize(x), mod, 0);
                auto src = cross ? ctx : y;
                Tensor a;
#ifdef ANIMA_MOSS_HIP
                if (cross && cache)
                {
                    if (size_t(i) == cache->cross_kv.size())
                        cache->cross_kv.emplace_back(normalize(linear(ctx, p + "k_proj"), p + "k_norm", 128), linear(ctx, p + "v_proj"));
                    auto& kv = cache->cross_kv[i];
                    a = attend(normalize(linear(y, p + "q_proj"), p + "q_norm", 128), kv.first, kv.second, cache->last_copies);
                }
                else
#endif
                    a = attention(linear(y, p + "q_proj"), linear(src, p + "k_proj"), linear(src, p + "v_proj"), p,
                                  cross ? Tensor() : pe);
                x = residual(x, linear(a, p + "output_proj"), mod, 2);
            }
            auto mod = modulation(b + "adaln_modulation_mlp", 3);
#ifdef ANIMA_MOSS_HIP
            if (x.bf16)
            {
                auto y = linear(norm_modulate_bf16(x, {}, mod, 0), b + "mlp.layer1");
                auto act = activate(y, Gelu);
                if (!has(b + "mlp.layer2.bias"))
                    project_residual_bf16(x, act, weight(b + "mlp.layer2.weight", act.h), mod, 2 * x.w);
                else
                    x = residual(x, linear(act, b + "mlp.layer2"), mod, 2);
                if (!cache) sync();
                continue;
            }
#endif
            auto y = linear(modulate(normalize(x), mod, 0), b + "mlp.layer1");
            x = residual(x, linear(activate(y, Gelu), b + "mlp.layer2"), mod, 2);
            if (!cache) sync();
        }
        auto final_mod = modulation("final_layer.adaln_modulation", 2);
        if (step_cache) step_cache->ready = true;
#ifdef ANIMA_MOSS_HIP
        if (x.bf16)
            return linear(norm_modulate_bf16(x, {}, final_mod, 0), "final_layer.linear");
#endif
        return linear(modulate(normalize(x), final_mod, 0), "final_layer.linear");
    }

    Tensor refine_moss_text(int width, int h, int w, const Tensor& ctx)
    {
        auto txt = linear(ctx, "text_embedder.proj");
        check(txt.w == width, "image/text width mismatch");
        auto text_pe = rope(h, w, txt.h, false, true);
        for (int i = 0; i < 2; ++i)
        {
            string b = "text_embedder.blocks." + std::to_string(i) + ".";
            auto qkv = linear(normalize(txt, b + "norm1"), b + "qkv");
            auto a = attention(
                slice(qkv, 0, width, txt.h), slice(qkv, width, width, txt.h), slice(qkv, 2 * width, width, txt.h), b, text_pe);
            txt = add(txt, linear(a, b + "proj"));
            auto y = normalize(txt, b + "norm2");
            txt = add(txt, linear(situ(linear(y, b + "ffn_up"), linear(y, b + "ffn_gate")), b + "ffn_down"));
        }
        return txt;
    }

    Tensor moss(const Tensor& patches, int h, int w, float t, const Tensor& ctx, PreparedText* cache = nullptr,
                StepMods* step_cache = nullptr)
    {
        auto x = linear(patches, "video_embedder");
        auto txt = cache && !cache->refined.empty() ? cache->refined : refine_moss_text(x.w, h, w, ctx);
        auto pe = cache && !cache->pe.empty() ? cache->pe : rope(h, w, txt.h, false);
        if (cache) { cache->refined = txt; cache->pe = pe; }
        x = point(Join, x, txt, txt, x.w, x.h + txt.h, x.h);
        Tensor mod, head;
        if (step_cache && step_cache->ready)
        {
            mod = step_cache->moss_mod;
            head = step_cache->moss_head;
        }
        else
        {
            auto vec = linear(activate(linear(time_embedding(256, t * 1000, is_bf16(x)), "time_embedding.0"), Silu), "time_embedding.2");
            mod = linear(vec, "shared_block_modulation");
            head = linear(vec, "video_head_modulation");
            if (step_cache) { step_cache->moss_mod = mod; step_cache->moss_head = head; step_cache->ready = true; }
        }
        for (int i = 0; i < block_count; ++i)
        {
            string b = "layers." + std::to_string(i) + ".", p = b + "proj.";
#ifdef ANIMA_MOSS_HIP
            if (x.bf16 && has(p + "qkv.weight") && !has(p + "qkv.bias") && !has(p + "o.bias") &&
                !has(p + "ffn_up_gate.bias") && !has(p + "ffn_down.bias"))
            {
                Tensor qn, kn, v;
                rms_adaln_qkv_norm_rope_bf16(x, weight(b + "norm1.weight"), mod, 0, weight(p + "qkv.weight", x.h),
                                             weight(b + "q_norm.weight"), weight(b + "k_norm.weight"), pe, qn, kn, v);
                auto a = attend(qn, kn, v);
                project_residual_bf16(x, a, weight(p + "o.weight", x.h), mod, 2 * x.w);
                rms_adaln_situ_ffn_residual_bf16(x, weight(b + "norm2.weight"), mod, 3 * x.w,
                                                 weight(p + "ffn_up_gate.weight", x.h),
                                                 weight(p + "ffn_down.weight", x.h), 5 * x.w);
                if (!cache) sync();
                continue;
            }
#endif
            auto y = modulate(normalize(x, b + "norm1"), mod, 0);
            Tensor q, k, v;
            if (has(p + "qkv.weight"))
            {
                auto qkv = linear(y, p + "qkv");
                q = slice(qkv, 0, x.w, x.h);
                k = slice(qkv, x.w, x.w, x.h);
                v = slice(qkv, 2 * x.w, x.w, x.h);
            }
            else
            {
                q = linear(y, p + "q");
                k = linear(y, p + "k");
                v = linear(y, p + "v");
            }
            x = residual(x, linear(attention(q, k, v, b, pe), p + "o"), mod, 2);
            auto up = linear(modulate(normalize(x, b + "norm2"), mod, 3), p + "ffn_up_gate");
            auto act = situ(slice(up, 0, up.w / 2, up.h), slice(up, up.w / 2, up.w / 2, up.h));
            x = residual(x, linear(act, p + "ffn_down"), mod, 5);
            if (!cache) sync();
        }
#ifdef ANIMA_MOSS_HIP
        if (x.bf16)
            return linear(norm_modulate_bf16(slice(x, 0, x.w, h * w), weight("final_norm_video.weight"), head, 0), "final_linear_video");
#endif
        return linear(modulate(normalize(slice(x, 0, x.w, h * w), "final_norm_video"), head, 0), "final_linear_video");
    }

#ifdef ANIMA_MOSS_HIP
    // Batched B=2 CFG forward for Anima in native BF16: halves all weight reads and launches.
    void anima_cfg2_bf16(const Tensor& patches, int h, int w, float t, const Tensor (&ctx)[2],
                         PreparedText (&cache)[2], Tensor (&pred)[2])
    {
        const int img = patches.h;
        auto x0 = linear(patches, "x_embedder.proj.1");
        auto x = alloc(x0.w, 2 * img, true);
        copy_rows(x, 0, x0, 0, img);
        copy_rows(x, img, x0, 0, img);
        auto pe = !cache[0].pe.empty() ? cache[0].pe : rope(h, w, 0, true);
        cache[0].pe = pe;
        auto step = time_embedding(x.w, t, true);
        auto lora = linear(activate(linear(step, "t_embedder.1.linear_1"), Silu), "t_embedder.1.linear_2");
        auto embedding = activate(normalize(step, "t_embedding_norm"), Silu);
        auto modulation = [&](const string& name, int chunks) {
            return add(linear(linear(embedding, name + ".1"), name + ".2"), slice(lora, 0, chunks * x.w, 1));
        };
        for (int i = 0; i < block_count; ++i)
        {
            string b = "blocks." + std::to_string(i) + ".";
            // Self-attention (batched GEMMs/norms across 2*img rows; per-batch SDPA)
            {
                string p = b + "self_attn.";
                auto mod = modulation(b + "adaln_modulation_self_attn", 3);
                auto y = norm_modulate_bf16(x, {}, mod, 0);
                auto qn = qk_norm_rope_bf16(linear(y, p + "q_proj"), 0, x.w, weight(p + "q_norm.weight"), pe);
                auto kn = qk_norm_rope_bf16(linear(y, p + "k_proj"), 0, x.w, weight(p + "k_norm.weight"), pe);
                auto v = linear(y, p + "v_proj");
                auto a = alloc(x.w, 2 * img, true);
                for (int j = 0; j < 2; ++j)
                {
                    auto aj = row_view(a, j * img, img);
                    attend_into(row_view(qn, j * img, img), row_view(kn, j * img, img), row_view(v, j * img, img), aj);
                }
                if (!has(p + "output_proj.bias"))
                    project_residual_bf16(x, a, weight(p + "output_proj.weight", a.h), mod, 2 * x.w);
                else
                    x = residual(x, linear(a, p + "output_proj"), mod, 2);
            }
            // Cross-attention (batched Q/O across 2*img rows; per-batch cached KV cross-attn)
            {
                string p = b + "cross_attn.";
                auto mod = modulation(b + "adaln_modulation_cross_attn", 3);
                auto y = norm_modulate_bf16(x, {}, mod, 0);
                auto qn = qk_norm_rope_bf16(linear(y, p + "q_proj"), 0, x.w, weight(p + "q_norm.weight"), {});
                auto a = alloc(x.w, 2 * img, true);
                for (int j = 0; j < 2; ++j)
                {
                    if (size_t(i) == cache[j].cross_kv.size())
                        cache[j].cross_kv.emplace_back(
                            qk_norm_rope_bf16(linear(ctx[j], p + "k_proj"), 0, x.w, weight(p + "k_norm.weight"), {}),
                            linear(ctx[j], p + "v_proj"));
                    auto& kv = cache[j].cross_kv[i];
                    auto aj = row_view(a, j * img, img);
                    attend_into(row_view(qn, j * img, img), kv.first, kv.second, aj, cache[j].last_copies);
                }
                if (!has(p + "output_proj.bias"))
                    project_residual_bf16(x, a, weight(p + "output_proj.weight", a.h), mod, 2 * x.w);
                else
                    x = residual(x, linear(a, p + "output_proj"), mod, 2);
            }
            // MLP (fully batched across 2*img rows)
            {
                auto mod = modulation(b + "adaln_modulation_mlp", 3);
                auto y = linear(norm_modulate_bf16(x, {}, mod, 0), b + "mlp.layer1");
                auto act = activate(y, Gelu);
                if (!has(b + "mlp.layer2.bias"))
                    project_residual_bf16(x, act, weight(b + "mlp.layer2.weight", act.h), mod, 2 * x.w);
                else
                    x = residual(x, linear(act, b + "mlp.layer2"), mod, 2);
            }
        }
        auto final_mod = modulation("final_layer.adaln_modulation", 2);
        auto out = linear(norm_modulate_bf16(x, {}, final_mod, 0), "final_layer.linear");
        pred[0] = row_view(out, 0, img);
        pred[1] = row_view(out, img, img);
    }

    // Batched B=2 CFG forward for MOSS in native BF16 / INT8 ConvRot: stacks [img+txt0; img+txt1].
    void moss_cfg2_bf16(const Tensor& patches, int h, int w, float t, const Tensor (&ctx)[2],
                        PreparedText (&cache)[2], Tensor (&pred)[2])
    {
        const int img = h * w;
        auto img_emb = linear(patches, "video_embedder");
        for (int j = 0; j < 2; ++j)
            if (cache[j].refined.empty())
                cache[j].refined = refine_moss_text(img_emb.w, h, w, ctx[j]);
        const int n0 = img + cache[0].refined.h, n1 = img + cache[1].refined.h, total = n0 + n1;
        if (cache[0].pe.empty())
        {
            auto pe0 = rope(h, w, cache[0].refined.h, false);
            auto pe1 = rope(h, w, cache[1].refined.h, false);
            cache[0].pe = alloc(128, total, false);
            copy_rows(cache[0].pe, 0, pe0, 0, n0);
            copy_rows(cache[0].pe, n0, pe1, 0, n1);
        }
        auto x = alloc(img_emb.w, total, true);
        copy_rows(x, 0, img_emb, 0, img);
        copy_rows(x, img, cache[0].refined, 0, cache[0].refined.h);
        copy_rows(x, n0, img_emb, 0, img);
        copy_rows(x, n0 + img, cache[1].refined, 0, cache[1].refined.h);
        auto vec = linear(activate(linear(time_embedding(256, t * 1000, true), "time_embedding.0"), Silu), "time_embedding.2");
        auto mod = linear(vec, "shared_block_modulation");
        auto head = linear(vec, "video_head_modulation");
        for (int i = 0; i < block_count; ++i)
        {
            string b = "layers." + std::to_string(i) + ".", p = b + "proj.";
            Tensor qn, kn, v;
            rms_adaln_qkv_norm_rope_bf16(x, weight(b + "norm1.weight"), mod, 0, weight(p + "qkv.weight", x.h),
                                         weight(b + "q_norm.weight"), weight(b + "k_norm.weight"), cache[0].pe, qn, kn, v);
            auto a = alloc(x.w, total, true);
            {
                auto a0 = row_view(a, 0, n0), a1 = row_view(a, n0, n1);
                attend_into(row_view(qn, 0, n0), row_view(kn, 0, n0), row_view(v, 0, n0), a0);
                attend_into(row_view(qn, n0, n1), row_view(kn, n0, n1), row_view(v, n0, n1), a1);
            }
            project_residual_bf16(x, a, weight(p + "o.weight", x.h), mod, 2 * x.w);
            rms_adaln_situ_ffn_residual_bf16(x, weight(b + "norm2.weight"), mod, 3 * x.w,
                                             weight(p + "ffn_up_gate.weight", x.h),
                                             weight(p + "ffn_down.weight", x.h), 5 * x.w);
        }
        auto img_out = alloc(x.w, 2 * img, true);
        copy_rows(img_out, 0, x, 0, img);
        copy_rows(img_out, img, x, n0, img);
        auto out = linear(norm_modulate_bf16(img_out, weight("final_norm_video.weight"), head, 0), "final_linear_video");
        pred[0] = row_view(out, 0, img);
        pred[1] = row_view(out, img, img);
    }

    vector<float> sample(bool anima_model, int side, const vector<float>& noise, const vector<float> (&ctx)[2],
                         const vector<float>& sigmas, float cfg)
    {
        const bool bf16 = projection_mode == 2;
        const bool moss_fused = !anima_model && has("layers.0.proj.qkv.weight") && !has("layers.0.proj.qkv.bias");
        int c = anima_model ? 16 : 128, patch = anima_model ? 2 : 1, dim = anima_model ? 1024 : 4096;
        int grid = side / patch, size = area(side, side);
        check(size_t(area(size, c)) == noise.size() && side % patch == 0, "invalid sampling latent");
        auto x = upload(ncnn::Mat(size, c, const_cast<float*>(noise.data())));
        Tensor text[2];
        PreparedText cache[2];
        for (int j = 0; j < 2; ++j) {
            check(!ctx[j].empty() && ctx[j].size() % dim == 0 && ctx[j].size() <= INT_MAX, "invalid conditioning");
            int rows = int(ctx[j].size() / dim), unique = rows;
            // Anima pads the adapter output with identical rows. Keep their softmax multiplicity.
            if (anima_model)
                while (unique > 1 && std::equal(ctx[j].end() - dim, ctx[j].end(), ctx[j].begin() + (unique - 2) * dim))
                    --unique;
            cache[j].last_copies = rows - unique + 1;
            ncnn::Mat host_ctx(dim, unique, const_cast<float*>(ctx[j].data()));
            text[j] = bf16 ? upload_as_bf16(host_ctx) : upload(host_ctx);
        }
        auto packed = alloc((c + anima_model) * patch * patch, area(grid, grid), bf16);
        int n = area(packed.w, packed.h);
        for (size_t i = 0; i + 1 < sigmas.size(); ++i)
        {
            if (bf16)
                pack_latent_k<hip_bfloat16><<<(n - 1) / 256 + 1, 256>>>(x.ptr(), packed.bptr(), side, patch, c, n);
            else
                pack_latent_k<float><<<(n - 1) / 256 + 1, 256>>>(x.ptr(), packed.ptr(), side, patch, c, n);
            hip_check(hipGetLastError());
            Tensor pred[2];
            if (bf16 && (anima_model || moss_fused))
            {
                if (anima_model) anima_cfg2_bf16(packed, grid, grid, sigmas[i], text, cache, pred);
                else moss_cfg2_bf16(packed, grid, grid, sigmas[i], text, cache, pred);
            }
            else
            {
                StepMods step_mods;
                for (int j = 0; j < 2; ++j)
                    pred[j] = anima_model ? anima(packed, grid, grid, sigmas[i], text[j], &cache[j], &step_mods) :
                                            moss(packed, grid, grid, sigmas[i], text[j], &cache[j], &step_mods);
            }
            if (bf16)
                euler_cfg_k<hip_bfloat16><<<(size * c - 1) / 256 + 1, 256>>>(
                    x.ptr(), pred[0].bptr(), pred[1].bptr(), side, patch, c, sigmas[i], sigmas[i + 1] - sigmas[i], cfg, size * c);
            else
                euler_cfg_k<float><<<(size * c - 1) / 256 + 1, 256>>>(
                    x.ptr(), pred[0].ptr(), pred[1].ptr(), side, patch, c, sigmas[i], sigmas[i + 1] - sigmas[i], cfg, size * c);
            hip_check(hipGetLastError());
        }
        auto host = download(x);
        return vector<float>((const float*)host.data, (const float*)host.data + size * c);
    }
#endif
};

template<typename FileT>
static string weight_prefix(const FileT& weights, bool anima)
{
    for (const string& p : { string(""), string("net."), string("model.diffusion_model.") })
        if (weights.tensors.count(p + (anima ? "blocks.0.mlp.layer1.weight" : "layers.0.proj.o.weight")))
            return p;
    throw std::runtime_error("missing denoiser weights");
}

#ifdef ANIMA_MOSS_HIP
vector<float> native::sample(const string& kind, const string& path, int side, const vector<float>& noise,
                             const vector<float> (&ctx)[2], const vector<float>& sigmas, float cfg,
                             const string& precision)
{
    HipSafeTensors weights(path);
    Device dev;
    bool anima = kind == "anima";
    int mode = (precision == "bf16" || precision == "auto") ? 2 : (precision == "bf16x2" ? 1 : 0);
    Model model(weights, dev, weight_prefix(weights, anima), anima, mode);
    return model.sample(anima, side, noise, ctx, sigmas, cfg);
}
#endif

static void run_input(Model& model, bool anima, const char* input_path, const char* output_path, int runs,
                      bool bf16 = false)
{
    string error;
    h3::SafeTensors input(error, input_path);
    check(error.empty(), error);
    const auto& dims = input.tensors.at("latent").shape;
    int channels = anima ? 16 : 128, patch = anima ? 2 : 1;
    check(dims.size() == (anima ? 5 : 4) && dims[0] == 1 && dims[1] == channels && (!anima || dims[2] == 1),
        "expected one native image latent");
    int h = dims[dims.size() - 2], w = dims.back(), size = area(w, h);
    auto latent = read_tensor(input, "latent", dims, size, channels);
    int ph = (h - 1) / patch + 1, pw = (w - 1) / patch + 1;
    const auto& cs = input.tensors.at("context").shape;
    check(cs.size() == 3 && cs[0] == 1, "expected context [1, tokens, width]");
    auto context = read_tensor(input, "context", cs, cs[2], cs[1]);
    float t = read_tensor(input, "timestep", { 1 }, 1, 1)[0];
    vector<double> samples;
    ncnn::Mat output(size, channels);
    check(!output.empty(), "output allocation failed");
    for (int i = 0; i <= runs; ++i)
    {
        auto start = std::chrono::steady_clock::now();
        ncnn::Mat packed((channels + int(anima)) * patch * patch, area(pw, ph));
        check(!packed.empty(), "patch allocation failed");
        packed.fill(0.f);
        for (int r = 0; r < packed.h; ++r)
            for (int c = 0; c < channels; ++c)
                for (int y = 0; y < patch; ++y)
                    for (int x = 0; x < patch; ++x)
                        packed.row(r)[(c * patch + y) * patch + x]
                            = latent.row(c)[((r / pw * patch + y) % h) * w + (r % pw * patch + x) % w];
#ifdef ANIMA_MOSS_HIP
        auto a = bf16 ? model.upload_as_bf16(packed) : model.upload(packed);
        auto b = bf16 ? model.upload_as_bf16(context) : model.upload(context);
#else
        (void)bf16;
        auto a = model.upload(packed), b = model.upload(context);
#endif
        auto out = model.download(anima ? model.anima(a, ph, pw, t, b) : model.moss(a, h, w, t, b));
        check(out.w == channels * patch * patch && out.h == packed.h, "wrong denoiser output shape");
        for (int c = 0; c < channels; ++c)
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x)
                    output.row(c)[y * w + x]
                        = out.row(y / patch * pw + x / patch)[((y % patch) * patch + x % patch) * channels + c];
        auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        if (i)
            samples.push_back(ms);
        else if (runs)
            std::cout << "cold_ms=" << ms << std::endl;
    }
    if (runs)
    {
        std::sort(samples.begin(), samples.end());
        std::cout << "median_ms=" << (samples[(runs - 1) / 2] + samples[runs / 2]) / 2 << std::endl;
    }
    std::ofstream out(output_path, std::ios::binary);
    out.write(static_cast<const char*>(output.data), size_t(size) * channels * sizeof(float));
    out.close();
    check(bool(out), "cannot write output");
}

static void run(int argc, char** argv)
{
    const string kind = argv[1];
    bool anima = kind == "anima";
    check(anima || kind == "moss", "expected anima or moss");
    bool stream = string(argv[5]) == "--stream";
    int runs = stream ? 0 : std::stoi(argv[5]);
    check(stream || runs > 0, "expected at least one measured step");
    bool bf16 = argc == 7 && string(argv[6]) == "--bf16";
    check(argc == 6 || bf16, "unexpected extra argument");
    Device dev;
#ifdef ANIMA_MOSS_HIP
    HipSafeTensors weights(argv[2]);
    Model model(weights, dev, weight_prefix(weights, anima), anima, bf16 ? 2 : 0);
#else
    check(!bf16, "--bf16 is only supported on the HIP runner");
    string error;
    h3::SafeTensors weights(error, argv[2]);
    check(error.empty(), error);
    Model model(weights, dev, weight_prefix(weights, anima), anima);
#endif
    std::cout << "device=" << dev.name() << std::endl;
    if (!stream)
        return run_input(model, anima, argv[3], argv[4], runs, bf16);
    string line;
    while (std::getline(std::cin, line))
    {
        check(line == "step", "expected step");
        run_input(model, anima, argv[3], argv[4], 0, bf16);
        std::cout << "done" << std::endl;
    }
}

int main(int argc, char** argv)
{
#ifdef ANIMA_MOSS_PIPELINE
    if (argc > 1 && string(argv[1]) == "generate")
    {
        try { return native::generate(argc, argv); }
        catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
    }
#endif
    if (argc != 6 && argc != 7)
    {
        std::cerr << "denoise anima|moss weights.safetensors inputs.safetensors output.f32 repeats|--stream [--bf16]\n";
        return 2;
    }
    int status = 0;
    try
    {
        run(argc, argv);
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        status = 1;
    }
    return status;
}
