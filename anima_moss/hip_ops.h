#pragma once
#include "h3_kernels.h"
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>
#include <memory>
#include <string_view>
#include <tuple>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

static void hip_check(hipError_t status)
{
    if (status != hipSuccess)
        throw std::runtime_error(hipGetErrorString(status));
}

static void blas_check(hipblasStatus_t status)
{
    if (status != HIPBLAS_STATUS_SUCCESS)
        throw std::runtime_error("hipBLAS error " + std::to_string(status));
}

struct MappedFile
{
    const uint8_t* base = nullptr;
    size_t size = 0;
#ifdef _WIN32
    HANDLE file = INVALID_HANDLE_VALUE, mapping = nullptr;
    explicit MappedFile(const string& path)
    {
        int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        if (wlen <= 0) return;
        std::wstring wide(wlen, L'\0');
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wide.data(), wlen);
        file = CreateFileW(wide.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (file == INVALID_HANDLE_VALUE) return;
        LARGE_INTEGER fsz{};
        if (!GetFileSizeEx(file, &fsz) || fsz.QuadPart <= 0) return;
        mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mapping) return;
        base = static_cast<const uint8_t*>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0));
        if (base) size = static_cast<size_t>(fsz.QuadPart);
    }
    ~MappedFile()
    {
        if (base) UnmapViewOfFile(base);
        if (mapping) CloseHandle(mapping);
        if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
    }
#else
    explicit MappedFile(const string&) {}
#endif
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    const void* view(uint64_t offset, size_t bytes) const
    {
        return (base && offset <= size && bytes <= size - offset) ? (base + offset) : nullptr;
    }
};

struct HipTensorInfo
{
    enum Type { F32, F16, BF16, I8, U8 } type = F32;
    vector<int> shape;
    uint64_t offset = 0;
    uint64_t elements = 0;
    uint64_t bytes = 0;
};

// Self-contained safetensors reader supporting F32/F16/BF16/I8/U8 and .comfy_quant JSON.
class HipSafeTensors
{
    MappedFile mapped;
    mutable std::ifstream fallback;

    struct Json
    {
        const char* p;
        const char* end;
        void ws() { while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p; }
        bool eat(char c) { ws(); if (p < end && *p == c) { ++p; return true; } return false; }
        void expect(char c) { check(eat(c), string("invalid safetensors JSON: expected ") + c); }
        string str()
        {
            expect('"');
            string out;
            while (p < end && *p != '"')
            {
                char c = *p++;
                if (c == '\\')
                {
                    check(p < end, "truncated JSON escape");
                    char e = *p++;
                    if (e == '"' || e == '\\' || e == '/') out.push_back(e);
                    else if (e == 'b') out.push_back('\b');
                    else if (e == 'f') out.push_back('\f');
                    else if (e == 'n') out.push_back('\n');
                    else if (e == 'r') out.push_back('\r');
                    else if (e == 't') out.push_back('\t');
                    else if (e == 'u')
                    {
                        check(end - p >= 4, "invalid JSON unicode escape");
                        unsigned code = 0;
                        auto res = std::from_chars(p, p + 4, code, 16);
                        check(res.ec == std::errc() && res.ptr == p + 4, "invalid hex escape");
                        p += 4;
                        if (code < 0x80) out.push_back(char(code));
                        else if (code < 0x800) { out.push_back(char(0xc0 | (code >> 6))); out.push_back(char(0x80 | (code & 63))); }
                        else { out.push_back(char(0xe0 | (code >> 12))); out.push_back(char(0x80 | ((code >> 6) & 63))); out.push_back(char(0x80 | (code & 63))); }
                    }
                    else throw std::runtime_error("unsupported JSON escape");
                }
                else out.push_back(c);
            }
            expect('"');
            return out;
        }
        uint64_t u64()
        {
            ws();
            uint64_t v = 0;
            auto res = std::from_chars(p, end, v);
            check(res.ec == std::errc(), "invalid JSON integer");
            p = res.ptr;
            return v;
        }
        bool boolean()
        {
            ws();
            if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) { p += 4; return true; }
            if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) { p += 5; return false; }
            throw std::runtime_error("invalid JSON boolean");
        }
        void skip()
        {
            ws();
            check(p < end, "unexpected end of JSON");
            if (*p == '"') { (void)str(); return; }
            if (*p == '{') { ++p; if (!eat('}')) { do { (void)str(); expect(':'); skip(); } while (eat(',')); expect('}'); } return; }
            if (*p == '[') { ++p; if (!eat(']')) { do { skip(); } while (eat(',')); expect(']'); } return; }
            while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') ++p;
        }
    };

public:
    std::map<string, HipTensorInfo> tensors;

    explicit HipSafeTensors(const string& path) : mapped(path)
    {
        uint64_t hlen = 0, file_size = 0;
        string header;
        if (mapped.base && mapped.size >= 8)
        {
            file_size = mapped.size;
            std::memcpy(&hlen, mapped.base, 8);
            check(hlen > 0 && hlen <= 100000000 && hlen <= file_size - 8, "invalid safetensors header: " + path);
            header.assign(reinterpret_cast<const char*>(mapped.base + 8), size_t(hlen));
        }
        else
        {
            fallback.open(path, std::ios::binary | std::ios::ate);
            check(bool(fallback), "cannot open safetensors: " + path);
            file_size = uint64_t(fallback.tellg());
            check(file_size >= 8, "invalid safetensors file: " + path);
            fallback.seekg(0);
            check(bool(fallback.read(reinterpret_cast<char*>(&hlen), 8)) && hlen > 0 && hlen <= 100000000 && hlen <= file_size - 8,
                  "invalid safetensors header: " + path);
            header.resize(size_t(hlen));
            check(bool(fallback.read(header.data(), std::streamsize(hlen))), "cannot read header: " + path);
        }
        uint64_t data_base = 8 + hlen, payload = file_size - data_base;
        Json j{header.data(), header.data() + header.size()};
        j.expect('{');
        if (!j.eat('}'))
        {
            do
            {
                string key = j.str();
                j.expect(':');
                if (key == "__metadata__") { j.skip(); continue; }
                HipTensorInfo info;
                bool has_dtype = false, has_shape = false, has_off = false;
                uint64_t start = 0, end_off = 0;
                j.expect('{');
                if (!j.eat('}'))
                {
                    do
                    {
                        string field = j.str();
                        j.expect(':');
                        if (field == "dtype")
                        {
                            string dt = j.str();
                            if (dt == "F32") info.type = HipTensorInfo::F32;
                            else if (dt == "F16") info.type = HipTensorInfo::F16;
                            else if (dt == "BF16") info.type = HipTensorInfo::BF16;
                            else if (dt == "I8") info.type = HipTensorInfo::I8;
                            else if (dt == "U8") info.type = HipTensorInfo::U8;
                            else throw std::runtime_error("unsupported safetensors dtype " + dt + " for " + key);
                            has_dtype = true;
                        }
                        else if (field == "shape")
                        {
                            j.expect('[');
                            if (!j.eat(']'))
                            {
                                do
                                {
                                    uint64_t d = j.u64();
                                    check(d <= uint64_t(std::numeric_limits<int>::max()), "shape overflow: " + key);
                                    info.shape.push_back(int(d));
                                } while (j.eat(','));
                                j.expect(']');
                            }
                            has_shape = true;
                        }
                        else if (field == "data_offsets")
                        {
                            j.expect('[');
                            start = j.u64();
                            j.expect(',');
                            end_off = j.u64();
                            j.expect(']');
                            has_off = true;
                        }
                        else j.skip();
                    } while (j.eat(','));
                    j.expect('}');
                }
                check(has_dtype && has_shape && has_off && start <= end_off && end_off <= payload, "invalid tensor entry: " + key);
                size_t elem_size = info.type == HipTensorInfo::F32 ? 4 :
                                   (info.type == HipTensorInfo::I8 || info.type == HipTensorInfo::U8 ? 1 : 2);
                uint64_t elems = 1;
                for (int d : info.shape)
                {
                    check(d >= 0 && (!d || elems <= UINT64_MAX / uint64_t(d)), "element overflow: " + key);
                    elems *= uint64_t(d);
                }
                check(elems <= UINT64_MAX / elem_size && elems * elem_size == end_off - start, "tensor size mismatch: " + key);
                info.offset = data_base + start;
                info.elements = elems;
                info.bytes = end_off - start;
                check(tensors.emplace(std::move(key), std::move(info)).second, "duplicate tensor in safetensors");
            } while (j.eat(','));
            j.expect('}');
        }
    }

    const void* view(const HipTensorInfo& info) const { return mapped.view(info.offset, size_t(info.bytes)); }

    void read_raw(const HipTensorInfo& info, void* dst) const
    {
        if (const void* p = view(info)) { std::memcpy(dst, p, size_t(info.bytes)); return; }
        fallback.seekg(std::streamoff(info.offset));
        check(bool(fallback.read(static_cast<char*>(dst), std::streamsize(info.bytes))), "cannot read safetensors bytes");
    }

    int parse_convrot_groupsize(const string& quant_key) const
    {
        auto it = tensors.find(quant_key);
        check(it != tensors.end() && it->second.type == HipTensorInfo::U8 && it->second.bytes > 0 && it->second.bytes <= 4096,
              "missing or invalid comfy_quant metadata: " + quant_key);
        string text(size_t(it->second.bytes), '\0');
        read_raw(it->second, text.data());
        Json j{text.data(), text.data() + text.size()};
        string fmt;
        bool convrot = false;
        int gs = 0;
        j.expect('{');
        if (!j.eat('}'))
        {
            do
            {
                string k = j.str();
                j.expect(':');
                if (k == "format") fmt = j.str();
                else if (k == "convrot") convrot = j.boolean();
                else if (k == "convrot_groupsize") gs = int(j.u64());
                else j.skip();
            } while (j.eat(','));
            j.expect('}');
        }
        check(fmt == "int8_tensorwise" && convrot && gs == 256,
              "unsupported quantization metadata in " + quant_key + ": " + text);
        return gs;
    }
};

struct Device
{
    hipDeviceProp_t props;
    Device()
    {
        int id;
        hip_check(hipGetDevice(&id));
        hip_check(hipGetDeviceProperties(&props, id));
        check(props.warpSize == 32, "this runner requires a wave32 HIP device");
    }
    const char* name() const { return props.name; }
};

struct Tensor
{
    int w = 0, h = 0;
    std::shared_ptr<void> data;
    bool bf16 = false;
    bool i8 = false;
    int convrot_groupsize = 0;
    std::shared_ptr<void> scale;
    int scale_count = 0;
    bool empty() const { return !data; }
    float* ptr() const { return static_cast<float*>(data.get()); }
    hip_bfloat16* bptr() const { return static_cast<hip_bfloat16*>(data.get()); }
    int8_t* i8ptr() const { return static_cast<int8_t*>(data.get()); }
    float* sptr() const { return static_cast<float*>(scale.get()); }
};

__device__ __forceinline__ float wave_sum(float v)
{
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ float wave_max(float v)
{
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

__device__ __forceinline__ float fwht256_block(float v, float* smem, int tid)
{
    smem[tid] = v;
    __syncthreads();
    #pragma unroll
    for (int s = 1; s < 256; s <<= 2)
    {
        int lane = (tid / s) & 3;
        int base = tid - lane * s;
        float a = smem[base], b = smem[base + s], c = smem[base + 2 * s], d = smem[base + 3 * s];
        float sum = a + b + c + d;
        float out = sum - 2.f * (lane == 0 ? d : (lane == 1 ? c : (lane == 2 ? b : a)));
        __syncthreads();
        smem[tid] = out;
        __syncthreads();
    }
    return smem[tid] * 0.0625f;
}

static __global__ void split_bf16(const float* x, hip_bfloat16* hi, hip_bfloat16* lo, int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    hip_bfloat16 rounded(x[i]);
    hi[i] = rounded;
    lo[i] = hip_bfloat16(x[i] - float(rounded));
}

static __global__ void f32_to_bf16(const float* x, hip_bfloat16* y, int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) y[i] = hip_bfloat16(x[i]);
}

static __global__ void bf16_to_f32(const hip_bfloat16* x, float* y, int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) y[i] = float(x[i]);
}

static __global__ void f16_to_f32(const uint16_t* x, float* y, int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) y[i] = __half2float(*reinterpret_cast<const __half*>(x + i));
}

static __global__ void f16_to_bf16(const uint16_t* x, hip_bfloat16* y, int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) y[i] = hip_bfloat16(__half2float(*reinterpret_cast<const __half*>(x + i)));
}

static __global__ void embed_time(float* out, int half, float t)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= half) return;
    float angle = t * expf(-9.210340371976184f * i / half);
    out[i] = cosf(angle);
    out[half + i] = sinf(angle);
}

static __global__ void embed_time_bf16(hip_bfloat16* out, int half, float t)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= half) return;
    float angle = t * expf(-9.210340371976184f * i / half);
    out[i] = hip_bfloat16(cosf(angle));
    out[half + i] = hip_bfloat16(sinf(angle));
}

template<typename OutT>
static __global__ void pack_latent_k(const float* x, OutT* packed, int side, int patch, int channels, int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int width = (channels + (patch == 2)) * patch * patch;
    int pos = i / width, feature = i % width, c = feature / (patch * patch);
    int y = pos / (side / patch) * patch + feature / patch % patch;
    int col = pos % (side / patch) * patch + feature % patch;
    packed[i] = OutT(c == channels ? 0.f : x[(c * side + y) * side + col]);
}

template<typename PredT>
static __global__ void euler_cfg_k(float* x, const PredT* cond, const PredT* uncond, int side, int patch,
                                   int channels, float sigma, float dt, float cfg, int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int col = i % side, y = i / side % side, c = i / (side * side);
    int token = (y / patch) * (side / patch) + col / patch;
    int j = ((token * patch + y % patch) * patch + col % patch) * channels + c;
    // Keep the stock sampler's FP32 operation boundaries (CFG combines denoised estimates).
    float a = x[i] - __fmul_rn(sigma, float(cond[j])), b = x[i] - __fmul_rn(sigma, float(uncond[j]));
    float denoised = b + __fmul_rn(a - b, cfg);
    x[i] += __fmul_rn((x[i] - denoised) / sigma, dt);
}

static __global__ void point_kernel(Op op, const float* a, const float* b, const float* c, float* y,
                                    int width, int count, int stride, int offset, int b_rows)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int x = i % width, r = i / width;
    switch (op)
    {
    case Add: y[i] = a[i] + b[(r % b_rows) * width + x]; break;
    case Residual: y[i] = fmaf(b[i], c[offset + x], a[i]); break;
    case Modulate: y[i] = fmaf(a[i], 1.f + b[offset + width + x], b[offset + x]); break;
    case Slice: y[i] = a[r * stride + offset + x]; break;
    case Join: y[i] = r < offset ? a[i] : b[i - offset * width]; break;
    case Gelu: y[i] = .5f * a[i] * erfcf(-.7071067811865475f * a[i]); break;
    case Situ: y[i] = (4.f * tanhf(.25f * b[i]) / (1.f + expf(-b[i]))) * (25.f * tanhf(a[i] / 25.f)); break;
    case Silu: break; // dispatched to H3
    }
}

static __global__ void point_kernel_bf16(Op op, const hip_bfloat16* a, const hip_bfloat16* b, const hip_bfloat16* c,
                                         hip_bfloat16* y, int width, int count, int stride, int offset, int b_rows)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int x = i % width, r = i / width;
    switch (op)
    {
    case Add: y[i] = hip_bfloat16(float(a[i]) + float(b[(r % b_rows) * width + x])); break;
    case Residual: y[i] = hip_bfloat16(fmaf(float(b[i]), float(c[offset + x]), float(a[i]))); break;
    case Modulate: y[i] = hip_bfloat16(fmaf(float(a[i]), 1.f + float(b[offset + width + x]), float(b[offset + x]))); break;
    case Slice: y[i] = a[r * stride + offset + x]; break;
    case Join: y[i] = r < offset ? a[i] : b[i - offset * width]; break;
    case Gelu: { float v = float(a[i]); y[i] = hip_bfloat16(.5f * v * erfcf(-.7071067811865475f * v)); break; }
    case Situ: { float h = float(a[i]), g = float(b[i]); y[i] = hip_bfloat16((4.f * tanhf(.25f * g) / (1.f + expf(-g))) * (25.f * tanhf(h / 25.f))); break; }
    case Silu: { float v = float(a[i]); y[i] = hip_bfloat16(v / (1.f + expf(-v))); break; }
    }
}

static __global__ void residual_inplace_bf16(hip_bfloat16* x, const hip_bfloat16* y, const hip_bfloat16* mod,
                                             int width, int offset, int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int col = i % width;
    x[i] = hip_bfloat16(fmaf(float(y[i]), float(mod[offset + col]), float(x[i])));
}

// Fused LayerNorm + optional AdaLN modulation in BF16 (1 block of 256 threads per row).
static __global__ void layernorm_modulate_bf16(const hip_bfloat16* x, const hip_bfloat16* mod, hip_bfloat16* y,
                                               int width, int mod_offset)
{
    __shared__ float wsum[8], wsq[8];
    int r = blockIdx.x, tid = threadIdx.x;
    const hip_bfloat16* row = x + size_t(r) * width;
    float s = 0.f, sq = 0.f;
    for (int col = tid; col < width; col += 256)
    {
        float v = float(row[col]);
        s += v;
        sq = fmaf(v, v, sq);
    }
    s = wave_sum(s);
    sq = wave_sum(sq);
    if ((tid & 31) == 0) { wsum[tid >> 5] = s; wsq[tid >> 5] = sq; }
    __syncthreads();
    if (tid == 0)
    {
        float ts = 0.f, tsq = 0.f;
        for (int i = 0; i < 8; ++i) { ts += wsum[i]; tsq += wsq[i]; }
        float mean = ts / float(width);
        float var = fmaxf(tsq / float(width) - mean * mean, 0.f);
        wsum[0] = mean;
        wsq[0] = rsqrtf(var + 1e-6f);
    }
    __syncthreads();
    float mean = wsum[0], inv = wsq[0];
    hip_bfloat16* out = y + size_t(r) * width;
    for (int col = tid; col < width; col += 256)
    {
        float v = (float(row[col]) - mean) * inv;
        if (mod) v = fmaf(v, 1.f + float(mod[mod_offset + width + col]), float(mod[mod_offset + col]));
        out[col] = hip_bfloat16(v);
    }
}

// Fused RMSNorm + optional AdaLN modulation in BF16 (1 block of 256 threads per row).
static __global__ void rmsnorm_modulate_bf16(const hip_bfloat16* x, const hip_bfloat16* w, const hip_bfloat16* mod,
                                             hip_bfloat16* y, int width, int mod_offset)
{
    __shared__ float wsq[8];
    int r = blockIdx.x, tid = threadIdx.x;
    const hip_bfloat16* row = x + size_t(r) * width;
    float sq = 0.f;
    for (int col = tid; col < width; col += 256)
    {
        float v = float(row[col]);
        sq = fmaf(v, v, sq);
    }
    sq = wave_sum(sq);
    if ((tid & 31) == 0) wsq[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0)
    {
        float tsq = 0.f;
        for (int i = 0; i < 8; ++i) tsq += wsq[i];
        wsq[0] = rsqrtf(tsq / float(width) + 1e-6f);
    }
    __syncthreads();
    float inv = wsq[0];
    hip_bfloat16* out = y + size_t(r) * width;
    for (int col = tid; col < width; col += 256)
    {
        float v = float(row[col]) * inv * float(w[col]);
        if (mod) v = fmaf(v, 1.f + float(mod[mod_offset + width + col]), float(mod[mod_offset + col]));
        out[col] = hip_bfloat16(v);
    }
}

// Fused strided-slice + head-wise RMSNorm (d=128) + optional split-half RoPE in BF16 (64 threads per head).
static __global__ void rmsnorm_rope_bf16_k(const hip_bfloat16* src, const hip_bfloat16* w, const float* pe,
                                           hip_bfloat16* dst, int src_stride, int src_col_offset, int width,
                                           int pe_rows)
{
    __shared__ float wsq[2];
    int row = blockIdx.x, head = blockIdx.y, lane = threadIdx.x;
    const hip_bfloat16* in = src + size_t(row) * src_stride + src_col_offset + head * 128;
    float a = float(in[lane]), b = float(in[lane + 64]);
    float sq = wave_sum(a * a + b * b);
    if ((lane & 31) == 0) wsq[lane >> 5] = sq;
    __syncthreads();
    float inv = rsqrtf((wsq[0] + wsq[1]) * 0.0078125f + 1e-6f);
    a = a * inv * float(w[lane]);
    b = b * inv * float(w[lane + 64]);
    if (pe)
    {
        int prow = row % pe_rows;
        float cs = pe[prow * 128 + 2 * lane], sn = pe[prow * 128 + 2 * lane + 1];
        float ra = a * cs - b * sn, rb = a * sn + b * cs;
        a = ra;
        b = rb;
    }
    hip_bfloat16* out = dst + size_t(row) * width + head * 128;
    out[lane] = hip_bfloat16(a);
    out[lane + 64] = hip_bfloat16(b);
}

static __global__ void rotate_pairs(float* x, const float* pe, int width, int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int lane = i % 64, base = (i / 64) * 128 + lane, row = (i * 2) / width;
    float cs = pe[row * 128 + 2 * lane], sn = pe[row * 128 + 2 * lane + 1];
    float a = x[base], b = x[base + 64];
    x[base] = a * cs - b * sn;
    x[base + 64] = a * sn + b * cs;
}

// H3's dense SDPA accepts one sequence length. Anima cross-attention has two.
template<typename T>
static __global__ void cross_attention_k(const T* q, const T* k, const T* v, T* y,
                                         int width, int keys, int last_copies)
{
    int lane = threadIdx.x, head = blockIdx.y, row = blockIdx.x;
    int col = head * 128 + lane;
    float query[4], acc[4] = {};
    for (int j = 0; j < 4; ++j)
        query[j] = float(q[row * width + col + j * 32]);
    float top = -INFINITY, sum = 0;
    for (int key = 0; key < keys; ++key)
    {
        int base = key * width + col;
        float s = 0;
        for (int j = 0; j < 4; ++j)
            s = fmaf(query[j], float(k[base + j * 32]), s);
        for (int j = 16; j; j >>= 1)
            s += __shfl_xor(s, j, 32);
        s *= .08838834764831845f;
        float m = fmaxf(top, s), prev = expf(top - m), next = expf(s - m);
        if (key == keys - 1) next *= last_copies;
        for (int j = 0; j < 4; ++j)
            acc[j] = acc[j] * prev + next * float(v[base + j * 32]);
        sum = sum * prev + next;
        top = m;
    }
    for (int j = 0; j < 4; ++j)
        y[row * width + col + j * 32] = T(acc[j] / sum);
}

// Native INT8 ConvRot-256 activation rotation + rowwise quantization (matches comfy_kitchen HIP bit-exact).
template<typename InT, bool RoundBf16>
static __global__ void convrot256_quant_k(const InT* x, int8_t* q, float* scales, int k)
{
    __shared__ float smem[256], wmax[8];
    int r = blockIdx.x, tid = threadIdx.x, g = k >> 8;
    float rot[32];
    float tmax = 0.f;
    const InT* row = x + size_t(r) * k;
    for (int i = 0; i < g; ++i)
    {
        float v = fwht256_block(float(row[(i << 8) + tid]), smem, tid);
        if constexpr (RoundBf16) v = float(hip_bfloat16(v));
        rot[i] = v;
        tmax = fmaxf(tmax, fabsf(v));
    }
    tmax = wave_max(tmax);
    if ((tid & 31) == 0) wmax[tid >> 5] = tmax;
    __syncthreads();
    if (tid == 0)
    {
        float m = 0.f;
        for (int i = 0; i < 8; ++i) m = fmaxf(m, wmax[i]);
        wmax[0] = fmaxf(m / 127.f, 1e-30f);
        scales[r] = wmax[0];
    }
    __syncthreads();
    float inv = 1.f / wmax[0];
    int8_t* qrow = q + size_t(r) * k;
    for (int i = 0; i < g; ++i)
        qrow[(i << 8) + tid] = static_cast<int8_t>(fminf(fmaxf(rintf(rot[i] * inv), -128.f), 127.f));
}

static __global__ void rms_adaln_convrot256_quant_bf16_k(const hip_bfloat16* x, const hip_bfloat16* norm_w,
                                                         const hip_bfloat16* mod, int mod_offset,
                                                         int8_t* q, float* scales, int k)
{
    __shared__ float smem[256], wred[8];
    int r = blockIdx.x, tid = threadIdx.x, g = k >> 8;
    float vals[32];
    const hip_bfloat16* row = x + size_t(r) * k;
    float sq = 0.f;
    for (int i = 0; i < g; ++i)
    {
        float v = float(row[(i << 8) + tid]);
        vals[i] = v;
        sq = fmaf(v, v, sq);
    }
    sq = wave_sum(sq);
    if ((tid & 31) == 0) wred[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0)
    {
        float s = 0.f;
        for (int i = 0; i < 8; ++i) s += wred[i];
        wred[0] = rsqrtf(s / float(k) + 1e-6f);
    }
    __syncthreads();
    float inv_rms = wred[0], tmax = 0.f;
    for (int i = 0; i < g; ++i)
    {
        int col = (i << 8) + tid;
        float modv = fmaf(vals[i] * inv_rms * float(norm_w[col]), 1.f + float(mod[mod_offset + k + col]),
                          float(mod[mod_offset + col]));
        float v = float(hip_bfloat16(fwht256_block(float(hip_bfloat16(modv)), smem, tid)));
        vals[i] = v;
        tmax = fmaxf(tmax, fabsf(v));
    }
    tmax = wave_max(tmax);
    if ((tid & 31) == 0) wred[tid >> 5] = tmax;
    __syncthreads();
    if (tid == 0)
    {
        float m = 0.f;
        for (int i = 0; i < 8; ++i) m = fmaxf(m, wred[i]);
        wred[0] = fmaxf(m / 127.f, 1e-30f);
        scales[r] = wred[0];
    }
    __syncthreads();
    float inv = 1.f / wred[0];
    int8_t* qrow = q + size_t(r) * k;
    for (int i = 0; i < g; ++i)
        qrow[(i << 8) + tid] = static_cast<int8_t>(fminf(fmaxf(rintf(vals[i] * inv), -128.f), 127.f));
}

static __global__ void situ_convrot256_quant_bf16_k(const hip_bfloat16* x, int8_t* q, float* scales, int k)
{
    __shared__ float smem[256], wmax[8];
    int r = blockIdx.x, tid = threadIdx.x, g = k >> 8;
    float rot[32];
    float tmax = 0.f;
    const hip_bfloat16* row = x + size_t(r) * (2 * k);
    for (int i = 0; i < g; ++i)
    {
        int col = (i << 8) + tid;
        float h = float(row[col]), gate = float(row[k + col]);
        float act = (4.f * tanhf(.25f * gate) / (1.f + expf(-gate))) * (25.f * tanhf(h / 25.f));
        float v = float(hip_bfloat16(fwht256_block(act, smem, tid)));
        rot[i] = v;
        tmax = fmaxf(tmax, fabsf(v));
    }
    tmax = wave_max(tmax);
    if ((tid & 31) == 0) wmax[tid >> 5] = tmax;
    __syncthreads();
    if (tid == 0)
    {
        float m = 0.f;
        for (int i = 0; i < 8; ++i) m = fmaxf(m, wmax[i]);
        wmax[0] = fmaxf(m / 127.f, 1e-30f);
        scales[r] = wmax[0];
    }
    __syncthreads();
    float inv = 1.f / wmax[0];
    int8_t* qrow = q + size_t(r) * k;
    for (int i = 0; i < g; ++i)
        qrow[(i << 8) + tid] = static_cast<int8_t>(fminf(fmaxf(rintf(rot[i] * inv), -128.f), 127.f));
}

template<typename OutT>
static __global__ void dequant_i32_vec4_k(const int32_t* in, const float* row_s, const float* col_s,
                                          int col_s_count, OutT* out, int n, int count4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count4) return;
    int i = idx * 4, r = i / n, c = i % n;
    int4 v = reinterpret_cast<const int4*>(in)[idx];
    float rs = row_s[r];
    float s0 = rs * col_s[col_s_count == 1 ? 0 : c];
    float s1 = rs * col_s[col_s_count == 1 ? 0 : c + 1];
    float s2 = rs * col_s[col_s_count == 1 ? 0 : c + 2];
    float s3 = rs * col_s[col_s_count == 1 ? 0 : c + 3];
    out[i]     = OutT(float(v.x) * s0);
    out[i + 1] = OutT(float(v.y) * s1);
    out[i + 2] = OutT(float(v.z) * s2);
    out[i + 3] = OutT(float(v.w) * s3);
}

static __global__ void dequant_i32_residual_bf16_vec4_k(const int32_t* in, const float* row_s, const float* col_s,
                                                        int col_s_count, hip_bfloat16* x, const hip_bfloat16* mod,
                                                        int mod_offset, int n, int count4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count4) return;
    int i = idx * 4, r = i / n, c = i % n;
    int4 v = reinterpret_cast<const int4*>(in)[idx];
    float rs = row_s[r];
    float s0 = rs * col_s[col_s_count == 1 ? 0 : c];
    float s1 = rs * col_s[col_s_count == 1 ? 0 : c + 1];
    float s2 = rs * col_s[col_s_count == 1 ? 0 : c + 2];
    float s3 = rs * col_s[col_s_count == 1 ? 0 : c + 3];
    const hip_bfloat16* g = mod + mod_offset + c;
    x[i]     = hip_bfloat16(fmaf(float(v.x) * s0, float(g[0]), float(x[i])));
    x[i + 1] = hip_bfloat16(fmaf(float(v.y) * s1, float(g[1]), float(x[i + 1])));
    x[i + 2] = hip_bfloat16(fmaf(float(v.z) * s2, float(g[2]), float(x[i + 2])));
    x[i + 3] = hip_bfloat16(fmaf(float(v.w) * s3, float(g[3]), float(x[i + 3])));
}

class Backend
{
    struct LtPlan
    {
        bool use_lt = false;
        hipblasLtMatmulDesc_t desc = nullptr;
        hipblasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
        hipblasLtMatmulAlgo_t algo{};
    };

    struct Pool
    {
        std::map<size_t, vector<void*>> free_list;
        vector<void*> all;
        ~Pool()
        {
            (void)hipStreamSynchronize(nullptr);
            for (void* p : all) (void)hipFree(p);
        }
    };

    static constexpr size_t lt_ws_bytes = 32 * 1024 * 1024;
    static constexpr size_t pin_chunk = 16 * 1024 * 1024;
    std::shared_ptr<Pool> pool = std::make_shared<Pool>();
    hipblasHandle_t blas;
    hipblasLtHandle_t lt;
    void* lt_ws = nullptr;
    void* pin_stage[2] = {nullptr, nullptr};
    hipEvent_t pin_ev[2] = {nullptr, nullptr};
    bool pin_used[2] = {false, false};
    int pin_idx = 0;
    void* i8_ws = nullptr;
    size_t i8_ws_bytes = 0;
    void* i32_ws = nullptr;
    size_t i32_ws_bytes = 0;
    float* row_scale_ws = nullptr;
    size_t row_scale_cap = 0;
    std::map<std::tuple<int, int, int, int>, LtPlan> lt_plans;
    Tensor ones, zeros;

    void copy_h2d_staged(void* dst, const void* src, size_t bytes)
    {
        const uint8_t* s = static_cast<const uint8_t*>(src);
        uint8_t* d = static_cast<uint8_t*>(dst);
        for (size_t off = 0; off < bytes; off += pin_chunk)
        {
            size_t n = std::min(pin_chunk, bytes - off);
            if (pin_used[pin_idx]) hip_check(hipEventSynchronize(pin_ev[pin_idx]));
            std::memcpy(pin_stage[pin_idx], s + off, n);
            hip_check(hipMemcpyAsync(d + off, pin_stage[pin_idx], n, hipMemcpyHostToDevice, nullptr));
            hip_check(hipEventRecord(pin_ev[pin_idx], nullptr));
            pin_used[pin_idx] = true;
            pin_idx ^= 1;
        }
    }

    void ensure_i8_scratch(int m, int k, int n)
    {
        int m_pad = (m + 3) & ~3;
        size_t need_i8 = size_t(m_pad) * k;
        if (need_i8 > i8_ws_bytes)
        {
            if (i8_ws) (void)hipFree(i8_ws);
            hip_check(hipMalloc(&i8_ws, need_i8));
            i8_ws_bytes = need_i8;
        }
        size_t need_i32 = size_t(m_pad) * n * sizeof(int32_t);
        if (need_i32 > i32_ws_bytes)
        {
            if (i32_ws) (void)hipFree(i32_ws);
            hip_check(hipMalloc(&i32_ws, need_i32));
            i32_ws_bytes = need_i32;
        }
        if (size_t(m_pad) > row_scale_cap)
        {
            if (row_scale_ws) (void)hipFree(row_scale_ws);
            hip_check(hipMalloc(&row_scale_ws, size_t(m_pad) * sizeof(float)));
            row_scale_cap = size_t(m_pad);
        }
    }

    // mode: 0 = FP32 (SS->SS), 1 = BF16x2 (BB->SS), 2 = BF16 (BB->BB), 3 = INT8 (I8I8->I32).
    const LtPlan& tune_lt(int mode, int m, int k, int n, const void* w_ptr, const void* x_ptr,
                          const void* x_lo_ptr, void* y_ptr)
    {
        auto key = std::make_tuple(mode, m, k, n);
        auto it = lt_plans.find(key);
        if (it != lt_plans.end())
            return it->second;

        LtPlan plan;
        hipblasOperation_t opT = HIPBLAS_OP_T, opN = HIPBLAS_OP_N;
        hipDataType ab_type = mode == 3 ? HIP_R_8I : (mode ? HIP_R_16BF : HIP_R_32F);
        hipDataType cd_type = mode == 3 ? HIP_R_32I : (mode == 2 ? HIP_R_16BF : HIP_R_32F);
        hipblasComputeType_t comp = mode == 3 ? HIPBLAS_COMPUTE_32I : HIPBLAS_COMPUTE_32F;
        hipDataType scale_t = mode == 3 ? HIP_R_32I : HIP_R_32F;
        blas_check(hipblasLtMatmulDescCreate(&plan.desc, comp, scale_t));
        blas_check(hipblasLtMatmulDescSetAttribute(plan.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
        blas_check(hipblasLtMatmulDescSetAttribute(plan.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        blas_check(hipblasLtMatrixLayoutCreate(&plan.la, ab_type, k, n, k));
        blas_check(hipblasLtMatrixLayoutCreate(&plan.lb, ab_type, k, m, k));
        blas_check(hipblasLtMatrixLayoutCreate(&plan.lc, cd_type, n, m, n));

        hipblasLtMatmulPreference_t pref;
        size_t ws = lt_ws_bytes;
        blas_check(hipblasLtMatmulPreferenceCreate(&pref));
        blas_check(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
        hipblasLtMatmulHeuristicResult_t heur[16];
        int found = 0;
        blas_check(hipblasLtMatmulAlgoGetHeuristic(lt, plan.desc, plan.la, plan.lb, plan.lc, plan.lc, pref, 16, heur, &found));
        (void)hipblasLtMatmulPreferenceDestroy(pref);

        if (found > 0 && mode == 3)
        {
            for (int i = 0; i < found; ++i)
            {
                if (heur[i].state == HIPBLAS_STATUS_SUCCESS && heur[i].workspaceSize <= lt_ws_bytes)
                {
                    plan.use_lt = true;
                    plan.algo = heur[i].algo;
                    break;
                }
            }
        }
        else if (found > 0)
        {
            const float one_f = 1.f, zero_f = 0.f;
            const int32_t one_i = 1, zero_i = 0;
            const void* alpha = mode == 3 ? static_cast<const void*>(&one_i) : static_cast<const void*>(&one_f);
            const void* beta0 = mode == 3 ? static_cast<const void*>(&zero_i) : static_cast<const void*>(&zero_f);
            hipEvent_t e0, e1;
            hip_check(hipEventCreate(&e0));
            hip_check(hipEventCreate(&e1));
            auto time_op = [&](auto&& fn) {
                fn();
                hip_check(hipEventRecord(e0, nullptr));
                fn();
                fn();
                hip_check(hipEventRecord(e1, nullptr));
                hip_check(hipEventSynchronize(e1));
                float ms = 0.f;
                hip_check(hipEventElapsedTime(&ms, e0, e1));
                return ms;
            };

            float best_ms = 1e30f;
            if (mode == 0)
            {
                best_ms = time_op([&] {
                    blas_check(hipblasSgemm(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, n, m, k, &one_f,
                                            static_cast<const float*>(w_ptr), k, static_cast<const float*>(x_ptr), k,
                                            &zero_f, static_cast<float*>(y_ptr), n));
                });
            }
            else if (mode == 1 && k % 32 == 0)
            {
                h3_linear_args args{unsigned(m), unsigned(k), unsigned(n), 0};
                best_ms = time_op([&] {
                    check(h3_launch_linear_bf16a_wbf16(static_cast<const uint16_t*>(x_ptr),
                          static_cast<const uint16_t*>(w_ptr), nullptr, static_cast<float*>(y_ptr), &args, nullptr), "H3 BF16 WMMA failed");
                    check(h3_launch_linear_bf16a_wbf16(static_cast<const uint16_t*>(x_lo_ptr),
                          static_cast<const uint16_t*>(w_ptr), nullptr, static_cast<float*>(y_ptr), &args, nullptr), "H3 BF16 WMMA failed");
                });
            }

            int limit = mode == 2 ? std::min(found, 8) : found;
            for (int i = 0; i < limit; ++i)
            {
                if (heur[i].state != HIPBLAS_STATUS_SUCCESS || heur[i].workspaceSize > lt_ws_bytes)
                    continue;
                float ms = time_op([&] {
                    blas_check(hipblasLtMatmul(lt, plan.desc, alpha, w_ptr, plan.la, x_ptr, plan.lb, beta0,
                                               y_ptr, plan.lc, y_ptr, plan.lc, &heur[i].algo, lt_ws, lt_ws_bytes, nullptr));
                    if (mode == 1)
                        blas_check(hipblasLtMatmul(lt, plan.desc, &one_f, w_ptr, plan.la, x_lo_ptr, plan.lb, &one_f,
                                                   y_ptr, plan.lc, y_ptr, plan.lc, &heur[i].algo, lt_ws, lt_ws_bytes, nullptr));
                });
                if (ms < best_ms)
                {
                    best_ms = ms;
                    plan.use_lt = true;
                    plan.algo = heur[i].algo;
                }
            }
            (void)hipEventDestroy(e0);
            (void)hipEventDestroy(e1);
        }

        if (!plan.use_lt)
        {
            (void)hipblasLtMatrixLayoutDestroy(plan.la);
            (void)hipblasLtMatrixLayoutDestroy(plan.lb);
            (void)hipblasLtMatrixLayoutDestroy(plan.lc);
            (void)hipblasLtMatmulDescDestroy(plan.desc);
            plan.la = plan.lb = plan.lc = nullptr;
            plan.desc = nullptr;
        }
        return lt_plans.emplace(key, plan).first->second;
    }

    void run_i8_gemm(int m, int k, int n, const int8_t* w_ptr)
    {
        int m_pad = (m + 3) & ~3;
        if (m_pad > m)
            hip_check(hipMemsetAsync(static_cast<int8_t*>(i8_ws) + size_t(m) * k, 0, size_t(m_pad - m) * k, nullptr));
        const auto& plan = tune_lt(3, m_pad, k, n, w_ptr, i8_ws, nullptr, i32_ws);
        check(plan.use_lt, "hipblasLt INT8 GEMM has no supported algorithm for shape");
        const int32_t one = 1, zero = 0;
        blas_check(hipblasLtMatmul(lt, plan.desc, &one, w_ptr, plan.la, i8_ws, plan.lb, &zero,
                                   i32_ws, plan.lc, i32_ws, plan.lc, &plan.algo, lt_ws, lt_ws_bytes, nullptr));
    }

protected:
    int projection_mode = 0; // 0 = fp32, 1 = bf16x2, 2 = bf16/auto

    Tensor alloc(int w, int h, bool bf16 = false)
    {
        size_t bytes = (size_t(area(w, h)) * (bf16 ? 2 : 4) + 4095) & ~size_t(4095);
        void* p = nullptr;
        auto& bucket = pool->free_list[bytes];
        if (!bucket.empty())
        {
            p = bucket.back();
            bucket.pop_back();
        }
        else
        {
            hip_check(hipMalloc(&p, bytes));
            pool->all.push_back(p);
        }
        auto pl = pool;
        return {w, h, {p, [pl, bytes](void* ptr) { pl->free_list[bytes].push_back(ptr); }}, bf16};
    }

    std::shared_ptr<void> alloc_bytes(size_t bytes)
    {
        void* p = nullptr;
        hip_check(hipMalloc(&p, bytes));
        return {p, [](void* ptr) { if (hipFree(ptr) != hipSuccess) std::terminate(); }};
    }

    Backend(const Device&, int mode = 0) : projection_mode(mode)
    {
        // FP32 SDPA benefits from H3's batched hipBLAS path on RDNA; BF16 mode uses H3's WMMA flash kernel.
        if (!std::getenv("H3_SDPA_HIPBLAS"))
        {
            const char* val = mode == 2 ? "0" : "1";
#ifdef _WIN32
            _putenv_s("H3_SDPA_HIPBLAS", val);
#else
            setenv("H3_SDPA_HIPBLAS", val, 0);
#endif
        }
        blas_check(hipblasCreate(&blas));
        blas_check(hipblasLtCreate(&lt));
        hip_check(hipMalloc(&lt_ws, lt_ws_bytes));
        for (int i = 0; i < 2; ++i)
        {
            hip_check(hipHostMalloc(&pin_stage[i], pin_chunk));
            hip_check(hipEventCreate(&pin_ev[i]));
        }
    }
    ~Backend()
    {
        (void)hipStreamSynchronize(nullptr);
        for (int i = 0; i < 2; ++i)
        {
            if (pin_ev[i]) (void)hipEventDestroy(pin_ev[i]);
            if (pin_stage[i]) (void)hipHostFree(pin_stage[i]);
        }
        for (auto& entry : lt_plans)
        {
            auto& p = entry.second;
            if (p.la) (void)hipblasLtMatrixLayoutDestroy(p.la);
            if (p.lb) (void)hipblasLtMatrixLayoutDestroy(p.lb);
            if (p.lc) (void)hipblasLtMatrixLayoutDestroy(p.lc);
            if (p.desc) (void)hipblasLtMatmulDescDestroy(p.desc);
        }
        if (lt_ws) (void)hipFree(lt_ws);
        if (i8_ws) (void)hipFree(i8_ws);
        if (i32_ws) (void)hipFree(i32_ws);
        if (row_scale_ws) (void)hipFree(row_scale_ws);
        (void)hipblasLtDestroy(lt);
        h3_kernels_release_scratch();
        (void)hipblasDestroy(blas);
    }

    Tensor upload_tensor(const HipSafeTensors& file, const HipTensorInfo& info, int w, int h, bool want_bf16)
    {
        size_t count = size_t(area(w, h));
        const void* mapped_ptr = file.view(info);
        if (want_bf16)
        {
            auto out = alloc(w, h, true);
            if (info.type == HipTensorInfo::BF16)
            {
                if (mapped_ptr) copy_h2d_staged(out.data.get(), mapped_ptr, count * 2);
                else { std::unique_ptr<uint16_t[]> tmp(new uint16_t[count]); file.read_raw(info, tmp.get()); copy_h2d_staged(out.data.get(), tmp.get(), count * 2); }
            }
            else if (info.type == HipTensorInfo::F32)
            {
                auto tmp = alloc(w, h, false);
                if (mapped_ptr) copy_h2d_staged(tmp.data.get(), mapped_ptr, count * 4);
                else { std::unique_ptr<float[]> hbuf(new float[count]); file.read_raw(info, hbuf.get()); copy_h2d_staged(tmp.data.get(), hbuf.get(), count * 4); }
                f32_to_bf16<<<(int(count) - 1) / 256 + 1, 256>>>(tmp.ptr(), out.bptr(), int(count));
                hip_check(hipGetLastError());
            }
            else if (info.type == HipTensorInfo::F16)
            {
                auto tmp = alloc_bytes(count * 2);
                if (mapped_ptr) copy_h2d_staged(tmp.get(), mapped_ptr, count * 2);
                else { std::unique_ptr<uint16_t[]> hbuf(new uint16_t[count]); file.read_raw(info, hbuf.get()); copy_h2d_staged(tmp.get(), hbuf.get(), count * 2); }
                f16_to_bf16<<<(int(count) - 1) / 256 + 1, 256>>>(static_cast<const uint16_t*>(tmp.get()), out.bptr(), int(count));
                hip_check(hipGetLastError());
            }
            else throw std::runtime_error("unexpected tensor dtype for BF16 weight upload");
            return out;
        }
        auto out = alloc(w, h, false);
        if (info.type == HipTensorInfo::F32)
        {
            if (mapped_ptr) copy_h2d_staged(out.data.get(), mapped_ptr, count * 4);
            else { std::unique_ptr<float[]> tmp(new float[count]); file.read_raw(info, tmp.get()); copy_h2d_staged(out.data.get(), tmp.get(), count * 4); }
        }
        else if (info.type == HipTensorInfo::BF16)
        {
            auto tmp = alloc(w, h, true);
            if (mapped_ptr) copy_h2d_staged(tmp.data.get(), mapped_ptr, count * 2);
            else { std::unique_ptr<uint16_t[]> hbuf(new uint16_t[count]); file.read_raw(info, hbuf.get()); copy_h2d_staged(tmp.data.get(), hbuf.get(), count * 2); }
            bf16_to_f32<<<(int(count) - 1) / 256 + 1, 256>>>(tmp.bptr(), out.ptr(), int(count));
            hip_check(hipGetLastError());
        }
        else if (info.type == HipTensorInfo::F16)
        {
            auto tmp = alloc_bytes(count * 2);
            if (mapped_ptr) copy_h2d_staged(tmp.get(), mapped_ptr, count * 2);
            else { std::unique_ptr<uint16_t[]> hbuf(new uint16_t[count]); file.read_raw(info, hbuf.get()); copy_h2d_staged(tmp.get(), hbuf.get(), count * 2); }
            f16_to_f32<<<(int(count) - 1) / 256 + 1, 256>>>(static_cast<const uint16_t*>(tmp.get()), out.ptr(), int(count));
            hip_check(hipGetLastError());
        }
        else throw std::runtime_error("unexpected tensor dtype for FP32 weight upload");
        return out;
    }

    Tensor upload_int8_convrot(const HipSafeTensors& file, const HipTensorInfo& w_info, const string& full_prefix)
    {
        check(w_info.shape.size() == 2, "INT8 ConvRot weight must be 2D: " + full_prefix);
        int n = w_info.shape[0], k = w_info.shape[1];
        int gs = file.parse_convrot_groupsize(full_prefix + ".comfy_quant");
        check(k % gs == 0 && k <= 8192 && n % 4 == 0, "unsupported INT8 ConvRot dimensions: " + full_prefix);
        auto sc_it = file.tensors.find(full_prefix + ".weight_scale");
        check(sc_it != file.tensors.end() && (sc_it->second.elements == 1 || sc_it->second.elements == uint64_t(n)),
              "invalid INT8 weight_scale: " + full_prefix);
        auto sc_tensor = upload_tensor(file, sc_it->second, int(sc_it->second.elements), 1, false);
        Tensor out;
        out.w = k;
        out.h = n;
        out.i8 = true;
        out.convrot_groupsize = gs;
        out.data = alloc_bytes(size_t(n) * k);
        out.scale = sc_tensor.data;
        out.scale_count = int(sc_it->second.elements);
        if (const void* mapped_ptr = file.view(w_info))
            copy_h2d_staged(out.data.get(), mapped_ptr, size_t(n) * k);
        else
        {
            std::unique_ptr<int8_t[]> host(new int8_t[size_t(n) * k]);
            file.read_raw(w_info, host.get());
            copy_h2d_staged(out.data.get(), host.get(), size_t(n) * k);
        }
        return out;
    }

    Tensor project_int8_from_scratch(int m, const Tensor& w, bool out_bf16)
    {
        run_i8_gemm(m, w.w, w.h, w.i8ptr());
        auto y = alloc(w.h, m, out_bf16);
        int count4 = area(w.h, m) / 4;
        if (out_bf16)
            dequant_i32_vec4_k<hip_bfloat16><<<(count4 - 1) / 256 + 1, 256>>>(
                static_cast<const int32_t*>(i32_ws), row_scale_ws, w.sptr(), w.scale_count, y.bptr(), w.h, count4);
        else
            dequant_i32_vec4_k<float><<<(count4 - 1) / 256 + 1, 256>>>(
                static_cast<const int32_t*>(i32_ws), row_scale_ws, w.sptr(), w.scale_count, y.ptr(), w.h, count4);
        hip_check(hipGetLastError());
        return y;
    }

    void project_int8_residual_from_scratch(int m, const Tensor& w, Tensor& x_res, const Tensor& mod, int mod_offset)
    {
        run_i8_gemm(m, w.w, w.h, w.i8ptr());
        int count4 = area(w.h, m) / 4;
        dequant_i32_residual_bf16_vec4_k<<<(count4 - 1) / 256 + 1, 256>>>(
            static_cast<const int32_t*>(i32_ws), row_scale_ws, w.sptr(), w.scale_count,
            x_res.bptr(), mod.bptr(), mod_offset, w.h, count4);
        hip_check(hipGetLastError());
    }

    Tensor project(const Tensor& x, const Tensor& w)
    {
        if (w.i8)
        {
            ensure_i8_scratch(x.h, w.w, w.h);
            if (x.bf16)
                convrot256_quant_k<hip_bfloat16, true><<<x.h, 256>>>(
                    x.bptr(), static_cast<int8_t*>(i8_ws), row_scale_ws, w.w);
            else
                convrot256_quant_k<float, false><<<x.h, 256>>>(
                    x.ptr(), static_cast<int8_t*>(i8_ws), row_scale_ws, w.w);
            hip_check(hipGetLastError());
            return project_int8_from_scratch(x.h, w, x.bf16);
        }
        const float one = 1.f, zero = 0.f;
        const bool large = x.h >= 256 && w.w >= 512 && w.h >= 512;
        if (x.bf16 && w.bf16)
        {
            auto y = alloc(w.h, x.h, true);
            if (large)
            {
                const auto& plan = tune_lt(2, x.h, x.w, w.h, w.data.get(), x.data.get(), nullptr, y.data.get());
                if (plan.use_lt)
                {
                    blas_check(hipblasLtMatmul(lt, plan.desc, &one, w.data.get(), plan.la, x.data.get(), plan.lb,
                                               &zero, y.data.get(), plan.lc, y.data.get(), plan.lc, &plan.algo,
                                               lt_ws, lt_ws_bytes, nullptr));
                    return y;
                }
            }
            blas_check(hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, w.h, x.h, x.w, &one, w.data.get(),
                                     HIP_R_16BF, w.w, x.data.get(), HIP_R_16BF, x.w, &zero,
                                     y.data.get(), HIP_R_16BF, y.w, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
            return y;
        }
        auto y = alloc(w.h, x.h);
        if (w.bf16)
        {
            int n = area(x.w, x.h);
            auto hi = alloc(x.w, x.h, true), lo = alloc(x.w, x.h, true);
            split_bf16<<<(n - 1) / 256 + 1, 256>>>(x.ptr(), hi.bptr(), lo.bptr(), n);
            hip_check(hipGetLastError());
            if (large)
            {
                const auto& plan = tune_lt(1, x.h, x.w, w.h, w.data.get(), hi.data.get(), lo.data.get(), y.ptr());
                if (plan.use_lt)
                {
                    blas_check(hipblasLtMatmul(lt, plan.desc, &one, w.data.get(), plan.la, hi.data.get(), plan.lb,
                                               &zero, y.ptr(), plan.lc, y.ptr(), plan.lc, &plan.algo, lt_ws, lt_ws_bytes, nullptr));
                    blas_check(hipblasLtMatmul(lt, plan.desc, &one, w.data.get(), plan.la, lo.data.get(), plan.lb,
                                               &one, y.ptr(), plan.lc, y.ptr(), plan.lc, &plan.algo, lt_ws, lt_ws_bytes, nullptr));
                    return y;
                }
            }
            auto residual = alloc(y.w, y.h);
            h3_linear_args args{unsigned(x.h), unsigned(x.w), unsigned(w.h), 0};
            auto gemm = [&](const Tensor& part, const Tensor& out) {
                check(h3_launch_linear_bf16a_wbf16(static_cast<const uint16_t*>(part.data.get()),
                      static_cast<const uint16_t*>(w.data.get()), nullptr, out.ptr(), &args, nullptr), "H3 BF16 WMMA failed");
            };
            gemm(hi, y);
            gemm(lo, residual);
            return point(Add, y, residual, {}, y.w, y.h);
        }
        if (large)
        {
            const auto& plan = tune_lt(0, x.h, x.w, w.h, w.ptr(), x.ptr(), nullptr, y.ptr());
            if (plan.use_lt)
            {
                blas_check(hipblasLtMatmul(lt, plan.desc, &one, w.ptr(), plan.la, x.ptr(), plan.lb,
                                           &zero, y.ptr(), plan.lc, y.ptr(), plan.lc, &plan.algo, lt_ws, lt_ws_bytes, nullptr));
                return y;
            }
        }
        blas_check(hipblasSgemm(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, w.h, x.h, x.w, &one,
                                w.ptr(), w.w, x.ptr(), x.w, &zero, y.ptr(), y.w));
        return y;
    }

    Tensor rms_adaln_project_bf16(const Tensor& x, const Tensor& norm_w, const Tensor& mod, int mod_offset, const Tensor& w)
    {
        if (w.i8)
        {
            ensure_i8_scratch(x.h, w.w, w.h);
            rms_adaln_convrot256_quant_bf16_k<<<x.h, 256>>>(
                x.bptr(), norm_w.bptr(), mod.bptr(), mod_offset, static_cast<int8_t*>(i8_ws), row_scale_ws, w.w);
            hip_check(hipGetLastError());
            return project_int8_from_scratch(x.h, w, true);
        }
        auto y = alloc(x.w, x.h, true);
        rmsnorm_modulate_bf16<<<x.h, 256>>>(x.bptr(), norm_w.bptr(), mod.bptr(), y.bptr(), x.w, mod_offset);
        hip_check(hipGetLastError());
        return project(y, w);
    }

    void project_residual_bf16(Tensor& x_res, const Tensor& a, const Tensor& w, const Tensor& mod, int mod_offset)
    {
        if (w.i8)
        {
            ensure_i8_scratch(a.h, w.w, w.h);
            convrot256_quant_k<hip_bfloat16, true><<<a.h, 256>>>(
                a.bptr(), static_cast<int8_t*>(i8_ws), row_scale_ws, w.w);
            hip_check(hipGetLastError());
            project_int8_residual_from_scratch(a.h, w, x_res, mod, mod_offset);
            return;
        }
        auto y = project(a, w);
        int count = area(x_res.w, x_res.h);
        residual_inplace_bf16<<<(count - 1) / 256 + 1, 256>>>(x_res.bptr(), y.bptr(), mod.bptr(), x_res.w, mod_offset, count);
        hip_check(hipGetLastError());
    }

    void situ_project_residual_bf16(Tensor& x_res, const Tensor& up_gate, const Tensor& w, const Tensor& mod, int mod_offset)
    {
        if (w.i8)
        {
            ensure_i8_scratch(up_gate.h, w.w, w.h);
            situ_convrot256_quant_bf16_k<<<up_gate.h, 256>>>(
                up_gate.bptr(), static_cast<int8_t*>(i8_ws), row_scale_ws, w.w);
            hip_check(hipGetLastError());
            project_int8_residual_from_scratch(up_gate.h, w, x_res, mod, mod_offset);
            return;
        }
        int half = up_gate.w / 2;
        auto act = point(Situ, point(Slice, up_gate, up_gate, up_gate, half, up_gate.h, 0),
                         point(Slice, up_gate, up_gate, up_gate, half, up_gate.h, half), {}, half, up_gate.h);
        project_residual_bf16(x_res, act, w, mod, mod_offset);
    }

    Tensor norm_modulate_bf16(const Tensor& x, const Tensor& norm_w, const Tensor& mod, int mod_offset)
    {
        auto y = alloc(x.w, x.h, true);
        if (norm_w.empty())
            layernorm_modulate_bf16<<<x.h, 256>>>(x.bptr(), mod.empty() ? nullptr : mod.bptr(), y.bptr(), x.w, mod_offset);
        else
            rmsnorm_modulate_bf16<<<x.h, 256>>>(x.bptr(), norm_w.bptr(), mod.empty() ? nullptr : mod.bptr(), y.bptr(), x.w, mod_offset);
        hip_check(hipGetLastError());
        return y;
    }

    Tensor row_view(const Tensor& t, int row_start, int rows) const
    {
        check(row_start >= 0 && rows > 0 && row_start + rows <= t.h && !t.i8, "invalid row_view");
        size_t byte_off = size_t(row_start) * t.w * (t.bf16 ? 2 : 4);
        Tensor out = t;
        out.h = rows;
        out.data = std::shared_ptr<void>(t.data, static_cast<uint8_t*>(t.data.get()) + byte_off);
        return out;
    }

    void copy_rows(Tensor& dst, int dst_row, const Tensor& src, int src_row, int rows)
    {
        check(dst.w == src.w && dst.bf16 == src.bf16 && !dst.i8 && !src.i8 &&
              dst_row >= 0 && src_row >= 0 && rows > 0 && dst_row + rows <= dst.h && src_row + rows <= src.h,
              "invalid copy_rows");
        size_t row_bytes = size_t(dst.w) * (dst.bf16 ? 2 : 4);
        hip_check(hipMemcpyAsync(static_cast<uint8_t*>(dst.data.get()) + size_t(dst_row) * row_bytes,
                                 static_cast<const uint8_t*>(src.data.get()) + size_t(src_row) * row_bytes,
                                 size_t(rows) * row_bytes, hipMemcpyDeviceToDevice, nullptr));
    }

    Tensor qk_norm_rope_bf16(const Tensor& src, int col_offset, int width, const Tensor& w, const Tensor& pe)
    {
        auto dst = alloc(width, src.h, true);
        rmsnorm_rope_bf16_k<<<dim3(src.h, width / 128), 64>>>(
            src.bptr(), w.bptr(), pe.empty() ? nullptr : pe.ptr(), dst.bptr(), src.w, col_offset, width,
            pe.empty() ? 1 : pe.h);
        hip_check(hipGetLastError());
        return dst;
    }

    Tensor point(Op op, const Tensor& a, const Tensor& b, const Tensor& c, int w, int h, int offset = 0)
    {
        auto y = alloc(w, h, a.bf16);
        int count = area(w, h);
        if (a.bf16)
        {
            point_kernel_bf16<<<(count - 1) / 256 + 1, 256>>>(
                op, a.bptr(), b.bptr(), c.bptr(), y.bptr(), w, count, a.w, offset, b.h ? b.h : 1);
            hip_check(hipGetLastError());
            return y;
        }
        if (op == Silu)
            check(h3_launch_silu_f32(a.ptr(), y.ptr(), count, nullptr), "H3 SiLU launch failed");
        else
        {
            point_kernel<<<(count - 1) / 256 + 1, 256>>>(op, a.ptr(), b.ptr(), c.ptr(), y.ptr(), w, count, a.w, offset, b.h ? b.h : 1);
            hip_check(hipGetLastError());
        }
        return y;
    }
    Tensor normalized(const Tensor& x, const Tensor& w, int d, const Tensor& pe)
    {
        if (x.bf16)
        {
            if (d == 128 && !w.empty())
                return qk_norm_rope_bf16(x, 0, x.w, w, pe);
            check(d == x.w && pe.empty(), "unsupported BF16 norm layout");
            return norm_modulate_bf16(x, w, {}, 0);
        }
        auto y = alloc(x.w, x.h);
        int count = area(x.w, x.h);
        h3_norm_args args{unsigned(count / d), unsigned(d), 1e-6f};
        if (w.empty())
        {
            if (ones.w < d)
            {
                ncnn::Mat host(d, 1);
                host.fill(1.f);
                ones = upload(host);
                host.fill(0.f);
                zeros = upload(host);
            }
            check(h3_launch_layer_norm_f32(x.ptr(), ones.ptr(), zeros.ptr(), y.ptr(), &args, nullptr), "H3 LayerNorm launch failed");
        }
        else
            check(h3_launch_rms_norm_f32(x.ptr(), w.ptr(), y.ptr(), &args, nullptr), "H3 RMSNorm launch failed");
        if (!pe.empty())
        {
            rotate_pairs<<<(count / 2 - 1) / 256 + 1, 256>>>(y.ptr(), pe.ptr(), x.w, count / 2);
            hip_check(hipGetLastError());
        }
        return y;
    }
    void attend_into(const Tensor& q, const Tensor& k, const Tensor& v, Tensor& y, int last_copies = 1)
    {
        if (q.h == k.h && last_copies == 1)
        {
            h3_sdpa_args args{unsigned(q.h), unsigned(q.w / 128), 128, .08838834764831845f, 0, 0};
            if (q.bf16)
                check(h3_launch_sdpa_bf16(static_cast<const uint16_t*>(q.data.get()),
                      static_cast<const uint16_t*>(k.data.get()), static_cast<const uint16_t*>(v.data.get()),
                      static_cast<uint16_t*>(y.data.get()), &args, nullptr), "H3 BF16 SDPA launch failed");
            else
                check(h3_launch_sdpa_f32(q.ptr(), k.ptr(), v.ptr(), y.ptr(), &args, nullptr), "H3 SDPA launch failed");
        }
        else
        {
            if (q.bf16)
                cross_attention_k<hip_bfloat16><<<dim3(q.h, q.w / 128), 32>>>(q.bptr(), k.bptr(), v.bptr(), y.bptr(), q.w, k.h, last_copies);
            else
                cross_attention_k<float><<<dim3(q.h, q.w / 128), 32>>>(q.ptr(), k.ptr(), v.ptr(), y.ptr(), q.w, k.h, last_copies);
            hip_check(hipGetLastError());
        }
    }
    Tensor attend(const Tensor& q, const Tensor& k, const Tensor& v, int last_copies = 1)
    {
        auto y = alloc(q.w, q.h, q.bf16);
        attend_into(q, k, v, y, last_copies);
        return y;
    }
public:
    void sync() { hip_check(hipStreamSynchronize(nullptr)); }
    Tensor upload(const ncnn::Mat& m)
    {
        auto x = alloc(m.w, m.h);
        hip_check(hipMemcpy(x.ptr(), m.data, size_t(m.w) * m.h * sizeof(float), hipMemcpyHostToDevice));
        return x;
    }
    Tensor upload_as_bf16(const ncnn::Mat& m)
    {
        auto f = upload(m);
        auto b = alloc(m.w, m.h, true);
        int n = area(m.w, m.h);
        f32_to_bf16<<<(n - 1) / 256 + 1, 256>>>(f.ptr(), b.bptr(), n);
        hip_check(hipGetLastError());
        return b;
    }
    ncnn::Mat download(const Tensor& x)
    {
        ncnn::Mat m(x.w, x.h);
        check(!m.empty(), "host allocation failed");
        if (x.bf16)
        {
            auto f = alloc(x.w, x.h, false);
            int n = area(x.w, x.h);
            bf16_to_f32<<<(n - 1) / 256 + 1, 256>>>(x.bptr(), f.ptr(), n);
            hip_check(hipGetLastError());
            hip_check(hipMemcpy(m.data, f.ptr(), size_t(x.w) * x.h * sizeof(float), hipMemcpyDeviceToHost));
            return m;
        }
        hip_check(hipMemcpy(m.data, x.ptr(), size_t(x.w) * x.h * sizeof(float), hipMemcpyDeviceToHost));
        return m;
    }
};
