#pragma once
#include "h3_kernels.h"
#include <atomic>
#include <charconv>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>
#include <memory>
#include <mutex>
#include <string_view>
#include <thread>
#include <tuple>
#include <type_traits>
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
    string file_path;
#ifdef _WIN32
    std::wstring wide_path;
#endif

    explicit HipSafeTensors(const string& path) : mapped(path), file_path(path)
    {
#ifdef _WIN32
        int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        if (wlen > 0)
        {
            wide_path.resize(wlen - 1);
            MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wide_path.data(), wlen);
        }
#endif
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

// Bank-conflict-free Radix-4 FWHT-256 using wave32 shfl_xor + 2-buffer 16x16 transpose (2 syncthreads vs 9).
__device__ __forceinline__ float fwht256_block(float v, float smem[2][272], int tid)
{
    {
        float v1 = __shfl_xor(v, 1, 32), v2 = __shfl_xor(v, 2, 32), v3 = __shfl_xor(v, 3, 32);
        v = (v + v1 + v2 + v3) - 2.f * v3;
    }
    {
        float v1 = __shfl_xor(v, 4, 32), v2 = __shfl_xor(v, 8, 32), v3 = __shfl_xor(v, 12, 32);
        v = (v + v1 + v2 + v3) - 2.f * v3;
    }
    int lo = tid & 15, hi = tid >> 4;
    smem[0][lo * 17 + hi] = v;
    __syncthreads();
    v = smem[0][hi * 17 + lo];
    {
        float v1 = __shfl_xor(v, 1, 32), v2 = __shfl_xor(v, 2, 32), v3 = __shfl_xor(v, 3, 32);
        v = (v + v1 + v2 + v3) - 2.f * v3;
    }
    {
        float v1 = __shfl_xor(v, 4, 32), v2 = __shfl_xor(v, 8, 32), v3 = __shfl_xor(v, 12, 32);
        v = (v + v1 + v2 + v3) - 2.f * v3;
    }
    smem[1][hi * 17 + lo] = v;
    __syncthreads();
    return smem[1][lo * 17 + hi] * 0.0625f;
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

// Fused QKV split + head-wise Q/K RMSNorm (d=128) + split-half RoPE + V copy in BF16 (1 launch instead of 3).
static __global__ void qkv_norm_rope_v_bf16_k(const hip_bfloat16* __restrict__ qkv,
                                              const hip_bfloat16* __restrict__ qw,
                                              const hip_bfloat16* __restrict__ kw,
                                              const float* __restrict__ pe,
                                              hip_bfloat16* __restrict__ q_out,
                                              hip_bfloat16* __restrict__ k_out,
                                              hip_bfloat16* __restrict__ v_out,
                                              int width, int pe_rows)
{
    __shared__ float wsq_q[2], wsq_k[2];
    int row = blockIdx.x, head = blockIdx.y, lane = threadIdx.x;
    const hip_bfloat16* base = qkv + size_t(row) * (3 * width) + head * 128;
    const hip_bfloat16* qin = base;
    const hip_bfloat16* kin = base + width;
    const hip_bfloat16* vin = base + 2 * width;

    float qa = float(qin[lane]), qb = float(qin[lane + 64]);
    float ka = float(kin[lane]), kb = float(kin[lane + 64]);
    float qsq = wave_sum(qa * qa + qb * qb);
    float ksq = wave_sum(ka * ka + kb * kb);
    if ((lane & 31) == 0) { wsq_q[lane >> 5] = qsq; wsq_k[lane >> 5] = ksq; }
    __syncthreads();
    float qinv = rsqrtf((wsq_q[0] + wsq_q[1]) * 0.0078125f + 1e-6f);
    float kinv = rsqrtf((wsq_k[0] + wsq_k[1]) * 0.0078125f + 1e-6f);
    qa = qa * qinv * float(qw[lane]);
    qb = qb * qinv * float(qw[lane + 64]);
    ka = ka * kinv * float(kw[lane]);
    kb = kb * kinv * float(kw[lane + 64]);
    if (pe)
    {
        int prow = row % pe_rows;
        float cs = pe[prow * 128 + 2 * lane], sn = pe[prow * 128 + 2 * lane + 1];
        float rqa = qa * cs - qb * sn, rqb = qa * sn + qb * cs;
        float rka = ka * cs - kb * sn, rkb = ka * sn + kb * cs;
        qa = rqa; qb = rqb; ka = rka; kb = rkb;
    }
    size_t out_off = size_t(row) * width + head * 128;
    q_out[out_off + lane] = hip_bfloat16(qa);
    q_out[out_off + lane + 64] = hip_bfloat16(qb);
    k_out[out_off + lane] = hip_bfloat16(ka);
    k_out[out_off + lane + 64] = hip_bfloat16(kb);
    v_out[out_off + lane] = vin[lane];
    v_out[out_off + lane + 64] = vin[lane + 64];
}

// Fused dequant(i32_ws) + Q/K RMSNorm (d=128) + RoPE + V write in BF16 (skips 38MB BF16 QKV roundtrip!).
static __global__ void dequant_qkv_norm_rope_v_bf16_k(const int32_t* __restrict__ in,
                                                      const float* __restrict__ row_s,
                                                      const float* __restrict__ col_s, int col_s_count,
                                                      const hip_bfloat16* __restrict__ qw,
                                                      const hip_bfloat16* __restrict__ kw,
                                                      const float* __restrict__ pe,
                                                      hip_bfloat16* __restrict__ q_out,
                                                      hip_bfloat16* __restrict__ k_out,
                                                      hip_bfloat16* __restrict__ v_out,
                                                      int width, int pe_rows)
{
    __shared__ float wsq_q[2], wsq_k[2];
    int row = blockIdx.x, head = blockIdx.y, lane = threadIdx.x;
    float rs = row_s[row];
    int hcol = head * 128;
    const int32_t* base = in + size_t(row) * (3 * width) + hcol;
    auto cs = [&](int idx) { return rs * col_s[col_s_count == 1 ? 0 : idx]; };

    float qa = float(hip_bfloat16(float(base[lane]) * cs(hcol + lane)));
    float qb = float(hip_bfloat16(float(base[lane + 64]) * cs(hcol + lane + 64)));
    float ka = float(hip_bfloat16(float(base[width + lane]) * cs(width + hcol + lane)));
    float kb = float(hip_bfloat16(float(base[width + lane + 64]) * cs(width + hcol + lane + 64)));
    hip_bfloat16 va = hip_bfloat16(float(base[2 * width + lane]) * cs(2 * width + hcol + lane));
    hip_bfloat16 vb = hip_bfloat16(float(base[2 * width + lane + 64]) * cs(2 * width + hcol + lane + 64));

    float qsq = wave_sum(qa * qa + qb * qb);
    float ksq = wave_sum(ka * ka + kb * kb);
    if ((lane & 31) == 0) { wsq_q[lane >> 5] = qsq; wsq_k[lane >> 5] = ksq; }
    __syncthreads();
    float qinv = rsqrtf((wsq_q[0] + wsq_q[1]) * 0.0078125f + 1e-6f);
    float kinv = rsqrtf((wsq_k[0] + wsq_k[1]) * 0.0078125f + 1e-6f);
    qa = qa * qinv * float(qw[lane]);
    qb = qb * qinv * float(qw[lane + 64]);
    ka = ka * kinv * float(kw[lane]);
    kb = kb * kinv * float(kw[lane + 64]);
    if (pe)
    {
        int prow = row % pe_rows;
        float c = pe[prow * 128 + 2 * lane], s = pe[prow * 128 + 2 * lane + 1];
        float rqa = qa * c - qb * s, rqb = qa * s + qb * c;
        float rka = ka * c - kb * s, rkb = ka * s + kb * c;
        qa = rqa; qb = rqb; ka = rka; kb = rkb;
    }
    size_t out_off = size_t(row) * width + hcol;
    q_out[out_off + lane] = hip_bfloat16(qa);
    q_out[out_off + lane + 64] = hip_bfloat16(qb);
    k_out[out_off + lane] = hip_bfloat16(ka);
    k_out[out_off + lane + 64] = hip_bfloat16(kb);
    v_out[out_off + lane] = va;
    v_out[out_off + lane + 64] = vb;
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
    __shared__ float smem[2][272], wmax[8];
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
    __shared__ float smem[2][272], wred[8];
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
    __shared__ float smem[2][272], wmax[8];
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

// Fused dequant(i32_ws) + SiTU + FWHT-256 + rowwise INT8 quant: eliminates 68MB BF16 up_gate roundtrip per layer!
static __global__ void dequant_situ_convrot256_quant_k(const int32_t* __restrict__ in,
                                                       const float* __restrict__ in_row_s,
                                                       const float* __restrict__ in_col_s, int col_s_count,
                                                       int8_t* __restrict__ q, float* __restrict__ out_scales, int k)
{
    __shared__ float smem[2][272], wmax[8];
    int r = blockIdx.x, tid = threadIdx.x, g = k >> 8;
    float rot[32];
    float tmax = 0.f;
    float rs = in_row_s[r];
    const int32_t* row = in + size_t(r) * (2 * k);
    for (int i = 0; i < g; ++i)
    {
        int col = (i << 8) + tid;
        float sh = rs * in_col_s[col_s_count == 1 ? 0 : col];
        float sg = rs * in_col_s[col_s_count == 1 ? 0 : k + col];
        float h = float(hip_bfloat16(float(row[col]) * sh));
        float gate = float(hip_bfloat16(float(row[k + col]) * sg));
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
        out_scales[r] = wmax[0];
    }
    __syncthreads();
    float inv = 1.f / wmax[0];
    int8_t* qrow = q + size_t(r) * k;
    for (int i = 0; i < g; ++i)
        qrow[(i << 8) + tid] = static_cast<int8_t>(fminf(fmaxf(rintf(rot[i] * inv), -128.f), 127.f));
}

// Fused split + SiTU in BF16 (eliminates two 34MB Slice copies per MOSS dense BF16 layer).
static __global__ void situ_split_bf16_k(const hip_bfloat16* __restrict__ up_gate,
                                         hip_bfloat16* __restrict__ out, int half, int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int r = i / half, c = i % half;
    const hip_bfloat16* row = up_gate + size_t(r) * (2 * half);
    float h = float(row[c]), g = float(row[half + c]);
    out[i] = hip_bfloat16((4.f * tanhf(.25f * g) / (1.f + expf(-g))) * (25.f * tanhf(h / 25.f)));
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

    struct LtCacheEntry
    {
        uint32_t magic;
        uint32_t version;
        int32_t hip_ver;
        char arch[32];
        int32_t mode, m, k, n;
        int32_t use_lt;
        hipblasLtMatmulAlgo_t algo;
    };
    static_assert(std::is_trivially_copyable_v<hipblasLtMatmulAlgo_t>, "hipblasLtMatmulAlgo_t must be POD");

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
    static constexpr size_t pin_chunk = 32 * 1024 * 1024;
    std::shared_ptr<Pool> pool = std::make_shared<Pool>();
    std::shared_ptr<void> weight_arena;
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
    std::map<std::tuple<int, int, int, int>, LtCacheEntry> lt_disk_cache;
    string lt_cache_path;
    char dev_arch[32] = {};
    int32_t hip_runtime_ver = 0;
    Tensor ones, zeros;

    void load_lt_cache()
    {
#ifdef _WIN32
        const char* tmp = std::getenv("TEMP");
        if (!tmp || !*tmp) tmp = std::getenv("LOCALAPPDATA");
        if (!tmp || !*tmp) return;
        lt_cache_path = string(tmp) + "\\anima_moss_lt_cache_v1.bin";
#else
        lt_cache_path = "/tmp/anima_moss_lt_cache_v1.bin";
#endif
        std::ifstream in(lt_cache_path, std::ios::binary);
        if (!in) return;
        LtCacheEntry e{};
        while (in.read(reinterpret_cast<char*>(&e), sizeof(e)))
        {
            if (e.magic == 0x4C544331u && e.version == 1u && e.hip_ver == hip_runtime_ver &&
                std::memcmp(e.arch, dev_arch, sizeof(dev_arch)) == 0)
            {
                lt_disk_cache[std::make_tuple(e.mode, e.m, e.k, e.n)] = e;
            }
        }
    }

    void append_lt_cache(int mode, int m, int k, int n, bool use_lt, const hipblasLtMatmulAlgo_t& algo)
    {
        if (lt_cache_path.empty()) return;
        LtCacheEntry e{};
        e.magic = 0x4C544331u;
        e.version = 1u;
        e.hip_ver = hip_runtime_ver;
        std::memcpy(e.arch, dev_arch, sizeof(dev_arch));
        e.mode = mode; e.m = m; e.k = k; e.n = n;
        e.use_lt = use_lt ? 1 : 0;
        e.algo = algo;
        lt_disk_cache[std::make_tuple(mode, m, k, n)] = e;
        std::ofstream out(lt_cache_path, std::ios::binary | std::ios::app);
        if (out) out.write(reinterpret_cast<const char*>(&e), sizeof(e));
    }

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

        bool cache_hit = false;
        auto cit = lt_disk_cache.find(key);
        if (cit != lt_disk_cache.end())
        {
            if (!cit->second.use_lt)
            {
                cache_hit = true;
                plan.use_lt = false;
            }
            else if (cit->second.algo.max_workspace_bytes <= lt_ws_bytes)
            {
                cache_hit = true;
                plan.use_lt = true;
                plan.algo = cit->second.algo;
            }
        }

        if (!cache_hit)
        {
            hipblasLtMatmulPreference_t pref;
            size_t ws = lt_ws_bytes;
            blas_check(hipblasLtMatmulPreferenceCreate(&pref));
            blas_check(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
            hipblasLtMatmulHeuristicResult_t heur[16];
            int found = 0;
            blas_check(hipblasLtMatmulAlgoGetHeuristic(lt, plan.desc, plan.la, plan.lb, plan.lc, plan.lc, pref, 16, heur, &found));
            (void)hipblasLtMatmulPreferenceDestroy(pref);

            if (found > 0)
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

                int limit = (mode == 2 || mode == 3) ? std::min(found, 8) : found;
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
            append_lt_cache(mode, m, k, n, plan.use_lt, plan.algo);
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

    Backend(const Device& dev, int mode = 0) : projection_mode(mode)
    {
        std::strncpy(dev_arch, dev.props.gcnArchName, sizeof(dev_arch) - 1);
        (void)hipRuntimeGetVersion(&hip_runtime_ver);
        load_lt_cache();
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

    struct BulkSpec
    {
        string key;
        const HipTensorInfo* info = nullptr;
        int w = 0, h = 0;
        bool want_bf16 = false;
        bool is_i8 = false;
        int convrot_gs = 0;
        const HipTensorInfo* scale_info = nullptr;
    };

    void bulk_upload_weights(const HipSafeTensors& file, const vector<BulkSpec>& specs, std::map<string, Tensor>& out_map)
    {
        if (specs.empty()) return;

        struct Task
        {
            int spec_idx = 0;
            bool is_scale = false;
            const HipTensorInfo* info = nullptr;
            bool want_bf16 = false;
            bool is_i8 = false;
            bool direct = false;
            size_t count = 0;
            size_t dst_bytes = 0;
            size_t arena_off = 0;
        };

        auto align256 = [](size_t v) { return (v + 255) & ~size_t(255); };
        vector<Task> direct_tasks, conv_tasks;
        direct_tasks.reserve(specs.size() * 2);
        size_t total_raw_bytes = 0;

        for (int idx = 0; idx < int(specs.size()); ++idx)
        {
            const auto& sp = specs[idx];
            if (sp.is_i8)
            {
                Task tw{idx, false, sp.info, false, true, true, size_t(area(sp.w, sp.h)), size_t(sp.info->bytes), 0};
                direct_tasks.push_back(tw);
                total_raw_bytes += size_t(sp.info->bytes);
                bool sc_direct = sp.scale_info->type == HipTensorInfo::F32;
                Task ts{idx, true, sp.scale_info, false, false, sc_direct, size_t(sp.scale_info->elements),
                        size_t(sp.scale_info->elements) * 4, 0};
                (sc_direct ? direct_tasks : conv_tasks).push_back(ts);
                total_raw_bytes += size_t(sp.scale_info->bytes);
            }
            else
            {
                size_t cnt = size_t(area(sp.w, sp.h));
                bool dir = (sp.want_bf16 && sp.info->type == HipTensorInfo::BF16) ||
                           (!sp.want_bf16 && sp.info->type == HipTensorInfo::F32);
                Task t{idx, false, sp.info, sp.want_bf16, false, dir, cnt, cnt * (sp.want_bf16 ? 2 : 4), 0};
                (dir ? direct_tasks : conv_tasks).push_back(t);
                total_raw_bytes += size_t(sp.info->bytes);
            }
        }

        std::sort(direct_tasks.begin(), direct_tasks.end(),
                  [](const Task& a, const Task& b) { return a.info->offset < b.info->offset; });
        std::sort(conv_tasks.begin(), conv_tasks.end(),
                  [](const Task& a, const Task& b) { return a.info->offset < b.info->offset; });

        size_t cur = 0;
        for (auto& t : direct_tasks) { t.arena_off = cur; cur = align256(cur + t.dst_bytes); }
        const size_t direct_bytes = cur;
        for (auto& t : conv_tasks) { t.arena_off = cur; cur = align256(cur + t.dst_bytes); }
        const size_t total_arena_bytes = std::max<size_t>(cur, 256);

        weight_arena = alloc_bytes(total_arena_bytes);
        uint8_t* arena_base = static_cast<uint8_t*>(weight_arena.get());

        struct Slice { uint64_t foff; size_t dst_off; size_t len; };
        constexpr size_t max_slice = 2 * 1024 * 1024;
#ifdef _WIN32
        vector<HANDLE> fhandles;
        if (!file.wide_path.empty())
        {
            fhandles.reserve(16);
            for (int t = 0; t < 16; ++t)
            {
                HANDLE h = CreateFileW(file.wide_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                       OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
                if (h == INVALID_HANDLE_VALUE) { for (auto x : fhandles) CloseHandle(x); fhandles.clear(); break; }
                fhandles.push_back(h);
            }
        }
#endif
        const int nthr =
#ifdef _WIN32
            !fhandles.empty() ? int(fhandles.size()) : 1;
#else
            1;
#endif

        // Persistent worker pool for the duration of bulk_upload_weights.
        std::mutex mu;
        std::condition_variable cv_go, cv_done;
        const vector<Slice>* cur_slices = nullptr;
        uint8_t* cur_dst = nullptr;
        std::atomic<size_t> next_slice{0};
        int active_workers = 0;
        uint64_t epoch = 0;
        bool stop_pool = false;
        vector<std::thread> workers;
        workers.reserve(nthr);
        for (int tid = 0; tid < nthr; ++tid)
        {
            workers.emplace_back([&, tid] {
                uint64_t seen = 0;
                for (;;)
                {
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_go.wait(lk, [&] { return stop_pool || epoch != seen; });
                        if (stop_pool) return;
                        seen = epoch;
                    }
                    const auto& sl = *cur_slices;
                    uint8_t* dst = cur_dst;
                    for (;;)
                    {
                        size_t i = next_slice.fetch_add(1, std::memory_order_relaxed);
                        if (i >= sl.size()) break;
                        const auto& s = sl[i];
#ifdef _WIN32
                        if (!fhandles.empty())
                        {
                            size_t done = 0;
                            while (done < s.len)
                            {
                                OVERLAPPED ov{};
                                uint64_t pos = s.foff + done;
                                ov.Offset = DWORD(pos & 0xffffffffULL);
                                ov.OffsetHigh = DWORD(pos >> 32);
                                DWORD rd = 0;
                                BOOL ok = ReadFile(fhandles[tid], dst + s.dst_off + done, DWORD(s.len - done), &rd, &ov);
                                if (!ok || rd == 0) break;
                                done += rd;
                            }
                            continue;
                        }
#endif
                        HipTensorInfo tmp{}; tmp.offset = s.foff; tmp.bytes = s.len;
                        file.read_raw(tmp, dst + s.dst_off);
                    }
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (--active_workers == 0) cv_done.notify_one();
                    }
                }
            });
        }

        struct PoolGuard
        {
            std::mutex& mu;
            std::condition_variable& cv_go;
            bool& stop_pool;
            vector<std::thread>& workers;
#ifdef _WIN32
            vector<HANDLE>& fhandles;
#endif
            ~PoolGuard()
            {
                { std::lock_guard<std::mutex> lk(mu); stop_pool = true; }
                cv_go.notify_all();
                for (auto& w : workers) if (w.joinable()) w.join();
#ifdef _WIN32
                for (auto h : fhandles) CloseHandle(h);
#endif
            }
        } pool_guard{mu, cv_go, stop_pool, workers
#ifdef _WIN32
                     , fhandles
#endif
        };

        auto run_slices = [&](const vector<Slice>& slices, uint8_t* dst) {
            if (slices.empty()) return;
            {
                std::lock_guard<std::mutex> lk(mu);
                cur_slices = &slices;
                cur_dst = dst;
                next_slice.store(0, std::memory_order_relaxed);
                active_workers = nthr;
                ++epoch;
            }
            cv_go.notify_all();
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&] { return active_workers == 0; });
        };

        // 1. Direct tasks: stream packed 32MB chunks directly into arena_base[0..direct_bytes).
        size_t ti = 0;
        vector<Slice> slices;
        for (size_t cstart = 0; cstart < direct_bytes; cstart += pin_chunk)
        {
            size_t clen = std::min(pin_chunk, direct_bytes - cstart);
            size_t cend = cstart + clen;
            slices.clear();
            while (ti < direct_tasks.size() && direct_tasks[ti].arena_off + direct_tasks[ti].dst_bytes <= cstart) ++ti;
            for (size_t j = ti; j < direct_tasks.size() && direct_tasks[j].arena_off < cend; ++j)
            {
                const auto& t = direct_tasks[j];
                size_t lo = std::max(t.arena_off, cstart);
                size_t hi = std::min(t.arena_off + t.dst_bytes, cend);
                for (size_t pos = lo; pos < hi; pos += max_slice)
                {
                    size_t n = std::min(max_slice, hi - pos);
                    slices.push_back({t.info->offset + (pos - t.arena_off), pos - cstart, n});
                }
            }
            if (pin_used[pin_idx]) hip_check(hipEventSynchronize(pin_ev[pin_idx]));
            run_slices(slices, static_cast<uint8_t*>(pin_stage[pin_idx]));
            hip_check(hipMemcpyAsync(arena_base + cstart, pin_stage[pin_idx], clen, hipMemcpyHostToDevice, nullptr));
            hip_check(hipEventRecord(pin_ev[pin_idx], nullptr));
            pin_used[pin_idx] = true;
            pin_idx ^= 1;
        }

        // 2. Conversion tasks: stage raw bytes through 32MB device scratch and convert in-place into arena.
        if (!conv_tasks.empty())
        {
            auto conv_dev = alloc_bytes(pin_chunk);
            for (const auto& t : conv_tasks)
            {
                size_t src_elem = t.info->type == HipTensorInfo::F32 ? 4 : 2;
                size_t dst_elem = t.want_bf16 ? 2 : 4;
                size_t max_elems = pin_chunk / src_elem;
                for (size_t eoff = 0; eoff < t.count; eoff += max_elems)
                {
                    size_t ecnt = std::min(max_elems, t.count - eoff);
                    size_t rbytes = ecnt * src_elem;
                    slices.clear();
                    for (size_t pos = 0; pos < rbytes; pos += max_slice)
                    {
                        size_t n = std::min(max_slice, rbytes - pos);
                        slices.push_back({t.info->offset + eoff * src_elem + pos, pos, n});
                    }
                    if (pin_used[pin_idx]) hip_check(hipEventSynchronize(pin_ev[pin_idx]));
                    run_slices(slices, static_cast<uint8_t*>(pin_stage[pin_idx]));
                    hip_check(hipMemcpyAsync(conv_dev.get(), pin_stage[pin_idx], rbytes, hipMemcpyHostToDevice, nullptr));
                    hip_check(hipEventRecord(pin_ev[pin_idx], nullptr));
                    pin_used[pin_idx] = true;
                    pin_idx ^= 1;
                    uint8_t* dst_p = arena_base + t.arena_off + eoff * dst_elem;
                    int grid = (int(ecnt) - 1) / 256 + 1;
                    if (t.want_bf16 && t.info->type == HipTensorInfo::F32)
                        f32_to_bf16<<<grid, 256>>>(static_cast<const float*>(conv_dev.get()), reinterpret_cast<hip_bfloat16*>(dst_p), int(ecnt));
                    else if (t.want_bf16 && t.info->type == HipTensorInfo::F16)
                        f16_to_bf16<<<grid, 256>>>(static_cast<const uint16_t*>(conv_dev.get()), reinterpret_cast<hip_bfloat16*>(dst_p), int(ecnt));
                    else if (!t.want_bf16 && t.info->type == HipTensorInfo::BF16)
                        bf16_to_f32<<<grid, 256>>>(static_cast<const hip_bfloat16*>(conv_dev.get()), reinterpret_cast<float*>(dst_p), int(ecnt));
                    else if (!t.want_bf16 && t.info->type == HipTensorInfo::F16)
                        f16_to_f32<<<grid, 256>>>(static_cast<const uint16_t*>(conv_dev.get()), reinterpret_cast<float*>(dst_p), int(ecnt));
                    else
                        throw std::runtime_error("unsupported weight conversion in bulk_upload_weights");
                    hip_check(hipGetLastError());
                }
            }
            hip_check(hipStreamSynchronize(nullptr));
        }
        else
        {
            for (int i = 0; i < 2; ++i)
                if (pin_used[i]) hip_check(hipEventSynchronize(pin_ev[i]));
        }

        // Populate out_map with aliasing shared_ptrs into weight_arena.
        vector<size_t> main_off(specs.size(), 0), scale_off(specs.size(), 0);
        for (const auto& t : direct_tasks) (t.is_scale ? scale_off : main_off)[t.spec_idx] = t.arena_off;
        for (const auto& t : conv_tasks) (t.is_scale ? scale_off : main_off)[t.spec_idx] = t.arena_off;
        for (int idx = 0; idx < int(specs.size()); ++idx)
        {
            const auto& sp = specs[idx];
            Tensor out;
            out.w = sp.w;
            out.h = sp.h;
            out.bf16 = !sp.is_i8 && sp.want_bf16;
            out.i8 = sp.is_i8;
            out.convrot_groupsize = sp.convrot_gs;
            out.data = std::shared_ptr<void>(weight_arena, arena_base + main_off[idx]);
            if (sp.is_i8)
            {
                out.scale = std::shared_ptr<void>(weight_arena, arena_base + scale_off[idx]);
                out.scale_count = int(sp.scale_info->elements);
            }
            out_map.emplace(sp.key, std::move(out));
        }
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

    void rms_adaln_qkv_norm_rope_bf16(const Tensor& x, const Tensor& norm_w, const Tensor& mod, int mod_offset,
                                      const Tensor& w_qkv, const Tensor& qw, const Tensor& kw, const Tensor& pe,
                                      Tensor& qn, Tensor& kn, Tensor& v)
    {
        qn = alloc(x.w, x.h, true);
        kn = alloc(x.w, x.h, true);
        v = alloc(x.w, x.h, true);
        if (w_qkv.i8)
        {
            ensure_i8_scratch(x.h, w_qkv.w, w_qkv.h);
            rms_adaln_convrot256_quant_bf16_k<<<x.h, 256>>>(
                x.bptr(), norm_w.bptr(), mod.bptr(), mod_offset,
                static_cast<int8_t*>(i8_ws), row_scale_ws, w_qkv.w);
            hip_check(hipGetLastError());
            run_i8_gemm(x.h, w_qkv.w, w_qkv.h, w_qkv.i8ptr());
            dequant_qkv_norm_rope_v_bf16_k<<<dim3(x.h, x.w / 128), 64>>>(
                static_cast<const int32_t*>(i32_ws), row_scale_ws, w_qkv.sptr(), w_qkv.scale_count,
                qw.bptr(), kw.bptr(), pe.empty() ? nullptr : pe.ptr(),
                qn.bptr(), kn.bptr(), v.bptr(), x.w, pe.empty() ? 1 : pe.h);
            hip_check(hipGetLastError());
            return;
        }
        auto qkv = rms_adaln_project_bf16(x, norm_w, mod, mod_offset, w_qkv);
        qkv_norm_rope_v_bf16_k<<<dim3(x.h, x.w / 128), 64>>>(
            qkv.bptr(), qw.bptr(), kw.bptr(), pe.empty() ? nullptr : pe.ptr(),
            qn.bptr(), kn.bptr(), v.bptr(), x.w, pe.empty() ? 1 : pe.h);
        hip_check(hipGetLastError());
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
        auto act = alloc(half, up_gate.h, true);
        int count = area(half, up_gate.h);
        situ_split_bf16_k<<<(count - 1) / 256 + 1, 256>>>(up_gate.bptr(), act.bptr(), half, count);
        hip_check(hipGetLastError());
        project_residual_bf16(x_res, act, w, mod, mod_offset);
    }

    // Fused MOSS FFN block: RMSNorm+AdaLN -> up_gate -> SiTU -> down + gated residual.
    // When both weights are INT8, skips materializing the 68MB BF16 up_gate intermediate completely!
    void rms_adaln_situ_ffn_residual_bf16(Tensor& x_res, const Tensor& norm_w, const Tensor& mod,
                                          int norm_mod_off, const Tensor& w_up, const Tensor& w_down, int res_mod_off)
    {
        if (w_up.i8 && w_down.i8)
        {
            ensure_i8_scratch(x_res.h, std::max(w_up.w, w_down.w), std::max(w_up.h, w_down.h));
            rms_adaln_convrot256_quant_bf16_k<<<x_res.h, 256>>>(
                x_res.bptr(), norm_w.bptr(), mod.bptr(), norm_mod_off,
                static_cast<int8_t*>(i8_ws), row_scale_ws, w_up.w);
            hip_check(hipGetLastError());
            run_i8_gemm(x_res.h, w_up.w, w_up.h, w_up.i8ptr());
            dequant_situ_convrot256_quant_k<<<x_res.h, 256>>>(
                static_cast<const int32_t*>(i32_ws), row_scale_ws, w_up.sptr(), w_up.scale_count,
                static_cast<int8_t*>(i8_ws), row_scale_ws, w_down.w);
            hip_check(hipGetLastError());
            project_int8_residual_from_scratch(x_res.h, w_down, x_res, mod, res_mod_off);
            return;
        }
        auto up = rms_adaln_project_bf16(x_res, norm_w, mod, norm_mod_off, w_up);
        situ_project_residual_bf16(x_res, up, w_down, mod, res_mod_off);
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
