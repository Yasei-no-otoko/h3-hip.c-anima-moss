#include "text_encode_hip.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace native::hip_te {
namespace {

static void hip_ok(hipError_t st) {
    if (st != hipSuccess)
        throw std::runtime_error(std::string("hip_te HIP error: ") + hipGetErrorString(st));
}

// Bank-conflict-free Radix-4 FWHT-256 using wave32 shfl_xor + 2-buffer 16x16 transpose.
__device__ __forceinline__ float fwht256_block(float v, float smem[2][272], int tid) {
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

static __global__ void fwht256_f32_k(const float* __restrict__ x, float* __restrict__ y, int k) {
    __shared__ float smem[2][272];
    int r = blockIdx.x, tid = threadIdx.x, g = k >> 8;
    const float* row = x + size_t(r) * k;
    float* out = y + size_t(r) * k;
    for (int i = 0; i < g; ++i)
        out[(i << 8) + tid] = fwht256_block(row[(i << 8) + tid], smem, tid);
}

// Direct W8A32 GEMM for small M (text encoder): reads INT8 weights directly without 4x FP32 expansion.
static __global__ void w8a32_gemm_k(const float* __restrict__ x,
                                    const int8_t* __restrict__ w,
                                    const float* __restrict__ sc,
                                    float* __restrict__ y,
                                    int m, int k, int n) {
    __shared__ float s_acc[4][4][8];
    int n0 = blockIdx.x * 4;
    int m0 = blockIdx.y * 4;
    int tid = threadIdx.x;
    int k4 = k >> 2;

    float acc[4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = 0.f;

    int m_cnt = min(4, m - m0);
    int n_cnt = min(4, n - n0);

    for (int ki = tid; ki < k4; ki += 256) {
        float4 xv[4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            if (mi < m_cnt) xv[mi] = reinterpret_cast<const float4*>(x + size_t(m0 + mi) * k)[ki];
            else xv[mi] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            if (ni < n_cnt) {
                uint32_t packed = reinterpret_cast<const uint32_t*>(w + size_t(n0 + ni) * k)[ki];
                float w0 = float(int8_t(packed & 0xffu));
                float w1 = float(int8_t((packed >> 8) & 0xffu));
                float w2 = float(int8_t((packed >> 16) & 0xffu));
                float w3 = float(int8_t((packed >> 24) & 0xffu));
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    float a = acc[mi][ni];
                    a = fmaf(xv[mi].x, w0, a);
                    a = fmaf(xv[mi].y, w1, a);
                    a = fmaf(xv[mi].z, w2, a);
                    a = fmaf(xv[mi].w, w3, a);
                    acc[mi][ni] = a;
                }
            }
        }
    }

    int lane = tid & 31, wave = tid >> 5;
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            float v = acc[mi][ni];
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
            if (lane == 0) s_acc[mi][ni][wave] = v;
        }
    }
    __syncthreads();
    if (tid < 16) {
        int mi = tid >> 2, ni = tid & 3;
        if (mi < m_cnt && ni < n_cnt) {
            float sum = 0.f;
            #pragma unroll
            for (int wv = 0; wv < 8; ++wv) sum += s_acc[mi][ni][wv];
            y[size_t(m0 + mi) * n + (n0 + ni)] = sum * sc[n0 + ni];
        }
    }
}

// Fused Gated DeltaNet recurrent kernel: grid(32, 4), block(128).
static __global__ void delta_net_recurrent_f32_k(const float* __restrict__ q,
                                                 const float* __restrict__ k,
                                                 const float* __restrict__ v,
                                                 const float* __restrict__ beta,
                                                 const float* __restrict__ decay,
                                                 float* __restrict__ out, int n) {
    __shared__ float sq[128], sk[128], red[4][32];
    int h = blockIdx.x;
    int v_base = blockIdx.y * 32;
    int tid = threadIdx.x;
    int v_col = tid & 31;
    int kg = tid >> 5;
    int k_base = kg * 32;
    int v_idx = v_base + v_col;

    float s[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) s[i] = 0.f;

    for (int t = 0; t < n; ++t) {
        size_t head_off = (size_t(t) * 32 + h) * 128;
        sq[tid] = q[head_off + tid];
        sk[tid] = k[head_off + tid];
        __syncthreads();

        float g = decay[size_t(t) * 32 + h];
        float b = beta[size_t(t) * 32 + h];
        float vv = v[head_off + v_idx];

        float pred = 0.f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            s[i] *= g;
            pred = fmaf(s[i], sk[k_base + i], pred);
        }
        red[kg][v_col] = pred;
        __syncthreads();

        float tot_pred = red[0][v_col] + red[1][v_col] + red[2][v_col] + red[3][v_col];
        float upd = (vv - tot_pred) * b;

        float y = 0.f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            s[i] = fmaf(sk[k_base + i], upd, s[i]);
            y = fmaf(s[i], sq[k_base + i], y);
        }
        red[kg][v_col] = y;
        __syncthreads();

        if (kg == 0)
            out[head_off + v_idx] = red[0][v_col] + red[1][v_col] + red[2][v_col] + red[3][v_col];
        __syncthreads();
    }
}

struct RotScratch {
    void* ptr = nullptr;
    size_t cap = 0;
    void* ensure(size_t bytes) {
        if (bytes > cap) {
            if (ptr) (void)hipFree(ptr);
            hip_ok(hipMalloc(&ptr, bytes));
            cap = bytes;
        }
        return ptr;
    }
    void release() {
        if (ptr) {
            (void)hipDeviceSynchronize();
            (void)hipFree(ptr);
            ptr = nullptr;
            cap = 0;
        }
    }
    ~RotScratch() { release(); }
};

RotScratch& rot_scratch() {
    static RotScratch s;
    return s;
}

} // namespace

MappedBuffer::~MappedBuffer() { free_all(); }

void MappedBuffer::alloc_mapped(size_t nbytes) {
    free_all();
    nbytes = std::max<size_t>(nbytes, 256);
    hip_ok(hipHostMalloc(&host, nbytes, hipHostMallocMapped));
    hip_ok(hipHostGetDevicePointer(&dev, host, 0));
    bytes = nbytes;
    is_mapped = true;
}

void MappedBuffer::alloc_device(size_t nbytes) {
    free_all();
    nbytes = std::max<size_t>(nbytes, 256);
    hip_ok(hipMalloc(&dev, nbytes));
    host = nullptr;
    bytes = nbytes;
    is_mapped = false;
}

void MappedBuffer::free_all() {
    if (is_mapped) {
        if (host) (void)hipHostFree(host);
    } else {
        if (dev) (void)hipFree(dev);
    }
    host = nullptr;
    dev = nullptr;
    bytes = 0;
    is_mapped = false;
}

struct FileReaderPool::Impl {
#ifdef _WIN32
    std::vector<HANDLE> fhandles;
#endif
    std::string fallback_path;
    std::mutex mu;
    std::condition_variable cv_go, cv_done;
    std::vector<Slice> cur_slices;
    uint8_t* cur_dst = nullptr;
    std::atomic<size_t> next_idx{0};
    int active = 0;
    uint64_t epoch = 0;
    bool stop = false;
    bool busy = false;
    std::vector<std::thread> workers;

    Impl(const std::string& path, int threads) : fallback_path(path) {
        int nthr = 1;
#ifdef _WIN32
        int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        if (wlen > 0) {
            std::wstring wide(wlen - 1, L'\0');
            MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wide.data(), wlen);
            fhandles.reserve(threads);
            for (int i = 0; i < threads; ++i) {
                HANDLE h = CreateFileW(wide.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                       OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
                if (h == INVALID_HANDLE_VALUE) {
                    for (auto x : fhandles) CloseHandle(x);
                    fhandles.clear();
                    break;
                }
                fhandles.push_back(h);
            }
            if (!fhandles.empty()) nthr = int(fhandles.size());
        }
#endif
        workers.reserve(nthr);
        for (int tid = 0; tid < nthr; ++tid) {
            workers.emplace_back([this, tid] {
                uint64_t seen = 0;
                for (;;) {
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_go.wait(lk, [&] { return stop || epoch != seen; });
                        if (stop) return;
                        seen = epoch;
                    }
                    const auto& sl = cur_slices;
                    uint8_t* dst = cur_dst;
                    for (;;) {
                        size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                        if (i >= sl.size()) break;
                        const auto& s = sl[i];
#ifdef _WIN32
                        if (!fhandles.empty()) {
                            size_t done = 0;
                            while (done < s.len) {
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
                        std::ifstream f(fallback_path, std::ios::binary);
                        f.seekg(std::streamoff(s.foff));
                        f.read(reinterpret_cast<char*>(dst + s.dst_off), std::streamsize(s.len));
                    }
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (--active == 0) {
                            busy = false;
                            cv_done.notify_one();
                        }
                    }
                }
            });
        }
    }

    ~Impl() {
        wait_async();
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_go.notify_all();
        for (auto& w : workers) if (w.joinable()) w.join();
#ifdef _WIN32
        for (auto h : fhandles) CloseHandle(h);
#endif
    }

    void start_async(std::vector<Slice> slices, void* dst) {
        wait_async();
        if (slices.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            cur_slices = std::move(slices);
            cur_dst = static_cast<uint8_t*>(dst);
            next_idx.store(0, std::memory_order_relaxed);
            active = int(workers.size());
            busy = true;
            ++epoch;
        }
        cv_go.notify_all();
    }

    void wait_async() {
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&] { return !busy; });
    }
};

FileReaderPool::FileReaderPool(const std::string& path, int threads)
    : impl(std::make_unique<Impl>(path, threads)) {}
FileReaderPool::~FileReaderPool() = default;

void FileReaderPool::read_slices(const std::vector<Slice>& slices, void* dst_host) {
    impl->start_async(slices, dst_host);
    impl->wait_async();
}

void FileReaderPool::start_read_async(std::vector<Slice> slices, void* dst_host) {
    impl->start_async(std::move(slices), dst_host);
}

void FileReaderPool::wait_async() {
    impl->wait_async();
}

void upload_slices_to_device(FileReaderPool& reader, const std::vector<Slice>& slices,
                             size_t total_bytes, void* dst_dev, void* hip_stream) {
    if (slices.empty() || total_bytes == 0) return;
    hipStream_t stream = static_cast<hipStream_t>(hip_stream);
    constexpr size_t chunk = 32 * 1024 * 1024;
    constexpr size_t max_slice = 2 * 1024 * 1024;
    void* stage[2] = {nullptr, nullptr};
    hipEvent_t ev[2] = {nullptr, nullptr};
    bool used[2] = {false, false};
    size_t st_sz = std::min(chunk, total_bytes);
    for (int i = 0; i < 2; ++i) {
        hip_ok(hipHostMalloc(&stage[i], st_sz));
        hip_ok(hipEventCreate(&ev[i]));
    }
    struct Guard {
        void** stage; hipEvent_t* ev;
        ~Guard() {
            for (int i = 0; i < 2; ++i) {
                if (ev[i]) (void)hipEventDestroy(ev[i]);
                if (stage[i]) (void)hipHostFree(stage[i]);
            }
        }
    } guard{stage, ev};

    std::vector<Slice> sorted = slices;
    std::sort(sorted.begin(), sorted.end(), [](const Slice& a, const Slice& b) { return a.dst_off < b.dst_off; });
    uint8_t* dev_base = static_cast<uint8_t*>(dst_dev);
    size_t si = 0;
    int idx = 0;
    std::vector<Slice> cur;
    for (size_t cstart = 0; cstart < total_bytes; cstart += st_sz) {
        size_t clen = std::min(st_sz, total_bytes - cstart);
        size_t cend = cstart + clen;
        cur.clear();
        while (si < sorted.size() && sorted[si].dst_off + sorted[si].len <= cstart) ++si;
        for (size_t j = si; j < sorted.size() && sorted[j].dst_off < cend; ++j) {
            size_t lo = std::max(sorted[j].dst_off, cstart);
            size_t hi = std::min(sorted[j].dst_off + sorted[j].len, cend);
            for (size_t pos = lo; pos < hi; pos += max_slice) {
                size_t n = std::min(max_slice, hi - pos);
                cur.push_back({sorted[j].foff + (pos - sorted[j].dst_off), pos - cstart, n});
            }
        }
        if (used[idx]) hip_ok(hipEventSynchronize(ev[idx]));
        reader.read_slices(cur, stage[idx]);
        hip_ok(hipMemcpyAsync(dev_base + cstart, stage[idx], clen, hipMemcpyHostToDevice, stream));
        hip_ok(hipEventRecord(ev[idx], stream));
        used[idx] = true;
        idx ^= 1;
    }
    for (int i = 0; i < 2; ++i)
        if (used[i]) hip_ok(hipEventSynchronize(ev[i]));
}

void* create_event() {
    hipEvent_t ev = nullptr;
    hip_ok(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
    return ev;
}
void destroy_event(void* ev) { if (ev) (void)hipEventDestroy(static_cast<hipEvent_t>(ev)); }
void record_event(void* ev, void* hip_stream) {
    hip_ok(hipEventRecord(static_cast<hipEvent_t>(ev), static_cast<hipStream_t>(hip_stream)));
}
void sync_event(void* ev) { hip_ok(hipEventSynchronize(static_cast<hipEvent_t>(ev))); }
void sync_stream(void* hip_stream) { hip_ok(hipStreamSynchronize(static_cast<hipStream_t>(hip_stream))); }

void int8_convrot_linear_f32(const void* x_f32, int m, int k,
                             const void* w_i8, const void* w_scale_f32, int n,
                             void* y_f32, void* hip_stream) {
    hipStream_t stream = static_cast<hipStream_t>(hip_stream);
    float* rot = static_cast<float*>(rot_scratch().ensure(size_t(m) * k * sizeof(float)));
    fwht256_f32_k<<<m, 256, 0, stream>>>(static_cast<const float*>(x_f32), rot, k);
    hip_ok(hipGetLastError());
    dim3 grid((n + 3) / 4, (m + 3) / 4);
    w8a32_gemm_k<<<grid, 256, 0, stream>>>(
        rot, static_cast<const int8_t*>(w_i8), static_cast<const float*>(w_scale_f32),
        static_cast<float*>(y_f32), m, k, n);
    hip_ok(hipGetLastError());
}

void delta_net_recurrent_f32(const float* q, const float* k, const float* v,
                             const float* beta, const float* decay,
                             float* out, int n, void* hip_stream) {
    hipStream_t stream = static_cast<hipStream_t>(hip_stream);
    delta_net_recurrent_f32_k<<<dim3(32, 4), 128, 0, stream>>>(q, k, v, beta, decay, out, n);
    hip_ok(hipGetLastError());
}

void release_scratch() {
    rot_scratch().release();
}

} // namespace native::hip_te
