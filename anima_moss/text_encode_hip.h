#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace native::hip_te {

struct Slice {
    uint64_t foff;
    size_t dst_off;
    size_t len;
};

struct MappedBuffer {
    void* host = nullptr;
    void* dev = nullptr;
    size_t bytes = 0;
    bool is_mapped = false;
    MappedBuffer() = default;
    ~MappedBuffer();
    MappedBuffer(const MappedBuffer&) = delete;
    MappedBuffer& operator=(const MappedBuffer&) = delete;
    void alloc_mapped(size_t nbytes);
    void alloc_device(size_t nbytes);
    void free_all();
};

class FileReaderPool {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    explicit FileReaderPool(const std::string& path, int threads = 16);
    ~FileReaderPool();
    FileReaderPool(const FileReaderPool&) = delete;
    FileReaderPool& operator=(const FileReaderPool&) = delete;
    void read_slices(const std::vector<Slice>& slices, void* dst_host);
    void start_read_async(std::vector<Slice> slices, void* dst_host);
    void wait_async();
};

// Stage from FileReaderPool into a device-only buffer via 32MBx2 pinned double buffering.
void upload_slices_to_device(FileReaderPool& reader, const std::vector<Slice>& slices,
                             size_t total_bytes, void* dst_dev, void* hip_stream);

void* create_event();
void destroy_event(void* ev);
void record_event(void* ev, void* hip_stream);
void sync_event(void* ev);
void sync_stream(void* hip_stream);

// INT8 ConvRot-256 linear: FP32 in/out using direct W8A32 kernel (no FP32 weight expansion).
void int8_convrot_linear_f32(const void* x_f32, int m, int k,
                             const void* w_i8, const void* w_scale_f32, int n,
                             void* y_f32, void* hip_stream);

// Fused Gated DeltaNet recurrent kernel (32 heads, d=128, FP32).
void delta_net_recurrent_f32(const float* q, const float* k, const float* v,
                             const float* beta, const float* decay,
                             float* out, int n, void* hip_stream);

// Release cached workspace allocations before denoiser sampling.
void release_scratch();

} // namespace native::hip_te
