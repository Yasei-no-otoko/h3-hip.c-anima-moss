#include "native_pipeline.h"
#include <ATen/ATen.h>
#include <ATen/CPUGeneratorImpl.h>
#include <ATen/ops/empty_cuda_dispatch.h>
#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>
#include <charconv>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace fs = std::filesystem;
using Microsoft::WRL::ComPtr;

namespace native {
static void hresult(HRESULT result)
{
    TORCH_CHECK(SUCCEEDED(result), "PNG encoder HRESULT ", result);
}

static void save_png(const fs::path& path, int size, std::vector<unsigned char>& rgb)
{
    TORCH_CHECK(rgb.size() == size_t(size) * size * 3 && rgb.size() <= UINT_MAX, "Wrong decoded RGB size");
    hresult(CoInitializeEx(nullptr, COINIT_MULTITHREADED));
    struct ReleaseCOM { ~ReleaseCOM() { CoUninitialize(); } } release;
    ComPtr<IWICImagingFactory> factory;
    hresult(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&factory)));
    ComPtr<IWICStream> stream;
    hresult(factory->CreateStream(&stream));
    hresult(stream->InitializeFromFilename(path.c_str(), GENERIC_WRITE));
    ComPtr<IWICBitmapEncoder> encoder;
    hresult(factory->CreateEncoder(GUID_ContainerFormatPng, nullptr, &encoder));
    hresult(encoder->Initialize(stream.Get(), WICBitmapEncoderNoCache));
    ComPtr<IWICBitmapFrameEncode> frame;
    hresult(encoder->CreateNewFrame(&frame, nullptr));
    hresult(frame->Initialize(nullptr));
    hresult(frame->SetSize(size, size));
    auto fmt = GUID_WICPixelFormat24bppBGR;
    hresult(frame->SetPixelFormat(&fmt));
    TORCH_CHECK(fmt == GUID_WICPixelFormat24bppBGR, "PNG encoder requires an unexpected pixel format");
    for (size_t i = 0; i < rgb.size(); i += 3) std::swap(rgb[i], rgb[i + 2]);
    hresult(frame->WritePixels(size, size * 3, UINT(rgb.size()), rgb.data()));
    hresult(frame->Commit());
    hresult(encoder->Commit());
}

template<typename T> static T number(const std::string& value)
{
    T result;
    auto end = value.data() + value.size();
    auto parsed = std::from_chars(value.data(), end, result);
    TORCH_CHECK(parsed.ec == std::errc() && parsed.ptr == end, "Invalid integer: ", value);
    return result;
}

static void dump(const fs::path& dir, const char* name, const std::vector<float>& values)
{
    if (dir.empty()) return;
    std::ofstream out(dir / name, std::ios::binary);
    out.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
    out.close();
    TORCH_CHECK(out, "Could not write ", name);
}

static std::vector<float> floats(const at::Tensor& cpu)
{
    auto ptr = cpu.const_data_ptr<float>();
    return {ptr, ptr + cpu.numel()};
}

int generate(int argc, char** argv)
{
    TORCH_CHECK(argc == 13 || argc == 14,
                "generate anima|moss denoiser encoder vae tokenizer_dir prompt.txt image.png size steps seed fp32|bf16x2|bf16|auto [trace_dir]");
    const std::string kind(argv[2]), precision(argv[12]);
    TORCH_CHECK(kind == "anima" || kind == "moss", "Unknown model: ", kind);
    TORCH_CHECK(precision == "fp32" || precision == "bf16x2" || precision == "bf16" || precision == "auto",
                "Unknown projection precision: ", precision);
    const bool auto_dtype = (precision == "bf16" || precision == "auto");
    int size = number<int>(argv[9]), steps = number<int>(argv[10]);
    uint64_t seed = number<uint64_t>(argv[11]);
    TORCH_CHECK(size > 0 && size % 16 == 0 && int64_t(size) * size <= INT_MAX / 3 && steps > 0 && steps < INT_MAX,
                "Expected a positive image size divisible by 16 and positive step count");
    std::ifstream input(fs::u8path(argv[7]), std::ios::binary);
    TORCH_CHECK(input, "Cannot open UTF-8 prompt file: ", argv[7]);
    std::string prompt((std::istreambuf_iterator<char>(input)), {});
    TORCH_CHECK(!input.bad(), "Cannot read prompt");
    fs::path trace;
    if (argc == 14) { trace = fs::u8path(argv[13]); fs::create_directories(trace); }
    // A reference to the HIP library is required for ATen's GPU operator registrations on Windows.
    at::cuda::empty({0}, at::TensorOptions().device(at::kCUDA));
    // Match ComfyUI's AMD RDNA policy: avoid MIOpen's ~15s cold DLL/solver startup on gfx1151.
    at::globalContext().setUserEnabledCuDNN(false);
    const bool anima = kind == "anima";
    int side = size / (anima ? 8 : 16);
    auto start = std::chrono::steady_clock::now(), last = start;
    auto stage = [&](const char* key) {
        auto now = std::chrono::steady_clock::now();
        std::cout << key << "_s=" << std::chrono::duration<double>(now - last).count() << std::endl;
        last = now;
    };
    std::vector<int> qwen_ids[2], t5_ids[2];
    for (int j = 0; j < 2; ++j)
        tokenize(kind, argv[6], j == 0 ? prompt : "", qwen_ids[j], t5_ids[j]);
    std::vector<float> ctx[2];
    int tokens[2] = {};
    encode(kind, argv[4], argv[3], qwen_ids, t5_ids, ctx, tokens, auto_dtype);
    for (int j = 0; j < 2; ++j) {
        TORCH_CHECK(tokens[j] > 0 && ctx[j].size() == size_t(tokens[j]) * (anima ? 1024 : 4096), "Invalid encoder result");
        dump(trace, j == 0 ? "positive.f32" : "negative.f32", ctx[j]);
    }
    stage("conditioning");
    auto rng = at::detail::createCPUGenerator(seed);
    auto noise = floats(at::randn({1, anima ? 16 : 128, side, side}, rng, at::TensorOptions().dtype(at::kFloat)));
    const float shift = anima ? 3.f : 5.f;
    float end = shift * .001f / (1.f + (shift - 1.f) * .001f);
    auto t = at::linspace(1.f, end, steps + 1, at::kFloat).narrow(0, 0, steps);
    auto sigmas = floats(shift * t / (1.f + (shift - 1.f) * t));
    sigmas.push_back(0);
    dump(trace, "noise.f32", noise);
    dump(trace, "sigmas.f32", sigmas);
    auto latent = sample(kind, argv[3], side, noise, ctx, sigmas, anima ? 4.f : 3.f, precision);
    dump(trace, "latent.f32", latent);
    stage("sampling");
    auto rgb = decode(kind, argv[5], latent, side, side, auto_dtype);
    save_png(fs::u8path(argv[8]), size, rgb);
    stage("decode_png");
    std::cout << "total_s=" << std::chrono::duration<double>(last - start).count() << '\n';
    return 0;
}
}
