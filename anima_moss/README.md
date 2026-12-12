# Anima and MOSS-Image on Vulkan and HIP

The Windows HIP executable has two interfaces: `generate` runs the entire
plain-text-to-PNG pipeline in C++, and the original step/stream interface runs
only the denoiser. The Vulkan executable implements the latter interface only.

## Standalone HIP generation (Windows, gfx1151)

`generate` takes a UTF-8 prompt, seed and three local checkpoints. It tokenizes
the prompt, runs Qwen3 and the LLM adapter (Anima) or Qwen3.5 with DeltaNet
and INT8 ConvRot encoder weights (MOSS), samples on the GPU with Euler CFG,
decodes with the single-frame Wan or Flux2 VAE, and writes an RGB PNG with
Windows Imaging Component. It does not start Python, import ComfyUI, or take
stock token IDs, embeddings, noise or latents as inputs. It **does** link
LibTorch's native CPU and ROCm libraries (ATen); this is not a torch-free binary.

Configure from an **x64 VS 2022 developer PowerShell** at the repository root.
Inside this fork, `H3_HIP_SOURCE_DIR` defaults to the repository root (`kernels/`)
and `H3_SOURCE_DIR` defaults to the vendored Apache-2.0 subset of
`nihui/h3-ncnn-vulkan` (`anima_moss/third_party/h3-ncnn-vulkan`). Provide an
ncnn Vulkan SDK, a local SentencePiece v0.2.0 checkout, simdjson's CMake prefix,
and a ROCm LibTorch distribution matching the SDK. With the tested ROCm PyTorch
wheel, use the SDK's `clang-cl` for ABI compatibility:

```powershell
$src = '.\anima_moss'
$ncnn = 'C:\deps\ncnn-20261020-windows-vs2022\x64\lib\cmake\ncnn'
$sdk = 'C:\path\to\Python313\Lib\site-packages\_rocm_sdk_devel'
$pkg = Split-Path $sdk
$clang = "$sdk\lib\llvm\bin\clang-cl.exe"
$prefix = 'C:\deps\simdjson'
$sp = 'C:\deps\sentencepiece'
# ROCm 10.3 (Python 3.13) keeps gfx1151 libraries inside _rocm_sdk_libraries\bin.
# On older ROCm 7.14 wheels, put _rocm_sdk_libraries_gfx1151\bin ahead of _rocm_sdk_libraries\bin.
$env:PATH = "$pkg\torch\lib;$pkg\_rocm_sdk_libraries\bin;$pkg\_rocm_sdk_core\bin;$pkg\_rocm_sdk_devel\bin;$prefix\bin;$env:PATH"
cmake -S $src -B build-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 "-DCMAKE_C_COMPILER=$clang" "-DCMAKE_CXX_COMPILER=$clang" "-Dncnn_DIR=$ncnn" "-DHIP_SDK_DIR=$sdk" "-DROCM_TORCH_DIR=$pkg\torch" "-DSENTENCEPIECE_SOURCE_DIR=$sp" "-DCMAKE_PREFIX_PATH=$prefix"
cmake --build build-native --target denoise_hip denoise tokenize_test
.\build-native\tokenize_test.exe C:\path\to\ComfyUI\comfy\text_encoders
$exe = '.\build-native\denoise_hip.exe'
```

`-DCMAKE_POLICY_VERSION_MINIMUM=3.5` is needed when configuring SentencePiece v0.2.0
with CMake 4.x. On ROCm 10.3, `CMakeLists.txt` passes `--rocm-path` and
`--rocm-device-lib-path` from `HIP_SDK_DIR` to `hipcc`, and `generate.cpp`
disables MIOpen (`setUserEnabledCuDNN(false)`) to match ComfyUI's RDNA policy.
The tokenizer reads the `qwen25_tokenizer`, `qwen35_tokenizer`, and `t5_tokenizer`
data directories; it does not execute code from them.

```powershell
$anima = '.\models\diffusion_models\anima-base-v1.0.safetensors'
$moss_i8 = '.\models\diffusion_models\moss_image_base_int8_convrot.safetensors'
$assets = '.\comfy\text_encoders'
$aenc = '.\models\text_encoders\qwen_3_06b_base.safetensors'
$menc = '.\models\text_encoders\qwen3.5_9b_int8_convrot.safetensors'
$avae = '.\models\vae\qwen_image_vae.safetensors'
$mvae = '.\models\vae\flux2-vae.safetensors'
[IO.File]::WriteAllText("$PWD\prompt.txt", 'A red ceramic teapot on a wooden table, soft morning light, watercolor illustration.', [Text.UTF8Encoding]::new($false))
& $exe generate anima $anima $aenc $avae $assets prompt.txt anima.png 512 12 42 auto
& $exe generate moss $moss_i8 $menc $mvae $assets prompt.txt moss.png 512 12 42 auto
```

The last four arguments are square image size (a positive multiple of 16),
steps, seed, and precision mode (`fp32`, `bf16x2`, `bf16`, or `auto`).
- `auto` / `bf16` matches ComfyUI's automatic ROCm execution without
  `f32<->bf16` conversion loss: all denoiser activations, norms, modulations,
  RoPE, residuals, cross-attention and `B=2` batched CFG run natively in BF16
  (`hipblasLt BB->BB` + `h3_launch_sdpa_bf16`); INT8 ConvRot checkpoints such
  as `moss_image_base_int8_convrot.safetensors` load directly from memory-mapped
  safetensors via pinned double-buffered H2D staging and execute fused
  Radix-4 FWHT-256 (`RMSNorm+AdaLN+ConvRot+INT8`, `SiTU+ConvRot+INT8`) ->
  `hipblasLt I8xI8->I32` -> vectorized dequant+residual kernels; Anima's LLM
  adapter runs in BF16; Wan VAE runs in BF16 and Flux2 VAE runs in FP16 with
  ATen SDPA.
- `fp32` runs exact FP32 (`hipblasLt SS->SS` + H3 hipBLAS FP32 SDPA + FP32
  adapter/VAEs).
- `bf16x2` splits FP32 activations into BF16 high/residual parts and accumulates
  two `BB->SS` projections into FP32 (with FP32 adapter/VAEs).
An optional final directory receives the raw positive/negative conditioning,
starting noise, sigma schedule and final diffusion-space latent as FP32 files.

This example supports batch one, one still image, an empty negative prompt,
`sgm_uniform` and model-specific CFG (4 or 3). Weighted prompts, textual
inversion, video, references, masks and LoRAs are outside the tested scope.

### Compare the entire native pipeline

With the clean `$stock` checkout described below (use `--precision auto --stock-dtype auto`
for direct native BF16 / INT8 ConvRot comparison, or `--precision fp32|bf16x2 --stock-dtype fp32`
for the strict FP32 parity baseline; add `--dynamic-vram` to enable `comfy-aimdo`
DynamicVRAM on stock ComfyUI matching `run_comfyui_rocm_latest_py313.bat`):

```powershell
$common = @('--backend', 'native', '--precision', 'auto', '--stock-dtype', 'auto', '--dynamic-vram', '--stock', $stock, '--exe', $exe, '--out', '.\e2e-native')
python "$src\e2e.py" anima @common --weights $anima --encoder $aenc --vae $avae
python "$src\e2e.py" moss @common --weights $moss_i8 --encoder $menc --vae $mvae
```

Only the test harness needs Python. Both `compare.py` and `e2e.py` disable
xformers and select PyTorch cross-attention on the stock path, matching
`run_comfyui_rocm_latest_py313.bat`. `e2e.py` runs stock generation and then
starts a separate native process, verifies the initial noise hash and all
sigmas, and compares the two conditioning tensors, post-latent-format outputs
and **saved PNGs**. It writes the stock/native PNGs and a JSON report even when
the latent or RGB error exceeds the parity threshold; in that case it exits
nonzero. Run comparisons sequentially on the same GPU. Model loads and PNG
saving are included; the native wall time also includes process startup.

#### ROCm 10.3 vs ComfyUI `v0.48.0` + `comfy-kitchen 0.2.43` + `comfy-aimdo 0.6.2`

Measured sequentially on Radeon 8060S (`gfx1151`), Windows, Python `3.13.17`,
PyTorch `2.17.0a0+rocm10.3.0a20261203`, HIP `7.18.26482`, clean ComfyUI
`v0.48.0` (`96489a7`), `comfy-kitchen 0.2.43` (HIP backend + INT8 attention
enabled), `comfy-aimdo 0.6.2`, with the prompt above, 512 x 512, seed 42, 12
steps, one run per configuration, without conda/miniforge on `PATH`.
The standalone binary includes 1-arena 16-thread parallel `ReadFile` weight
upload, persistent `hipblasLt` algorithm caching, binary tokenizer caching
with single-pass pos/neg tokenization, double-buffered zero-copy layer
streaming with direct W8A32 text-encoder projections and a fused Gated
DeltaNet HIP kernel, wave32 `__shfl_xor` Radix-4 FWHT-256 with fused
`dequant+SiTU+FWHT` / `dequant+QKV-norm+RoPE+V`, and parallel 1-arena VAE
decoder loading.

Single-step denoiser (`compare.py`, median of 3 warm steps):

| Model | Weights / dtype | Latent H x W / tokens | HIP cold (s) | HIP warm (ms) | Stock warm (ms) | Warm speedup | Relative RMSE |
|---|---|---:|---:|---:|---:|---:|---:|
| Anima | BF16 (`--dtype bf16`) | 64 x 64 / 512 | 1.19 | 284.3 | 693.9 | 2.44x | 6.34e-3 |
| MOSS | INT8 ConvRot direct (`--dtype bf16`) | 32 x 32 / 28 | 1.61 | 397.8 | 887.4 | 2.23x | 1.36e-1 |
| Anima | FP32 | 64 x 64 / 512 | 2.63 | 780.0 | 1008.7 | 1.29x | 2.39e-6 |
| MOSS | Dense FP32 | 32 x 32 / 28 | 5.94 | 1776.7 | 6862.3 | 3.86x | 1.73e-5 |

Full prompt-to-PNG E2E (`e2e.py`):

| Model | Comparison | `aimdo` (`--dynamic-vram`) | Stock (s) | Native wall (s) | Native internal (s) | Stock / wall | Stock / internal | Native stages (cond / sample / decode) | Latent relative RMSE | RGB8 RMSE (max) |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| Anima | `auto` vs stock `auto` (BF16) | On (`0.6.2`) | 10.41 | 9.36 | 7.63 | 1.11x | 1.36x | 1.52 / 5.15 / 0.96 s | 0.033228 | 4.756 (176) |
| MOSS | `auto` INT8 ConvRot direct vs stock `auto` | On (`0.6.2`) | 20.08 | 16.95 | 14.47 | 1.18x | 1.39x | 2.04 / 11.18 / 1.25 s | 0.111693 | 2.216 (33) |
| MOSS | `auto` dense BF16 vs stock `auto` | On (`0.6.2`) | 22.26 | 19.56 | 16.05 | 1.14x | 1.39x | 2.08 / 12.80 / 1.18 s | 0.107808 | 3.155 (63) |
| Anima | `bf16x2` vs stock FP32 | On (`0.6.2`) | 36.89 | 21.78 | 19.39 | 1.69x | 1.90x | 1.34 / 16.61 / 1.44 s | 0.003855 | 0.843 (38) |
| MOSS | `bf16x2` vs stock FP32 | On (`0.6.2`) | 200.50 | 48.48 | 44.54 | 4.14x | 4.50x | 2.16 / 38.12 / 4.26 s | 0.002393 | 0.142 (1) |
| Anima | `auto` vs stock `auto` (BF16) | Off | 12.36 | 9.37 | 7.71 | 1.32x | 1.60x | 1.53 / 5.22 / 0.96 s | 0.033228 | 4.756 (176) |
| MOSS | `auto` INT8 ConvRot direct vs stock `auto` | Off | 32.14 | 16.57 | 14.67 | 1.94x | 2.19x | 2.03 / 11.60 / 1.05 s | 0.111693 | 2.216 (33) |

Stage breakdown of stock ComfyUI `v0.48.0` + `comfy-kitchen 0.2.43` + `comfy-aimdo 0.6.2`
(`--dynamic-vram`, warm OS page cache, excluding PNG save) vs optimized native internal stages:

| Model | Stock `cond` (s) | Stock `sample` (s) | Stock `vae` (s) | Stock `total` (s) | Native internal (cond / sample / decode) |
|---|---:|---:|---:|---:|---|
| Anima `auto` (BF16) | 1.86 | 6.86 | 1.09 | 9.81 | 7.63 s (1.52 / 5.15 / 0.96 s) |
| MOSS `auto` INT8 ConvRot | 4.96 | 13.16 | 0.98 | 19.10 | 14.47 s (2.04 / 11.18 / 1.25 s) |
| MOSS `auto` dense BF16 | 6.14 | 14.70 | 1.08 | 21.92 | 16.05 s (2.08 / 12.80 / 1.18 s) |

With these optimizations, the standalone binary beats official ComfyUI `v0.48.0`
+ `comfy-kitchen 0.2.43` + `comfy-aimdo 0.6.2` (`--dynamic-vram`) end-to-end on
wall-clock time across every tested configuration — **1.11x–1.18x** wall-clock
(**1.36x–1.39x** internal) in `auto` mode, **1.69x / 4.14x** on FP32-baseline
`bf16x2` (with RGB8 RMSE `0.843` for Anima and `0.142`, max diff `1`, for MOSS),
and **1.32x / 1.94x** with DynamicVRAM disabled. Positive/negative conditioning
relative RMSE improved to `9.93e-5 / 1.25e-4` (MOSS `auto`) and
`3.23e-6 / 5.23e-6` (MOSS `bf16x2`).

#### Earlier ROCm 10.3 vs ComfyUI `5f0c464` (without `--dynamic-vram`, `comfy-kitchen 0.2.42`, `comfy-aimdo 0.6.0`)

Measured sequentially on Radeon 8060S (`gfx1151`), Windows, clean ComfyUI
`5f0c464`, with the prompt above, 512 x 512, seed 42, 12 steps, one run per
configuration, without conda/miniforge on `PATH`.

Single-step denoiser (`compare.py`, median of 3 warm steps):

| Model | Weights / dtype | Latent H x W / tokens | HIP cold (s) | HIP warm (ms) | Stock warm (ms) | Warm speedup | Relative RMSE |
|---|---|---:|---:|---:|---:|---:|---:|
| Anima | BF16 (`--dtype bf16`) | 64 x 64 / 512 | 3.52 | 300.4 | 744.7 | 2.48x | 6.26e-3 |
| MOSS | INT8 ConvRot direct (`--dtype bf16`) | 32 x 32 / 28 | 4.50 | 399.9 | 818.9 | 2.05x | 1.36e-1 |
| Anima | FP32 | 64 x 64 / 512 | 5.64 | 838.9 | 1022.1 | 1.22x | 2.45e-6 |
| MOSS | Dense FP32 | 32 x 32 / 28 | 14.11 | 1918.4 | 9410.7 | 4.91x | 1.67e-5 |

On the synthetic MOSS single-step random input, comparing against the exact
stock FP32 dense output gave relative RMSE `0.0917` for native INT8 ConvRot vs
`0.1086` for official `comfy_kitchen` INT8 ConvRot (and `0.0505` vs `0.0610`
for dense BF16).

Full prompt-to-PNG E2E (`e2e.py`):

| Model | Comparison | Stock (s) | Native wall (s) | Native internal (s) | Stock / wall | Native stages (cond / sample / decode) | Latent relative RMSE | RGB8 RMSE (max) |
|---|---|---:|---:|---:|---:|---|---:|---:|
| Anima | `auto` vs stock `auto` (BF16) | 12.33 | 13.97 | 12.37 | 0.88x | 2.61 / 8.53 / 1.22 s | 0.034782 | 4.704 (165) |
| MOSS | `auto` INT8 ConvRot direct vs stock `auto` | 30.60 | 27.79 | 25.81 | 1.10x | 9.26 / 15.33 / 1.22 s | 0.114986 | 2.321 (56) |
| MOSS | `auto` dense BF16 vs stock `auto` | 35.48 | 32.42 | 30.28 | 1.09x | 9.12 / 19.90 / 1.26 s | 0.073635 | 1.932 (63) |
| Anima | `fp32` vs stock FP32 | 34.77 | 34.87 | 32.72 | 1.00x | 2.37 / 28.35 / 2.00 s | 0.002871 | 0.773 (68) |
| Anima | `bf16x2` vs stock FP32 | 34.94 | 27.72 | 25.82 | 1.26x | 2.39 / 21.43 / 2.00 s | 0.003838 | 0.842 (37) |
| MOSS | `fp32` vs stock FP32 | 294.82 | 104.66 | 102.28 | 2.82x | 9.49 / 89.15 / 3.63 s | 0.006910 | 0.238 (5) |
| MOSS | `bf16x2` vs stock FP32 | 288.41 | 67.38 | 64.84 | 4.28x | 9.42 / 52.32 / 3.10 s | 0.008754 | 0.264 (3) |

All seven runs matched the stock initial noise and all 13 sigmas exactly. All
four FP32-baseline runs passed the RGB8 RMSE <= 1.0 gate (none passed the
0.001 independent-trajectory final latent gate). In `auto` mode, MOSS direct
INT8 ConvRot (`27.79 s` wall / `25.81 s` internal vs `30.60 s` stock) and MOSS
dense BF16 (`32.42 s` wall / `30.28 s` internal vs `35.48 s` stock) both beat
official ComfyUI end-to-end; Anima `auto` matched official ComfyUI internally
(`12.37 s` vs `12.33 s`) with ~1.6 s process startup/shutdown overhead.
Positive/negative conditioning relative RMSE in `auto` mode was
`1.26e-2 / 0` (Anima BF16 adapter) and `1.06e-4 / 1.54e-4` (MOSS).

#### Earlier ROCm 7.14 (PyTorch `2.13.0a0+rocm7.14.0a20260603`) baseline

On the same GPU and clean ComfyUI `5f0c464`, before the `hipblasLt` autotuning,
shared dual-prompt encoder pass and memory-mapped weight upload above:

| Model | Stock FP32 (s) | Native `bf16x2` (s) | Stock / native | Latent relative RMSE | RGB8 RMSE (max) |
|---|---:|---:|---:|---:|---:|
| Anima | 59.90 | 49.04 | 1.22x | 0.002997 | 0.679 (41) |
| MOSS | 252.09 | 110.86 | 2.27x | 0.012198 | 0.324 (4) |

In earlier isolated checks on ROCm 7.14, decoding the **stock** latent with the
native VAE yielded RGB8 RMSE 0.0096 (Anima) and 0.0068 (MOSS), maximum
difference 1 for both. Substituting **only** the native conditioning into the
otherwise stock pipeline gave final latent relative RMSE 0.00182 (Anima) and
0.00679 (MOSS), showing that conditioning differences alone exceeded the latent
threshold on this prompt.

## Denoiser-only interface

`denoise` runs one batch-one, text-conditioned image denoiser step in C++17.
It builds against [h3-ncnn-vulkan](https://github.com/nihui/h3-ncnn-vulkan)'s
safetensors reader and tiled projection shader; the model graphs, normalization,
RoPE, attention and activations are implemented here. Inference is FP32, with
resident weights on one Vulkan device. The executable does not need PyTorch.

`denoise_hip` runs the **same model graphs** on a wave32 AMD GPU using
[h3-hip.c](https://github.com/alexhegit/h3-hip.c/tree/a0e6ff3ba60b25b389815aa0e1974636f351a760).
It uses H3 FP32 self-attention, LayerNorm, RMSNorm and SiLU. Anima's rectangular
cross-attention visits only the supplied keys; the H3 square SDPA interface
cannot express that shape. Projections use FP32 hipBLAS SGEMM rather than
H3's F32 linear dispatcher, which can select BF16 matrix instructions.
ncnn and the H3 safetensors reader handle host data; the HIP denoiser does not
dispatch to Vulkan or PyTorch.

The output of this interface is a latent prediction, not a decoded image. It
bypasses the tokenizer, external text encoder, Anima LLM adapter, sampler and VAE.
MOSS's two internal text-refinement blocks **are** included. Reference images,
masks, LoRA patches, video and quantized inference are not supported.

## Build (Windows PowerShell)

From the ComfyUI repository root, use a local H3 checkout at
[`cddc76b`](https://github.com/nihui/h3-ncnn-vulkan/tree/cddc76b661c5ceb1c5df67fc32e474adb7a2028c)
and a Vulkan-enabled [ncnn SDK](https://github.com/Tencent/ncnn/releases).
Tested with the `20261020` Windows VS2022 x64 SDK, MSVC and a Radeon 8060S.
H3's audio/video dependencies are not needed.

```powershell
$src = '.\anima_moss'
$h3 = 'C:\deps\h3-ncnn-vulkan'
$ncnn = 'C:\deps\ncnn-20261020-windows-vs2022\x64\lib\cmake\ncnn'
cmake -S $src -B build-vulkan -G 'Visual Studio 17 2022' -A x64 "-DH3_SOURCE_DIR=$h3" "-Dncnn_DIR=$ncnn"
cmake --build build-vulkan --config Release
$exe = '.\build-vulkan\Release\denoise.exe'
```

For the optional HIP target, use an **x64 VS developer shell** with `hipcc`
on `PATH`. Use the same `$src`, `$h3` and `$ncnn` as above, plus an h3-hip.c
checkout at `a0e6ff3` and a ROCm SDK with hipBLAS and hipBLASLt. The latter is
a link dependency of H3's extra kernels, not a request for FP8 inference.

```powershell
$h3hip = 'C:\deps\h3-hip.c'
$sdk = 'C:\deps\rocm'
cmake -S $src -B build-hip -G 'Visual Studio 17 2022' -A x64 "-DH3_SOURCE_DIR=$h3" "-Dncnn_DIR=$ncnn" "-DH3_HIP_SOURCE_DIR=$h3hip" "-DHIP_SDK_DIR=$sdk" -DHIP_ARCH=gfx1151
cmake --build build-hip --config Release --target denoise_hip
$exe = '.\build-hip\Release\denoise_hip.exe'
```

On the tested ROCm 7.14 Python SDK, `$sdk` is the `_rocm_sdk_devel` directory
in `site-packages`. In the shell running the comparisons, expose the matching
runtime DLLs and device libraries (do not mix ROCm installations):

```powershell
$pkg = Split-Path $sdk
$env:PATH = "$pkg\_rocm_sdk_core\bin;$pkg\_rocm_sdk_libraries\bin;$env:PATH"
$env:ROCBLAS_TENSILE_LIBPATH = "$pkg\_rocm_sdk_libraries_gfx1151\bin\rocblas\library"
$env:HIPBLASLT_TENSILE_LIBPATH = "$pkg\_rocm_sdk_libraries_gfx1151\bin\hipblaslt\library"
```

## Inputs and comparison

Use dense base denoiser weights in safetensors format. The input is a separate
safetensors file containing these FP32 tensors; `H,W` are **latent** dimensions
and `T` is the number of unmasked text tokens:

| Key | Anima base v1.0 | MOSS-Image base |
|---|---|---|
| `latent` | `[1,16,1,H,W]` | `[1,128,H,W]` |
| `timestep` | `[1]`, model time | `[1]`, before internal multiplication by 1000 |
| `context` | `[1,T,1024]`, after the LLM adapter | `[1,T,4096]`, before internal text refinement |

```powershell
$anima = '.\models\diffusion_models\anima-base-v1.0.safetensors'
& $exe anima $anima inputs.safetensors output.f32 3
```

The last argument is the number of timed repetitions of the **same** step after
one cold step. The output is contiguous little-endian FP32 with the latent's
original shape and no file header. `output.f32` is overwritten.

To compare, use a Python environment with the ComfyUI dependencies and a
GPU-enabled PyTorch. The harness imports the official model from a separate
checkout, strictly loads its weights and compares every output element. It exits
nonzero on nonfinite differences or relative RMSE above `1e-3`. It prints both
GPU names; on multi-GPU systems verify that they refer to the same hardware.

```powershell
$stock = '..\comfy-stock'
git worktree add --detach $stock 5f0c464482f21e119f2c5e99ab37732d208ce079
$moss = '.\moss-comparison.bf16.safetensors'
# Only for the INT8 ConvRot checkpoint: undo ConvRot once with comfy-kitchen.
# Allow ~10.2 GB for the new file. Both runners must use this same dense export.
python "$src\convert_moss.py" .\models\diffusion_models\moss_image_base_int8_convrot.safetensors $moss
python "$src\compare.py" anima $anima --stock $stock --exe $exe --height 64 --width 64 --tokens 512
python "$src\compare.py" moss $moss --stock $stock --exe $exe --height 32 --width 32 --tokens 128
```

By default the harness generates a seeded latent and conditioning on CPU and
uses timestep `0.5`. Pass `--inputs inputs.safetensors` to compare prepared
tensors instead. Weights, including the dense MOSS export, are local inputs and
are not downloaded by the example.

For HIP, pass `--backend hip --exe $exe` to either comparison script using
the HIP executable. For E2E, choose a **separate** `--out` directory: the
stock PNG and JSON use the same filenames in both comparisons.

## Measured single-step results

Radeon 8060S (gfx1151), Windows, PyTorch `2.13.0a0+rocm7.14.0a20260603`,
stock ComfyUI `5f0c464`, seed 42. Each row is the median of three warm steps,
including input/output transfers, excluding file I/O and model loading.
`relative RMSE = RMS(Vulkan - ComfyUI) / RMS(ComfyUI)`.

| Model | Latent H x W | Text tokens | Vulkan (ms) | ComfyUI (ms) | Relative RMSE | Max abs. error |
|---|---:|---:|---:|---:|---:|---:|
| Anima | 15 x 17 | 32 | 234.8 | 172.3 | 5.38e-6 | 4.00e-5 |
| Anima | 64 x 64 | 512 | 1909.7 | 1851.3 | 2.82e-6 | 2.34e-5 |
| MOSS | 16 x 16 | 32 | 1192.1 | 1800.3 | 2.10e-5 | 1.68e-4 |
| MOSS | 32 x 32 | 128 | 5654.7 | 7287.6 | 2.36e-5 | 3.35e-4 |

The odd-sized Anima case exercises patch padding and cropping. The first
Vulkan step (lazy weight packing/upload included) took 13.0 s for Anima
64 x 64 and 32.5 s for MOSS 32 x 32. These are dense FP32 step measurements,
not end-to-end generation times, a final-image quality comparison or a
benchmark against production W8A8 execution.

## End-to-end test: prompt to PNG

With `--backend vulkan` or `--backend hip`, `e2e.py` generates two images independently from the same prompt and seed. Both
use stock ComfyUI for text encoding (including Anima's adapter), CFG, sampling
and VAE decoding. Only the denoiser changes. The test drives `denoise --stream`
over stdin so the first prediction is used and weights stay resident through
sampling. This is a hybrid generation test, not an all-native image pipeline.

After building and setting the variables above, run:

```powershell
$common = @('--stock', $stock, '--exe', $exe, '--out', '.\e2e-results')
python "$src\e2e.py" anima @common --weights $anima --encoder .\models\text_encoders\qwen_3_06b_base.safetensors --vae .\models\vae\qwen_image_vae.safetensors
python "$src\e2e.py" moss @common --weights $moss --encoder .\models\text_encoders\qwen3.5_9b_int8_convrot.safetensors --vae .\models\vae\flux2-vae.safetensors
```

The test saves `<model>-stock.png`, `<model>-<backend>.png` and `<model>.json`
in the output directory (rerunning overwrites them). It checks identical noise
and text encoder outputs, two native predictions per Euler step, finite latents
and decoded pixels, and an exact PNG save/reload round-trip for each image.
Cross-backend parity requires **both** final latent relative RMSE <= `1e-3`
and RGB8 RMSE <= `1` on the 0-255 scale.

Measured on the same Radeon 8060S and stock revision as above, one 512 x 512
image per backend, seed 42, 12 Euler steps, `sgm_uniform`, empty negative
prompt. Positive prompt: "A red ceramic teapot on a wooden table, soft morning
light, watercolor illustration." Times include model loading, text encoding,
sampling, transfers and PNG saving; the hybrid harness also loads the ComfyUI
model and exchanges tensors through local files. These are single runs, not
steady-state throughput.

| Model (CFG) | Stock (s) | Vulkan denoiser (s) | Final latent relative RMSE | RGB8 RMSE | Max RGB8 difference | Overall |
|---|---:|---:|---:|---:|---:|---|
| Anima (4) | 60.2 | 71.2 | 2.78e-3 | 0.742 | 87 | Fail: latent |
| MOSS (3) | 200.8 | 188.8 | 6.85e-3 | 0.227 | 4 | Fail: latent |

Both generated valid PNGs and passed the RGB8 RMSE check; neither passed the
stricter latent check. In a separate diagnostic, evaluating both denoisers on
the **same** evolving latent, timestep and conditioning for each of the 24
predictions gave maximum relative errors of `3.32e-6` (Anima) and `3.04e-5`
(MOSS). These are not the errors after two independent sampling trajectories.

## HIP comparison (gfx1151)

The HIP and stock comparisons used the same dense weights, stock revision,
prompt, seed, sampler, thresholds and FP32 compute as above. The stock path
was **rerun**, not timed using the earlier Vulkan experiment.

| Model | Latent H x W / text tokens | HIP cold (s) | HIP warm (ms) | Stock warm (ms) | Relative RMSE |
|---|---:|---:|---:|---:|---:|
| Anima | 15 x 17 / 32 | 8.79 | 235.9 | 225.3 | 2.03e-6 |
| Anima | 64 x 64 / 512 | 9.83 | 2437.5 | 1882.7 | 9.03e-7 |
| MOSS | 32 x 32 / 28 | 27.90 | 8906.0 | 7456.5 | 1.50e-5 |

These are seeded single predictions at model time `0.5`; warm times are medians
of three. Cold includes lazy weight conversion and upload. For the 512 x 512
prompt-to-PNG run, use:

```powershell
$common = @('--backend', 'hip', '--stock', $stock, '--exe', $exe, '--out', '.\e2e-hip')
python "$src\e2e.py" anima @common --weights $anima --encoder .\models\text_encoders\qwen_3_06b_base.safetensors --vae .\models\vae\qwen_image_vae.safetensors
python "$src\e2e.py" moss @common --weights $moss --encoder .\models\text_encoders\qwen3.5_9b_int8_convrot.safetensors --vae .\models\vae\flux2-vae.safetensors
```

| Model (CFG) | Stock (s) | HIP denoiser (s) | Final latent relative RMSE | RGB8 RMSE | Max RGB8 difference | Overall |
|---|---:|---:|---:|---:|---:|---|
| Anima (4) | 58.2 | 88.2 | 6.05e-4 | 0.241 | 20 | Pass |
| MOSS (3) | 238.6 | 236.0 | 6.51e-3 | 0.216 | 3 | Fail: latent |

Both runs made 24 native predictions and passed the RGB8 check. Anima took
1.52 times the stock time; the single MOSS timings were within 1.1% of each
other. Neither is evidence of a throughput gain.

As a separate check, both denoisers evaluated the same latent, timestep and
conditioning at each of the 24 predictions on the stock sampler trajectory.
The maximum relative RMSE was `1.59e-6` for Anima and `2.44e-5` for MOSS.
For both models the cold HIP prediction matched a second, resident evaluation
of that input bit for bit. These checks do not replace the independent
final-latent comparison above.

**BF16 attention only (not the model dtype above):** with seeded BF16 Q/K/V,
batch 1 and head dimension 128, H3 `h3_launch_sdpa_bf16` vs PyTorch SDPA took
0.470 vs 0.426 ms at 1024 tokens / 16 heads (Anima self-attention), and
0.684 vs 0.618 ms at 1052 / 24 and 0.681 vs 0.624 ms at 1034 / 24 (MOSS joint).
Relative RMSE was `1.07e-4` to `1.14e-4` at these shapes. At 28 and 10
tokens / 24 heads (MOSS text refinement), H3 took 0.068-0.069 ms vs
0.076-0.077 ms, with errors of `1.31e-3` and `1.98e-3`. Timings are medians
of 15 interleaved HIP-event measurements after warm-up; both outputs were
contiguous token-major tensors. These are not comparisons of decoded images.
