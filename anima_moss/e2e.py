"""Compare stock prompt-to-PNG generation against native denoising or the standalone HIP pipeline."""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file


@contextmanager
def native_steps(args, model, stats):
    from comfy.patcher_extension import WrappersMP

    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.safetensors", Path(tmp) / "out.f32"
        with subprocess.Popen([args.exe.resolve(), args.model, args.weights, src, dst, "--stream"],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
            device = proc.stdout.readline().strip()
            if not device.startswith("device="):
                raise RuntimeError(f"{args.backend} initialization failed: {device!r}")
            stats[f"{args.backend}_device"] = device.removeprefix("device=")
            stats[f"{args.backend}_evaluations"] = 0

            def forward(executor, x, t, context, *unused, **kwargs):
                results = []
                # ComfyUI can batch CFG; the native CLI accepts one image per request.
                for latent, timestep, text in zip(x.split(1), t.split(1), context.split(1), strict=True):
                    save_file({"latent": latent.cpu().contiguous(), "timestep": timestep.cpu().contiguous(),
                               "context": text.cpu().contiguous()}, src)
                    proc.stdin.write("step\n")
                    proc.stdin.flush()
                    if proc.stdout.readline().strip() != "done":
                        raise RuntimeError("native denoiser did not finish the step")
                    result = torch.from_numpy(np.fromfile(dst, dtype="<f4")).reshape_as(latent)
                    results.append(result)
                    stats[f"{args.backend}_evaluations"] += 1
                return torch.cat(results).to(x)

            model.add_wrapper(WrappersMP.DIFFUSION_MODEL, forward)
            yield
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError(f"native denoiser exited with status {proc.returncode}")


def generate(args, backend, observe=None):
    import comfy.sample
    import comfy.sd

    anima = args.model == "anima"
    start = time.perf_counter()
    torch.manual_seed(args.seed)
    clip_type = comfy.sd.CLIPType.STABLE_DIFFUSION if anima else comfy.sd.CLIPType.MOSS_IMAGE
    clip = comfy.sd.load_clip([str(args.encoder)], clip_type=clip_type)
    positive = clip.encode_from_tokens_scheduled(clip.tokenize(args.prompt))
    negative = clip.encode_from_tokens_scheduled(clip.tokenize(""))
    del clip
    model_options = {"dtype": torch.float32} if args.stock_dtype == "fp32" else {}
    model = comfy.sd.load_diffusion_model(str(args.weights), model_options=model_options)
    if observe is not None:
        from comfy.patcher_extension import WrappersMP
        model.add_wrapper(WrappersMP.DIFFUSION_MODEL, observe)
    latent = comfy.sample.fix_empty_latent_channels(model, torch.zeros(1, 4, args.size // 8, args.size // 8), 8)
    noise = comfy.sample.prepare_noise(latent, args.seed)
    stats = {"noise_sha256": hashlib.sha256(noise.numpy().tobytes()).hexdigest(),
             "conditioning_sha256": [hashlib.sha256(cond[0][0].float().cpu().contiguous().numpy().tobytes()).hexdigest()
                                     for cond in (positive, negative)],
             "model_dtype": str(model.model_dtype())}
    with native_steps(args, model, stats) if backend == args.backend else nullcontext():
        samples = comfy.sample.sample(model, noise, args.steps, args.cfg, "euler", "sgm_uniform", positive, negative,
                                      latent, seed=args.seed)
    if backend == args.backend and stats[f"{backend}_evaluations"] != args.steps * 2:
        raise RuntimeError(f"expected conditioned and unconditioned {backend} evaluations at each step: {stats}")
    if not torch.isfinite(samples).all():
        raise RuntimeError(f"{backend}: nonfinite final latent")

    sd, metadata = comfy.utils.load_torch_file(str(args.vae), return_metadata=True)
    vae = comfy.sd.VAE(sd=sd, metadata=metadata, dtype=torch.float32 if args.stock_dtype == "fp32" else None)
    stats["vae_dtype"] = str(vae.vae_dtype)
    pixels = vae.decode(samples).cpu()
    if pixels.ndim == 5 and pixels.shape[1] == 1:
        pixels = pixels[:, 0]
    if pixels.shape != (1, args.size, args.size, 3) or not pixels.isfinite().all():
        raise RuntimeError(f"{backend}: invalid decoded image, shape {tuple(pixels.shape)}")
    rgb = pixels[0].mul(255).clamp(0, 255).byte().numpy()
    if not np.any(rgb != rgb[0, 0]):
        raise RuntimeError(f"{backend}: uniform image")
    png = args.out / f"{args.model}-{backend}.png"
    Image.fromarray(rgb).save(png)
    stats["prompt_to_png_seconds"] = time.perf_counter() - start
    with Image.open(png) as saved:
        if saved.format != "PNG" or saved.mode != "RGB" or not np.array_equal(np.asarray(saved), rgb):
            raise RuntimeError(f"{backend}: PNG round-trip failed")
    return samples.cpu(), rgb, stats


def standalone(args, contexts, reference_sigmas):
    import comfy.latent_formats

    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        prompt = tmp / "prompt.txt"
        prompt.write_bytes(args.prompt.encode())
        png = args.out / f"{args.model}-native.png"
        command = [args.exe.resolve(), "generate", args.model, args.weights, args.encoder, args.vae,
                   args.stock / "comfy" / "text_encoders", prompt, png, str(args.size), str(args.steps),
                   str(args.seed), args.precision, tmp]
        start = time.perf_counter()
        run = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True)
        elapsed = time.perf_counter() - start
        print(run.stdout, end="", flush=True)
        elapsed_stages = {k: float(v) for k, v in (s.split("=", 1) for s in run.stdout.splitlines()
                          if s.startswith(("conditioning_s=", "sampling_s=", "decode_png_s=", "total_s=")))}
        sigmas = np.fromfile(tmp / "sigmas.f32", "<f4")
        if not np.array_equal(sigmas, [*reference_sigmas, 0.0]) or len(sigmas) != args.steps + 1:
            raise RuntimeError(f"native sigma schedule differs from stock: {sigmas} vs {reference_sigmas}")
        errors = []
        for i, label in enumerate(("positive", "negative")):
            other = np.fromfile(tmp / f"{label}.f32", "<f4")
            ref = contexts[i].numpy().ravel().astype(np.float64)
            if other.shape != ref.shape or not np.isfinite(other).all():
                raise RuntimeError(f"invalid native {label} conditioning, {other.shape} vs {ref.shape}")
            errors.append(np.linalg.norm(other - ref) / max(np.linalg.norm(ref), 1e-12))
        anima = args.model == "anima"
        side = args.size // (8 if anima else 16)
        shape = (1, 16, 1, side, side) if anima else (1, 128, side, side)
        raw = torch.from_numpy(np.fromfile(tmp / "latent.f32", "<f4")).reshape(shape)
        if not raw.isfinite().all():
            raise RuntimeError("native sampler produced a nonfinite latent")
        # Convert only the comparison tensor: the executable has already decoded and saved its PNG.
        fmt = comfy.latent_formats.Wan21() if anima else comfy.latent_formats.Flux2()
        latent = fmt.process_out(raw)
        with Image.open(png) as saved:
            if saved.format != "PNG" or saved.mode != "RGB" or saved.size != (args.size, args.size):
                raise RuntimeError("invalid native PNG")
            rgb = np.array(saved)
        if np.all(rgb == rgb[0, 0]):
            raise RuntimeError("uniform native image")
        return latent, rgb, dict(prompt_to_png_seconds=elapsed, stages=elapsed_stages, precision=args.precision,
                                 noise_sha256=hashlib.sha256((tmp / "noise.f32").read_bytes()).hexdigest(),
                                 conditioning_relative_rmse=errors, sigma_schedule_exact=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=("anima", "moss"))
    p.add_argument("--backend", choices=("vulkan", "hip", "native"), default="vulkan")
    p.add_argument("--precision", choices=("fp32", "bf16x2", "bf16", "auto"), default="fp32", help="standalone projection precision")
    p.add_argument("--stock-dtype", choices=("fp32", "auto"), default="fp32", help="official ComfyUI denoiser/VAE dtype")
    p.add_argument("--dynamic-vram", action="store_true", help="enable comfy-aimdo DynamicVRAM on stock ComfyUI")
    for arg in ("weights", "encoder", "vae", "stock", "exe", "out"):
        p.add_argument(f"--{arg}", type=Path, required=True)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prompt", default="A red ceramic teapot on a wooden table, soft morning light, watercolor illustration.")
    args = p.parse_args()
    if args.size <= 0 or args.size % 16 or args.steps < 2:
        p.error("expected a positive multiple of 16 for --size and at least two steps")
    args.cfg = 4.0 if args.model == "anima" else 3.0
    stock = args.stock.resolve()
    if subprocess.check_output(["git", "-C", stock, "status", "--porcelain", "--", "comfy"]):
        p.error("the reference checkout must not contain local changes in comfy")
    sys.path.insert(0, str(stock))
    import comfy.cli_args
    comfy.cli_args.args.disable_xformers = True
    comfy.cli_args.args.use_pytorch_cross_attention = True
    aimdo_enabled = False
    if args.dynamic_vram:
        import comfy_aimdo.control
        comfy.cli_args.args.enable_dynamic_vram = True
        comfy.cli_args.args.reserve_vram = 8.0
        comfy.cli_args.args.disable_async_offload = True
        comfy_aimdo.control.init(simple_vram_headroom=int(8 * 1024 ** 3), nvml_pressure=True)
    import comfy.model_management
    if not Path(comfy.model_management.__file__).resolve().is_relative_to(stock):
        raise RuntimeError("incorrect reference checkout")
    if args.dynamic_vram:
        import comfy.memory_management
        import comfy.model_patcher
        try:
            aimdo_enabled = bool(comfy_aimdo.control.init_devices(
                (d.index, int(comfy.cli_args.args.vram_headroom * 1024 ** 3))
                for d in comfy.model_management.get_all_torch_devices()
            ))
        except TypeError:
            aimdo_enabled = bool(comfy_aimdo.control.init_devices(
                d.index for d in comfy.model_management.get_all_torch_devices()
            ))
        if aimdo_enabled:
            comfy.model_patcher.CoreModelPatcher = comfy.model_patcher.ModelPatcherDynamic
            comfy.memory_management.aimdo_enabled = True
    torch.set_grad_enabled(False)
    args.out.mkdir(exist_ok=True, parents=True)
    results = {}
    contexts = {}
    sigmas = []

    def observe(executor, x, t, context, *pos, **kw):
        opts = pos[0] if args.model == "moss" else kw["transformer_options"]
        for i, idx in enumerate(opts["cond_or_uncond"]):
            if idx not in contexts:
                contexts[idx] = context[i].float().cpu()
            if idx == 0:
                sigmas.append(t[i].item())
        return executor(x, t, context, *pos, **kw)

    for backend in ("stock", args.backend):
        print(f"{args.model}: {backend} prompt to PNG", flush=True)
        if backend == "native":
            results[backend] = standalone(args, contexts, sigmas)
        else:
            results[backend] = generate(args, backend, observe if args.backend == "native" else None)
        comfy.model_management.unload_all_models()
        gc.collect()
        comfy.model_management.soft_empty_cache()
    reference, reference_rgb, stock_stats = results["stock"]
    native, native_rgb, native_stats = results[args.backend]
    if stock_stats["noise_sha256"] != native_stats["noise_sha256"]:
        raise RuntimeError("initial noise mismatch")
    if args.backend != "native" and stock_stats["conditioning_sha256"] != native_stats["conditioning_sha256"]:
        raise RuntimeError("text encoder output mismatch")
    rel = ((native - reference).double().square().mean() / reference.double().square().mean()).sqrt().item()
    diff = native_rgb.astype(np.float64) - reference_rgb
    rmse = float(np.sqrt(np.mean(diff**2)))
    passed = rel <= 1e-3 and rmse <= 1.0
    def pkg_ver(name):
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    comfy_ver = None
    try:
        import comfyui_version
        comfy_ver = comfyui_version.__version__
    except ImportError:
        pass
    report = dict(model=args.model, prompt=args.prompt, negative_prompt="", seed=args.seed, size=args.size,
                  steps=args.steps, sampler="euler", scheduler="sgm_uniform", cfg=args.cfg, weights=args.weights.name,
                  encoder=args.encoder.name, vae=args.vae.name,
                  denoiser_dtype=args.precision if args.backend == "native" else "fp32", torch=torch.__version__,
                  comfy=subprocess.check_output(["git", "-C", stock, "rev-parse", "HEAD"], text=True).strip(),
                  comfy_version=comfy_ver, comfy_kitchen=pkg_ver("comfy-kitchen"),
                  comfy_aimdo=pkg_ver("comfy-aimdo"), aimdo_enabled=aimdo_enabled,
                  device=torch.cuda.get_device_name(), stock=stock_stats, **{args.backend: native_stats},
                  speedup=stock_stats["prompt_to_png_seconds"] / native_stats["prompt_to_png_seconds"],
                  latent_relative_rmse=rel, rgb8_rmse=rmse, rgb8_max_abs=int(np.abs(diff).max()), passed=passed)
    text = json.dumps(report, indent=2, allow_nan=False)
    (args.out / f"{args.model}.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    if not passed:
        raise SystemExit("E2E comparison failed (latent relative RMSE > 1e-3 or RGB8 RMSE > 1)")


if __name__ == "__main__":
    main()
