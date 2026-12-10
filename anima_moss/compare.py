"""Compare one text-to-image denoiser step with an unmodified ComfyUI checkout."""
import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=("anima", "moss"))
    p.add_argument("--backend", choices=("vulkan", "hip"), default="vulkan")
    p.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    p.add_argument("weights", type=Path)
    p.add_argument("--exe", required=True, type=Path)
    p.add_argument("--stock", required=True, type=Path)
    p.add_argument("--height", type=int, default=16, help="latent height")
    p.add_argument("--width", type=int, default=16, help="latent width")
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--inputs", type=Path, help="use prepared FP32 latent, timestep and context instead of seeded random inputs")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    if min(args.width, args.height, args.tokens, args.repeats) < 1:
        p.error("dimensions, tokens and repeats must be positive")
    stock = args.stock.resolve()
    if subprocess.check_output(["git", "-C", stock, "status", "--porcelain", "--", "comfy"]):
        p.error("the reference checkout must not contain local changes in comfy")
    commit = subprocess.check_output(["git", "-C", stock, "rev-parse", "HEAD"], text=True).strip()
    sys.path.insert(0, str(stock))
    import comfy.cli_args
    comfy.cli_args.args.disable_xformers = True
    comfy.cli_args.args.use_pytorch_cross_attention = True
    import comfy.model_detection
    import comfy.ops
    from comfy.ldm.anima.model import Anima
    from comfy.ldm.moss_image.model import MOSSImage

    if not Path(comfy.ops.__file__).resolve().is_relative_to(stock):
        raise RuntimeError("reference did not import from the specified checkout")
    anima = args.model == "anima"
    rng = torch.Generator().manual_seed(args.seed)
    latent_shape = (1, 16, 1, args.height, args.width) if anima else (1, 128, args.height, args.width)
    if args.inputs:
        inputs = load_file(args.inputs)
        if set(inputs) != {"latent", "context", "timestep"} or any(v.dtype != torch.float32 for v in inputs.values()):
            p.error("--inputs requires FP32 latent, context and timestep")
        latent_shape = tuple(inputs["latent"].shape)
    else:
        inputs = dict(latent=torch.randn(latent_shape, generator=rng),
                      context=torch.randn(1, args.tokens, 1024 if anima else 4096, generator=rng),
                      timestep=torch.tensor([0.5]))
    with tempfile.TemporaryDirectory() as tmp:
        input_path, output_path = Path(tmp) / "in.safetensors", Path(tmp) / "out.f32"
        save_file(inputs, input_path)
        cmd = [args.exe.resolve(), args.model, args.weights.resolve(), input_path, output_path, str(args.repeats)]
        if args.dtype == "bf16":
            cmd.append("--bf16")
        run = subprocess.run(cmd, text=True, stdout=subprocess.PIPE)
        print(run.stdout, end="", flush=True)
        run.check_returncode()
        timings = dict(line.split("=", 1) for line in run.stdout.splitlines())
        native = torch.from_numpy(np.fromfile(output_path, dtype="<f4")).reshape(latent_shape)
    torch.set_grad_enabled(False)
    if args.dtype == "bf16":
        import comfy.sd
        patcher = comfy.sd.load_diffusion_model(str(args.weights))
        patcher.load(torch.device("cuda"))
        model = patcher.model.diffusion_model.eval()
        in_dtype = torch.bfloat16
    else:
        sd = load_file(args.weights)
        prefix = next(s for s in ("", "net.", "model.diffusion_model.") if s + (
            "blocks.0.mlp.layer1.weight" if anima else "layers.0.proj.o.weight") in sd)
        sd = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
        config = comfy.model_detection.detect_unet_config(sd, "")
        config.pop("image_model")
        if not anima:
            sd.pop("rope.bands", None)
        cls = Anima if anima else MOSSImage
        model = cls(**config, operations=comfy.ops.disable_weight_init, dtype=torch.float32, device="cpu")
        model.load_state_dict(sd, strict=True)
        del sd
        model.to("cuda").eval()
        in_dtype = torch.float32
    times = []
    for i in range(1 + args.repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = model(inputs["latent"].to("cuda", dtype=in_dtype), inputs["timestep"].to("cuda"),
                    inputs["context"].to("cuda", dtype=in_dtype)).float().cpu()
        if i:
            times.append((time.perf_counter() - start) * 1000)
    delta = (native - out).double()
    rmse = delta.square().mean().sqrt().item()
    rel = rmse / max(out.double().square().mean().sqrt().item(), 1e-12)
    print(json.dumps(dict(model=args.model, weights=args.weights.name, comfy=commit, torch=torch.__version__,
                          device=torch.cuda.get_device_name(), dtype=args.dtype,
                          **{f"{args.backend}_device": timings["device"],
                             f"{args.backend}_cold_ms": float(timings["cold_ms"]),
                             f"{args.backend}_median_ms": float(timings["median_ms"])},
                          seed=None if args.inputs else args.seed, latent=list(out.shape),
                          tokens=inputs["context"].shape[1], repeats=args.repeats, torch_median_ms=statistics.median(times),
                          rmse=rmse, relative_rmse=rel, max_abs=delta.abs().max().item())))
    tol = (0.05 if anima else 0.15) if args.dtype == "bf16" else 1e-3
    if not torch.isfinite(delta).all() or rel > tol:
        raise SystemExit(f"{args.backend} denoiser output outside the relative RMS tolerance ({tol})")


if __name__ == "__main__":
    main()
