"""Export dense BF16 weights for a like-for-like comparison, not native W8A8 inference."""
import argparse
import json
import struct
from math import prod
from pathlib import Path

import comfy_kitchen  # registers the ConvRot inverse transform
import torch
from safetensors import safe_open


def convert(src, dst):
    with safe_open(src, framework="pt", device="cpu") as f:
        weights = {}
        consumed = set()
        for key in f.keys():
            if key.endswith(".comfy_quant"):
                name = key.removesuffix("comfy_quant")
                config = json.loads(bytes(f.get_tensor(key).tolist()))
                if config != {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}:
                    raise ValueError(f"{key}: unsupported quantization {config}")
                scale = name + "weight_scale"
                if f.get_slice(name + "weight").get_dtype() != "I8":
                    raise ValueError(f"{name}weight is not int8")
                weights[name + "weight"] = scale
                consumed.update((key, scale))
            elif key.endswith(".comfy_attention.config"):
                consumed.add(key)
        if not weights:
            raise ValueError("no INT8 ConvRot weights found")
        offset, header = 0, {}
        for key in sorted(set(f.keys()) - consumed):
            tensor = f.get_slice(key)
            if key not in weights and tensor.get_dtype() not in ("BF16", "F16", "F32"):
                raise ValueError(f"unsupported tensor {key}: {tensor.get_dtype()}")
            shape = tensor.get_shape()
            end = offset + prod(shape) * 2
            header[key] = dict(dtype="BF16", shape=shape, data_offsets=[offset, end])
            offset = end
        data = json.dumps(header, separators=(",", ":")).encode()
        data += b" " * (-len(data) % 8)
        with dst.open("xb") as out:
            try:
                out.write(struct.pack("<Q", len(data)))
                out.write(data)
                for key in header:
                    tensor = f.get_tensor(key)
                    if key in weights:
                        tensor = torch.ops.comfy_kitchen.dequantize_int8_convrot_weight_dtype(
                            tensor, f.get_tensor(weights[key]), 256, 2
                        )
                    tensor.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tofile(out)
            except BaseException:
                out.close()
                dst.unlink()
                raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    args = parser.parse_args()
    convert(args.src, args.dst)
