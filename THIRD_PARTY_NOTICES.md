# Third-party notices

The rectangular Morton decoder and the dynamic symmetric int8 quantization /
Metal 4 TensorOps scheduling design in `h3_shaders.metal` are adapted from
ccv's Metal FlashAttention `NAMatMulKernel` and `NAInt8MatMulKernel`,
distributed under the following BSD-3-Clause license:

Copyright (c) 2010, Liu Liu
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

- Redistributions of source code must retain the above copyright notice,
  this list of conditions and the following disclaimer.
- Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.
- Neither the name of the authors nor the names of its contributors may be
  used to endorse or promote products derived from this software without
  specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

---

## nihui/h3-ncnn-vulkan

`anima_moss/third_party/h3-ncnn-vulkan/src/{safetensors.h,safetensors.cpp,artifact_hash.h,shader/h3ffn.comp}`
are taken from [nihui/h3-ncnn-vulkan](https://github.com/nihui/h3-ncnn-vulkan/tree/cddc76b661c5ceb1c5df67fc32e474adb7a2028c)
under the Apache License, Version 2.0 (full license text in
`anima_moss/third_party/h3-ncnn-vulkan/LICENSE-APACHE-2.0.txt`).

## Runtime and build dependencies for `anima_moss/`

- **simdjson** (https://github.com/simdjson/simdjson) — Apache License 2.0 / MIT.
  Prebuilt Windows releases bundle `simdjson.dll`.
- **ncnn** (https://github.com/Tencent/ncnn) — BSD-3-Clause.
- **SentencePiece** (https://github.com/google/sentencepiece) — Apache License 2.0.
- **ROCm / PyTorch LibTorch (ATen)** — linked dynamically at runtime (not redistributed in source or release archives).
