# Arc Engine Bonsai

A build of [llama.cpp](https://github.com/ggml-org/llama.cpp) for running **Ternary Bonsai 2.5 27B (PTQ1_0)** on the
**Intel Arc 140V** integrated GPU (Lunar Lake, Xe2) through the SYCL backend with **oneAPI 2026.0**.

It is the [PrismML llama.cpp fork](https://github.com/PrismML-Eng/llama.cpp) at commit
[`41c86f7`](https://github.com/PrismML-Eng/llama.cpp/commit/41c86f7) (which adds the PTQ1_0 / PQ2_0 ternary formats,
the XMX kernels and the TernSYCL int2 x int8 DPAS kernels), plus a small set of changes measured on an Arc 140V.
The upstream llama.cpp README is kept as [README.llama.cpp.md](README.llama.cpp.md).

## What changed

All changes are in `ggml/src/ggml-sycl/`. Each one was checked against the unmodified build with the same prompt and
seed (greedy decoding): the generated text is byte-for-byte identical.

| Change | Where | Default | Effect on the Arc 140V |
|---|---|---|---|
| Fused DeltaNet gates accept **F32** gate weights | `ggml-sycl.cpp`, `ggml_sycl_try_dn_gates` | on (`GGML_SYCL_DN_GATES_F32=0` turns it off) | Bonsai 2.5 GGUFs store `ssm_alpha` / `ssm_beta` as F32, so the fused gate kernel (BF16 only) never ran and every DeltaNet layer made two oneMKL `sgemm` calls with n = 1: 96 calls per token. Now one small kernel per layer. Decode about +2.5%. |
| K-split for huge mat-vecs (`GGML_SYCL_PQ2_XMX_MAXB`) | `pq2_xmx.cpp`, `pq2_xmx_split` | 5 on Lunar Lake, 0 (off) elsewhere | The 248320-row output head reached the thread target without a K split, so every thread walked all of K. Splitting until each thread has at most 5 blocks of 128 gives the head 8-way splits. Decode about +3% on top of the gate change. |
| Merged same-input XMX mat-vecs (`GGML_SYCL_PQ2_XMX_MULTI`) | `pq2_xmx.cpp`, `ggml-sycl.cpp`, `ggml_sycl_try_pq2_xmx_multi` | off (opt-in) | FFN gate + up, attention q + k + v and DeltaNet qkv + z run as one quantize and one launch. Bit-identical outputs, but no measurable gain on this GPU (see below), so it is opt-in. |

## Results

Arc 140V (8 Xe2 cores, Core Ultra 7 256V, 16 GB LPDDR5X-8533, 8 GB GPU budget), Windows 11, driver 32.0.101.8132,
oneAPI 2026.0, Ternary Bonsai 2.5 27B PTQ1_0, `-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`, `llama-bench -lm none`.

Decode, `tg128`, tokens/s, mean ± sd of 3 runs each, one interleaved session with the old behaviour at both ends
(the same binary, the changes switched off by their variables):

| Configuration (run order) | tg128 |
|---|---|
| Old behaviour (start of session) | 9.74 ± 0.02 |
| + F32 gate fusion | 9.99 ± 0.02 |
| + `MAXB=20` | 10.11 ± 0.01 |
| + `MAXB=10` | 10.24 ± 0.01 |
| + `MAXB=5` (this repo's default) | 10.32 ± 0.00 |
| Old behaviour (end of session) | 10.07 ± 0.01 |

Against the mean of the two old-behaviour runs (9.9) that is about +4%. The machine drifts by a few percent over a
session, which is why every comparison here is interleaved.

Prompt, `pp512`: 210 tokens/s on a cool, idle machine with the baseline; these changes do not touch the prompt path.
Prompt numbers on this laptop swing between about 60 and 210 tokens/s between identical runs (GPU clock and power
state under Windows' Balanced power mode, plus other GPU users such as animated wallpapers), so compare prompt
numbers only within one interleaved session.

AOT build (`GGML_SYCL_DEVICE_ARCH=lnl-m`) against the JIT build, final code, interleaved, 3 runs each: tg128 9.77 /
9.83 vs 9.92 / 9.88, the same within noise; greedy output identical. AOT removes the kernel JIT at first use (with a
cold driver cache the first ~100 decode tokens ran at ~5 t/s on the JIT build); with a warm cache start-up is the same.
The AOT `ggml-sycl.dll` is ~300 MB and runs on Lunar Lake only.

Standalone `llama-server` (packaged AOT build, no oneAPI on `PATH`, `--mmproj`, `-c 8192`, q8_0 KV, `-np 1`), one
greedy request: 9.81 t/s decode, 25 t/s on a 28-token prompt.

**Memory:** the XMX weight layout makes the model ~6.8 GB on the GPU, against the Arc 140V's 8 GB GPU budget (16 GB
laptops). With the vision projector and llama-server's default 4 slots, the first prompt can fail with
`UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY`; use `-np 1` (or `GGML_SYCL_ENABLE_VMM=0`).

### Unsloth Studio

Studio starts `llama-server` with `--fit on --parallel 4 --kv-unified`, f16 KV and the vision projector, and its own
Python backend holds ~450 MB of the GPU budget. With this build as is, that gives (one request each, same machine):

| Settings on top of Studio's flags | Layers on GPU | Decode t/s |
|---|---|---|
| none | 45 / 65 | 1.84 |
| `--parallel 1`, q8_0 KV | fit leaves some on the CPU | 5.29 |
| `--fit off -ngl 99`, `--parallel 1`, q8_0 KV (XMX layout) | 65 / 65 | out of memory at load |
| `GGML_SYCL_DISABLE_XMX=1` | 59 / 65 | 7.00 |
| `GGML_SYCL_DISABLE_XMX=1`, `LLAMA_ARG_FIT_TARGET=256` | 65 / 65 | out of memory at the first prompt (VMM pool) |
| `GGML_SYCL_DISABLE_XMX=1`, `LLAMA_ARG_FIT_TARGET=256`, `GGML_SYCL_ENABLE_VMM=0` | 65 / 65 | **9.35** (256 tokens) |

So under Studio set these three user environment variables before starting it; Studio passes them to `llama-server`,
and a user `--fit` margin also stops Studio from adding its own iGPU headroom. The 28-byte layout gives the same
output and decodes as fast; only long prompts are slower (pp512 ~46 vs ~210 t/s).
[scripts/arc140v/unsloth-backend.ps1](scripts/arc140v/unsloth-backend.ps1) switches Studio's
`UNSLOTH_LLAMA_CPP_PATH` to a packaged build (the binaries plus the oneAPI 2026 runtime DLLs in
`build\bin\Release`) and sets or clears the three variables; [studio-sim.ps1](scripts/arc140v/studio-sim.ps1)
reproduces Studio's launch outside Studio.

In Studio itself (v0.1.926-beta), add the model folder under Custom folders, then in the model's run settings set
**Context 8192** (Auto picks the model's 262144 and leaves 52 layers on the CPU) and **KV Cache Dtype q8_0**, and
save. With the three variables set that loads all 65 layers on the GPU with 4 slots and the vision projector. The first
chat in Studio (3319-token prompt from Studio's system prompt and tool definitions, 801 tokens generated) ran at
92 t/s prompt and 4.8 t/s decode: half the short-prompt number above. Studio's `ngram-mod` speculative decoding made
no drafts in those 800 tokens; turning it off is not measured yet, nor how much of the gap is the longer context.

### Paths compared on the way

All measured in the same session as the baseline where noted; outputs compared with the same greedy prompt.

| Configuration | pp512 | tg128 | Output |
|---|---|---|---|
| Baseline (XMX weight layout, the Xe2 default) | 209.9 | 9.74 | reference |
| `GGML_SYCL_DISABLE_XMX=1` (28-byte MMVQ layout) | 45.9 | 10.36 | identical |
| `GGML_SYCL_DISABLE_XMX=1` + `GGML_SYCL_DYNAMIC_PRECISION=F16` | 115.6 | 9.82 | identical |
| `GGML_SYCL_PTQ1_T2=all` (TernSYCL 2-bit) | 267.1 | 9.51 | differs (other activation quantization) |

The 28-byte layout decodes about 6% faster but prompt processing falls to a dequantize + fp32 GEMM path, so the XMX
layout stays the default. `GGML_SYCL_PTQ1_T2=all` is the fastest for long prompts.

### Where decode time goes

VTune `gpu-offload`, decode, per token (about 97 ms):

| Kernels | ms / token | Read bandwidth |
|---|---|---|
| FFN gate / up (`pq2_xmx` mat-vec, 2 x 64 per token) | 36 | ~65 GB/s |
| N = 5120 projections (ffn_down, ssm_out, attn_output) | 27.5 | ~75 GB/s |
| attn_qkv, attn_gate, attn_q | 17 | ~70-78 GB/s |
| Gated DeltaNet | 3.5 | |
| Output head (after `MAXB=5`) | 3.3 | ~100 GB/s |

The mat-vecs reach 65-80 GB/s against about 100-110 GB/s for the best shape. The XVEs are ~70% stalled and ~10-20%
idle in them; the idle share stays the same when gate and up are merged into one launch and when loads are
software-pipelined, which points at the K-split SLM reduction (one thread of eight sums the partials) rather than
launch overhead or load latency. That is the next thing to change.

## Build (Windows)

Requirements: Intel oneAPI Base Toolkit 2026.0, Visual Studio 2022 Build Tools (C++), CMake 3.28+, Ninja, a current
Intel Arc driver.

```bat
set "VS2022INSTALLDIR=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"
call "C:\Program Files (x86)\Intel\oneAPI\2026.0\oneapi-vars.bat"

cmake -S . -B build-sycl2026 -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=icx ^
  -DGGML_SYCL=ON -DGGML_SYCL_TARGET=INTEL -DGGML_SYCL_F16=OFF ^
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build-sycl2026 --target llama-server llama-bench llama-completion -j 8
```

For an ahead-of-time build for Lunar Lake only (no kernel JIT at first use, larger `ggml-sycl.dll`), add
`-DGGML_SYCL_DEVICE_ARCH=lnl-m`.

The binaries need the oneAPI 2026 runtime: run them from a shell where `oneapi-vars.bat` was called, or copy the
runtime DLLs from `C:\Program Files (x86)\Intel\oneAPI\2026.0\bin` next to them.

## Run

```bat
llama-server -m Ternary-Bonsai-2.5-27B-PTQ1_0.gguf --mmproj Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf ^
  -ngl 99 -c 8192 -fa on -ctk q8_0 -ctv q8_0
```

Check that the log does not print `SYCL GPU device 0 does not use Level Zero backend`: that means the OpenCL
backend was picked (usually a mismatched oneAPI runtime on `PATH`), which is slower.

Switches added here (environment variables):

| Variable | Default | Effect |
|---|---|---|
| `GGML_SYCL_DN_GATES_F32` | `1` | `0` sends F32 DeltaNet gate weights back to oneMKL. |
| `GGML_SYCL_PQ2_XMX_MAXB` | `5` on Lunar Lake, else `0` | Max K blocks per thread for XMX mat-vecs (`0` = thread-count rule only). |
| `GGML_SYCL_PQ2_XMX_TARGET` | `4096` | Thread target of the XMX mat-vec K split. 2048 and 1024 were slower here. |
| `GGML_SYCL_PQ2_XMX_MULTI` | `0` | `1` merges same-input XMX mat-vecs into one launch. |
| `GGML_SYCL_PQ2_XMX_MULTI_LOG` | `0` | `N` logs the first N merges. |

The upstream switches are documented in [docs/backend/SYCL-bonsai.md](docs/backend/SYCL-bonsai.md).

## Reproducing the measurements

[scripts/arc140v](scripts/arc140v) has the PowerShell harness used for every number above: `bench.ps1` (llama-bench
with knobs), `gen.ps1` + `compare.ps1` (greedy output check against a reference), `vtune.ps1` (VTune `gpu-offload`
per-kernel CSV). Paths to oneAPI and the model are set at the top of each script.

## License

MIT, as upstream llama.cpp: see [LICENSE](LICENSE). The vendored TernSYCL kernels in `ggml/src/ggml-sycl/ternsycl/`
are BSD 3-Clause, see their [LICENSE.md](ggml/src/ggml-sycl/ternsycl/LICENSE.md) and
[NOTICE](ggml/src/ggml-sycl/ternsycl/NOTICE). Other third-party licenses are in [licenses/](licenses).

Credits: the ggml / llama.cpp authors; PrismML for the ternary formats and Bonsai models; the Intel SYCL path work
from Jesse Symons' arc-b580 branch; TernSYCL by Evangelos Georganas, Alexander Heinecke and the libxsmm team.
