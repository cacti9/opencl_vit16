# Experimental Tensor Core FC2

**Status:** Opt-in on `experimental/tensor-core`. Stage 11 FP32 remains the default. Tensor FC2 improved full-program time on the local RTX 4060 Ti, but not on the RTX 5090. The grading RTX 4060 and native Windows execution are untested.

## What changed

`ViT_opencl.c` loads `kernel_fc2_tensor.cl` only when `VIT_FC2_TENSOR=1`. The kernel is OpenCL C 1.2 with NVIDIA inline PTX; no CUDA runtime, cuBLAS, or extra build step is required. The course driver and its output are unchanged.

- **Scope:** FC2 in blocks 1–11 only (`M=788, N=768, K=3072` at batch 4). The final block's small class-token FC2 and every other operation stay on the Stage 11 FP32 path.
- **Work split:** Ordinary GPU instructions cooperatively load tiles, convert activations to FP16, and apply FP32 bias and stores. Tensor Cores execute `mma.sync` with FP16 operands and FP32 accumulators. Disassembly showed `HMMA` on both GPUs.
- **Data movement:** Activation conversion is fused into the staging step, so there is no separate activation-conversion launch. Weights are packed once on the GPU and reused throughout inference. Keeping those FP16 copies alongside the existing FP32 weights adds **49.5 MiB**.
- **Winning tile:** `32×64×32` (`BM×BN×BK`), with 512 work-items and masked tail rows. The larger row tile reuses each staged weight tile across more output rows. Increasing `BK` alone did not help the smaller row tile.

| FC2 design | RTX 5090 | RTX 4060 Ti |
|---|---:|---:|
| Direct loads, `16×8×16` | 86.430 ms | 258.333 ms |
| Shared, `16×64×32` | 57.412 ms | 138.860 ms |
| Shared, `16×64×64` | 67.992 ms | 184.074 ms |
| **Shared, `32×64×32`** | **40.733 ms** | **111.539 ms** |

The table sums GPU events for the 275 Tensor FC2 calls at batch 4; it excludes the unchanged final-block FC2. The first three rows are screening runs; the winner uses the median of three separately profiled runs. [GPU event samples](benchmarks/tensor-fc2-events.csv)

## Current speedup

**From Stage 0 to the default Stage 11:** the [direct baseline comparison](stage-0-vs-11.md) measured **33.2× forward / 10.0× full-program** speedup on the RTX 5090 and **39.7× forward / 22.2× full-program** on the RTX 4060 Ti. That comparison includes changing from batch 1 to batch 4.

**From Stage 11 to opt-in Tensor FC2:** a separate matched run used the same 100 images and batch 4 in both modes, with one warm-up and nine alternating timed pairs per GPU. Times below are medians in milliseconds. Forward wall includes uploads and readbacks; full-program wall also includes setup, cleanup, and file I/O and comparison.

| GPU | All FC2 GPU time, FP32 → Tensor | Forward wall, FP32 → Tensor | Full-program wall, FP32 → Tensor |
|---|---:|---:|---:|
| RTX 5090 | 46.45 → 44.16 | 159.46 → 152.81 (**1.044×**, 9/9 wins) | 566.65 → 571.69 (**0.991×**, 2/9 wins) |
| RTX 4060 Ti | 138.02 → 114.90 | 523.32 → 472.20 (**1.108×**, 9/9 wins) | 957.92 → 928.03 (**1.032×**, 8/9 wins) |

The opt-in path reduced forward time by **4.2% / 9.8%** on the 5090 / 4060 Ti. Full-program time was **0.9% slower / 3.1% faster**, respectively. Setup rose by about 8.3 ms and 23.3 ms; the weight-packing kernels themselves took only about 0.11 ms and 0.49 ms, so the setup increase should not be attributed to the packing kernels alone. There is no direct Stage 0 vs. Tensor FC2 run; the two comparisons above are reported separately. [Paired wall samples](benchmarks/tensor-fc2-wall.csv)

## Correctness and compatibility

- The course comparator passed all 100 images on both GPUs. Compared with Stage 11, all 100,000 probabilities were finite and the maximum absolute drift was `3.56e-4` on the 5090 and `3.32e-4` on the 4060 Ti. Labels matched exactly. This is **not** bit-for-bit FP32 equivalence.
- Batch sizes 1–4, a seven-image partial-batch run at batch 4, and nonuniform standalone FC2 tests with output guards passed.
- Linux runtime tests used NVIDIA driver 620.73.04. The Windows x64 host cross-build passed but does not test the Windows OpenCL compiler or the 512-work-item kernel launch. If the experimental path fails on a device, unset `VIT_FC2_TENSOR` to use Stage 11; the current opt-in path does not automatically recover from a build or launch failure.

## Opportunities left

1. **Find the extra setup cost.** Separate program build, buffer creation, and weight upload before choosing a fix. Test avoiding duplicate FC2 weight allocations in opt-in mode if they account for a significant part of the slowdown. Include any CPU-side conversion in full-program timing; the grading PC has a weaker CPU.
2. **Prototype Tensor Core FC1 + GELU.** FC1 is the next largest dense kernel. Keep bias and GELU FP32, test FC1 on its own, then test FC1 + FC2 together. If both win independently, compare storing a packed FP16 FC1 output for FC2 against converting during FC2 staging. Count the full cost and check accumulated numerical drift.
3. **Try a lower-work-group FC2 tile.** The current winner uses 512 work-items. Test a smaller group where each warp computes more than one MMA output tile, comparing reuse, register pressure, and forward time. This could also help if the grading driver reports a lower per-kernel launch limit.
4. **Consider QKV after the FFN work.** It is the next large projection. Leave softmax, LayerNorm, residuals, and the tiny final CLS block on the existing path until a profile justifies changing them. BF16 and TF32 passed instruction smoke tests, but neither was tested in the full model; try another precision only for a concrete accuracy or range problem.

Before making anything more than opt-in, run the supplied comparator and paired wall-time test on the actual Windows RTX 4060.

## Run it

From the project root after a Release build:

```sh
VIT_GPU=1 VIT_STAGE=11 VIT_BATCH=4 VIT_FC2_TENSOR=0 ./build/vit
VIT_GPU=1 VIT_STAGE=11 VIT_BATCH=4 VIT_FC2_TENSOR=1 ./build/vit
```

Use `VIT_TIMING_FILE` for setup/forward/cleanup wall time and an external timer for full-program time. For event profiling, run separately with `VIT_PROFILE_FILE`; the optional path records `fc2_tensor` and `fc2_weight_pack` alongside the remaining FP32 `fc2` events. The opt-in defaults to `VIT_FC2_TENSOR_VARIANT=shared_m32` and `VIT_FC2_TILE_K=32`.
