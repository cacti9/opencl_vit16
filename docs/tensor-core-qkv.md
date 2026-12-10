# Experimental Tensor Core QKV projection

**Status:** Opt-in on `experimental/tensor-core`. Stage 11 FP32 remains the default. QKV Tensor Cores improved forward time on both local GPUs and full-program time on the RTX 4060 Ti. Native Windows and the grading RTX 4060 remain untested.

## Implementation

`VIT_QKV_TENSOR=1` uses the existing `32×64×32` Tensor Core kernel in `kernel_fc2_tensor.cl` for the packed QKV projection in **all 12 blocks** (`M=788, N=2304, K=768` at batch 4). The last block still needs all tokens' keys and values. The host packs each QKV weight matrix from `[output,input]` FP32 to FP16 once on the GPU, adding **40.5 MiB** of cached weights. The kernel converts activations as it stages them, runs FP16 MMA with FP32 accumulation, and adds and stores FP32 bias and outputs. The bias comes from the separate bias buffer, not the weight buffer.

This changes only the projection. Scores, FP32 softmax, context, and output projection use the existing kernels. FC2 stays FP32 unless separately enabled. Setting both Tensor flags shares one compiled matrix kernel and requires FC2's default `shared_m32`, `BK=32` configuration. No new GPU runtime library is required.

## Measurements and correctness

The corrected QKV-only prototype used the original course executable: 100 images, batch 4, one warm-up and 15 alternating unprofiled pairs per GPU. Full-program wall includes OpenCL setup, inference, input/output and the course comparator. Each paired run passed the comparator.

| GPU | Setup, FP32 → Tensor | Forward, FP32 → Tensor | Full program, FP32 → Tensor |
|---|---:|---:|---:|
| RTX 5090 | 168.50 → 175.61 ms | 160.20 → 154.84 ms (**3.34% lower**, 15/15 wins) | 554.38 → 554.53 ms (6/15 wins) |
| RTX 4060 Ti | 186.39 → 203.92 ms | 522.98 → 492.81 ms (**5.77% lower**, 15/15 wins) | 955.10 → 941.95 ms (**1.38% lower**, 12/15 wins) |

**Why the 5090 tied end-to-end:** Tensor QKV saved about 5.4 ms in the forward loop but added about 7.1 ms to OpenCL setup. The rest of the process varied by more than either change. On the 4060 Ti, the 30.2 ms forward saving outweighed the 17.5 ms setup increase, and full-program time fell by 13.1 ms. These are differences of medians; the timing columns need not add up to the full-program median.

Separate event runs took 27.60 → 26.30 ms for all 300 QKV projection calls on the 5090 and 98.06 → 91.64 ms on the 4060 Ti. GPU weight packing itself took 0.09 and 0.39 ms, respectively. That does not explain most of the setup increase; program build, buffer allocation, and uploads were not timed separately. [Paired wall samples](benchmarks/tensor-qkv-wall.csv)

The prototype matched all labels at batch sizes 1–4 and on a nine-image partial-batch run. All probabilities were finite; maximum absolute difference from FP32 Stage 11 was `2.38e-4` on the 5090 and `3.32e-4` on the 4060 Ti. This is not bitwise equality to FP32. The integrated opt-in reproduced the prototype probabilities exactly at batch 4. FP32, FC2-only, QKV-only, and QKV + FC2 all passed the original comparator and probability audit on both GPUs at batch 4; the combined setting has not been benchmarked for speed.

## Run it

From the project root after a Release build:

```sh
VIT_GPU=1 VIT_QKV_TENSOR=1 ./build/vit                  # QKV only
VIT_GPU=1 VIT_QKV_TENSOR=1 VIT_FC2_TENSOR=1 ./build/vit # both, default Tensor tile
```

Unset both flags for Stage 11 FP32. Use `VIT_TIMING_FILE` for setup/forward/cleanup wall time and a process-level timer for the full program. Profile separately with `VIT_PROFILE_FILE` to inspect `qkv_weight_pack` and `qkv_tensor`.
