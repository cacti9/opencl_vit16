# Stage 10: Larger QKV projection tile

Stage 10 changes only the packed QKV projection at the default batch size 4 (`M=788`, `N=2304`, `K=768`). It uses the same `64×64×16` tile and `4×4` register block as Stage 9's FC1 instead of `32×64×16`. QKV layout, bias, attention scores, softmax, context, and FC2 are unchanged. `VIT_STAGE=9` retains the original QKV tile.

## Measurements

The prototype screened eight standalone configurations, including a `32×64×16` extraction control. `64×64×16` won on both GPUs. `32×128×16` was excluded before timing: the cooperative A-loader's stripe height would be 64 for a 32-row tile, which violates the helper's tile coverage assumptions. See the screening [wall](benchmarks/qkv-batched-screen-wall.csv) / [events](benchmarks/qkv-batched-screen-events.csv) and finalist [wall](benchmarks/qkv-batched-finalists-wall.csv) / [events](benchmarks/qkv-batched-finalists-events.csv) samples.

The integrated run below uses the supplied 100 images, batch 4, nine paired wall-time runs and three separate event-profiled runs per stage. QKV GPU time sums 300 kernel events. Forward time includes transfers; full-program time also includes setup, file I/O, and comparison.

| GPU | QKV GPU time, 9 → 10 (ms) | Forward wall, 9 → 10 (s) | Full-program wall, 9 → 10 (s) |
|---|---:|---:|---:|
| RTX 5090 | 29.499 → 26.140 | 0.1666 → 0.1631 (**2.1% less**) | 0.575 → 0.556 |
| RTX 4060 Ti | 110.179 → 98.252 | 0.5597 → 0.5476 (**2.2% less**) | 0.998 → 0.974 |

Stage 10 won 8/9 and 9/9 paired forward runs, respectively, and 6/9 full-program pairs on each GPU. All 100,000 probabilities matched Stage 9 bit-for-bit at batch sizes 1–4 on both GPUs. A five-image run verified a partial final batch and output guards.

[Integrated wall samples](benchmarks/stages-9-10-wall.csv) · [Integrated GPU event samples](benchmarks/stages-9-10-events.csv)

## RTX 4060 compatibility and grading preflight

**Expected to run on an RTX 4060 with a working NVIDIA OpenCL driver, but not tested on that model.** NVIDIA lists both the [RTX 4060 and 4060 Ti as Ada, compute capability 8.9](https://developer.nvidia.com/cuda/gpus); this is architecture evidence, not a guarantee about a specific OpenCL driver. The desktop 4060 has [8 GB VRAM](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4060-4060ti/). At batch 4 the GPU buffers hold about 330 MiB of weights plus 44 MiB of scratch, before driver overhead; the largest individual buffer is 9 MiB. Stage 10 adds no buffer. Fewer SMs and different memory bandwidth can change the speedup without invalidating the launch.

The wider projections use OpenCL C 1.2, 256 work-items per group, and 8 KiB of declared local storage. On our 4060 Ti, the driver reported 1,024 work-items per group and 48 KiB of local memory for the device, but only **256 work-items** and **8,208 bytes of local storage** for each compiled wide kernel (maximum group size and actual local storage, respectively). The per-kernel maximum is the relevant limit, not just the device maximum. The host checks the selected device and each compiled wide kernel, then falls back **per projection** to the known 128-work-item kernel if the wide launch does not fit. Simulated lower kernel limits verified both QKV-only and combined FC1/QKV fallback, bit-for-bit on both GPUs. This fallback does not fix missing drivers, files, or OpenCL build failures.

Before submission, build Release/x64 and run the **exact submission on the TA's RTX 4060**, from the project root with `Data/`, `Network/`, and all `.cl` files present. Verify the NVIDIA GPU is selected (use `VIT_GPU` if another OpenCL GPU enumerates first) and that the supplied comparator passes all 100 images. `VIT_STAGE=8` selects the earlier 128-work-item projection path if an explicit fallback is needed. Linux was tested on both local GPUs and Windows cross-build succeeded; native Windows and the TA's 4060 remain untested.

```sh
VIT_STAGE=10 ./build/vit
python bench_stages.py --gpu 0 1 --stages 9 10 --batch-sizes 4 --repeats 9 --csv /tmp/vit-qkv-stage10.csv
```
