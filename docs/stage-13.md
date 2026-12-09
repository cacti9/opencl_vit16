# Stage 13: Prefetch FC2 tiles

Opt in with `VIT_STAGE=13`. This tests FC2 prefetching **on top of Stage 11**, without Stage 12's upload overlap. Stage 11 remains the default.

## What changed

`ViT_opencl.c` loads `kernel_fc2_prefetch.cl` only for Stage 13 and dispatches it for FC2 in encoder blocks 1–11 (`M=788, N=768, K=3072` at batch 4). Block 12's class-token FC2 and all other kernels are unchanged.

The control kernel stages, synchronizes, computes, and synchronizes again before reusing the same local tile. Stage 13 requests the next tile's global vectors into private values before computing the current tile, then stores those values into alternate local storage. A work-group barrier publishes the next tile before switching. It keeps the `32×64×16` tile, 128 work-items, FP32 bias, and the original order of FMAs. Declared local tile storage rises from **6 to 12 KiB per group**; no extra device buffers are allocated. The experiment measures the effect of this scheduling and barrier change, not physical overlap of instructions.

## Measurements

The initial resident, single-FC2 test at batch-4 shape matched all 605,184 outputs exactly. Prefetch won 10/10 pairs on each GPU: **160.30 → 136.78 µs** on the RTX 5090 and **535.55 → 499.71 µs** on the RTX 4060 Ti.

The integrated Release run used the supplied 100 images, batch 4, one warm-up and nine alternating unprofiled pairs per GPU. FC2 event totals are medians from three separately profiled pairs. Stage 13 recorded 275 prefetch FC2 calls plus 25 unchanged final-block FC2 calls; the control recorded 300 unchanged FC2 calls.

| GPU | All FC2 GPU time, 11 → 13 | Forward wall, 11 → 13 | Full-program wall, 11 → 13 |
|---|---:|---:|---:|
| RTX 5090 | 46.69 → 42.70 ms (**8.55% lower**) | 160.04 → 155.77 ms (**2.67% lower**, 8/9 wins) | 548.43 → 561.25 ms (5/9 wins) |
| RTX 4060 Ti | 139.22 → 134.50 ms (**3.39% lower**) | 523.20 → 520.46 ms (**0.52% lower**, 9/9 wins) | 941.75 → 945.77 ms (3/9 wins) |

The integrated results support a smaller forward gain than the standalone GEMM numbers suggest. Full-program time, which also includes setup, file I/O and the course comparator, did not improve reliably. [Wall samples](benchmarks/stages-11-13-wall.csv) · [FC2 event samples](benchmarks/stages-11-13-events.csv)

## Validation and reproduction

Both GPUs passed the course comparator. All 100,000 probabilities matched Stage 11 bit-for-bit at batch sizes 1–4. A nine-image run at batch 4 matched and passed output guards. A transfer trace confirmed Stage 13 had no upload/compute overlap. Linux Release build, OpenCL C 1.2 syntax check, and Windows x64 cross-build passed; native Windows and the grading RTX 4060 remain untested.

From the project root after building in Release:

```sh
VIT_STAGE=13 ./build/vit
python bench_stages.py --gpu 0 1 --stages 11 13 --batch-sizes 4 --repeats 9 --csv /tmp/vit-stage13.csv
VIT_GPU=1 VIT_STAGE=13 VIT_PROFILE_FILE=/tmp/vit-stage13-events.csv ./build/vit
```
