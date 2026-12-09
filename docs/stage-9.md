# Stage 9: Larger FC1 tile for batched inference

Use `BM×BN×BK = 64×64×16` for **FC1 + erf-GELU only**. Stage 8 used `32×64×16`. At batch 4, FC1 multiplies `[788,768]` by the transpose of `[3072,768]`. The `4×4` register block, weights, bias, GELU, and reduction order are unchanged. All other matmuls, including attention and FC2, keep their Stage 8 tiles. See the [FC1 tile sweep](fc1-batched-experiment.md) for how this tile was selected.

## Integrated Stage 8 → 9 results

Medians over the supplied 100 images at batch 4: nine paired unprofiled runs and three separate event-profiled runs per case. FC1 GPU time sums 300 events. Forward wall includes transfers, but excludes setup and file I/O.

| GPU | FC1 GPU time (ms) | Forward wall (s) | Full-program wall (s) |
|---|---:|---:|---:|
| RTX 5090 | 38.993 → 34.632 | 0.1730 → 0.1672 (**3.3% less**) | 0.561 → 0.573 |
| RTX 4060 Ti | 145.332 → 132.041 | 0.5772 → 0.5605 (**2.9% less**) | 1.015 → 1.000 |

Stage 9 won all nine paired forward runs on both GPUs. Full-program time did not show a reliable gain on the 5090 (4/9 wins); on the 4060 Ti, Stage 9 won 7/9. All 100,000 probabilities matched Stage 8 bit-for-bit at batch sizes 1–4 on both GPUs. The five-image partial-batch test also passed with output guards intact.

[Wall samples](benchmarks/stages-8-9-wall.csv) · [GPU event samples](benchmarks/stages-8-9-events.csv)

## Why `BM=64` slowed the earlier attention test

To check the reported slowdown, we ran the fused-QKV study attention harness at `T=197`, changing `BM` from 32 to 64 in both the kernels and host launch geometry. Input and weights were resident, and softmax was unchanged. This used the checked-in `kernel_merge.cl` and the benchmark's synthetic data, **not the exact handwritten solution** from `previous_test/Test_Attention/`. Each GPU and tile had three runs with 100 warm-ups and 400 measured iterations of the fused-QKV schedule per run. Values below are medians of the run medians, in microseconds per attention call.

| GPU | Attention wall | QKV projection | Scores | Softmax | Context | Output projection |
|---|---:|---:|---:|---:|---:|---:|
| RTX 5090 | 107.33 → 119.55 | 42.27 → 41.95 | 7.39 → 9.42 | 7.84 → 7.81 | 9.86 → 11.90 | 30.34 → 38.53 |
| RTX 4060 Ti | 259.37 → 278.69 | 114.69 → 122.88 | 18.43 → 19.46 | 36.86 → 36.86 | 14.34 → 16.38 | 49.15 → 56.32 |

The 4060 Ti slowdown reproduced: **7.4% higher attention wall time**, with the largest kernel-time increases in QKV and the output projection. Both tiles passed the harness's FP64-reference and guard checks. [Attention benchmark run medians](benchmarks/attention-bm-32-64-medians.csv)

A larger `BM` lets more output rows reuse each loaded B tile, but also makes each work-group larger (128 → 256 work-items) and raises local storage from 6 to 8 KiB per group with `BN=64` and `BK=16`. It changes both the number of groups the GPU can schedule and the amount of padded arithmetic:

| Workload | Row slots, `BM=32 → 64` | Unused row slots | Work-groups, `BM=32 → 64` |
|---|---:|---:|---:|
| Attention output projection (`M=197`, `N=768`) | 224 → 256 | 27 → 59 | 84 → 48 |
| Batched FC1 (`M=788`, `N=3072`) | 800 → 832 | 12 → 44 | 1,200 → 624 |

The kernel masks invalid rows on load and store, but still runs the tile's inner loop for them. At `M=197`, both last tiles start at row 192 and only five rows are useful. At `M=788`, the extra padding is a much smaller fraction of the work and FC1 still has hundreds of groups. Changing the shared attention `BM` also affects QKV, `QKᵀ`, and `PV`, not just the output projection. These are plausible reasons for the different results; we did not measure hardware counters to isolate occupancy, cache traffic, or the exact cost of padded work.

When testing a different `BM`, update **both** the local size `BM*BN/(TM*TN)` and the global row dimension `ceil(M/BM)*local_size`. Changing only the kernel macro can invalidate the timing by computing the wrong output.

## Reproduce Stage 9

```sh
VIT_STAGE=9 ./build/vit
python bench_stages.py --gpu 0 1 --stages 8 9 --batch-sizes 4 --repeats 9 --csv /tmp/vit-fc1-stage9.csv
```
