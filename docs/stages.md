# ViT matmul stages

All stages run the same FP32 model on the supplied 100 images. The host pipeline, resident weights, scratch buffers, softmax, and fused FC1 GELU stay the same. The stages change the patch, QKV, attention output and MLP projections, plus `QKᵀ` and `PV`. The small classifier is unchanged. TA-supplied files and console messages are unchanged.

| Stage / Git tag | Matmul | Output tile | Outputs per work-item | Work-items per group |
|---|---|---:|---:|---:|
| `stage-0` | Plain scalar dot product; no explicit local tile | — | 1 | Runtime-selected |
| `stage-1` | Cooperative scalar loads into local-memory tiles | 16×32 | 1 | 512 |
| `stage-2` | Reuse scalar inputs in a per-thread register block | 16×32 | 4×4 | 32 |
| `stage-3` | Explicit `float4` loads/stores, with scalar score stores and safe tails | 16×32 | 4×4 | 32 |
| `stage-4` | Original study kernels and final geometry | 32×64 | 4×4 | 128 |

The tiled stages use `BK=16`. Stage 2 keeps output-tile size fixed, but work-group size changes as each work-item computes more outputs. Stage 4 switches to the unchanged study kernel, so Stage 3 → 4 compares the final geometry **and** loader implementation, not a pure tile-size microbenchmark.

## Measured results

Median seconds over three measured runs per GPU and stage, after one warm-up per stage. Cases ran serially with rotated stage order. The [raw CSV](benchmarks/stages-0-4.csv) groups samples by GPU, repeat, and stage; `run_order` records the actual order of measured runs. Host: Ryzen 9 9950X, Linux, NVIDIA driver 620.73.04.

| GPU | Stage | OpenCL setup (s) | Forward loop (s) | Total process (s) | Forward vs previous | Forward vs Stage 0 |
|---|---:|---:|---:|---:|---:|---:|
| RTX 5090 | 0 | 0.165 | 5.799 | 6.193 | — | 1.00× |
| | 1 | 0.173 | 1.739 | 2.159 | 3.33× | 3.33× |
| | 2 | 0.165 | 1.956 | 2.375 | 0.89× | 2.96× |
| | 3 | 0.167 | 1.381 | 1.798 | 1.42× | 4.20× |
| | 4 | 0.169 | 1.077 | 1.473 | 1.28× | 5.39× |
| RTX 4060 Ti | 0 | 0.185 | 20.845 | 21.264 | — | 1.00× |
| | 1 | 0.187 | 4.286 | 4.707 | 4.86× | 4.86× |
| | 2 | 0.186 | 2.379 | 2.806 | 1.80× | 8.76× |
| | 3 | 0.187 | 1.500 | 1.922 | 1.59× | 13.89× |
| | 4 | 0.189 | 1.330 | 1.776 | 1.13× | 15.68× |

- **Forward loop** is host wall time for all images, including image uploads, launches, GPU work and result readbacks. It excludes OpenCL setup and teardown; it is not a sum of GPU event durations.
- **Total process** includes everything, including loading files, output and comparison. Stage 4 is **4.20×** faster than Stage 0 on the 5090 and **11.97×** on the 4060 Ti by this measure.
- Stage 2 was slower than Stage 1 on the 5090 with this fixed geometry, but faster on the 4060 Ti. These timings do not identify the hardware bottleneck.
- All stages passed all 100 supplied predictions on both GPUs. Comparing all class probabilities on the first two images against `ViT_seq` gave a maximum absolute error of `2.98e-7` on every stage/GPU pair.

## Reproduce

From the project root, configure and build in Release, then run:

```sh
VIT_STAGE=2 ./build/vit
python bench_stages.py --gpu 0 1 --repeats 3 --csv /tmp/vit-stages.csv
```

The current checkout defaults to Stage 4; each `stage-N` tag builds with that stage as its default. The benchmark checks the result file against the course answers, records one CSV row per measured process, and leaves the TA's console output format alone. `VIT_TIMING_FILE` can also be used without the script for the model-only timings.
