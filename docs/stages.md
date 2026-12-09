# ViT optimization stages

All stages run the same FP32 model on the supplied 100 images. All stages reuse resident weights and scratch buffers and keep fused FC1 GELU and the same classifier. TA-supplied files and console messages are unchanged.

## Stage overview

Stages 0–4 change the patch, QKV, attention output and MLP projections, plus `QKᵀ` and `PV`. Stage 5 keeps Stage 4's matmul and changes LayerNorm. Stage 7 groups independent images without changing their attention sequence length. Stage 8 tunes the conventional row softmax. Stage 9 changes only the FC1 tile. Stage 10 applies the same larger tile to the QKV projection. Stage 11 computes only the class-token output in the final encoder block. Stage 12 overlaps batch uploads without changing the kernels. Stage 13 prefetches FC2 tiles without upload overlap.

| Stage | Change | Matmul output tile | Matmul outputs per work-item | Matmul work-items per group |
|---|---|---:|---:|---:|
| `stage-0` | Plain scalar dot product; no explicit local tile | — | 1 | Runtime-selected |
| `stage-1` | Cooperative scalar loads into local-memory tiles | 16×32 | 1 | 512 |
| `stage-2` | Reuse scalar inputs in a per-thread register block | 16×32 | 4×4 | 32 |
| `stage-3` | Explicit `float4` loads/stores, with scalar score stores and safe tails | 16×32 | 4×4 | 32 |
| `stage-4` | Original study kernels and final geometry | 32×64 | 4×4 | 128 |
| 5 | [Cooperative LayerNorm](stage-5.md): 128 work-items per token | 32×64 | 4×4 | 128 |
| 6 (experiment) | [FC2 parameter sweep](stage-6.md): no change adopted | 32×64 retained | 4×4 | 128 |
| 7 | [Micro-batch independent images](stage-7.md): four images per batch by default | 32×64 | 4×4 | 128 |
| 8 | [Tuned row softmax](stage-8.md): 64 work-items per row and private values | 32×64 | 4×4 | 128 |
| 9 | [Larger FC1 tile](stage-9.md) at the batched shape | 64×64 for FC1; others unchanged | 4×4 | 256 for FC1; others unchanged |
| 10 | [Larger QKV tile](stage-10.md) at the batched shape | 64×64 for FC1 and QKV; others unchanged | 4×4 | 256 for FC1 and QKV if supported; 128 otherwise |
| 11 (default) | [Class-token-only final block](stage-11.md): attend to all keys with only the class query | Same tiles as Stage 10; fewer output rows in block 12 | 4×4 | Same as Stage 10 |
| 12 (opt-in) | [Double-buffered batch uploads](stage-12.md): upload the next batch on a separate queue | Same as Stage 11 | 4×4 | Same as Stage 11 |
| 13 (opt-in) | [FC2 tile prefetch](stage-13.md) in blocks 1–11; no upload overlap | Same as Stage 11 | 4×4 | Same as Stage 11 |

The tiled stages use `BK=16`. Stage 2 keeps output-tile size fixed, but work-group size changes as each work-item computes more outputs. Stage 4 switches to the unchanged study kernel, so Stage 3 → 4 compares the final geometry **and** loader implementation, not a pure tile-size microbenchmark.

## Measured results

For a direct baseline-to-final comparison, see [Stage 0 vs. Stage 11: End-to-end speedup](stage-0-vs-11.md).

Median seconds over three measured runs per case for Stages 0–5, five for the Stage 7 comparison, seven for Stage 8, nine each for Stages 9, 10, 12 and 13, and twelve for Stage 11, after one warm-up per case. Cases ran serially with rotated stage order. Samples are grouped by GPU, repeat, and stage; `run_order` records the actual execution order. Host: Ryzen 9 9950X, Linux, NVIDIA driver 620.73.04.

[Stages 0–4 raw CSV](benchmarks/stages-0-4.csv) · [Matched Stages 4–5 raw CSV](benchmarks/stages-4-5-wall.csv) · [Matched Stages 5–7 raw CSV](benchmarks/stages-5-7-wall.csv) · [Matched Stages 7–8 raw CSV](benchmarks/stages-7-8-wall.csv) · [Matched Stages 8–9 raw CSV](benchmarks/stages-8-9-wall.csv) · [Matched Stages 9–10 raw CSV](benchmarks/stages-9-10-wall.csv) · [Matched Stages 10–11 raw CSV](benchmarks/stages-10-11-wall.csv) · [Matched Stages 11–12 raw CSV](benchmarks/stages-11-12-wall.csv) · [Matched Stages 11–13 raw CSV](benchmarks/stages-11-13-wall.csv)

| GPU | Stage | OpenCL setup (s) | Forward loop (s) | Total process (s) | Forward vs comparison stage | Forward vs Stage 0 |
|---|---:|---:|---:|---:|---:|---:|
| RTX 5090 | 0 | 0.165 | 5.799 | 6.193 | — | 1.00× |
| | 1 | 0.173 | 1.739 | 2.159 | 3.33× | 3.33× |
| | 2 | 0.165 | 1.956 | 2.375 | 0.89× | 2.96× |
| | 3 | 0.167 | 1.381 | 1.798 | 1.42× | 4.20× |
| | 4 | 0.169 | 1.077 | 1.473 | 1.28× | 5.39× |
| | 5† | 0.166 | 0.387 | 0.784 | 2.59× | — |
| | 7‡ | 0.163 | 0.178 | 0.568 | 2.18× | — |
| | 8§ | 0.165 | 0.171 | 0.589 | 1.03× | — |
| | 9¶ | 0.168 | 0.167 | 0.573 | 1.03× | — |
| | 10‖ | 0.166 | 0.163 | 0.556 | 1.02× | — |
| | 11# | 0.168 | 0.161 | 0.564 | 1.01× | — |
| | 12★ | 0.169 | 0.156 | 0.569 | 1.03× | — |
| | 13※ | 0.168 | 0.156 | 0.561 | 1.03× | — |
| RTX 4060 Ti | 0 | 0.185 | 20.845 | 21.264 | — | 1.00× |
| | 1 | 0.187 | 4.286 | 4.707 | 4.86× | 4.86× |
| | 2 | 0.186 | 2.379 | 2.806 | 1.80× | 8.76× |
| | 3 | 0.187 | 1.500 | 1.922 | 1.59× | 13.89× |
| | 4 | 0.189 | 1.330 | 1.776 | 1.13× | 15.68× |
| | 5† | 0.186 | 0.732 | 1.182 | 1.81× | — |
| | 7‡ | 0.185 | 0.593 | 1.017 | 1.23× | — |
| | 8§ | 0.185 | 0.574 | 1.011 | 1.03× | — |
| | 9¶ | 0.189 | 0.560 | 1.000 | 1.03× | — |
| | 10‖ | 0.187 | 0.548 | 0.974 | 1.02× | — |
| | 11# | 0.187 | 0.521 | 0.952 | 1.05× | — |
| | 12★ | 0.188 | 0.511 | 0.953 | 1.02× | — |
| | 13※ | 0.187 | 0.520 | 0.946 | 1.01× | — |

† Stage 5 speedups use Stage 4 times from the matched rerun: 1.000 s on the 5090 and 1.324 s on the 4060 Ti.

‡ Stage 7 uses batch size 4 and is compared against Stage 5 from its matched rerun: 0.387 s on the 5090 and 0.732 s on the 4060 Ti.

§ Stage 8 uses batch size 4 and is compared against Stage 7 from its matched rerun: 0.177 s on the 5090 and 0.592 s on the 4060 Ti.

¶ Stage 9 uses batch size 4 and is compared against Stage 8 from its matched rerun: 0.173 s on the 5090 and 0.577 s on the 4060 Ti.

‖ Stage 10 uses batch size 4 and is compared against Stage 9 from its matched rerun: 0.167 s on the 5090 and 0.560 s on the 4060 Ti.

\# Stage 11 uses batch size 4 and is compared against Stage 10 from its matched rerun: 0.163 s on the 5090 and 0.547 s on the 4060 Ti.

★ Stage 12 uses batch size 4 and is compared against Stage 11 from its matched rerun: 0.161 s on the 5090 and 0.522 s on the 4060 Ti.

※ Stage 13 also compares against Stage 11, not Stage 12: 0.160 s on the 5090 and 0.523 s on the 4060 Ti in its matched batch-4 rerun. Stage 0 was not rerun for these matched comparisons.

- **Forward loop** is host wall time for all images, including image uploads, launches, GPU work and result readbacks. It excludes OpenCL setup and teardown; it is not a sum of GPU event durations.
- **Total process** includes everything, including loading files, output and comparison. Stage 4 is **4.20×** faster than Stage 0 on the 5090 and **11.97×** on the 4060 Ti by this measure.
- Stage 2 was slower than Stage 1 on the 5090 with this fixed geometry, but faster on the 4060 Ti. These timings do not identify the hardware bottleneck.
- Stages 0–4 passed all 100 supplied predictions on both GPUs. Comparing all class probabilities on the first two images against `ViT_seq` gave a maximum absolute error of `2.98e-7` on every stage/GPU pair.

- Stage 5 also passed all 100 predictions on both GPUs. Its LayerNorm GPU time and full-program speedup are in the [Stage 5 report](stage-5.md).
- Stage 6 is a [parameter-sweep report](stage-6.md), not a runtime option.
- Stage 7 matched all Stage 5 class probabilities for batch sizes 1 through 4 on both GPUs. See the [Stage 7 report](stage-7.md) for the batch-size sweep.
- Stage 8 passed all 100 predictions on both GPUs. See the [Stage 8 report](stage-8.md) for the row-softmax sweep and the separate forward and full-program results.
- Stage 9 matched Stage 8 bit-for-bit on both GPUs. The [Stage 9 report](stage-9.md) includes a separate `BM` sweep for single-image attention.
- Stage 10 matched Stage 9 bit-for-bit on both GPUs. The [Stage 10 report](stage-10.md) covers the QKV sweep, launch fallback, and grading preflight.
- Stage 11 matched Stage 10 bit-for-bit on both GPUs. The [Stage 11 report](stage-11.md) explains why the other output rows are unnecessary and why the full QKV projection was kept.
- Stage 12 matched Stage 11 bit-for-bit. The [Stage 12 report](stage-12.md) shows actual upload/compute overlap and why this stage remains opt-in.
- Stage 13 also matched Stage 11 bit-for-bit. The [Stage 13 report](stage-13.md) compares the standalone FC2 pilot with the integrated model.

## Reproduce

From the project root, configure and build in Release, then run:

```sh
VIT_STAGE=2 ./build/vit
python bench_stages.py --gpu 0 1 --stages 0 1 2 3 4 --repeats 3 --csv /tmp/vit-matmul.csv
python bench_stages.py --gpu 0 1 --stages 4 5 --repeats 3 --csv /tmp/vit-layernorm.csv
python bench_stages.py --gpu 0 1 --stages 5 7 --batch-sizes 1 2 4 --repeats 5 --csv /tmp/vit-batch.csv
python bench_stages.py --gpu 0 1 --stages 7 8 --batch-sizes 4 --repeats 7 --csv /tmp/vit-softmax.csv
python bench_stages.py --gpu 0 1 --stages 8 9 --batch-sizes 4 --repeats 9 --csv /tmp/vit-fc1-stage9.csv
python bench_stages.py --gpu 0 1 --stages 9 10 --batch-sizes 4 --repeats 9 --csv /tmp/vit-qkv-stage10.csv
python bench_stages.py --gpu 0 1 --stages 10 11 --batch-sizes 4 --repeats 12 --csv /tmp/vit-final-cls.csv
python bench_stages.py --gpu 0 1 --stages 11 12 --batch-sizes 4 --repeats 9 --csv /tmp/vit-stage12.csv
python bench_stages.py --gpu 0 1 --stages 11 13 --batch-sizes 4 --repeats 9 --csv /tmp/vit-stage13.csv
```

The runnable `stage-N` tags through `stage-11` build with the tagged stage as their default. Stages 12 and 13 are opt-in with `VIT_STAGE=12` and `VIT_STAGE=13`, respectively. In the current checkout, use `VIT_STAGE=4` to select the original tiled implementation with scalar LayerNorm. The benchmark checks the result file against the course answers, records one CSV row per measured process, and leaves the TA's console output format alone. `VIT_TIMING_FILE` can also be used without the script for the model-only timings.
