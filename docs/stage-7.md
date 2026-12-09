# Stage 7: Micro-batch independent images

Stage 7 defaults to **four images per batch**. `VIT_STAGE=7 VIT_BATCH=1..4` selects a size; `VIT_STAGE=5` restores the original one-image path.

Dense projections treat the batch as more rows: FC2 sees `4 × 197 = 788` rows in a full batch, with the same weights and kernel. Attention does **not** combine sequences. The score and context work-groups select an image and head separately, and softmax still normalizes one 197-key row. The final LayerNorm and classifier read one class token per image. The host uploads each image to its own buffer slice and reads the whole batch of probabilities once. The last batch can be smaller.

## Results

Medians for 100 images on each GPU. One warm-up and five measured wall-time runs per case, with rotated case order. FC2 numbers are sums of kernel event times from three separate profiled runs. The forward loop includes per-image uploads and batch readbacks; total wall time also includes OpenCL setup, loading files, and comparison.

| GPU | Stage | Batch | FC2 GPU time (ms) | Forward wall (s) | Total wall (s) |
|---|---:|---:|---:|---:|---:|
| RTX 5090 | 5 | 1 | 164.349 | 0.387 | 0.780 |
| | 7 | 1 | 164.330 | 0.387 | 0.801 |
| | 7 | 2 | 84.722 | 0.235 | 0.637 |
| | 7 | 4 | 46.676 | 0.178 | 0.568 |
| RTX 4060 Ti | 5 | 1 | 207.297 | 0.732 | 1.173 |
| | 7 | 1 | 207.238 | 0.733 | 1.153 |
| | 7 | 2 | 170.023 | 0.636 | 1.060 |
| | 7 | 4 | 150.234 | 0.593 | 1.017 |

Batch 4 improved forward wall time by **2.18×** on the 5090 and **1.23×** on the 4060 Ti. Total wall time improved by **1.37×** and **1.15×**, respectively. Kernel launches dropped from **13,800 to 3,450** for 100 images, while activation and input scratch buffers grew from about **11 MiB to 44 MiB**. The weights still reside on the GPU once. Batching improves throughput for this multi-image workload; it is not a claim about single-image latency.

All 100 predictions passed on both GPUs. All 100,000 output probabilities were bit-identical to Stage 5 for batch sizes 1 through 4. A five-image test at batch size 4 checked the partial batch and output guards on both GPUs.

[Wall samples](benchmarks/stages-5-7-wall.csv) · [GPU event samples](benchmarks/stages-5-7-events.csv)

The separate [tiled FlashAttention experiment](fa-experiment.md) did not improve the forward loop at batch 4 or 8, so Stage 7 retains conventional attention.

```sh
python bench_stages.py --gpu 0 1 --stages 5 7 --batch-sizes 1 2 4 --repeats 5 --csv /tmp/vit-batch.csv
VIT_GPU=0 VIT_STAGE=7 VIT_BATCH=4 VIT_PROFILE_FILE=/tmp/vit-batch-profile.csv ./build/vit
```
