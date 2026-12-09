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

## Reproduce the adopted path

```sh
python bench_stages.py --gpu 0 1 --stages 5 7 --batch-sizes 1 2 4 --repeats 5 --csv /tmp/vit-batch.csv
VIT_GPU=0 VIT_STAGE=7 VIT_BATCH=4 VIT_PROFILE_FILE=/tmp/vit-batch-profile.csv ./build/vit
```

## Follow-up experiments: not adopted

The [tiled FlashAttention experiment](fa-experiment.md) did not improve the forward loop at batch 4 or 8. Stage 7 retains conventional attention.

**Residual fusion.** The prototype adds each skip connection in the attention output projection and FC2 stores, so neither branch needs a separate `residual_add` launch or a temporary branch-output buffer. The matmuls, LayerNorm, and attention are otherwise unchanged.

Medians for 100 images. Each batch size was a separate matched sweep with a warm-up per case, nine alternating unprofiled wall-time runs, and three separate event-profiled runs. Compare the separate and fused paths **at the same batch size**.

| GPU | Batch | Forward wall, separate → fused (s) | Full-program wall, separate → fused (s) |
|---|---:|---:|---:|
| RTX 5090 | 4 | 0.1764 → 0.1753 | 0.5897 → 0.5704 |
| RTX 5090 | 8 | 0.1547 → 0.1539 | 0.5521 → 0.5488 |
| RTX 5090 | 16 | 0.1423 → 0.1409 | 0.5438 → 0.5590 |
| RTX 4060 Ti | 4 | 0.5938 → 0.5889 | 1.0151 → 1.0142 |
| RTX 4060 Ti | 8 | 0.5814 → 0.5767 | 1.0045 → 1.0013 |
| RTX 4060 Ti | 16 | 0.6130 → 0.6067 | 1.0606 → 1.0384 |

Fusion removed **600, 312, and 168 launches** at batch sizes 4, 8, and 16, respectively, and saved about **2.3, 4.6, and 9.2 MiB** of scratch. Forward time improved by about **0.5–1.0%**, but full-program gains were not consistent across GPUs and batch sizes. All probabilities matched the unfused path bit-for-bit, including partial batches. **No runtime change adopted.** Batch sizes 8 and 16 were experimental; the shipped cap and default are still 4.

[Residual wall samples](benchmarks/residual-wall.csv) · [Residual GPU event samples](benchmarks/residual-events.csv). `run_order` records execution order within each batch-size sweep.

## Remaining opportunities

| Priority | Experiment | What to check |
|---|---|---|
| 1 | **Tune FC1/FC2 for batched shapes.** The Stage 6 sweep used `M=197`; Stage 7 uses `M=788` at batch 4. FC1 and FC2 together account for about 86 ms on the 5090 and 295 ms on the 4060 Ti in the batch-4 kernel-event profile. | Try projection-specific tiles at `M=788`, and keep a candidate only if it improves matched full-program time. |
| 2 | **Tune the existing row softmax.** Test 128 or 64 work-items per row versus 256. If needed, keep exponents in private registers until the final store. | Compare softmax GPU time and whole-program wall time. Softmax sums to about 33 ms on the 4060 Ti at batch 4. |
| 3 | **Reduce or overlap transfers if measurements justify it.** The host still enqueues one upload per image. Try a single upload from a packed batch, then consider double buffering. | Include the CPU packing cost. Measure overlap with events and keep the original one-queue path as the control. |
| 4 | **Defer patch and classifier tuning.** Consider implicit patch gathering or cooperative classifier reductions only after the larger costs above. | Profile first; the current Stage 7 profile gives these relatively little room to improve total time. |
