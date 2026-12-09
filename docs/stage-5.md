# Stage 5: Cooperative LayerNorm

[Stage 4](stages.md) assigns one work-item to all 768 features of each token. Stage 5 assigns a **128-work-item group per token**. Each work-item loads six features, keeps them for the output, and contributes a partial sum and sum of squares. A local reduction gives the statistics for that token. The affine transform and epsilon are unchanged. This applies to all 24 encoder LayerNorm calls and the final class-token LayerNorm. Matmul, attention, and the rest of the pipeline stay unchanged.

## Results

Medians over three runs per GPU and stage on the same 100 images. The wall runs used a warm-up per case and rotated stage order. GPU event runs were separate so event collection would not affect wall measurements. LayerNorm times sum all 2,500 kernel events; forward wall time includes per-image transfers but excludes OpenCL setup.

| GPU | LayerNorm GPU time, 4 → 5 | Forward wall time, 4 → 5 | Total process wall time, 4 → 5 |
|---|---:|---:|---:|
| RTX 5090 | 637.014 → 13.758 ms (**46.30×**) | 1.000 → 0.387 s (**2.59×**) | 1.405 → 0.784 s (**1.79×**) |
| RTX 4060 Ti | 623.150 → 17.326 ms (**35.97×**) | 1.324 → 0.732 s (**1.81×**) | 1.751 → 1.182 s (**1.48×**) |

All 100 predictions passed on both GPUs. Against the CPU reference on the first two images, the maximum absolute difference over all class probabilities was `5.36e-7` on each GPU.

[Wall samples](benchmarks/stages-4-5-wall.csv) · [GPU event samples](benchmarks/stages-4-5-events.csv)

```sh
python bench_stages.py --gpu 0 1 --stages 4 5 --csv /tmp/vit-ln-wall.csv
VIT_GPU=0 VIT_STAGE=4 VIT_PROFILE_FILE=/tmp/vit-layernorm-stage4.csv ./build/vit
VIT_GPU=0 VIT_STAGE=5 VIT_PROFILE_FILE=/tmp/vit-layernorm-stage5.csv ./build/vit
```

`VIT_PROFILE_FILE` reports per-operation sums of OpenCL kernel event durations, not per-operation wall time. It does not print anything extra to the TA's console output.
