# Stage 0 vs. Stage 11: End-to-end speedup

This is a direct comparison of the scalar OpenCL baseline (Stage 0, batch 1) and the optimized implementation (Stage 11, batch 4). Both ran the same FP32 ViT-B/16 on the supplied 100 images. The speedup includes batching and the other optimizations; it is not a comparison of the final-block change alone.

## Results

Median wall time in seconds. Speedup is Stage 0 time divided by Stage 11 time.

| Local GPU | Stage 0 forward | Stage 11 forward | Forward speedup | Stage 0 full program | Stage 11 full program | Full-program speedup |
|---|---:|---:|---:|---:|---:|---:|
| RTX 5090 | 5.360 | 0.161 | **33.2×** | 5.748 | 0.577 | **10.0×** |
| RTX 4060 Ti | 20.932 | 0.527 | **39.7×** | 21.338 | 0.960 | **22.2×** |

- **Forward** covers all 100 images, including uploads, GPU work, and probability readbacks. **Full program** also includes OpenCL setup and cleanup, reading images and weights, writing predictions, and checking the answers. Those costs explain why the end-to-end speedups are smaller.
- Stage 11 won all five paired runs on both GPUs by both measures. Every run passed the supplied 100-image prediction check.
- These are local Linux results (Ryzen 9 9950X, NVIDIA driver 620.73.04), not measurements from the grading PC or RTX 4060.

## Reproduce

From the project root, build in Release and run:

```sh
python bench_stages.py --gpu 0 1 --stages 0 11 --batch-sizes 4 --repeats 5 --csv /tmp/vit-stage-0-vs-11.csv
```

GPU 0 was the RTX 5090 and GPU 1 the RTX 4060 Ti on this machine. The script uses batch 1 for Stage 0, warms up each case once, alternates stage order over five measured pairs per GPU, and checks the predictions against the supplied answers. [Raw wall-time samples](benchmarks/stage-0-vs-11-wall.csv) · [All optimization stages](stages.md)
