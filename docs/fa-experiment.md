# Tiled FlashAttention experiment (not adopted)

**Stage 7 keeps conventional attention.** The tested kernel is our educational OpenCL FP32 implementation, based on [`kernel_fa_tiled.cl`](../opencl_attention_test/kernel_fa_tiled.cl). It is not the official FlashAttention-1 kernel or any of the later CUDA implementations. It stages K/V tiles in local memory and uses online softmax, scalar FP32 FMA, and work-group barriers. It does not use Tensor Core matmuls or asynchronous pipelines.

The prototype replaced `scores → softmax_rows → context` with one launch. It did not allocate a global score/probability buffer. The projections, LayerNorm, and rest of Stage 7 were unchanged. Batch sizes 4 and 8 still used separate **197-token** sequences for each image and head. The experimental host and batched FA kernel were tested outside the repository.

## Results

Medians for 100 images. Each batch size was tested in a separate matched sweep: one warm-up per case, seven alternating unprofiled wall-time runs per variant, and three separate event-profiled runs. Core GPU time is the sum of attention-core kernel events. Full-program wall includes setup, input loading, and comparison.

| GPU | Batch | Core GPU time: conventional → FA (ms) | Forward wall: conventional → FA (s) | Full-program wall: conventional → FA (s) |
|---|---:|---:|---:|---:|
| RTX 5090 | 4 | 17.34 → 19.14 | 0.176 → 0.180 | 0.580 → 0.580 |
| RTX 5090 | 8 | 14.97 → 17.46 | 0.155 → 0.158 | 0.576 → 0.558 |
| RTX 4060 Ti | 4 | 62.54 → 73.86 | 0.592 → 0.604 | 1.021 → 1.041 |
| RTX 4060 Ti | 8 | 59.70 → 71.67 | 0.582 → 0.594 | 1.027 → 1.016 |

FA removed 600 launches at batch 4 and 312 at batch 8. Even so, the measured attention core and forward loop took longer in all four comparisons. At batch 8, FA won **zero of seven** paired forward runs on either GPU. Its lower full-program medians at batch 8 were not consistent across pairs: it won 4/7 on the RTX 5090 and 2/7 on the RTX 4060 Ti. We do not treat those medians as a model speedup.

All 100 predictions passed. Across all 100,000 output probabilities, the largest absolute difference from conventional attention was `1.13e-6` on either GPU. Partial batches and output guards also passed.

**Scope:** This kernel did not speed up our short-sequence, FP32 OpenCL ViT workload. It does not show that optimized FlashAttention implementations are slower, and the timings alone do not identify the hardware bottleneck.

[Wall samples](benchmarks/fa-wall.csv) · [GPU event samples](benchmarks/fa-events.csv). `run_order` is the measured order within each batch-size sweep.
