# Stage 6: FC2 parameter sweep

**Outcome: no adopted speedup.** Both sweeps started from `stage-5` and changed only FC2 (`M=197`, `K=3072`, `N=768`). Neither produced a reliable full-program improvement, so the runtime remains at Stage 5. There is no `VIT_STAGE=6` kernel path.

## What we tested

- **Reduction depth:** `BK=16`, `32`, and `64`, with a `32×64` output tile.
- **Output tile:** `32×64`, `32×32`, and `16×64`, with `BK=16`. The smaller tiles give 168 and 156 work-groups per image, respectively, versus 84 for `32×64`.
- Both sweeps kept the `4×4` register block, storage layout, and bias epilogue. Each included the original Stage 5 FC2 and an equivalent standalone `32×64`, `BK=16` control to check for effects from extracting FC2 into a separate kernel.

## Results

Medians for the supplied 100 images. Each sweep ran five unprofiled wall-time repeats and three separate event-profiled repeats after warming up each case. Cases were run serially in rotated order. FC2 time sums 1,200 kernel events; total wall time includes setup, transfers, file I/O, and comparison. Compare variants **within** a sweep, since the two sweeps ran separately.

| Sweep | FC2 variant | RTX 5090 FC2 (ms) | RTX 5090 total (s) | RTX 4060 Ti FC2 (ms) | RTX 4060 Ti total (s) |
|---|---|---:|---:|---:|---:|
| Reduction depth | Original Stage 5 | 163.887 | 0.811 | 207.163 | 1.155 |
| | Standalone `BK=16` | 164.108 | 0.824 | 207.187 | 1.179 |
| | Standalone `BK=32` | 149.521 | 0.809 | 243.612 | 1.183 |
| | Standalone `BK=64` | 232.969 | 0.877 | 331.307 | 1.298 |
| Output tile | Original Stage 5 | 164.072 | 0.786 | 207.331 | 1.156 |
| | Standalone `32×64` | 164.195 | 0.785 | 207.398 | 1.155 |
| | Standalone `32×32` | 152.898 | 0.810 | 208.592 | 1.170 |
| | Standalone `16×64` | 178.781 | 0.813 | 225.580 | 1.192 |

`BK=32` and `32×32` reduced FC2 event time on the 5090 without reliably lowering total wall time. Neither helped the 4060 Ti. All variants passed the 100-image check on both GPUs and produced byte-identical saved predictions to the Stage 5 path.

Raw samples: reduction depth [wall](benchmarks/fc2-bk-wall.csv) / [events](benchmarks/fc2-bk-events.csv), output tile [wall](benchmarks/fc2-tile-wall.csv) / [events](benchmarks/fc2-tile-events.csv). The experimental kernels and runner are not part of the normal build.

## Remaining optimization opportunities

| Try next | Why and what to check |
|---|---|
| **Batch 2 or 4 independent images** | Give dense projections more token rows per launch. Keep attention and its softmax separate per image. Compare batch sizes 1, 2, and 4 for full-program throughput, latency, and memory use. |
| **Fuse residual additions into projection stores** | Add the skip input in the attention output and FC2 epilogues. This removes two launches per encoder and can eliminate the separate branch buffer. Measure full-model wall time; the existing add kernels are a small share of GPU time. |
| **Compare a fused attention core** | Try the tiled FlashAttention-style example against `scores → softmax → context` in the full model. Check all outputs and compare end-to-end time at `T=197`, not just attention-core time. |
| **Overlap transfers if profiling warrants it** | Double-buffer batches and use events to guard reuse. Measure whether transfer and execution actually overlap; do not assume overlap from extra queues alone. |
| **Improve patch embedding or the classifier last** | Try gathering patches directly in the projection loader, or a cooperative classifier/softmax. Prioritize these only if the updated profile shows they matter. |
