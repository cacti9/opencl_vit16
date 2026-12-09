# FC2 tile sweep at batch 4 (not adopted)

The earlier [Stage 6 sweep](stage-6.md) used one image at a time (`M=197`). This experiment starts from Stage 8 at batch 4: FC2 multiplies `[788,3072]` by the transpose of `[768,3072]`. Only FC2 changes; all variants keep the same `4×4` register block, scalar arithmetic, vector loads/stores, and bias epilogue. An extracted `32×64×16` kernel serves as a control alongside Stage 8's original `linear_bias`.

First we screened eight `BM×BN×BK` configurations, then tested the two finalists against the original and standalone control. The tables report the matched finalist rerun: nine wall-time repeats, three separate event-profiled repeats, and a warm-up per case. FC2 times sum 300 kernel events over 100 images. Forward wall time includes transfers; total wall time includes setup, file I/O, and comparison.

| GPU | `BM×BN×BK` | FC2 GPU time (ms) | Forward wall (s) | Total wall (s) |
|---|---|---:|---:|---:|
| RTX 5090 | Original `32×64×16` | 46.208 | 0.1715 | 0.583 |
| | Standalone `32×64×16` | 46.203 | 0.1716 | 0.563 |
| | `64×64×16` | 51.424 | 0.1774 | 0.575 |
| | `64×64×32` | 44.442 | 0.1703 | 0.559 |
| RTX 4060 Ti | Original `32×64×16` | 151.818 | 0.5791 | 0.999 |
| | Standalone `32×64×16` | 151.574 | 0.5794 | 1.007 |
| | `64×64×16` | 142.762 | 0.5688 | 0.989 |
| | `64×64×32` | 164.953 | 0.5871 | 1.010 |

`64×64×32` improved forward wall time by 0.7% on the 5090 (8/9 paired wins), while `64×64×16` improved it by 1.8% on the 4060 Ti (9/9 paired wins). Both regressed on the other GPU. The 5090's larger whole-program change also appeared in the standalone control, whose forward time did not improve. **Keep the shared Stage 8 tile** rather than adding device-specific settings for these gains.

All variants passed the 100-image check and matched all 100,000 Stage 8 probabilities bit-for-bit on both GPUs. Both finalists also passed the partial-batch test. The experimental kernel and host were kept outside the normal build.

Raw samples: screening [wall](benchmarks/fc2-batched-screen-wall.csv) / [events](benchmarks/fc2-batched-screen-events.csv); finalists [wall](benchmarks/fc2-batched-finalists-wall.csv) / [events](benchmarks/fc2-batched-finalists-events.csv).
