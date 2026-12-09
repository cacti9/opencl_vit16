# FC1 + GELU tile sweep at batch 4

The experiment starts from Stage 8 at batch 4. FC1 multiplies `[788,768]` by the transpose of `[3072,768]`. Only FC1 changes. All variants use the same `4×4` register block, vector loads/stores, and fused bias + erf-GELU epilogue. An extracted `32×64×16` kernel controls for moving FC1 into a separate entry point.

We screened six standalone `BM×BN×BK` configurations, then tested `64×64×16` against the original and standalone control. The table shows medians from that matched rerun: one warm-up per case, nine wall-time repeats, and three separate event-profiled repeats. FC1 time sums 300 kernel events over 100 images. Forward wall includes transfers; full-program wall also includes setup, file I/O and comparison.

| GPU | `BM×BN×BK` | FC1 GPU time (ms) | Forward wall (s) | Full-program wall (s) |
|---|---|---:|---:|---:|
| RTX 5090 | Original `32×64×16` | 38.907 | 0.1713 | 0.583 |
| | Standalone `32×64×16` | 38.611 | 0.1717 | 0.568 |
| | **`64×64×16`** | **34.371** | **0.1663** | 0.577 |
| RTX 4060 Ti | Original `32×64×16` | 145.612 | 0.5767 | 1.016 |
| | Standalone `32×64×16` | 145.452 | 0.5765 | 1.015 |
| | **`64×64×16`** | **132.700** | **0.5602** | **1.000** |

`64×64×16` improved forward wall time by **2.94%** on the 5090 and **2.86%** on the 4060 Ti, winning all nine paired runs on both GPUs. Its full-program gains versus the original were smaller. On the 5090, it did not beat the standalone control's full-program median despite a faster forward loop.

Every tested variant matched all 100,000 Stage 8 probabilities bit-for-bit on both GPUs. The finalist also passed the partial-batch test. **`64×64×16` was adopted for FC1 in [Stage 9](stage-9.md).** This report shows the standalone prototype sweep; Stage 9 has a separate integrated rerun.

Raw samples: screening [wall](benchmarks/fc1-batched-screen-wall.csv) / [events](benchmarks/fc1-batched-screen-events.csv); finalists [wall](benchmarks/fc1-batched-finalists-wall.csv) / [events](benchmarks/fc1-batched-finalists-events.csv).
