# Stage 8: Tune conventional row softmax

Stage 8 keeps Stage 7's batch-4 attention pipeline (`QKᵀ → softmax → PV`). It changes only `softmax_rows`: one work-group still handles one 197-element score row, but now uses **64 work-items instead of 256**. Each work-item reads up to four scores into private storage, participates in the max and sum reductions, and writes only the final probabilities. Earlier stages still use the original 256-work-item kernel.

## Parameter sweep

Matched Stage 7 prototype runs at batch 4 over the supplied 100 images. Each case had one warm-up, seven unprofiled wall-time runs, and three separate event-profiled runs. The table shows median sums of softmax kernel event times.

| Work-items per row | Intermediate values | RTX 5090 softmax (ms) | RTX 4060 Ti softmax (ms) |
|---:|---|---:|---:|
| 256 | Score buffer | 7.345 | 33.277 |
| 128 | Score buffer | 4.419 | 18.313 |
| 64 | Score buffer | 3.473 | 12.268 |
| 128 | Private values | 4.074 | 16.787 |
| **64** | **Private values** | **2.759** | **10.235** |

[Sweep wall samples](benchmarks/softmax-sweep-wall.csv) · [Sweep event samples](benchmarks/softmax-sweep-events.csv)

## Integrated Stage 7 → 8 results

Medians from a separate matched rerun: seven alternating unprofiled runs and three separately profiled runs per case at batch 4. Forward time includes image transfers but not setup; full-program wall time includes file I/O and comparison.

| GPU | Softmax GPU time (ms) | Forward wall (s) | Full-program wall (s) |
|---|---:|---:|---:|
| RTX 5090 | 7.381 → 2.761 | 0.1768 → 0.1713 | 0.580 → 0.589 |
| RTX 4060 Ti | 33.172 → 10.253 | 0.5923 → 0.5738 | 1.041 → 1.011 |

Stage 8 won **all seven paired forward runs** on both GPUs, reducing median forward time by about **3.1%**. It also won all seven full-program runs on the 4060 Ti, but did not show a reliable full-program improvement on the 5090 (three wins out of seven). The launch count and attention score-buffer size did not change.

Both GPUs passed all 100 predictions. The largest absolute difference over all 100,000 probabilities versus Stage 7 was `1.37e-6`. A five-image run at batch 4 checked the partial batch and output guards.

[Wall samples](benchmarks/stages-7-8-wall.csv) · [GPU event samples](benchmarks/stages-7-8-events.csv)

Follow-up tile sweeps at `M=788`: [FC2](fc2-batched-experiment.md) found different winners on the two GPUs; [FC1 + GELU](fc1-batched-experiment.md) found one tile that improved forward time on both. Neither report changes the Stage 8 runtime.

```sh
python bench_stages.py --gpu 0 1 --stages 7 8 --batch-sizes 4 --repeats 7 --csv /tmp/vit-softmax.csv
VIT_GPU=1 VIT_STAGE=8 VIT_PROFILE_FILE=/tmp/vit-softmax-profile.csv ./build/vit
```
