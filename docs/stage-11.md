# Stage 11: Compute only the class token in the last encoder block

The classifier only reads token 0 (CLS) from each image. Stage 10 already normalized only that token after the encoder, but the last encoder block still produced outputs for all 197 tokens. Stage 11 leaves blocks 1–11 unchanged and drops unused output rows in block 12. This is not token pruning: CLS can still attend to **all 197 input tokens**.

- **Keep all tokens through the first LayerNorm and QKV projection.** The class query needs every K and V. The existing fused projection also computes the other Q rows, which are not read.
- **Only score the class query.** Per head, `QKᵀ` produces one row of 197 scores instead of a `197×197` matrix. The existing 64-lane softmax normalizes that row; `PV` returns one context row per head.
- **Keep one compact row per image from there.** The attention output projection, two residual additions, second LayerNorm, and both MLP projections now operate on CLS rows only. The first residual gathers the strided CLS row from each original sequence. The final LayerNorm reads the compact rows directly.

This changes the amount of work, not FP32 precision, weights, or the reduction length for any retained output. The new attention kernels reuse the `32×64×16` tiles with one valid query row and 128 work-items. Scratch allocations and launch count (3,450 for 100 images at batch 4) remain the same; earlier blocks still need the full buffers. The [Stage 10 wide-projection fallback](stage-10.md#rtx-4060-compatibility-and-grading-preflight) is unchanged.

## Results

100 images, batch 4, 12 matched wall-time pairs per GPU after warm-up, alternating stage order. GPU event medians come from three separately profiled runs per stage. Forward wall time includes image uploads and probability readbacks; full-program wall time also includes setup, file I/O and comparison.

| GPU | Forward wall, 10 → 11 (ms) | Forward improvement | Forward paired wins | Full-program wall, 10 → 11 (ms) | Full-program paired wins |
|---|---:|---:|---:|---:|---:|
| RTX 5090 | 163.25 → 161.08 | 1.33% | 9/12 | 554.39 → 564.28 | 6/12 |
| RTX 4060 Ti | 546.76 → 521.32 | 4.65% | 12/12 | 985.04 → 952.47 | 11/12 |

On the 4060 Ti, the two FFN kernels together fell from 279.95 to 261.49 ms of GPU time, the largest part of the saving. The 5090 forward loop improved, but the full-program runs did not show a reliable gain. [Wall samples](benchmarks/stages-10-11-wall.csv) · [GPU event samples](benchmarks/stages-10-11-events.csv)

### Why keep the full QKV projection?

A second prototype launched dense K/V tiles plus one strided tile of class queries, skipping the other Q outputs. Compared to the simpler prototype, it saved another 0.10 ms of median forward time on the 5090 and 1.62 ms on the 4060 Ti, but did not improve median full-program time. Stage 11 keeps the existing QKV path rather than adding a special projection kernel. [Prototype wall samples](benchmarks/final-cls-prototype-wall.csv) · [Prototype GPU event samples](benchmarks/final-cls-prototype-events.csv)

## Double buffering opportunities

Stage 11 already alternates two encoder activation buffers between layers. That reuses storage; it does not overlap transfers or prefetch GEMM tiles.

1. **Overlap transfers between batches.** Stage 11 uploads each batch on one in-order queue and waits for a blocking result read before proceeding. Test two device input/output slots so the next batch can upload while the GPU computes the current one. Use OpenCL events to protect slot reuse and preserve image order. Keep per-image uploads for the first comparison: a separate packed-upload experiment did not reliably improve wall time once CPU copying was included. Verify actual overlap with event timestamps and compare forward and full-program wall time, including tail batches, against the current one-queue path.
2. **Prefetch GEMM tiles.** The tiled kernels stage one A/B tile at a time in local memory. Test alternating two local-memory tile buffers so loading the next K slice can overlap arithmetic on the current one. Start with a large projection such as FC2. Extra local memory, synchronization, or register pressure can cancel the gain; two buffers alone do not prove overlap. Check kernel time and full-model forward time before adopting it.

## Validation and reproduction

- The course comparator passed all 100 images on both GPUs. All 100,000 probabilities matched Stage 10 bit-for-bit at batch sizes 1–4. A seven-image run at batch 4 also matched and left the output guards untouched. Forcing both wide projections onto their existing 128-work-item fallbacks preserved the same results.
- Linux Release build, OpenCL C 1.2 syntax check, and Windows x64 cross-build passed. Native Windows and RTX 4060 execution remain untested. Include `kernel_final_cls.cl` in the handoff and run the [grading preflight](stage-10.md#rtx-4060-compatibility-and-grading-preflight) on the actual PC.

From the project root, after building in Release:

```sh
python bench_stages.py --gpu 0 1 --stages 10 11 --batch-sizes 4 --repeats 12 --csv /tmp/vit-final-cls.csv
VIT_STAGE=11 VIT_PROFILE_FILE=/tmp/vit-stage11-events.csv ./build/vit
```
