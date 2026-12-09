# Stage 12: Double-buffer batch uploads

Opt in with `VIT_STAGE=12`. Stage 11 remains the default: the forward loop consistently improved, but full-program time did not improve reliably and native Windows remains untested.

## What changed

Stage 11 uploads each batch on the compute queue and waits for its probabilities before starting the next batch. Stage 12 uses a second, in-order OpenCL queue for **uploads only** and alternates between two device image buffers. Individual image writes are unchanged: there is no CPU packing or extra copy.

- The last upload event gates the first `pack_patches` kernel for that batch. A compute-queue marker protects the input slot from being overwritten before its previous batch finishes. The producer queues are flushed before the other queue depends on their events.
- Kernels and nonblocking probability reads stay on the original in-order compute queue. This preserves ordering for shared activations and logits. Two host result slots are waited on only at reuse or final drain. Each copy uses the original image index, including for the partial final batch.
- Batch 4 adds **2.30 MiB** of device input storage and about **16 KiB** of host output staging. Weights, logits, activation scratch, kernels, and arithmetic are unchanged. No device-wide finish was added to the loop.

## Measurements

The integrated run used 100 images, batch 4, one warm-up per stage, and nine unprofiled pairs per GPU with alternating stage order. Forward wall includes uploads and probability reads; full-program wall also includes setup, cleanup, file I/O and comparison.

| GPU | Forward wall, 11 → 12 | Paired wins | Full-program wall, 11 → 12 | Paired wins |
|---|---:|---:|---:|---:|
| RTX 5090 | 160.96 → 155.65 ms (**3.30% lower**) | 9/9 | 553.38 → 569.28 ms (**2.87% higher**) | 3/9 |
| RTX 4060 Ti | 522.38 → 511.21 ms (**2.14% lower**) | 9/9 | 939.79 → 952.74 ms (**1.38% higher**) | 3/9 |

The isolated prototype also won all nine forward pairs on both GPUs. Its full-program medians went the other way (4.9% lower on the 5090 and 1.6% lower on the 4060 Ti), so the forward improvement reproduced but the full-program improvement did not. [Integrated wall samples](benchmarks/stages-11-12-wall.csv) · [Prototype wall samples](benchmarks/stage-12-prototype-wall.csv)

Separate device traces measured the intersection of the union of upload intervals with the union of kernel intervals. Stage 11 showed **zero** overlap. Stage 12 showed **1.095 ms** on the 5090 (22/24 next-batch transitions) and **8.460 ms** on the 4060 Ti (23/24). Both stages recorded 100 writes, 3,450 kernel launches, and 25 reads. [Overlap data](benchmarks/stages-11-12-overlap.csv)

## Validation and reproduction

Both GPUs passed the course comparator. All 100,000 probabilities matched Stage 11 bit-for-bit at batch sizes 1–4; a nine-image run (4/4/1) reused a slot for the tail and passed output guards. The Linux Release build and Windows x64 cross-build passed. Native Windows and the grading RTX 4060 still need runtime validation.

From the project root after building in Release:

```sh
./build/vit                       # Stage 11 default
VIT_STAGE=12 ./build/vit          # overlapping uploads, batch 4 by default
python bench_stages.py --gpu 0 1 --stages 11 12 --batch-sizes 4 --repeats 9 --csv /tmp/vit-stage12.csv
VIT_GPU=1 VIT_STAGE=12 VIT_TRANSFER_TRACE_FILE=/tmp/vit-stage12-trace.csv ./build/vit
```

Trace runs enable profiling and should be kept separate from wall-time runs. GEMM tile prefetching is a [separate opportunity](stage-11.md#double-buffering-opportunities) and was not tested here.
