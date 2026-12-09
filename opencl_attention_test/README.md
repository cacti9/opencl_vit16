# ViT attention: fused QKV vs independent head pipelines

A standalone OpenCL 1.2 benchmark for **one image / 197 tokens**, embedding
width 768, 12 heads, 64 features per head. It measures complete multi-head
self-attention, including the final 768-to-768 output projection:

```text
Q,K,V = linear projections of X
P[h] = softmax(Q[h] * transpose(K[h]) / 8)
Z[h] = P[h] * V[h]
Y = concatenate(Z[0..11]) * transpose(Wo) + bo
```

No GELU, dropout, layer normalization, residual addition, or FlashAttention.
Inputs are deterministic synthetic FP32 data with the ViT-B/16 weight shapes,
not downloaded trained-model weights. All weights use [output,input] storage.

## Files and run

- `kernel.cl`: four study kernels; attention dimensions are fixed at the top.
- `kernel_runtime_bench.cl`: runtime-dimension snapshot for benchmark-only experiments.
- `kernel_context_bench.cl`: flexible per-head context, built with the runtime snapshot.
- `kernel_merge.cl`: alternative all-heads kernels sharing one matmul() helper.
- `kernel_fa_naive.cl`: simplest scalar online-attention baseline for memorizing.
- `kernel_fa.cl`: basic parallel/vectorized core using online softmax.
- `kernel_fa_tiled.cl`: multi-query tiled core with shared K/V reuse.
- `Attention_opencl.c`: exam-style host function, modeled on `FFN_opencl.c`.
- `Common.h`: the provided-style Network type and combined-QKV function declaration.
- `attention_bench.c`: host schedules, FP64 CPU reference, validation, timings.
- `build.sh`: builds the benchmark executable (ignored by Git).

```sh
cd opencl_attention_test
./build.sh
./attention_bench 1 1000 197  # GPU index, runs, tokens
./attention_bench 0 1000 197
```

Run here so `kernel.cl`, `kernel_runtime_bench.cl` and `kernel_context_bench.cl`
can be found. Requires a C11 compiler, OpenCL headers and a GPU OpenCL runtime;
links with OpenCL and libm.

CLI: `./attention_bench [GPU index] [runs:10..10000] [tokens:1..1024] [existing artifact directory]`.
Defaults: GPU 0, 1000 runs, 197 tokens. On the tested system GPU 0 is RTX 5090,
GPU 1 RTX 4060 Ti. The token argument changes the sequence length of **one
image**; it is not the number of images. Do not combine independent images into
one attention sequence.

The study kernels fix T=197. At that length, the fused benchmark uses the study
program; at other lengths its attention core uses the runtime benchmark program.
Independent-head cores always use the runtime program. These programs share
one context; the study's T macro cannot alter the runtime kernels' parameters.

## Exam-style host function

`Attention_opencl.c` follows the supplied FFN test's format: source-loading,
build-error and initialization helpers, followed by one function to fill in.
It deliberately has **no main**; a supplied harness would call it per image.
The function has nine numbered steps.

```c
void attention_block_opencl(
    float *input, float *output,
    Network qkv_weight, Network qkv_bias,
    Network out_weight, Network out_bias);
```

This study interface now accepts the **combined QKV format reported by the TA**.
It expects input/output [197,768] and row-major weights stored [output,input]:

- `qkv_weight`: `[Wq; Wk; Wv]`, shape [2304,768], size 3*768*768 floats.
- `qkv_bias`: `[bq; bk; bv]`, shape [2304], size 3*768 floats.
- `out_weight`: [768,768]; `out_bias`: [768].

Network.size counts floats, not bytes, exactly as in the supplied FFN header.
The precise exam prototype/layout must still be checked against the actual
provided header/reference. This assumes role-major Q/K/V ordering, not per-head
interleaving, and does not transpose/repack the supplied data on the CPU.

The caller must supply valid pointers and correctly sized arrays; the host
omits argument pointer/size validation but retains OpenCL error checks. It
uploads the supplied QKV arrays directly, with no packing allocations, memcpy
loop or ownership transfer. It creates five kernel
objects, allocates/uploads buffers, sets arguments, launches QKV -> scores ->
softmax -> context -> output projection, reads the result, then releases resources. One **in-order** queue
makes intermediate events and CPU waits unnecessary. Head concatenation is
already handled by the context kernel; no extra copy kernel is needed.

It compiles against this directory's existing `kernel.cl`. Compile it as an
object to check the function without a test-provided main:

```sh
clang -std=c11 -O2 -Wall -Wextra -Wpedantic \
  -c Attention_opencl.c -o /tmp/Attention_opencl.o
```

This is teaching code with initialization and weight uploads **per call**, like
the course skeleton, not the persistent GPU-resident benchmark path below. It
selects the first platform's first GPU and exits on errors. The combined-QKV
interface was checked with both `kernel.cl` and `kernel_merge.cl` on both GPUs,
using two successive calls with different inputs, weights and biases. All
151,296 outputs per call matched FP64 (max errors 3.43505e-7 and 8.52943e-7),
and matched the prior separate-QKV interface exactly. Caller arrays were
unchanged and CPU output guards passed. Second-GPU/source selection used
temporary test adapters/directories, not changes to the study host's default loader.
No test-driver files were added here.

## The compared schedules

### 1. `fused_qkv` — 5 kernel launches, one queue

```text
one GEMM: X[T,768] * transpose(Wqkv[2304,768]) + bqkv
  -> scores for all 12 heads
  -> softmax for all 12 heads
  -> context for all 12 heads, writing merged Z[T,768]
  -> common output projection
```

QKV layout is `[token,role,feature]`, with each role containing all 768 features.
Head-aware indexing avoids separate split/merge-copy kernels.

### 2. `heads_12_queues` — 49 launches, 12 independent chains

Each head receives its own queue and this GPU-event dependency chain:

```text
GEMM X[T,768] * transpose(W_head[192,768]) + b_head
  -> head scores -> head softmax -> head context
```

Each head's 192 outputs are **Q64 + K64 + V64**, computed from all 768 input
features. Thus this version already fuses Q/K/V within each head, rather than
using 36 projection launches. Its packed weights contain exactly the same
values as the fused matrix, rearranged once during setup.

There are no dependencies **between** head chains. Each context kernel writes
disjoint columns of the shared merged Z matrix. The common output projection
runs on a thirteenth queue and waits for **all 12 context events**. Every head
queue is explicitly flushed; there are no CPU waits between stages. The only
CPU wait is for the final output-projection event.

### 3. `heads_one_queue` — serial-head control

The same per-head kernels and buffers run on one in-order queue. This shows
what happens when independent event chains are placed on a queue that still
serializes their execution.

This is a comparison of **complete pipeline designs**, not an isolated claim
that concatenating QKV weights alone accounts for every measured improvement.
The fused design also batches all heads into each attention-kernel launch.

## Kernels

| Kernel | Purpose |
|---|---|
| `linear_bias` | Study Kernel 6 structure with `outer()` and [output,input] weights; no GELU |
| `scores` | Per-head QK-transpose, scaling by 0.125, with query/key tails |
| `softmax_rows` | In-place stable row softmax, 256-work-item local reductions |
| `context` | Per-head PV with a reduction tail; directly writes merged Z |

Both study sources (`kernel.cl` and `kernel_merge.cl`) define these at the top:

```c
#define T 197
#define D 768
#define QKV_DIM (3 * D)
```

Their attention interfaces now contain only buffers:

```text
scores(QKV, S)
softmax_rows(S)
context(QKV, P, Z)
```

Host buffer/launch sizes must match these constants. The exam host binds the
new interfaces. `linear_bias(M,K,N,A,B,bias,C)` remains generic and unchanged;
its two projections still use N=2304 and N=768.

`linear_bias` uses the names and structure from
`../opencl_gemm_test/kernel6_transposed_b.cl`: cRow/cCol,
threadId/threadRow/threadCol, separate A/B loaders, advancing pointers, and
threadResults. Its accumulation calls `outer(a,b,threadResults)` instead of
copying into regM/regN, and the final store adds bias **without GELU**. Arguments
remain `(M,K,N,A,B,bias,C)`; their host bindings are unchanged. Scores/context share the
renamed `outer()` helper; the softmax kernel is unchanged by this refactor.

`scores` now follows the same study-kernel structure: A/B head views, separate
loaders, advancing pointers and threadResults. Here A=Qhead and B=Khead, and the
reduction dimension is HD=64. Their global row stride is fixed QKV_DIM=2304,
not HD; the K role starts at +D. Q/K reads use aligned `float4` pointer casts,
matching the study GEMM. QKV must be 16-byte aligned; D/QKV_DIM are multiples
of four. Query/key tails are zero-filled; output stores remain scalar with both
bounds checked, using fixed row stride T=197 and scale 1/8. No bias or GELU.

`context` follows normal-B `../opencl_gemm_test/kernel6.cl`: A=P[T,T],
B=V[T,64], C=Zhead[T,64], using the same thread/loader names and outer().
Their global row strides are fixed T=197, QKV_DIM=2304 and D=768. No dimension,
stride or extra output-offset arguments remain. Each head writes directly to
`Z[token*768 + head*64 + d]`.

P reads retain `vload4()` plus scalar partial-vector loads; aligned V reads and
Z stores use float4 casts. QKV/Z bases must be 16-byte aligned. The reduction
tail is zero-filled, and pointers advance only when another tile exists. No
bias/GELU or extra head-merge copy is introduced.

For benchmark-only variable lengths and packed heads, `kernel_runtime_bench.cl`
preserves the previous runtime interfaces. It is built with
`kernel_context_bench.cl` in a separate program; the latter retains its old
eight-argument context interface for head output offsets. The exam host needs
neither benchmark file. Five/49-launch schedules and FA interfaces are preserved.

Both fixed study sources passed repeated exam-host calls against FP64 and the
old runtime source on both GPUs, with exact counterpart outputs. All three
benchmark schedules passed at 16 token lengths on both GPUs; lengths other
than 197 exercise the runtime snapshot, not the fixed study attention kernels.
No timing tables were remeasured for this specialization.

GEMM tiles: BM=32, BN=64, BK=16, TM=TN=4, local size 128. Projection K/N must
be divisible by 16/64 respectively; all tested projections meet that rule.
The study attention kernels handle unpadded T=197: score stores do not truncate
`T/4`, and context loads handle unaligned P rows and the final partial K tile.
Other sequence lengths remain available through the runtime benchmark snapshot.
Keep host launch constants synchronized if tiles are changed. `D=768`, `HEADS=12`, and `HD=64` are fixed model constants.

## Measurement and correctness

- Input, weights, biases, and intermediates are GPU-resident. No input upload,
  output download, allocation, source compilation, or weight packing is timed.
- Wall latency includes dispatch, flushing, dependencies, and waiting for the
  complete output. Kernel argument setup happens once before timing.
- GPU span is earliest kernel START to final kernel END, including gaps; it is
  not the sum of possibly overlapping kernel durations.
- Every kernel is event-profiled. Timeline interval intersections verify actual
  concurrency; kernel-sum time can exceed elapsed GPU span in the parallel case.
- 100 warm-up executions per schedule, then 1000 timed executions per schedule.
  Case order rotates and reverses. A second 1000-run pass reverses GPU order.
- QKV, probabilities, merged context, and final output are **all** checked
  against an independent full FP64 CPU implementation, before and after timing.
  Buffers are NaN-filled beforehand and padded-row/end guards are checked.
- At T=197, the schedules' final outputs matched numerically exactly (maximum
  absolute difference 0). Maximum errors versus FP64 were QKV 2.85544e-6,
  probabilities 1.89060e-8, context 1.42940e-7, output 3.43505e-7.
- Additional T=1, 33, and 257 checks passed on both GPUs. These exercise partial
  tiles, unaligned score rows, and softmax rows longer than 256. No claim that
  every possible sequence length has been exhaustively tested.
- Invalid run counts, sequence lengths, and unavailable GPUs are rejected.

## Results: complete attention latency

Primary pass, **median wall time in microseconds**, T=197:

| GPU | Fused QKV pipeline | 12 independent head queues | Heads on one queue | Fused speedup vs independent |
|---|---:|---:|---:|---:|
| RTX 4060 Ti | 257.652 | 634.751 | 894.898 | 2.464x |
| RTX 5090 | 114.321 | 396.633 | 704.526 | 3.469x |

Independent repeat:

| GPU | Fused | Independent heads | Serial heads | Fused speedup |
|---|---:|---:|---:|---:|
| RTX 4060 Ti | 257.742 | 635.376 | 895.548 | 2.465x |
| RTX 5090 | 113.721 | 398.164 | 706.112 | 3.501x |

Primary median GPU spans were 241.664 vs 618.496 us on 4060 Ti, and 106.256 vs
387.856 us on 5090 (fused vs independent heads). The per-head schedules really
were concurrent: median peak overlapping kernel intervals were 2 on 4060 Ti
and 3 on 5090. The fused and serial controls had no overlapping kernels.
The output-projection start was also checked against the latest context END
in saved traces, confirming the final join waits for all heads.

**Conclusion for this implementation and shape:** prefer the fused QKV +
batched-head pipeline. Independent queues improve over serial head launches,
but do not recover the cost of smaller GEMMs and 49 kernel launches versus 5.
This is not a universal claim about all head-pipelining implementations,
sequence lengths, vendor libraries, or FlashAttention.

Driver: NVIDIA 620.73.04. GPU clocks were not locked and GPUs were not
exclusively reserved. The 5090 repeat had a noticeably noisy fused p90
(252.093 us despite a 113.721 us median); use the distributions, not just one
execution, when reproducing results. Tests were serialized across GPUs.

## Saved artifacts

```sh
mkdir -p /tmp/attention-recheck
./attention_bench 1 1000 197 /tmp/attention-recheck
```

An artifact directory gets `summary.csv`, all measured `samples.csv`, and one
warm timed-run event timeline per schedule. Profiling queries and CSV writes
occur after the measured wall interval.

Original runs: `/tmp/opencl-attention-compare-QpMEox/gpu{0,1}-run{1,2}/`.
Other token counts have `gpuN-TN-check` folders in the same root. Temporary
artifacts may be cleaned up later; the results above are retained here.
Existing `opencl_gemm_test/` files were verified unchanged.

After these measurements, softmax's unnecessary global fences were removed and
its three steps were labeled for studying. Later, linear_bias, scores and
context were rewritten to match the study kernels' structures with outer().
Scores uses aligned float4 reads and scalar stores; context keeps vload4 for P
and uses aligned float4 accesses for V/Z. Pointer `restrict` qualifiers were
removed for study simplicity. CPU/guard checks pass on both GPUs for
T=1,2,3,4,15,16,17,31,32,33,63,64,65,197,257,1024, as do repeated exam-style
host calls.
The timing tables and source hashes below describe the original revision before
these cleanups/refactors; no new performance claim is made for these changes.
The later fixed-output context interface, benchmark-only context split, and
fixed T/D/QKV_DIM specialization are correctness-validated changes, not new
measurements for any timing table. All tables retain their earlier source versions.

Measured source SHA-256:

```text
d3c21100a7cf7f1f590f7381149d3b9b0851450fb987b72abea6166b71fd8dab  kernel.cl
a39beee9c870b42e17d28bc887982d6ed6054acd3ce0b5604ab0aa9c823d4814  attention_bench.c
```

## FlashAttention-style samples

These are **three separate educational samples**, not tuned/vendor FlashAttention
implementations. They fuse the attention core, not the projection GEMMs:

```text
linear_bias -> (one fused core below) -> linear_bias
                 replaces scores + softmax + context
```

| File / kernel entry | Query assignment | Key block | Local size | Explicit local storage |
|---|---|---:|---|---|
| `kernel_fa_naive.cl` / `attention_fa_naive` | 1/work-item | 1 | NULL | None |
| `kernel_fa.cl` / `attention_fa` | 1/group | 32 | 32 | Q + weights + scratch: 528 B |
| `kernel_fa_tiled.cl` / `attention_fa_tiled` | 8/group | 32 | 256 | Q/K/V + weights + scratch: 20,752 B |

**Memorization path: naive -> basic vectorized -> tiled.** The naive file uses
scalar dot products and a private 64-value output accumulator. It has no tiles,
barriers, local memory, float4 casts or required work-group size. Each work-item
independently computes one entire query/head output vector.

The basic parallel version adds shared Q, float4 accesses and 32-key reductions.
The tiled version adds cooperative Q/K/V loads, local-memory layout/padding,
per-query reductions and query-tail handling. Eight queries reuse each K/V tile.
Neither step is required to understand the online formula. None of these samples
uses subgroup extensions, FP16 or tensor cores, or guarantees a speedup.

For T=197, the naive version makes **197 single-key updates**; the vectorized
samples process **seven 32-key blocks**. Unlike the original softmax, their
work-group sizes do not need to cover all T keys at once. The tiled version's
256 threads mean **8 queries x 32 lanes**, not next-power-of-two(T).

All maintain an unnormalized output numerator O and denominator l (a naive
"block" is just one key):

```text
new_m   = max(old_m, max(block_scores))
alpha   = exp(old_m - new_m)
weights = exp(block_scores - new_m)
new_l   = alpha * old_l + sum(weights)
new_O   = alpha * old_O + weights * Vblock

final context = O / l
```

That rescaling is the main new difficulty. It avoids storing the global
[heads,T,T] attention matrix, but does NOT eliminate quadratic attention FLOPs.
FP32 summation order changes, so compare results with tolerance, not bitwise.
The tiled sample must keep invalid query lanes participating in all barriers.

### Host integration

The hosts still run conventional attention, not these FA samples. The exam
host builds `kernel.cl`; the benchmark also builds a separate runtime/reference
program. These FA files contain only the fused core, not the whole source.
Compile the selected file as an additional program in the **same OpenCL context**.
Do not concatenate it after the fixed study source: its runtime T parameters
would collide with the study's T macro.
Keep both linear projections, replace the three middle launches with one, and
omit the now-unneeded score/probability buffer in an FA-only host.

All three kernels have the same seven arguments:

```text
(T, qkv_stride, projection_width, output_stride, output_offset, QKV, Z)
```

For the full-head path use strides/width/offset `(2304,768,768,0)`. For one
packed head use `(192,64,768,head*64)` and launch with heads=1. The vectorized
samples need 16-byte-aligned QKV/Z and strides/offsets that are multiples of four.
The scalar naive sample only needs float alignment.

```c
// attention_fa_naive: one query/head per WORK-ITEM, not per group.
size_t global_naive = (size_t)HEADS * T;
// Pass NULL for local_work_size. Do not pad or multiply this global size.

// attention_fa: one query/head per group
size_t local = 32;
size_t global = (size_t)HEADS * T * local;

// attention_fa_tiled: eight queries/head per group
size_t local_tiled = 256;
size_t global_tiled = (size_t)HEADS * ((T + 7) / 8) * local_tiled;
```

Check the device/kernel work-group and local-memory limits before launching.

### Validation and measured example

The two vectorized samples passed full FP64 context/final-output checks and comparisons with
the then-current runtime three-kernel core on both GPUs at 19 token lengths, including
1, 7/8/9, 31/32/33, 197, 257 and 1024. Tests also covered packed per-head input,
nonzero output offset 320, untouched other-head columns, and end guards.
An independent growing-maximum stress case exercised large finite logits and
rescaling of all earlier blocks. No existing kernel/host/GEMM code was changed.

The scalar naive sample separately passed the same 19 token lengths on both
GPUs, including full FP64 context/output checks, baseline comparisons, per-head
offset/hole/end guards and the growing-maximum stress case. Its checks are in
`/tmp/attention-fa-naive-hmCE9q/`. This was correctness testing, not a performance
benchmark. The existing timing table below is unchanged and excludes the naive
sample.

**Attention CORE only**, median GPU event spans in microseconds, T=197:

| GPU / pass | Original 3 kernels | Readable FA | Tiled FA |
|---|---:|---:|---:|
| RTX 4060 Ti / 1 | 66.560 | 178.176 | 78.848 |
| RTX 4060 Ti / 2 | 61.440 | 162.816 | 72.704 |
| RTX 5090 / 1 | 29.376 | 68.672 | 23.872 |
| RTX 5090 / 2 | 25.984 | 62.848 | 23.584 |

100 warm-ups then 1,000 samples per case, rotating/reversing case order; second
pass reverses GPU order. Baseline spans include its three kernel executions and
their intervening GPU gaps. Transfers, compilation, allocation, projections,
host argument setup and CPU timing are excluded. No CPU wait between baseline
stages; all work is on one in-order profiling queue. Clocks were not locked.
These numbers are **not complete-MHA times** and are not comparable directly
with the full-pipeline tables above. Tiling helped this core on the 5090, but
not on the 4060 Ti; the readable sample is primarily for learning.

Temporary runner, all checks, two timing passes and raw event samples:
`/tmp/attention-fa-samples-2CyQPY/`. Reproduce from this directory with that
runner: `fa_test GPU TOKENS RUNS EXISTING_ARTIFACT_DIRECTORY`.

### Four-way benchmark at T=197

All four unmodified implementations were rerun together at D=768, 12 heads,
HD=64, with identical resident inputs, weights, projections and buffers. The
original/naive columns are refreshed from these same runs, not mixed with older
measurements. Labels: Naive=`kernel_fa_naive.cl`, Basic=`kernel_fa.cl`,
Tiled=`kernel_fa_tiled.cl`.

Each FA file was compiled as a separate additional program. Launch sizes follow
their source contracts: Naive global=2364/local=NULL; Basic global=75648/local=32;
Tiled global=76800/local=256. No work-group tuning or kernel changes were applied.

100 warm-ups then 1,000 runs per case. Eight cases (four cores + four full
pipelines) use rotated/reversed order. An independent second pass reverses GPU
order. Primary medians in microseconds:

**Attention core GPU event span:** original uses 3 kernels; each FA uses 1.

| GPU | `kernel.cl` | FA Naive | FA Basic | FA Tiled |
|---|---:|---:|---:|---:|
| RTX 4060 Ti | 73.728 | 178.176 | 162.816 | 72.704 |
| RTX 5090 | 28.320 | 277.824 | 63.328 | 23.584 |

**Complete GPU-resident attention, CPU enqueue-to-completion wall latency:**
includes both common projections (original 5 launches; each FA 3), not transfers/setup.

| GPU | `kernel.cl` | FA Naive | FA Basic | FA Tiled |
|---|---:|---:|---:|---:|
| RTX 4060 Ti | 254.997 | 362.134 | 345.904 | 255.293 |
| RTX 5090 | 107.051 | 358.834 | 143.762 | 102.851 |

The repeat confirmed the ordering: tiled FA reduced complete wall latency by
about 4% on 5090, but effectively tied the original on 4060 Ti (0.1-0.7% higher
wall latency across passes). Both scalar and basic/vectorized FA were slower
than the original. Fusion alone is not a guarantee of better performance.

GPU spans include inter-kernel gaps; wall includes enqueue/flush/final wait.
Allocation, compilation, packing, transfers, argument setup, profiling queries
and validation are excluded. No CPU waits between stages. Clocks were not locked
and GPUs were not exclusively reserved. These are sample implementations, not
comparisons of tuned peak performance or vendor FlashAttention libraries.

Full FP64 QKV/context/output checks, counterpart comparisons and padded guards
passed before/after timing. Maximum final-output differences versus original:
Naive 2.23517e-7; Basic/Tiled 1.63913e-7. All FA paths left the unused global
score/probability buffer NaN. Additional T=1 and 257 checks passed on both GPUs,
plus T=33 on 4060 Ti. Existing kernels/hosts/GEMM files were unchanged.

Self-contained runner, all four kernel snapshots, raw samples and complete
two-pass GPU-span/wall-time report: `/tmp/attention-four-way-iQRM3h/RESULTS.md`.

### Shared matmul source-refactor comparison

`kernel_merge.cl` shares the GEMM implementation, not the GPU launches: complete
attention still uses five launches. Both files were benchmarked unchanged as
standalone programs with identical buffers, data and launch geometry. This
comparison uses the fixed-output context interface, with T=197, D=768, 12 heads.

100 warm-ups + 1,000 alternating AB/BA measurements per variant, two independent
passes reversing GPU order. **Median complete GPU spans, microseconds:**

| GPU | Pass | `kernel.cl` | `kernel_merge.cl` | Merged change |
|---|---:|---:|---:|---:|
| RTX 4060 Ti | 1 | 240.640 | 243.712 | +1.28% |
| RTX 4060 Ti | 2 | 241.664 | 243.712 | +0.85% |
| RTX 5090 | 1 | 108.128 | 108.160 | +0.03% |
| RTX 5090 | 2 | 107.808 | 107.776 | -0.03% |

Complete wall latency was 256.738 -> 259.082 us on 4060 Ti and
115.901 -> 115.911 us on 5090 in the primary pass. **Conclusion: effectively
unchanged on 5090, with a small roughly 1% regression on 4060 Ti.** Clocks were
unlocked and GPUs not exclusively reserved. Transfers/setup were excluded.

The returned PTX has no matmul() calls or private-memory loads/stores, but the
two sources do not produce identical PTX. This is not final-SASS/register-spill
evidence. Full FP64, counterpart and guard checks passed at 16 sequence lengths
on both GPUs; QKV/P/Z/output matched the original exactly. Repeated exact-size
exam-host calls also passed with the merged source. Neither kernel was edited.

At measurement time, the benchmark loaded `kernel.cl` plus its legacy per-head
context; the temporary comparison runner compiled `kernel_merge.cl` separately. Full
method, per-stage timings, source hashes, raw samples and a final-tile pointer
advance portability caveat: `/tmp/attention-merge-compare-BwkwJx/RESULTS.md`.

### Is the separate alignA argument necessary?

Four temporary variants of `kernel_merge.cl` were compared at T=197. All retain
identical public kernel interfaces and the same five-launch attention pipeline:

- **Cast + flag:** current source, aligned float4 cast/full-K shortcut.
- **vload + flag:** use vload4 for full vectors, retain alignA's full-K shortcut.
- **vload, no flag:** remove alignA; always guard row/K bounds and scalar tails.
- **Reuse transB:** remove alignA but use transB in its A-loader tests, retaining
  the cast/full-K fast path. This works because all three current helper calls
  have alignA==transB (projection/scores: 1; context: 0).

Primary median **complete GPU spans, microseconds**, 100 warm-ups then 1,000
runs per variant, four-way rotated/reversed order:

| GPU | Cast + flag | vload + flag | vload, no flag | Reuse transB |
|---|---:|---:|---:|---:|
| RTX 4060 Ti | 243.712 | 258.048 | 258.048 | 243.712 |
| RTX 5090 | 107.872 | 108.160 | 110.032 | 107.936 |

A repeat reversing GPU order confirmed the result: always-vload without the
flag costs about 6% on 4060 Ti and 2-3.3% on 5090. Reusing transB produces
**byte-identical returned PTX** to the current source on both GPUs, with
indistinguishable performance. In the vload variants, the static PTX listing
uses scalar loads instead of A's vector load; these are not final-SASS counts.

**For these three GEMMs, alignA is redundant as a separate argument.** Reusing
transB keeps the faster casts without adding a parameter. This is not a general
alignment/transpose equivalence: retain separate flags for arbitrary combinations.
B/output casts still need their existing alignment, and P still needs tail guards.

All four variants passed full FP64/counterpart/guard checks at 16 lengths on
both GPUs; QKV/P/Z/output matched exactly. No project kernels/hosts were edited.
Resident data, no transfers/setup timed; clocks unlocked, GPUs not exclusive.
Runner, derived sources, complete two-pass timings, PTX and raw samples:
`/tmp/attention-alignA-compare-F4Kd9j/RESULTS.md`.
