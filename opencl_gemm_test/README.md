# Kernel 6 study and benchmarks

## Files

| File | Purpose |
|---|---|
| `scratch.cl` | Your practice kernel, preserved unchanged |
| `kernel_test.cl` | Your original kernel, preserved unchanged |
| `kernel6.cl` | Study kernel: runtime M/K/N, B stored as [K,N] |
| `kernel6_transposed_b.cl` | Same operation with B stored as [N,K], like ViT weights |
| `kernel6_fixed.cl` | Fixed-K/N baseline needed by the benchmark |
| `kernel6_host.c` | Minimal host code with a small demo main |
| `kernel6_bench.c` | Latest fixed/runtime and B-layout comparisons |
| `build_kernel6_host.sh` | Build the minimal host demo |
| `build_kernel6_bench.sh` | Build the benchmark |

## Operation and arguments

The two runtime study kernels use argument order:

```c
ffn(M, K, N, A, B, bias, C)
```

- `kernel6.cl`: C[M,N] = GELU(A[M,K] * B[K,N] + bias[N]).
- `kernel6_transposed_b.cl`: C[M,N] = GELU(A[M,K] * transpose(B[N,K]) + bias[N]).

A and C keep the same layout in both. Bias is added by output column. The
transposed-B version accepts [output,input] weights directly and transposes
only the loaded local-memory tile, not the whole matrix on the host.

Requirements: positive M/K/N, K divisible by 16, N divisible by 64, and aligned
float4 buffers. Partial M tiles are supported; K/N tails are not. Tile sizes
remain compile-time constants and the local size is (128,1).

## Minimal host

Run from this directory so the kernel source can be found:

```sh
./build_kernel6_host.sh
./kernel6_run
```

Host function: `run_kernel6(A, B, bias, C, M, K, N)`.
The demo uses M=100, K=768, N=3072 and checks every output. Numbered steps follow
`OpenCL_03_Rotation/rotation.c`; steps 4 onward are the kernel-specific work.
To use [N,K] weights, change the source filename in `get_source_code` to
`kernel6_transposed_b.cl` and supply B in that layout. No argument changes are
needed. Host tile constants must match the selected kernel.

## Benchmark

```sh
./build_kernel6_bench.sh
./kernel6_bench 1 100 1000             # fixed K/N versus runtime K/N
./kernel6_bench --b-layout 1 100 1000  # B[K,N] versus B[N,K]
./kernel6_bench --b-layout 0 512 1000
```

CLI: `./kernel6_bench [--b-layout] [GPU index] [M] [runs] [K] [N] [artifact directory]`.
Defaults: GPU=0, M=512, runs=1000, K=768, N=3072. An optional artifact directory
must already exist. On the tested machine GPU 0 is RTX 5090, GPU 1 RTX 4060 Ti.

Both comparisons validate every output against the counterpart, check 66 CPU
reference samples and padded-row guards, warm up each kernel 100 times, and
alternate AB/BA launch order. Timing is GPU event START-to-END only, excluding
builds, transfers, argument setup, and host weight-layout preparation. Returned
NVIDIA program binaries are PTX on the tested driver, not final SASS.

## Recent results

At K=768, N=3072, two 1,000-launch runs found runtime K/N within 2% of fixed K/N
at M=512; at M=100 it was approximately 1% faster on the 4060 Ti and 5% faster
on the 5090. These are measured cases, not a guarantee for every shape.

B-layout comparison, medians in microseconds (1,000 launches each):

| GPU | M | B[K,N] | B[N,K] |
|---|---:|---:|---:|
| RTX 4060 Ti | 100 | 82.944 | 97.280 |
| RTX 4060 Ti | 512 | 265.216 | 318.464 |
| RTX 5090 | 100 | 37.824 | 43.936 |
| RTX 5090 | 512 | 68.576 | 78.816 |

The simple direct-[N,K] implementation was about 15–20% slower in these
kernel-only tests. All outputs matched numerically, including additional
(M,K,N)=(1,16,64), (33,32,128), and (100,3072,768) tests on both GPUs. Driver:
620.73.04; clocks were not locked and GPUs were not exclusively reserved.
These kernels include GELU even at the 3072-to-768 shape; this is not a complete
FFN-layer benchmark. Older experiments/reports and built executables were
removed; the build scripts recreate the current executables when needed.

### Register arrays vs `outer4()`

Benchmarked `kernel6_transposed_b.cl` unchanged against direct `float4` indexing,
an inline `outer4()` helper, and the helper with attention-style unroll pragmas.
All retain the same loaders, tiles, bias and GELU. Two passes of 1,000 launches
per variant, 100 warm-ups, rotating/reversing launch order; device-event timings.

Primary medians in microseconds, K=768, N=3072:

| GPU | M | Original regM/regN | Inline float4 | outer4 |
|---|---:|---:|---:|---:|
| RTX 4060 Ti | 197 | 141.312 | 142.336 | 142.336 |
| RTX 4060 Ti | 512 | 315.392 | 315.392 | 315.392 |
| RTX 5090 | 197 | 40.576 | 40.576 | 40.576 |
| RTX 5090 | 512 | 79.424 | 79.520 | 79.520 |

Also tested M=100 at these K/N, plus (197,768,2304) and (197,768,768).
**No meaningful speed difference:** all variant medians were within 0.725% of
the original across both passes and all five shapes. The three vector-indexed
versions produced identical PTX per GPU; the original had the same instruction
counts but different virtual-register arrangement/load ordering. No PTX function
calls or private-memory load/store instructions occurred. This is not SASS evidence.

All counterpart outputs matched exactly before/after timing; 66 FP64 CPU samples
per variant/case and padded/extra-tile guards passed. Additional (1,16,64),
(33,32,128), (33,3072,768) checks passed on both GPUs. Choose the style easiest
to memorize; no kernel changes are needed for speed. These timings still include
GELU, even at attention-sized shapes, and are not full attention measurements.

Temporary sources, runner, raw samples, PTX and complete two-pass report:
`/tmp/kernel6-outer4-lQP6IO/RESULTS.md` (same directory contains all dependencies).
