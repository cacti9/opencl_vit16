// Benchmark-only runtime snapshot, before fixing T/D/QKV_DIM in the study APIs.
// Build separately from kernel.cl; combine with kernel_context_bench.cl.
// Preserves variable-length and packed-head experiments, not needed for the exam host.
#define BM 32
#define BN 64
#define BK 16
#define TM 4
#define TN 4
#define NUM_THREADS ((BM * BN) / (TM * TN))
// NOTE: Attention-only head width; the GEMM tile constants above are unchanged.
#define HD 64
// NOTE: Fixed merged-output width for ViT-B/16, not one head's N=64.
#define D 768
// NOTE: Separate softmax work-group size, not NUM_THREADS used for GEMM.
#define SOFTMAX_THREADS 256

// NOTE: Shared outer() replaces regM/regN copies and inline FMA loops in both studies.
inline void outer(float4 a, float4 b, __private float *threadResults) {
  for (int resIdxM = 0; resIdxM < TM; ++resIdxM) {
    for (int resIdxN = 0; resIdxN < TN; ++resIdxN) {
      const int idx = resIdxM * TN + resIdxN;
      threadResults[idx] =
          fma(a[resIdxM], b[resIdxN], threadResults[idx]);
    }
  }
}

// NOTE: Baseline: kernel6_transposed_b.cl; ffn is renamed linear_bias, with no GELU.
// C[M,N] = A[M,K] * transpose(B[N,K]) + bias[N].
// Fixed 4x4 register tiles; local size must match (NUM_THREADS, 1).
// Require K%16=0, N%64=0 and aligned float4 buffers; M may have a tail.
__kernel void linear_bias(const int M,
                          const int K,
                          const int N,
                          __global const float *A,
                          __global const float *B,
                          __global const float *bias,
                          __global float *C) {
  // Work-group tile and this thread's 4-by-4 output tile.
  const int cRow = get_group_id(0);
  const int cCol = get_group_id(1);
  const int threadId = get_local_id(0);
  const int threadRow = threadId / (BN / TN);
  const int threadCol = threadId % (BN / TN);

  // A is transposed in local memory: As[k * BM + row].
  __local float4 As4[BK * (BM / 4)];
  __local float4 Bs4[BK * (BN / 4)];
  __local float *As = (__local float *)As4;
  __local float *Bs = (__local float *)Bs4;

  // Both inputs load float4 vectors along K; transpose B into Bs[k * BN + n].
  // NUM_THREADS must be divisible by BK/4 for these row strides.
  const int innerRowA = threadId / (BK / 4);
  const int innerColA = threadId % (BK / 4);
  const int strideA = NUM_THREADS / (BK / 4);
  const int innerRowB = threadId / (BK / 4);
  const int innerColB = threadId % (BK / 4);
  const int strideB = NUM_THREADS / (BK / 4);

  A += cRow * BM * K;
  B += cCol * BN * K;
  C += cRow * BM * N + cCol * BN;
  bias += cCol * BN;

  float threadResults[TM * TN] = {0.0f};

  for (int bkIdx = 0; bkIdx < K; bkIdx += BK) {
    // Global -> local A: cooperate over rows, transposing each loaded vector.
    for (int loadOffset = 0; loadOffset < BM; loadOffset += strideA) {
      const int row = innerRowA + loadOffset;
      // Only a partial loading stripe needs a row check.
      if (BM % strideA != 0 && row >= BM) continue;
      float4 value = (float4)(0.0f);
      if (cRow * BM + row < M) {
        value = ((__global const float4 *)A)[row * (K / 4) + innerColA];
      }
      const int k = innerColA * 4;
      As[(k + 0) * BM + row] = value.x;
      As[(k + 1) * BM + row] = value.y;
      As[(k + 2) * BM + row] = value.z;
      As[(k + 3) * BM + row] = value.w;
    }

    // Global B[n,k] -> local Bs[k,n]: transpose each loaded K-vector.
    for (int loadOffset = 0; loadOffset < BN; loadOffset += strideB) {
      const int row = innerRowB + loadOffset;
      if (BN % strideB != 0 && row >= BN) continue;
      const float4 value =
          ((__global const float4 *)B)[row * (K / 4) + innerColB];
      const int k = innerColB * 4;
      Bs[(k + 0) * BN + row] = value.x;
      Bs[(k + 1) * BN + row] = value.y;
      Bs[(k + 2) * BN + row] = value.z;
      Bs[(k + 3) * BN + row] = value.w;
    }

    barrier(CLK_LOCAL_MEM_FENCE);
    A += BK;
    B += BK;

    // NOTE: outer() replaces the study's regM/regN copies and inline FMA loops.
    for (int dotIdx = 0; dotIdx < BK; ++dotIdx) {
      const float4 a = As4[dotIdx * (BM / 4) + threadRow];
      const float4 b = Bs4[dotIdx * (BN / 4) + threadCol];
      outer(a, b, threadResults);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  // NOTE: Keep the study's bias addition, but omit gelu4() from the final store.
  const float4 biasValues = ((__global const float4 *)bias)[threadCol];
  for (int resIdxM = 0; resIdxM < TM; ++resIdxM) {
    const int row = threadRow * TM + resIdxM;
    if (cRow * BM + row < M) {
      const int idx = resIdxM * TN;
      const float4 values = (float4)(threadResults[idx],
                                     threadResults[idx + 1],
                                     threadResults[idx + 2],
                                     threadResults[idx + 3]);
      ((__global float4 *)C)[row * (N / 4) + threadCol] =
          values + biasValues;
    }
  }
}

// NOTE: Baseline: kernel6_transposed_b.cl; logical output dimensions are M=N=T.
// NOTE: Q/K are views of one QKV buffer; there are no separate A/B/bias arguments.
// QKV[token, role, feature]. Fused: stride=2304,width=768,12 heads.
// Per-head: stride=192,width=64,1 head. S is [heads,T,T], unpadded.
// NOTE: QKV base must be 16-byte aligned; qkv_stride/projection_width need multiples of 4.
__kernel void scores(const int T, const int qkv_stride, const int projection_width,
                     __global const float *QKV,
                     __global float *S) {
  // Per-head GEMM: A=Qhead[T,HD], B=Khead[T,HD], S=A*transpose(B)/8.
  const int cRow = get_group_id(0);
  const int cCol = get_group_id(1);
  // NOTE: Extra work-group dimension selects the head; study GEMMs are 2D.
  const int head = get_group_id(2);
  const int threadId = get_local_id(0);
  const int threadRow = threadId / (BN / TN);
  const int threadCol = threadId % (BN / TN);

  __local float4 As4[BK * (BM / 4)];
  __local float4 Bs4[BK * (BN / 4)];
  __local float *As = (__local float *)As4;
  __local float *Bs = (__local float *)Bs4;

  const int innerRowA = threadId / (BK / 4);
  const int innerColA = threadId % (BK / 4);
  const int strideA = NUM_THREADS / (BK / 4);
  const int innerRowB = threadId / (BK / 4);
  const int innerColB = threadId % (BK / 4);
  const int strideB = NUM_THREADS / (BK / 4);

  // NOTE: Q starts at role 0, K at role 1 (+projection_width), then head*HD.
  // NOTE: Both input row strides are qkv_stride, not the study GEMM's reduction K.
  __global const float *A = QKV + cRow * BM * qkv_stride + head * HD;
  __global const float *B = QKV + cCol * BN * qkv_stride + projection_width + head * HD;
  // NOTE: Select this head's score tile; output row stride is T, not embedding D.
  // S[head, token, token]
  S += (head * T + cRow * BM) * T + cCol * BN;

  float threadResults[TM * TN] = {0.0f};

  // NOTE: Reduction K is HD=64 here, not the full embedding width or token count.
  for (int bkIdx = 0; bkIdx < HD; bkIdx += BK) {
    // Global Q -> local As[k,row]. Zero-fill query rows beyond T.
    for (int loadOffset = 0; loadOffset < BM; loadOffset += strideA) {
      const int row = innerRowA + loadOffset;
      if (BM % strideA != 0 && row >= BM) continue;
      float4 value = (float4)(0.0f);
      if (cRow * BM + row < T) {
        // NOTE: Packed-QKV row stride replaces K in the study kernel's A load.
        value = ((__global const float4 *)A)[row * (qkv_stride / 4) + innerColA];
      }
      const int k = innerColA * 4;
      As[(k + 0) * BM + row] = value.x;
      As[(k + 1) * BM + row] = value.y;
      As[(k + 2) * BM + row] = value.z;
      As[(k + 3) * BM + row] = value.w;
    }

    // NOTE: Unlike the transposed-B study, N=T may have a tail: zero-fill key rows.
    for (int loadOffset = 0; loadOffset < BN; loadOffset += strideB) {
      const int row = innerRowB + loadOffset;
      if (BN % strideB != 0 && row >= BN) continue;
      float4 value = (float4)(0.0f);
      if (cCol * BN + row < T) {
        value = ((__global const float4 *)B)[row * (qkv_stride / 4) + innerColB];
      }
      const int k = innerColB * 4;
      Bs[(k + 0) * BN + row] = value.x;
      Bs[(k + 1) * BN + row] = value.y;
      Bs[(k + 2) * BN + row] = value.z;
      Bs[(k + 3) * BN + row] = value.w;
    }

    barrier(CLK_LOCAL_MEM_FENCE);
    A += BK;
    B += BK;

    // NOTE: Shared outer() replaces regM/regN copies and inline FMA loops.
    for (int dotIdx = 0; dotIdx < BK; ++dotIdx) {
      const float4 a = As4[dotIdx * (BM / 4) + threadRow];
      const float4 b = Bs4[dotIdx * (BN / 4) + threadCol];
      outer(a, b, threadResults);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  // NOTE: Scalar stores replace float4 stores: T=197 is an unaligned row stride.
  // NOTE: Guard both query/key tails; multiply by 1/sqrt(HD)=1/8, without bias/GELU.
  for (int resIdxM = 0; resIdxM < TM; ++resIdxM) {
    const int row = threadRow * TM + resIdxM;
    if (cRow * BM + row < T) {
      for (int resIdxN = 0; resIdxN < TN; ++resIdxN) {
        const int col = threadCol * TN + resIdxN;
        if (cCol * BN + col < T) {
          const int idx = resIdxM * TN + resIdxN;
          S[row * T + col] = threadResults[idx] * 0.125f;
        }
      }
    }
  }
}

// NOTE: Entirely new attention stage; neither study GEMM contains a softmax.
// One work-group per (head,query) row. Normalize keys, not heads/features.
// Lane-stride loops also support T > 256. Inactive lanes contribute -inf/0.
__kernel void softmax_rows(const int T, __global float *S) {
    int lane = get_local_id(0), row = get_group_id(0);
    __local float scratch[SOFTMAX_THREADS];

    // 1. Find the row maximum: local maximum, then work-group reduction.
    float maximum = -INFINITY;
    for (int col = lane; col < T; col += SOFTMAX_THREADS)
        maximum = fmax(maximum, S[row*T+col]);
    scratch[lane] = maximum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = SOFTMAX_THREADS / 2; stride; stride /= 2) {
        if (lane < stride) scratch[lane] = fmax(scratch[lane], scratch[lane+stride]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    maximum = scratch[0];
    // Everyone must read the maximum before scratch is reused for sums.
    barrier(CLK_LOCAL_MEM_FENCE);

    // 2. Compute exp(x - maximum), then reduce their sum.
    // Each lane owns its S columns, so no global-memory fence is needed.
    float sum = 0.0f;
    for (int col = lane; col < T; col += SOFTMAX_THREADS) {
        float v = exp(S[row*T+col] - maximum);
        S[row*T+col] = v;
        sum += v;
    }
    scratch[lane] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = SOFTMAX_THREADS / 2; stride; stride /= 2) {
        if (lane < stride) scratch[lane] += scratch[lane+stride];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    // 3. Normalize: each lane rereads only the exponentials it wrote.
    sum = scratch[0];
    for (int col = lane; col < T; col += SOFTMAX_THREADS) S[row*T+col] /= sum;
}

// P[heads,T,T] * V[heads,T,64]. Write directly to merged Z[T,768].
// NOTE: Output row stride is fixed to D=768, with no extra output offset.
// NOTE: Baseline: kernel6.cl (normal B), with M=T, N=HD=BN=64, reduction K=T.
// NOTE: QKV/Z bases need 16-byte alignment; qkv_stride/projection_width need multiples of 4.
// NOTE: P only needs float alignment; its T=197 row stride cannot use float4 casts.
__kernel void context(const int T, const int qkv_stride, const int projection_width,
                      __global const float *QKV,
                      __global const float *P,
                      __global float *Z) {
  const int cRow = get_group_id(0);
  // NOTE: One column tile per head because HD=BN=64, so cCol is always 0.
  const int cCol = get_group_id(1);
  // NOTE: Extra work-group dimension selects the head, unlike the 2D study GEMM.
  const int head = get_group_id(2);
  const int threadId = get_local_id(0);
  const int threadRow = threadId / (BN / TN);
  const int threadCol = threadId % (BN / TN);

  __local float4 As4[BK * (BM / 4)];
  __local float4 Bs4[BK * (BN / 4)];
  __local float *As = (__local float *)As4;

  const int innerRowA = threadId / (BK / 4);
  const int innerColA = threadId % (BK / 4);
  const int strideA = NUM_THREADS / (BK / 4);
  // V is normal B[k,n], not transposed B[n,k] as in scores().
  const int innerRowB = threadId / (BN / 4);
  const int innerColB = threadId % (BN / 4);
  const int strideB = NUM_THREADS / (BN / 4);

  // NOTE: A/B/C are head/tile views inside P, packed QKV and merged Z buffers.
  // NOTE: Row strides are T/qkv_stride/D, not the study's K/N/N.
  // NOTE: Select V at QKV role 2; C's head*HD offset directly concatenates heads.
  __global const float *A = P + (head * T + cRow * BM) * T;
  __global const float *B = QKV + 2 * projection_width + head * HD + cCol * BN;
  __global float *C = Z + cRow * BM * D + head * HD + cCol * BN;

  float threadResults[TM * TN] = {0.0f};

  // NOTE: Reduction K=T (e.g. 197) need not be divisible by BK, unlike the study kernel.
  for (int bkIdx = 0; bkIdx < T; bkIdx += BK) {
    // NOTE: Use vload4 for unaligned P rows; read only 1..3 scalars for a partial vector.
    // NOTE: Guard both the query row and reduction tail, leaving invalid values zero.
    for (int loadOffset = 0; loadOffset < BM; loadOffset += strideA) {
      const int row = innerRowA + loadOffset;
      if (BM % strideA != 0 && row >= BM) continue;
      const int k = innerColA * 4;
      float4 value = (float4)(0.0f);
      if (cRow * BM + row < T && bkIdx + k < T) {
        __global const float *source = A + row * T + k;
        if (bkIdx + k + 3 < T) {
          value = vload4(0, source);
        } else {
          value.x = source[0];
          if (bkIdx + k + 1 < T) value.y = source[1];
          if (bkIdx + k + 2 < T) value.z = source[2];
        }
      }
      As[(k + 0) * BM + row] = value.x;
      As[(k + 1) * BM + row] = value.y;
      As[(k + 2) * BM + row] = value.z;
      As[(k + 3) * BM + row] = value.w;
    }

    // NOTE: V's row stride is qkv_stride, not N; zero-fill the final key-row tail.
    for (int loadOffset = 0; loadOffset < BK; loadOffset += strideB) {
      const int row = innerRowB + loadOffset;
      if (BK % strideB != 0 && row >= BK) continue;
      float4 value = (float4)(0.0f);
      if (bkIdx + row < T) {
        value = ((__global const float4 *)B)[row * (qkv_stride / 4) + innerColB];
      }
      Bs4[row * (BN / 4) + innerColB] = value;
    }

    barrier(CLK_LOCAL_MEM_FENCE);
    // NOTE: Unlike unconditional study advances, only advance to an existing tile.
    // NOTE: B advances by BK*qkv_stride, not BK*N: V is embedded inside QKV.
    if (bkIdx + BK < T) {
      A += BK;
      B += BK * qkv_stride;
    }

    // NOTE: Shared outer() replaces regM/regN copies and inline FMA loops.
    for (int dotIdx = 0; dotIdx < BK; ++dotIdx) {
      const float4 a = As4[dotIdx * (BM / 4) + threadRow];
      const float4 b = Bs4[dotIdx * (BN / 4) + threadCol];
      outer(a, b, threadResults);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  // NOTE: Store this head directly into merged Z; omit both bias and GELU.
  for (int resIdxM = 0; resIdxM < TM; ++resIdxM) {
    const int row = threadRow * TM + resIdxM;
    if (cRow * BM + row < T) {
      const int idx = resIdxM * TN;
      const float4 values = (float4)(threadResults[idx],
                                     threadResults[idx + 1],
                                     threadResults[idx + 2],
                                     threadResults[idx + 3]);
      // NOTE: Merged-output row stride is fixed D=768, not this head's N=64.
      ((__global float4 *)C)[row * (D / 4) + threadCol] = values;
    }
  }
}
