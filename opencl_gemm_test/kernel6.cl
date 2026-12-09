// Kernel 6: C[M,N] = GELU(A[M,K] * B[K,N] + bias[N]).
// M, K, N are runtime arguments; tile sizes remain compile-time constants.
// Fixed 4x4 register tiles; local size must match (NUM_THREADS, 1).
// float4 accesses require 16-byte-aligned buffers; K/N tails are not supported.
// Require M > 0, K > 0 divisible by BK, and N > 0 divisible by BN.
#define BM 32
#define BN 64
#define BK 16
#define TM 4
#define TN 4
#define NUM_THREADS ((BM * BN) / (TM * TN))

inline float4 gelu4(float4 x) {
  return 0.5f * x * (1.0f + erf(x * 0.70710678118f));
}

__kernel void ffn(const int M,
                  const int K,
                  const int N,
                  __global const float *restrict A,
                  __global const float *restrict B,
                  __global const float *restrict bias,
                  __global float *restrict C) {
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

  // Loading indices count float4 vectors, not individual floats.
  // NUM_THREADS must be divisible by BK/4 and BN/4 for these row strides.
  const int innerRowA = threadId / (BK / 4);
  const int innerColA = threadId % (BK / 4);
  const int strideA = NUM_THREADS / (BK / 4);
  const int innerRowB = threadId / (BN / 4);
  const int innerColB = threadId % (BN / 4);
  const int strideB = NUM_THREADS / (BN / 4);

  A += cRow * BM * K;
  B += cCol * BN;
  C += cRow * BM * N + cCol * BN;
  bias += cCol * BN;

  float threadResults[TM * TN] = {0.0f};
  float regM[TM];
  float regN[TN];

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

    // Global -> local B: cooperate over rows with float4 loads/stores.
    for (int loadOffset = 0; loadOffset < BK; loadOffset += strideB) {
      const int row = innerRowB + loadOffset;
      if (BK % strideB != 0 && row >= BK) continue;
      Bs4[row * (BN / 4) + innerColB] =
          ((__global const float4 *)B)[row * (N / 4) + innerColB];
    }

    barrier(CLK_LOCAL_MEM_FENCE);
    A += BK;
    B += BK * N;

    // Local -> registers, then accumulate the 4-by-4 outer product.
    for (int dotIdx = 0; dotIdx < BK; ++dotIdx) {
      const float4 a = As4[dotIdx * (BM / 4) + threadRow];
      const float4 b = Bs4[dotIdx * (BN / 4) + threadCol];
      regM[0] = a.x; regM[1] = a.y;
      regM[2] = a.z; regM[3] = a.w;
      regN[0] = b.x; regN[1] = b.y;
      regN[2] = b.z; regN[3] = b.w;

      for (int resIdxM = 0; resIdxM < TM; ++resIdxM) {
        for (int resIdxN = 0; resIdxN < TN; ++resIdxN) {
          const int idx = resIdxM * TN + resIdxN;
          threadResults[idx] =
              fma(regM[resIdxM], regN[resIdxN], threadResults[idx]);
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  // Registers -> global: add bias, apply GELU, store four columns at once.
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
          gelu4(values + biasValues);
    }
  }
}
