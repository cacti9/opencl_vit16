
#define BM 32
#define BN 64
#define BK 16

#define TM 4
#define TN 4

#define NUM_THREADS ((BM * BN) / (TM * TN))

#define K 768
#define N 3072

inline float gelu(float x) {
  return 0.5f * x * (1.0f + erf(x * 0.70710678118f));
}

__kernel void ffn(const int M, __global const float *restrict A,
                  __global const float *restrict B,
                  __global const float *restrict bias,
                  __global float *restrict C) {
  const int cRow = get_group_id(0);
  const int cCol = get_group_id(1);

  const int threadId = get_local_id(0);

  const int threadCol = threadId % (BN / TN);
  const int threadRow = threadId / (BN / TN);

  // Local memory
  __local float As[BM * BK];
  __local float Bs[BK * BN];

  // Cooperative loading indices
  const int innerRowA = threadId / BK;
  const int innerColA = threadId % BK;
  const int strideA = NUM_THREADS / BK;

  const int innerRowB = threadId / BN;
  const int innerColB = threadId % BN;
  const int strideB = NUM_THREADS / BN;

  // Advance pointers to block tile
  A += cRow * BM * K;
  B += cCol * BN;
  C += cRow * BM * N + cCol * BN;
  bias += cCol * BN;

  // Register memory
  float threadResults[TM * TN] = {0.0f};
  float regM[TM];
  float regN[TN];

  for (int bkIdx = 0; bkIdx < K; bkIdx += BK) {

    // Global -> local: A
    for (int loadOffset = 0; loadOffset < BM; loadOffset += strideA) {
      int row = innerRowA + loadOffset;
      As[row * BK + innerColA] =
          (cRow * BM + row < M) ? A[row * K + innerColA] : 0.0f;
    }

    // Global -> local: B
    for (int loadOffset = 0; loadOffset < BK; loadOffset += strideB) {
      int row = innerRowB + loadOffset;
      Bs[row * BN + innerColB] = B[row * N + innerColB];
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    // Advance to next K tile
    A += BK;
    B += BK * N;

    // Compute thread tile
    for (int dotIdx = 0; dotIdx < BK; ++dotIdx) {
      // Local -> register: A
      for (int i = 0; i < TM; ++i) {
        regM[i] = As[(threadRow * TM + i) * BK + dotIdx];
      }

      // Local -> register: B
      for (int i = 0; i < TN; ++i) {
        regN[i] = Bs[dotIdx * BN + threadCol * TN + i];
      }

      // Outer product
      for (int resIdxM = 0; resIdxM < TM; ++resIdxM) {
        for (int resIdxN = 0; resIdxN < TN; ++resIdxN) {
          int idx = resIdxM * TN + resIdxN;
          threadResults[idx] =
              fma(regM[resIdxM], regN[resIdxN], threadResults[idx]);
        }
      }
    }

    barrier(CLK_LOCAL_MEM_FENCE);
  }

// Register -> global
// Fused bias + GELU
  for (int resIdxM = 0; resIdxM < TM; ++resIdxM) {
    int row = threadRow * TM + resIdxM;
    if (cRow * BM + row < M) {
      for (int resIdxN = 0; resIdxN < TN; ++resIdxN) {
        int col = threadCol * TN + resIdxN;
        C[row * N + col] =
            gelu(threadResults[resIdxM * TN + resIdxN] + bias[col]);
      }
    }
  }
}
