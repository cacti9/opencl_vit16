// Hold these tile dimensions fixed through Stages 1-3.
#define S_BM 16
#define S_BN 32
#define S_BK 16
#if VIT_STAGE == 1
#define S_TM 1
#define S_TN 1
#else
#define S_TM 4
#define S_TN 4
#endif
#define S_THREADS ((S_BM * S_BN) / (S_TM * S_TN))

inline void stage_matmul(int K, __global const float *A, int sa, int validM,
                         __global const float *B, int sb, int validN, int transB,
                         __local float *As, __local float *Bs, __private float *r) {
  const int tid = get_local_id(0);
  const int threadRow = tid / (S_BN / S_TN), threadCol = tid % (S_BN / S_TN);
  for (int bk = 0; bk < K; bk += S_BK) {
    for (int i = tid; i < S_BM * S_BK; i += S_THREADS) {
      const int row = i / S_BK, k = i % S_BK;
      As[k * S_BM + row] = row < validM && bk + k < K ? A[row * sa + bk + k] : 0.0f;
    }
    for (int i = tid; i < S_BK * S_BN; i += S_THREADS) {
      const int k = transB ? i % S_BK : i / S_BN;
      const int col = transB ? i / S_BK : i % S_BN;
      Bs[k * S_BN + col] = col < validN && bk + k < K
          ? (transB ? B[col * sb + bk + k] : B[(bk + k) * sb + col]) : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
#if VIT_STAGE == 1
    for (int k = 0; k < S_BK; ++k)
      r[0] = fma(As[k * S_BM + threadRow], Bs[k * S_BN + threadCol], r[0]);
#else
    for (int k = 0; k < S_BK; ++k) {
      float a[S_TM], b[S_TN];
      for (int m = 0; m < S_TM; ++m) a[m] = As[k * S_BM + threadRow * S_TM + m];
      for (int n = 0; n < S_TN; ++n) b[n] = Bs[k * S_BN + threadCol * S_TN + n];
      for (int m = 0; m < S_TM; ++m)
        for (int n = 0; n < S_TN; ++n)
          r[m * S_TN + n] = fma(a[m], b[n], r[m * S_TN + n]);
    }
#endif
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

inline int tile_row(void) { return get_group_id(0) * S_BM; }
inline int tile_col(void) { return get_group_id(1) * S_BN; }
inline int thread_row(void) { return get_local_id(0) / (S_BN / S_TN) * S_TM; }
inline int thread_col(void) { return get_local_id(0) % (S_BN / S_TN) * S_TN; }

inline void tiled_linear(int M, int K, int N, __global const float *A,
                         __global const float *B, __global const float *bias,
                         __global float *C, __local float *As, __local float *Bs, int gelu) {
  const int cRow = tile_row(), cCol = tile_col();
  float r[S_TM * S_TN] = {0.0f};
  stage_matmul(K, A + cRow * K, K, M - cRow,
               B + cCol * K, K, N - cCol, 1, As, Bs, r);
  for (int m = 0; m < S_TM; ++m) {
    const int row = cRow + thread_row() + m;
    for (int n = 0; n < S_TN; ++n) {
      const int col = cCol + thread_col() + n;
      if (row < M && col < N) {
        const float x = r[m * S_TN + n] + bias[col];
        C[row * N + col] = gelu ? 0.5f * x * (1.0f + erf(x * 0.70710678118f)) : x;
      }
    }
  }
}

__kernel void stage_linear_bias(int M, int K, int N, __global const float *A,
                                __global const float *B, __global const float *bias,
                                __global float *C) {
  __local float As[S_BK * S_BM], Bs[S_BK * S_BN];
  tiled_linear(M, K, N, A, B, bias, C, As, Bs, 0);
}

__kernel void stage_linear_gelu(int M, int K, int N, __global const float *A,
                                __global const float *B, __global const float *bias,
                                __global float *C) {
  __local float As[S_BK * S_BM], Bs[S_BK * S_BN];
  tiled_linear(M, K, N, A, B, bias, C, As, Bs, 1);
}

__kernel void stage_scores(__global const float *QKV, __global float *S) {
  const int cRow = tile_row(), cCol = tile_col(), head = get_group_id(2);
  __local float As[S_BK * S_BM], Bs[S_BK * S_BN];
  float r[S_TM * S_TN] = {0.0f};
  stage_matmul(HD, QKV + cRow * QKV_DIM + head * HD, QKV_DIM, T - cRow,
               QKV + cCol * QKV_DIM + D + head * HD, QKV_DIM, T - cCol, 1, As, Bs, r);
  for (int m = 0; m < S_TM; ++m)
    for (int n = 0; n < S_TN; ++n) {
      const int row = cRow + thread_row() + m, col = cCol + thread_col() + n;
      if (row < T && col < T) S[(head * T + row) * T + col] = r[m * S_TN + n] * 0.125f;
    }
}

__kernel void stage_context(__global const float *QKV, __global const float *P,
                             __global float *Z) {
  const int cRow = tile_row(), cCol = tile_col(), head = get_group_id(2);
  __local float As[S_BK * S_BM], Bs[S_BK * S_BN];
  float r[S_TM * S_TN] = {0.0f};
  stage_matmul(T, P + (head * T + cRow) * T, T, T - cRow,
               QKV + 2 * D + head * HD + cCol, QKV_DIM, HD - cCol, 0, As, Bs, r);
  for (int m = 0; m < S_TM; ++m) {
    const int row = cRow + thread_row() + m;
    if (row < T)
      for (int n = 0; n < S_TN; ++n)
        Z[row * D + head * HD + cCol + thread_col() + n] = r[m * S_TN + n];
  }
}
