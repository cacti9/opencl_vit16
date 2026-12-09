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

#if VIT_STAGE >= 3
#define TILE_BUFFERS                                                           \
  __local float4 As4[S_BK * (S_BM / 4)], Bs4[S_BK * (S_BN / 4)];                \
  __local float *As = (__local float *)As4, *Bs = (__local float *)Bs4
#else
#define TILE_BUFFERS __local float As[S_BK * S_BM], Bs[S_BK * S_BN]
#endif

inline void stage_matmul(int K, __global const float *A, int sa, int validM,
                         __global const float *B, int sb, int validN, int transB,
                         __local float *As, __local float *Bs, __private float *r) {
  const int tid = get_local_id(0);
  const int threadRow = tid / (S_BN / S_TN), threadCol = tid % (S_BN / S_TN);
  for (int bk = 0; bk < K; bk += S_BK) {
#if VIT_STAGE >= 3
    for (int i = tid; i < S_BM * (S_BK / 4); i += S_THREADS) {
      const int row = i / (S_BK / 4), k = i % (S_BK / 4) * 4;
      float4 v = (float4)(0.0f);
      // At these call sites, transposed B means aligned A and a full BK tile.
      if (row < validM && (transB || bk + k < K)) {
        __global const float *src = A + row * sa + bk + k;
        if (transB) v = *(__global const float4 *)src;
        else if (bk + k + 3 < K) v = vload4(0, src);
        else
          for (int j = 0; j < 4 && bk + k + j < K; ++j) v[j] = src[j];
      }
      for (int j = 0; j < 4; ++j) As[(k + j) * S_BM + row] = v[j];
    }
    if (transB) {
      // All transposed-B calls have a full BK-aligned reduction length.
      for (int i = tid; i < S_BN * (S_BK / 4); i += S_THREADS) {
        const int col = i / (S_BK / 4), k = i % (S_BK / 4) * 4;
        const float4 v = col < validN
            ? *(__global const float4 *)(B + col * sb + bk + k) : (float4)(0.0f);
        for (int j = 0; j < 4; ++j) Bs[(k + j) * S_BN + col] = v[j];
      }
    } else {
      // PV: contiguous sets of four V features, with a tail in K only.
      for (int i = tid; i < S_BK * (S_BN / 4); i += S_THREADS) {
        const int k = i / (S_BN / 4), col = i % (S_BN / 4) * 4;
        ((__local float4 *)Bs)[i] = bk + k < K
            ? *(__global const float4 *)(B + (bk + k) * sb + col) : (float4)(0.0f);
      }
    }
#else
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
#endif
    barrier(CLK_LOCAL_MEM_FENCE);
#if VIT_STAGE == 1
    for (int k = 0; k < S_BK; ++k)
      r[0] = fma(As[k * S_BM + threadRow], Bs[k * S_BN + threadCol], r[0]);
#else
    for (int k = 0; k < S_BK; ++k) {
#if VIT_STAGE >= 3
      const float4 a = ((__local const float4 *)As)[k * (S_BM / 4) + threadRow];
      const float4 b = ((__local const float4 *)Bs)[k * (S_BN / 4) + threadCol];
#else
      float a[S_TM], b[S_TN];
      for (int m = 0; m < S_TM; ++m) a[m] = As[k * S_BM + threadRow * S_TM + m];
      for (int n = 0; n < S_TN; ++n) b[n] = Bs[k * S_BN + threadCol * S_TN + n];
#endif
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
#if VIT_STAGE >= 3
  const int validN = S_BN;
#else
  const int validN = N - cCol;
#endif
  stage_matmul(K, A + cRow * K, K, M - cRow,
               B + cCol * K, K, validN, 1, As, Bs, r);
  for (int m = 0; m < S_TM; ++m) {
    const int row = cRow + thread_row() + m;
#if VIT_STAGE >= 3
    const int col = cCol + thread_col();
    // Projection dimensions are multiples of S_BN, so columns need no guard.
    if (row < M) {
      const float4 x = vload4(m, r) + *(__global const float4 *)(bias + col);
      *(__global float4 *)(C + row * N + col) = gelu
          ? 0.5f * x * (1.0f + erf(x * 0.70710678118f)) : x;
    }
#else
    for (int n = 0; n < S_TN; ++n) {
      const int col = cCol + thread_col() + n;
      if (row < M && col < N) {
        const float x = r[m * S_TN + n] + bias[col];
        C[row * N + col] = gelu ? 0.5f * x * (1.0f + erf(x * 0.70710678118f)) : x;
      }
    }
#endif
  }
}

__kernel void stage_linear_bias(int M, int K, int N, __global const float *A,
                                __global const float *B, __global const float *bias,
                                __global float *C) {
  TILE_BUFFERS;
  tiled_linear(M, K, N, A, B, bias, C, As, Bs, 0);
}

__kernel void stage_linear_gelu(int M, int K, int N, __global const float *A,
                                __global const float *B, __global const float *bias,
                                __global float *C) {
  TILE_BUFFERS;
  tiled_linear(M, K, N, A, B, bias, C, As, Bs, 1);
}

__kernel void stage_scores(__global const float *QKV, __global float *S) {
  const int cRow = tile_row(), cCol = tile_col(), head = get_group_id(2);
  TILE_BUFFERS;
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
  TILE_BUFFERS;
  float r[S_TM * S_TN] = {0.0f};
  stage_matmul(T, P + (head * T + cRow) * T, T, T - cRow,
               QKV + 2 * D + head * HD + cCol, QKV_DIM, HD - cCol, 0, As, Bs, r);
  for (int m = 0; m < S_TM; ++m) {
    const int row = cRow + thread_row() + m;
    if (row < T) {
      __global float *dst = Z + row * D + head * HD + cCol + thread_col();
#if VIT_STAGE >= 3
      *(__global float4 *)dst = vload4(m, r);
#else
      for (int n = 0; n < S_TN; ++n) dst[n] = r[m * S_TN + n];
#endif
    }
  }
}
