// Wide projection tile: FC1 + erf-GELU (Stage 9) and QKV (Stage 10).
#define FC1_BM 64
#define FC1_BN 64
#define FC1_BK 16

#define FC1_NUM_THREADS ((FC1_BM * FC1_BN) / (TM * TN))

inline void matmul_fc1(const int K, __global const float *A, const int sa, const int validM, const int alignA,
                   __global const float *B, const int sb, const int validN, const int transB,
                   __local float4 *As4, __local float4 *Bs4, __private float *threadResults) {
  const int tid = get_local_id(0);
  __local float *As = (__local float *)As4, *Bs = (__local float *)Bs4;
  for (int bk = 0; bk < K; bk += FC1_BK, A += FC1_BK, B += transB ? FC1_BK : FC1_BK * sb) {
    const int validK = K - bk;
    // A[row,k] -> As[k,row]
    for (int o = 0; o < FC1_BM; o += FC1_NUM_THREADS / (FC1_BK / 4)) {
      const int row = o + tid / (FC1_BK / 4), k = tid % (FC1_BK / 4) * 4;
      float4 v = (float4)(0.0f);
      if (row < validM && (alignA || k < validK)) {
        __global const float *src = A + row * sa + k;
        if (alignA) v = *(__global const float4 *)src;
        else if (k + 3 < validK) v = vload4(0, src);
        else v = (float4)(src[0], k + 1 < validK ? src[1] : 0.0f, k + 2 < validK ? src[2] : 0.0f, 0.0f);
      }
      As[(k + 0) * FC1_BM + row] = v.x; As[(k + 1) * FC1_BM + row] = v.y;
      As[(k + 2) * FC1_BM + row] = v.z; As[(k + 3) * FC1_BM + row] = v.w;
    }
    if (transB) {  // B[n,k] -> Bs[k,n]
      for (int o = 0; o < FC1_BN; o += FC1_NUM_THREADS / (FC1_BK / 4)) {
        const int n = o + tid / (FC1_BK / 4), k = tid % (FC1_BK / 4) * 4;
        const float4 v = n < validN ? *(__global const float4 *)(B + n * sb + k) : (float4)(0.0f);
        Bs[(k + 0) * FC1_BN + n] = v.x; Bs[(k + 1) * FC1_BN + n] = v.y;
        Bs[(k + 2) * FC1_BN + n] = v.z; Bs[(k + 3) * FC1_BN + n] = v.w;
      }
    } else {       // B[k,n] -> Bs[k,n]
      for (int o = 0; o < FC1_BK; o += FC1_NUM_THREADS / (FC1_BN / 4)) {
        const int k = o + tid / (FC1_BN / 4), n = tid % (FC1_BN / 4);
        Bs4[k * (FC1_BN / 4) + n] = k < validK ? *(__global const float4 *)(B + k * sb + n * 4) : (float4)(0.0f);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = 0; k < FC1_BK; ++k) {  // 4x4 outer product per k
      const float4 a = As4[k * (FC1_BM / 4) + tid / (FC1_BN / TN)], b = Bs4[k * (FC1_BN / 4) + tid % (FC1_BN / TN)];
      for (int m = 0; m < TM; ++m)
        for (int n = 0; n < TN; ++n)
          threadResults[m * TN + n] = fma(a[m], b[n], threadResults[m * TN + n]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

__kernel void linear_fc1(const int M, const int K, const int N,
                          __global const float *A, __global const float *B,
                          __global const float *bias, __global float *C) {
  const int cRow = get_group_id(0), cCol = get_group_id(1);
  const int threadRow = get_local_id(0) / (FC1_BN / TN), threadCol = get_local_id(0) % (FC1_BN / TN);
  __local float4 As4[FC1_BK * (FC1_BM / 4)], Bs4[FC1_BK * (FC1_BN / 4)];
  float r[TM * TN] = {0.0f};
  matmul_fc1(K, A + cRow * FC1_BM * K, K, M - cRow * FC1_BM, 1, B + cCol * FC1_BN * K, K, FC1_BN, 1, As4, Bs4, r);

  const float4 b = ((__global const float4 *)(bias + cCol * FC1_BN))[threadCol];
  for (int m = 0; m < TM; ++m) {
    const int row = cRow * FC1_BM + threadRow * TM + m;
    if (row < M) {
      const float4 x = vload4(m, r) + b;
      *(__global float4 *)(C + row * N + cCol * FC1_BN + threadCol * TN) =
          0.5f * x * (1.0f + erf(x * 0.70710678118f));
    }
  }
}

#if VIT_STAGE >= 10
__kernel void linear_qkv(const int M, const int K, const int N,
                         __global const float *A, __global const float *B,
                         __global const float *bias, __global float *C) {
  const int cRow = get_group_id(0), cCol = get_group_id(1);
  const int threadRow = get_local_id(0) / (FC1_BN / TN), threadCol = get_local_id(0) % (FC1_BN / TN);
  __local float4 As4[FC1_BK * (FC1_BM / 4)], Bs4[FC1_BK * (FC1_BN / 4)];
  float r[TM * TN] = {0.0f};
  matmul_fc1(K, A + cRow * FC1_BM * K, K, M - cRow * FC1_BM, 1,
             B + cCol * FC1_BN * K, K, FC1_BN, 1, As4, Bs4, r);

  const int col = cCol * FC1_BN + threadCol * TN;
  const float4 b = ((__global const float4 *)(bias + cCol * FC1_BN))[threadCol];
  for (int m = 0; m < TM; ++m) {
    const int row = cRow * FC1_BM + threadRow * TM + m;
    if (row < M) *(__global float4 *)(C + row * N + col) = vload4(m, r) + b;
  }
}
#endif
