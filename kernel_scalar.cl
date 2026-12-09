// Stage 0: one work-item computes one output, with a plain scalar K loop.
inline float scalar_dot(int K, __global const float *A,
                        __global const float *B, int strideB) {
  float acc = 0.0f;
  for (int k = 0; k < K; ++k) acc = fma(A[k], B[k * strideB], acc);
  return acc;
}

inline void scalar_linear(int M, int K, int N, __global const float *A,
                          __global const float *B, __global const float *bias,
                          __global float *C, int gelu) {
  const int row = get_global_id(1), col = get_global_id(0);
  if (row < M && col < N) {
    const float x = scalar_dot(K, A + row * K, B + col * K, 1) + bias[col];
    C[row * N + col] = gelu ? 0.5f * x * (1.0f + erf(x * 0.70710678118f)) : x;
  }
}

__kernel void stage_linear_bias(int M, int K, int N, __global const float *A,
                                __global const float *B, __global const float *bias,
                                __global float *C) {
  scalar_linear(M, K, N, A, B, bias, C, 0);
}

__kernel void stage_linear_gelu(int M, int K, int N, __global const float *A,
                                __global const float *B, __global const float *bias,
                                __global float *C) {
  scalar_linear(M, K, N, A, B, bias, C, 1);
}

__kernel void stage_scores(__global const float *QKV, __global float *S) {
  const int row = get_global_id(1), col = get_global_id(0), head = get_global_id(2);
  const float x = scalar_dot(HD, QKV + row * QKV_DIM + head * HD,
                             QKV + col * QKV_DIM + D + head * HD, 1);
  S[(head * T + row) * T + col] = x * 0.125f;
}

__kernel void stage_context(__global const float *QKV, __global const float *P,
                             __global float *Z) {
  const int row = get_global_id(1), col = get_global_id(0), head = get_global_id(2);
  Z[row * D + head * HD + col] = scalar_dot(T, P + (head * T + row) * T,
                                            QKV + 2 * D + head * HD + col, QKV_DIM);
}
