// ViT-B/16 attention: kernel.cl with one shared matmul() for all three GEMMs.
#define BM 32
#define BN 64
#define BK 16
#define TM 4
#define TN 4
#define NUM_THREADS ((BM * BN) / (TM * TN))  // must be divisible by BK/4 and BN/4
#define HD 64
#define T 197
#define D 768  // projection width and merged-output row stride
#define QKV_DIM (3 * D)  // packed-QKV token-row stride
#define SOFTMAX_THREADS 256

// threadResults += A[BM,K] * B, local size (NUM_THREADS,1).
// A[row,k]: stride sa, rows >= validM read as 0. alignA=1: float4-aligned, K%16=0.
// alignA=0: float alignment, k >= K read as 0 (P with T=197).
// transB=1: B[n,k], stride sb, rows >= validN read as 0.
// transB=0: B[k,n], stride sb, rows k >= K read as 0.
inline void matmul(const int K, __global const float *A, const int sa, const int validM, const int alignA,
                   __global const float *B, const int sb, const int validN, const int transB,
                   __local float4 *As4, __local float4 *Bs4, __private float *threadResults) {
  const int tid = get_local_id(0);
  __local float *As = (__local float *)As4, *Bs = (__local float *)Bs4;
  for (int bk = 0; bk < K; bk += BK, A += BK, B += transB ? BK : BK * sb) {
    const int validK = K - bk;
    // A[row,k] -> As[k,row]
    for (int o = 0; o < BM; o += NUM_THREADS / (BK / 4)) {
      const int row = o + tid / (BK / 4), k = tid % (BK / 4) * 4;
      float4 v = (float4)(0.0f);
      if (row < validM && (alignA || k < validK)) {
        __global const float *src = A + row * sa + k;
        if (alignA) v = *(__global const float4 *)src;
        else if (k + 3 < validK) v = vload4(0, src);
        else v = (float4)(src[0], k + 1 < validK ? src[1] : 0.0f, k + 2 < validK ? src[2] : 0.0f, 0.0f);
      }
      As[(k + 0) * BM + row] = v.x; As[(k + 1) * BM + row] = v.y;
      As[(k + 2) * BM + row] = v.z; As[(k + 3) * BM + row] = v.w;
    }
    if (transB) {  // B[n,k] -> Bs[k,n]
      for (int o = 0; o < BN; o += NUM_THREADS / (BK / 4)) {
        const int n = o + tid / (BK / 4), k = tid % (BK / 4) * 4;
        const float4 v = n < validN ? *(__global const float4 *)(B + n * sb + k) : (float4)(0.0f);
        Bs[(k + 0) * BN + n] = v.x; Bs[(k + 1) * BN + n] = v.y;
        Bs[(k + 2) * BN + n] = v.z; Bs[(k + 3) * BN + n] = v.w;
      }
    } else {       // B[k,n] -> Bs[k,n]
      for (int o = 0; o < BK; o += NUM_THREADS / (BN / 4)) {
        const int k = o + tid / (BN / 4), n = tid % (BN / 4);
        Bs4[k * (BN / 4) + n] = k < validK ? *(__global const float4 *)(B + k * sb + n * 4) : (float4)(0.0f);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = 0; k < BK; ++k) {  // 4x4 outer product per k
      const float4 a = As4[k * (BM / 4) + tid / (BN / TN)], b = Bs4[k * (BN / 4) + tid % (BN / TN)];
      for (int m = 0; m < TM; ++m)
        for (int n = 0; n < TN; ++n)
          threadResults[m * TN + n] = fma(a[m], b[n], threadResults[m * TN + n]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

// C[M,N] = A[M,K] * transpose(B[N,K]) + bias[N]. K%16=0, N%64=0, M may have a tail.
__kernel void linear_bias(const int M, const int K, const int N,
                          __global const float *A, __global const float *B,
                          __global const float *bias, __global float *C) {
  const int cRow = get_group_id(0), cCol = get_group_id(1);
  const int threadRow = get_local_id(0) / (BN / TN), threadCol = get_local_id(0) % (BN / TN);
  __local float4 As4[BK * (BM / 4)], Bs4[BK * (BN / 4)];
  float r[TM * TN] = {0.0f};
  matmul(K, A + cRow * BM * K, K, M - cRow * BM, 1, B + cCol * BN * K, K, BN, 1, As4, Bs4, r);

  const float4 b = ((__global const float4 *)(bias + cCol * BN))[threadCol];
  for (int m = 0; m < TM; ++m) {
    const int row = cRow * BM + threadRow * TM + m;
    if (row < M) *(__global float4 *)(C + row * N + cCol * BN + threadCol * TN) = vload4(m, r) + b;
  }
}

// S[h,T,T] = Q[h] * transpose(K[h]) / 8. QKV[token, role(q,k,v), feature].
__kernel void scores(__global const float *QKV, __global float *S) {
  const int cRow = get_group_id(0), cCol = get_group_id(1), head = get_group_id(2);
  const int threadRow = get_local_id(0) / (BN / TN), threadCol = get_local_id(0) % (BN / TN);
  __local float4 As4[BK * (BM / 4)], Bs4[BK * (BN / 4)];
  float r[TM * TN] = {0.0f};
  matmul(HD, QKV + cRow * BM * QKV_DIM + head * HD, QKV_DIM, T - cRow * BM, 1,
         QKV + cCol * BN * QKV_DIM + D + head * HD, QKV_DIM,
         T - cCol * BN, 1, As4, Bs4, r);

  for (int m = 0; m < TM; ++m)
    for (int n = 0; n < TN; ++n) {
      const int row = cRow * BM + threadRow * TM + m, col = cCol * BN + threadCol * TN + n;
      if (row < T && col < T) S[(head * T + row) * T + col] = r[m * TN + n] * 0.125f;
    }
}

// One work-group per (head,query) row.
__kernel void softmax_rows(__global float *S) {
  const int lane = get_local_id(0);
  __local float scratch[SOFTMAX_THREADS];
  S += get_group_id(0) * T;

  float maximum = -INFINITY;
  for (int c = lane; c < T; c += SOFTMAX_THREADS) maximum = fmax(maximum, S[c]);
  scratch[lane] = maximum;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = SOFTMAX_THREADS / 2; s; s /= 2) {
    if (lane < s) scratch[lane] = fmax(scratch[lane], scratch[lane + s]);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  maximum = scratch[0];
  barrier(CLK_LOCAL_MEM_FENCE);  // everyone reads maximum before scratch is reused

  float sum = 0.0f;
  for (int c = lane; c < T; c += SOFTMAX_THREADS) sum += (S[c] = exp(S[c] - maximum));
  scratch[lane] = sum;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = SOFTMAX_THREADS / 2; s; s /= 2) {
    if (lane < s) scratch[lane] += scratch[lane + s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  sum = scratch[0];
  for (int c = lane; c < T; c += SOFTMAX_THREADS) S[c] /= sum;
}

// Z[T, D] with head h in columns h*64..h*64+63: Z = P[h] * V[h].
__kernel void context(__global const float *QKV, __global const float *P, __global float *Z) {
  const int cRow = get_group_id(0), cCol = get_group_id(1), head = get_group_id(2);
  const int threadRow = get_local_id(0) / (BN / TN), threadCol = get_local_id(0) % (BN / TN);
  __local float4 As4[BK * (BM / 4)], Bs4[BK * (BN / 4)];
  float r[TM * TN] = {0.0f};
  matmul(T, P + (head * T + cRow * BM) * T, T, T - cRow * BM, 0,
         QKV + 2 * D + head * HD + cCol * BN, QKV_DIM, BN, 0, As4, Bs4, r);

  for (int m = 0; m < TM; ++m) {
    const int row = cRow * BM + threadRow * TM + m;
    if (row < T)
      *(__global float4 *)(Z + row * D + head * HD + cCol * BN + threadCol * TN) = vload4(m, r);
  }
}
