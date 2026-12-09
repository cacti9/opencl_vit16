// Model operations shared by all matmul stages.
#define IMG_SIZE 224
#define PATCH_SIZE 16
#define IN_CHANS 3
#define NUM_CLASSES 1000

// Gather CHW pixels into A[T-1,D] in the Conv2d weight order (ic, kh, kw).
__kernel void pack_patches(__global const float *image, __global float *A) {
  const int i = get_global_id(0);
  const int row = i / D, k = i % D;
  const int patches_per_side = IMG_SIZE / PATCH_SIZE;
  const int ic = k / (PATCH_SIZE * PATCH_SIZE);
  const int ih = row / patches_per_side * PATCH_SIZE + k / PATCH_SIZE % PATCH_SIZE;
  const int iw = row % patches_per_side * PATCH_SIZE + k % PATCH_SIZE;
  A[i] = image[(ic * IMG_SIZE + ih) * IMG_SIZE + iw];
}

__kernel void token_pos(__global const float *patch_tokens, __global const float *cls,
                        __global const float *pos, __global float *X) {
  const int i = get_global_id(0);
  X[i] = (i < D ? cls[i] : patch_tokens[i - D]) + pos[i];
}

// Baseline: one work-item per row, sequential statistics within each row.
__kernel void layer_norm(__global const float *X, __global const float *weight,
                         __global const float *bias, __global float *Y) {
  const int row = get_global_id(0);
  X += row * D;
  Y += row * D;
  float sum = 0.0f, sum_sq = 0.0f;
  for (int i = 0; i < D; ++i) {
    const float x = X[i];
    sum += x;
    sum_sq += x * x;
  }
  const float mean = sum / D, var = sum_sq / D - mean * mean;
  const float inv_std = 1.0f / sqrt(var + 1e-6f);
  for (int i = 0; i < D; ++i) Y[i] = (X[i] - mean) * inv_std * weight[i] + bias[i];
}

#if VIT_STAGE == 5
#define LN_THREADS 128

// One group per token. Each lane keeps its six input features for the store.
__attribute__((reqd_work_group_size(LN_THREADS, 1, 1)))
__kernel void layer_norm_group(__global const float *X, __global const float *weight,
                               __global const float *bias, __global float *Y) {
  const int row = get_group_id(0), lane = get_local_id(0);
  X += row * D;
  Y += row * D;
  __local float2 scratch[LN_THREADS];
  float x[D / LN_THREADS];
  float sum = 0.0f, sum_sq = 0.0f;
  for (int j = 0; j < D / LN_THREADS; ++j) {
    x[j] = X[lane + j * LN_THREADS];
    sum += x[j];
    sum_sq += x[j] * x[j];
  }
  scratch[lane] = (float2)(sum, sum_sq);
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = LN_THREADS / 2; s; s /= 2) {
    if (lane < s) scratch[lane] += scratch[lane + s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float mean = scratch[0].x / D;
  const float var = scratch[0].y / D - mean * mean;
  const float inv_std = 1.0f / sqrt(var + 1e-6f);
  for (int j = 0; j < D / LN_THREADS; ++j) {
    const int i = lane + j * LN_THREADS;
    Y[i] = (x[j] - mean) * inv_std * weight[i] + bias[i];
  }
}
#endif

__kernel void residual_add(__global const float *X, __global const float *Y,
                           __global float *Z) {
  const int i = get_global_id(0);
  Z[i] = X[i] + Y[i];
}

#ifndef VIT_EARLY_STAGE
// Same tiled GEMM and launch geometry as linear_bias; only the epilogue changes.
__kernel void linear_gelu(const int M, const int K, const int N,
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
    if (row < M) {
      const float4 x = vload4(m, r) + b;
      *(__global float4 *)(C + row * N + cCol * BN + threadCol * TN) =
          0.5f * x * (1.0f + erf(x * 0.70710678118f));
    }
  }
}

#endif

// Only the class token is used. Unlike linear_bias, N=1000 need not fill a tile.
__kernel void classifier(__global const float *A, __global const float *B,
                         __global const float *bias, __global float *C) {
  const int n = get_global_id(0);
  float sum = bias[n];
  for (int k = 0; k < D; ++k) sum += A[k] * B[n * D + k];
  C[n] = sum;
}

// Only one 1000-element row per image; start with the sequential formula.
__kernel void softmax_classes(__global float *S) {
  float maximum = S[0];
  for (int c = 1; c < NUM_CLASSES; ++c) maximum = fmax(maximum, S[c]);
  float sum = 0.0f;
  for (int c = 0; c < NUM_CLASSES; ++c) sum += (S[c] = exp(S[c] - maximum));
  for (int c = 0; c < NUM_CLASSES; ++c) S[c] /= sum;
}
