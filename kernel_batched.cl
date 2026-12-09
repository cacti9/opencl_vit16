// Batch-major, with independent sequences of T=197 tokens.
#define BATCH_HEADS (D / HD)

__kernel void batch_pack_patches(__global const float *image, __global float *A) {
  const int i = get_global_id(0);
  const int batch = i / ((T - 1) * D), row = i / D % (T - 1), k = i % D;
  const int patches_per_side = IMG_SIZE / PATCH_SIZE;
  const int ic = k / (PATCH_SIZE * PATCH_SIZE);
  const int ih = row / patches_per_side * PATCH_SIZE + k / PATCH_SIZE % PATCH_SIZE;
  const int iw = row % patches_per_side * PATCH_SIZE + k % PATCH_SIZE;
  A[i] = image[((batch * IN_CHANS + ic) * IMG_SIZE + ih) * IMG_SIZE + iw];
}

__kernel void batch_token_pos(__global const float *patch_tokens, __global const float *cls,
                              __global const float *pos, __global float *X) {
  const int i = get_global_id(0), batch = i / (T * D), j = i % (T * D);
  X[i] = (j < D ? cls[j] : patch_tokens[batch * (T - 1) * D + j - D]) + pos[j];
}

__kernel void batch_scores(__global const float *QKV, __global float *S) {
  const int cRow = get_group_id(0), cCol = get_group_id(1), head = get_group_id(2) % BATCH_HEADS;
  const int batch = get_group_id(2) / BATCH_HEADS;
  QKV += batch * T * QKV_DIM;
  S += batch * BATCH_HEADS * T * T;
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
__kernel void batch_context(__global const float *QKV, __global const float *P, __global float *Z) {
  const int cRow = get_group_id(0), cCol = get_group_id(1), head = get_group_id(2) % BATCH_HEADS;
  const int batch = get_group_id(2) / BATCH_HEADS;
  QKV += batch * T * QKV_DIM;
  P += batch * BATCH_HEADS * T * T;
  Z += batch * T * D;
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
__attribute__((reqd_work_group_size(LN_THREADS, 1, 1)))
__kernel void batch_class_norm(__global const float *X, __global const float *weight,
                               __global const float *bias, __global float *Y) {
  const int row = get_group_id(0), lane = get_local_id(0);
  X += row * T * D;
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
__kernel void batch_classifier(__global const float *A, __global const float *B,
                         __global const float *bias, __global float *C) {
  const int i = get_global_id(0), n = i % NUM_CLASSES;
  A += i / NUM_CLASSES * D;
  float sum = bias[n];
  for (int k = 0; k < D; ++k) sum += A[k] * B[n * D + k];
  C[i] = sum;
}
__kernel void batch_softmax_classes(__global float *S) {
  S += get_global_id(0) * NUM_CLASSES;
  float maximum = S[0];
  for (int c = 1; c < NUM_CLASSES; ++c) maximum = fmax(maximum, S[c]);
  float sum = 0.0f;
  for (int c = 0; c < NUM_CLASSES; ++c) sum += (S[c] = exp(S[c] - maximum));
  for (int c = 0; c < NUM_CLASSES; ++c) S[c] /= sum;
}
