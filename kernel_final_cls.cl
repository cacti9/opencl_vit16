// The last block needs only query 0 (CLS) from each independent image.
// Reuse the usual tiled matmuls and accumulation order, with one valid row.
__kernel void final_cls_scores(__global const float *QKV, __global float *S) {
  const int group = get_group_id(2), head = group % BATCH_HEADS;
  const int cCol = get_group_id(1);
  QKV += (group / BATCH_HEADS) * T * QKV_DIM;
  S += group * T;  // [batch, head, key]

  const int threadRow = get_local_id(0) / (BN / TN), threadCol = get_local_id(0) % (BN / TN);
  __local float4 As4[BK * (BM / 4)], Bs4[BK * (BN / 4)];
  float r[TM * TN] = {0.0f};
  matmul(HD, QKV + head * HD, QKV_DIM, 1, 1,
         QKV + cCol * BN * QKV_DIM + D + head * HD, QKV_DIM,
         T - cCol * BN, 1, As4, Bs4, r);
  if (threadRow == 0)
    for (int n = 0; n < TN; ++n) {
      const int col = cCol * BN + threadCol * TN + n;
      if (col < T) S[col] = r[n] * 0.125f;
    }
}

__kernel void final_cls_context(__global const float *QKV, __global const float *P,
                                __global float *Z) {
  const int group = get_group_id(2), head = group % BATCH_HEADS, batch = group / BATCH_HEADS;
  QKV += batch * T * QKV_DIM;
  P += group * T;
  Z += batch * D;  // Compact [batch, D]

  const int threadRow = get_local_id(0) / (BN / TN), threadCol = get_local_id(0) % (BN / TN);
  __local float4 As4[BK * (BM / 4)], Bs4[BK * (BN / 4)];
  float r[TM * TN] = {0.0f};
  matmul(T, P, T, 1, 0, QKV + 2 * D + head * HD, QKV_DIM, BN, 0, As4, Bs4, r);
  if (threadRow == 0)
    *(__global float4 *)(Z + head * HD + threadCol * TN) = vload4(0, r);
}

// Skip comes from the full previous block; the projected branch is compact.
__kernel void final_cls_residual(__global const float *X, __global const float *branch,
                                 __global float *Y) {
  const int i = get_global_id(0), batch = i / D, feature = i % D;
  Y[i] = X[batch * T * D + feature] + branch[i];
}
