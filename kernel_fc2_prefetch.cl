// Stage 13: FP32 FC2 with 32x64x16 tiles from kernel_merge.cl.
// K is a multiple of BK and N a multiple of BN. Only M can have a tail.
inline void fc2_stage4(__local float *dest, int stride, float4 v) {
  dest[0] = v.x;
  dest[stride] = v.y;
  dest[2 * stride] = v.z;
  dest[3 * stride] = v.w;
}

inline void fc2_tile_fma(const __local float4 *As4, const __local float4 *Bs4,
                         int threadRow, int threadCol, __private float *r) {
  for (int k = 0; k < BK; ++k) {
    const float4 a = As4[k * (BM / 4) + threadRow];
    const float4 b = Bs4[k * (BN / 4) + threadCol];
    for (int m = 0; m < TM; ++m)
      for (int n = 0; n < TN; ++n)
        r[m * TN + n] = fma(a[m], b[n], r[m * TN + n]);
  }
}

__kernel void linear_prefetch(const int M, const int K, const int N,
                              __global const float *A, __global const float *B,
                              __global const float *bias, __global float *C) {
  const int cRow = get_group_id(0), cCol = get_group_id(1);
  const int tid = get_local_id(0);
  const int threadRow = tid / (BN / TN), threadCol = tid % (BN / TN);
  const int aRow = cRow * BM + tid / (BK / 4), bRow = cCol * BN + tid / (BK / 4);
  const int kLane = tid % (BK / 4) * 4;
  __local float4 As4[2 * BK * (BM / 4)], Bs4[2 * BK * (BN / 4)];
  __local float *As = (__local float *)As4 + kLane * BM + tid / (BK / 4);
  __local float *Bs = (__local float *)Bs4 + kLane * BN + tid / (BK / 4);
  const int validA = aRow < M;
  const __global float4 *aSrc = (const __global float4 *)(A + (validA ? aRow : 0) * K + kLane);
  const __global float4 *bSrc = (const __global float4 *)(B + bRow * K + kLane);
  const __global float4 *bSrc2 = bSrc + BM * (K / 4);
  float r[TM * TN] = {0.0f};

  fc2_stage4(As, BM, validA ? *aSrc : (float4)(0.0f));
  fc2_stage4(Bs, BN, *bSrc);
  fc2_stage4(Bs + BM, BN, *bSrc2);
  barrier(CLK_LOCAL_MEM_FENCE);

  int slot = 0;
  for (int k = BK; k < K; k += BK) {
    const int offset = k / 4;
    // Fetch the next vectors into private values before computing the current tile.
    const float4 aNext = validA ? aSrc[offset] : (float4)(0.0f);
    const float4 bNext = bSrc[offset], bNext2 = bSrc2[offset];
    fc2_tile_fma(As4 + slot * BK * (BM / 4), Bs4 + slot * BK * (BN / 4), threadRow, threadCol, r);
    slot ^= 1;
    fc2_stage4(As + slot * BK * BM, BM, aNext);
    fc2_stage4(Bs + slot * BK * BN, BN, bNext);
    fc2_stage4(Bs + slot * BK * BN + BM, BN, bNext2);
    // All threads finish the current tile and publish the next one before switching.
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  fc2_tile_fma(As4 + slot * BK * (BM / 4), Bs4 + slot * BK * (BN / 4), threadRow, threadCol, r);

  const float4 b = ((__global const float4 *)(bias + cCol * BN))[threadCol];
  for (int m = 0; m < TM; ++m) {
    const int row = cRow * BM + threadRow * TM + m;
    if (row < M) *(__global float4 *)(C + row * N + cCol * BN + threadCol * TN) = vload4(m, r) + b;
  }
}
