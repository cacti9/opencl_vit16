// Benchmark-only legacy context layout for independent packed-head pipelines.
// Built AFTER kernel_runtime_bench.cl; reuses its constants and outer().
// The study/exam entry context() instead fixes T/D/QKV_DIM and has no output offset.
// Keep the flexible layout here so the 49-launch comparison remains available.
__kernel void context_bench(const int T, const int qkv_stride, const int projection_width,
                            const int output_stride, const int output_offset,
                            __global const float *QKV,
                            __global const float *P,
                            __global float *Z) {
  const int cRow = get_group_id(0);
  const int cCol = get_group_id(1);
  const int head = get_group_id(2);
  const int threadId = get_local_id(0);
  const int threadRow = threadId / (BN / TN);
  const int threadCol = threadId % (BN / TN);

  __local float4 As4[BK * (BM / 4)];
  __local float4 Bs4[BK * (BN / 4)];
  __local float *As = (__local float *)As4;

  const int innerRowA = threadId / (BK / 4);
  const int innerColA = threadId % (BK / 4);
  const int strideA = NUM_THREADS / (BK / 4);
  const int innerRowB = threadId / (BN / 4);
  const int innerColB = threadId % (BN / 4);
  const int strideB = NUM_THREADS / (BN / 4);

  __global const float *A = P + (head * T + cRow * BM) * T;
  __global const float *B = QKV + 2 * projection_width + head * HD + cCol * BN;
  __global float *C = Z + cRow * BM * output_stride + output_offset + head * HD + cCol * BN;

  float threadResults[TM * TN] = {0.0f};

  for (int bkIdx = 0; bkIdx < T; bkIdx += BK) {
    for (int loadOffset = 0; loadOffset < BM; loadOffset += strideA) {
      const int row = innerRowA + loadOffset;
      if (BM % strideA != 0 && row >= BM) continue;
      const int k = innerColA * 4;
      float4 value = (float4)(0.0f);
      if (cRow * BM + row < T && bkIdx + k < T) {
        __global const float *source = A + row * T + k;
        if (bkIdx + k + 3 < T) {
          value = vload4(0, source);
        } else {
          value.x = source[0];
          if (bkIdx + k + 1 < T) value.y = source[1];
          if (bkIdx + k + 2 < T) value.z = source[2];
        }
      }
      As[(k + 0) * BM + row] = value.x;
      As[(k + 1) * BM + row] = value.y;
      As[(k + 2) * BM + row] = value.z;
      As[(k + 3) * BM + row] = value.w;
    }

    for (int loadOffset = 0; loadOffset < BK; loadOffset += strideB) {
      const int row = innerRowB + loadOffset;
      if (BK % strideB != 0 && row >= BK) continue;
      float4 value = (float4)(0.0f);
      if (bkIdx + row < T) {
        value = ((__global const float4 *)B)[row * (qkv_stride / 4) + innerColB];
      }
      Bs4[row * (BN / 4) + innerColB] = value;
    }

    barrier(CLK_LOCAL_MEM_FENCE);
    if (bkIdx + BK < T) {
      A += BK;
      B += BK * qkv_stride;
    }

    for (int dotIdx = 0; dotIdx < BK; ++dotIdx) {
      const float4 a = As4[dotIdx * (BM / 4) + threadRow];
      const float4 b = Bs4[dotIdx * (BN / 4) + threadCol];
      outer(a, b, threadResults);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  for (int resIdxM = 0; resIdxM < TM; ++resIdxM) {
    const int row = threadRow * TM + resIdxM;
    if (cRow * BM + row < T) {
      const int idx = resIdxM * TN;
      const float4 values = (float4)(threadResults[idx],
                                     threadResults[idx + 1],
                                     threadResults[idx + 2],
                                     threadResults[idx + 3]);
      ((__global float4 *)C)[row * (output_stride / 4) + threadCol] = values;
    }
  }
}
