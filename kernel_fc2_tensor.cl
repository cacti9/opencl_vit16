// Opt-in NVIDIA FP16-input / FP32-accumulate FC2 Tensor Core experiment.
// This source is compiled only for VIT_FC2_TENSOR=1 (OpenCL C 1.2 + NV inline PTX).
#if VIT_FC2_TENSOR

#ifndef VIT_FC2_TILE_K
#define VIT_FC2_TILE_K 32
#endif
#ifndef VIT_FC2_VARIANT
#define VIT_FC2_VARIANT 3
#endif

inline uint fc2_pack_f16x2(float lo, float hi) {
  uint packed;
  asm volatile("cvt.rn.f16x2.f32 %0, %1, %2;"
               : "=r"(packed) : "f"(lo), "f"(hi));
  return packed;
}

inline void fc2_mma(uint a0, uint a1, uint a2, uint a3,
                    uint b0, uint b1,
                    __private float *c0, __private float *c1,
                    __private float *c2, __private float *c3) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(*c0), "+f"(*c1), "+f"(*c2), "+f"(*c3)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

#if VIT_FC2_VARIANT == 1
// One warp computes one 16x8 output tile, loading/rounding A and loading cached
// FP16 B fragments directly from global memory. Primarily a mapping/debug baseline.
__kernel void fc2_tensor_direct(const int M, const int K, const int N,
                                __global const float *A, __global const uint *B,
                                __global const float *bias, __global float *C) {
  const int row0 = get_group_id(0) * 16;
  const int col0 = get_group_id(1) * 8;
  const int lane = get_local_id(0);
  const int m = lane >> 2;
  const int t = lane & 3;
  const int r0 = row0 + m, r1 = r0 + 8;
  const int col = col0 + m;
  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

  for (int kb = 0; kb < K; kb += 16) {
    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    float a20 = 0.0f, a21 = 0.0f, a30 = 0.0f, a31 = 0.0f;
    if (r0 < M) {
      a00 = A[r0 * K + kb + 2 * t]; a01 = A[r0 * K + kb + 2 * t + 1];
      a20 = A[r0 * K + kb + 8 + 2 * t]; a21 = A[r0 * K + kb + 9 + 2 * t];
    }
    if (r1 < M) {
      a10 = A[r1 * K + kb + 2 * t]; a11 = A[r1 * K + kb + 2 * t + 1];
      a30 = A[r1 * K + kb + 8 + 2 * t]; a31 = A[r1 * K + kb + 9 + 2 * t];
    }
    const uint a0 = fc2_pack_f16x2(a00, a01);
    const uint a1 = fc2_pack_f16x2(a10, a11);
    const uint a2 = fc2_pack_f16x2(a20, a21);
    const uint a3 = fc2_pack_f16x2(a30, a31);
    const int weight_row = col * (K / 2) + kb / 2;
    const uint b0 = B[weight_row + t];
    const uint b1 = B[weight_row + t + 4];
    fc2_mma(a0, a1, a2, a3, b0, b1, &c0, &c1, &c2, &c3);
  }

  const int out_col = col0 + 2 * t;
  if (r0 < M) {
    C[r0 * N + out_col] = c0 + bias[out_col];
    C[r0 * N + out_col + 1] = c1 + bias[out_col + 1];
  }
  if (r1 < M) {
    C[r1 * N + out_col] = c2 + bias[out_col];
    C[r1 * N + out_col + 1] = c3 + bias[out_col + 1];
  }
}

#elif VIT_FC2_VARIANT == 2
// Cooperative tiled variant: 256 work-items/eight warps share a 16x64xBK
// tile. A is rounded while loaded once per workgroup and reused by 8 MMA warps;
// cached W is copied into local memory and reused across BK/16 MMA steps.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void fc2_tensor_shared(const int M, const int K, const int N,
                                __global const float *A, __global const uint *B,
                                __global const float *bias, __global float *C) {
  const int row_base = get_group_id(0) * 16;
  const int col_base = get_group_id(1) * 64;
  const int lid = get_local_id(0);
  const int warp = lid >> 5;
  const int lane = lid & 31;
  const int m = lane >> 2;
  const int t = lane & 3;
  const int n = warp * 8 + m;
  const int k_pairs = VIT_FC2_TILE_K / 2;
  __local uint As[16 * (VIT_FC2_TILE_K / 2)];
  __local uint Bs[64 * (VIT_FC2_TILE_K / 2)];
  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

  for (int kb = 0; kb < K; kb += VIT_FC2_TILE_K) {
    const int a_pairs = 16 * k_pairs;
    const int b_pairs = 64 * k_pairs;
    for (int i = lid; i < a_pairs + b_pairs; i += 256) {
      if (i < a_pairs) {
        const int r = i / k_pairs;
        const int kp = i - r * k_pairs;
        const int row = row_base + r;
        float lo = 0.0f, hi = 0.0f;
        if (row < M) {
          lo = A[row * K + kb + 2 * kp];
          hi = A[row * K + kb + 2 * kp + 1];
        }
        As[i] = fc2_pack_f16x2(lo, hi);
      } else {
        const int j = i - a_pairs;
        const int out_n = j / k_pairs;
        const int kp = j - out_n * k_pairs;
        const int global_n = col_base + out_n;
        const int weight_pair = global_n * (K / 2) + kb / 2 + kp;
        Bs[j] = B[weight_pair];
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int kk = 0; kk < VIT_FC2_TILE_K; kk += 16) {
      const int pair_base = kk / 2;
      const uint a0 = As[m * k_pairs + pair_base + t];
      const uint a1 = As[(m + 8) * k_pairs + pair_base + t];
      const uint a2 = As[m * k_pairs + pair_base + t + 4];
      const uint a3 = As[(m + 8) * k_pairs + pair_base + t + 4];
      const uint b0 = Bs[n * k_pairs + pair_base + t];
      const uint b1 = Bs[n * k_pairs + pair_base + t + 4];
      fc2_mma(a0, a1, a2, a3, b0, b1, &c0, &c1, &c2, &c3);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const int r0 = row_base + m, r1 = r0 + 8;
  const int out_col = col_base + warp * 8 + 2 * t;
  if (r0 < M) {
    C[r0 * N + out_col] = c0 + bias[out_col];
    C[r0 * N + out_col + 1] = c1 + bias[out_col + 1];
  }
  if (r1 < M) {
    C[r1 * N + out_col] = c2 + bias[out_col];
    C[r1 * N + out_col + 1] = c3 + bias[out_col + 1];
  }
}

#elif VIT_FC2_VARIANT == 3
// Larger row reuse variant: a 32x64 tile with 16 warps (512 work-items).
// Each 16x8 warp fragment shares staged A and B with neighboring output tiles.
__attribute__((reqd_work_group_size(512, 1, 1)))
__kernel void fc2_tensor_shared_m32(const int M, const int K, const int N,
                                   __global const float *A, __global const uint *B,
                                   __global const float *bias, __global float *C) {
  const int row_base = get_group_id(0) * 32;
  const int col_base = get_group_id(1) * 64;
  const int lid = get_local_id(0);
  const int warp = lid >> 5;
  const int row_warp = warp >> 3;
  const int n_warp = warp & 7;
  const int lane = lid & 31;
  const int m = lane >> 2;
  const int t = lane & 3;
  const int n = n_warp * 8 + m;
  const int k_pairs = VIT_FC2_TILE_K / 2;
  __local uint As[32 * (VIT_FC2_TILE_K / 2)];
  __local uint Bs[64 * (VIT_FC2_TILE_K / 2)];
  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

  for (int kb = 0; kb < K; kb += VIT_FC2_TILE_K) {
    const int a_pairs = 32 * k_pairs;
    const int b_pairs = 64 * k_pairs;
    for (int i = lid; i < a_pairs + b_pairs; i += 512) {
      if (i < a_pairs) {
        const int r = i / k_pairs;
        const int kp = i - r * k_pairs;
        const int row = row_base + r;
        float lo = 0.0f, hi = 0.0f;
        if (row < M) {
          lo = A[row * K + kb + 2 * kp];
          hi = A[row * K + kb + 2 * kp + 1];
        }
        As[i] = fc2_pack_f16x2(lo, hi);
      } else {
        const int j = i - a_pairs;
        const int out_n = j / k_pairs;
        const int kp = j - out_n * k_pairs;
        const int global_n = col_base + out_n;
        Bs[j] = B[global_n * (K / 2) + kb / 2 + kp];
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int row_tile = row_warp * 16;
    for (int kk = 0; kk < VIT_FC2_TILE_K; kk += 16) {
      const int pair_base = kk / 2;
      const uint a0 = As[(row_tile + m) * k_pairs + pair_base + t];
      const uint a1 = As[(row_tile + m + 8) * k_pairs + pair_base + t];
      const uint a2 = As[(row_tile + m) * k_pairs + pair_base + t + 4];
      const uint a3 = As[(row_tile + m + 8) * k_pairs + pair_base + t + 4];
      const uint b0 = Bs[n * k_pairs + pair_base + t];
      const uint b1 = Bs[n * k_pairs + pair_base + t + 4];
      fc2_mma(a0, a1, a2, a3, b0, b1, &c0, &c1, &c2, &c3);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const int r0 = row_base + row_warp * 16 + m;
  const int r1 = r0 + 8;
  const int out_col = col_base + n_warp * 8 + 2 * t;
  if (r0 < M) {
    C[r0 * N + out_col] = c0 + bias[out_col];
    C[r0 * N + out_col + 1] = c1 + bias[out_col + 1];
  }
  if (r1 < M) {
    C[r1 * N + out_col] = c2 + bias[out_col];
    C[r1 * N + out_col + 1] = c3 + bias[out_col + 1];
  }
}
#else
#error "VIT_FC2_VARIANT must be 1 (direct), 2 (shared), or 3 (shared_m32)"
#endif

// Setup-only FP32 -> packed FP16 conversion. All FC2 weights are packed once
// into persistent per-run buffers before any image batch is submitted.
__kernel void fc2_pack_weights(const int count,
                               __global const float *src, __global uint *dst) {
  const int i = get_global_id(0);
  if (i < count / 2) dst[i] = fc2_pack_f16x2(src[2 * i], src[2 * i + 1]);
}

#endif // VIT_FC2_TENSOR
