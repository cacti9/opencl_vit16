// Educational FlashAttention-style core: one query/head per work-group.
// Replaces scores -> softmax_rows -> context, NOT the linear projections.
// NOTE: Demonstrates fusion + online softmax; not a tuned FlashAttention kernel.
// No global [heads,T,T] score/probability buffer, GELU, dropout or causal mask.
//
// Same QKV/Z layouts as kernel.cl:
//   fused:    qkv_stride=2304, projection_width=768, output_stride=768, offset=0
//   per-head: qkv_stride=192,  projection_width=64,  output_stride=768, offset=h*64
// QKV/Z bases must be 16-byte aligned; all strides/offsets are multiples of 4.
// T>0, HD=64. Launch 1D: local=32, global=heads*T*32 (exactly one group per row).
// Host arguments: T, qkv_stride, projection_width, output_stride, output_offset, QKV, Z.
#define FA_HD 64
#define FA_THREADS 32
#define FA_KEYS FA_THREADS // One score per lane.
#define FA_VECTORS (FA_HD / 4)

__attribute__((reqd_work_group_size(FA_THREADS, 1, 1)))
__kernel void attention_fa(const int T,
                           const int qkv_stride,
                           const int projection_width,
                           const int output_stride,
                           const int output_offset,
                           __global const float *QKV,
                           __global float *Z) {
  const int lane = get_local_id(0);
  const int row = get_group_id(0);
  const int head = row / T;
  const int query = row % T;
  __global const float4 *QKV4 = (__global const float4 *)QKV;
  __global float4 *Z4 = (__global float4 *)Z;

  __local float4 query4[FA_VECTORS];
  __local float weights[FA_KEYS];
  __local float scratch[FA_THREADS];
  if (lane < FA_VECTORS)
    query4[lane] = QKV4[(query * qkv_stride + head * FA_HD) / 4 + lane];
  barrier(CLK_LOCAL_MEM_FENCE);

  // NOTE: Running state for ONE query row. Each output lane owns four features.
  float maximum = -INFINITY;
  float denominator = 0.0f;
  float4 numerator = (float4)(0.0f);

  for (int keyStart = 0; keyStart < T; keyStart += FA_KEYS) {
    const int key = keyStart + lane;
    float score = -INFINITY;
    if (key < T) {
      score = 0.0f;
      const int base = (key * qkv_stride + projection_width + head * FA_HD) / 4;
      for (int d = 0; d < FA_VECTORS; ++d) {
        const float4 q = query4[d];
        const float4 k = QKV4[base + d];
        score = fma(q.x, k.x, score);
        score = fma(q.y, k.y, score);
        score = fma(q.z, k.z, score);
        score = fma(q.w, k.w, score);
      }
      score *= 0.125f; // 1/sqrt(64).
    }

    // 1. Find this key block's maximum.
    scratch[lane] = score;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = FA_THREADS / 2; stride > 0; stride /= 2) {
      if (lane < stride) scratch[lane] = fmax(scratch[lane], scratch[lane + stride]);
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float newMaximum = fmax(maximum, scratch[0]);
    barrier(CLK_LOCAL_MEM_FENCE); // Capture scratch[0] before reusing it.

    // NOTE: A larger maximum changes the exponential scale of ALL previous keys.
    const float correction = exp(maximum - newMaximum);
    const float weight = key < T ? exp(score - newMaximum) : 0.0f;
    weights[lane] = weight;
    scratch[lane] = weight;
    barrier(CLK_LOCAL_MEM_FENCE);

    // 2. Sum this block's UNNORMALIZED weights.
    for (int stride = FA_THREADS / 2; stride > 0; stride /= 2) {
      if (lane < stride) scratch[lane] += scratch[lane + stride];
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    denominator = fma(correction, denominator, scratch[0]);

    // 3. Rescale the old weighted-V sum, then add this block's contribution.
    if (lane < FA_VECTORS) {
      numerator *= correction;
      const int count = min(FA_KEYS, T - keyStart);
      for (int j = 0; j < count; ++j) {
        const int base = ((keyStart + j) * qkv_stride +
                          2 * projection_width + head * FA_HD) / 4;
        const float4 value = QKV4[base + lane];
        numerator = fma((float4)(weights[j]), value, numerator);
      }
    }
    maximum = newMaximum;
    // NOTE: Every lane participates, even lanes that do not own output features.
    barrier(CLK_LOCAL_MEM_FENCE); // Protect weights/scratch from the next block.
  }

  // NOTE: Normalize ONCE at the end; directly write merged Z[T,768].
  if (lane < FA_VECTORS) {
    const int base = (query * output_stride + output_offset + head * FA_HD) / 4;
    Z4[base + lane] = numerator / denominator;
  }
}
