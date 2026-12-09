// Multi-query, tiled FlashAttention-style core. FP32, OpenCL 1.2, HD=64.
// Replaces scores -> softmax_rows -> context, NOT the linear projections.
// NOTE: A performance-oriented sample, not a tuned/vendor FlashAttention implementation.
// Eight queries share each cooperatively loaded K/V block; no global T-by-T matrix.
// No GELU, dropout or causal mask. Never return early for a partial query tile.
//
// Same argument order and QKV/Z layouts as attention_fa in kernel_fa.cl.
// QKV/Z bases need 16-byte alignment; strides/offsets must be multiples of 4.
// T>0. Requires a 256-thread work-group and about 20.25 KiB of local storage.
// Launch 1D: local=256, global=heads*ceil(T/8)*256.
// Host arguments: T, qkv_stride, projection_width, output_stride, output_offset, QKV, Z.
#define FAT_HD 64
#define FAT_QUERIES 8
#define FAT_LANES 32
#define FAT_KEYS FAT_LANES // One score per lane in each query's row group.
#define FAT_THREADS (FAT_QUERIES * FAT_LANES)
#define FAT_VECTORS (FAT_HD / 4)
#define FAT_K_PITCH (FAT_KEYS + 1)

__attribute__((reqd_work_group_size(FAT_THREADS, 1, 1)))
__kernel void attention_fa_tiled(const int T,
                                 const int qkv_stride,
                                 const int projection_width,
                                 const int output_stride,
                                 const int output_offset,
                                 __global const float *QKV,
                                 __global float *Z) {
  const int threadId = get_local_id(0);
  const int queryRow = threadId / FAT_LANES;
  const int lane = threadId % FAT_LANES;
  const int groupsPerHead = (T + FAT_QUERIES - 1) / FAT_QUERIES;
  const int head = get_group_id(0) / groupsPerHead;
  const int queryStart = (get_group_id(0) % groupsPerHead) * FAT_QUERIES;
  const int query = queryStart + queryRow;
  const int validQuery = query < T;
  const int rowBase = queryRow * FAT_LANES;
  __global const float4 *QKV4 = (__global const float4 *)QKV;
  __global float4 *Z4 = (__global float4 *)Z;

  __local float4 query4[FAT_QUERIES * FAT_VECTORS];
  // NOTE: K is transposed by float4 chunks; +1 padding reduces bank conflicts.
  __local float4 key4[FAT_VECTORS * FAT_K_PITCH];
  __local float4 value4[FAT_KEYS * FAT_VECTORS];
  __local float weights[FAT_QUERIES * FAT_KEYS];
  __local float scratch[FAT_THREADS];

  for (int index = threadId; index < FAT_QUERIES * FAT_VECTORS; index += FAT_THREADS) {
    const int q = queryStart + index / FAT_VECTORS;
    const int d = index % FAT_VECTORS;
    float4 value = (float4)(0.0f);
    if (q < T) value = QKV4[(q * qkv_stride + head * FAT_HD) / 4 + d];
    query4[index] = value;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // NOTE: Each logical 32-lane row group maintains independent online-softmax state.
  // No subgroup extensions are used: reductions synchronize the whole work-group.
  float maximum = -INFINITY;
  float denominator = 0.0f;
  float4 numerator = (float4)(0.0f);

  for (int keyStart = 0; keyStart < T; keyStart += FAT_KEYS) {
    // 1. All queries share this K/V tile instead of rereading it per query.
    for (int index = threadId; index < FAT_KEYS * FAT_VECTORS; index += FAT_THREADS) {
      const int keyRow = index / FAT_VECTORS;
      const int d = index % FAT_VECTORS;
      const int key = keyStart + keyRow;
      float4 k = (float4)(0.0f), v = (float4)(0.0f);
      if (key < T) {
        const int base = (key * qkv_stride + head * FAT_HD) / 4 + d;
        k = QKV4[base + projection_width / 4];
        v = QKV4[base + 2 * (projection_width / 4)];
      }
      key4[d * FAT_K_PITCH + keyRow] = k;
      value4[index] = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 2. Each row's 32 lanes calculate one score per key.
    const int key = keyStart + lane;
    float score = -INFINITY;
    if (validQuery && key < T) {
      score = 0.0f;
      for (int d = 0; d < FAT_VECTORS; ++d) {
        const float4 q = query4[queryRow * FAT_VECTORS + d];
        const float4 k = key4[d * FAT_K_PITCH + lane];
        score = fma(q.x, k.x, score);
        score = fma(q.y, k.y, score);
        score = fma(q.z, k.z, score);
        score = fma(q.w, k.w, score);
      }
      score *= 0.125f;
    }
    scratch[threadId] = score;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = FAT_LANES / 2; stride > 0; stride /= 2) {
      if (lane < stride)
        scratch[threadId] = fmax(scratch[threadId], scratch[threadId + stride]);
      barrier(CLK_LOCAL_MEM_FENCE);
    }

    // NOTE: Invalid query rows still synchronize; avoid -inf-(-inf) in their state.
    const float newMaximum = validQuery ? fmax(maximum, scratch[rowBase]) : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE); // Everyone captures the maximum before scratch reuse.
    const float correction = validQuery ? exp(maximum - newMaximum) : 0.0f;
    const float weight = validQuery && key < T ? exp(score - newMaximum) : 0.0f;
    weights[queryRow * FAT_KEYS + lane] = weight;
    scratch[threadId] = weight;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = FAT_LANES / 2; stride > 0; stride /= 2) {
      if (lane < stride) scratch[threadId] += scratch[threadId + stride];
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    denominator = fma(correction, denominator, scratch[rowBase]);

    // 3. Rescale this query's old numerator and accumulate Ptile * Vtile.
    if (validQuery && lane < FAT_VECTORS) {
      numerator *= correction;
      const int count = min(FAT_KEYS, T - keyStart);
      for (int j = 0; j < count; ++j) {
        const float4 value = value4[j * FAT_VECTORS + lane];
        const float weight_j = weights[queryRow * FAT_KEYS + j];
        numerator = fma((float4)(weight_j), value, numerator);
      }
    }
    maximum = newMaximum;
    // NOTE: No work-item may load the next tile while another still uses this one.
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if (validQuery && lane < FAT_VECTORS) {
    const int base = (query * output_stride + output_offset + head * FAT_HD) / 4;
    Z4[base + lane] = numerator / denominator;
  }
}
