// Scalar online-attention baseline for memorizing the algorithm, NOT performance.
// Replaces scores -> softmax -> context; projections stay separate.
// One work-item computes one query/head. No tiles, local memory, barriers or float4.
//
// Same seven arguments and QKV/Z layouts as the other FA samples.
// T>0, head width=64. Only normal float alignment is needed.
// NOTE: Launch EXACTLY heads*T work-items, with local_work_size=NULL.
// Do NOT reuse the *32 / *256 launch sizes from the other FA kernels.
#define NAIVE_HD 64

__kernel void attention_fa_naive(const int T,
                                 const int qkv_stride,
                                 const int projection_width,
                                 const int output_stride,
                                 const int output_offset,
                                 __global const float *QKV,
                                 __global float *Z) {
  const int row = get_global_id(0);
  const int head = row / T;
  const int query = row % T;
  __global const float *Q = QKV + query * qkv_stride + head * NAIVE_HD;

  // NOTE: Private mathematical accumulators, not a TM-by-TN GEMM register tile.
  float maximum = -INFINITY;
  float denominator = 0.0f;
  float numerator[NAIVE_HD] = {0.0f};

  for (int key = 0; key < T; ++key) {
    __global const float *K = QKV + key * qkv_stride + projection_width + head * NAIVE_HD;
    __global const float *V = K + projection_width;

    // 1. Naive scalar dot product for this query/key pair.
    float score = 0.0f;
    for (int d = 0; d < NAIVE_HD; ++d)
      score = fma(Q[d], K[d], score);
    score *= 0.125f; // 1/sqrt(64).

    // 2. Online softmax: put old and new contributions on the SAME exp scale.
    const float newMaximum = fmax(maximum, score);
    const float correction = exp(maximum - newMaximum);
    const float weight = exp(score - newMaximum);

    // 3. Update weighted-V numerator and softmax denominator.
    for (int d = 0; d < NAIVE_HD; ++d)
      numerator[d] = fma(weight, V[d], correction * numerator[d]);
    denominator = fma(correction, denominator, weight);
    maximum = newMaximum;
  }

  // 4. Normalize once, writing directly into this head's merged output columns.
  __global float *output = Z + query * output_stride + output_offset + head * NAIVE_HD;
  for (int d = 0; d < NAIVE_HD; ++d)
    output[d] = numerator[d] / denominator;
}
