// Shared dimensions and unchanged row softmax for Stages 0-3.
#define VIT_EARLY_STAGE
#define HD 64
#define T 197
#define D 768  // projection width and merged-output row stride
#define QKV_DIM (3 * D)  // packed-QKV token-row stride
#define SOFTMAX_THREADS 256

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
