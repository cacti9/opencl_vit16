// Stage 8: 64 lanes per attention row, up to four values per lane.
#define SMALL_SOFTMAX_THREADS 64
#define SMALL_SOFTMAX_VALUES ((T + SMALL_SOFTMAX_THREADS - 1) / SMALL_SOFTMAX_THREADS)

__kernel void softmax_rows_small(__global float *S) {
  const int lane = get_local_id(0);
  __local float scratch[SMALL_SOFTMAX_THREADS];
  S += get_group_id(0) * T;

  float maximum = -INFINITY;
  float values[SMALL_SOFTMAX_VALUES];
  for (int j = 0; j < SMALL_SOFTMAX_VALUES; ++j) {
    const int c = lane + j * SMALL_SOFTMAX_THREADS;
    values[j] = c < T ? S[c] : -INFINITY;
    maximum = fmax(maximum, values[j]);
  }
  scratch[lane] = maximum;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = SMALL_SOFTMAX_THREADS / 2; s; s /= 2) {
    if (lane < s) scratch[lane] = fmax(scratch[lane], scratch[lane + s]);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  maximum = scratch[0];
  barrier(CLK_LOCAL_MEM_FENCE);  // Read the maximum before reusing scratch.

  float sum = 0.0f;
  for (int j = 0; j < SMALL_SOFTMAX_VALUES; ++j) {
    values[j] = exp(values[j] - maximum);  // Masked positions contribute zero.
    sum += values[j];
  }
  scratch[lane] = sum;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = SMALL_SOFTMAX_THREADS / 2; s; s /= 2) {
    if (lane < s) scratch[lane] += scratch[lane + s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  sum = scratch[0];
  for (int j = 0; j < SMALL_SOFTMAX_VALUES; ++j) {
    const int c = lane + j * SMALL_SOFTMAX_THREADS;
    if (c < T) S[c] = values[j] / sum;
  }
}
