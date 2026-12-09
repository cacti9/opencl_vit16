// Study host code modeled on the supplied FFN_opencl.c, NOT a benchmark.
// Combined QKV weights/biases [Wq;Wk;Wv], [bq;bk;bv] + output projection.
// One call processes one image [197,768], just like the given FFN batch loop.
#define CL_TARGET_OPENCL_VERSION 120
#include "Common.h"
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK_ERROR(call)                                                      \
  do {                                                                         \
    cl_int error_ = (call);                                                    \
    if (error_ != CL_SUCCESS) {                                                \
      fprintf(stderr, "Line %d: %s failed (%d)\n", __LINE__, #call, error_);   \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

// -------------------------------------------------------------------------
// Usually PROVIDED: source loading, build log, and OpenCL initialization.
// -------------------------------------------------------------------------
static char *get_source_code(const char *path, size_t *length) {
  FILE *file = fopen(path, "rb");
  if (!file) {
    perror(path);
    exit(EXIT_FAILURE);
  }
  if (fseek(file, 0, SEEK_END)) {
    perror(path);
    exit(EXIT_FAILURE);
  }
  long size = ftell(file);
  if (size < 0 || fseek(file, 0, SEEK_SET)) {
    perror(path);
    exit(EXIT_FAILURE);
  }
  char *source = malloc((size_t)size + 1);
  if (!source) {
    perror("malloc");
    exit(EXIT_FAILURE);
  }
  if (fread(source, 1, (size_t)size, file) != (size_t)size) {
    fprintf(stderr, "Could not read %s\n", path);
    exit(EXIT_FAILURE);
  }
  fclose(file);
  source[size] = '\0';
  *length = (size_t)size;
  return source;
}

static void build_error(cl_program program, cl_device_id device, cl_int error) {
  if (error == CL_SUCCESS)
    return;
  size_t size;
  CHECK_ERROR(clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0,
                                    NULL, &size));
  char *log = calloc(size + 1, 1);
  if (!log) {
    perror("calloc");
    exit(EXIT_FAILURE);
  }
  CHECK_ERROR(clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, size,
                                    log, NULL));
  fprintf(stderr, "Build failed (%d):\n%s\n", error, log);
  free(log);
  exit(EXIT_FAILURE);
}

static void attention_init(cl_context *context, cl_command_queue *queue,
                           cl_program *program) {
  cl_int err;
  cl_platform_id platform;
  cl_device_id device;
  CHECK_ERROR(clGetPlatformIDs(1, &platform, NULL));
  CHECK_ERROR(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, NULL));
  *context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
  CHECK_ERROR(err);
  // In-order queue: commands automatically execute in the order enqueued.
  *queue = clCreateCommandQueue(*context, device, 0, &err);
  CHECK_ERROR(err);
  size_t source_size;
  char *source = get_source_code("kernel_merge.cl", &source_size);
  const char *source_pointer = source;
  *program = clCreateProgramWithSource(*context, 1, &source_pointer,
                                       &source_size, &err);
  CHECK_ERROR(err);
  err = clBuildProgram(*program, 1, &device, NULL, NULL, NULL);
  build_error(*program, device, err);
  free(source);
}

//   buffer_in       [197,768]
//                       │
//                       │ linear_bias: X × Wqkvᵀ + bqkv
//                       ▼
//   buffer_qkv      [197,2304] = [ Q | K | V ]
//                       │
//                       │ logical head views: each Qh/Kh/Vh is [197,64]
//                       │ scores: Qh × Khᵀ / 8
//                       ▼
//   buffer_scores   [12,197,197]
//                       │
//                       │ row softmax, in place
//                       ▼
//   probabilities   [12,197,197]
//                       │
//                       │ context: Ph × Vh, directly concatenate heads
//                       ▼
//   buffer_context  [197,768]
//                       │
//                       │ linear_bias: Z × Woᵀ + bo
//                       ▼
//   buffer_out      [197,768]
//
// -------------------------------------------------------------------------
// Likely STUDENT WORK: fill this function and the .cl kernels.
// This function works with this folder's existing kernel.cl.
// No main: the given test harness would call this once per image.
// -------------------------------------------------------------------------
void attention_block_opencl(float *input, float *output, Network qkv_weight,
                            Network qkv_bias, Network out_weight,
                            Network out_bias) {
  // 1. Constants: T/D/QKV_DIM must match the fixed definitions in kernel.cl.
  // Caller supplies valid pointers and correctly sized arrays.
  const cl_int T = 197, D = 768, HEADS = 12, QKV_DIM = 3 * D;
  const cl_int BM = 32, BN = 64, NUM_THREADS = 128;
  const cl_int SOFTMAX_THREADS = 256;
  const size_t matrix_elements = (size_t)D * D;
  const size_t bias_elements = (size_t)D;

  // 2. OpenCL setup. QKV is already concatenated; no CPU packing/transpose.
  // qkv_weight = [Wq; Wk; Wv], [2304,768]; qkv_bias = [bq; bk; bv], [2304].
  cl_int err;
  cl_context context;
  cl_command_queue queue;
  cl_program program;
  attention_init(&context, &queue, &program);

  // 3. Create kernels. QKV and output use the SAME linear kernel function.
  cl_kernel kernel_qkv = clCreateKernel(program, "linear_bias", &err);
  CHECK_ERROR(err);
  cl_kernel kernel_scores = clCreateKernel(program, "scores", &err);
  CHECK_ERROR(err);
  cl_kernel kernel_softmax = clCreateKernel(program, "softmax_rows", &err);
  CHECK_ERROR(err);
  cl_kernel kernel_context = clCreateKernel(program, "context", &err);
  CHECK_ERROR(err);
  cl_kernel kernel_out = clCreateKernel(program, "linear_bias", &err);
  CHECK_ERROR(err);

  // 4. Allocate buffers and upload input/weights. Network.size counts FLOATS.
  const size_t io_bytes = (size_t)T * D * sizeof(float);
  const size_t qkv_bytes = (size_t)T * QKV_DIM * sizeof(float);
  const size_t scores_bytes = (size_t)HEADS * T * T * sizeof(float);
  cl_mem buffer_in = clCreateBuffer(
      context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, io_bytes, input, &err);
  CHECK_ERROR(err);
  cl_mem buffer_wqkv = clCreateBuffer(
      context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
      3 * matrix_elements * sizeof(float), qkv_weight.data, &err);
  CHECK_ERROR(err);
  cl_mem buffer_bqkv =
      clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                     3 * bias_elements * sizeof(float), qkv_bias.data, &err);
  CHECK_ERROR(err);
  cl_mem buffer_wo =
      clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                     matrix_elements * sizeof(float), out_weight.data, &err);
  CHECK_ERROR(err);
  cl_mem buffer_bo =
      clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                     bias_elements * sizeof(float), out_bias.data, &err);
  CHECK_ERROR(err);
  cl_mem buffer_qkv =
      clCreateBuffer(context, CL_MEM_READ_WRITE, qkv_bytes, NULL, &err);
  CHECK_ERROR(err);
  // Scores are overwritten IN PLACE by softmax probabilities.
  cl_mem buffer_scores =
      clCreateBuffer(context, CL_MEM_READ_WRITE, scores_bytes, NULL, &err);
  CHECK_ERROR(err);
  cl_mem buffer_context =
      clCreateBuffer(context, CL_MEM_READ_WRITE, io_bytes, NULL, &err);
  CHECK_ERROR(err);
  cl_mem buffer_out =
      clCreateBuffer(context, CL_MEM_WRITE_ONLY, io_bytes, NULL, &err);
  CHECK_ERROR(err);

  // 5. Set arguments in the exact order of each kernel prototype.
  // linear_bias(M,K,N,A,B,bias,C): [T,D] -> [T,3D].
  CHECK_ERROR(clSetKernelArg(kernel_qkv, 0, sizeof(T), &T));
  CHECK_ERROR(clSetKernelArg(kernel_qkv, 1, sizeof(D), &D));
  CHECK_ERROR(clSetKernelArg(kernel_qkv, 2, sizeof(QKV_DIM), &QKV_DIM));
  CHECK_ERROR(clSetKernelArg(kernel_qkv, 3, sizeof(cl_mem), &buffer_in));
  CHECK_ERROR(clSetKernelArg(kernel_qkv, 4, sizeof(cl_mem), &buffer_wqkv));
  CHECK_ERROR(clSetKernelArg(kernel_qkv, 5, sizeof(cl_mem), &buffer_bqkv));
  CHECK_ERROR(clSetKernelArg(kernel_qkv, 6, sizeof(cl_mem), &buffer_qkv));

  // scores(QKV,S): T=197, width=D=768, row stride=QKV_DIM=2304 are fixed.
  CHECK_ERROR(clSetKernelArg(kernel_scores, 0, sizeof(cl_mem), &buffer_qkv));
  CHECK_ERROR(clSetKernelArg(kernel_scores, 1, sizeof(cl_mem), &buffer_scores));

  // softmax_rows(S): [heads,T,T] -> probabilities in the same buffer.
  CHECK_ERROR(
      clSetKernelArg(kernel_softmax, 0, sizeof(cl_mem), &buffer_scores));

  // context(QKV,P,Z): fixed dimensions and output stride D=768, offset 0.
  CHECK_ERROR(clSetKernelArg(kernel_context, 0, sizeof(cl_mem), &buffer_qkv));
  CHECK_ERROR(
      clSetKernelArg(kernel_context, 1, sizeof(cl_mem), &buffer_scores));
  CHECK_ERROR(
      clSetKernelArg(kernel_context, 2, sizeof(cl_mem), &buffer_context));

  // linear_bias(M,K,N,A,B,bias,C): merged [T,D] -> final [T,D].
  CHECK_ERROR(clSetKernelArg(kernel_out, 0, sizeof(T), &T));
  CHECK_ERROR(clSetKernelArg(kernel_out, 1, sizeof(D), &D));
  CHECK_ERROR(clSetKernelArg(kernel_out, 2, sizeof(D), &D));
  CHECK_ERROR(clSetKernelArg(kernel_out, 3, sizeof(cl_mem), &buffer_context));
  CHECK_ERROR(clSetKernelArg(kernel_out, 4, sizeof(cl_mem), &buffer_wo));
  CHECK_ERROR(clSetKernelArg(kernel_out, 5, sizeof(cl_mem), &buffer_bo));
  CHECK_ERROR(clSetKernelArg(kernel_out, 6, sizeof(cl_mem), &buffer_out));

  // 6. Work sizes. Group IDs 0/1 select row/column tiles; group ID 2 is head.
  const size_t row_groups = ((size_t)T + BM - 1) / BM;
  const size_t local_linear[2] = {NUM_THREADS, 1};
  const size_t global_qkv[2] = {row_groups * NUM_THREADS, (size_t)QKV_DIM / BN};
  const size_t global_out[2] = {row_groups * NUM_THREADS, (size_t)D / BN};
  const size_t local_attention[3] = {NUM_THREADS, 1, 1};
  const size_t global_scores[3] = {row_groups * NUM_THREADS,
                                   ((size_t)T + BN - 1) / BN, HEADS};
  const size_t global_context[3] = {row_groups * NUM_THREADS, 1, HEADS};
  const size_t local_softmax[1] = {SOFTMAX_THREADS};
  const size_t global_softmax[1] = {(size_t)HEADS * T * SOFTMAX_THREADS};

  // 7. Five launches on ONE in-order queue. No events or waits between stages.
  CHECK_ERROR(clEnqueueNDRangeKernel(queue, kernel_qkv, 2, NULL, global_qkv,
                                     local_linear, 0, NULL, NULL));
  CHECK_ERROR(clEnqueueNDRangeKernel(queue, kernel_scores, 3, NULL,
                                     global_scores, local_attention, 0, NULL,
                                     NULL));
  CHECK_ERROR(clEnqueueNDRangeKernel(queue, kernel_softmax, 1, NULL,
                                     global_softmax, local_softmax, 0, NULL,
                                     NULL));
  CHECK_ERROR(clEnqueueNDRangeKernel(queue, kernel_context, 3, NULL,
                                     global_context, local_attention, 0, NULL,
                                     NULL));
  CHECK_ERROR(clEnqueueNDRangeKernel(queue, kernel_out, 2, NULL, global_out,
                                     local_linear, 0, NULL, NULL));

  // 8. Blocking read waits for ALL preceding commands and returns output to
  // CPU.
  CHECK_ERROR(clEnqueueReadBuffer(queue, buffer_out, CL_TRUE, 0, io_bytes,
                                  output, 0, NULL, NULL));

  // 9. Release what this call created. Caller owns input/output/Network data.
  CHECK_ERROR(clReleaseMemObject(buffer_in));
  CHECK_ERROR(clReleaseMemObject(buffer_wqkv));
  CHECK_ERROR(clReleaseMemObject(buffer_bqkv));
  CHECK_ERROR(clReleaseMemObject(buffer_wo));
  CHECK_ERROR(clReleaseMemObject(buffer_bo));
  CHECK_ERROR(clReleaseMemObject(buffer_qkv));
  CHECK_ERROR(clReleaseMemObject(buffer_scores));
  CHECK_ERROR(clReleaseMemObject(buffer_context));
  CHECK_ERROR(clReleaseMemObject(buffer_out));
  CHECK_ERROR(clReleaseKernel(kernel_qkv));
  CHECK_ERROR(clReleaseKernel(kernel_scores));
  CHECK_ERROR(clReleaseKernel(kernel_softmax));
  CHECK_ERROR(clReleaseKernel(kernel_context));
  CHECK_ERROR(clReleaseKernel(kernel_out));
  CHECK_ERROR(clReleaseProgram(program));
  CHECK_ERROR(clReleaseCommandQueue(queue));
  CHECK_ERROR(clReleaseContext(context));
}
