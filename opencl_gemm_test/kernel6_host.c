// Minimal host example for kernel6.cl, following rotation.c's setup sequence.
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK_ERROR(call) do { \
    cl_int error_ = (call); \
    if (error_ != CL_SUCCESS) { \
        fprintf(stderr, "Line %d: %s failed (%d)\n", __LINE__, #call, error_); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

// Match kernel6.cl's tile sizes. M/K/N are function and kernel arguments.
#define BM 32
#define BN 64
#define BK 16
#define TM 4
#define TN 4
#define NUM_THREADS ((BM * BN) / (TM * TN))

static char *get_source_code(const char *path, size_t *length) {
    FILE *file = fopen(path, "rb");
    if (!file) { perror(path); exit(EXIT_FAILURE); }
    if (fseek(file, 0, SEEK_END)) { perror(path); exit(EXIT_FAILURE); }
    long size = ftell(file);
    if (size < 0 || fseek(file, 0, SEEK_SET)) { perror(path); exit(EXIT_FAILURE); }
    char *source = malloc((size_t)size + 1);
    if (!source) { perror("malloc"); exit(EXIT_FAILURE); }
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
    if (error == CL_SUCCESS) return;
    size_t size;
    CHECK_ERROR(clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, NULL, &size));
    char *log = calloc(size + 1, 1);
    if (!log) { perror("calloc"); exit(EXIT_FAILURE); }
    CHECK_ERROR(clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, size, log, NULL));
    fprintf(stderr, "OpenCL build failed (%d):\n%s\n", error, log);
    free(log);
    exit(EXIT_FAILURE);
}

// A[M,K], B[K,N], bias[N] -> C[M,N] = GELU(A*B + bias).
// Like rotation.c, this teaching example exits immediately on an OpenCL error.
void run_kernel6(const float *A, const float *B, const float *bias, float *C,
                 int M, int K, int N) {
    if (M <= 0 || K <= 0 || N <= 0 || K % BK || N % BN) {
        fprintf(stderr, "Require M > 0, K > 0 divisible by %d, N > 0 divisible by %d\n", BK, BN);
        exit(EXIT_FAILURE);
    }
    cl_int err;

    // 1. Select the first platform and its first GPU.
    cl_platform_id platform;
    CHECK_ERROR(clGetPlatformIDs(1, &platform, NULL));
    cl_device_id device;
    CHECK_ERROR(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, NULL));

    // 2. Create context and an ordinary in-order command queue.
    cl_context context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
    CHECK_ERROR(err);
    cl_command_queue queue = clCreateCommandQueueWithProperties(context, device, NULL, &err);
    CHECK_ERROR(err);

    // 3. Load and compile kernel6.cl.
    // For B stored as [N,K], select "kernel6_transposed_b.cl" instead.
    size_t source_size;
    char *source = get_source_code("kernel6.cl", &source_size);
    const char *source_pointer = source;
    cl_program program = clCreateProgramWithSource(context, 1, &source_pointer, &source_size, &err);
    CHECK_ERROR(err);
    err = clBuildProgram(program, 1, &device, "", NULL, NULL);
    build_error(program, device, err);

    // The course template usually supplies steps 1-3. Kernel-specific work:
    // 4. Create the kernel object. The function name inside kernel6.cl is "ffn".
    cl_kernel kernel = clCreateKernel(program, "ffn", &err);
    CHECK_ERROR(err);

    // 5. Allocate GPU buffers. Sizes are in bytes, not element counts.
    const size_t a_bytes = (size_t)M * K * sizeof(float);
    const size_t b_bytes = (size_t)K * N * sizeof(float);
    const size_t bias_bytes = (size_t)N * sizeof(float);
    const size_t c_bytes = (size_t)M * N * sizeof(float);
    cl_mem d_A = clCreateBuffer(context, CL_MEM_READ_ONLY, a_bytes, NULL, &err);
    CHECK_ERROR(err);
    cl_mem d_B = clCreateBuffer(context, CL_MEM_READ_ONLY, b_bytes, NULL, &err);
    CHECK_ERROR(err);
    cl_mem d_bias = clCreateBuffer(context, CL_MEM_READ_ONLY, bias_bytes, NULL, &err);
    CHECK_ERROR(err);
    cl_mem d_C = clCreateBuffer(context, CL_MEM_WRITE_ONLY, c_bytes, NULL, &err);
    CHECK_ERROR(err);

    // 6. Copy inputs from CPU to GPU. CL_TRUE makes each copy blocking.
    CHECK_ERROR(clEnqueueWriteBuffer(queue, d_A, CL_TRUE, 0, a_bytes, A, 0, NULL, NULL));
    CHECK_ERROR(clEnqueueWriteBuffer(queue, d_B, CL_TRUE, 0, b_bytes, B, 0, NULL, NULL));
    CHECK_ERROR(clEnqueueWriteBuffer(queue, d_bias, CL_TRUE, 0, bias_bytes, bias, 0, NULL, NULL));

    // 7. Set arguments in exactly the order of __kernel void ffn(...).
    const cl_int rows = M, inner = K, columns = N;
    CHECK_ERROR(clSetKernelArg(kernel, 0, sizeof(rows), &rows));
    CHECK_ERROR(clSetKernelArg(kernel, 1, sizeof(inner), &inner));
    CHECK_ERROR(clSetKernelArg(kernel, 2, sizeof(columns), &columns));
    CHECK_ERROR(clSetKernelArg(kernel, 3, sizeof(cl_mem), &d_A));
    CHECK_ERROR(clSetKernelArg(kernel, 4, sizeof(cl_mem), &d_B));
    CHECK_ERROR(clSetKernelArg(kernel, 5, sizeof(cl_mem), &d_bias));
    CHECK_ERROR(clSetKernelArg(kernel, 6, sizeof(cl_mem), &d_C));

    // 8. One group computes BM x BN outputs; each thread computes TM x TN.
    const size_t local[2] = {NUM_THREADS, 1};
    const size_t groups_m = ((size_t)M + BM - 1) / BM;
    const size_t groups_n = (size_t)N / BN;  // Validated above; no N-tail support.
    const size_t global[2] = {groups_m * local[0], groups_n * local[1]};

    // 9. Launch a 2D grid: group_id(0) selects rows, group_id(1) columns.
    CHECK_ERROR(clEnqueueNDRangeKernel(queue, kernel, 2, NULL, global, local, 0, NULL, NULL));

    // 10. Read the result. In-order queue + CL_TRUE also waits for the kernel.
    CHECK_ERROR(clEnqueueReadBuffer(queue, d_C, CL_TRUE, 0, c_bytes, C, 0, NULL, NULL));

    // 11. Release OpenCL resources. CPU input/output arrays belong to the caller.
    CHECK_ERROR(clReleaseMemObject(d_A));
    CHECK_ERROR(clReleaseMemObject(d_B));
    CHECK_ERROR(clReleaseMemObject(d_bias));
    CHECK_ERROR(clReleaseMemObject(d_C));
    CHECK_ERROR(clReleaseKernel(kernel));
    CHECK_ERROR(clReleaseProgram(program));
    CHECK_ERROR(clReleaseCommandQueue(queue));
    CHECK_ERROR(clReleaseContext(context));
    free(source);
}

// Tiny demo driver; the reusable host-side function is run_kernel6() above.
int main(void) {
    const int M = 100, K = 768, N = 3072;
    float *A = malloc((size_t)M * K * sizeof(float));
    float *B = malloc((size_t)K * N * sizeof(float));
    float *bias = malloc((size_t)N * sizeof(float));
    float *C = malloc((size_t)M * N * sizeof(float));
    if (!A || !B || !bias || !C) { fprintf(stderr, "Allocation failed\n"); exit(EXIT_FAILURE); }
    for (size_t i = 0; i < (size_t)M * K; ++i) A[i] = 1.0f / 32.0f;
    for (size_t i = 0; i < (size_t)K * N; ++i) B[i] = 1.0f / 64.0f;
    for (int i = 0; i < N; ++i) bias[i] = -1.0f / 8.0f;

    run_kernel6(A, B, bias, C, M, K, N);

    const float x = K * (1.0f / 32.0f) * (1.0f / 64.0f) - 1.0f / 8.0f;
    const float expected = 0.5f * x * (1.0f + erff(x * 0.70710678118f));
    int correct = 1;
    for (size_t i = 0; i < (size_t)M * N; ++i) {
        if (!isfinite(C[i]) || fabsf(C[i] - expected) > 1e-5f) { correct = 0; break; }
    }
    printf("C[0] = %.8f, expected = %.8f\n", C[0], expected);
    puts(correct ? "All outputs match." : "Output mismatch!");
    free(A); free(B); free(bias); free(C);
    return correct ? EXIT_SUCCESS : EXIT_FAILURE;
}
