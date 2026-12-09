// Compare fixed/runtime K/N, or B[K,N] vs B[N,K]; tile sizes stay compile-time.
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define VARIANTS 2
#define BM 32
#define BN 64
#define BK 16
#define THREADS 128
#define WARMUPS 100
#define CL_CHECK(call) do { \
    cl_int status_ = (call); \
    if (status_ != CL_SUCCESS) { \
        fprintf(stderr, "%s:%d: %s returned %d\n", __FILE__, __LINE__, #call, status_); \
        goto cleanup; \
    } \
} while (0)

static char *read_source(const char *path) {
    FILE *file = fopen(path, "rb");
    if (!file) { perror(path); return NULL; }
    if (fseek(file, 0, SEEK_END)) { fclose(file); return NULL; }
    long length = ftell(file);
    if (length < 0 || fseek(file, 0, SEEK_SET)) { fclose(file); return NULL; }
    char *source = malloc((size_t)length + 1);
    if (!source) { fclose(file); return NULL; }
    size_t got = fread(source, 1, (size_t)length, file);
    fclose(file);
    if (got != (size_t)length) { free(source); return NULL; }
    source[got] = '\0';
    return source;
}

// For optional non-default shapes, specialize only the baseline's #defines.
// The on-disk study kernel is never edited. Runtime dimensions use no -D flags.
static char *replace_once(char *source, const char *old, const char *replacement) {
    char *match = strstr(source, old);
    if (!match || strstr(match + strlen(old), old)) {
        fprintf(stderr, "Expected exactly one occurrence of: %s", old);
        free(source);
        return NULL;
    }
    size_t prefix = (size_t)(match - source), suffix = strlen(match + strlen(old));
    char *copy = malloc(prefix + strlen(replacement) + suffix + 1);
    if (copy) {
        memcpy(copy, source, prefix);
        memcpy(copy + prefix, replacement, strlen(replacement));
        memcpy(copy + prefix + strlen(replacement), match + strlen(old), suffix + 1);
    }
    free(source);
    return copy;
}

static long parse_number(const char *text, long minimum, long maximum) {
    char *end;
    errno = 0;
    long value = strtol(text, &end, 10);
    return errno || end == text || *end || value < minimum || value > maximum ? -1 : value;
}

static float random_float(uint32_t *state) {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    return ((float)(*state >> 8) / 16777216.0f - 0.5f) * 0.5f;
}

static int compare_double(const void *left, const void *right) {
    double a = *(const double *)left, b = *(const double *)right;
    return (a > b) - (a < b);
}

// NVIDIA's returned program binary is PTX on the tested driver, not final SASS.
static int save_binary(cl_program program, const char *directory, const char *name) {
    size_t size;
    if (clGetProgramInfo(program, CL_PROGRAM_BINARY_SIZES, sizeof(size), &size, NULL)) return -1;
    unsigned char *binary = malloc(size);
    if (!binary) return -1;
    cl_int err = clGetProgramInfo(program, CL_PROGRAM_BINARIES, sizeof(binary), &binary, NULL);
    if (err) { free(binary); return -1; }
    char path[4096];
    int length = snprintf(path, sizeof(path), "%s/%s.bin", directory, name);
    FILE *file = length > 0 && (size_t)length < sizeof(path) ? fopen(path, "wb") : NULL;
    if (!file) { perror("Saving program binary"); free(binary); return -1; }
    size_t written = fwrite(binary, 1, size, file);
    int close_error = fclose(file);
    free(binary);
    return written == size && close_error == 0 ? 0 : -1;
}

int main(int argc, char **argv) {
    const int b_layout = argc > 1 && strcmp(argv[1], "--b-layout") == 0;
    const int first = b_layout ? 2 : 1, count = argc - first;
    long device_index = count > 0 ? parse_number(argv[first], 0, 63) : 0;
    long rows = count > 1 ? parse_number(argv[first + 1], 1, 8192) : 512;
    long iterations = count > 2 ? parse_number(argv[first + 2], 10, 10000) : 1000;
    long k_value = count > 3 ? parse_number(argv[first + 3], BK, 16384) : 768;
    long n_value = count > 4 ? parse_number(argv[first + 4], BN, 16384) : 3072;
    const char *artifact_dir = count > 5 ? argv[first + 5] : NULL;
    if (count > 6 || device_index < 0 || rows < 0 || iterations < 0 ||
        k_value < 0 || n_value < 0 || k_value % BK || n_value % BN) {
        fprintf(stderr, "Usage: %s [--b-layout] [GPU index] [M:1..8192] [runs:10..10000] [K:multiple of 16] [N:multiple of 64] [existing artifact directory]\n", argv[0]);
        fprintf(stderr, "Defaults: GPU=0, M=512, runs=1000, K=768, N=3072; K/N <= 16384.\n");
        return EXIT_FAILURE;
    }
    const cl_int m = (cl_int)rows, k = (cl_int)k_value, n = (cl_int)n_value;
    const size_t elements = (size_t)m * n;
    const size_t padded_rows = ((size_t)m + BM - 1) / BM * BM;
    const size_t output_bytes = padded_rows * n * sizeof(float);
    const size_t sizes[4] = {(size_t)m * k * sizeof(float),
                            (size_t)k * n * sizeof(float), (size_t)n * sizeof(float), output_bytes};
    const size_t local[2] = {THREADS, 1};
    const size_t global[2] = {padded_rows / BM * THREADS, (size_t)n / BN};
    const char *names[VARIANTS] = {b_layout ? "B_KN" : "fixed_KN", b_layout ? "B_NK" : "runtime_KN"};
    const char *paths[VARIANTS] = {b_layout ? "kernel6.cl" : "kernel6_fixed.cl",
                                 b_layout ? "kernel6_transposed_b.cl" : "kernel6.cl"};
    int result = EXIT_FAILURE;
    cl_int err;
    cl_context context = NULL;
    cl_command_queue queue = NULL;
    cl_program programs[VARIANTS] = {NULL};
    cl_kernel kernels[VARIANTS] = {NULL};
    cl_mem buffers[4] = {NULL};
    cl_mem buffer_b_nk = NULL;
    cl_event *events = NULL;
    float *a = NULL, *b = NULL, *bias = NULL, *reference = NULL, *output = NULL;
    float *b_nk = NULL;
    double *times = NULL;

    cl_platform_id platforms[16];
    cl_uint platform_count;
    CL_CHECK(clGetPlatformIDs(16, platforms, &platform_count));
    cl_device_id devices[64];
    cl_uint device_count = 0;
    for (cl_uint p = 0; p < platform_count && p < 16; ++p) {
        cl_device_id found[64];
        cl_uint count = 0;
        err = clGetDeviceIDs(platforms[p], CL_DEVICE_TYPE_GPU, 64, found, &count);
        if (err == CL_DEVICE_NOT_FOUND) continue;
        CL_CHECK(err);
        for (cl_uint d = 0; d < count && d < 64 && device_count < 64; ++d)
            devices[device_count++] = found[d];
    }
    if (device_index >= device_count) {
        fprintf(stderr, "GPU index %ld unavailable (%u GPUs found).\n", device_index, device_count);
        goto cleanup;
    }
    cl_device_id device = devices[device_index];
    char device_name[256], driver[256], vendor[256];
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(device_name), device_name, NULL));
    CL_CHECK(clGetDeviceInfo(device, CL_DRIVER_VERSION, sizeof(driver), driver, NULL));
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_VENDOR, sizeof(vendor), vendor, NULL));
    printf("GPU %ld: %s | driver %s\nM=%d, K=%d, N=%d | local=(128,1), warmup=%d, runs=%ld\n",
           device_index, device_name, driver, m, k, n, WARMUPS, iterations);
    puts(b_layout ? "Only B storage/loading differs: [K,N] vs [N,K]; both kernels use runtime M/K/N."
                  : "Only K/N specialization differs: definitions vs runtime arguments.");
    puts("Both: BM=32, BN=64, BK=16, TM=TN=4, bias + erf GELU, no fast-math.");
    fflush(stdout);
    context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
    CL_CHECK(err);
    queue = clCreateCommandQueue(context, device, CL_QUEUE_PROFILING_ENABLE, &err);
    CL_CHECK(err);

    for (int v = 0; v < VARIANTS; ++v) {
        char *source = read_source(paths[v]);
        if (!source) goto cleanup;
        if (!b_layout && v == 0) {
            char definition[64];
            snprintf(definition, sizeof(definition), "#define K %d\n", k);
            source = replace_once(source, "#define K 768\n", definition);
            if (!source) goto cleanup;
            snprintf(definition, sizeof(definition), "#define N %d\n", n);
            source = replace_once(source, "#define N 3072\n", definition);
            if (!source) goto cleanup;
        }
        const char *text = source;
        programs[v] = clCreateProgramWithSource(context, 1, &text, NULL, &err);
        free(source);
        CL_CHECK(err);
        const char *options = strstr(vendor, "NVIDIA") ? "-cl-nv-verbose" : "";
        err = clBuildProgram(programs[v], 1, &device, options, NULL, NULL);
        size_t log_size = 0;
        CL_CHECK(clGetProgramBuildInfo(programs[v], device, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size));
        char *log = calloc(log_size + 1, 1);
        if (!log) goto cleanup;
        cl_int log_error = clGetProgramBuildInfo(programs[v], device, CL_PROGRAM_BUILD_LOG,
                                                log_size, log, NULL);
        if (err != CL_SUCCESS || (log_error == CL_SUCCESS && log[strspn(log, " \t\r\n")]))
            fprintf(stderr, "[%s build log]\n%s\n", names[v], log);
        free(log);
        CL_CHECK(err);
        kernels[v] = clCreateKernel(programs[v], "ffn", &err);
        CL_CHECK(err);
        size_t max_group;
        cl_ulong shared_bytes, private_bytes;
        CL_CHECK(clGetKernelWorkGroupInfo(kernels[v], device, CL_KERNEL_WORK_GROUP_SIZE,
                                         sizeof(max_group), &max_group, NULL));
        CL_CHECK(clGetKernelWorkGroupInfo(kernels[v], device, CL_KERNEL_LOCAL_MEM_SIZE,
                                         sizeof(shared_bytes), &shared_bytes, NULL));
        CL_CHECK(clGetKernelWorkGroupInfo(kernels[v], device, CL_KERNEL_PRIVATE_MEM_SIZE,
                                         sizeof(private_bytes), &private_bytes, NULL));
        printf("  %s: max work-group=%zu, shared=%llu, private=%llu bytes\n", names[v], max_group,
               (unsigned long long)shared_bytes, (unsigned long long)private_bytes);
        if (max_group < THREADS) { fprintf(stderr, "128-thread group unsupported\n"); goto cleanup; }
        if (artifact_dir && save_binary(programs[v], artifact_dir, names[v])) goto cleanup;
    }

    a = malloc(sizes[0]); b = malloc(sizes[1]); bias = malloc(sizes[2]);
    reference = malloc(elements * sizeof(float)); output = malloc(output_bytes);
    if (b_layout) b_nk = malloc(sizes[1]);
    events = calloc((size_t)iterations * VARIANTS, sizeof(*events));
    times = malloc((size_t)iterations * VARIANTS * sizeof(*times));
    if (!a || !b || !bias || !reference || !output || !events || !times || (b_layout && !b_nk)) {
        fprintf(stderr, "Host allocation failed\n"); goto cleanup;
    }
    uint32_t state = 123456789;
    for (size_t i = 0; i < sizes[0] / sizeof(float); ++i) a[i] = random_float(&state);
    state = 987654321;
    for (size_t i = 0; i < sizes[1] / sizeof(float); ++i) b[i] = random_float(&state);
    for (int i = 0; i < n; ++i) bias[i] = random_float(&state);
    // Equivalent weights in two layouts, prepared outside the timed region.
    if (b_layout)
        for (int col = 0; col < n; ++col)
            for (int dot = 0; dot < k; ++dot)
                b_nk[(size_t)col * k + dot] = b[(size_t)dot * n + col];
    void *hosts[4] = {a, b, bias, NULL};
    for (int i = 0; i < 4; ++i) {
        buffers[i] = clCreateBuffer(context, i < 3 ? CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR : CL_MEM_WRITE_ONLY,
                                    sizes[i], hosts[i], &err);
        CL_CHECK(err);
    }
    if (b_layout) {
        buffer_b_nk = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizes[1], b_nk, &err);
        CL_CHECK(err);
    }
    for (int v = 0; v < VARIANTS; ++v) {
        CL_CHECK(clSetKernelArg(kernels[v], 0, sizeof(m), &m));
        const cl_uint first_buffer = !b_layout && v == 0 ? 1 : 3;
        if (first_buffer == 3) {
            CL_CHECK(clSetKernelArg(kernels[v], 1, sizeof(k), &k));
            CL_CHECK(clSetKernelArg(kernels[v], 2, sizeof(n), &n));
        }
        cl_mem arguments[4] = {buffers[0], b_layout && v == 1 ? buffer_b_nk : buffers[1],
                               buffers[2], buffers[3]};
        for (int i = 0; i < 4; ++i)
            CL_CHECK(clSetKernelArg(kernels[v], first_buffer + (cl_uint)i, sizeof(cl_mem), &arguments[i]));
    }

    for (int v = 0; v < VARIANTS; ++v) {
        // NaNs detect missing stores and writes into the padded rows beyond M.
        const cl_uint sentinel = 0x7fc00000u;
        CL_CHECK(clEnqueueFillBuffer(queue, buffers[3], &sentinel, sizeof(sentinel), 0, output_bytes, 0, NULL, NULL));
        CL_CHECK(clEnqueueNDRangeKernel(queue, kernels[v], 2, NULL, global, local, 0, NULL, NULL));
        CL_CHECK(clEnqueueReadBuffer(queue, buffers[3], CL_TRUE, 0, output_bytes, output, 0, NULL, NULL));
        double max_diff = 0;
        for (size_t i = 0; i < elements; ++i) {
            if (!isfinite(output[i])) {
                fprintf(stderr, "%s: non-finite/unwritten output at %zu\n", names[v], i); goto cleanup;
            }
            if (v == 0) reference[i] = output[i];
            double diff = fabs((double)output[i] - reference[i]);
            if (diff > max_diff) max_diff = diff;
            if (diff > 1e-5 * (1 + fabs(reference[i]))) {
                fprintf(stderr, "Kernels disagree at %zu: %.9g vs %.9g\n", i, reference[i], output[i]); goto cleanup;
            }
        }
        for (size_t i = elements; i < output_bytes / sizeof(float); ++i)
            if (!isnan(output[i])) { fprintf(stderr, "%s wrote beyond M\n", names[v]); goto cleanup; }
        double max_cpu_diff = 0;
        for (size_t sample = 0; sample < 66; ++sample) {
            size_t row = sample == 65 ? (size_t)m - 1 : sample * 37 % (size_t)m;
            size_t col = sample == 65 ? (size_t)n - 1 : sample * 53 % (size_t)n;
            double sum = 0;
            for (int dot = 0; dot < k; ++dot) sum += (double)a[row * k + dot] * b[(size_t)dot * n + col];
            sum += bias[col];
            double expected = 0.5 * sum * (1.0 + erf(sum * 0.70710678118));
            double diff = fabs(output[row * n + col] - expected);
            if (diff > max_cpu_diff) max_cpu_diff = diff;
            if (diff > 1e-5 * (1 + fabs(expected))) {
                fprintf(stderr, "%s CPU validation failed at (%zu,%zu): %g\n", names[v], row, col, diff); goto cleanup;
            }
        }
        printf("  %s: max abs diff vs %s=%.9g; CPU (66 samples) max error=%.9g; row guard OK\n",
               names[v], names[0], max_diff, max_cpu_diff);
    }

    for (int i = 0; i < WARMUPS; ++i)
        for (int v = 0; v < VARIANTS; ++v)
            CL_CHECK(clEnqueueNDRangeKernel(queue, kernels[v], 2, NULL, global, local, 0, NULL, NULL));
    CL_CHECK(clFinish(queue));
    // Alternate AB/BA to balance launch order, cache effects, and clock drift.
    for (long i = 0; i < iterations; ++i)
        for (int position = 0; position < VARIANTS; ++position) {
            int v = i % 2 ? VARIANTS - 1 - position : position;
            CL_CHECK(clEnqueueNDRangeKernel(queue, kernels[v], 2, NULL, global, local, 0, NULL,
                                            &events[(size_t)v * iterations + i]));
        }
    CL_CHECK(clFinish(queue));
    double medians[VARIANTS];
    puts("\nDevice kernel execution time (us; excludes build, transfers, and host argument setup):");
    for (int v = 0; v < VARIANTS; ++v) {
        double *values = times + (size_t)v * iterations;
        for (long i = 0; i < iterations; ++i) {
            cl_ulong start, end;
            cl_event event = events[(size_t)v * iterations + i];
            CL_CHECK(clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START, sizeof(start), &start, NULL));
            CL_CHECK(clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END, sizeof(end), &end, NULL));
            values[i] = (double)(end - start) / 1000.0;
        }
        qsort(values, (size_t)iterations, sizeof(*values), compare_double);
        medians[v] = (values[(iterations - 1) / 2] + values[iterations / 2]) / 2;
        printf("  %s: median=%9.3f, p10=%9.3f, p90=%9.3f\n", names[v], medians[v],
               values[iterations / 10], values[iterations * 9 / 10]);
    }
    printf("%s: %.4fx (%+.2f%%)\n", b_layout ? "B_NK/B_KN time" : "Runtime/fixed time",
           medians[1] / medians[0], 100 * (medians[1] / medians[0] - 1));
    result = EXIT_SUCCESS;

cleanup:
    if (queue) clFinish(queue);
    if (events) for (size_t i = 0; i < (size_t)iterations * VARIANTS; ++i)
        if (events[i]) clReleaseEvent(events[i]);
    for (int i = 0; i < 4; ++i) if (buffers[i]) clReleaseMemObject(buffers[i]);
    if (buffer_b_nk) clReleaseMemObject(buffer_b_nk);
    for (int v = 0; v < VARIANTS; ++v) {
        if (kernels[v]) clReleaseKernel(kernels[v]);
        if (programs[v]) clReleaseProgram(programs[v]);
    }
    if (queue) clReleaseCommandQueue(queue);
    if (context) clReleaseContext(context);
    free(a); free(b); free(b_nk); free(bias); free(reference); free(output); free(events); free(times);
    return result;
}
