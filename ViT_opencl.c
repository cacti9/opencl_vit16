#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 120
#endif
#include <CL/cl.h>
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#endif
#include "ViT_opencl.h"

// Each Git stage defaults to the newest implementation it contains.
#define VIT_MAX_STAGE 5
#define LN_THREADS 128
#define S_BM 16
#define S_BN 32

// Keep the launch constants in sync with kernel_merge.cl.
#define BM 32
#define BN 64
#define TM 4
#define TN 4
#define NUM_THREADS ((BM * BN) / (TM * TN))
#define SOFTMAX_THREADS 256
#define T 197
#define D 768
#define HD 64
#define HEADS (D / HD)
#define QKV_DIM (3 * D)
#define HIDDEN_DIM (4 * D)
#define IMG_SIZE 224
#define IN_CHANS 3
#define NUM_CLASSES 1000
#define DEPTH 12
#define NUM_WEIGHTS 152

#define CHECK_ERROR(call) do {                                  \
  cl_int error_ = (call);                                        \
  if (error_ != CL_SUCCESS) {                                    \
    fprintf(stderr, "%s failed (%d), line %d\n", #call, error_, __LINE__); \
    exit(EXIT_FAILURE);                                         \
  }                                                             \
} while (0)
#define SET_ARG(kernel, i, value) \
  CHECK_ERROR(clSetKernelArg((kernel), (i), sizeof(value), &(value)))

// The order matches kernel_names below.
enum {
  LINEAR_BIAS, LINEAR_GELU, SCORES, SOFTMAX_ROWS, ATTENTION_CONTEXT,
  PACK_PATCHES, TOKEN_POS, LAYER_NORM, RESIDUAL_ADD, CLASSIFIER, SOFTMAX_CLASSES,
  NUM_KERNELS
};

static const char *const kernel_names[NUM_KERNELS] = {
  "linear_bias", "linear_gelu", "scores", "softmax_rows", "context",
  "pack_patches", "token_pos", "layer_norm", "residual_add", "classifier", "softmax_classes"
};

enum { PROFILE_PATCH = NUM_KERNELS, PROFILE_QKV, PROFILE_OUT, PROFILE_FC2, NUM_PROFILE_OPS };
static const char *const projection_names[] = {"patch_projection", "qkv_projection", "out_projection", "fc2"};

typedef struct {
  cl_event event;
  int op;
} ProfileEvent;

typedef struct {
  ProfileEvent *events;
  size_t count, capacity;
} Profile;

typedef struct {
  int stage;
  Profile *profile;
  cl_context context;
  cl_command_queue queue;
  cl_program program;
  cl_kernel kernel[NUM_KERNELS];
  cl_mem W[NUM_WEIGHTS];
  cl_mem image, patches, patch_tokens;
  cl_mem X[2], norm, QKV, S, Z, branch, residual, hidden, logits;
} ViT;

static void fail(const char *message) {
  fprintf(stderr, "%s\n", message);
  exit(EXIT_FAILURE);
}

static int select_stage(void) {
  const char *value = getenv("VIT_STAGE");
  if (!value || !*value) return VIT_MAX_STAGE;
  if (value[1] || value[0] < '0' || value[0] > '0' + VIT_MAX_STAGE) {
    fprintf(stderr, "VIT_STAGE must be between 0 and %d\n", VIT_MAX_STAGE);
    exit(EXIT_FAILURE);
  }
  return value[0] - '0';
}

static double wall_seconds(void) {
#ifdef _WIN32
  LARGE_INTEGER ticks, frequency;
  if (!QueryPerformanceCounter(&ticks) || !QueryPerformanceFrequency(&frequency))
    fail("Could not read the performance counter");
  return (double)ticks.QuadPart / (double)frequency.QuadPart;
#else
  struct timespec ts;
  if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) fail("Could not read the monotonic clock");
  return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
#endif
}

static void *checked_malloc(size_t bytes) {
  void *ptr = malloc(bytes);
  if (!ptr) fail("OpenCL host allocation failed");
  return ptr;
}

static char *get_source_code(const char *path, size_t *length) {
  FILE *file = fopen(path, "rb");
  if (!file) { perror(path); exit(EXIT_FAILURE); }
  if (fseek(file, 0, SEEK_END) != 0) fail("Could not seek in OpenCL source");
  long size = ftell(file);
  if (size <= 0 || fseek(file, 0, SEEK_SET) != 0) fail("Invalid OpenCL source size");
  *length = (size_t)size;
  char *source = checked_malloc(*length);
  if (fread(source, 1, *length, file) != *length) fail("Could not read OpenCL source");
  fclose(file);
  return source;
}

static cl_device_id select_gpu(void) {
  const char *choice = getenv("VIT_GPU");
  long index = 0;
  if (choice && *choice) {
    char *end;
    errno = 0;
    index = strtol(choice, &end, 10);
    if (errno || end == choice || *end || index < 0 || index > INT_MAX)
      fail("VIT_GPU must be a nonnegative OpenCL GPU index");
  }

  cl_uint count;
  CHECK_ERROR(clGetPlatformIDs(0, NULL, &count));
  if (!count) fail("No OpenCL platforms found");
  cl_platform_id *platforms = checked_malloc(sizeof(*platforms) * count);
  CHECK_ERROR(clGetPlatformIDs(count, platforms, NULL));
  for (cl_uint i = 0; i < count; ++i) {
    cl_uint gpu_count;
    cl_int err = clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_GPU, 0, NULL, &gpu_count);
    if (err == CL_DEVICE_NOT_FOUND) continue;
    CHECK_ERROR(err);
    if ((unsigned long)index >= gpu_count) {
      index -= gpu_count;
      continue;
    }
    cl_device_id *devices = checked_malloc(sizeof(*devices) * gpu_count);
    CHECK_ERROR(clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_GPU, gpu_count, devices, NULL));
    const cl_device_id device = devices[index];
    free(devices);
    free(platforms);
    return device;
  }
  free(platforms);
  fail("No OpenCL GPU found at the requested VIT_GPU index");
  return NULL;
}

static void init_opencl(ViT *vit) {
  const cl_device_id device = select_gpu();
  cl_int err;
  vit->context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
  CHECK_ERROR(err);
  const cl_command_queue_properties properties = vit->profile ? CL_QUEUE_PROFILING_ENABLE : 0;
  vit->queue = clCreateCommandQueue(vit->context, device, properties, &err);
  CHECK_ERROR(err);

  const int study = vit->stage >= 4;
  size_t length[3];
  char *common = get_source_code(study ? "kernel_merge.cl" : "kernel_attention_common.cl", &length[0]);
  char *model = get_source_code("kernel.cl", &length[1]);
  const char *path = vit->stage == 0 ? "kernel_scalar.cl" : "kernel_tiled.cl";
  char *matmul = study ? NULL : get_source_code(path, &length[2]);
  const char *sources[] = {common, model, matmul};
  vit->program = clCreateProgramWithSource(vit->context, study ? 2 : 3, sources, length, &err);
  CHECK_ERROR(err);
  free(matmul);
  free(model);
  free(common);

  char options[64];
  snprintf(options, sizeof(options), "-cl-std=CL1.2 -DVIT_STAGE=%d", vit->stage);
  err = clBuildProgram(vit->program, 1, &device, options, NULL, NULL);
  if (err != CL_SUCCESS) {
    size_t size;
    CHECK_ERROR(clGetProgramBuildInfo(vit->program, device, CL_PROGRAM_BUILD_LOG, 0, NULL, &size));
    char *log = checked_malloc(size + 1);
    CHECK_ERROR(clGetProgramBuildInfo(vit->program, device, CL_PROGRAM_BUILD_LOG, size, log, NULL));
    log[size] = '\0';
    fprintf(stderr, "OpenCL build failed (%d):\n%s\n", err, log);
    free(log);
    exit(EXIT_FAILURE);
  }
  const char *const stage_matmul_names[] = {
    "stage_linear_bias", "stage_linear_gelu", "stage_scores", NULL, "stage_context"
  };
  for (int i = 0; i < NUM_KERNELS; ++i) {
    const char *name = kernel_names[i];
    if (!study && i <= ATTENTION_CONTEXT && stage_matmul_names[i]) name = stage_matmul_names[i];
    if (vit->stage == 5 && i == LAYER_NORM) name = "layer_norm_group";
    vit->kernel[i] = clCreateKernel(vit->program, name, &err);
    CHECK_ERROR(err);
  }
}

static cl_mem make_buffer(const ViT *vit, cl_mem_flags flags, size_t n, float *data) {
  cl_int err;
  cl_mem buffer = clCreateBuffer(vit->context, flags, n * sizeof(float), data, &err);
  CHECK_ERROR(err);
  return buffer;
}

static void init_buffers(ViT *vit, const Network *networks) {
  for (int i = 0; i < NUM_WEIGHTS; ++i) {
    vit->W[i] = make_buffer(vit, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                            networks[i].size, networks[i].data);
  }
  vit->image = make_buffer(vit, CL_MEM_READ_ONLY, IN_CHANS * IMG_SIZE * IMG_SIZE, NULL);
  vit->patches = make_buffer(vit, CL_MEM_READ_WRITE, (T - 1) * D, NULL);
  vit->patch_tokens = make_buffer(vit, CL_MEM_READ_WRITE, (T - 1) * D, NULL);
  for (int i = 0; i < 2; ++i) vit->X[i] = make_buffer(vit, CL_MEM_READ_WRITE, T * D, NULL);
  vit->norm = make_buffer(vit, CL_MEM_READ_WRITE, T * D, NULL);
  vit->QKV = make_buffer(vit, CL_MEM_READ_WRITE, T * QKV_DIM, NULL);
  vit->S = make_buffer(vit, CL_MEM_READ_WRITE, HEADS * T * T, NULL);
  vit->Z = make_buffer(vit, CL_MEM_READ_WRITE, T * D, NULL);
  vit->branch = make_buffer(vit, CL_MEM_READ_WRITE, T * D, NULL);
  vit->residual = make_buffer(vit, CL_MEM_READ_WRITE, T * D, NULL);
  vit->hidden = make_buffer(vit, CL_MEM_READ_WRITE, T * HIDDEN_DIM, NULL);
  vit->logits = make_buffer(vit, CL_MEM_READ_WRITE, NUM_CLASSES, NULL);
}

static void cleanup(ViT *vit) {
  const cl_mem scratch[] = {vit->image, vit->patches, vit->patch_tokens, vit->X[0], vit->X[1],
                            vit->norm, vit->QKV, vit->S, vit->Z, vit->branch, vit->residual,
                            vit->hidden, vit->logits};
  for (size_t i = 0; i < sizeof(scratch) / sizeof(scratch[0]); ++i)
    CHECK_ERROR(clReleaseMemObject(scratch[i]));
  for (int i = 0; i < NUM_WEIGHTS; ++i) CHECK_ERROR(clReleaseMemObject(vit->W[i]));
  for (int i = 0; i < NUM_KERNELS; ++i) CHECK_ERROR(clReleaseKernel(vit->kernel[i]));
  CHECK_ERROR(clReleaseProgram(vit->program));
  CHECK_ERROR(clReleaseCommandQueue(vit->queue));
  CHECK_ERROR(clReleaseContext(vit->context));
}

static void launch(const ViT *vit, cl_kernel kernel, cl_uint dims,
                   const size_t *global, const size_t *local, int op) {
  cl_event *event = NULL;
  Profile *p = vit->profile;
  if (p) {
    if (p->count == p->capacity) {
      size_t capacity = p->capacity ? 2 * p->capacity : 256;
      ProfileEvent *events = realloc(p->events, capacity * sizeof(*events));
      if (!events) fail("Could not grow the OpenCL event trace");
      p->events = events;
      p->capacity = capacity;
    }
    if (op < 0) {
      for (op = 0; op < NUM_KERNELS && vit->kernel[op] != kernel; ++op) {}
      if (op == NUM_KERNELS) fail("Unknown kernel in OpenCL event trace");
    }
    p->events[p->count].op = op;
    event = &p->events[p->count++].event;
  }
  CHECK_ERROR(clEnqueueNDRangeKernel(vit->queue, kernel, dims, NULL, global, local, 0, NULL, event));
}

static void save_profile(const ViT *vit, const char *path, int images) {
  size_t calls[NUM_PROFILE_OPS] = {0};
  cl_ulong ns[NUM_PROFILE_OPS] = {0};
  Profile *p = vit->profile;
  for (size_t i = 0; i < p->count; ++i) {
    const ProfileEvent entry = p->events[i];
    cl_ulong start, end;
    CHECK_ERROR(clGetEventProfilingInfo(entry.event, CL_PROFILING_COMMAND_START, sizeof(start), &start, NULL));
    CHECK_ERROR(clGetEventProfilingInfo(entry.event, CL_PROFILING_COMMAND_END, sizeof(end), &end, NULL));
    CHECK_ERROR(clReleaseEvent(entry.event));
    ++calls[entry.op];
    ns[entry.op] += end - start;
  }
  free(p->events);
  FILE *file = fopen(path, "w");
  if (!file) { perror(path); exit(EXIT_FAILURE); }
  fprintf(file, "stage,images,operation,calls,total_ms\n");
  for (int i = 0; i < NUM_PROFILE_OPS; ++i) if (calls[i]) {
    const char *name = i < NUM_KERNELS ? kernel_names[i] : projection_names[i - NUM_KERNELS];
    fprintf(file, "%d,%d,%s,%zu,%.6f\n", vit->stage, images, name, calls[i], (double)ns[i] / 1e6);
  }
  if (fclose(file) != 0) { perror(path); exit(EXIT_FAILURE); }
}

static void launch_1d(const ViT *vit, cl_kernel kernel, size_t n) {
  launch(vit, kernel, 1, &n, NULL, -1);
}

static void launch_matmul(const ViT *vit, cl_kernel kernel, size_t M, size_t N, size_t heads, int op) {
  const cl_uint dims = heads ? 3 : 2;
  if (vit->stage == 0) {
    const size_t global[] = {N, M, heads};
    launch(vit, kernel, dims, global, NULL, op);
    return;
  }
  const size_t bm = vit->stage >= 4 ? BM : S_BM;
  const size_t bn = vit->stage >= 4 ? BN : S_BN;
  const size_t threads = vit->stage == 1 ? bm * bn : bm * bn / (TM * TN);
  const size_t global[] = {((M + bm - 1) / bm) * threads, (N + bn - 1) / bn, heads};
  const size_t local[] = {threads, 1, 1};
  launch(vit, kernel, dims, global, local, op);
}

static void linear(const ViT *vit, cl_kernel kernel, int M, int K, int N,
                   cl_mem A, cl_mem B, cl_mem bias, cl_mem C) {
  SET_ARG(kernel, 0, M);
  SET_ARG(kernel, 1, K);
  SET_ARG(kernel, 2, N);
  SET_ARG(kernel, 3, A);
  SET_ARG(kernel, 4, B);
  SET_ARG(kernel, 5, bias);
  SET_ARG(kernel, 6, C);
  const int op = kernel == vit->kernel[LINEAR_GELU] ? LINEAR_GELU
      : M == T - 1 ? PROFILE_PATCH : N == QKV_DIM ? PROFILE_QKV
      : K == HIDDEN_DIM ? PROFILE_FC2 : PROFILE_OUT;
  launch_matmul(vit, kernel, M, N, 0, op);
}

static void patch_embedding(const ViT *vit) {
  cl_kernel kernel = vit->kernel[PACK_PATCHES];
  SET_ARG(kernel, 0, vit->image);
  SET_ARG(kernel, 1, vit->patches);
  launch_1d(vit, kernel, (T - 1) * D);
  linear(vit, vit->kernel[LINEAR_BIAS], T - 1, D, D,
         vit->patches, vit->W[1], vit->W[2], vit->patch_tokens);

  kernel = vit->kernel[TOKEN_POS];
  SET_ARG(kernel, 0, vit->patch_tokens);
  SET_ARG(kernel, 1, vit->W[0]);
  SET_ARG(kernel, 2, vit->W[3]);
  SET_ARG(kernel, 3, vit->X[0]);
  launch_1d(vit, kernel, T * D);
}

static void layer_norm(const ViT *vit, size_t rows, cl_mem X, int w) {
  cl_kernel kernel = vit->kernel[LAYER_NORM];
  SET_ARG(kernel, 0, X);
  SET_ARG(kernel, 1, vit->W[w]);
  SET_ARG(kernel, 2, vit->W[w + 1]);
  SET_ARG(kernel, 3, vit->norm);
  if (vit->stage == 5) {
    const size_t global = rows * LN_THREADS, local = LN_THREADS;
    launch(vit, kernel, 1, &global, &local, LAYER_NORM);
  } else {
    launch_1d(vit, kernel, rows);
  }
}

static void attention(const ViT *vit, int w) {
  linear(vit, vit->kernel[LINEAR_BIAS], T, D, QKV_DIM,
         vit->norm, vit->W[w], vit->W[w + 1], vit->QKV);

  cl_kernel kernel = vit->kernel[SCORES];
  SET_ARG(kernel, 0, vit->QKV);
  SET_ARG(kernel, 1, vit->S);
  launch_matmul(vit, kernel, T, T, HEADS, SCORES);

  kernel = vit->kernel[SOFTMAX_ROWS];
  SET_ARG(kernel, 0, vit->S);
  const size_t softmax_global = HEADS * T * SOFTMAX_THREADS;
  const size_t softmax_local = SOFTMAX_THREADS;
  launch(vit, kernel, 1, &softmax_global, &softmax_local, SOFTMAX_ROWS);

  kernel = vit->kernel[ATTENTION_CONTEXT];
  SET_ARG(kernel, 0, vit->QKV);
  SET_ARG(kernel, 1, vit->S);
  SET_ARG(kernel, 2, vit->Z);
  launch_matmul(vit, kernel, T, HD, HEADS, ATTENTION_CONTEXT);

  linear(vit, vit->kernel[LINEAR_BIAS], T, D, D,
         vit->Z, vit->W[w + 2], vit->W[w + 3], vit->branch);
}

static void residual_add(const ViT *vit, cl_mem X, cl_mem Y, cl_mem Z) {
  cl_kernel kernel = vit->kernel[RESIDUAL_ADD];
  SET_ARG(kernel, 0, X);
  SET_ARG(kernel, 1, Y);
  SET_ARG(kernel, 2, Z);
  launch_1d(vit, kernel, T * D);
}

static void encoder(const ViT *vit, int layer, cl_mem X, cl_mem Y) {
  const int w = 4 + layer * 12;
  layer_norm(vit, T, X, w);
  attention(vit, w + 2);
  residual_add(vit, X, vit->branch, vit->residual);

  layer_norm(vit, T, vit->residual, w + 6);
  linear(vit, vit->kernel[LINEAR_GELU], T, D, HIDDEN_DIM,
         vit->norm, vit->W[w + 8], vit->W[w + 9], vit->hidden);
  linear(vit, vit->kernel[LINEAR_BIAS], T, HIDDEN_DIM, D,
         vit->hidden, vit->W[w + 10], vit->W[w + 11], vit->branch);
  residual_add(vit, vit->residual, vit->branch, Y);
}

static void classify(const ViT *vit, cl_mem X) {
  layer_norm(vit, 1, X, 148);  // Only row 0 (the class token).
  cl_kernel kernel = vit->kernel[CLASSIFIER];
  SET_ARG(kernel, 0, vit->norm);
  SET_ARG(kernel, 1, vit->W[150]);
  SET_ARG(kernel, 2, vit->W[151]);
  SET_ARG(kernel, 3, vit->logits);
  launch_1d(vit, kernel, NUM_CLASSES);

  kernel = vit->kernel[SOFTMAX_CLASSES];
  SET_ARG(kernel, 0, vit->logits);
  launch_1d(vit, kernel, 1);
}

void ViT_opencl(ImageData *image, Network *networks, float **probabilities) {
  if (image->c != IN_CHANS || image->h != IMG_SIZE || image->w != IMG_SIZE)
    fail("ViT-16 expects CHW images of shape 3x224x224");
  ViT vit;
  vit.stage = select_stage();
  Profile profile = {0};
  const char *profile_path = getenv("VIT_PROFILE_FILE");
  vit.profile = profile_path && *profile_path ? &profile : NULL;
  const char *timing_path = getenv("VIT_TIMING_FILE");
  const int measure = timing_path && *timing_path;
  const double start = measure ? wall_seconds() : 0.0;
  init_opencl(&vit);
  init_buffers(&vit, networks);
  const double setup_end = measure ? wall_seconds() : 0.0;

  for (int i = 0; i < image->n; ++i) {
    CHECK_ERROR(clEnqueueWriteBuffer(vit.queue, vit.image, CL_FALSE, 0,
                                    IN_CHANS * IMG_SIZE * IMG_SIZE * sizeof(float),
                                    image[i].data, 0, NULL, NULL));
    patch_embedding(&vit);
    for (int layer = 0; layer < DEPTH; ++layer)
      encoder(&vit, layer, vit.X[layer % 2], vit.X[(layer + 1) % 2]);
    classify(&vit, vit.X[DEPTH % 2]);
    // One in-order queue; no intermediate waits. The blocking read ends the image.
    CHECK_ERROR(clEnqueueReadBuffer(vit.queue, vit.logits, CL_TRUE, 0,
                                   NUM_CLASSES * sizeof(float), probabilities[i], 0, NULL, NULL));
  }
  const double forward_end = measure ? wall_seconds() : 0.0;
  cleanup(&vit);
  if (measure) {
    const double end = wall_seconds();
    FILE *timing = fopen(timing_path, "w");
    if (!timing) { perror(timing_path); exit(EXIT_FAILURE); }
    fprintf(timing, "stage,images,setup_s,forward_s,cleanup_s\n%d,%d,%.9f,%.9f,%.9f\n",
            vit.stage, image->n, setup_end - start, forward_end - setup_end, end - forward_end);
    if (fclose(timing) != 0) { perror(timing_path); exit(EXIT_FAILURE); }
  }
  if (vit.profile) save_profile(&vit, profile_path, image->n);
}
