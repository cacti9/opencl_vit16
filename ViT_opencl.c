#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 120
#endif
#include <CL/cl.h>
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#endif
#include "ViT_opencl.h"

// Each Git stage defaults to the newest implementation it contains.
#define VIT_DEFAULT_STAGE 11
#define VIT_MAX_STAGE 13
#define DEFAULT_BATCH 4
#define LN_THREADS 128
#define S_BM 16
#define S_BN 32

// Keep the launch constants in sync with kernel_merge.cl.
#define BM 32
#define BN 64
#define WIDE_PROJECTION_BM 64  // FC1/QKV in kernel_fc1.cl; BN is unchanged.
#define TM 4
#define TN 4
#define WIDE_PROJECTION_THREADS ((WIDE_PROJECTION_BM * BN) / (TM * TN))
#define NUM_THREADS ((BM * BN) / (TM * TN))
#define SOFTMAX_THREADS 256
#define SMALL_SOFTMAX_THREADS 64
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

enum { PROFILE_PATCH = NUM_KERNELS, PROFILE_QKV, PROFILE_OUT, PROFILE_FC2, PROFILE_FC2_PREFETCH, NUM_PROFILE_OPS };
static const char *const projection_names[] = {
  "patch_projection", "qkv_projection", "out_projection", "fc2", "fc2_prefetch"
};

typedef struct {
  cl_event event;
  int op;
} ProfileEvent;

typedef struct {
  ProfileEvent *events;
  size_t count, capacity;
} Profile;

enum { TRACE_UPLOAD, TRACE_KERNEL, TRACE_READ };
typedef struct {
  cl_event event;
  int batch, slot, kind, operation;
} TransferEvent;
typedef struct {
  TransferEvent *events;
  size_t count, capacity;
} TransferTrace;

typedef struct {
  int stage, batch, transfer_pipeline, trace_batch;
  Profile *profile;
  TransferTrace *transfer_trace;
  cl_kernel class_norm, wide_fc1, wide_qkv, fc2_prefetch;
  cl_kernel cls_scores, cls_context, cls_residual;
  cl_context context;
  cl_command_queue queue, upload_queue;
  cl_program program;
  cl_kernel kernel[NUM_KERNELS];
  cl_mem W[NUM_WEIGHTS];
  cl_mem image, image_alt, patches, patch_tokens;
  cl_mem X[2], norm, QKV, S, Z, branch, residual, hidden, logits;
} ViT;

static void fail(const char *message) {
  fprintf(stderr, "%s\n", message);
  exit(EXIT_FAILURE);
}

static void trace_event(const ViT *vit, cl_event event, int kind, int batch,
                        int slot, int operation) {
  TransferTrace *trace = vit->transfer_trace;
  if (!trace) return;
  if (trace->count == trace->capacity) {
    size_t capacity = trace->capacity ? 2 * trace->capacity : 256;
    TransferEvent *events = realloc(trace->events, capacity * sizeof(*events));
    if (!events) fail("Could not grow the OpenCL transfer trace");
    trace->events = events;
    trace->capacity = capacity;
  }
  CHECK_ERROR(clRetainEvent(event));
  trace->events[trace->count++] = (TransferEvent){event, batch, slot, kind, operation};
}

static int select_stage(void) {
  const char *value = getenv("VIT_STAGE");
  if (!value || !*value) return VIT_DEFAULT_STAGE;
  char *end;
  errno = 0;
  const long stage = strtol(value, &end, 10);
  if (errno || end == value || *end || stage < 0 || stage > VIT_MAX_STAGE || stage == 6)
    fail("VIT_STAGE must be 0 through 5 or 7 through 13 (Stage 6 is a report)");
  return (int)stage;
}

static int select_batch(int stage) {
  if (stage < 7) return 0;
  const char *value = getenv("VIT_BATCH");
  if (!value || !*value) return DEFAULT_BATCH;
  if (value[1] || value[0] < '1' || value[0] > '4') fail("VIT_BATCH must be between 1 and 4");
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

// A compiled kernel can have a lower work-group limit than the device.
static cl_kernel try_wide_projection(cl_program program, cl_device_id device,
                                      cl_ulong device_local_bytes, const char *name) {
  cl_int err;
  cl_kernel kernel = clCreateKernel(program, name, &err);
  CHECK_ERROR(err);
  size_t max_group;
  cl_ulong local_bytes;
  CHECK_ERROR(clGetKernelWorkGroupInfo(kernel, device, CL_KERNEL_WORK_GROUP_SIZE,
                                      sizeof(max_group), &max_group, NULL));
  CHECK_ERROR(clGetKernelWorkGroupInfo(kernel, device, CL_KERNEL_LOCAL_MEM_SIZE,
                                      sizeof(local_bytes), &local_bytes, NULL));
  if (max_group >= WIDE_PROJECTION_THREADS && local_bytes <= device_local_bytes) return kernel;
  CHECK_ERROR(clReleaseKernel(kernel));
  return NULL;  // Use the existing 128-work-item projection.
}

static void select_wide_projections(ViT *vit, cl_device_id device) {
  cl_uint dims;
  size_t max_group;
  cl_ulong local_bytes;
  CHECK_ERROR(clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS, sizeof(dims), &dims, NULL));
  CHECK_ERROR(clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(max_group), &max_group, NULL));
  if (max_group < WIDE_PROJECTION_THREADS) return;
  size_t *max_items = checked_malloc(dims * sizeof(*max_items));
  CHECK_ERROR(clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_ITEM_SIZES, dims * sizeof(*max_items), max_items, NULL));
  const int wide_first_dim = max_items[0] >= WIDE_PROJECTION_THREADS;
  free(max_items);
  if (!wide_first_dim) return;
  CHECK_ERROR(clGetDeviceInfo(device, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(local_bytes), &local_bytes, NULL));
  vit->wide_fc1 = try_wide_projection(vit->program, device, local_bytes, "linear_fc1");
  if (vit->stage >= 10)
    vit->wide_qkv = try_wide_projection(vit->program, device, local_bytes, "linear_qkv");
}

static void init_opencl(ViT *vit) {
  const cl_device_id device = select_gpu();
  cl_int err;
  vit->context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
  CHECK_ERROR(err);
  const cl_command_queue_properties properties =
      (vit->profile || vit->transfer_trace) ? CL_QUEUE_PROFILING_ENABLE : 0;
  vit->queue = clCreateCommandQueue(vit->context, device, properties, &err);
  CHECK_ERROR(err);
  if (vit->transfer_pipeline) {
    vit->upload_queue = clCreateCommandQueue(vit->context, device, properties, &err);
    CHECK_ERROR(err);
  }

  const int study = vit->stage >= 4;
  size_t length[7];
  char *common = get_source_code(study ? "kernel_merge.cl" : "kernel_attention_common.cl", &length[0]);
  char *model = get_source_code("kernel.cl", &length[1]);
  const char *path = vit->stage == 0 ? "kernel_scalar.cl" : "kernel_tiled.cl";
  char *matmul = vit->batch ? get_source_code("kernel_batched.cl", &length[2])
      : study ? NULL : get_source_code(path, &length[2]);
  char *softmax = vit->stage >= 8 ? get_source_code("kernel_softmax.cl", &length[3]) : NULL;
  char *fc1 = vit->stage >= 9 ? get_source_code("kernel_fc1.cl", &length[4]) : NULL;
  char *cls = vit->stage >= 11 ? get_source_code("kernel_final_cls.cl", &length[5]) : NULL;
  char *prefetch = vit->stage == 13 ? get_source_code("kernel_fc2_prefetch.cl", &length[6]) : NULL;
  const char *sources[] = {common, model, matmul, softmax, fc1, cls, prefetch};
  const cl_uint source_count = 2 + (matmul != NULL) + (softmax != NULL) + (fc1 != NULL) +
                               (cls != NULL) + (prefetch != NULL);
  vit->program = clCreateProgramWithSource(vit->context, source_count, sources, length, &err);
  CHECK_ERROR(err);
  free(prefetch);
  free(cls);
  free(fc1);
  free(softmax);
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
  const char *const batch_names[NUM_KERNELS] = {
    NULL, NULL, "batch_scores", NULL, "batch_context", "batch_pack_patches", "batch_token_pos",
    NULL, NULL, "batch_classifier", "batch_softmax_classes"
  };
  for (int i = 0; i < NUM_KERNELS; ++i) {
    const char *name = kernel_names[i];
    if (!study && i <= ATTENTION_CONTEXT && stage_matmul_names[i]) name = stage_matmul_names[i];
    if (vit->stage >= 5 && i == LAYER_NORM) name = "layer_norm_group";
    if (vit->batch && batch_names[i]) name = batch_names[i];
    if (vit->stage >= 8 && i == SOFTMAX_ROWS) name = "softmax_rows_small";
    vit->kernel[i] = clCreateKernel(vit->program, name, &err);
    CHECK_ERROR(err);
  }
  if (vit->stage >= 11) {
    vit->cls_scores = clCreateKernel(vit->program, "final_cls_scores", &err);
    CHECK_ERROR(err);
    vit->cls_context = clCreateKernel(vit->program, "final_cls_context", &err);
    CHECK_ERROR(err);
    vit->cls_residual = clCreateKernel(vit->program, "final_cls_residual", &err);
    CHECK_ERROR(err);
  } else if (vit->batch) {
    vit->class_norm = clCreateKernel(vit->program, "batch_class_norm", &err);
    CHECK_ERROR(err);
  }
  if (vit->stage >= 9) select_wide_projections(vit, device);
  if (vit->stage == 13) {
    vit->fc2_prefetch = clCreateKernel(vit->program, "linear_prefetch", &err);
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
  const size_t batch = vit->batch ? vit->batch : 1;
  vit->image = make_buffer(vit, CL_MEM_READ_ONLY, batch * IN_CHANS * IMG_SIZE * IMG_SIZE, NULL);
  if (vit->transfer_pipeline)
    vit->image_alt = make_buffer(vit, CL_MEM_READ_ONLY, batch * IN_CHANS * IMG_SIZE * IMG_SIZE, NULL);
  vit->patches = make_buffer(vit, CL_MEM_READ_WRITE, batch * (T - 1) * D, NULL);
  vit->patch_tokens = make_buffer(vit, CL_MEM_READ_WRITE, batch * (T - 1) * D, NULL);
  for (int i = 0; i < 2; ++i) vit->X[i] = make_buffer(vit, CL_MEM_READ_WRITE, batch * T * D, NULL);
  vit->norm = make_buffer(vit, CL_MEM_READ_WRITE, batch * T * D, NULL);
  vit->QKV = make_buffer(vit, CL_MEM_READ_WRITE, batch * T * QKV_DIM, NULL);
  vit->S = make_buffer(vit, CL_MEM_READ_WRITE, batch * HEADS * T * T, NULL);
  vit->Z = make_buffer(vit, CL_MEM_READ_WRITE, batch * T * D, NULL);
  vit->branch = make_buffer(vit, CL_MEM_READ_WRITE, batch * T * D, NULL);
  vit->residual = make_buffer(vit, CL_MEM_READ_WRITE, batch * T * D, NULL);
  vit->hidden = make_buffer(vit, CL_MEM_READ_WRITE, batch * T * HIDDEN_DIM, NULL);
  vit->logits = make_buffer(vit, CL_MEM_READ_WRITE, batch * NUM_CLASSES, NULL);
}

static void cleanup(ViT *vit) {
  const cl_mem scratch[] = {vit->image, vit->image_alt, vit->patches, vit->patch_tokens,
                            vit->X[0], vit->X[1], vit->norm, vit->QKV, vit->S, vit->Z,
                            vit->branch, vit->residual, vit->hidden, vit->logits};
  for (size_t i = 0; i < sizeof(scratch) / sizeof(scratch[0]); ++i)
    if (scratch[i]) CHECK_ERROR(clReleaseMemObject(scratch[i]));
  for (int i = 0; i < NUM_WEIGHTS; ++i) CHECK_ERROR(clReleaseMemObject(vit->W[i]));
  for (int i = 0; i < NUM_KERNELS; ++i) CHECK_ERROR(clReleaseKernel(vit->kernel[i]));
  if (vit->class_norm) CHECK_ERROR(clReleaseKernel(vit->class_norm));
  if (vit->wide_fc1) CHECK_ERROR(clReleaseKernel(vit->wide_fc1));
  if (vit->wide_qkv) CHECK_ERROR(clReleaseKernel(vit->wide_qkv));
  if (vit->fc2_prefetch) CHECK_ERROR(clReleaseKernel(vit->fc2_prefetch));
  if (vit->cls_scores) CHECK_ERROR(clReleaseKernel(vit->cls_scores));
  if (vit->cls_context) CHECK_ERROR(clReleaseKernel(vit->cls_context));
  if (vit->cls_residual) CHECK_ERROR(clReleaseKernel(vit->cls_residual));
  CHECK_ERROR(clReleaseProgram(vit->program));
  if (vit->upload_queue) CHECK_ERROR(clReleaseCommandQueue(vit->upload_queue));
  CHECK_ERROR(clReleaseCommandQueue(vit->queue));
  CHECK_ERROR(clReleaseContext(vit->context));
}

static void launch(const ViT *vit, cl_kernel kernel, cl_uint dims,
                   const size_t *global, const size_t *local, int op, cl_event dependency) {
  Profile *p = vit->profile;
  const int trace = vit->transfer_trace != NULL;
  cl_event event_value = NULL;
  if (p) {
    if (p->count == p->capacity) {
      size_t capacity = p->capacity ? 2 * p->capacity : 256;
      ProfileEvent *events = realloc(p->events, capacity * sizeof(*events));
      if (!events) fail("Could not grow the OpenCL event trace");
      p->events = events;
      p->capacity = capacity;
    }
  }
  if ((p || trace) && op < 0) {
    for (op = 0; op < NUM_KERNELS && vit->kernel[op] != kernel; ++op) {}
    if (op == NUM_KERNELS) fail("Unknown kernel in OpenCL event trace");
  }
  CHECK_ERROR(clEnqueueNDRangeKernel(vit->queue, kernel, dims, NULL, global, local,
                                     dependency ? 1 : 0, dependency ? &dependency : NULL,
                                     (p || trace) ? &event_value : NULL));
  if (p) p->events[p->count++] = (ProfileEvent){event_value, op};
  if (trace) trace_event(vit, event_value, TRACE_KERNEL, vit->trace_batch, -1, op);
  if (!p && trace) CHECK_ERROR(clReleaseEvent(event_value));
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

static void save_transfer_trace(TransferTrace *trace, const char *path, int gpu, int stage,
                               int images) {
  FILE *file = fopen(path, "w");
  if (!file) { perror(path); exit(EXIT_FAILURE); }
  fprintf(file, "gpu,stage,images,batch,slot,kind,operation,start_ns,end_ns\n");
  for (size_t i = 0; i < trace->count; ++i) {
    const TransferEvent entry = trace->events[i];
    cl_ulong start, end;
    CHECK_ERROR(clGetEventProfilingInfo(entry.event, CL_PROFILING_COMMAND_START,
                                        sizeof(start), &start, NULL));
    CHECK_ERROR(clGetEventProfilingInfo(entry.event, CL_PROFILING_COMMAND_END,
                                        sizeof(end), &end, NULL));
    const char *kind = entry.kind == TRACE_UPLOAD ? "upload" :
        entry.kind == TRACE_KERNEL ? "kernel" : "read";
    char operation[64];
    if (entry.kind == TRACE_KERNEL) {
      const char *name = entry.operation < NUM_KERNELS ? kernel_names[entry.operation]
          : projection_names[entry.operation - NUM_KERNELS];
      snprintf(operation, sizeof(operation), "%s", name);
    } else if (entry.kind == TRACE_UPLOAD) snprintf(operation, sizeof(operation), "image_%d", entry.operation);
    else snprintf(operation, sizeof(operation), "probabilities");
    fprintf(file, "%d,%d,%d,%d,%d,%s,%s,%llu,%llu\n", gpu, stage, images,
            entry.batch, entry.slot, kind, operation,
            (unsigned long long)start, (unsigned long long)end);
    CHECK_ERROR(clReleaseEvent(entry.event));
  }
  free(trace->events);
  trace->events = NULL;
  trace->count = trace->capacity = 0;
  if (fclose(file) != 0) { perror(path); exit(EXIT_FAILURE); }
}

static void launch_1d(const ViT *vit, cl_kernel kernel, size_t n) {
  launch(vit, kernel, 1, &n, NULL, -1, NULL);
}

static void launch_matmul(const ViT *vit, cl_kernel kernel, size_t M, size_t N, size_t heads, int op) {
  const cl_uint dims = heads ? 3 : 2;
  if (vit->stage == 0) {
    const size_t global[] = {N, M, heads};
    launch(vit, kernel, dims, global, NULL, op, NULL);
    return;
  }
  const size_t bm = kernel == vit->wide_fc1 || kernel == vit->wide_qkv ? WIDE_PROJECTION_BM :
      vit->stage >= 4 ? BM : S_BM;
  const size_t bn = vit->stage >= 4 ? BN : S_BN;
  const size_t threads = vit->stage == 1 ? bm * bn : bm * bn / (TM * TN);
  const size_t global[] = {((M + bm - 1) / bm) * threads, (N + bn - 1) / bn, heads};
  const size_t local[] = {threads, 1, 1};
  launch(vit, kernel, dims, global, local, op, NULL);
}

static void linear(const ViT *vit, cl_kernel kernel, int M, int K, int N,
                   cl_mem A, cl_mem B, cl_mem bias, cl_mem C, int op) {
  if (op == LINEAR_GELU && vit->wide_fc1) kernel = vit->wide_fc1;
  if (op == PROFILE_QKV && vit->wide_qkv) kernel = vit->wide_qkv;
  SET_ARG(kernel, 0, M);
  SET_ARG(kernel, 1, K);
  SET_ARG(kernel, 2, N);
  SET_ARG(kernel, 3, A);
  SET_ARG(kernel, 4, B);
  SET_ARG(kernel, 5, bias);
  SET_ARG(kernel, 6, C);
  launch_matmul(vit, kernel, M, N, 0, op);
}

static void patch_embedding(const ViT *vit, int n, cl_mem image, cl_event upload_ready) {
  cl_kernel kernel = vit->kernel[PACK_PATCHES];
  SET_ARG(kernel, 0, image);
  SET_ARG(kernel, 1, vit->patches);
  const size_t pack_global = (size_t)n * (T - 1) * D;
  launch(vit, kernel, 1, &pack_global, NULL, -1, upload_ready);
  linear(vit, vit->kernel[LINEAR_BIAS], n * (T - 1), D, D,
         vit->patches, vit->W[1], vit->W[2], vit->patch_tokens, PROFILE_PATCH);

  kernel = vit->kernel[TOKEN_POS];
  SET_ARG(kernel, 0, vit->patch_tokens);
  SET_ARG(kernel, 1, vit->W[0]);
  SET_ARG(kernel, 2, vit->W[3]);
  SET_ARG(kernel, 3, vit->X[0]);
  launch_1d(vit, kernel, n * T * D);
}

static void layer_norm(const ViT *vit, size_t rows, cl_mem X, int w) {
  cl_kernel kernel = w == 148 && vit->class_norm ? vit->class_norm : vit->kernel[LAYER_NORM];
  SET_ARG(kernel, 0, X);
  SET_ARG(kernel, 1, vit->W[w]);
  SET_ARG(kernel, 2, vit->W[w + 1]);
  SET_ARG(kernel, 3, vit->norm);
  if (vit->stage >= 5) {
    const size_t global = rows * LN_THREADS, local = LN_THREADS;
    launch(vit, kernel, 1, &global, &local, LAYER_NORM, NULL);
  } else {
    launch_1d(vit, kernel, rows);
  }
}

static void attention(const ViT *vit, int n, int w, int cls_only) {
  const int queries = cls_only ? 1 : T;
  linear(vit, vit->kernel[LINEAR_BIAS], n * T, D, QKV_DIM,
         vit->norm, vit->W[w], vit->W[w + 1], vit->QKV, PROFILE_QKV);

  cl_kernel kernel = cls_only ? vit->cls_scores : vit->kernel[SCORES];
  SET_ARG(kernel, 0, vit->QKV);
  SET_ARG(kernel, 1, vit->S);
  launch_matmul(vit, kernel, queries, T, n * HEADS, SCORES);

  kernel = vit->kernel[SOFTMAX_ROWS];
  SET_ARG(kernel, 0, vit->S);
  const size_t softmax_local = vit->stage >= 8 ? SMALL_SOFTMAX_THREADS : SOFTMAX_THREADS;
  const size_t softmax_global = n * HEADS * queries * softmax_local;
  launch(vit, kernel, 1, &softmax_global, &softmax_local, SOFTMAX_ROWS, NULL);

  kernel = cls_only ? vit->cls_context : vit->kernel[ATTENTION_CONTEXT];
  SET_ARG(kernel, 0, vit->QKV);
  SET_ARG(kernel, 1, vit->S);
  SET_ARG(kernel, 2, vit->Z);
  launch_matmul(vit, kernel, queries, HD, n * HEADS, ATTENTION_CONTEXT);

  linear(vit, vit->kernel[LINEAR_BIAS], n * queries, D, D,
         vit->Z, vit->W[w + 2], vit->W[w + 3], vit->branch, PROFILE_OUT);
}

static void residual_add(const ViT *vit, int rows, cl_mem X, cl_mem Y, cl_mem Z, int cls_skip) {
  cl_kernel kernel = cls_skip ? vit->cls_residual : vit->kernel[RESIDUAL_ADD];
  SET_ARG(kernel, 0, X);
  SET_ARG(kernel, 1, Y);
  SET_ARG(kernel, 2, Z);
  const size_t global = (size_t)rows * D;
  launch(vit, kernel, 1, &global, NULL, RESIDUAL_ADD, NULL);
}

static void encoder(const ViT *vit, int n, int layer, cl_mem X, cl_mem Y) {
  const int w = 4 + layer * 12;
  const int cls_only = vit->stage >= 11 && layer == DEPTH - 1;
  const int rows = cls_only ? n : n * T;
  layer_norm(vit, n * T, X, w);  // The last block still needs every K/V token.
  attention(vit, n, w + 2, cls_only);
  residual_add(vit, rows, X, vit->branch, vit->residual, cls_only);

  layer_norm(vit, rows, vit->residual, w + 6);
  linear(vit, vit->kernel[LINEAR_GELU], rows, D, HIDDEN_DIM,
         vit->norm, vit->W[w + 8], vit->W[w + 9], vit->hidden, LINEAR_GELU);
  const int prefetch_fc2 = vit->fc2_prefetch && !cls_only;
  linear(vit, prefetch_fc2 ? vit->fc2_prefetch : vit->kernel[LINEAR_BIAS], rows, HIDDEN_DIM, D,
         vit->hidden, vit->W[w + 10], vit->W[w + 11], vit->branch,
         prefetch_fc2 ? PROFILE_FC2_PREFETCH : PROFILE_FC2);
  residual_add(vit, rows, vit->residual, vit->branch, Y, 0);
}

static void classify(const ViT *vit, int n, cl_mem X) {
  layer_norm(vit, n, X, 148);  // Only the class token from each image.
  cl_kernel kernel = vit->kernel[CLASSIFIER];
  SET_ARG(kernel, 0, vit->norm);
  SET_ARG(kernel, 1, vit->W[150]);
  SET_ARG(kernel, 2, vit->W[151]);
  SET_ARG(kernel, 3, vit->logits);
  launch_1d(vit, kernel, n * NUM_CLASSES);

  kernel = vit->kernel[SOFTMAX_CLASSES];
  SET_ARG(kernel, 0, vit->logits);
  launch_1d(vit, kernel, n);
}

static void run_compute_batch(ViT *vit, int n, cl_mem image, int batch_index,
                             cl_event upload_ready) {
  vit->trace_batch = batch_index;
  patch_embedding(vit, n, image, upload_ready);
  // The first in-order compute command retained its dependency when enqueued.
  if (upload_ready) CHECK_ERROR(clReleaseEvent(upload_ready));
  for (int layer = 0; layer < DEPTH; ++layer)
    encoder(vit, n, layer, vit->X[layer % 2], vit->X[(layer + 1) % 2]);
  classify(vit, n, vit->X[DEPTH % 2]);
}

static void copy_staged_results(float **probabilities, const float *staging,
                                int first_image, int count) {
  for (int b = 0; b < count; ++b)
    memcpy(probabilities[first_image + b], staging + (size_t)b * NUM_CLASSES,
           NUM_CLASSES * sizeof(float));
}

void ViT_opencl(ImageData *image, Network *networks, float **probabilities) {
  if (image->c != IN_CHANS || image->h != IMG_SIZE || image->w != IMG_SIZE)
    fail("ViT-16 expects CHW images of shape 3x224x224");
  ViT vit = {0};
  vit.stage = select_stage();
  vit.batch = select_batch(vit.stage);
  vit.transfer_pipeline = vit.stage == 12;
  Profile profile = {0};
  TransferTrace transfer_trace = {0};
  const char *profile_path = getenv("VIT_PROFILE_FILE");
  const char *trace_path = getenv("VIT_TRANSFER_TRACE_FILE");
  vit.profile = profile_path && *profile_path ? &profile : NULL;
  vit.transfer_trace = trace_path && *trace_path ? &transfer_trace : NULL;
  const char *timing_path = getenv("VIT_TIMING_FILE");
  const int measure = timing_path && *timing_path;
  const double start = measure ? wall_seconds() : 0.0;
  init_opencl(&vit);
  init_buffers(&vit, networks);
  const double setup_end = measure ? wall_seconds() : 0.0;

  const int cap = vit.batch ? vit.batch : 1;
  const size_t image_bytes = IN_CHANS * IMG_SIZE * IMG_SIZE * sizeof(float);
  float *outputs = (vit.batch && !vit.transfer_pipeline)
      ? checked_malloc((size_t)cap * NUM_CLASSES * sizeof(float)) : NULL;
  if (!vit.transfer_pipeline) {
    for (int i = 0; i < image->n; i += cap) {
      const int n = image->n - i < cap ? image->n - i : cap;
      const int batch_index = i / cap;
      vit.trace_batch = batch_index;
      for (int b = 0; b < n; ++b) {
        cl_event event = NULL;
        CHECK_ERROR(clEnqueueWriteBuffer(vit.queue, vit.image, CL_FALSE,
                                        (size_t)b * image_bytes, image_bytes,
                                        image[i + b].data, 0, NULL,
                                        vit.transfer_trace ? &event : NULL));
        if (vit.transfer_trace) {
          trace_event(&vit, event, TRACE_UPLOAD, batch_index, 0, b);
          CHECK_ERROR(clReleaseEvent(event));
        }
      }
      run_compute_batch(&vit, n, vit.image, batch_index, NULL);
      cl_event read_event = NULL;
      CHECK_ERROR(clEnqueueReadBuffer(vit.queue, vit.logits, CL_TRUE, 0,
                                     (size_t)n * NUM_CLASSES * sizeof(float),
                                     outputs ? outputs : probabilities[i], 0, NULL,
                                     vit.transfer_trace ? &read_event : NULL));
      if (vit.transfer_trace) {
        trace_event(&vit, read_event, TRACE_READ, batch_index, 0, 0);
        CHECK_ERROR(clReleaseEvent(read_event));
      }
      if (outputs) copy_staged_results(probabilities, outputs, i, n);
    }
  } else {
    float *staging[2] = {
      checked_malloc((size_t)cap * NUM_CLASSES * sizeof(float)),
      checked_malloc((size_t)cap * NUM_CLASSES * sizeof(float))
    };
    cl_event slot_compute_done[2] = {NULL, NULL};
    cl_event read_events[2] = {NULL, NULL};
    int read_first_image[2] = {0, 0};
    int read_count[2] = {0, 0};

    for (int i = 0; i < image->n; i += cap) {
      const int n = image->n - i < cap ? image->n - i : cap;
      const int batch_index = i / cap;
      const int slot = batch_index & 1;
      cl_mem input = slot ? vit.image_alt : vit.image;
      vit.trace_batch = batch_index;
      cl_event upload_ready = NULL;
      for (int b = 0; b < n; ++b) {
        const cl_uint wait_count = (b == 0 && slot_compute_done[slot]) ? 1 : 0;
        const cl_event *wait_events = wait_count ? &slot_compute_done[slot] : NULL;
        cl_event event = NULL;
        const int need_event = vit.transfer_trace || b == n - 1;
        CHECK_ERROR(clEnqueueWriteBuffer(vit.upload_queue, input, CL_FALSE,
                                        (size_t)b * image_bytes, image_bytes,
                                        image[i + b].data, wait_count, wait_events,
                                        need_event ? &event : NULL));
        if (vit.transfer_trace) trace_event(&vit, event, TRACE_UPLOAD, batch_index, slot, b);
        if (need_event) {
          if (b == n - 1) upload_ready = event;
          else CHECK_ERROR(clReleaseEvent(event));
        }
        if (b == 0 && slot_compute_done[slot]) {
          CHECK_ERROR(clReleaseEvent(slot_compute_done[slot]));
          slot_compute_done[slot] = NULL;
        }
      }
      // Submit H2D commands before another in-order queue waits on their event.
      CHECK_ERROR(clFlush(vit.upload_queue));
      run_compute_batch(&vit, n, input, batch_index, upload_ready);
      cl_event compute_done = NULL;
      CHECK_ERROR(clEnqueueMarkerWithWaitList(vit.queue, 0, NULL, &compute_done));
      // This event is consumed by the upload queue before its input slot is overwritten.
      CHECK_ERROR(clFlush(vit.queue));
      slot_compute_done[slot] = compute_done;

      // The compute queue's in-order read from batch i-2 is the only host staging
      // slot reuse point; wait and copy before the next nonblocking read overwrites it.
      if (read_events[slot]) {
        CHECK_ERROR(clWaitForEvents(1, &read_events[slot]));
        copy_staged_results(probabilities, staging[slot], read_first_image[slot], read_count[slot]);
        CHECK_ERROR(clReleaseEvent(read_events[slot]));
      }
      cl_event read_event = NULL;
      CHECK_ERROR(clEnqueueReadBuffer(vit.queue, vit.logits, CL_FALSE, 0,
                                     (size_t)n * NUM_CLASSES * sizeof(float), staging[slot],
                                     0, NULL, &read_event));
      if (vit.transfer_trace) trace_event(&vit, read_event, TRACE_READ, batch_index, slot, 0);
      read_events[slot] = read_event;
      read_first_image[slot] = i;
      read_count[slot] = n;
    }
    for (int slot = 0; slot < 2; ++slot) {
      if (read_events[slot]) {
        CHECK_ERROR(clWaitForEvents(1, &read_events[slot]));
        copy_staged_results(probabilities, staging[slot], read_first_image[slot], read_count[slot]);
        CHECK_ERROR(clReleaseEvent(read_events[slot]));
      }
      if (slot_compute_done[slot]) CHECK_ERROR(clReleaseEvent(slot_compute_done[slot]));
      free(staging[slot]);
    }
  }
  free(outputs);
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
  if (vit.transfer_trace) {
    const char *gpu_env = getenv("VIT_GPU");
    const int gpu = gpu_env && *gpu_env ? (int)strtol(gpu_env, NULL, 10) : 0;
    save_transfer_trace(&transfer_trace, trace_path, gpu, vit.stage, image->n);
  }
}
