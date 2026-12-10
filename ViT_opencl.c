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
#define VIT_MAX_STAGE 11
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

enum {
  PROFILE_PATCH = NUM_KERNELS, PROFILE_QKV, PROFILE_OUT, PROFILE_FC2,
  PROFILE_FC2_WEIGHT_PACK, PROFILE_FC2_TENSOR, PROFILE_QKV_WEIGHT_PACK,
  PROFILE_QKV_TENSOR, NUM_PROFILE_OPS
};
static const char *const projection_names[] = {
  "patch_projection", "qkv_projection", "out_projection", "fc2",
  "fc2_weight_pack", "fc2_tensor", "qkv_weight_pack", "qkv_tensor"
};

typedef struct {
  cl_event event;
  int op;
} ProfileEvent;

typedef struct {
  ProfileEvent *events;
  size_t count, capacity;
} Profile;

typedef struct {
  int stage, batch;
  Profile *profile;
  cl_kernel class_norm, wide_fc1, wide_qkv;
  cl_kernel cls_scores, cls_context, cls_residual;
  cl_kernel pack_tensor_weights, tensor_projection;
  cl_mem fc2_half[DEPTH - 1], qkv_half[DEPTH];
  int tensor_fc2, tensor_qkv, tensor_fc2_shared, tensor_fc2_m32, tensor_fc2_tile_k, tensor_fc2_variant;
  cl_context context;
  cl_command_queue queue;
  cl_program program;
  cl_kernel kernel[NUM_KERNELS];
  cl_mem W[NUM_WEIGHTS];
  cl_mem image, patches, patch_tokens;
  cl_mem X[2], norm, QKV, S, Z, branch, residual, hidden, logits;
} ViT;

static void launch(const ViT *vit, cl_kernel kernel, cl_uint dims,
                   const size_t *global, const size_t *local, int op);

static void fail(const char *message) {
  fprintf(stderr, "%s\n", message);
  exit(EXIT_FAILURE);
}

static int select_stage(void) {
  const char *value = getenv("VIT_STAGE");
  if (!value || !*value) return VIT_MAX_STAGE;
  char *end;
  errno = 0;
  const long stage = strtol(value, &end, 10);
  if (errno || end == value || *end || stage < 0 || stage > VIT_MAX_STAGE || stage == 6)
    fail("VIT_STAGE must be 0 through 5 or 7 through 11 (Stage 6 is a report)");
  return (int)stage;
}

static int select_tensor_fc2(ViT *vit) {
  const char *value = getenv("VIT_FC2_TENSOR");
  if (!value || !*value || !strcmp(value, "0")) return 0;
  if (strcmp(value, "1")) fail("VIT_FC2_TENSOR must be 0 or 1");
  if (vit->stage != 11) fail("VIT_FC2_TENSOR is available only with Stage 11");
  vit->tensor_fc2 = 1;
  const char *variant = getenv("VIT_FC2_TENSOR_VARIANT");
  if (variant && *variant) {
    if (!strcmp(variant, "shared")) vit->tensor_fc2_shared = 1;
    else if (!strcmp(variant, "shared_m32")) {
      vit->tensor_fc2_shared = 1;
      vit->tensor_fc2_m32 = 1;
    } else if (!strcmp(variant, "direct")) vit->tensor_fc2_shared = 0;
    else fail("VIT_FC2_TENSOR_VARIANT must be direct, shared, or shared_m32");
  } else {
    vit->tensor_fc2_shared = 1;
    vit->tensor_fc2_m32 = 1;
    vit->tensor_fc2_variant = 3;
  }
  if (variant && !strcmp(variant, "direct")) vit->tensor_fc2_variant = 1;
  else if (variant && !strcmp(variant, "shared")) vit->tensor_fc2_variant = 2;
  else if (variant && !strcmp(variant, "shared_m32")) vit->tensor_fc2_variant = 3;
  const char *tile = getenv("VIT_FC2_TILE_K");
  vit->tensor_fc2_tile_k = tile && *tile ? atoi(tile) : 32;
  if (vit->tensor_fc2_tile_k != 32 && vit->tensor_fc2_tile_k != 64)
    fail("VIT_FC2_TILE_K must be 32 or 64");
  return 1;
}

static int select_tensor_qkv(int stage) {
  const char *value = getenv("VIT_QKV_TENSOR");
  if (!value || !*value || !strcmp(value, "0")) return 0;
  if (strcmp(value, "1")) fail("VIT_QKV_TENSOR must be 0 or 1");
  if (stage != 11) fail("VIT_QKV_TENSOR is available only with Stage 11");
  return 1;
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
  const cl_command_queue_properties properties = vit->profile ? CL_QUEUE_PROFILING_ENABLE : 0;
  vit->queue = clCreateCommandQueue(vit->context, device, properties, &err);
  CHECK_ERROR(err);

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
  const int use_tensor = vit->tensor_fc2 || vit->tensor_qkv;
  char *fc2_tensor = use_tensor ? get_source_code("kernel_fc2_tensor.cl", &length[6]) : NULL;
  const char *sources[] = {common, model, matmul, softmax, fc1, cls, fc2_tensor};
  const cl_uint source_count = 2 + (matmul != NULL) + (softmax != NULL) + (fc1 != NULL) +
                               (cls != NULL) + (fc2_tensor != NULL);
  vit->program = clCreateProgramWithSource(vit->context, source_count, sources, length, &err);
  CHECK_ERROR(err);
  free(fc2_tensor);
  free(cls);
  free(fc1);
  free(softmax);
  free(matmul);
  free(model);
  free(common);

  char options[160];
  snprintf(options, sizeof(options), "-cl-std=CL1.2 -DVIT_STAGE=%d -DVIT_FC2_TENSOR=%d -DVIT_FC2_TILE_K=%d -DVIT_FC2_VARIANT=%d",
           vit->stage, use_tensor, vit->tensor_fc2_tile_k, vit->tensor_fc2_variant);
  err = clBuildProgram(vit->program, 1, &device, options, NULL, NULL);
  if (err == CL_SUCCESS) {
    const char *binary_path = getenv("VIT_PROGRAM_BINARY_FILE");
    if (binary_path && *binary_path) {
      size_t binary_size = 0;
      CHECK_ERROR(clGetProgramInfo(vit->program, CL_PROGRAM_BINARY_SIZES,
                                   sizeof(binary_size), &binary_size, NULL));
      unsigned char *binary = checked_malloc(binary_size);
      unsigned char *binary_ptr = binary;
      CHECK_ERROR(clGetProgramInfo(vit->program, CL_PROGRAM_BINARIES,
                                   sizeof(binary_ptr), &binary_ptr, NULL));
      FILE *binary_file = fopen(binary_path, "wb");
      if (!binary_file) { perror(binary_path); exit(EXIT_FAILURE); }
      const size_t written = fwrite(binary, 1, binary_size, binary_file);
      const int close_error = fclose(binary_file);
      if (written != binary_size || close_error != 0) {
        perror(binary_path); free(binary); exit(EXIT_FAILURE);
      }
      free(binary);
    }
  }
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
  if (use_tensor) {
    vit->pack_tensor_weights = clCreateKernel(vit->program, "fc2_pack_weights", &err);
    CHECK_ERROR(err);
    const char *tensor_name = vit->tensor_fc2_m32 ? "fc2_tensor_shared_m32" :
        vit->tensor_fc2_shared ? "fc2_tensor_shared" : "fc2_tensor_direct";
    vit->tensor_projection = clCreateKernel(vit->program, tensor_name, &err);
    CHECK_ERROR(err);
  }
}

static cl_mem make_buffer(const ViT *vit, cl_mem_flags flags, size_t n, float *data) {
  cl_int err;
  cl_mem buffer = clCreateBuffer(vit->context, flags, n * sizeof(float), data, &err);
  CHECK_ERROR(err);
  return buffer;
}

static cl_mem pack_projection(const ViT *vit, cl_mem weights, cl_int count, int op) {
  cl_int err;
  const size_t bytes = (size_t)count * sizeof(cl_ushort);
  cl_mem packed = clCreateBuffer(vit->context, CL_MEM_READ_WRITE, bytes, NULL, &err);
  CHECK_ERROR(err);
  cl_kernel kernel = vit->pack_tensor_weights;
  SET_ARG(kernel, 0, count);
  SET_ARG(kernel, 1, weights);
  SET_ARG(kernel, 2, packed);
  const size_t global = (size_t)count / 2;
  launch(vit, kernel, 1, &global, NULL, op);
  return packed;
}

static void init_buffers(ViT *vit, const Network *networks) {
  for (int i = 0; i < NUM_WEIGHTS; ++i) {
    vit->W[i] = make_buffer(vit, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                            networks[i].size, networks[i].data);
  }
  if (vit->tensor_qkv)
    for (int layer = 0; layer < DEPTH; ++layer)
      vit->qkv_half[layer] = pack_projection(vit, vit->W[4 + layer * 12 + 2], QKV_DIM * D,
                                             PROFILE_QKV_WEIGHT_PACK);
  if (vit->tensor_fc2)
    for (int layer = 0; layer < DEPTH - 1; ++layer)
      vit->fc2_half[layer] = pack_projection(vit, vit->W[4 + layer * 12 + 10], HIDDEN_DIM * D,
                                             PROFILE_FC2_WEIGHT_PACK);
  // Include the one-time GPU-side FP32->FP16 weight packing in setup timing.
  if (vit->tensor_fc2 || vit->tensor_qkv) CHECK_ERROR(clFinish(vit->queue));
  const size_t batch = vit->batch ? vit->batch : 1;
  vit->image = make_buffer(vit, CL_MEM_READ_ONLY, batch * IN_CHANS * IMG_SIZE * IMG_SIZE, NULL);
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
  const cl_mem scratch[] = {vit->image, vit->patches, vit->patch_tokens, vit->X[0], vit->X[1],
                            vit->norm, vit->QKV, vit->S, vit->Z, vit->branch, vit->residual,
                            vit->hidden, vit->logits};
  for (size_t i = 0; i < sizeof(scratch) / sizeof(scratch[0]); ++i)
    CHECK_ERROR(clReleaseMemObject(scratch[i]));
  for (int i = 0; i < NUM_WEIGHTS; ++i) CHECK_ERROR(clReleaseMemObject(vit->W[i]));
  for (int i = 0; i < DEPTH - 1; ++i)
    if (vit->fc2_half[i]) CHECK_ERROR(clReleaseMemObject(vit->fc2_half[i]));
  for (int i = 0; i < DEPTH; ++i)
    if (vit->qkv_half[i]) CHECK_ERROR(clReleaseMemObject(vit->qkv_half[i]));
  if (vit->pack_tensor_weights) CHECK_ERROR(clReleaseKernel(vit->pack_tensor_weights));
  if (vit->tensor_projection) CHECK_ERROR(clReleaseKernel(vit->tensor_projection));
  for (int i = 0; i < NUM_KERNELS; ++i) CHECK_ERROR(clReleaseKernel(vit->kernel[i]));
  if (vit->class_norm) CHECK_ERROR(clReleaseKernel(vit->class_norm));
  if (vit->wide_fc1) CHECK_ERROR(clReleaseKernel(vit->wide_fc1));
  if (vit->wide_qkv) CHECK_ERROR(clReleaseKernel(vit->wide_qkv));
  if (vit->cls_scores) CHECK_ERROR(clReleaseKernel(vit->cls_scores));
  if (vit->cls_context) CHECK_ERROR(clReleaseKernel(vit->cls_context));
  if (vit->cls_residual) CHECK_ERROR(clReleaseKernel(vit->cls_residual));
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
  const size_t bm = kernel == vit->wide_fc1 || kernel == vit->wide_qkv ? WIDE_PROJECTION_BM :
      vit->stage >= 4 ? BM : S_BM;
  const size_t bn = vit->stage >= 4 ? BN : S_BN;
  const size_t threads = vit->stage == 1 ? bm * bn : bm * bn / (TM * TN);
  const size_t global[] = {((M + bm - 1) / bm) * threads, (N + bn - 1) / bn, heads};
  const size_t local[] = {threads, 1, 1};
  launch(vit, kernel, dims, global, local, op);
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

static void tensor_linear(const ViT *vit, int M, int K, int N,
                          cl_mem A, cl_mem packed_weights, cl_mem bias, cl_mem C, int op) {
  cl_kernel kernel = vit->tensor_projection;
  SET_ARG(kernel, 0, M);
  SET_ARG(kernel, 1, K);
  SET_ARG(kernel, 2, N);
  SET_ARG(kernel, 3, A);
  SET_ARG(kernel, 4, packed_weights);
  SET_ARG(kernel, 5, bias);
  SET_ARG(kernel, 6, C);
  const size_t tile_m = vit->tensor_fc2_m32 ? 32 : 16;
  const size_t tile_n = vit->tensor_fc2_shared ? 64 : 8;
  const size_t threads = vit->tensor_fc2_m32 ? 512 : vit->tensor_fc2_shared ? 256 : 32;
  const size_t global[] = {((size_t)M + tile_m - 1) / tile_m * threads, (size_t)N / tile_n};
  const size_t local[] = {threads, 1};
  launch(vit, kernel, 2, global, local, op);
}

static void patch_embedding(const ViT *vit, int n) {
  cl_kernel kernel = vit->kernel[PACK_PATCHES];
  SET_ARG(kernel, 0, vit->image);
  SET_ARG(kernel, 1, vit->patches);
  launch_1d(vit, kernel, n * (T - 1) * D);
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
    launch(vit, kernel, 1, &global, &local, LAYER_NORM);
  } else {
    launch_1d(vit, kernel, rows);
  }
}

static void attention(const ViT *vit, int n, int layer, int w, int cls_only) {
  const int queries = cls_only ? 1 : T;
  if (vit->tensor_qkv)
    tensor_linear(vit, n * T, D, QKV_DIM, vit->norm, vit->qkv_half[layer],
                  vit->W[w + 1], vit->QKV, PROFILE_QKV_TENSOR);
  else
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
  launch(vit, kernel, 1, &softmax_global, &softmax_local, SOFTMAX_ROWS);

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
  launch(vit, kernel, 1, &global, NULL, RESIDUAL_ADD);
}

static void encoder(const ViT *vit, int n, int layer, cl_mem X, cl_mem Y) {
  const int w = 4 + layer * 12;
  const int cls_only = vit->stage >= 11 && layer == DEPTH - 1;
  const int rows = cls_only ? n : n * T;
  layer_norm(vit, n * T, X, w);  // The last block still needs every K/V token.
  attention(vit, n, layer, w + 2, cls_only);
  residual_add(vit, rows, X, vit->branch, vit->residual, cls_only);

  layer_norm(vit, rows, vit->residual, w + 6);
  linear(vit, vit->kernel[LINEAR_GELU], rows, D, HIDDEN_DIM,
         vit->norm, vit->W[w + 8], vit->W[w + 9], vit->hidden, LINEAR_GELU);
  if (vit->tensor_fc2 && layer < DEPTH - 1)
    tensor_linear(vit, rows, HIDDEN_DIM, D, vit->hidden, vit->fc2_half[layer],
                  vit->W[w + 11], vit->branch, PROFILE_FC2_TENSOR);
  else
    linear(vit, vit->kernel[LINEAR_BIAS], rows, HIDDEN_DIM, D,
           vit->hidden, vit->W[w + 10], vit->W[w + 11], vit->branch, PROFILE_FC2);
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

void ViT_opencl(ImageData *image, Network *networks, float **probabilities) {
  if (image->c != IN_CHANS || image->h != IMG_SIZE || image->w != IMG_SIZE)
    fail("ViT-16 expects CHW images of shape 3x224x224");
  ViT vit = {0};
  vit.stage = select_stage();
  vit.batch = select_batch(vit.stage);
  select_tensor_fc2(&vit);
  vit.tensor_qkv = select_tensor_qkv(vit.stage);
  if (vit.tensor_qkv) {
    if (vit.tensor_fc2 && (vit.tensor_fc2_variant != 3 || vit.tensor_fc2_tile_k != 32))
      fail("Tensor QKV with Tensor FC2 requires VIT_FC2_TENSOR_VARIANT=shared_m32 and VIT_FC2_TILE_K=32");
    // Both projections use the same compiled 32x64x32 kernel.
    vit.tensor_fc2_shared = vit.tensor_fc2_m32 = 1;
    vit.tensor_fc2_variant = 3;
    vit.tensor_fc2_tile_k = 32;
  }
  Profile profile = {0};
  const char *profile_path = getenv("VIT_PROFILE_FILE");
  vit.profile = profile_path && *profile_path ? &profile : NULL;
  const char *timing_path = getenv("VIT_TIMING_FILE");
  const int measure = timing_path && *timing_path;
  const double start = measure ? wall_seconds() : 0.0;
  init_opencl(&vit);
  init_buffers(&vit, networks);
  const double setup_end = measure ? wall_seconds() : 0.0;

  const int cap = vit.batch ? vit.batch : 1;
  const size_t image_bytes = IN_CHANS * IMG_SIZE * IMG_SIZE * sizeof(float);
  float *outputs = vit.batch ? checked_malloc((size_t)cap * NUM_CLASSES * sizeof(float)) : NULL;
  for (int i = 0; i < image->n; i += cap) {
    const int n = image->n - i < cap ? image->n - i : cap;
    for (int b = 0; b < n; ++b)
      CHECK_ERROR(clEnqueueWriteBuffer(vit.queue, vit.image, CL_FALSE, b * image_bytes,
                                      image_bytes, image[i + b].data, 0, NULL, NULL));
    patch_embedding(&vit, n);
    for (int layer = 0; layer < DEPTH; ++layer)
      encoder(&vit, n, layer, vit.X[layer % 2], vit.X[(layer + 1) % 2]);
    classify(&vit, n, vit.X[DEPTH % 2]);
    // One blocking read for the whole micro-batch, including the last partial one.
    CHECK_ERROR(clEnqueueReadBuffer(vit.queue, vit.logits, CL_TRUE, 0,
                                   (size_t)n * NUM_CLASSES * sizeof(float),
                                   outputs ? outputs : probabilities[i], 0, NULL, NULL));
    if (outputs)
      for (int b = 0; b < n; ++b)
        memcpy(probabilities[i + b], outputs + b * NUM_CLASSES, NUM_CLASSES * sizeof(float));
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
}
