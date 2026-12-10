# OpenCL ViT-B/16 baseline

The full forward pass runs on the GPU. All 12 encoder layers use the same shapes. Select a stage with `VIT_STAGE` (default: 11, [class-token-only final block](docs/stage-11.md)). Attention stays separate for each image. See [the stage comparison](docs/stages.md) for results.

## Build and check

Run from `Transformer_Project/` so the executable can find `Data/`, `Network/`, and the kernel sources. Install OpenCL development headers, the ICD loader, and a GPU driver/runtime.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/vit                       # default Stage 11, batch size 4; checks all 100 images
VIT_BATCH=2 ./build/vit           # Stage 11, batch size 2
VIT_STAGE=10 ./build/vit          # all tokens through the final block
VIT_STAGE=9 ./build/vit           # original QKV tile with the larger FC1 tile
VIT_STAGE=8 ./build/vit           # original FC1 tile with tuned softmax
VIT_STAGE=7 ./build/vit           # micro-batched path with original softmax
VIT_STAGE=5 ./build/vit           # original one-image path
VIT_STAGE=0 ./build/vit           # scalar baseline
VIT_GPU=1 ./build/vit             # second OpenCL GPU
./build/vit_cpu                   # original sequential forward pass; much slower
```

Windows: use CMake with a recent MSVC and an OpenCL SDK, then run `.\build\Release\vit.exe` from the project root. If CMake cannot find the SDK, set `OpenCL_INCLUDE_DIR` and `OpenCL_LIBRARY` to its include directory and import library.

Both targets use the unchanged course `Main.c`. The GPU target links `ViT_entry.c` in place of `ViT_seq.c`, so the same call runs on OpenCL without changing the driver's output. The original `clock()` timer is not a portable wall-time measurement. Set `VIT_TIMING_FILE=/path/to/timing.csv` to record monotonic wall time for OpenCL setup, the full forward loop (including image transfers), and cleanup. Use an external wall timer to include file I/O and comparison. Separately, `VIT_PROFILE_FILE=/path/to/events.csv` records summed OpenCL kernel times per operation.

## Experimental Tensor Core projections

Stage 11's FP32 path is still the default. On the experimental branch, opt in with:

```sh
VIT_GPU=1 VIT_FC2_TENSOR=1 ./build/vit  # FC2 only
VIT_GPU=1 VIT_QKV_TENSOR=1 ./build/vit  # QKV only
```

`ViT_opencl.c` loads `kernel_fc2_tensor.cl` only when either path is enabled. It uses NVIDIA inline PTX without CUDA runtime or cuBLAS. Both paths were tested on Linux with the RTX 5090 and RTX 4060 Ti, not on native Windows. Leave both flags unset for the original FP32 path. See the [FC2 report](docs/tensor-core-fc2.md) and [QKV report](docs/tensor-core-qkv.md) for correctness, timings, and how to enable both.

## Optimization notes

See [Stage 0](docs/stage-0.md) for the baseline choices and [Stage 6](docs/stage-6.md) for the initial FC2 sweep. The [Stage 10 report](docs/stage-10.md#rtx-4060-compatibility-and-grading-preflight) explains the launch fallback and the RTX 4060 grading preflight.
