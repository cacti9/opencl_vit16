#include "ViT_seq.h"
#include "ViT_opencl.h"

// The unchanged course Main.c calls ViT_seq. In the GPU executable, link
// this entry point instead of ViT_seq.c to dispatch that call to OpenCL.
void ViT_seq(ImageData *image, Network *networks, float **probabilities) {
  ViT_opencl(image, networks, probabilities);
}
