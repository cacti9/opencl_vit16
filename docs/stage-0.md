# Stage 0: Scalar matmul baseline

The whole forward pass runs on the GPU, one image at a time. [`kernel_scalar.cl`](../kernel_scalar.cl) assigns one work-item per output element. Each work-item loops over `K`, accumulating FP32 results with scalar FMA. This covers the patch/attention/MLP projections, QKᵀ, and PV. There is no local-memory tile, register block, or vector load/store in those matmuls. Attention's row softmax is a separate reduction and is unchanged across stages.

## Fixed baseline choices

| Change | What it avoids |
|---|---|
| **Keep each step’s results on the GPU** | The next step can use those results right away, without copying them back to the CPU. The CPU sends the image once and gets back only the final class probabilities. |
| **Set up OpenCL and upload weights once** | Rebuilding kernels or re-uploading weights for each image. |
| **Allocate scratch buffers once and reuse them** | Allocating intermediates per image or encoder layer. Two buffers alternate as encoder input and output. |
| **Use GEMM for patch projection** | A separate output transpose: the GEMM writes patch tokens directly in `[token, feature]` order. There is still a patch-packing kernel. |
| **Combine class-token insertion with positional addition** | An extra kernel and intermediate buffer. |
| **Apply GELU in the FC1 store** | A separate GELU launch and a read/write of the FC1 output. |
| **Normalize only the class token at the end** | Computing final LayerNorm for the other 196 tokens, which the classifier never uses. |

## Optimization opportunities

Compare matmul stages with the same host pipeline, softmax, and FC1 GELU. These are broader follow-up opportunities.

| Where | Try next | What to measure |
|---|---|---|
| Profiling | Use OpenCL events to time transfers and stages. Measure startup and steady-state separately. | End-to-end wall time, per-stage GPU time, and images/s. |
| FC1/FC2 and projections | Tune `BM/BN/BK/TM/TN` on `M=197` and test batching independent images to increase the number of output tiles. The MLP contributes about 64% of encoder MACs, not necessarily 64% of latency. | GEMM event times and end-to-end speedup. |
| LayerNorm | Replace one work-item per token with one work-group per token. Reduce sum/sum-of-squares cooperatively and store contiguous features. | LayerNorm time and numerical agreement with the baseline. |
| Residuals | Add the skip value in the output projection and FC2 epilogues. This can remove two launches per encoder and avoid writing the separate branch buffer. | Launch count, GPU time, and whether extra register use hurts GEMM. |
| Attention | Compare the existing tiled FlashAttention-style core to the three-kernel core inside the full model. Keep each image's attention separate when batching. | Attention-core GPU time and full-model time at `T=197`. |
| Model scheduling | Batch or double-buffer images, upload ahead, and read results in chunks. Preserve result order and use events when buffers are shared across queues. | Throughput, single-image latency, transfer overlap, and extra device memory. |
| Patch and classifier | If profiling warrants it, fold patch gathering into GEMM's A loader; try a cooperative GEMV/softmax for the classifier. | Stage time before and after; avoid guessing from launch count alone. |

After each change, run the 100-image comparator. Also compare intermediate tensors or full probability vectors when changing reductions, fusion, or precision; top-1 agreement alone will not catch every error.
