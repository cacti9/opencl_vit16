#ifndef ATTENTION_TEST_COMMON_H
#define ATTENTION_TEST_COMMON_H

#include <stddef.h>

// Same Network definition as the supplied FFN test. size counts floats.
typedef struct {
    float *data;
    size_t size;
} Network;

// Study interface for combined QKV; match the actual exam header when provided.
// One image: input/output [197,768]; weights stored [output,input].
// qkv_weight=[Wq;Wk;Wv] [2304,768], qkv_bias=[bq;bk;bv] [2304].
// out_weight [768,768], out_bias [768]. Network.size counts floats.
void attention_block_opencl(
    float *input, float *output,
    Network qkv_weight, Network qkv_bias,
    Network out_weight, Network out_bias);

#endif
