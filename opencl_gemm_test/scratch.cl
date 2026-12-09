#define TM 4
#define TN 4
#define BK 16
#define BM 32
#define BN 64

#define NUM_THREADS ((BM*BN)/(TM*TN))

inline float4 gelu4(float4 x) {
  return 0.5f * x * (1.f + erf(x*0.70710678118f));
}

__kernel void ffn(const int M,
             const int K,
             const int N,
             __global const float* A,
             __global const float* B,
             __global const float* bias,
             __global float* C) {
  const int cRow = get_group_id(0);
  const int cCol = get_group_id(1);
  const int threadId = get_local_id(0);
  const int threadRow = threadId / (BN/TN);
  const int threadCol = threadId % (BN/TN);

  __local float4 As4[BK*BM/4];
  __local float4 Bs4[BK*BN/4];
  __local float* As = (__local float*)As4;
  __local float* Bs = (__local float*)Bs4;

  const int innerRowA = threadId / (BK/4);
  const int innerColA = threadId % (BK/4);
  const int strideA = NUM_THREADS/(BK/4);
  const int innerRowB = threadId / (BK/4);
  const int innerColB = threadId % (BK/4);
  const int strideB = NUM_THREADS/(BK/4);

  A+=cRow*BM*K;
  B+=cCol*BN*K;
  C+=cRow*BM*N + cCol*BN;
  bias+=cCol*BN;

  float threadResults[TM*TN];
  float regM[TM];
  float regN[TN];

  for(int bkIdx=0; bkIdx<K; bkIdx+=BK) {
    for(int loadOffset=0; loadOffset<BM; loadOffset+=strideA) {
      int row=loadOffset+innerRowA;
      if (BM%strideA!=0 && row>=BM) continue;
      float4 value = (float4)(0.f);
      if (cRow*BM+row<M) {
        value = ((__global const float4*)A)[row*(K/4)+innerColA];
      }
      As[(innerColA*4+0)*BM+row] = value.x;
      As[(innerColA*4+1)*BM+row] = value.y;
      As[(innerColA*4+2)*BM+row] = value.z;
      As[(innerColA*4+3)*BM+row] = value.w;
    }

    for(int loadOffset=0; loadOffset<BN; loadOffset+=strideB) {
      int row=loadOffset+innerRowB;
      if(BN%strideB!=0 && row>=BN) continue;
      float4 value = 
        ((__global const float4*)B)[row*(K/4)+innerColB];
      Bs[(innerColB*4+0)*BN+row] = value.x;
      Bs[(innerColB*4+1)*BN+row] = value.y;
      Bs[(innerColB*4+2)*BN+row] = value.z;
      Bs[(innerColB*4+3)*BN+row] = value.w;
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    A+=BK;
    B+=BK;

    for(int dotIdx=0; dotIdx<BK; ++dotIdx) {
      float4 a = As4[dotIdx*(BM/4)+threadRow];
      float4 b = Bs4[dotIdx*(BN/4)+threadCol];

      regM[0]=a.x;
      regM[1]=a.y;
      regM[2]=a.z;
      regM[3]=a.w;
      regN[0]=b.x;
      regN[1]=b.y;
      regN[2]=b.z;
      regN[3]=b.w;

      for(int resIdxM=0; resIdxM<TM; ++resIdxM) {
        for(int resIdxN=0; resIdxN<TN; ++resIdxN) {
          int idx = resIdxM*TN+resIdxN;
          threadResults[idx] =
            fma(regM[resIdxM],regN[resIdxN],threadResults[idx]);
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  float4 biasValues = ((__global const float4*)bias)[threadCol]; //???
  for(int resIdxM=0; resIdxM<TM; ++resIdxM) {
    int bRow = resIdxM+TM*threadRow;
    float4 values = (float4)(
      threadResults[resIdxM*TN+0],
      threadResults[resIdxM*TN+1],
      threadResults[resIdxM*TN+2],
      threadResults[resIdxM*TN+3]
    );
    ((__global float4*)C)[bRow*(N/4)+threadCol] =
      gelu4(biasValues+values);
  }
}