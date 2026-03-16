#include <ScalarMul.cuh>

/*
 * Calculates scalar multiplication for block
 */
__global__
void ScalarMulBlock(int numElements, float* vector1, float* vector2, float *result) {
  int tid  = threadIdx.x;
  int bsz  = blockDim.x;
  int gid0 = blockIdx.x * bsz + tid;
  int step = gridDim.x * bsz;

  float s = 0.0f;
  for (int i = gid0; i < numElements; i += step) {
    s += vector1[i] * vector2[i];
  }

  extern __shared__ float sh[];
  sh[tid] = s;
  __syncthreads();
  for (int off = bsz >> 1; off > 0; off >>= 1) {

    if (tid < off) {

      sh[tid] += sh[tid + off];

    }
    __syncthreads();
  }

  if (tid == 0) {
    result[blockIdx.x] = sh[0];
  }
}

