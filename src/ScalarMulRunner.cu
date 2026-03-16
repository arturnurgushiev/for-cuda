#include <vector>
#include <cuda_runtime.h>
#include <ScalarMulRunner.cuh>
#include <ScalarMul.cuh>

static __global__ void ReduceToScalar(int n, const float* in, float* out) {
  int tid = threadIdx.x;
  int step = blockDim.x;

  float s = 0.0f;
  for (int i = tid; i < n; i += step) {
    s += in[i];
  }

  extern __shared__ float sh[];
  sh[tid] = s;
  __syncthreads();

  for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
    if (tid < off) {

      sh[tid] += sh[tid + off];

    }
    __syncthreads();
  }
  if (tid == 0) {
    *out = sh[0];
  }
}

float ScalarMulTwoReductions(int numElements, float* vector1, float* vector2,
                             int blockSize) {
  if (numElements <= 0) {
    return 0.0f;
  }

  int blocks = (numElements + blockSize - 1) / blockSize;
  float *dpart = nullptr, *dres = nullptr, res = 0.0f;
  cudaMalloc(&dpart, blocks * sizeof(float));
  cudaMalloc(&dres, sizeof(float));

  ScalarMulBlock<<<blocks, blockSize, size_t(blockSize) * sizeof(float)>>>(
      numElements, vector1, vector2, dpart);
  cudaDeviceSynchronize();

  ReduceToScalar<<<1, blockSize, size_t(blockSize) * sizeof(float)>>>(
      blocks, dpart, dres);
  cudaDeviceSynchronize();

  cudaMemcpy(&res, dres, sizeof(float), cudaMemcpyDeviceToHost);
  cudaFree(dpart);
  cudaFree(dres);
  return res;
}

float ScalarMulSumPlusReduction(int numElements, float* vector1, float* vector2,
                                int blockSize) {
  if (numElements <= 0) {
    return 0.0f;
  }

  int blocks = (numElements + blockSize - 1) / blockSize;
  float *dpart = nullptr, res = 0.0f;
  cudaMalloc(&dpart, blocks * sizeof(float));

  ScalarMulBlock<<<blocks, blockSize, size_t(blockSize) * sizeof(float)>>>(
      numElements, vector1, vector2, dpart);
  cudaDeviceSynchronize();

  std::vector<float> hpart(blocks);

  cudaMemcpy(hpart.data(), dpart, blocks * sizeof(float),
             cudaMemcpyDeviceToHost);

  for (int i = 0; i < blocks; ++i) {
    res += hpart[i];
  }

  cudaFree(dpart);
  return res;
}