#include <MatrixVectorMul.cuh>

__global__ void MatrixVectorMul(int height, int width, float* matrix, float* vector, float* result) {
  int tid = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
  int bid = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  int bsz = blockDim.x * blockDim.y * blockDim.z;
  int gsz = gridDim.x * gridDim.y * gridDim.z;
  int gid = bid * bsz + tid;
  int step = bsz * gsz;

  for (int r = gid; r < height; r += step) {
    float s = 0.0f;
    int base = r * width;
    for (int c = 0; c < width; ++c) {
      s += matrix[base + c] * vector[c];
    }
    result[r] = s;
  }
}
