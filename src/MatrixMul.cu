#include <MatrixMul.cuh>

__global__ void MatrixMul(int heightA, int widthA, int widthB, float* matrixA,
                          float* matrixB, float* matrixResult) {
  __shared__ float As[32 * 32];
  __shared__ float Bs[32 * 32];

  int tx = threadIdx.x, ty = threadIdx.y;
  int row = blockIdx.y * blockDim.y + ty;
  int col = blockIdx.x * blockDim.x + tx;

  int T = blockDim.x;
  int tiles = (widthA + T - 1) / T;

  float s = 0.0f;
  for (int t = 0; t < tiles; ++t) {
    int aCol = t * T + tx;
    int bRow = t * T + ty;

    As[ty * 32 + tx] =
        (row < heightA && aCol < widthA) ? matrixA[row * widthA + aCol] : 0.0f;
    Bs[ty * 32 + tx] =
        (bRow < widthA && col < widthB) ? matrixB[bRow * widthB + col] : 0.0f;
    __syncthreads();

    int K = widthA - t * T;
    if (K > T) {
      K = T;
    }

    for (int k = 0; k < K; ++k) {
      s += As[ty * 32 + k] * Bs[k * 32 + tx];
    }
    __syncthreads();
  }

  if (row < heightA && col < widthB) {
    matrixResult[row * widthB + col] = s;
  }
}
