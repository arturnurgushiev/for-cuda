#include <vector>
#include <fstream>
#include <cstdlib>
#include <cuda_runtime.h>
#include <MatrixVectorMul.cuh>

int main() {
  std::vector<int> ks{256, 512, 1024, 2048, 4096};
  std::vector<int> blocks{128, 256, 512};
  int reps = 5;

  std::ofstream out("data/04-matrix-vector-mul.csv");
  if (!out)
    return 1;
  out << "n,block,avg_ms\n";

  for (int k : ks) {
    int h = k, w = k;
    std::vector<float> A(1LL * h * w), x(w);
    for (int i = 0; i < h; ++i)
      for (int j = 0; j < w; ++j) A[1LL * i * w + j] = 0.001f * j + 0.01f * i;
    for (int j = 0; j < w; ++j) x[j] = 1.0f;

    float *dA = nullptr, *dx = nullptr, *dy = nullptr;
    cudaMalloc(&dA, 1LL * h * w * sizeof(float));
    cudaMalloc(&dx, w * sizeof(float));
    cudaMalloc(&dy, h * sizeof(float));
    cudaMemcpy(dA, A.data(), 1LL * h * w * sizeof(float),
               cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), w * sizeof(float), cudaMemcpyHostToDevice);

    for (int b : blocks) {
      dim3 block(b, 1, 1);
      dim3 grid((h + b - 1) / b, 1, 1);

      MatrixVectorMul<<<grid, block>>>(h, w, dA, dx, dy);
      cudaDeviceSynchronize();

      cudaEvent_t s, e;
      cudaEventCreate(&s);
      cudaEventCreate(&e);
      cudaEventRecord(s);
      for (int r = 0; r < reps; ++r)
        MatrixVectorMul<<<grid, block>>>(h, w, dA, dx, dy);
      cudaEventRecord(e);
      cudaEventSynchronize(e);
      float ms = 0.f;
      cudaEventElapsedTime(&ms, s, e);
      cudaEventDestroy(s);
      cudaEventDestroy(e);

      out << k << "," << b << "," << (ms / reps) << "\n";
    }

    cudaFree(dA);
    cudaFree(dx);
    cudaFree(dy);
  }

  out.close();
  return 0;
}
