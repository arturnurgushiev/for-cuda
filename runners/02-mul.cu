#include <vector>
#include <fstream>
#include <iostream>
#include <filesystem>
#include <cuda_runtime.h>
#include "KernelMul.cuh"

int main() {
  std::vector<int> sizes = {1024,   4096,    16384,   65536,
                            262144, 1048576, 4194304, 16777216};
  std::vector<int> blocks = {64, 128, 256, 512};
  int reps = 5;
  std::cout << "Start" << std::endl;
  std::ofstream out("data/02-mul.csv");
  if (!out.good())
    return 1;
  out << "n,block,avg_ms\n";

  int nmax = sizes.back();
  std::vector<float> hx(nmax), hy(nmax);
  for (int i = 0; i < nmax; ++i) {
    hx[i] = 0.001f * i;
    hy[i] = 1.0f;
  }

  float *dx = nullptr, *dy = nullptr, *dz = nullptr;
  cudaMalloc(&dx, nmax * sizeof(float));
  cudaMalloc(&dy, nmax * sizeof(float));
  cudaMalloc(&dz, nmax * sizeof(float));
  cudaMemcpy(dx, hx.data(), nmax * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(dy, hy.data(), nmax * sizeof(float), cudaMemcpyHostToDevice);

  for (int b : blocks) {
    for (int n : sizes) {
      int grid = (n + b - 1) / b;

      KernelMul<<<grid, b>>>(n, dx, dy, dz);
      cudaDeviceSynchronize();

      cudaEvent_t start, stop;
      cudaEventCreate(&start);
      cudaEventCreate(&stop);

      cudaEventRecord(start);
      for (int r = 0; r < reps; ++r) {
        KernelMul<<<grid, b>>>(n, dx, dy, dz);
      }
      cudaEventRecord(stop);
      cudaEventSynchronize(stop);

      float ms = 0.0f;
      cudaEventElapsedTime(&ms, start, stop);
      cudaEventDestroy(start);
      cudaEventDestroy(stop);
      std::cout << ms << std::endl;
      out << n << "," << b << "," << (ms / reps) << "\n";
    }
  }

  out.close();
  cudaFree(dx);
  cudaFree(dy);
  cudaFree(dz);
  return 0;
}
