#include <vector>
#include <fstream>
#include <cuda_runtime.h>
#include <Filter.cuh>

int main() {
  std::vector<int> sizes{1024,   4096,    16384,   65536,
                         262144, 1048576, 4194304, 16777216};
  std::vector<int> blocks{128, 256, 512};
  int reps = 5;

  std::ofstream out("data/08-filter.csv");
  if (!out)
    return 1;
  out << "n,block,avg_ms\n";

  int nmax = sizes.back();
  std::vector<float> h(nmax);
  for (int i = 0; i < nmax; ++i) h[i] = 0.001f * (i % 1000);

  float *darr = nullptr, *dres = nullptr, *daux1 = nullptr, *daux2 = nullptr,
        *dval = nullptr;
  cudaMalloc(&darr, nmax * sizeof(float));
  cudaMalloc(&dres, nmax * sizeof(float));
  cudaMalloc(&daux1, sizeof(float));
  cudaMalloc(&daux2, nmax * sizeof(float));
  cudaMalloc(&dval, sizeof(float));

  float thr = 0.5f;
  cudaMemcpy(darr, h.data(), nmax * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(dval, &thr, sizeof(float), cudaMemcpyHostToDevice);

  for (int b : blocks) {
    for (int n : sizes) {
      int grid = (n + b - 1) / b;
      cudaMemset(daux1, 0, sizeof(int));
      Filter<<<grid, b, size_t(b) * sizeof(int)>>>(n, darr, GT, dval, dres,
                                                   daux1, daux2);
      cudaDeviceSynchronize();

      cudaEvent_t s, e;
      cudaEventCreate(&s);
      cudaEventCreate(&e);
      cudaEventRecord(s);
      for (int r = 0; r < reps; ++r) {
        cudaMemset(daux1, 0, sizeof(int));
        Filter<<<grid, b, size_t(b) * sizeof(int)>>>(n, darr, GT, dval, dres,
                                                     daux1, daux2);
      }
      cudaEventRecord(e);
      cudaEventSynchronize(e);
      float ms = 0.f;
      cudaEventElapsedTime(&ms, s, e);
      cudaEventDestroy(s);
      cudaEventDestroy(e);

      out << n << "," << b << "," << (ms / reps) << "\n";
    }
  }

  out.close();
  cudaFree(darr);
  cudaFree(dres);
  cudaFree(daux1);
  cudaFree(daux2);
  cudaFree(dval);
  return 0;
}
