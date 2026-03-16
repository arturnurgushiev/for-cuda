#include <vector>
#include <fstream>
#include <cstdlib>
#include <cuda_runtime.h>
#include <ScalarMulRunner.cuh>

int main() {
  std::vector<int> sizes{1024,   4096,    16384,   65536,
                         262144, 1048576, 4194304, 16777216};
  std::vector<int> blocks{64, 128, 256, 512};
  int reps = 5;

  std::ofstream out("data/05-scalar-mul.csv");
  if (!out)
    return 1;
  out << "n,block,avg_ms\n";

  int nmax = sizes.back();
  std::vector<float> hx(nmax), hy(nmax);
  for (int i = 0; i < nmax; ++i) {
    hx[i] = 0.001f * i;
    hy[i] = 1.0f;
  }

  float *dx = nullptr, *dy = nullptr;
  cudaMalloc(&dx, nmax * sizeof(float));
  cudaMalloc(&dy, nmax * sizeof(float));
  cudaMemcpy(dx, hx.data(), nmax * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(dy, hy.data(), nmax * sizeof(float), cudaMemcpyHostToDevice);

  for (int b : blocks) {
    for (int n : sizes) {
      float warm = ScalarMulTwoReductions(n, dx, dy, b);
      cudaEvent_t s, e;
      cudaEventCreate(&s);
      cudaEventCreate(&e);
      cudaEventRecord(s);
      for (int r = 0; r < reps; ++r) {
        (void)ScalarMulTwoReductions(n, dx, dy, b);
      }
      cudaEventRecord(e);
      cudaEventSynchronize(e);
      float ms = 0;
      cudaEventElapsedTime(&ms, s, e);
      cudaEventDestroy(s);
      cudaEventDestroy(e);
      out << n << "," << b << "," << (ms / reps) << "\n";
      (void)warm;
    }
  }
  out.close();
  cudaFree(dx);
  cudaFree(dy);
  return 0;
}
