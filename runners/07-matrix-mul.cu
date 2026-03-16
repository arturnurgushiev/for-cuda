#include <vector>
#include <fstream>
#include <cstdlib>
#include <cuda_runtime.h>
#include <MatrixMul.cuh>

static inline int side(int b) {
  return b == 64 ? 8 : (b == 256 ? 16 : 32);
}

int main() {
  std::vector<int> dims{256, 512, 1024, 1536, 2048};
  std::vector<int> blocks{64, 256, 1024};
  int reps = 5;

  std::ofstream out("data/07-matrix-mul.csv");
  if (!out)
    return 1;
  out << "n,block,avg_ms\n";

  for (int n : dims) {
    size_t szA = 1ULL * n * n * sizeof(float);
    size_t szB = szA, szC = szA;
    std::vector<float> hA(1ULL * n * n), hB(1ULL * n * n);
    for (size_t i = 0; i < 1ULL * n * n; ++i) {
      hA[i] = 0.001f * (i % n) + 0.01f * (i / n);
      hB[i] = ((i % n) % 7) * 0.1f;
    }

    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    cudaMalloc(&dA, szA);
    cudaMalloc(&dB, szB);
    cudaMalloc(&dC, szC);
    cudaMemcpy(dA, hA.data(), szA, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB.data(), szB, cudaMemcpyHostToDevice);

    for (int tb : blocks) {
      int bx = side(tb), by = side(tb);
      dim3 block(bx, by);
      dim3 grid((n + bx - 1) / bx, (n + by - 1) / by);

      MatrixMul<<<grid, block>>>(n, n, n, dA, dB, dC);
      cudaDeviceSynchronize();

      cudaEvent_t s, e;
      cudaEventCreate(&s);
      cudaEventCreate(&e);
      cudaEventRecord(s);
      for (int r = 0; r < reps; ++r) {
        MatrixMul<<<grid, block>>>(n, n, n, dA, dB, dC);
      }
      cudaEventRecord(e);
      cudaEventSynchronize(e);
      float ms = 0.f;
      cudaEventElapsedTime(&ms, s, e);
      cudaEventDestroy(s);
      cudaEventDestroy(e);

      out << n << "," << tb << "," << (ms / reps) << "\n";
    }

    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
  }

  out.close();
  return 0;
}
