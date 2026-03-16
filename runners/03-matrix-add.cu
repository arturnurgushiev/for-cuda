#include <vector>
#include <fstream>
#include <filesystem>
#include <cuda_runtime.h>
#include <KernelMatrixAdd.cuh>

static inline int s2(int b) {
  return b == 64 ? 8 : (b == 256 ? 16 : 32);
}

int main() {
  std::vector<int> dims = {256, 512, 1024, 2048};
  std::vector<int> blocks = {64, 256, 1024};
  int reps = 5;

  std::ofstream out("data/03-matrix-add.csv");
  if (!out.good())
    return 1;
  out << "n,block,avg_ms,h,w\n";

  for (int k : dims) {
    int h = k, w = k;
    std::vector<float> A(h * w), B(h * w);
    for (int i = 0; i < h * w; ++i) {
      A[i] = 0.1f * (i % w) + 0.001f * (i / w);
      B[i] = 1.0f;
    }

    for (int b : blocks) {
      int bx = s2(b), by = s2(b);
      float *dA = nullptr, *dB = nullptr, *dC = nullptr;
      size_t pA = 0, pB = 0, pC = 0;

      cudaMallocPitch(&dA, &pA, w * sizeof(float), h);
      cudaMallocPitch(&dB, &pB, w * sizeof(float), h);
      cudaMallocPitch(&dC, &pC, w * sizeof(float), h);

      if (!(pA == pB && pA == pC)) {
        if (dA)
          cudaFree(dA);
        if (dB)
          cudaFree(dB);
        if (dC)
          cudaFree(dC);
        continue;
      }
      int pitch = static_cast<int>(pA / sizeof(float));

      cudaMemcpy2D(dA, pA, A.data(), w * sizeof(float), w * sizeof(float), h,
                   cudaMemcpyHostToDevice);
      cudaMemcpy2D(dB, pB, B.data(), w * sizeof(float), w * sizeof(float), h,
                   cudaMemcpyHostToDevice);

      dim3 block(bx, by);
      dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);

      KernelMatrixAdd<<<grid, block>>>(h, w, pitch, dA, dB, dC);
      cudaDeviceSynchronize();

      cudaEvent_t st, sp;
      cudaEventCreate(&st);
      cudaEventCreate(&sp);
      cudaEventRecord(st);
      for (int r = 0; r < reps; ++r) {
        KernelMatrixAdd<<<grid, block>>>(h, w, pitch, dA, dB, dC);
      }
      cudaEventRecord(sp);
      cudaEventSynchronize(sp);
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, st, sp);
      cudaEventDestroy(st);
      cudaEventDestroy(sp);

      out << (1LL * h * w) << "," << b << "," << (ms / reps) << "," << h << ","
          << w << "\n";

      cudaFree(dA);
      cudaFree(dB);
      cudaFree(dC);
    }
  }
  out.close();
  return 0;
}
