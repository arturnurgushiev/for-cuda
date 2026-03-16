#include <KernelMul.cuh>

__global__ void KernelMul(int numElements, float* x, float* y, float* result) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
	int stride = blockDim.x * gridDim.x;

	// if (index < numElements) {
	//   result[index] = x[index] * y[index];
	// }
	for (int i = index; i < numElements; i += stride) {
    result[i] = x[i] * y[i];
	}
}

