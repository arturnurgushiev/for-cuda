#include <CosineVector.cuh>
#include <ScalarMulRunner.cuh>
#include <cmath>

float CosineVector(int numElements, float* vector1, float* vector2, int blockSize) {
  float dot = ScalarMulTwoReductions(numElements, vector1, vector2, blockSize);
  float n1 = ScalarMulTwoReductions(numElements, vector1, vector1, blockSize);
  float n2 = ScalarMulTwoReductions(numElements, vector2, vector2, blockSize);
  float denom = std::sqrt(n1) * std::sqrt(n2);
  float c = dot / denom;
  return c;
}
