#include <stdint.h>

using SharedPtr = __attribute__((address_space(3))) int *;

__device__ auto update(int bias, SharedPtr allocated, SharedPtr aligned,
                       int64_t offset, int64_t size, int64_t stride,
                       __attribute__((address_space(1))) int *src) {
  for (int64_t i = threadIdx.x; i < size; i += blockDim.x)
    aligned[offset + i * stride] = src[i] + bias;
  __syncthreads();

  struct {
    SharedPtr allocated;
    SharedPtr aligned;
    int64_t offset;
    int64_t sizes[1];
    int64_t strides[1];
  } result{allocated, aligned, offset, {size}, {stride}};
  return result;
}
