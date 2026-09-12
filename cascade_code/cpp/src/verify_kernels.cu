#include "cascade_checksum.hpp"

#include <cuda_runtime.h>

namespace {

using namespace cascade::checksum;

constexpr int kThreads = 128;

__global__ void cascade_chunk_kernel(const CascadeVerifyPage *pages, int base,
                                     uint64_t *digests) {
  const CascadeVerifyPage page = pages[base + blockIdx.y];
  if (page.size <= kChunk) return;
  const size_t n = chunk_count(page.size);
  const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= n) return;
  digests[page.digest_base + k] = chunk_digest(page.data, page.size, k, page.seed);
}

__global__ void cascade_final_kernel(const CascadeVerifyPage *pages, int n,
                                     const uint64_t *digests, uint64_t *sums) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const CascadeVerifyPage page = pages[i];
  const uint64_t h =
      page.size <= kChunk
          ? xxh64(page.data, page.size, page.seed)
          : combine(digests + page.digest_base, chunk_count(page.size),
                    page.seed, page.size);
  sums[i] = h;
}

}

bool cascade_checksum_pages_gpu(const CascadeVerifyPage *pages, int n,
                                size_t total_chunks, size_t max_chunks,
                                uint64_t *sums_host, void *stream_ptr) {
  if (n <= 0) return true;
  cudaGetLastError();
  cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
  CascadeVerifyPage *d_pages = nullptr;
  uint64_t *d_digests = nullptr;
  uint64_t *d_sums = nullptr;
  const size_t page_bytes = sizeof(CascadeVerifyPage) * static_cast<size_t>(n);
  if (cudaMallocAsync(reinterpret_cast<void **>(&d_pages), page_bytes, stream) !=
          cudaSuccess ||
      cudaMallocAsync(reinterpret_cast<void **>(&d_sums),
                      sizeof(uint64_t) * static_cast<size_t>(n), stream) !=
          cudaSuccess ||
      cudaMallocAsync(reinterpret_cast<void **>(&d_digests),
                      sizeof(uint64_t) * (total_chunks ? total_chunks : 1),
                      stream) != cudaSuccess) {
    if (d_pages) cudaFreeAsync(d_pages, stream);
    if (d_sums) cudaFreeAsync(d_sums, stream);
    return false;
  }
  bool ok = cudaMemcpyAsync(d_pages, pages, page_bytes, cudaMemcpyHostToDevice,
                            stream) == cudaSuccess;
  if (ok && total_chunks > 0) {
    const unsigned gx =
        static_cast<unsigned>((max_chunks + kThreads - 1) / kThreads);
    for (int base = 0; base < n; base += 65535) {
      const unsigned gy = static_cast<unsigned>(n - base < 65535 ? n - base : 65535);
      cascade_chunk_kernel<<<dim3(gx, gy), kThreads, 0, stream>>>(d_pages, base,
                                                                  d_digests);
    }
    ok = cudaGetLastError() == cudaSuccess;
  }
  if (ok) {
    cascade_final_kernel<<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        d_pages, n, d_digests, d_sums);
    ok = cudaGetLastError() == cudaSuccess &&
         cudaMemcpyAsync(sums_host, d_sums, sizeof(uint64_t) * static_cast<size_t>(n),
                         cudaMemcpyDeviceToHost,
                         stream) == cudaSuccess;
  }
  cudaFreeAsync(d_digests, stream);
  cudaFreeAsync(d_sums, stream);
  cudaFreeAsync(d_pages, stream);
  return ok;
}
