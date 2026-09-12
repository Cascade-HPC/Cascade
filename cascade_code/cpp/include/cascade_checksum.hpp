#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define CASCADE_HD __host__ __device__ __forceinline__
#else
#define CASCADE_HD inline
#endif

namespace cascade {
namespace checksum {

constexpr uint64_t kP1 = 11400714785074694791ULL;
constexpr uint64_t kP2 = 14029467366897019727ULL;
constexpr uint64_t kP3 = 1609587929392839161ULL;
constexpr uint64_t kP4 = 9650029242287828579ULL;
constexpr uint64_t kP5 = 2870177450012600261ULL;
constexpr uint64_t kIdSeed = 0x434153434144ULL;
constexpr size_t kChunk = 4096;

CASCADE_HD uint64_t rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }

CASCADE_HD uint64_t read64(const uint8_t *p) {
#if defined(__CUDA_ARCH__)
  if ((reinterpret_cast<uintptr_t>(p) & 7) == 0)
    return *reinterpret_cast<const uint64_t *>(p);
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
  return v;
#else
  uint64_t v;
  memcpy(&v, p, sizeof(v));
  return v;
#endif
}

CASCADE_HD uint32_t read32(const uint8_t *p) {
#if defined(__CUDA_ARCH__)
  if ((reinterpret_cast<uintptr_t>(p) & 3) == 0)
    return *reinterpret_cast<const uint32_t *>(p);
  uint32_t v = 0;
  for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(p[i]) << (8 * i);
  return v;
#else
  uint32_t v;
  memcpy(&v, p, sizeof(v));
  return v;
#endif
}

CASCADE_HD uint64_t round(uint64_t acc, uint64_t in) {
  acc += in * kP2;
  acc = rotl(acc, 31);
  return acc * kP1;
}

CASCADE_HD uint64_t merge(uint64_t acc, uint64_t v) {
  acc ^= round(0, v);
  return acc * kP1 + kP4;
}

CASCADE_HD uint64_t xxh64(const uint8_t *p, size_t len, uint64_t seed) {
  const uint8_t *const end = p + len;
  uint64_t h;
  if (len >= 32) {
    const uint8_t *const limit = end - 32;
    uint64_t v1 = seed + kP1 + kP2, v2 = seed + kP2, v3 = seed, v4 = seed - kP1;
    do {
      v1 = round(v1, read64(p)); p += 8;
      v2 = round(v2, read64(p)); p += 8;
      v3 = round(v3, read64(p)); p += 8;
      v4 = round(v4, read64(p)); p += 8;
    } while (p <= limit);
    h = rotl(v1, 1) + rotl(v2, 7) + rotl(v3, 12) + rotl(v4, 18);
    h = merge(h, v1);
    h = merge(h, v2);
    h = merge(h, v3);
    h = merge(h, v4);
  } else {
    h = seed + kP5;
  }
  h += static_cast<uint64_t>(len);
  while (p + 8 <= end) {
    h ^= round(0, read64(p));
    h = rotl(h, 27) * kP1 + kP4;
    p += 8;
  }
  if (p + 4 <= end) {
    h ^= static_cast<uint64_t>(read32(p)) * kP1;
    h = rotl(h, 23) * kP2 + kP3;
    p += 4;
  }
  while (p < end) {
    h ^= static_cast<uint64_t>(*p) * kP5;
    h = rotl(h, 11) * kP1;
    ++p;
  }
  h ^= h >> 33;
  h *= kP2;
  h ^= h >> 29;
  h *= kP3;
  h ^= h >> 32;
  return h;
}

CASCADE_HD uint64_t id_seed(const uint8_t *id, size_t len) {
  return xxh64(id, len, kIdSeed);
}

CASCADE_HD size_t chunk_count(size_t size) {
  return (size + kChunk - 1) / kChunk;
}

CASCADE_HD uint64_t chunk_digest(const uint8_t *data, size_t size, size_t k,
                                 uint64_t seed) {
  const size_t off = k * kChunk;
  const size_t len = size - off < kChunk ? size - off : kChunk;
  return xxh64(data + off, len, seed + static_cast<uint64_t>(k));
}

CASCADE_HD uint64_t combine(const uint64_t *digests, size_t n, uint64_t seed,
                            size_t size) {
  return xxh64(reinterpret_cast<const uint8_t *>(digests),
               n * sizeof(uint64_t), seed ^ static_cast<uint64_t>(size));
}

}
}

struct CascadeVerifyPage {
  const uint8_t *data;
  uint64_t size;
  uint64_t seed;
  uint64_t expected;
  uint64_t digest_base;
};

bool cascade_checksum_pages_gpu(const CascadeVerifyPage *pages, int n,
                                size_t total_chunks, size_t max_chunks,
                                uint64_t *sums_host, void *stream);

struct CascadeChecksumScratch {
  CascadeVerifyPage *pages = nullptr;
  uint64_t *sums = nullptr;
  size_t capacity = 0;
};
