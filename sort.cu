// sort.cu - CPU / GPU / hybrid sort benchmark.
//
// --algo cpu     parallel LSD radix sort on all CPU threads (from CpuSort)
// --algo gpu     CUB radix sort + chunked in-place merge on the GPU (from GpuSort)
// --algo hybrid  CPU sorts the first N/2 keys while GPU sorts the last N/2 in parallel, then CPU merges
//
// Key generation and fingerprints are bit-for-bit identical across all three modes: the same
// --n / --type / --dist / --seed prints the same hash regardless of which algorithm sorts it.

#define NOMINMAX
#include <cub/device/device_merge.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cuda/std/functional>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <execution>
#include <immintrin.h>
#include <new>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <intrin.h>
#include <windows.h>
#endif

#define CUDA_CHECK(call)                                                                               \
  do {                                                                                                 \
    cudaError_t err_ = (call);                                                                         \
    if (err_ != cudaSuccess) {                                                                         \
      std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorName(err_), __FILE__,          \
                   __LINE__, cudaGetErrorString(err_));                                                \
      std::exit(EXIT_FAILURE);                                                                         \
    }                                                                                                  \
  } while (0)

namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr size_t kGpuHeadroom = 192 * kMiB;

enum Dist : int { kUniform, kSorted, kReverse, kFewUnique, kAllEqual, kNearlySorted, kDistCount };
const char* const kDistNames[kDistCount] = {"uniform", "sorted", "reverse", "few", "equal", "nearly"};

enum Algo : int { kCpu, kGpu, kHybrid, kBandwidth };
const char* const kAlgoNames[] = {"cpu", "gpu", "hybrid", "bw"};

enum CpuAlgo : int { kRadix, kStdSort, kStdParSort };
const char* const kCpuAlgoNames[] = {"radix", "std", "par"};

struct Options {
  uint64_t n       = 1ull << 30;
  std::string type = "u32";
  int dist         = kUniform;
  uint64_t seed    = 1;
  int algo         = kCpu;
  int cpu_algo     = kRadix;  // for cpu / hybrid
  int threads      = 0;       // 0 = all logical processors
  int chunks       = 0;       // 0 = auto (gpu / hybrid)
  int device       = 0;
  int reps         = 1;
  bool verify      = true;
};

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// ---------------------------------------------------------------------------------------------------------
// Key types (identical on CPU and GPU so fingerprints match across all algorithms)

__host__ __device__ inline uint64_t splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

template <typename T>
__host__ __device__ inline uint32_t to_bits(T v) {
  static_assert(sizeof(T) == 4, "keys must be 32-bit");
  uint32_t b;
  memcpy(&b, &v, sizeof(b));
  return b;
}

template <typename T>
struct KeyTraits;

template <>
struct KeyTraits<uint32_t> {
  static constexpr const char* kName = "uint32";
  __host__ __device__ static uint32_t from_random(uint32_t r) { return r; }
  __host__ __device__ static uint32_t from_rank(uint64_t v) { return static_cast<uint32_t>(v); }
  __host__ __device__ static uint32_t radix(uint32_t bits) { return bits; }
  static void print(uint32_t v) { std::printf("%" PRIu32, v); }
};

template <>
struct KeyTraits<int32_t> {
  static constexpr const char* kName = "int32";
  __host__ __device__ static int32_t from_random(uint32_t r) { return static_cast<int32_t>(r); }
  __host__ __device__ static int32_t from_rank(uint64_t v) {
    return static_cast<int32_t>(static_cast<int64_t>(v) - 2147483648LL);
  }
  __host__ __device__ static uint32_t radix(uint32_t bits) { return bits ^ 0x80000000u; }
  static void print(int32_t v) { std::printf("%" PRId32, v); }
};

template <>
struct KeyTraits<float> {
  static constexpr const char* kName = "float32";
  __host__ __device__ static float from_random(uint32_t r) {
    // nvcc contracts a*b-c to FMA; use std::fma on the host so both sides match.
#ifdef __CUDA_ARCH__
    return static_cast<float>(r >> 8) * (2.0e6f / 16777216.0f) - 1.0e6f;
#else
    return std::fma(static_cast<float>(r >> 8), 2.0e6f / 16777216.0f, -1.0e6f);
#endif
  }
  __host__ __device__ static float from_rank(uint64_t v) { return static_cast<float>(v); }
  __host__ __device__ static uint32_t radix(uint32_t bits) {
    return bits ^ (static_cast<uint32_t>(static_cast<int32_t>(bits) >> 31) | 0x80000000u);
  }
  static void print(float v) { std::printf("%.3f", v); }
};

// ---------------------------------------------------------------------------------------------------------
// CPU helpers

template <typename Fn>
void parallel_blocks(int threads, uint64_t blocks, Fn&& fn) {
  std::atomic<uint64_t> next{0};
  auto worker = [&](int t) {
    for (;;) {
      const uint64_t b = next.fetch_add(1, std::memory_order_relaxed);
      if (b >= blocks) break;
      fn(b, t);
    }
  };
  const int count = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(threads), blocks));
  std::vector<std::thread> pool;
  pool.reserve(count > 0 ? count - 1 : 0);
  for (int t = 1; t < count; ++t) pool.emplace_back(worker, t);
  worker(0);
  for (std::thread& th : pool) th.join();
}

constexpr uint64_t kCpuWorkBlock = 1ull << 20;
uint64_t block_count(uint64_t n, uint64_t block) { return (n + block - 1) / block; }

template <typename KeyT>
inline KeyT make_key(uint64_t i, uint64_t n, uint64_t seed, int dist) {
  const uint64_t h = splitmix64(seed ^ splitmix64(i));
  switch (dist) {
    case kUniform:  return KeyTraits<KeyT>::from_random(static_cast<uint32_t>(h >> 32));
    case kSorted:   return KeyTraits<KeyT>::from_rank(i);
    case kReverse:  return KeyTraits<KeyT>::from_rank(n - 1 - i);
    case kFewUnique:return KeyTraits<KeyT>::from_rank(h % 16);
    case kAllEqual: return KeyTraits<KeyT>::from_rank(42);
    default:
      return (h % 100 == 0) ? KeyTraits<KeyT>::from_random(static_cast<uint32_t>(h >> 32))
                             : KeyTraits<KeyT>::from_rank(i);
  }
}

// offset: global key index of local index 0 (for hybrid mode)
template <typename KeyT>
void cpu_generate(KeyT* d, uint64_t n, uint64_t seed, int dist, int threads, uint64_t offset = 0) {
  parallel_blocks(threads, block_count(n, kCpuWorkBlock), [&](uint64_t b, int) {
    const uint64_t end = std::min(n, (b + 1) * kCpuWorkBlock);
    for (uint64_t i = b * kCpuWorkBlock; i < end; ++i)
      d[i] = make_key<KeyT>(i + offset, offset + n - 1 >= n ? n : offset + n, seed, dist);
  });
}

// Simplified generate that passes the full N for rank-based distributions.
template <typename KeyT>
void cpu_generate(KeyT* d, uint64_t n, uint64_t total_n, uint64_t seed, int dist, int threads, uint64_t offset) {
  parallel_blocks(threads, block_count(n, kCpuWorkBlock), [&](uint64_t b, int) {
    const uint64_t end = std::min(n, (b + 1) * kCpuWorkBlock);
    for (uint64_t i = b * kCpuWorkBlock; i < end; ++i)
      d[i] = make_key<KeyT>(i + offset, total_n, seed, dist);
  });
}

struct Fingerprint {
  uint64_t hash_sum = 0, bit_sum = 0;
  bool operator==(const Fingerprint& o) const {
    return hash_sum == o.hash_sum && bit_sum == o.bit_sum;
  }
  Fingerprint& operator+=(const Fingerprint& o) {
    hash_sum += o.hash_sum;
    bit_sum  += o.bit_sum;
    return *this;
  }
};

template <typename KeyT>
Fingerprint cpu_fingerprint(const KeyT* d, uint64_t n, int threads) {
  const uint64_t blocks = block_count(n, kCpuWorkBlock);
  std::vector<Fingerprint> parts(blocks);
  parallel_blocks(threads, blocks, [&](uint64_t b, int) {
    Fingerprint f;
    const uint64_t end = std::min(n, (b + 1) * kCpuWorkBlock);
    for (uint64_t i = b * kCpuWorkBlock; i < end; ++i) {
      const uint32_t bits = to_bits(d[i]);
      f.hash_sum += splitmix64(bits);
      f.bit_sum  += bits;
    }
    parts[b] = f;
  });
  Fingerprint total;
  for (const Fingerprint& f : parts) { total.hash_sum += f.hash_sum; total.bit_sum += f.bit_sum; }
  return total;
}

struct OrderCheck { uint64_t bad = 0, first = UINT64_MAX; };

template <typename KeyT>
OrderCheck cpu_check_sorted(const KeyT* d, uint64_t n, int threads) {
  const uint64_t blocks = block_count(n, kCpuWorkBlock);
  std::vector<OrderCheck> parts(blocks);
  parallel_blocks(threads, blocks, [&](uint64_t b, int) {
    OrderCheck c;
    const uint64_t end = std::min(n - 1, (b + 1) * kCpuWorkBlock);
    for (uint64_t i = b * kCpuWorkBlock; i < end; ++i) {
      if (d[i + 1] < d[i]) { ++c.bad; if (i < c.first) c.first = i; }
    }
    parts[b] = c;
  });
  OrderCheck total;
  for (const OrderCheck& c : parts) {
    total.bad += c.bad;
    total.first = std::min(total.first, c.first);
  }
  return total;
}

struct CpuRadixStats { int passes = 0, skipped = 0; uint64_t blocks = 0, block = 0; double hist_ms = 0, scatter_ms = 0; };

constexpr int kDigitBits  = 8;
constexpr int kBuckets    = 1 << kDigitBits;
constexpr int kLineKeys   = 64 / 4;

template <typename KeyT>
KeyT* cpu_radix_sort(KeyT* keys, KeyT* scratch, uint64_t n, int threads, CpuRadixStats& st) {
  st.blocks = std::max<uint64_t>(1, std::min<uint64_t>(static_cast<uint64_t>(threads) * 16, n / 4096));
  st.block  = (n + st.blocks - 1) / st.blocks;
  st.blocks = block_count(n, st.block);
  std::vector<uint64_t> table(st.blocks * kBuckets);

  KeyT* src = keys, *dst = scratch;
  for (int pass = 0; pass < 32 / kDigitBits; ++pass) {
    const int shift = pass * kDigitBits;
    auto t0 = Clock::now();
    parallel_blocks(threads, st.blocks, [&](uint64_t b, int) {
      uint32_t counts[4][kBuckets] = {};
      auto digit = [&](uint64_t i) { return (KeyTraits<KeyT>::radix(to_bits(src[i])) >> shift) & (kBuckets - 1); };
      const uint64_t begin = b * st.block, end = std::min(n, begin + st.block);
      uint64_t i = begin;
      for (; i + 4 <= end; i += 4) { ++counts[0][digit(i)]; ++counts[1][digit(i+1)]; ++counts[2][digit(i+2)]; ++counts[3][digit(i+3)]; }
      for (; i < end; ++i) ++counts[0][digit(i)];
      for (int d = 0; d < kBuckets; ++d)
        table[b * kBuckets + d] = static_cast<uint64_t>(counts[0][d]) + counts[1][d] + counts[2][d] + counts[3][d];
    });
    st.hist_ms += ms_since(t0);

    bool trivial = false;
    for (int d = 0; d < kBuckets && !trivial; ++d) {
      uint64_t total = 0;
      for (uint64_t b = 0; b < st.blocks; ++b) total += table[b * kBuckets + d];
      trivial = total == n;
    }
    if (trivial) { ++st.skipped; continue; }

    uint64_t running = 0;
    for (int d = 0; d < kBuckets; ++d)
      for (uint64_t b = 0; b < st.blocks; ++b) {
        const uint64_t c = table[b * kBuckets + d];
        table[b * kBuckets + d] = running;
        running += c;
      }

    t0 = Clock::now();
    parallel_blocks(threads, st.blocks, [&](uint64_t b, int) {
      alignas(64) KeyT line[kBuckets][kLineKeys];
      uint32_t fill[kBuckets] = {}, cap[kBuckets];
      uint64_t pos[kBuckets];
      for (int d = 0; d < kBuckets; ++d) {
        pos[d] = table[b * kBuckets + d];
        cap[d] = kLineKeys - static_cast<uint32_t>(pos[d] % kLineKeys);
      }
      const uint64_t begin = b * st.block, end = std::min(n, begin + st.block);
      for (uint64_t i = begin; i < end; ++i) {
        const KeyT k = src[i];
        const uint32_t d = (KeyTraits<KeyT>::radix(to_bits(k)) >> shift) & (kBuckets - 1);
        line[d][fill[d]] = k;
        if (++fill[d] == cap[d]) {
          if (cap[d] == kLineKeys) {
            const __m256i* s = reinterpret_cast<const __m256i*>(line[d]);
            __m256i* t = reinterpret_cast<__m256i*>(dst + pos[d]);
            _mm256_stream_si256(t, _mm256_load_si256(s));
            _mm256_stream_si256(t + 1, _mm256_load_si256(s + 1));
          } else {
            std::memcpy(dst + pos[d], line[d], cap[d] * sizeof(KeyT));
          }
          pos[d] += cap[d]; fill[d] = 0; cap[d] = kLineKeys;
        }
      }
      for (int d = 0; d < kBuckets; ++d)
        if (fill[d]) std::memcpy(dst + pos[d], line[d], fill[d] * sizeof(KeyT));
      _mm_sfence();
    });
    st.scatter_ms += ms_since(t0);

    std::swap(src, dst);
    ++st.passes;
  }
  return src;
}

template <typename KeyT>
KeyT* allocate_keys(uint64_t n, const char* what) {
  try { return static_cast<KeyT*>(::operator new(n * sizeof(KeyT), std::align_val_t{64})); }
  catch (const std::bad_alloc&) {
    std::fprintf(stderr, "Could not allocate %.1f MiB for %s.\n", static_cast<double>(n * sizeof(KeyT)) / kMiB, what);
    std::exit(2);
  }
}
template <typename KeyT>
void release_keys(KeyT* p) { if (p) ::operator delete(p, std::align_val_t{64}); }

template <typename KeyT>
void prefault(KeyT* p, uint64_t n, int threads) {
  parallel_blocks(threads, block_count(n, kCpuWorkBlock), [&](uint64_t b, int) {
    const uint64_t begin = b * kCpuWorkBlock, end = std::min(n, begin + kCpuWorkBlock);
    std::memset(p + begin, 0, (end - begin) * sizeof(KeyT));
  });
}

std::string cpu_name() {
#ifdef _WIN32
  int regs[12] = {};
  __cpuid(regs, 0x80000000);
  if (static_cast<unsigned>(regs[0]) >= 0x80000004u) {
    __cpuid(regs + 0, 0x80000002); __cpuid(regs + 4, 0x80000003); __cpuid(regs + 8, 0x80000004);
    std::string s(reinterpret_cast<const char*>(regs), sizeof(regs));
    s = s.c_str();
    const size_t a = s.find_first_not_of(' '), z = s.find_last_not_of(' ');
    if (a != std::string::npos) return s.substr(a, z - a + 1);
  }
#endif
  return "CPU";
}

bool memory_info(uint64_t& total, uint64_t& avail) {
#ifdef _WIN32
  MEMORYSTATUSEX m{}; m.dwLength = sizeof(m);
  if (GlobalMemoryStatusEx(&m)) { total = m.ullTotalPhys; avail = m.ullAvailPhys; return true; }
#endif
  return false;
}

// ---------------------------------------------------------------------------------------------------------
// GPU helpers

template <typename KeyT>
__global__ void gpu_generate_kernel(KeyT* d, uint64_t n, uint64_t total_n, uint64_t seed, int dist, uint64_t offset) {
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    const uint64_t gi = i + offset;
    const uint64_t h = splitmix64(seed ^ splitmix64(gi));
    KeyT k;
    switch (dist) {
      case kUniform:   k = KeyTraits<KeyT>::from_random(static_cast<uint32_t>(h >> 32)); break;
      case kSorted:    k = KeyTraits<KeyT>::from_rank(gi); break;
      case kReverse:   k = KeyTraits<KeyT>::from_rank(total_n - 1 - gi); break;
      case kFewUnique: k = KeyTraits<KeyT>::from_rank(h % 16); break;
      case kAllEqual:  k = KeyTraits<KeyT>::from_rank(42); break;
      default:
        k = (h % 100 == 0) ? KeyTraits<KeyT>::from_random(static_cast<uint32_t>(h >> 32))
                           : KeyTraits<KeyT>::from_rank(gi);
        break;
    }
    d[i] = k;
  }
}

template <typename KeyT>
__global__ void gpu_fingerprint_kernel(const KeyT* d, uint64_t n, unsigned long long* out) {
  unsigned long long hash_sum = 0, bit_sum = 0;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    const uint32_t b = to_bits(d[i]);
    hash_sum += splitmix64(b); bit_sum += b;
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    hash_sum += __shfl_down_sync(0xFFFFFFFFu, hash_sum, offset);
    bit_sum  += __shfl_down_sync(0xFFFFFFFFu, bit_sum, offset);
  }
  if ((threadIdx.x & 31) == 0) { atomicAdd(&out[0], hash_sum); atomicAdd(&out[1], bit_sum); }
}

template <typename KeyT>
__global__ void gpu_check_sorted_kernel(const KeyT* d, uint64_t n, unsigned long long* out) {
  unsigned long long bad = 0, first = ~0ull;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i + 1 < n; i += stride) {
    if (d[i + 1] < d[i]) { ++bad; if (i < first) first = i; }
  }
  if (bad) { atomicAdd(&out[0], bad); atomicMin(&out[1], first); }
}

template <typename KeyT>
__device__ uint64_t merge_path(const KeyT* a, uint64_t na, const KeyT* b, uint64_t nb, uint64_t diag) {
  uint64_t lo = diag > nb ? diag - nb : 0, hi = diag < na ? diag : na;
  while (lo < hi) {
    const uint64_t mid = (lo + hi) >> 1;
    if (!(b[diag - 1 - mid] < a[mid])) lo = mid + 1; else hi = mid;
  }
  return lo;
}

template <typename KeyT>
__global__ void merge_splits_kernel(const KeyT* a, uint64_t na, const KeyT* b, uint64_t nb,
                                    uint64_t wave, uint64_t count, uint64_t* a_idx) {
  const uint64_t s = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (s < count) {
    const uint64_t total = na + nb, diag = s * wave < total ? s * wave : total;
    a_idx[s] = merge_path(a, na, b, nb, diag);
  }
}

void* device_alloc(size_t bytes, const char* what) {
  if (bytes == 0) return nullptr;
  void* p = nullptr;
  const cudaError_t err = cudaMalloc(&p, bytes);
  if (err != cudaSuccess) {
    size_t free_b = 0, total_b = 0; cudaGetLastError(); cudaMemGetInfo(&free_b, &total_b);
    std::fprintf(stderr, "Could not allocate %.1f MiB for %s (%s); %.1f MiB free.\n",
                 static_cast<double>(bytes) / kMiB, what, cudaGetErrorString(err),
                 static_cast<double>(free_b) / kMiB);
    std::exit(2);
  }
  return p;
}

int grid_for(uint64_t n, int threads, int sms) {
  const uint64_t blocks = (n + threads - 1) / threads;
  return static_cast<int>(std::max<uint64_t>(1, std::min<uint64_t>(blocks, static_cast<uint64_t>(sms) * 32)));
}

template <typename KeyT>
size_t radix_temp_bytes(uint64_t items) {
  size_t bytes = 0;
  cub::DoubleBuffer<KeyT> buf(nullptr, nullptr);
  CUDA_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, bytes, buf, items));
  return bytes;
}

template <typename KeyT>
size_t merge_temp_bytes(uint64_t wave) {
  size_t bytes = 0;
  CUDA_CHECK(cub::DeviceMerge::MergeKeys(nullptr, bytes,
    static_cast<const KeyT*>(nullptr), static_cast<int>(wave),
    static_cast<const KeyT*>(nullptr), static_cast<int>(wave),
    static_cast<KeyT*>(nullptr), ::cuda::std::less<KeyT>()));
  return bytes;
}

struct GpuPlan {
  int chunks = 0; uint64_t chunk = 0, wave = 0;
  size_t scratch_bytes = 0, staging_bytes = 0, temp_bytes = 0, split_bytes = 0;
  size_t extra_bytes() const { return scratch_bytes + staging_bytes + temp_bytes + split_bytes; }
};

template <typename KeyT>
GpuPlan describe_plan(uint64_t n, int chunks) {
  GpuPlan p; p.chunks = chunks; p.chunk = (n + chunks - 1) / chunks;
  p.scratch_bytes = p.chunk * sizeof(KeyT);
  p.temp_bytes = radix_temp_bytes<KeyT>(p.chunk);
  if (chunks > 1) {
    p.wave = std::min<uint64_t>(n, std::min<uint64_t>(1ull << 26, std::max<uint64_t>(p.chunk / 4, 1ull << 20)));
    p.staging_bytes = p.wave * sizeof(KeyT);
    p.temp_bytes = std::max(p.temp_bytes, merge_temp_bytes<KeyT>(p.wave));
    p.split_bytes = (n / p.wave + 2) * sizeof(uint64_t);
  }
  return p;
}

template <typename KeyT>
GpuPlan choose_plan(uint64_t n, int forced, size_t free_bytes) {
  if (forced > 0) return describe_plan<KeyT>(n, forced);
  for (int k = 1; k <= 64; k *= 2) {
    if (static_cast<uint64_t>(k) > n) break;
    GpuPlan p = describe_plan<KeyT>(n, k);
    if (p.extra_bytes() + kGpuHeadroom <= free_bytes) return p;
  }
  return GpuPlan{};
}

struct GpuWorkspace {
  void* scratch = nullptr, *staging = nullptr, *temp = nullptr;
  uint64_t* splits = nullptr;
  std::vector<uint64_t> host_splits;
};

struct GpuSortStats { float chunk_ms = 0, merge_ms = 0; int copybacks = 0, merges = 0, waves = 0, staged = 0; uint64_t tail_in_place = 0; };

template <typename KeyT>
void gpu_merge_in_place(KeyT* out, uint64_t na, uint64_t nb, const GpuPlan& plan,
                        GpuWorkspace& ws, GpuSortStats& st, cudaStream_t stream) {
  KeyT* a = static_cast<KeyT*>(ws.scratch);
  KeyT* staging = static_cast<KeyT*>(ws.staging);
  const KeyT* b = out + na;
  CUDA_CHECK(cudaMemcpyAsync(a, out, na * sizeof(KeyT), cudaMemcpyDeviceToDevice, stream));

  const uint64_t total = na + nb, waves = (total + plan.wave - 1) / plan.wave, count = waves + 1;
  merge_splits_kernel<KeyT><<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(
      a, na, b, nb, plan.wave, count, ws.splits);
  CUDA_CHECK(cudaGetLastError());
  ws.host_splits.resize(count);
  CUDA_CHECK(cudaMemcpyAsync(ws.host_splits.data(), ws.splits, count * sizeof(uint64_t), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));

  for (uint64_t w = 0; w < waves; ++w) {
    const uint64_t d0 = w * plan.wave, d1 = std::min(total, d0 + plan.wave);
    const uint64_t a0 = ws.host_splits[w], a1 = ws.host_splits[w + 1];
    if (a0 == na) { st.tail_in_place += total - d0; break; }
    const uint64_t b0 = d0 - a0, b1 = d1 - a1;
    const bool overlaps = d1 > na + b0;
    KeyT* dst = overlaps ? staging : out + d0;
    size_t temp_bytes = plan.temp_bytes;
    CUDA_CHECK(cub::DeviceMerge::MergeKeys(ws.temp, temp_bytes, a + a0, static_cast<int>(a1 - a0),
                                           b + b0, static_cast<int>(b1 - b0), dst,
                                           ::cuda::std::less<KeyT>(), stream));
    if (overlaps) {
      CUDA_CHECK(cudaMemcpyAsync(out + d0, staging, (d1 - d0) * sizeof(KeyT), cudaMemcpyDeviceToDevice, stream));
      ++st.staged;
    }
    ++st.waves;
  }
  ++st.merges;
}

template <typename KeyT>
KeyT* gpu_sort_keys(KeyT* d_keys, uint64_t n, const GpuPlan& plan, GpuWorkspace& ws,
                    GpuSortStats& st, cudaStream_t stream) {
  cudaEvent_t start, sorted, done;
  CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&sorted)); CUDA_CHECK(cudaEventCreate(&done));
  CUDA_CHECK(cudaEventRecord(start, stream));

  KeyT* result = d_keys, *scratch = static_cast<KeyT*>(ws.scratch);
  int used_chunks = 0;
  for (int i = 0; i < plan.chunks; ++i) {
    const uint64_t begin = static_cast<uint64_t>(i) * plan.chunk;
    if (begin >= n) break;
    const uint64_t len = std::min(plan.chunk, n - begin);
    cub::DoubleBuffer<KeyT> buffers(d_keys + begin, scratch);
    size_t temp_bytes = plan.temp_bytes;
    CUDA_CHECK(cub::DeviceRadixSort::SortKeys(ws.temp, temp_bytes, buffers, len, 0,
                                              static_cast<int>(sizeof(KeyT) * 8), stream));
    if (buffers.Current() != d_keys + begin) {
      if (plan.chunks == 1) result = buffers.Current();
      else { CUDA_CHECK(cudaMemcpyAsync(d_keys + begin, buffers.Current(), len * sizeof(KeyT), cudaMemcpyDeviceToDevice, stream)); ++st.copybacks; }
    }
    ++used_chunks;
  }
  CUDA_CHECK(cudaEventRecord(sorted, stream));

  for (int i = used_chunks - 2; i >= 0; --i) {
    const uint64_t begin = static_cast<uint64_t>(i) * plan.chunk;
    gpu_merge_in_place(d_keys + begin, plan.chunk, n - begin - plan.chunk, plan, ws, st, stream);
  }
  CUDA_CHECK(cudaEventRecord(done, stream));
  CUDA_CHECK(cudaEventSynchronize(done));
  CUDA_CHECK(cudaEventElapsedTime(&st.chunk_ms, start, sorted));
  CUDA_CHECK(cudaEventElapsedTime(&st.merge_ms, sorted, done));
  CUDA_CHECK(cudaEventDestroy(start)); CUDA_CHECK(cudaEventDestroy(sorted)); CUDA_CHECK(cudaEventDestroy(done));
  return result;
}

// ---------------------------------------------------------------------------------------------------------
// Output helpers

int cores_per_sm(int major, int minor) {
  switch (major * 10 + minor) {
    case 20: return 32;   // Fermi
    case 21: return 48;
    case 30: case 32: case 35: case 37: return 192;  // Kepler
    case 50: case 52: case 53: return 128;            // Maxwell
    case 60: return 64;                               // Pascal (GP100)
    case 61: case 62: return 128;                     // Pascal (GP10x)
    case 70: case 72: return 64;                      // Volta
    case 75: return 64;                               // Turing
    case 80: return 64;                               // Ampere (A100)
    case 86: case 87: case 89: return 128;            // Ampere (GA10x) / Ada
    case 90: return 128;                              // Hopper
    case 100: case 101: return 128;                   // Blackwell
    default: return 0;
  }
}

std::string with_commas(uint64_t v) {
  std::string s = std::to_string(v);
  for (int i = static_cast<int>(s.size()) - 3; i > 0; i -= 3) s.insert(static_cast<size_t>(i), ",");
  return s;
}

std::string mib_str(uint64_t bytes) {
  char buf[32]; std::snprintf(buf, sizeof(buf), "%.1f MiB", static_cast<double>(bytes) / kMiB); return buf;
}

template <typename KeyT>
void print_samples_cpu(const KeyT* d, uint64_t n) {
  const uint64_t count = std::min<uint64_t>(n, 5);
  std::printf("  first:");
  for (uint64_t i = 0; i < count; ++i) { std::printf(" "); KeyTraits<KeyT>::print(d[i]); }
  std::printf("\n  last: ");
  for (uint64_t i = n - count; i < n; ++i) { std::printf(" "); KeyTraits<KeyT>::print(d[i]); }
  std::printf("\n");
}

template <typename KeyT>
void print_samples_gpu(const KeyT* d, uint64_t n) {
  const uint64_t count = std::min<uint64_t>(n, 5);
  std::vector<KeyT> head(count), tail(count);
  CUDA_CHECK(cudaMemcpy(head.data(), d, count * sizeof(KeyT), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(tail.data(), d + n - count, count * sizeof(KeyT), cudaMemcpyDeviceToHost));
  std::printf("  first:");
  for (const KeyT& v : head) { std::printf(" "); KeyTraits<KeyT>::print(v); }
  std::printf("\n  last: ");
  for (const KeyT& v : tail) { std::printf(" "); KeyTraits<KeyT>::print(v); }
  std::printf("\n");
}

// ---------------------------------------------------------------------------------------------------------
// Algorithm runners

template <typename KeyT>
int run_cpu(const Options& opt) {
  const int threads = opt.threads > 0 ? opt.threads : std::max(1u, std::thread::hardware_concurrency());
  uint64_t ram_total = 0, ram_avail = 0;
  const bool have_mem = memory_info(ram_total, ram_avail);
  std::printf("CPU: %s, %d threads", cpu_name().c_str(), threads);
  if (have_mem) std::printf("; RAM %s total, %s available", mib_str(ram_total).c_str(), mib_str(ram_avail).c_str());
  std::printf("\n");

  const uint64_t n = opt.n;
  const uint64_t key_bytes = n * sizeof(KeyT);
  const uint64_t scratch_bytes = opt.cpu_algo == kRadix ? key_bytes : 0;
  std::printf("Keys: %s x %s = %s, distribution %s, seed %" PRIu64 "\n",
              with_commas(n).c_str(), KeyTraits<KeyT>::kName, mib_str(key_bytes).c_str(), kDistNames[opt.dist], opt.seed);
  if (have_mem && key_bytes + scratch_bytes + 512 * kMiB > ram_avail) {
    std::fprintf(stderr, "Needs %s of RAM but only %s is available.\n", mib_str(key_bytes + scratch_bytes).c_str(), mib_str(ram_avail).c_str());
    return 2;
  }

  KeyT* keys = allocate_keys<KeyT>(n, "the keys");
  KeyT* scratch = scratch_bytes ? allocate_keys<KeyT>(n, "the scratch buffer") : nullptr;
  if (scratch) prefault(scratch, n, threads);

  switch (opt.cpu_algo) {
    case kRadix:   std::printf("Algorithm: parallel LSD radix sort, 8-bit digits; scratch %s\n", mib_str(scratch_bytes).c_str()); break;
    case kStdSort: std::printf("Algorithm: std::sort, 1 thread\n"); break;
    default:       std::printf("Algorithm: std::sort(std::execution::par)\n"); break;
  }

  int failures = 0;
  double best_ms = 1e300, sum_ms = 0;
  KeyT* result = keys;
  for (int rep = 0; rep < opt.reps; ++rep) {
    const uint64_t seed = opt.seed + static_cast<uint64_t>(rep);
    auto t0 = Clock::now();
    cpu_generate(keys, n, n, seed, opt.dist, threads, 0);
    const double gen_ms = ms_since(t0);

    Fingerprint before;
    if (opt.verify) before = cpu_fingerprint(keys, n, threads);

    CpuRadixStats st;
    t0 = Clock::now();
    switch (opt.cpu_algo) {
      case kRadix:   result = cpu_radix_sort(keys, scratch, n, threads, st); break;
      case kStdSort: std::sort(keys, keys + n); result = keys; break;
      default:       std::sort(std::execution::par, keys, keys + n); result = keys; break;
    }
    const double sort_ms = ms_since(t0);
    best_ms = std::min(best_ms, sort_ms);
    sum_ms += sort_ms;

    std::printf("\nRun %d of %d (seed %" PRIu64 ")\n", rep + 1, opt.reps, seed);
    std::printf("  generate     %9.1f ms\n", gen_ms);
    if (opt.cpu_algo == kRadix)
      std::printf("  histograms   %9.1f ms\n  scatters     %9.1f ms  (%d pass%s, %d skipped, %s blocks of %s keys)\n",
                  st.hist_ms, st.scatter_ms, st.passes, st.passes == 1 ? "" : "es", st.skipped,
                  with_commas(st.blocks).c_str(), with_commas(st.block).c_str());
    std::printf("  sort total   %9.1f ms  = %.3f G keys/s\n", sort_ms, static_cast<double>(n) / (sort_ms * 1e6));

    if (opt.verify) {
      const Fingerprint after = cpu_fingerprint(result, n, threads);
      const OrderCheck order = cpu_check_sorted(result, n, threads);
      if (order.bad == 0) std::printf("  verify: sorted OK");
      else std::printf("  verify: NOT SORTED, %s pairs out of order", with_commas(order.bad).c_str());
      std::printf(", fingerprint %s (hash 0x%016llx)\n",
                  after == before ? "OK" : "MISMATCH", static_cast<unsigned long long>(after.hash_sum));
      if (!(after == before) || order.bad) ++failures;
    }
  }
  if (opt.reps > 1)
    std::printf("\nBest of %d: %.1f ms (%.3f G keys/s), average %.1f ms\n", opt.reps, best_ms,
                static_cast<double>(n) / (best_ms * 1e6), sum_ms / opt.reps);
  print_samples_cpu(result, n);
  release_keys(scratch); release_keys(keys);
  if (failures) std::printf("\n%d run(s) FAILED verification\n", failures);
  return failures ? 1 : 0;
}

template <typename KeyT>
int run_gpu(const Options& opt) {
  CUDA_CHECK(cudaSetDevice(opt.device));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, opt.device));
  CUDA_CHECK(cudaFree(nullptr));
  size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  const int sms = prop.multiProcessorCount;
  { const int cps = cores_per_sm(prop.major, prop.minor);
    if (cps) std::printf("GPU %d: %s (sm_%d%d, %d SMs, %d CUDA cores), %s total, %s free\n",
                         opt.device, prop.name, prop.major, prop.minor, sms, sms * cps,
                         mib_str(total_b).c_str(), mib_str(free_b).c_str());
    else     std::printf("GPU %d: %s (sm_%d%d, %d SMs), %s total, %s free\n",
                         opt.device, prop.name, prop.major, prop.minor, sms,
                         mib_str(total_b).c_str(), mib_str(free_b).c_str()); }

  const uint64_t n = opt.n;
  const size_t key_bytes = n * sizeof(KeyT);
  std::printf("Keys: %s x %s = %s, distribution %s, seed %" PRIu64 "\n",
              with_commas(n).c_str(), KeyTraits<KeyT>::kName, mib_str(key_bytes).c_str(), kDistNames[opt.dist], opt.seed);
  if (key_bytes + kGpuHeadroom > free_b) {
    std::fprintf(stderr, "Keys (%s) do not fit in free GPU memory (%s).\n", mib_str(key_bytes).c_str(), mib_str(free_b).c_str());
    return 2;
  }
  KeyT* d_keys = static_cast<KeyT*>(device_alloc(key_bytes, "the keys"));
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));

  const GpuPlan plan = choose_plan<KeyT>(n, opt.chunks, free_b);
  if (plan.chunks == 0) {
    std::fprintf(stderr, "No chunk count up to 64 fits in GPU memory.\n");
    cudaFree(d_keys); return 2;
  }
  GpuWorkspace ws;
  ws.scratch = device_alloc(plan.scratch_bytes, "scratch");
  ws.staging = device_alloc(plan.staging_bytes, "staging");
  ws.temp    = device_alloc(std::max<size_t>(plan.temp_bytes, 16), "CUB temp");
  ws.splits  = static_cast<uint64_t*>(device_alloc(plan.split_bytes, "splits"));
  unsigned long long* d_stats = static_cast<unsigned long long*>(device_alloc(4 * sizeof(unsigned long long), "stats"));

  if (plan.chunks == 1) std::printf("Plan: single radix sort with full double buffer\n");
  else std::printf("Plan: %d chunks of %s keys, then %d in-place merge%s in waves of %s keys\n",
                   plan.chunks, with_commas(plan.chunk).c_str(), plan.chunks - 1, plan.chunks == 2 ? "" : "s",
                   with_commas(plan.wave).c_str());
  std::printf("Memory: keys %s + scratch %s + staging %s + temp %s = %s on GPU\n",
              mib_str(key_bytes).c_str(), mib_str(plan.scratch_bytes).c_str(),
              mib_str(plan.staging_bytes).c_str(), mib_str(plan.temp_bytes).c_str(),
              mib_str(key_bytes + plan.extra_bytes()).c_str());

  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));

  int failures = 0;
  double best_ms = 1e300, sum_ms = 0;
  KeyT* result = d_keys;
  for (int rep = 0; rep < opt.reps; ++rep) {
    const uint64_t seed = opt.seed + static_cast<uint64_t>(rep);
    CUDA_CHECK(cudaEventRecord(e0, stream));
    gpu_generate_kernel<KeyT><<<grid_for(n, 256, sms), 256, 0, stream>>>(d_keys, n, n, seed, opt.dist, 0);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(e1, stream)); CUDA_CHECK(cudaEventSynchronize(e1));
    float gen_ms = 0; CUDA_CHECK(cudaEventElapsedTime(&gen_ms, e0, e1));

    unsigned long long before[2] = {0, 0};
    if (opt.verify) {
      CUDA_CHECK(cudaMemsetAsync(d_stats, 0, 2 * sizeof(unsigned long long), stream));
      gpu_fingerprint_kernel<KeyT><<<grid_for(n, 256, sms), 256, 0, stream>>>(d_keys, n, d_stats);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaMemcpyAsync(before, d_stats, sizeof(before), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    GpuSortStats st;
    result = gpu_sort_keys(d_keys, n, plan, ws, st, stream);
    const double sort_ms = st.chunk_ms + st.merge_ms;
    best_ms = std::min(best_ms, sort_ms); sum_ms += sort_ms;

    std::printf("\nRun %d of %d (seed %" PRIu64 ")\n", rep + 1, opt.reps, seed);
    std::printf("  generate     %9.1f ms\n", gen_ms);
    std::printf("  radix sorts  %9.1f ms  (%d chunk%s%s)\n", st.chunk_ms, plan.chunks, plan.chunks == 1 ? "" : "s",
                st.copybacks ? ", with copy-back" : "");
    if (plan.chunks > 1)
      std::printf("  merges       %9.1f ms  (%d merge%s, %d waves, %d staged, %s keys in place)\n",
                  st.merge_ms, st.merges, st.merges == 1 ? "" : "s", st.waves, st.staged,
                  with_commas(st.tail_in_place).c_str());
    std::printf("  sort total   %9.1f ms  = %.2f G keys/s\n", sort_ms, static_cast<double>(n) / (sort_ms * 1e6));

    if (opt.verify) {
      unsigned long long after[2] = {0, 0}, order[2] = {0, ~0ull};
      CUDA_CHECK(cudaMemsetAsync(d_stats, 0, 2 * sizeof(unsigned long long), stream));
      gpu_fingerprint_kernel<KeyT><<<grid_for(n, 256, sms), 256, 0, stream>>>(result, n, d_stats);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaMemcpyAsync(after, d_stats, sizeof(after), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_stats + 2, order, sizeof(order), cudaMemcpyHostToDevice, stream));
      gpu_check_sorted_kernel<KeyT><<<grid_for(n, 256, sms), 256, 0, stream>>>(result, n, d_stats + 2);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaMemcpyAsync(order, d_stats + 2, sizeof(order), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      const bool same = before[0] == after[0] && before[1] == after[1];
      if (order[0] == 0) std::printf("  verify: sorted OK");
      else std::printf("  verify: NOT SORTED, %s pairs out of order", with_commas(order[0]).c_str());
      std::printf(", fingerprint %s (hash 0x%016llx)\n", same ? "OK" : "MISMATCH", after[0]);
      if (!same || order[0]) ++failures;
    }
  }
  if (opt.reps > 1)
    std::printf("\nBest of %d: %.1f ms (%.2f G keys/s), average %.1f ms\n", opt.reps, best_ms,
                static_cast<double>(n) / (best_ms * 1e6), sum_ms / opt.reps);
  print_samples_gpu(result, n);

  CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
  CUDA_CHECK(cudaStreamDestroy(stream));
  cudaFree(d_stats); cudaFree(ws.splits); cudaFree(ws.temp); cudaFree(ws.staging); cudaFree(ws.scratch); cudaFree(d_keys);
  if (failures) std::printf("\n%d run(s) FAILED verification\n", failures);
  return failures ? 1 : 0;
}

// Hybrid: CPU sorts the first cpu_n keys, GPU sorts the last gpu_n keys simultaneously, then CPU merges.
template <typename KeyT>
int run_hybrid(const Options& opt) {
  const int threads = opt.threads > 0 ? opt.threads : std::max(1u, std::thread::hardware_concurrency());
  CUDA_CHECK(cudaSetDevice(opt.device));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, opt.device));
  CUDA_CHECK(cudaFree(nullptr));
  size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  const int sms = prop.multiProcessorCount;

  uint64_t ram_total = 0, ram_avail = 0;
  const bool have_mem = memory_info(ram_total, ram_avail);

  const uint64_t n = opt.n;
  const uint64_t cpu_n = n / 2, gpu_n = n - cpu_n;

  std::printf("CPU: %s, %d threads", cpu_name().c_str(), threads);
  if (have_mem) std::printf("; RAM %s total, %s available", mib_str(ram_total).c_str(), mib_str(ram_avail).c_str());
  std::printf("\n");
  { const int cps = cores_per_sm(prop.major, prop.minor);
    if (cps) std::printf("GPU %d: %s (sm_%d%d, %d SMs, %d CUDA cores), %s total, %s free\n",
                         opt.device, prop.name, prop.major, prop.minor, sms, sms * cps,
                         mib_str(total_b).c_str(), mib_str(free_b).c_str());
    else     std::printf("GPU %d: %s (sm_%d%d, %d SMs), %s total, %s free\n",
                         opt.device, prop.name, prop.major, prop.minor, sms,
                         mib_str(total_b).c_str(), mib_str(free_b).c_str()); }
  std::printf("Keys: %s x %s = %s, distribution %s, seed %" PRIu64 "\n",
              with_commas(n).c_str(), KeyTraits<KeyT>::kName, mib_str(n * sizeof(KeyT)).c_str(),
              kDistNames[opt.dist], opt.seed);
  std::printf("Split: CPU %s keys, GPU %s keys\n", with_commas(cpu_n).c_str(), with_commas(gpu_n).c_str());

  // CPU allocations: keys[0,N) — first half CPU-sorted, second half receives GPU result for merge.
  KeyT* keys    = allocate_keys<KeyT>(n, "the keys");
  KeyT* scratch = allocate_keys<KeyT>(cpu_n, "CPU scratch");
  prefault(keys, cpu_n, threads);
  prefault(scratch, cpu_n, threads);

  // GPU allocations.
  if (gpu_n * sizeof(KeyT) + kGpuHeadroom > free_b) {
    std::fprintf(stderr, "GPU half (%s) does not fit in GPU memory (%s free).\n",
                 mib_str(gpu_n * sizeof(KeyT)).c_str(), mib_str(free_b).c_str());
    return 2;
  }
  KeyT* d_keys = static_cast<KeyT*>(device_alloc(gpu_n * sizeof(KeyT), "GPU keys"));
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));

  const GpuPlan plan = choose_plan<KeyT>(gpu_n, opt.chunks, free_b);
  if (plan.chunks == 0) {
    std::fprintf(stderr, "No chunk count up to 64 fits for the GPU half.\n");
    cudaFree(d_keys); return 2;
  }
  GpuWorkspace ws;
  ws.scratch = device_alloc(plan.scratch_bytes, "GPU scratch");
  ws.staging = device_alloc(plan.staging_bytes, "GPU staging");
  ws.temp    = device_alloc(std::max<size_t>(plan.temp_bytes, 16), "CUB temp");
  ws.splits  = static_cast<uint64_t*>(device_alloc(plan.split_bytes, "splits"));
  unsigned long long* d_stats = static_cast<unsigned long long*>(device_alloc(4 * sizeof(unsigned long long), "stats"));

  std::printf("GPU plan: %d chunk%s", plan.chunks, plan.chunks == 1 ? "" : "s");
  if (plan.chunks > 1) std::printf(" + %d merge%s", plan.chunks - 1, plan.chunks == 2 ? "" : "s");
  std::printf(" | Memory: CPU %s + GPU %s\n",
              mib_str((n + cpu_n) * sizeof(KeyT)).c_str(),
              mib_str(gpu_n * sizeof(KeyT) + plan.extra_bytes()).c_str());

  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));

  int failures = 0;
  double best_ms = 1e300, sum_ms = 0;
  for (int rep = 0; rep < opt.reps; ++rep) {
    const uint64_t seed = opt.seed + static_cast<uint64_t>(rep);

    // --- Generate (overlapped) ---
    // Start GPU generation async, then CPU generates its half simultaneously.
    auto t_gen = Clock::now();
    CUDA_CHECK(cudaEventRecord(e0, stream));
    gpu_generate_kernel<KeyT><<<grid_for(gpu_n, 256, sms), 256, 0, stream>>>(d_keys, gpu_n, n, seed, opt.dist, cpu_n);
    CUDA_CHECK(cudaGetLastError());
    // CPU generates while GPU kernel runs.
    cpu_generate(keys, cpu_n, n, seed, opt.dist, threads, 0);
    CUDA_CHECK(cudaEventRecord(e1, stream)); CUDA_CHECK(cudaEventSynchronize(e1));
    float gpu_gen_ms = 0; CUDA_CHECK(cudaEventElapsedTime(&gpu_gen_ms, e0, e1));
    const double cpu_gen_ms = ms_since(t_gen);  // includes GPU wait
    (void)cpu_gen_ms;

    // --- Fingerprint before sort ---
    Fingerprint fp_before;
    unsigned long long gpu_before[2] = {0, 0};
    if (opt.verify) {
      fp_before = cpu_fingerprint(keys, cpu_n, threads);
      CUDA_CHECK(cudaMemsetAsync(d_stats, 0, 2 * sizeof(unsigned long long), stream));
      gpu_fingerprint_kernel<KeyT><<<grid_for(gpu_n, 256, sms), 256, 0, stream>>>(d_keys, gpu_n, d_stats);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaMemcpyAsync(gpu_before, d_stats, sizeof(gpu_before), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      fp_before.hash_sum += gpu_before[0];
      fp_before.bit_sum  += gpu_before[1];
    }

    // --- Sort (overlapped) ---
    // Start GPU sort async (CUB on stream), then CPU sorts its half simultaneously.
    GpuSortStats gpu_st;
    CUDA_CHECK(cudaEventRecord(e0, stream));
    // Submit GPU sort to stream (async).
    // We call gpu_sort_keys which synchronizes at the end — do it in a thread.
    KeyT* gpu_result = nullptr;
    std::exception_ptr gpu_exc;
    std::thread gpu_thread([&] {
      try { gpu_result = gpu_sort_keys(d_keys, gpu_n, plan, ws, gpu_st, stream); }
      catch (...) { gpu_exc = std::current_exception(); }
    });

    // CPU sorts its half while GPU sort runs.
    CpuRadixStats cpu_st;
    auto t_cpu = Clock::now();
    KeyT* cpu_result = cpu_radix_sort(keys, scratch, cpu_n, threads, cpu_st);
    const double cpu_sort_ms = ms_since(t_cpu);

    gpu_thread.join();
    if (gpu_exc) std::rethrow_exception(gpu_exc);

    const double gpu_sort_ms = gpu_st.chunk_ms + gpu_st.merge_ms;
    const double wall_sort_ms = std::max(cpu_sort_ms, gpu_sort_ms);

    // --- Transfer GPU result to CPU RAM ---
    auto t_xfer = Clock::now();
    CUDA_CHECK(cudaMemcpy(keys + cpu_n, gpu_result, gpu_n * sizeof(KeyT), cudaMemcpyDeviceToHost));
    const double xfer_ms = ms_since(t_xfer);

    // --- Merge two sorted halves on CPU ---
    // cpu_result is either keys or scratch; keys[cpu_n, N) holds the GPU half.
    // If cpu_result == scratch, copy it back to keys[0, cpu_n) first.
    if (cpu_result != keys) std::memcpy(keys, cpu_result, cpu_n * sizeof(KeyT));
    auto t_merge = Clock::now();
    std::inplace_merge(std::execution::par, keys, keys + cpu_n, keys + n);
    const double merge_ms = ms_since(t_merge);

    const double total_ms = wall_sort_ms + xfer_ms + merge_ms;
    best_ms = std::min(best_ms, total_ms); sum_ms += total_ms;

    std::printf("\nRun %d of %d (seed %" PRIu64 ")\n", rep + 1, opt.reps, seed);
    std::printf("  generate (wall)  %9.1f ms  (CPU + GPU overlapped)\n", cpu_gen_ms);
    std::printf("  sort CPU half    %9.1f ms  = %.3f G keys/s  (%d pass%s)\n",
                cpu_sort_ms, static_cast<double>(cpu_n) / (cpu_sort_ms * 1e6),
                cpu_st.passes, cpu_st.passes == 1 ? "" : "es");
    std::printf("  sort GPU half    %9.1f ms  = %.2f G keys/s  (radix %.1f ms + merge %.1f ms)\n",
                gpu_sort_ms, static_cast<double>(gpu_n) / (gpu_sort_ms * 1e6),
                gpu_st.chunk_ms, gpu_st.merge_ms);
    std::printf("  overlap wall     %9.1f ms  (%.1f%% parallel efficiency)\n",
                wall_sort_ms, 100.0 * (cpu_sort_ms + gpu_sort_ms) / (2.0 * wall_sort_ms));
    std::printf("  GPU→CPU transfer %9.1f ms  (%.1f GB/s)\n",
                xfer_ms, static_cast<double>(gpu_n * sizeof(KeyT)) / (xfer_ms * 1e6));
    std::printf("  merge (CPU)      %9.1f ms\n", merge_ms);
    std::printf("  sort total       %9.1f ms  = %.3f G keys/s\n",
                total_ms, static_cast<double>(n) / (total_ms * 1e6));

    if (opt.verify) {
      const Fingerprint after = cpu_fingerprint(keys, n, threads);
      const OrderCheck order = cpu_check_sorted(keys, n, threads);
      const bool same = after == fp_before;
      if (order.bad == 0) std::printf("  verify: sorted OK");
      else std::printf("  verify: NOT SORTED, %s pairs out of order", with_commas(order.bad).c_str());
      std::printf(", fingerprint %s (hash 0x%016llx)\n",
                  same ? "OK" : "MISMATCH", static_cast<unsigned long long>(after.hash_sum));
      if (!same || order.bad) ++failures;
    }
  }
  if (opt.reps > 1)
    std::printf("\nBest of %d: %.1f ms (%.3f G keys/s), average %.1f ms\n", opt.reps, best_ms,
                static_cast<double>(n) / (best_ms * 1e6), sum_ms / opt.reps);
  print_samples_cpu(keys, n);

  CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
  CUDA_CHECK(cudaStreamDestroy(stream));
  cudaFree(d_stats); cudaFree(ws.splits); cudaFree(ws.temp); cudaFree(ws.staging); cudaFree(ws.scratch); cudaFree(d_keys);
  release_keys(scratch); release_keys(keys);
  if (failures) std::printf("\n%d run(s) FAILED verification\n", failures);
  return failures ? 1 : 0;
}

// ---------------------------------------------------------------------------------------------------------
// PCIe / GPU memory bandwidth test

int run_bw(const Options& opt, size_t bytes) {
  CUDA_CHECK(cudaSetDevice(opt.device));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, opt.device));
  CUDA_CHECK(cudaFree(nullptr));
  size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));

  uint64_t ram_total = 0, ram_avail = 0;
  const bool have_mem = memory_info(ram_total, ram_avail);
  { const int cps = cores_per_sm(prop.major, prop.minor);
    if (cps) std::printf("GPU %d: %s (sm_%d%d, %d SMs, %d CUDA cores), %s total, %s free\n",
                         opt.device, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                         prop.multiProcessorCount * cps, mib_str(total_b).c_str(), mib_str(free_b).c_str());
    else     std::printf("GPU %d: %s (sm_%d%d, %d SMs), %s total, %s free\n",
                         opt.device, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                         mib_str(total_b).c_str(), mib_str(free_b).c_str()); }
  if (have_mem) std::printf("CPU RAM: %s total, %s available\n", mib_str(ram_total).c_str(), mib_str(ram_avail).c_str());
  std::printf("Transfer size: %s   reps per measurement: %d\n", mib_str(bytes).c_str(), opt.reps);

  if (bytes + kGpuHeadroom > free_b) {
    std::fprintf(stderr, "Transfer size (%s) does not fit in free GPU memory (%s).\n",
                 mib_str(bytes).c_str(), mib_str(free_b).c_str());
    return 2;
  }

  void* d_buf = device_alloc(bytes, "device buffer");
  void* h_paged = ::operator new(bytes, std::align_val_t{64});
  void* h_pinned = nullptr;
  CUDA_CHECK(cudaMallocHost(&h_pinned, bytes));

  std::memset(h_paged, 0xAB, bytes);
  std::memset(h_pinned, 0xAB, bytes);
  CUDA_CHECK(cudaMemset(d_buf, 0xCD, bytes));

  // Use CUDA events for timing: accurate for H2D, D2H, and D2D (host-side wall-clock
  // misses D2D because cudaMemcpy D2D is asynchronous with respect to the CPU).
  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));

  auto measure = [&](const char* label, auto&& fn) {
    fn();  // warmup (not counted)
    float best_ms = 1e30f, sum_ms = 0;
    for (int r = 0; r < opt.reps; ++r) {
      CUDA_CHECK(cudaEventRecord(ev0));
      fn();
      CUDA_CHECK(cudaEventRecord(ev1));
      CUDA_CHECK(cudaEventSynchronize(ev1));
      float ms = 0;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
      best_ms = std::min(best_ms, ms);
      sum_ms += ms;
    }
    const double bw_best = static_cast<double>(bytes) / (best_ms * 1e6);
    const double bw_avg  = static_cast<double>(bytes) / (sum_ms / opt.reps * 1e6);
    std::printf("  %-22s  best %6.2f GB/s  avg %6.2f GB/s\n", label, bw_best, bw_avg);
  };

  std::printf("\nHost → Device\n");
  measure("pageable (malloc)",  [&] { CUDA_CHECK(cudaMemcpy(d_buf, h_paged,  bytes, cudaMemcpyHostToDevice)); });
  measure("pinned (MallocHost)",[&] { CUDA_CHECK(cudaMemcpy(d_buf, h_pinned, bytes, cudaMemcpyHostToDevice)); });

  std::printf("\nDevice → Host\n");
  measure("pageable (malloc)",  [&] { CUDA_CHECK(cudaMemcpy(h_paged,  d_buf, bytes, cudaMemcpyDeviceToHost)); });
  measure("pinned (MallocHost)",[&] { CUDA_CHECK(cudaMemcpy(h_pinned, d_buf, bytes, cudaMemcpyDeviceToHost)); });

  std::printf("\nDevice → Device  (GPU memory bandwidth reference)\n");
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  if (bytes + kGpuHeadroom <= free_b) {
    void* d_dst = device_alloc(bytes, "device buffer 2");
    measure("device memcpy", [&] { CUDA_CHECK(cudaMemcpy(d_dst, d_buf, bytes, cudaMemcpyDeviceToDevice)); });
    cudaFree(d_dst);
  } else {
    std::printf("  (skipped — not enough VRAM for a second buffer)\n");
  }

  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  CUDA_CHECK(cudaFreeHost(h_pinned));
  ::operator delete(h_paged, std::align_val_t{64});
  cudaFree(d_buf);
  return 0;
}

template <typename KeyT>
int run(const Options& opt) {
  switch (opt.algo) {
    case kCpu:       return run_cpu<KeyT>(opt);
    case kGpu:       return run_gpu<KeyT>(opt);
    case kHybrid:    return run_hybrid<KeyT>(opt);
    default:         return run_bw(opt, opt.n * sizeof(KeyT));
  }
}

// ---------------------------------------------------------------------------------------------------------
// Command line

void usage() {
  std::printf(
    "Usage: Sort [options]\n"
    "  --algo <a>         cpu (default), gpu, hybrid, bw (PCIe bandwidth test)\n"
    "  --n <count>        number of keys; K/M/G suffixes (default 1G)\n"
    "  --type <t>         u32 (default), i32, f32\n"
    "  --dist <d>         uniform (default), sorted, reverse, few, equal, nearly\n"
    "  --seed <s>         random seed (default 1)\n"
    "  --reps <r>         number of runs (default 1)\n"
    "  --no-verify        skip order and fingerprint checks\n"
    "CPU / hybrid options:\n"
    "  --cpu-algo <a>     radix (default), std, par\n"
    "  --threads <t>      worker threads (default: all logical processors)\n"
    "GPU / hybrid options:\n"
    "  --chunks <k|auto>  radix-sort chunks to merge (default auto)\n"
    "  --device <id>      CUDA device (default 0)\n");
}

bool parse_count(const char* s, uint64_t& out) {
  char* end = nullptr;
  const double v = std::strtod(s, &end);
  if (end == s || v <= 0) return false;
  double mult = 1;
  if (*end == 'K' || *end == 'k') { mult = 1024.0; ++end; }
  else if (*end == 'M' || *end == 'm') { mult = 1024.0 * 1024; ++end; }
  else if (*end == 'G' || *end == 'g') { mult = 1024.0 * 1024 * 1024; ++end; }
  if (*end != '\0') return false;
  out = static_cast<uint64_t>(v * mult + 0.5);
  return true;
}

bool parse_args(int argc, char** argv, Options& opt) {
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&](const char* name) -> const char* {
      if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", name); std::exit(1); }
      return argv[++i];
    };
    if (a == "--help" || a == "-h" || a == "/?") { usage(); std::exit(0); }
    else if (a == "--n") {
      if (!parse_count(next("--n"), opt.n)) { std::fprintf(stderr, "Invalid --n\n"); return false; }
    } else if (a == "--type") {
      opt.type = next("--type");
    } else if (a == "--dist") {
      const std::string d = next("--dist"); opt.dist = -1;
      for (int k = 0; k < kDistCount; ++k) if (d == kDistNames[k]) opt.dist = k;
      if (opt.dist < 0) { std::fprintf(stderr, "Unknown --dist '%s'\n", d.c_str()); return false; }
    } else if (a == "--seed") {
      opt.seed = std::strtoull(next("--seed"), nullptr, 10);
    } else if (a == "--algo") {
      const std::string g = next("--algo"); opt.algo = -1;
      for (int k = 0; k < 4; ++k) if (g == kAlgoNames[k]) opt.algo = k;
      if (opt.algo < 0) { std::fprintf(stderr, "Unknown --algo '%s' (cpu, gpu, hybrid, bw)\n", g.c_str()); return false; }
    } else if (a == "--cpu-algo") {
      const std::string g = next("--cpu-algo"); opt.cpu_algo = -1;
      for (int k = 0; k < 3; ++k) if (g == kCpuAlgoNames[k]) opt.cpu_algo = k;
      if (opt.cpu_algo < 0) { std::fprintf(stderr, "Unknown --cpu-algo '%s'\n", g.c_str()); return false; }
    } else if (a == "--threads") {
      opt.threads = std::atoi(next("--threads"));
      if (opt.threads < 1) { std::fprintf(stderr, "Invalid --threads\n"); return false; }
    } else if (a == "--chunks") {
      const std::string c = next("--chunks");
      opt.chunks = c == "auto" ? 0 : std::atoi(c.c_str());
      if (c != "auto" && opt.chunks < 1) { std::fprintf(stderr, "Invalid --chunks\n"); return false; }
    } else if (a == "--reps") {
      opt.reps = std::atoi(next("--reps"));
      if (opt.reps < 1) { std::fprintf(stderr, "Invalid --reps\n"); return false; }
    } else if (a == "--device") {
      opt.device = std::atoi(next("--device"));
    } else if (a == "--no-verify") {
      opt.verify = false;
    } else {
      std::fprintf(stderr, "Unknown option '%s' (see --help)\n", a.c_str()); return false;
    }
  }
  if (opt.n < 2 || opt.n > (1ull << 32)) { std::fprintf(stderr, "--n must be between 2 and 4G\n"); return false; }
  if (opt.chunks > 0 && static_cast<uint64_t>(opt.chunks) > opt.n) opt.chunks = static_cast<int>(opt.n);
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  Options opt;
  if (!parse_args(argc, argv, opt)) return 1;
  if (opt.type == "u32" || opt.type == "uint32") return run<uint32_t>(opt);
  if (opt.type == "i32" || opt.type == "int32")  return run<int32_t>(opt);
  if (opt.type == "f32" || opt.type == "float")  return run<float>(opt);
  std::fprintf(stderr, "Unknown --type '%s' (u32, i32, f32)\n", opt.type.c_str());
  return 1;
}
