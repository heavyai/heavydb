/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Standalone arithmetic experiment. Not registered in the server or the CI suite.
#include <cuda_runtime.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using I = int64_t;
using W = __int128;
constexpr I max15 = 999999999999999LL;
constexpr int safe_rows = INT64_MAX / max15;
static_assert(safe_rows == 9223);
constexpr int tile = 8192, lanes = 128, per_lane = 128;
static_assert(tile <= safe_rows && per_lane <= safe_rows);
constexpr I nil = INT64_MIN;
constexpr int groups = 4;
// A term limit of zero is a refusal to use the narrow-term reader, not a
// zero-valued SUM. Callers must retain their wide expression evaluator then.
using U = uint64_t;
constexpr U narrow_max = INT64_MAX;
struct TermBound {
  bool known;
  U max_abs;
};
constexpr TermBound decimal_bound(int precision) {
  if (precision < 1 || precision > 18)
    return {false, 0};
  U n = 1;
  for (int i = 0; i < precision; ++i)
    n *= 10;
  return {true, n - 1};
}
constexpr TermBound product_bound(TermBound a, TermBound b) {
  if (!a.known || !b.known || a.max_abs > narrow_max || b.max_abs > narrow_max ||
      (a.max_abs && b.max_abs > narrow_max / a.max_abs))
    return {false, 0};
  return {true, a.max_abs * b.max_abs};
}
constexpr int bucket(TermBound bound, int preferred) {
  if (!bound.known || bound.max_abs > narrow_max || preferred < 1)
    return 0;
  if (!bound.max_abs)
    return preferred;
  const U n = narrow_max / bound.max_abs;
  return n < U(preferred) ? int(n) : preferred;
}
// Only the host mints an adaptive cap, once, from the reader's proven term bound.
class BlockCap {
 public:
  static BlockCap checked(TermBound proof, int rows) {
    if (rows <= 0 || bucket(proof, rows) != rows)
      throw std::invalid_argument("invalid or unproven adaptive row cap");
    return BlockCap(rows);
  }
  const int rows;

 private:
  explicit BlockCap(int n) : rows(n) {}
};
static_assert(std::is_trivially_copyable<BlockCap>::value &&
              sizeof(BlockCap) == sizeof(int));
template <bool NeedsCap>
using CapArg = std::conditional_t<NeedsCap, BlockCap, int>;
struct alignas(16) Sum {
  W v;
  uint64_t seen;
  uint64_t occupied;
};
struct Inputs {
  const I* value;
  const uint8_t* key;
};
struct Q1Columns {
  const uint32_t* price;
  const uint16_t* meta;
};
struct Case {
  std::vector<I> v;
  std::vector<uint8_t> k;
};

template <bool Charge>
__host__ __device__ inline bool read_term(Inputs in, size_t j, unsigned& k, I& term) {
  k = in.key[j];
  const I v = in.value[j];
  if (k >= groups)
    return false;
  term = Charge && v != nil ? v * (100 - I(j % 11)) * (100 + I(j % 9)) : v;
  return true;
}
template <bool Charge>
__host__ __device__ inline bool read_term(Q1Columns in, size_t j, unsigned& k, I& term) {
  static_assert(Charge, "real Q1 scan computes charge");
  const unsigned m = in.meta[j];
  k = m & 7;
  if (k >= groups)
    return false;
  term = I(in.price[j]) * (100 - I((m >> 3) & 15)) * (100 + I((m >> 7) & 15));
  return true;
}

void ck(cudaError_t e) {
  if (e != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(e));
}
template <class T>
struct Device {
  T* p;
  explicit Device(size_t n) { ck(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T))); }
  ~Device() { cudaFree(p); }
  Device(const Device&) = delete;
};
void require(bool b, const char* what) {
  if (!b)
    throw std::runtime_error(what);
}

// The block representation is private. Only widened values and presence cross
// tile, worker, and device boundaries. No narrowing or SQL precision check here.
template <int G, bool Block, bool Charge, class Reader>
__host__ __device__ inline void scan(Reader in,
                                     size_t first,
                                     size_t end,
                                     int stride,
                                     Sum* out) {
  using A = typename std::conditional<Block, I, W>::type;
  A sum[G]{};
  unsigned mask = 0;
  unsigned occupied = 0;
  for (size_t j = first; j < end; j += stride) {
    unsigned k;
    I term;
    if (!read_term<Charge>(in, j, k, term))
      continue;
    const unsigned g = G == 1 ? 0 : k;
    occupied |= 1u << g;
    if constexpr (std::is_same<Reader, Inputs>::value) {
      if (term == nil)
        continue;
    }
#ifdef EXPERIMENT_REGISTER_GROUPS
    // Static subscripts let both compilers keep the group states in registers.
    // Compare both accumulator widths with AND without this specialization.
#pragma unroll
    for (int i = 0; i < G; ++i) {
      sum[i] += (g == i) ? term : I(0);
    }
#else
    sum[g] += term;
#endif
    mask |= 1u << g;
  }
  for (int g = 0; g < G; ++g)
    out[g] = {W(sum[g]), (mask >> g) & 1u, (occupied >> g) & 1u};
}

__host__ __device__ inline void merge(Sum& a, Sum b) {
  a.v += b.v;
  a.seen |= b.seen;
  a.occupied |= b.occupied;
}
template <int G, bool B, bool C, bool Adaptive, class Reader>
__host__ __device__ inline void scan_tile(Reader in,
                                          size_t first,
                                          size_t end,
                                          int stride,
                                          CapArg<Adaptive && B> cap,
                                          Sum* out) {
  if constexpr (Adaptive && B) {
    // Limit is a positive plan constant. Charge ALL visited rows against it,
    // including filtered and NULL rows. No per-group counter or overflow branch.
    const int limit = cap.rows;
    if (first < end && (end - first - 1) / stride >= size_t(limit)) {
      for (int g = 0; g < G; ++g)
        out[g] = {};
      const size_t span = size_t(stride) * limit;
      while (first < end) {
        const size_t next = first + (end - first < span ? end - first : span);
        Sum piece[G];
        scan<G, true, C>(in, first, next, stride, piece);
        for (int g = 0; g < G; ++g)
          merge(out[g], piece[g]);
        first = next;
      }
      return;
    }
  }
  scan<G, B, C>(in, first, end, stride, out);
}
template <int G, bool B, bool C, bool Adaptive = false, class Reader>
void cpu(Reader in,
         size_t n,
         Sum* partial,
         Sum* result,
         CapArg<Adaptive && B> limit = {}) {
  const int nt = (n + tile - 1) / tile;
#pragma omp parallel for schedule(static)
  for (int t = 0; t < nt; ++t) {
    const size_t a = size_t(t) * tile;
    scan_tile<G, B, C, Adaptive>(in, a, std::min(n, a + tile), 1, limit, partial + t * G);
  }
  std::fill_n(result, G, Sum{});
  for (int t = 0; t < nt; ++t)
    for (int g = 0; g < G; ++g)
      merge(result[g], partial[t * G + g]);
}

// Each lane reads a coalesced stripe. Both variants use identical CTA and
// final reductions; neither performs an atomic add for every input row.
template <int G, bool B, bool C, bool Adaptive = false, class Reader>
__global__ void gpu_scan(Reader in,
                         size_t n,
                         Sum* partial,
                         CapArg<Adaptive && B> limit = {}) {
  __shared__ Sum shared[lanes];
  Sum local[G];
  size_t begin = size_t(blockIdx.x) * lanes * per_lane;
  size_t end = begin + lanes * per_lane;
  scan_tile<G, B, C, Adaptive>(
      in, begin + threadIdx.x, n < end ? n : end, lanes, limit, local);
  for (int g = 0; g < G; ++g) {
    shared[threadIdx.x] = local[g];
    __syncthreads();
    for (int d = lanes / 2; d; d /= 2) {
      if (threadIdx.x < d)
        merge(shared[threadIdx.x], shared[threadIdx.x + d]);
      __syncthreads();
    }
    if (!threadIdx.x)
      partial[blockIdx.x * G + g] = shared[0];
    __syncthreads();
  }
}
template <int G>
__global__ void finish(const Sum* partial, int blocks, Sum* result) {
  __shared__ Sum shared[lanes];
  Sum s{};
  for (int t = threadIdx.x; t < blocks; t += lanes)
    merge(s, partial[t * G + blockIdx.x]);
  shared[threadIdx.x] = s;
  __syncthreads();
  for (int d = lanes / 2; d; d /= 2) {
    if (threadIdx.x < d)
      merge(shared[threadIdx.x], shared[threadIdx.x + d]);
    __syncthreads();
  }
  if (!threadIdx.x)
    result[blockIdx.x] = shared[0];
}

bool fits(W x, int precision) {
  require(precision >= 1 && precision <= 38, "invalid output precision");
  W lim = 1;
  for (int i = 0; i < precision; ++i)
    lim *= 10;
  return x > -lim && x < lim;
}
enum class Status { Null, Value, Overflow };
Status finalize(Sum s, int p) {
  return !s.seen ? Status::Null : fits(s.v, p) ? Status::Value : Status::Overflow;
}
Status oracle_status(Sum s, int p) {
  require(p >= 1 && p <= 38, "invalid oracle output precision");
  if (!s.seen)
    return Status::Null;
  // Strip p digits without negating INT128_MIN or depending on a narrow term bound.
  for (int i = 0; i < p; ++i)
    s.v /= 10;
  return s.v ? Status::Overflow : Status::Value;
}
template <bool Adaptive>
CapArg<Adaptive> visit_limit(TermBound proof, int preferred) {
  const int rows = bucket(proof, preferred);
  if constexpr (Adaptive) {
    return BlockCap::checked(proof, rows);
  } else {
    require(rows == preferred, "term bound does not permit the fixed tile");
    return 0;
  }
}
template <int G, bool C, bool Adaptive = false>
void visit(const Case& c,
           const char* label,
           int repeats,
           int precision = 15,
           TermBound proof = decimal_bound(15)) {
  const auto host_limit = visit_limit<Adaptive>(proof, tile);
  const auto gpu_limit = visit_limit<Adaptive>(proof, per_lane);
  const size_t n = c.v.size();
  const int blocks = std::max<size_t>(1, (n + lanes * per_lane - 1) / (lanes * per_lane));
  std::vector<Sum> partial(G * ((n + tile - 1) / tile)), oracle(G);
  Sum out[G];
  for (size_t i = 0; i < n; ++i) {
    if (c.k[i] >= groups)
      continue;
    auto& s = oracle[G == 1 ? 0 : c.k[i]];
    s.occupied = 1;
    if (c.v[i] == nil)
      continue;
    W x = c.v[i];
    if (C) {
      require(x >= 0 && x <= 12000000, "charge generator outside declared input bound");
      x *= (100 - i % 11) * (100 + i % 9);
    }
    require(x >= -W(proof.max_abs) && x <= W(proof.max_abs), "term outside proof");
    s.v += x;
    s.seen = 1;
  }
  auto check = [&] {
    for (int g = 0; g < G; ++g) {
      require(out[g].v == oracle[g].v && out[g].seen == oracle[g].seen &&
                  out[g].occupied == oracle[g].occupied,
              "oracle mismatch");
      require(finalize(out[g], precision) == oracle_status(oracle[g], precision),
              "final requested precision status");
      require(finalize(out[g], 38) == oracle_status(oracle[g], 38),
              "final decimal(38,s) status");
    }
  };
  Device<I> dv(n);
  Device<uint8_t> dk(n);
  Device<Sum> dp(blocks * G), dr(G);
  if (n) {
    ck(cudaMemcpy(dv.p, c.v.data(), n * sizeof(I), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dk.p, c.k.data(), n, cudaMemcpyHostToDevice));
  }
  const Inputs host{c.v.data(), c.k.data()}, dev{dv.p, dk.p};
  cudaEvent_t a, b;
  ck(cudaEventCreate(&a));
  ck(cudaEventCreate(&b));
  for (int device = 0; device < 2; ++device) {
    for (int r = -2; r < repeats; ++r)
      for (int order = 0; order < 2; ++order) {
        const bool blocked = (r + 2 + order) % 2;
        double ms;
        if (device) {
          ck(cudaEventRecord(a));
          if (blocked)
            gpu_scan<G, true, C, Adaptive><<<blocks, lanes>>>(dev, n, dp.p, gpu_limit);
          else
            gpu_scan<G, false, C><<<blocks, lanes>>>(dev, n, dp.p);
          finish<G><<<G, lanes>>>(dp.p, blocks, dr.p);
          ck(cudaGetLastError());
          ck(cudaEventRecord(b));
          ck(cudaEventSynchronize(b));
          float f;
          ck(cudaEventElapsedTime(&f, a, b));
          ms = f;
          ck(cudaMemcpy(out, dr.p, sizeof(out), cudaMemcpyDeviceToHost));
        } else {
          auto start = std::chrono::steady_clock::now();
          if (blocked)
            cpu<G, true, C, Adaptive>(host, n, partial.data(), out, host_limit);
          else
            cpu<G, false, C>(host, n, partial.data(), out);
          ms = std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - start)
                   .count();
        }
        check();
        if (r >= 0 && repeats > 1)
          std::printf("%s,%zu,%d,%s,%d,%s,%.8f\n",
                      label,
                      n,
                      G,
                      device ? "GPU" : "CPU",
                      r,
                      blocked ? "block64" : "wide128",
                      ms);
      }
  }
  ck(cudaEventDestroy(a));
  ck(cudaEventDestroy(b));
}
W positive_coefficient(const std::string& text) {
  W x = 0;
  require(!text.empty() && text.size() <= 38, "invalid oracle precision");
  for (char c : text) {
    require(c >= '0' && c <= '9', "invalid oracle digit");
    x = x * 10 + c - '0';
  }
  return x;
}
template <typename T>
void load_column(const std::string& file, T* dst, size_t n) {
  std::ifstream input(file, std::ios::binary | std::ios::ate);
  require(input && input.tellg() == std::streamoff(n * sizeof(T)), "wrong input size");
  input.seekg(0);
  input.read(reinterpret_cast<char*>(dst), n * sizeof(T));
  require(bool(input), "input read failed");
}
void measured_sf(const char* manifest, int reps) {
  struct Part {
    std::string stem;
    size_t rows;
  };
  std::ifstream f(manifest);
  std::vector<Part> parts;
  std::string stem;
  size_t n = 0;
  Sum ref[groups]{};
  while (f >> stem) {
    size_t rows;
    require(bool(f >> rows) && rows > 0 && rows < 1000000000, "bad part");
    n += rows;
    parts.push_back({stem, rows});
    for (auto& s : ref) {
      std::string v;
      require(bool(f >> v), "missing sum");
      s.v += positive_coefficient(v);
      s.seen = 1;
    }
  }
  require(n == 5999989709ULL && reps >= 2, "expected complete SF1000 LINEITEM");
  // Packed and bounded by decimal_block_sf.py: with the actual 0..10 and
  // 0..8 factors even UINT32_MAX price cents yields < 10^15 per row.
  static_assert(uint64_t(UINT32_MAX) * 100 * 108 <= max15);
  std::unique_ptr<uint32_t[]> price(new uint32_t[n]);
  std::unique_ptr<uint16_t[]> meta(new uint16_t[n]);
  size_t off = 0;
  for (const auto& part : parts) {
    load_column(part.stem + ".price", price.get() + off, part.rows);
    load_column(part.stem + ".meta", meta.get() + off, part.rows);
    off += part.rows;
  }
  const int blocks = (n + lanes * per_lane - 1) / (lanes * per_lane);
  Device<uint32_t> pv(n);
  Device<uint16_t> mv(n);
  Device<Sum> dp(blocks * groups), dr(groups);
  ck(cudaMemcpy(pv.p, price.get(), 4 * n, cudaMemcpyHostToDevice));
  ck(cudaMemcpy(mv.p, meta.get(), 2 * n, cudaMemcpyHostToDevice));
  std::vector<Sum> partial(groups * ((n + tile - 1) / tile));
  const Q1Columns host{price.get(), meta.get()}, device{pv.p, mv.p};
  Sum out[groups];
  cudaEvent_t a, b;
  ck(cudaEventCreate(&a));
  ck(cudaEventCreate(&b));
  std::puts("shape,rows,groups,device,pair,mode,ms");
  for (int dev = 0; dev < 2; ++dev) {
    for (int r = -2; r < reps; ++r)
      for (int order = 0; order < 2; ++order) {
        const bool blocked = (r + 2 + order) % 2;
        double ms;
        if (!dev) {
          auto begin = std::chrono::steady_clock::now();
          if (blocked)
            cpu<groups, true, true>(host, n, partial.data(), out);
          else
            cpu<groups, false, true>(host, n, partial.data(), out);
          ms = std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - begin)
                   .count();
        } else {
          ck(cudaEventRecord(a));
          if (blocked)
            gpu_scan<groups, true, true><<<blocks, lanes>>>(device, n, dp.p);
          else
            gpu_scan<groups, false, true><<<blocks, lanes>>>(device, n, dp.p);
          finish<groups><<<groups, lanes>>>(dp.p, blocks, dr.p);
          ck(cudaGetLastError());
          ck(cudaEventRecord(b));
          ck(cudaEventSynchronize(b));
          float d;
          ck(cudaEventElapsedTime(&d, a, b));
          ms = d;
          ck(cudaMemcpy(out, dr.p, sizeof(out), cudaMemcpyDeviceToHost));
        }
        for (int g = 0; g < groups; ++g)
          require(out[g].occupied && finalize(out[g], 38) == Status::Value &&
                      out[g].v == ref[g].v,
                  "SF1000 oracle");
        if (r >= 0) {
          std::printf("sf1000_charge,%zu,4,%s,%d,%s,%.8f\n",
                      n,
                      dev ? "GPU" : "CPU",
                      r,
                      blocked ? "block64" : "wide128",
                      ms);
          std::fflush(stdout);
        }
      }
  }
  ck(cudaEventDestroy(a));
  ck(cudaEventDestroy(b));
}
#ifndef DECIMAL_BLOCK_SUM_NO_MAIN
int main(int argc, char** argv) try {
  if (argc == 4 && std::string(argv[1]) == "--adaptive") {
    const size_t n = std::stoull(argv[2]);
    const int reps = std::stoi(argv[3]);
    require(n > 0 && n <= (1u << 27) && reps >= 2, "invalid adaptive benchmark size");
    static_assert(bucket(decimal_bound(15), tile) == 8192 &&
                  bucket(decimal_bound(16), tile) == 922 &&
                  bucket(decimal_bound(17), tile) == 92 &&
                  bucket(decimal_bound(18), tile) == 9);
    static_assert(bucket(decimal_bound(19), tile) == 0 &&
                  bucket(decimal_bound(38), tile) == 0);
    static_assert(bucket({true, 0}, tile) == tile &&
                  bucket({true, narrow_max}, tile) == 1);
    static_assert(!product_bound(decimal_bound(15), decimal_bound(15)).known);
    static_assert(!product_bound({true, narrow_max}, {true, 2}).known);
    const auto charge =
        product_bound(product_bound({true, 12000000}, {true, 100}), {true, 108});
    require(charge.known && charge.max_abs == 129600000000ULL, "wrong charge bound");
    std::puts("shape,rows,groups,device,pair,mode,ms");
    for (const int p : {9, 15, 16, 17, 18}) {
      const auto b = decimal_bound(p);
      const int k = bucket(b, tile), lane = bucket(b, per_lane);
      std::fprintf(stderr, "precision=%d cpu_bucket=%d gpu_lane_bucket=%d\n", p, k, lane);
      for (const int boundary : {k, lane * lanes, tile, per_lane * lanes}) {
        for (const int delta : {-1, 0, 1}) {
          const size_t count = boundary + delta;
          Case c{std::vector<I>(count, I(b.max_abs)), std::vector<uint8_t>(count, 0)};
          visit<1, false, true>(c, "positive", 1, p, b);
          for (auto& v : c.v)
            v = -v;
          visit<1, false, true>(c, "negative", 1, p, b);
        }
      }
      Case c{std::vector<I>(n), std::vector<uint8_t>(n)};
      for (size_t i = 0; i < n; ++i) {
        c.k[i] = i % 31 == 0 ? 255 : i % 4;
        c.v[i] = i % 4 == 2 || i % 37 == 0 ? nil
                 : i % 4 == 3              ? 0
                                           : (i < n / 2 ? I(b.max_abs) : -I(b.max_abs));
      }
      visit<4, false, true>(c, ("p" + std::to_string(p)).c_str(), reps, p, b);
    }
    Case prices{std::vector<I>(n, 12000000), std::vector<uint8_t>(n)};
    for (size_t i = 0; i < n; ++i)
      prices.k[i] = i % 4;
    visit<4, true, true>(prices, "bounded_charge", reps, 18, charge);
    std::fprintf(stderr, "PASS adaptive exact wide oracles (CPU/GPU).\n");
    return 0;
  }
  if (argc == 4 && std::string(argv[1]) == "--sf1000") {
    measured_sf(argv[2], std::stoi(argv[3]));
    return 0;
  }
  const size_t n = argc > 1 ? std::stoull(argv[1]) : (1u << 26);
  const int reps = argc > 2 ? std::stoi(argv[2]) : 12;
  require(n > 0 && n <= (1u << 28) && reps >= 2, "N in [1,2^28], reps >=2");
  cudaDeviceProp prop;
  ck(cudaGetDeviceProperties(&prop, 0));
  std::fprintf(stderr, "GPU=%s CPU_threads=%d\n", prop.name, omp_get_max_threads());
  require(W(safe_rows) * max15 <= INT64_MAX && W(safe_rows + 1) * max15 > INT64_MAX,
          "bound");
  W lim = 1;
  for (int i = 0; i < 38; i++)
    lim *= 10;
  require(fits(lim - 1, 38) && fits(1 - lim, 38) && !fits(lim, 38) && !fits(-lim, 38),
          "final precision");
  for (size_t size :
       {0u, 1u, 8191u, 8192u, 8193u, 9223u, 9224u, 16383u, 16384u, 16385u, 32771u}) {
    Case c{std::vector<I>(size, max15), std::vector<uint8_t>(size, 0)};
    visit<1, false>(c, "positive", 1);
    for (auto& v : c.v)
      v = -max15;
    visit<1, false>(c, "negative", 1);
    for (size_t i = 0; i < size; ++i)
      c.v[i] = i < size / 2 ? max15 : -max15;
    if (size == 32771) {
      // Prefix is outside int64; sum returns to -max15 and fits precision 15.
      require(W(size / 2) * max15 > INT64_MAX && fits(-W(max15), 15),
              "cancellation case");
    }
    visit<1, false>(c, "cancellation", 1);
    for (size_t i = 0; i < size; ++i) {
      c.k[i] = i % 5;
      c.v[i] = c.k[i] == 2 ? nil : (i % 3 ? max15 : -max15);
    }
    visit<4, false>(c, "group-null-and-selection", 1);
    for (auto& v : c.v)
      if (v != nil)
        v = 12000000;
    visit<4, true>(c, "max-price-charge", 1);
  }
  visit<4, false>({{nil, 0, 1234}, {2, 1, 255}}, "present-null-present-zero-absent", 1);
  Case c{std::vector<I>(n), std::vector<uint8_t>(n)};
  uint32_t rng = 37;
  for (size_t i = 0; i < n; ++i) {
    rng = rng * 1664525u + 1013904223u;
    c.k[i] = rng % 29 == 0 ? 255 : (rng >> 24) % 4;
    c.v[i] = rng % 53 == 0 ? nil : 100 * (1 + (rng >> 8) % 50);
  }
  std::puts("shape,rows,groups,device,pair,mode,ms");
  visit<1, false>(c, "quantity", reps);
  visit<4, false>(c, "quantity", reps);
  for (size_t i = 0; i < n; ++i)
    if (c.v[i] != nil)
      c.v[i] = 1 + (i * 65537ull) % 12000000;
  visit<4, true>(c, "charge", reps);
  std::fprintf(stderr, "All boundary, NULL, cancellation and timed oracles passed.\n");
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
#endif
