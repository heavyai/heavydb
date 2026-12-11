/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#define DECIMAL_BLOCK_SUM_NO_MAIN
#include "adaptive_common.cu"

#include <random>
#include <set>
#include <sstream>
#ifdef __linux__
#include <sched.h>
#endif

namespace {
#ifdef EXPERIMENT_REGISTER_GROUPS
constexpr const char* layout = "static";
#else
constexpr const char* layout = "indexed";
#endif
struct Options {
  size_t n = 1u << 24;
  int reps = 12, warm = 2, batch = 0;
  unsigned seed = 32591, shuffle_seed = 100003;
  std::vector<int> caps{1, 2, 4, 8, 9, 16, 32, 64, 92, 128, 256, 512, 922, 2048, 8192};
};

std::string wide(W value) {
  if (!value)
    return "0";
  const bool neg = value < 0;
  if (neg)
    value = -value;
  std::string s;
  for (; value; value /= 10)
    s += char('0' + value % 10);
  if (neg)
    s += '-';
  std::reverse(s.begin(), s.end());
  return s;
}

Options parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; i += 2) {
    const std::string k(argv[i]);
    require(i + 1 < argc, "missing option value");
    std::string v(argv[i + 1]);
    if (k == "--rows")
      o.n = std::stoull(v);
    else if (k == "--pairs")
      o.reps = std::stoi(v);
    else if (k == "--warmups")
      o.warm = std::stoi(v);
    else if (k == "--batch")
      o.batch = std::stoi(v);
    else if (k == "--data-seed")
      o.seed = std::stoul(v);
    else if (k == "--shuffle-seed")
      o.shuffle_seed = std::stoul(v);
    else if (k == "--caps") {
      std::stringstream ss(v);
      std::string item;
      o.caps.clear();
      while (std::getline(ss, item, ','))
        o.caps.push_back(std::stoi(item));
    } else
      throw std::runtime_error("unknown option " + k);
  }
  require(o.n && o.n <= (1u << 27) && o.reps >= 2 && o.reps <= 1000 && o.reps % 2 == 0 &&
              o.warm >= 2 && o.warm <= 1000 && o.batch >= 0 && o.batch < 1000 &&
              !o.caps.empty(),
          "invalid options");
  for (int cap : o.caps)
    require(cap > 0 && cap <= tile && cap <= safe_rows,
            "cap outside positive, proved CPU tile bound");
  return o;
}

void placement(const char* name, const void* ptr) {
#ifdef __linux__
  // numa_maps identifies mappings by start address, not by C++ object address.
  std::ifstream maps("/proc/self/maps");
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  std::string line;
  while (std::getline(maps, line)) {
    const size_t dash = line.find('-'), space = line.find(' ');
    uintptr_t start = std::stoull(line.substr(0, dash), nullptr, 16);
    uintptr_t end = std::stoull(line.substr(dash + 1, space - dash - 1), nullptr, 16);
    if (addr < start || addr >= end)
      continue;
    std::string prefix = line.substr(0, dash) + " ";
    std::ifstream nm("/proc/self/numa_maps");
    while (std::getline(nm, line))
      if (line.compare(0, prefix.size(), prefix) == 0) {
        std::cerr << "host_mapping " << name << " " << line << '\n';
        return;
      }
    break;
  }
#endif
}

void run(const Options& o) {
  cudaDeviceProp prop;
  ck(cudaGetDeviceProperties(&prop, 0));
  char pci[32]{};
  ck(cudaDeviceGetPCIBusId(pci, sizeof pci, 0));
  std::cerr << "device=" << prop.name << " pci=" << pci << " SM=" << prop.major
            << prop.minor << " threads=" << omp_get_max_threads() << " layout=" << layout
            << " batch=" << o.batch << " data_seed=" << o.seed
            << " shuffle_seed=" << o.shuffle_seed << '\n';
#ifdef __linux__
  std::vector<int> cpus(omp_get_max_threads(), -1);
#pragma omp parallel
  cpus[omp_get_thread_num()] = sched_getcpu();
  std::cerr << "omp_worker_cpu";
  for (int c : cpus)
    std::cerr << ' ' << c;
  std::cerr << '\n';
#endif
  Case input{std::vector<I>(o.n), std::vector<uint8_t>(o.n)};
  Sum keyed[groups]{}, scalar{};
  uint64_t fingerprint = 14695981039346656037ULL;
  uint32_t gen = o.seed;
  for (size_t i = 0; i < o.n; ++i) {
    gen = 1664525u * gen + 1013904223u;
    auto k = input.k[i] = gen % 29 == 0 ? 255 : (gen >> 16) % groups;
    I v = max15 - gen;
    if (gen & (1u << 31)) {
      if ((gen & (3u << 24)) == 0)
        v = -v;
    }
    if (gen % 67 == 0)
      v = 0;
    if (gen % 53 == 0)
      v = nil;
    input.v[i] = v;
    fingerprint = (fingerprint ^ uint64_t(v)) * 1099511628211ULL;
    fingerprint = (fingerprint ^ k) * 1099511628211ULL;
    if (k >= groups)
      continue;
    keyed[k].occupied = scalar.occupied = 1;
    if (v == nil)
      continue;
    require(v >= -max15 && v <= max15, "generator exceeds common proof");
    keyed[k].v += W(v);
    scalar.v += W(v);
    keyed[k].seen = scalar.seen = 1;
  }
  placement("value", input.v.data());
  placement("key", input.k.data());
  std::cerr << "rows=" << o.n << " fingerprint=" << fingerprint
            << " oracle_scalar=" << wide(scalar.v) << '/' << scalar.seen << '/'
            << scalar.occupied;
  for (const Sum& s : keyed)
    std::cerr << " oracle_group=" << wide(s.v) << '/' << s.seen << '/' << s.occupied;
  std::cerr << '\n';
  const int blocks = (o.n + lanes * per_lane - 1) / (lanes * per_lane);
  const int tiles = (o.n + tile - 1) / tile;
  std::cerr << "cpu_tiles=" << tiles << " cpu_tile_rows=" << tile
            << " gpu_blocks=" << blocks << " gpu_lanes=" << lanes
            << " rows_per_lane=" << per_lane << '\n';
  Device<I> dv(o.n);
  Device<uint8_t> dk(o.n);
  Device<Sum> dp(blocks * groups), dr(groups);
  ck(cudaMemcpy(dv.p, input.v.data(), o.n * sizeof(I), cudaMemcpyHostToDevice));
  ck(cudaMemcpy(dk.p, input.k.data(), o.n, cudaMemcpyHostToDevice));
  const Inputs host{input.v.data(), input.k.data()}, dev{dv.p, dk.p};
  std::vector<Sum> partial(tiles * groups);
  cudaEvent_t start, stop;
  ck(cudaEventCreate(&start));
  ck(cudaEventCreate(&stop));
  std::printf(
      "layout,shape,device,cap,pair,mode,ms,arm,batch,iteration,setting_order,rows,data_"
      "seed,shuffle_seed\n");
  std::mt19937 rng(o.shuffle_seed);
  for (int phase = 0; phase < 2; ++phase) {
    const bool gpu = (phase + o.batch) % 2;
    using Setting = std::pair<int, int>;
    std::vector<Setting> settings;
    std::set<int> caps;
    for (int c : o.caps)
      caps.insert(gpu ? std::min(c, per_lane) : c);
    for (int g : {1, groups})
      for (int c : caps)
        settings.emplace_back(g, c);
    for (int rep = -o.warm; rep < o.reps; ++rep) {
      std::shuffle(settings.begin(), settings.end(), rng);
      for (size_t order = 0; order < settings.size(); ++order) {
        const auto [g, cap] = settings[order];
        require(cap > 0 && cap <= (gpu ? per_lane : tile), "invalid effective cap");
        const auto checked = BlockCap::checked(decimal_bound(15), cap);
        for (int arm = 0; arm < 2; ++arm) {
          bool blocked = (rep + o.warm + arm + cap + g + o.batch) % 2;
          auto once = [&](auto gt, auto bt) {
            constexpr int G = decltype(gt)::value;
            constexpr bool B = decltype(bt)::value;
            Sum out[G];
            double ms;
            if (gpu) {
              ck(cudaEventRecord(start));
              if constexpr (B)
                gpu_scan<G, true, false, true>
                    <<<blocks, lanes>>>(dev, o.n, dp.p, checked);
              else
                gpu_scan<G, false, false><<<blocks, lanes>>>(dev, o.n, dp.p);
              finish<G><<<G, lanes>>>(dp.p, blocks, dr.p);
              ck(cudaEventRecord(stop));
              ck(cudaEventSynchronize(stop));
              ck(cudaGetLastError());
              float t;
              ck(cudaEventElapsedTime(&t, start, stop));
              ms = t;
              ck(cudaMemcpy(out, dr.p, sizeof(out), cudaMemcpyDeviceToHost));
            } else {
              const auto t = std::chrono::steady_clock::now();
              if constexpr (B)
                cpu<G, true, false, true>(host, o.n, partial.data(), out, checked);
              else
                cpu<G, false, false>(host, o.n, partial.data(), out);
              ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t)
                       .count();
            }
            for (int j = 0; j < G; ++j) {
              const auto& ref = G == 1 ? scalar : keyed[j];
              require(out[j].v == ref.v && out[j].seen == ref.seen &&
                          out[j].occupied == ref.occupied,
                      "wide oracle/presence mismatch");
            }
            if (rep >= 0)
              std::printf("%s,%s,%s,%d,%d,%s,%.8f,%d,%d,%d,%zu,%zu,%u,%u\n",
                          layout,
                          G == 1 ? "scalar" : "keyed4",
                          gpu ? "GPU" : "CPU",
                          cap,
                          o.batch * o.reps + rep,
                          B ? "block64" : "wide128",
                          ms,
                          arm,
                          o.batch,
                          rep,
                          order,
                          o.n,
                          o.seed,
                          o.shuffle_seed);
          };
          auto dispatch = [&](auto gtag) {
            if (blocked)
              once(gtag, std::true_type{});
            else
              once(gtag, std::false_type{});
          };
          if (g == 1)
            dispatch(std::integral_constant<int, 1>{});
          else
            dispatch(std::integral_constant<int, groups>{});
        }
      }
      std::fflush(stdout);
    }
  }
  ck(cudaEventDestroy(start));
  ck(cudaEventDestroy(stop));
  std::cerr << "PASS every warmup and measured arm matched wide sum/seen/occupied\n";
}
}  // namespace
int main(int argc, char** argv) try {
  run(parse(argc, argv));
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
