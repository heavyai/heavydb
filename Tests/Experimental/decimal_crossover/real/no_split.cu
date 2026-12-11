/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#define DECIMAL_BLOCK_SUM_NO_MAIN
#include <array>
#include "common_decimal_block_sum.cu"
#include "cpu_placement.h"

#ifdef EXPERIMENT_REGISTER_GROUPS
constexpr const char* layout = "static";
#else
constexpr const char* layout = "indexed";
#endif
int main(int argc, char** argv) try {
  require(argc == 4, "usage: bench CPU|GPU manifest.txt schedule.txt");
  const bool gpu = std::string(argv[1]) == "GPU";
  require(gpu || std::string(argv[1]) == "CPU", "invalid backend");
  std::ifstream manifest(argv[2]), schedule(argv[3]);
  std::string stem, value;
  size_t n;
  require(bool(manifest >> stem >> n) && n == 300005790 && bool(schedule),
          "invalid input");
  W oracle[groups];
  for (auto& expected : oracle) {
    require(bool(manifest >> value), "missing coefficient");
    expected = positive_coefficient(value);
  }
  require(!(manifest >> value), "expected exactly one source part");
  static_assert(
      bucket(product_bound(product_bound({true, UINT32_MAX}, {true, 100}), {true, 108}),
             tile) == tile);
  std::unique_ptr<uint32_t[]> price(new uint32_t[n]);
  std::unique_ptr<uint16_t[]> meta(new uint16_t[n]);
  load_column(stem + ".price", price.get(), n);
  load_column(stem + ".meta", meta.get(), n);
  const int blocks = (n + lanes * per_lane - 1) / (lanes * per_lane);
  const int tiles = (n + tile - 1) / tile;
  Q1Columns host{price.get(), meta.get()}, dev{};
  std::unique_ptr<Device<uint32_t>> pv;
  std::unique_ptr<Device<uint16_t>> mv;
  std::unique_ptr<Device<Sum>> dp, dr;
  std::vector<Sum> partial;
  cudaEvent_t a{}, b{};
  if (gpu) {
    int devices = 0;
    ck(cudaGetDeviceCount(&devices));
    require(devices == 1, "expected single leased H200");
    cudaDeviceProp prop;
    ck(cudaGetDeviceProperties(&prop, 0));
    require(std::string(prop.name).find("H200") != std::string::npos && prop.major == 9,
            "wrong GPU");
    char pci[32];
    ck(cudaDeviceGetPCIBusId(pci, sizeof(pci), 0));
    std::fprintf(stderr,
                 "GPU=%s PCI=%s blocks=%d lanes=%d rows_per_lane=%d\n",
                 prop.name,
                 pci,
                 blocks,
                 lanes,
                 per_lane);
    pv.reset(new Device<uint32_t>(n));
    mv.reset(new Device<uint16_t>(n));
    dp.reset(new Device<Sum>(blocks * groups));
    dr.reset(new Device<Sum>(groups));
    ck(cudaMemcpy(pv->p, price.get(), 4 * n, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(mv->p, meta.get(), 2 * n, cudaMemcpyHostToDevice));
    dev = {pv->p, mv->p};
    ck(cudaEventCreate(&a));
    ck(cudaEventCreate(&b));
  } else {
    verify_cpu_placement(tiles, tile);
    partial.resize(tiles * groups);
  }
  std::puts("layout,shape,device,cap,pair,mode,ms,arm,sequence,rows,seed,oracle_ok");
  int cap, pair, order[3], seed, sequence = 0;
  const char* names[] = {"wide128", "fixed64", "runtime64"};
  while (schedule >> cap) {
    require(bool(schedule >> pair >> order[0] >> order[1] >> order[2] >> seed),
            "truncated cap schedule");
    require(
        cap == (gpu ? per_lane : tile) && pair == sequence / 3 - 2 &&
            std::is_permutation(order, order + 3, std::array<int, 3>{0, 1, 2}.begin()),
        "bad schedule");
    constexpr auto proof =
        product_bound(product_bound({true, UINT32_MAX}, {true, 100}), {true, 108});
    const auto checked_cap = BlockCap::checked(proof, cap);
    for (int arm = 0; arm < 3; arm++) {
      const auto mode = order[arm];
      Sum out[groups];
      double ms;
      if (gpu) {
        ck(cudaEventRecord(a));
        if (mode == 1)
          gpu_scan<groups, true, true><<<blocks, lanes>>>(dev, n, dp->p);
        else if (mode == 2)
          gpu_scan<groups, true, true, true>
              <<<blocks, lanes>>>(dev, n, dp->p, checked_cap);
        else
          gpu_scan<groups, false, true><<<blocks, lanes>>>(dev, n, dp->p);
        finish<groups><<<groups, lanes>>>(dp->p, blocks, dr->p);
        ck(cudaGetLastError());
        ck(cudaEventRecord(b));
        ck(cudaEventSynchronize(b));
        float f;
        ck(cudaEventElapsedTime(&f, a, b));
        ms = f;
        ck(cudaMemcpy(out, dr->p, sizeof(out), cudaMemcpyDeviceToHost));
      } else {
        auto begin = std::chrono::steady_clock::now();
        if (mode == 1)
          cpu<groups, true, true>(host, n, partial.data(), out);
        else if (mode == 2)
          cpu<groups, true, true, true>(host, n, partial.data(), out, checked_cap);
        else
          cpu<groups, false, true>(host, n, partial.data(), out);
        ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                       begin)
                 .count();
      }
      for (int g = 0; g < groups; g++)
        require(out[g].v == oracle[g] && out[g].occupied == 1 && out[g].seen == 1 &&
                    finalize(out[g], 38) == Status::Value,
                "part00 answer/validity mismatch");
      std::printf("%s,q1_charge_part00,%s,%d,%d,%s,%.8f,%d,%d,%zu,%d,1\n",
                  layout,
                  argv[1],
                  cap,
                  pair,
                  names[mode],
                  ms,
                  arm,
                  sequence++,
                  n,
                  seed);
      std::fflush(stdout);
    }
  }
  require(schedule.eof() && sequence == 3 * 14, "partial schedule");
  if (gpu) {
    ck(cudaEventDestroy(a));
    ck(cudaEventDestroy(b));
  }
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
