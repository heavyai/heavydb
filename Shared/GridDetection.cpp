/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * Copyright 2026 HEAVY.AI, Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "GridDetection.h"

#include "Logger/Logger.h"

#include <rapidjson/document.h>
#include <rapidjson/stringbuffer.h>
#include <rapidjson/writer.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <utility>

namespace shared {
namespace {

constexpr double kPi = 3.14159265358979323846;

struct Point {
  double x;
  double y;
};

double length(Vec2 v) {
  return std::hypot(v.x, v.y);
}

Vec2 sub(Point a, Point b) {
  return {a.x - b.x, a.y - b.y};
}

Vec2 normalizeSign(Vec2 v) {
  if (v.x < 0.0 || (v.x == 0.0 && v.y < 0.0)) {
    return {-v.x, -v.y};
  }
  return v;
}

bool close(Vec2 a, Vec2 b, double tolerance) {
  return std::fabs(a.x - b.x) <= tolerance &&
         std::fabs(a.y - b.y) <= tolerance;
}

struct OffsetCluster {
  Vec2 mean;
  double mean_length{0.0};
  std::size_t support{0};
};

std::vector<std::vector<Vec2>> nearestOffsets(const std::vector<Point>& points,
                                              std::size_t neighbor_count,
                                              std::vector<double>* nearest_lengths) {
  const std::size_t n = points.size();
  std::vector<std::vector<Vec2>> result(n);
  nearest_lengths->assign(n, std::numeric_limits<double>::infinity());
  if (n < 2) {
    return result;
  }

  const std::size_t k = std::min(neighbor_count, n - 1);

  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    if (points[a].x != points[b].x) {
      return points[a].x < points[b].x;
    }
    return points[a].y < points[b].y;
  });

  std::vector<std::size_t> rank(n);
  for (std::size_t i = 0; i < n; ++i) {
    rank[order[i]] = i;
  }

  auto finalize_offsets = [&](std::size_t point_idx,
                              std::priority_queue<std::pair<double, std::size_t>>& heap) {
    auto& offsets = result[point_idx];
    offsets.reserve(heap.size());
    while (!heap.empty()) {
      const auto [dist2, candidate_idx] = heap.top();
      heap.pop();
      offsets.push_back(normalizeSign(sub(points[candidate_idx], points[point_idx])));
      (*nearest_lengths)[point_idx] =
          std::min((*nearest_lengths)[point_idx], std::sqrt(dist2));
    }
    std::reverse(offsets.begin(), offsets.end());
  };

  // The x-sorted sweep below is O(n) only when true neighbors are x-near.
  // Rotated lattices place thousands of points within one cell-width of x,
  // which makes the sweep quadratic (~4min at 47k points). Estimate the
  // nearest-neighbor spacing from a bounded subsample, then answer each
  // query from a uniform spatial hash; points whose k neighbors are not
  // found within the capped ring scan fall back to the sweep for just that
  // point.
  const auto sweep_point = [&](std::size_t point_idx) {
    const std::size_t pos = rank[point_idx];
    std::priority_queue<std::pair<double, std::size_t>> heap;
    auto consider = [&](std::size_t candidate_idx) {
      const Vec2 d = sub(points[candidate_idx], points[point_idx]);
      const double dist2 = d.x * d.x + d.y * d.y;
      if (dist2 == 0.0) {
        return;
      }
      if (heap.size() < k || dist2 < heap.top().first) {
        heap.emplace(dist2, candidate_idx);
        if (heap.size() > k) {
          heap.pop();
        }
      }
    };

    for (std::size_t left = pos; left-- > 0;) {
      const double dx = points[order[left]].x - points[point_idx].x;
      const double dx2 = dx * dx;
      if (heap.size() >= k && dx2 > heap.top().first) {
        break;
      }
      consider(order[left]);
    }
    for (std::size_t right = pos + 1; right < n; ++right) {
      const double dx = points[order[right]].x - points[point_idx].x;
      const double dx2 = dx * dx;
      if (heap.size() >= k && dx2 > heap.top().first) {
        break;
      }
      consider(order[right]);
    }

    finalize_offsets(point_idx, heap);
  };

  double spacing = 0.0;
  {
    const std::size_t sample_n = std::min<std::size_t>(n, 1024);
    std::vector<double> sample_nearest;
    sample_nearest.reserve(sample_n);
    for (std::size_t i = 0; i < sample_n; ++i) {
      double best2 = std::numeric_limits<double>::infinity();
      for (std::size_t j = 0; j < sample_n; ++j) {
        if (j == i) {
          continue;
        }
        const Vec2 d = sub(points[j], points[i]);
        const double dist2 = d.x * d.x + d.y * d.y;
        if (dist2 > 0.0 && dist2 < best2) {
          best2 = dist2;
        }
      }
      if (std::isfinite(best2)) {
        sample_nearest.push_back(std::sqrt(best2));
      }
    }
    if (!sample_nearest.empty()) {
      std::sort(sample_nearest.begin(), sample_nearest.end());
      spacing = sample_nearest[sample_nearest.size() / 2];
    }
  }

  if (spacing > 0.0) {
    const double inv = 1.0 / spacing;
    auto key_of = [](int64_t cx, int64_t cy) {
      return cx * 73856093LL ^ cy * 19349663LL;
    };
    std::map<int64_t, std::vector<std::size_t>> cells;
    for (std::size_t i = 0; i < n; ++i) {
      const int64_t cx = static_cast<int64_t>(std::floor(points[i].x * inv));
      const int64_t cy = static_cast<int64_t>(std::floor(points[i].y * inv));
      cells[key_of(cx, cy)].push_back(i);
    }
    auto cell_of = [&](int64_t cx, int64_t cy)
        -> const std::vector<std::size_t>* {
      const auto it = cells.find(key_of(cx, cy));
      return it == cells.end() ? nullptr : &it->second;
    };
    constexpr int64_t kMaxRing = 64;
    std::size_t fallback_count = 0;
    for (std::size_t point_idx = 0; point_idx < n; ++point_idx) {
      std::priority_queue<std::pair<double, std::size_t>> heap;
      const int64_t cx = static_cast<int64_t>(std::floor(points[point_idx].x * inv));
      const int64_t cy = static_cast<int64_t>(std::floor(points[point_idx].y * inv));
      auto consider = [&](std::size_t candidate_idx) {
        const Vec2 d = sub(points[candidate_idx], points[point_idx]);
        const double dist2 = d.x * d.x + d.y * d.y;
        if (dist2 == 0.0) {
          return;
        }
        if (heap.size() < k || dist2 < heap.top().first) {
          heap.emplace(dist2, candidate_idx);
          if (heap.size() > k) {
            heap.pop();
          }
        }
      };
      // Ring r contains cells whose Chebyshev distance from (cx,cy) is r;
      // any point in it is at least (r-1)*spacing away.
      for (int64_t r = 0; r <= kMaxRing; ++r) {
        for (int64_t dx = -r; dx <= r; ++dx) {
          for (int64_t dy = -r; dy <= r; ++dy) {
            if (std::max(std::abs(dx), std::abs(dy)) != r) {
              continue;
            }
            if (const auto* cell = cell_of(cx + dx, cy + dy)) {
              for (const std::size_t cand : *cell) {
                consider(cand);
              }
            }
          }
        }
        if (heap.size() >= k &&
            heap.top().first < ((r + 1) * spacing) * ((r + 1) * spacing)) {
          break;
        }
      }
      if (heap.size() < k) {
        // The hash could not complete this point within the ring cap (masked
        // hole or a bad spacing estimate); fall back to the exact sweep for
        // just this point rather than discarding all hashed results.
        ++fallback_count;
        if (fallback_count > n / 16 && point_idx > 1024) {
          // Too many misses: the spacing estimate is wrong for this data.
          // Sweep every remaining point instead of paying the ring-scan cost.
          for (std::size_t rest = point_idx + 1; rest < n; ++rest) {
            sweep_point(rest);
          }
          VLOG(1) << "nearestOffsets: n=" << n << " spacing=" << spacing
                  << " early_sweep at " << point_idx << " (fallback=" << fallback_count
                  << ")";
          return result;
        }
        sweep_point(point_idx);
      } else {
        finalize_offsets(point_idx, heap);
      }
    }
    VLOG(1) << "nearestOffsets: n=" << n << " spacing=" << spacing
            << " hash_fallback=" << fallback_count;
    return result;
  }

  for (std::size_t point_idx = 0; point_idx < n; ++point_idx) {
    sweep_point(point_idx);
  }
  return result;
}

std::vector<OffsetCluster> clusterOffsets(const std::vector<std::vector<Vec2>>& offsets,
                                          double relative_tolerance) {
  std::vector<Vec2> flat;
  std::size_t count = 0;
  for (const auto& point_offsets : offsets) {
    count += point_offsets.size();
  }
  flat.reserve(count);
  for (const auto& point_offsets : offsets) {
    flat.insert(flat.end(), point_offsets.begin(), point_offsets.end());
  }
  // Direction-major ordering: offsets with equal nominal length but different
  // direction interleave under a length-first sort once coordinates carry any
  // sub-ulp noise, so a single-pass consecutive-merge fragments one logical
  // cluster into thousands of micro-clusters. Angle-first keeps every
  // direction's vectors contiguous; noise lands inside the merge tolerance.
  std::sort(flat.begin(), flat.end(), [](Vec2 a, Vec2 b) {
    const double aa = std::atan2(a.y, a.x);
    const double ab = std::atan2(b.y, b.x);
    if (aa != ab) {
      return aa < ab;
    }
    const double al = length(a);
    const double bl = length(b);
    if (al != bl) {
      return al < bl;
    }
    if (a.x != b.x) {
      return a.x < b.x;
    }
    return a.y < b.y;
  });

  std::vector<OffsetCluster> clusters;
  for (const Vec2 v : flat) {
    const double vlen = length(v);
    const double tolerance = std::max(1e-10, relative_tolerance * vlen);
    if (clusters.empty() || !close(v, clusters.back().mean, tolerance)) {
      clusters.push_back({v, vlen, 1});
    } else {
      auto& cluster = clusters.back();
      const double next_support = static_cast<double>(cluster.support + 1);
      cluster.mean.x = (cluster.mean.x * cluster.support + v.x) / next_support;
      cluster.mean.y = (cluster.mean.y * cluster.support + v.y) / next_support;
      cluster.mean_length = (cluster.mean_length * cluster.support + vlen) / next_support;
      ++cluster.support;
    }
  }
  return clusters;
}

bool basisMatch(Vec2 offset, Vec2 basis, double tolerance) {
  return close(offset, basis, tolerance);
}

double latticeScore(const std::vector<std::vector<Vec2>>& offsets,
                    Vec2 b1,
                    Vec2 b2,
                    double tolerance) {
  std::size_t matches = 0;
  for (const auto& point_offsets : offsets) {
    const bool found = std::any_of(point_offsets.begin(), point_offsets.end(), [&](Vec2 v) {
      return basisMatch(v, b1, tolerance) || basisMatch(v, b2, tolerance);
    });
    matches += found ? 1 : 0;
  }
  return offsets.empty() ? 0.0 : static_cast<double>(matches) / offsets.size();
}

double latticeCoverage(const std::vector<Point>& points,
                       Vec2 b1,
                       Vec2 b2,
                       double tolerance) {
  const double det = b1.x * b2.y - b1.y * b2.x;
  if (points.empty() || std::fabs(det) <= std::numeric_limits<double>::epsilon()) {
    return 0.0;
  }
  const Point origin = points.front();
  std::int64_t min_i = std::numeric_limits<std::int64_t>::max();
  std::int64_t max_i = std::numeric_limits<std::int64_t>::min();
  std::int64_t min_j = std::numeric_limits<std::int64_t>::max();
  std::int64_t max_j = std::numeric_limits<std::int64_t>::min();
  std::size_t matched = 0;
  for (const Point p : points) {
    const double px = p.x - origin.x;
    const double py = p.y - origin.y;
    const double ui = (px * b2.y - py * b2.x) / det;
    const double vj = (b1.x * py - b1.y * px) / det;
    const std::int64_t i = static_cast<std::int64_t>(std::llround(ui));
    const std::int64_t j = static_cast<std::int64_t>(std::llround(vj));
    const double residual_x = px - (i * b1.x + j * b2.x);
    const double residual_y = py - (i * b1.y + j * b2.y);
    if (std::fabs(residual_x) <= tolerance && std::fabs(residual_y) <= tolerance) {
      ++matched;
      min_i = std::min(min_i, i);
      max_i = std::max(max_i, i);
      min_j = std::min(min_j, j);
      max_j = std::max(max_j, j);
    }
  }
  if (!matched) {
    return 0.0;
  }
  const double expected = static_cast<double>(max_i - min_i + 1) *
                          static_cast<double>(max_j - min_j + 1);
  return std::min(1.0, static_cast<double>(matched) / expected);
}

bool isAligned(Vec2 b1, Vec2 b2) {
  const double l1 = length(b1);
  const double l2 = length(b2);
  if (l1 == 0.0 || l2 == 0.0) {
    return false;
  }
  const double axis_tol = 0.0005;
  return (std::fabs(b1.y) <= axis_tol * l1 && std::fabs(b2.x) <= axis_tol * l2) ||
         (std::fabs(b1.x) <= axis_tol * l1 && std::fabs(b2.y) <= axis_tol * l2);
}

std::vector<Point> uniqueAndSample(const std::vector<double>& xs,
                                 const std::vector<double>& ys,
                                 std::size_t max_sample,
                                 std::size_t* unique_count) {
  std::map<std::pair<double, double>, std::size_t> counts;
  for (std::size_t i = 0; i < xs.size(); ++i) {
    ++counts[{xs[i], ys[i]}];
  }
  *unique_count = counts.size();
  std::vector<Point> all;
  all.reserve(counts.size());
  for (const auto& [xy, count] : counts) {
    all.push_back({xy.first, xy.second});
  }
  if (all.size() <= max_sample) {
    return all;
  }
  std::vector<Point> points;
  points.reserve(max_sample);
  const double stride = static_cast<double>(all.size()) / max_sample;
  for (std::size_t i = 0; i < max_sample; ++i) {
    points.push_back(all[std::min(all.size() - 1, static_cast<std::size_t>(i * stride))]);
  }
  return points;
}

}  // namespace

GridDescriptor detectGrid(const std::vector<double>& xs,
                          const std::vector<double>& ys,
                          const GridDetectionOptions& options) {
  GridDescriptor descriptor;
  descriptor.total_rows = std::min(xs.size(), ys.size());
  if (descriptor.total_rows == 0) {
    return descriptor;
  }

  std::size_t unique_count = 0;
  std::vector<Point> points =
      uniqueAndSample(xs, ys, options.max_sample, &unique_count);
  descriptor.unique_positions = unique_count;
  descriptor.sample_size = points.size();
  descriptor.stacking_factor =
      unique_count ? static_cast<double>(descriptor.total_rows) / unique_count : 1.0;

  std::vector<double> nearest_lengths;
  const auto offsets = nearestOffsets(points, options.neighbor_count, &nearest_lengths);
  std::vector<double> finite_lengths;
  for (double value : nearest_lengths) {
    if (std::isfinite(value)) {
      finite_lengths.push_back(value);
    }
  }
  if (finite_lengths.size() < 2) {
    return descriptor;
  }
  std::sort(finite_lengths.begin(), finite_lengths.end());
  descriptor.spacing_min = finite_lengths[finite_lengths.size() / 4];
  descriptor.spacing_max = finite_lengths[(finite_lengths.size() * 3) / 4];

  const auto clusters = clusterOffsets(offsets, options.lattice_tolerance);
  const std::size_t min_support = std::max<std::size_t>(3, points.size() / 200);
  std::vector<OffsetCluster> candidates;
  for (const auto& cluster : clusters) {
    if (cluster.support >= min_support && cluster.mean_length > 0.0) {
      candidates.push_back(cluster);
    }
  }
  if (candidates.size() < 2) {
    return descriptor;
  }
  std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
    if (a.mean_length != b.mean_length) {
      return a.mean_length < b.mean_length;
    }
    return a.support > b.support;
  });

  const Vec2 b1 = candidates.front().mean;
  Vec2 b2;
  bool found_b2 = false;
  for (const auto& candidate : candidates) {
    const double cross =
        std::fabs(b1.x * candidate.mean.y - b1.y * candidate.mean.x);
    if (cross > 0.15 * length(b1) * length(candidate.mean)) {
      b2 = candidate.mean;
      found_b2 = true;
      break;
    }
  }
  if (!found_b2) {
    return descriptor;
  }

  descriptor.basis_b1 = b1;
  descriptor.basis_b2 = b2;
  descriptor.spacing_min = std::min(length(b1), length(b2));
  descriptor.spacing_max = std::max(length(b1), length(b2));
  descriptor.orientation_deg = std::atan2(b1.y, b1.x) * 180.0 / kPi;
  const double tolerance =
      std::max(1e-10, options.lattice_tolerance * descriptor.spacing_min);
  descriptor.lattice_score = latticeScore(offsets, b1, b2, tolerance);
  descriptor.coverage = latticeCoverage(points, b1, b2, tolerance);

  if (descriptor.lattice_score >= options.lattice_threshold &&
      descriptor.coverage >= options.lattice_threshold) {
    descriptor.shape =
        isAligned(b1, b2) ? GridShape::lattice_aligned : GridShape::lattice_oriented;
  } else if (descriptor.lattice_score >= options.degraded_threshold &&
             descriptor.coverage > 0.0) {
    descriptor.shape = GridShape::degraded_lattice;
  } else {
    descriptor.shape = GridShape::point_cloud;
  }
  return descriptor;
}

const char* toString(GridShape shape) {
  switch (shape) {
    case GridShape::lattice_aligned:
      return "lattice_aligned";
    case GridShape::lattice_oriented:
      return "lattice_oriented";
    case GridShape::degraded_lattice:
      return "degraded_lattice";
    case GridShape::point_cloud:
      return "point_cloud";
  }
  return "unknown";
}

namespace {

GridShape gridShapeFromString(const std::string& shape) {
  if (shape == "lattice_aligned") {
    return GridShape::lattice_aligned;
  }
  if (shape == "lattice_oriented") {
    return GridShape::lattice_oriented;
  }
  if (shape == "degraded_lattice") {
    return GridShape::degraded_lattice;
  }
  return GridShape::point_cloud;
}

void addStringMember(rapidjson::Value& object,
                     const char* name,
                     const std::string& value,
                     rapidjson::Document::AllocatorType& allocator) {
  rapidjson::Value v;
  v.SetString(value.c_str(), static_cast<rapidjson::SizeType>(value.size()), allocator);
  object.AddMember(rapidjson::StringRef(name), v, allocator);
}

void addVec2Member(rapidjson::Value& object,
                   const char* name,
                   Vec2 value,
                   rapidjson::Document::AllocatorType& allocator) {
  rapidjson::Value arr(rapidjson::kArrayType);
  arr.PushBack(value.x, allocator).PushBack(value.y, allocator);
  object.AddMember(rapidjson::StringRef(name), arr, allocator);
}

rapidjson::Value serializeDescriptor(const GridDescriptor& descriptor,
                                     rapidjson::Document::AllocatorType& allocator) {
  rapidjson::Value grid(rapidjson::kObjectType);
  grid.AddMember("version", descriptor.version, allocator);
  addStringMember(grid, "shape", toString(descriptor.shape), allocator);
  addVec2Member(grid, "basis_b1", descriptor.basis_b1, allocator);
  addVec2Member(grid, "basis_b2", descriptor.basis_b2, allocator);
  grid.AddMember("orientation_deg", descriptor.orientation_deg, allocator);
  grid.AddMember("spacing_min", descriptor.spacing_min, allocator);
  grid.AddMember("spacing_max", descriptor.spacing_max, allocator);
  grid.AddMember("coverage", descriptor.coverage, allocator);
  grid.AddMember("lattice_score", descriptor.lattice_score, allocator);
  grid.AddMember("stacking_factor", descriptor.stacking_factor, allocator);
  grid.AddMember("total_rows",
                 static_cast<uint64_t>(descriptor.total_rows),
                 allocator);
  grid.AddMember("unique_positions",
                 static_cast<uint64_t>(descriptor.unique_positions),
                 allocator);
  grid.AddMember("sample_size",
                 static_cast<uint64_t>(descriptor.sample_size),
                 allocator);
  if (!descriptor.x_column.empty()) {
    addStringMember(grid, "x_column", descriptor.x_column, allocator);
  }
  if (!descriptor.y_column.empty()) {
    addStringMember(grid, "y_column", descriptor.y_column, allocator);
  }
  if (!descriptor.time_column.empty()) {
    addStringMember(grid, "time_column", descriptor.time_column, allocator);
  }
  grid.AddMember("table_epoch", descriptor.table_epoch, allocator);
  grid.AddMember("detected_at", descriptor.detected_at_epoch_s, allocator);
  return grid;
}

bool isGridMetainfoEntry(const rapidjson::Value& entry) {
  return entry.IsObject() && entry.HasMember("type") && entry["type"].IsString() &&
         std::strcmp(entry["type"].GetString(), kGridMetainfoEntryType) == 0;
}

bool readVec2(const rapidjson::Value& object, const char* name, Vec2& out) {
  if (!object.HasMember(name) || !object[name].IsArray() ||
      object[name].Size() != 2 || !object[name][0].IsNumber() ||
      !object[name][1].IsNumber()) {
    return false;
  }
  out = {object[name][0].GetDouble(), object[name][1].GetDouble()};
  return true;
}

double readNumber(const rapidjson::Value& object, const char* name) {
  return object.HasMember(name) && object[name].IsNumber() ? object[name].GetDouble()
                                                           : 0.0;
}

std::size_t readSize(const rapidjson::Value& object, const char* name) {
  return object.HasMember(name) && object[name].IsUint64()
             ? static_cast<std::size_t>(object[name].GetUint64())
             : 0;
}

std::string readString(const rapidjson::Value& object, const char* name) {
  return object.HasMember(name) && object[name].IsString() ? object[name].GetString()
                                                           : "";
}

}  // namespace

std::string upsertGridMetainfoEntry(const std::string& key_metainfo,
                                    const GridDescriptor& descriptor) {
  rapidjson::Document document;
  document.SetArray();
  if (!key_metainfo.empty()) {
    rapidjson::Document existing;
    existing.Parse(key_metainfo.c_str());
    if (!existing.HasParseError() && existing.IsArray()) {
      for (auto& entry : existing.GetArray()) {
        if (!isGridMetainfoEntry(entry)) {
          document.PushBack(entry, document.GetAllocator());
        }
      }
    }
  }
  rapidjson::Value entry(rapidjson::kObjectType);
  entry.AddMember("type",
                  rapidjson::StringRef(kGridMetainfoEntryType),
                  document.GetAllocator());
  entry.AddMember(
      "grid", serializeDescriptor(descriptor, document.GetAllocator()), document.GetAllocator());
  document.PushBack(entry, document.GetAllocator());

  rapidjson::StringBuffer buffer;
  rapidjson::Writer<rapidjson::StringBuffer> writer(buffer);
  document.Accept(writer);
  return buffer.GetString();
}

std::optional<GridDescriptor> parseGridMetainfoEntry(const std::string& key_metainfo) {
  rapidjson::Document document;
  document.Parse(key_metainfo.c_str());
  if (document.HasParseError() || !document.IsArray()) {
    return std::nullopt;
  }
  for (const auto& entry : document.GetArray()) {
    if (!isGridMetainfoEntry(entry) || !entry.HasMember("grid") ||
        !entry["grid"].IsObject()) {
      continue;
    }
    const auto& grid = entry["grid"];
    GridDescriptor descriptor;
    descriptor.shape = gridShapeFromString(readString(grid, "shape"));
    descriptor.version =
        grid.HasMember("version") && grid["version"].IsUint() ? grid["version"].GetUint() : 0;
    if (!readVec2(grid, "basis_b1", descriptor.basis_b1) ||
        !readVec2(grid, "basis_b2", descriptor.basis_b2)) {
      return std::nullopt;
    }
    descriptor.orientation_deg = readNumber(grid, "orientation_deg");
    descriptor.spacing_min = readNumber(grid, "spacing_min");
    descriptor.spacing_max = readNumber(grid, "spacing_max");
    descriptor.coverage = readNumber(grid, "coverage");
    descriptor.lattice_score = readNumber(grid, "lattice_score");
    descriptor.stacking_factor = readNumber(grid, "stacking_factor");
    descriptor.total_rows = readSize(grid, "total_rows");
    descriptor.unique_positions = readSize(grid, "unique_positions");
    descriptor.sample_size = readSize(grid, "sample_size");
    descriptor.x_column = readString(grid, "x_column");
    descriptor.y_column = readString(grid, "y_column");
    descriptor.time_column = readString(grid, "time_column");
    descriptor.table_epoch = grid.HasMember("table_epoch") && grid["table_epoch"].IsInt()
                                 ? grid["table_epoch"].GetInt()
                                 : -1;
    descriptor.detected_at_epoch_s =
        grid.HasMember("detected_at") && grid["detected_at"].IsInt64()
            ? grid["detected_at"].GetInt64()
            : 0;
    return descriptor;
  }
  return std::nullopt;
}

}  // namespace shared
