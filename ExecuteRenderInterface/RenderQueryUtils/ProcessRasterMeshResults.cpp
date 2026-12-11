/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "ExecuteRenderInterface/RenderQueryUtils/ProcessRasterMeshResults.h"

#include "CudaMgr/CudaMgr.h"
#include "ExecuteRenderInterface/RenderQueryUtils/Metadata/RasterMeshMetadata.h"
#include "ExecuteRenderInterface/RenderQueryUtils/ProcessResultsUtils.h"
#include "GfxDriver/RenderLogger.h"
#include "QueryEngine/Descriptors/RelAlgExecutionDescriptor.h"
#include "QueryRenderer/Cache/RasterMeshMgr.h"
#include "QueryRenderer/Data/Utils.h"
#include "QueryRenderer/Interop/InteropBufferHandle.h"
#include "QueryRenderer/PerGpuData.h"
#include "QueryRenderer/QueryRenderManager.h"

#include <algorithm>

namespace QueryRenderer {

// raster mesh (expects uniform grid of points)
uint64_t process_raster_mesh_non_in_situ(QueryRenderManager& render_manager,
                                         const ExecutionResult& results,
                                         const RasterMeshMetadata& raster_mesh_metadata,
                                         const JSONLocation& data_loc,
                                         RenderInfo& render_info) {
  RENDER_LOG_SCOPE();
  const int gpu_idx = render_manager.getLeastSubscribedGpuId();
  VLOG(1) << "Selected gpu " << gpu_idx << " for non-insitu raster mesh render";

  const auto name_loc = data_loc.getMember(JSONSchema_v1::Data::kNameProp);
  CHECK(name_loc.isString());

  auto const& rows = results.getRows();
  auto const entry_count = rows->entryCount();
  auto const row_count = rows->rowCount(entry_count > kMinRowCountWorthMultiThreading);
  const bool force_singlethreaded = entry_count > row_count;

  auto const raster_width = raster_mesh_metadata.width;
  auto const raster_height = raster_mesh_metadata.height;

  if (row_count > 0u) {
    if (raster_mesh_metadata.flat) {
      // flat cells tolerate clipped/filtered subsets; only an over-bound
      // against declared dims is an error
      if (raster_width > 0 && raster_height > 0) {
        CHECK_LE(row_count, static_cast<uint64_t>(raster_width) * raster_height)
            << row_count << " rows exceeds declared " << raster_width << "x"
            << raster_height;
      }
    } else {
      CHECK_EQ(static_cast<uint64_t>(raster_width) * raster_height, row_count)
          << raster_width << "x" << raster_height << " != " << row_count;
    }
  }

  const auto& result_targets = results.getTargetsMeta();
  const auto rowid_status = get_rowid_status(result_targets, render_info);

  std::vector<unsigned int> target_column_indices(result_targets.size());
  std::iota(target_column_indices.begin(), target_column_indices.end(), 0);
  auto data_query_result = get_render_data_template(
      result_targets,
      render_info.targets,
      target_column_indices,
      {},  // target columns to ignore
      {{raster_mesh_metadata.x_coord_name, "x"},
       {raster_mesh_metadata.y_coord_name, "y"}},  // extra target aliases
      QueryDataLayout::LayoutType::kVertexInterleaved,
      row_count,
      rowid_status,
      true,   // uses a result set
      true);  // allocate local row data buffer

  if (row_count > 0) {
    std::function<void(std::vector<TargetValue>&&, const size_t, const size_t)> do_work;
    if (force_singlethreaded) {
      do_work = [&](std::vector<TargetValue>&& crt_row,
                    const size_t row_idx,
                    const size_t resultrow_entry_idx) {
        set_non_in_situ_render_data_entry(data_query_result,
                                          crt_row,
                                          result_targets,
                                          row_idx,
                                          resultrow_entry_idx,
                                          rowid_status,
                                          data_query_result.align_bytes);
      };
    } else {
      do_work = [&](std::vector<TargetValue>&& crt_row,
                    const size_t row_idx,
                    const size_t resultrow_entry_idx) {
        // we know that resultrow_entry_idx is the row index of the result set
        set_non_in_situ_render_data_entry(data_query_result,
                                          crt_row,
                                          result_targets,
                                          resultrow_entry_idx,
                                          resultrow_entry_idx,
                                          rowid_status,
                                          data_query_result.align_bytes);
      };
    }

    executor_process_result_rows(*rows, do_work, force_singlethreaded);

    // Since we know that the input raster result set is in row-major order,
    // and we know the dimensions, the indices for triangulating the mesh will be in a
    // very predictable form and can be generated on its own.

    // TODO(croot): multithread this, and/or, generate it in parallel while building the
    // vbo above
    if (raster_mesh_metadata.flat) {
      // Flat per-cell mode: each result row is one raster CELL. Expand the
      // interleaved VBO to 4 corner vertices per row (every corner copies the
      // row's full attribute record, so the lerp produces a solid per-cell
      // color = sharp value boundaries for discrete/classified grids) and
      // index each cell as its own 2-triangle quad. Cell edges are the
      // midpoints between neighboring cell centers, so mildly non-uniform
      // spacing still tiles cleanly; boundary cells extend a half-step.
      const auto* buffer_layout =
          data_query_result.render_data_layout->getBufferLayout().get();
      const auto x_type = buffer_layout->getAttributeType("x");
      const auto y_type = buffer_layout->getAttributeType("y");
      RUNTIME_EX_ASSERT(x_type == gfx::BufferAttrType::kDouble ||
                            x_type == gfx::BufferAttrType::kFloat,
                        "flat raster_mesh2d requires numeric x coordinates");
      RUNTIME_EX_ASSERT(y_type == gfx::BufferAttrType::kDouble ||
                            y_type == gfx::BufferAttrType::kFloat,
                        "flat raster_mesh2d requires numeric y coordinates");
      const size_t stride = data_query_result.align_bytes;
      const size_t x_off = buffer_layout->getAttributeByteOffset("x");
      const size_t y_off = buffer_layout->getAttributeByteOffset("y");
      const char* src = data_query_result.data.data();

      const auto get_coord = [](const char* rec,
                                const size_t off,
                                const gfx::BufferAttrType type) -> double {
        return type == gfx::BufferAttrType::kDouble
                   ? *reinterpret_cast<const double*>(rec + off)
                   : static_cast<double>(*reinterpret_cast<const float*>(rec + off));
      };
      const auto set_coord = [](char* rec,
                                const size_t off,
                                const gfx::BufferAttrType type,
                                const double v) {
        if (type == gfx::BufferAttrType::kDouble) {
          *reinterpret_cast<double*>(rec + off) = v;
        } else {
          *reinterpret_cast<float*>(rec + off) = static_cast<float>(v);
        }
      };
      const auto x_at = [&](const uint64_t i) {
        return get_coord(src + i * stride, x_off, x_type);
      };
      const auto y_at = [&](const uint64_t i) {
        return get_coord(src + i * stride, y_off, y_type);
      };

      // Cell edges derive from the coordinate lattice — the sorted unique
      // x/y values actually present — so complete grids, bbox-clipped
      // subsets and irregular coordinate storage are all handled: edges sit
      // at midpoints to adjacent lattice coords, clamped to half the median
      // pitch so cells abutting filtered-out/clipped gaps stay half-sized
      // instead of stretching across the hole.
      std::vector<double> lattice_x(row_count), lattice_y(row_count);
      for (uint64_t i = 0; i < row_count; ++i) {
        lattice_x[i] = x_at(i);
        lattice_y[i] = y_at(i);
      }
      auto uniquify = [](std::vector<double>& v) {
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
      };
      uniquify(lattice_x);
      uniquify(lattice_y);

      auto median_delta = [](const std::vector<double>& v) -> double {
        if (v.size() < 2) {
          return 0.0;
        }
        std::vector<double> deltas(v.size() - 1);
        for (size_t k = 0; k + 1 < v.size(); ++k) {
          deltas[k] = v[k + 1] - v[k];
        }
        auto mid = deltas.begin() + deltas.size() / 2;
        std::nth_element(deltas.begin(), mid, deltas.end());
        return *mid;
      };
      const double x_half = median_delta(lattice_x) * 0.5;
      const double y_half = median_delta(lattice_y) * 0.5;

      std::vector<char> cell_vbo(static_cast<size_t>(row_count) * 4 * stride);
      std::vector<uint32_t> indices(static_cast<size_t>(row_count) * 6);

      uint32_t index_buffer_idx = 0;
      for (uint64_t i = 0; i < row_count; ++i) {
        const char* rec = src + i * stride;
        const double cx = x_at(i);
        const double cy = y_at(i);

        // cell edges = midpoints to adjacent lattice coords (clamped to
        // half-pitch); lattice-edge cells extrapolate a half-step
        const auto xit = std::lower_bound(lattice_x.begin(), lattice_x.end(), cx);
        const double xl = std::max(
            xit != lattice_x.begin() ? 0.5 * (*(xit - 1) + cx) : cx - x_half,
            cx - x_half);
        const double xr = std::min(
            xit + 1 != lattice_x.end() ? 0.5 * (cx + *(xit + 1)) : cx + x_half,
            cx + x_half);
        const auto yit = std::lower_bound(lattice_y.begin(), lattice_y.end(), cy);
        const double yb = std::max(
            yit != lattice_y.begin() ? 0.5 * (*(yit - 1) + cy) : cy - y_half,
            cy - y_half);
        const double yt = std::min(
            yit + 1 != lattice_y.end() ? 0.5 * (cy + *(yit + 1)) : cy + y_half,
            cy + y_half);

        const double corners[4][2] = {{xl, yb}, {xr, yb}, {xl, yt}, {xr, yt}};
        char* dst = cell_vbo.data() + i * 4 * stride;
        for (int c = 0; c < 4; ++c) {
          std::memcpy(dst + c * stride, rec, stride);
          set_coord(dst + c * stride, x_off, x_type, corners[c][0]);
          set_coord(dst + c * stride, y_off, y_type, corners[c][1]);
        }
        const uint32_t v = static_cast<uint32_t>(i * 4);
        indices[index_buffer_idx++] = v;
        indices[index_buffer_idx++] = v + 1;
        indices[index_buffer_idx++] = v + 2;
        indices[index_buffer_idx++] = v + 2;
        indices[index_buffer_idx++] = v + 1;
        indices[index_buffer_idx++] = v + 3;
      }

      auto& raster_mesh_mgr = render_manager.getRasterMeshMgr();
      auto buffer_ptrs = raster_mesh_mgr.createRasterMeshBuffers(
          name_loc.getString(),
          gpu_idx,
          {cell_vbo.size(), indices.size() * sizeof(uint32_t)});

      auto buffer_memory_descriptors =
          raster_mesh_mgr.getBufferDescriptors(buffer_ptrs, gpu_idx);

#ifdef HAVE_CUDA
      auto const* cuda_mgr = render_manager.getCudaMgr();
      cuda_mgr->setContext(gpu_idx);
      cuMemcpyHtoD(
          reinterpret_cast<CUdeviceptr>(buffer_memory_descriptors.vbo_descriptor.handle),
          cell_vbo.data(),
          buffer_memory_descriptors.vbo_descriptor.num_bytes);

      cuMemcpyHtoD(
          reinterpret_cast<CUdeviceptr>(buffer_memory_descriptors.ibo_descriptor.handle),
          indices.data(),
          buffer_memory_descriptors.ibo_descriptor.num_bytes);
#else   // !HAVE_CUDA
      std::memcpy(buffer_memory_descriptors.vbo_descriptor.handle,
                  cell_vbo.data(),
                  buffer_memory_descriptors.vbo_descriptor.num_bytes);

      std::memcpy(buffer_memory_descriptors.ibo_descriptor.handle,
                  indices.data(),
                  buffer_memory_descriptors.ibo_descriptor.num_bytes);
#endif  // HAVE_CUDA

      buffer_ptrs.vbo->setQueryDataLayout(data_query_result.render_data_layout,
                                          cell_vbo.size());
    } else {
      auto const num_triangles = (raster_width - 1) * (raster_height - 1) * 2;
      std::vector<uint32_t> indices(num_triangles * 3);

      uint32_t index_buffer_idx = 0;
      for (uint32_t y = 0; y < raster_height - 1; ++y) {
        auto const y_offset = y * raster_width;
        for (uint32_t x = 0; x < raster_width - 1; ++x) {
          auto const lower_left_idx = y_offset + x;
          auto const lower_right_idx = lower_left_idx + 1;
          auto const upper_left_idx = lower_left_idx + raster_width;
          auto const upper_right_idx = upper_left_idx + 1;
          indices[index_buffer_idx++] = lower_left_idx;
          indices[index_buffer_idx++] = lower_right_idx;
          indices[index_buffer_idx++] = upper_left_idx;
          indices[index_buffer_idx++] = upper_left_idx;
          indices[index_buffer_idx++] = lower_right_idx;
          indices[index_buffer_idx++] = upper_right_idx;
        }
      }

    // create the in-situ buffers
    auto& raster_mesh_mgr = render_manager.getRasterMeshMgr();
    auto buffer_ptrs = raster_mesh_mgr.createRasterMeshBuffers(
        name_loc.getString(),
        gpu_idx,
        {data_query_result.data.size(), indices.size() * sizeof(uint32_t)});

    auto buffer_memory_descriptors =
        raster_mesh_mgr.getBufferDescriptors(buffer_ptrs, gpu_idx);

#ifdef HAVE_CUDA
    auto const* cuda_mgr = render_manager.getCudaMgr();
    cuda_mgr->setContext(gpu_idx);
    cuMemcpyHtoD(
        reinterpret_cast<CUdeviceptr>(buffer_memory_descriptors.vbo_descriptor.handle),
        data_query_result.data.data(),
        buffer_memory_descriptors.vbo_descriptor.num_bytes);

    cuMemcpyHtoD(
        reinterpret_cast<CUdeviceptr>(buffer_memory_descriptors.ibo_descriptor.handle),
        indices.data(),
        buffer_memory_descriptors.ibo_descriptor.num_bytes);
#else   // !HAVE_CUDA
    std::memcpy(buffer_memory_descriptors.vbo_descriptor.handle,
                data_query_result.data.data(),
                buffer_memory_descriptors.vbo_descriptor.num_bytes);

    std::memcpy(buffer_memory_descriptors.ibo_descriptor.handle,
                indices.data(),
                buffer_memory_descriptors.ibo_descriptor.num_bytes);
#endif  // HAVE_CUDA

      buffer_ptrs.vbo->setQueryDataLayout(data_query_result.render_data_layout,
                                          data_query_result.data.size());
    }
  }

  render_info.setQueryVboLayout(data_query_result.render_data_layout);

  return row_count;
}

}  // namespace QueryRenderer
