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

#include "CuGeoDistanceTableFunctions.hpp"

#ifndef __CUDACC__

#include <cstdlib>
#include <mutex>

// Host-side allocator type for the executor cursor seam
// (pack_geoarrow_column) — needed in CPU-only builds too.
#include "QueryEngine/Descriptors/RowSetMemoryOwner.h"

#ifdef HAVE_CUDA
#include <dlfcn.h>

#include <cuda.h>

#include "QueryEngine/TableFunctions/SystemFunctions/include/cugeo/geometry/cuda/cuda_interop.h"
#endif

namespace cugeo_tf_detail {

#ifndef HAVE_CUDA

int32_t measure_distance_pairs(const WkbColumn&,
                               const WkbColumn&,
                               bool,
                               double,
                               std::vector<double>&,
                               std::vector<uint8_t>&,
                               std::vector<uint8_t>&,
                               std::string& error) {
  error = "the cuGeo geometry bridge requires a CUDA-enabled HeavyDB build";
  return 1;
}

int32_t evaluate_region_pairs(const WkbColumn&,
                              const WkbColumn&,
                              uint32_t,
                              std::vector<uint8_t>&,
                              std::vector<uint8_t>&,
                              std::string& error) {
  error = "the cuGeo geometry bridge requires a CUDA-enabled HeavyDB build";
  return 1;
}

int32_t measure_distance_pairs(const GeoArrowColumn&,
                               const GeoArrowColumn&,
                               bool,
                               double,
                               std::vector<double>&,
                               std::vector<uint8_t>&,
                               std::vector<uint8_t>&,
                               std::string& error) {
  error = "the cuGeo geometry bridge requires a CUDA-enabled HeavyDB build";
  return 1;
}

int32_t evaluate_region_pairs(const GeoArrowColumn&,
                              const GeoArrowColumn&,
                              uint32_t,
                              std::vector<uint8_t>&,
                              std::vector<uint8_t>&,
                              std::string& error) {
  error = "the cuGeo geometry bridge requires a CUDA-enabled HeavyDB build";
  return 1;
}

int32_t evaluate_relate_booleans(const WkbColumn&,
                                 const WkbColumn&,
                                 const std::array<uint8_t, 9>&,
                                 std::vector<uint8_t>&,
                                 std::vector<uint8_t>&,
                                 std::string& error) {
  error = "the cuGeo geometry bridge requires a CUDA-enabled HeavyDB build";
  return 1;
}

int32_t evaluate_relate_cells(const WkbColumn&,
                              const WkbColumn&,
                              std::vector<uint8_t>&,
                              std::vector<uint8_t>&,
                              std::string& error) {
  error = "the cuGeo geometry bridge requires a CUDA-enabled HeavyDB build";
  return 1;
}

int32_t evaluate_relate_booleans(const GeoArrowColumn&,
                                 const GeoArrowColumn&,
                                 const std::array<uint8_t, 9>&,
                                 std::vector<uint8_t>&,
                                 std::vector<uint8_t>&,
                                 std::string& error) {
  error = "the cuGeo geometry bridge requires a CUDA-enabled HeavyDB build";
  return 1;
}

int32_t evaluate_relate_cells(const GeoArrowColumn&,
                              const GeoArrowColumn&,
                              std::vector<uint8_t>&,
                              std::vector<uint8_t>&,
                              std::string& error) {
  error = "the cuGeo geometry bridge requires a CUDA-enabled HeavyDB build";
  return 1;
}

template <typename ColumnT>
bool run_overlay(const ColumnT&,
                 const ColumnT&,
                 uint32_t,
                 std::vector<std::vector<std::vector<std::vector<double>>>>&,
                 std::vector<uint8_t>&,
                 std::vector<uint8_t>&,
                 std::string& error) {
  error = "the cuGeo geometry bridge requires a CUDA-enabled HeavyDB build";
  return false;
}

template <typename ColumnT>
bool run_derive(const ColumnT&,
                const uint32_t,
                const double,
                const uint32_t,
                std::vector<std::vector<std::vector<std::vector<double>>>>&,
                std::vector<uint8_t>&,
                std::string& error) {
  error = "the cuGeo geometry bridge requires a CUDA-enabled HeavyDB build";
  return false;
}

template <typename ColumnT>
bool run_derive_points(const ColumnT&,
                       const uint32_t,
                       const uint32_t,
                       std::vector<double>&,
                       std::vector<double>&,
                       std::vector<uint8_t>&,
                       std::string& error) {
  error = "the cuGeo geometry bridge requires a CUDA-enabled HeavyDB build";
  return false;
}

template <typename ColumnT>
bool run_derive_lines(const ColumnT&,
                      const uint32_t,
                      const uint32_t,
                      std::vector<std::vector<std::vector<double>>>&,
                      std::vector<uint8_t>&,
                      std::string& error) {
  error = "the cuGeo geometry bridge requires a CUDA-enabled HeavyDB build";
  return false;
}

template <typename ColumnT>
bool run_measure_unary(const ColumnT&,
                       const uint32_t,
                       const uint32_t,
                       const uint64_t,
                       std::vector<uint8_t>&,
                       std::vector<uint8_t>&,
                       std::string& error) {
  error = "the cuGeo geometry bridge requires a CUDA-enabled HeavyDB build";
  return false;
}

#else

namespace {

template <typename T>
T cugeo_descriptor() {
  T value{};
  value.struct_size = sizeof(T);
  return value;
}

struct CuGeoApi {
  void* library{nullptr};
  decltype(&cugeo_geometry_cuda_contract_digest) contract_digest{nullptr};
  decltype(&cugeo_geometry_cuda_context_create) context_create{nullptr};
  decltype(&cugeo_geometry_cuda_context_release) context_release{nullptr};
  decltype(&cugeo_geometry_cuda_context_cuda_identity) context_cuda_identity{nullptr};
  decltype(&cugeo_geometry_cuda_geometry_decode_wkb_host) decode_wkb_host{nullptr};
  decltype(&cugeo_geometry_cuda_geometry_release) geometry_release{nullptr};
  decltype(&cugeo_geometry_cuda_measure_distance_pairs_device) measure_distance_pairs{nullptr};
  decltype(&cugeo_geometry_cuda_index_prepare) index_prepare{nullptr};
  decltype(&cugeo_geometry_cuda_index_release) index_release{nullptr};
  decltype(&cugeo_geometry_cuda_evaluate_region_pairs_device) evaluate_region_pairs{
      nullptr};
  decltype(&cugeo_geometry_cuda_result_borrow_device) result_borrow_device{nullptr};
  decltype(&cugeo_geometry_cuda_device_lease_release) device_lease_release{nullptr};
  decltype(&cugeo_geometry_cuda_geometry_import_arrow_device) import_arrow_device{
      nullptr};
  decltype(&cugeo_geometry_cuda_geometry_get_info) geometry_get_info{nullptr};
  decltype(&cugeo_geometry_cuda_stream_failure_status) stream_failure_status{nullptr};
  decltype(&cugeo_geometry_cuda_geometry_collection_extract_device)
      collection_extract_device{nullptr};
  decltype(&cugeo_geometry_cuda_evaluate_selected_relate_device)
      evaluate_selected_relate{nullptr};
  decltype(&cugeo_geometry_cuda_result_copy_booleans_host)
      result_copy_booleans_host{nullptr};
  decltype(&cugeo_geometry_cuda_result_copy_relations_host)
      result_copy_relations_host{nullptr};
  decltype(&cugeo_geometry_cuda_result_release) result_release{nullptr};
  decltype(&cugeo_geometry_cuda_geometry_derive_device) geometry_derive_device{
      nullptr};
  decltype(&cugeo_geometry_cuda_geometry_measure_device) geometry_measure_device{
      nullptr};
  decltype(&cugeo_geometry_cuda_geometry_overlay_device) geometry_overlay_device{
      nullptr};
  decltype(&cugeo_geometry_cuda_geometry_export_arrow_device) export_arrow_device{
      nullptr};
};

std::string diagnostic_message(const cugeo_geometry_cuda_status status,
                               const cugeo_geometry_cuda_diagnostic& diagnostic) {
  std::string message = "cuGeo CUDA status " + std::to_string(status);
  if (diagnostic.message[0] != '\0') {
    message += ": ";
    message += diagnostic.message;
  }
  return message;
}

bool load_symbol(void* library, const char* name, void** out, std::string& error) {
  dlerror();
  *out = dlsym(library, name);
  const char* failure = dlerror();
  if (failure != nullptr) {
    error = std::string("cuGeo CUDA symbol ") + name + ": " + failure;
    return false;
  }
  return true;
}

class NoCurrentCudaContext {
 public:
  NoCurrentCudaContext() {
    result_ = cuCtxGetCurrent(&previous_);
    if (result_ == CUDA_SUCCESS && previous_ != nullptr) {
      result_ = cuCtxSetCurrent(nullptr);
      cleared_ = result_ == CUDA_SUCCESS;
    }
  }
  ~NoCurrentCudaContext() {
    if (cleared_) {
      cuCtxSetCurrent(previous_);
    }
  }
  bool ok(std::string& error) const {
    if (result_ == CUDA_SUCCESS) {
      return true;
    }
    error = "clearing the calling thread's CUDA context failed with CUDA status " +
            std::to_string(result_);
    return false;
  }

 private:
  CUcontext previous_{nullptr};
  CUresult result_{CUDA_SUCCESS};
  bool cleared_{false};
};

class CuGeoRuntime {
 public:
  static CuGeoRuntime& instance() {
    static CuGeoRuntime runtime;
    return runtime;
  }

  bool ready(std::string& error) const {
    error = error_;
    return status_ == CUGEO_GEOMETRY_CUDA_SUCCESS;
  }

  const CuGeoApi& api() const { return api_; }
  cugeo_geometry_cuda_context* context() const { return context_; }
  CUcontext cuda_context() const { return cuda_context_; }
  int32_t device_ordinal() const { return device_ordinal_; }

 private:
  CuGeoRuntime() { initialize(); }

  void initialize() {
    const char* env_path = std::getenv("CUGEO_CUDA_LIBRARY");
    const char* candidates[] = {
        env_path,
        "/data/cugeo-build/native/cugeo-geometry-cuda-sdk/lib/libcugeo_geometry_cuda.so",
        "libcugeo_geometry_cuda.so"};
    for (const char* path : candidates) {
      if (path == nullptr || path[0] == '\0') {
        continue;
      }
      int flags = RTLD_NOW | RTLD_GLOBAL;
#ifdef RTLD_NODELETE
      flags |= RTLD_NODELETE;
#endif
      api_.library = dlopen(path, flags);
      if (api_.library != nullptr) {
        break;
      }
      if (!error_.empty()) {
        error_ += "; ";
      }
      error_ += std::string(path) + ": " + dlerror();
    }
    if (api_.library == nullptr) {
      status_ = CUGEO_GEOMETRY_CUDA_UNSUPPORTED;
      error_ = "unable to load libcugeo_geometry_cuda.so (" + error_ + ")";
      return;
    }

    struct SymbolSpec {
      const char* name;
      void** target;
    };
    const SymbolSpec specs[] = {
        {"cugeo_geometry_cuda_contract_digest",
         reinterpret_cast<void**>(&api_.contract_digest)},
        {"cugeo_geometry_cuda_context_create",
         reinterpret_cast<void**>(&api_.context_create)},
        {"cugeo_geometry_cuda_context_release",
         reinterpret_cast<void**>(&api_.context_release)},
        {"cugeo_geometry_cuda_context_cuda_identity",
         reinterpret_cast<void**>(&api_.context_cuda_identity)},
        {"cugeo_geometry_cuda_geometry_decode_wkb_host",
         reinterpret_cast<void**>(&api_.decode_wkb_host)},
        {"cugeo_geometry_cuda_geometry_release",
         reinterpret_cast<void**>(&api_.geometry_release)},
        {"cugeo_geometry_cuda_measure_distance_pairs_device",
         reinterpret_cast<void**>(&api_.measure_distance_pairs)},
        {"cugeo_geometry_cuda_index_prepare",
         reinterpret_cast<void**>(&api_.index_prepare)},
        {"cugeo_geometry_cuda_index_release",
         reinterpret_cast<void**>(&api_.index_release)},
        {"cugeo_geometry_cuda_evaluate_region_pairs_device",
         reinterpret_cast<void**>(&api_.evaluate_region_pairs)},
        {"cugeo_geometry_cuda_result_borrow_device",
         reinterpret_cast<void**>(&api_.result_borrow_device)},
        {"cugeo_geometry_cuda_device_lease_release",
         reinterpret_cast<void**>(&api_.device_lease_release)},
        {"cugeo_geometry_cuda_geometry_import_arrow_device",
         reinterpret_cast<void**>(&api_.import_arrow_device)},
        {"cugeo_geometry_cuda_geometry_get_info",
         reinterpret_cast<void**>(&api_.geometry_get_info)},
        {"cugeo_geometry_cuda_stream_failure_status",
         reinterpret_cast<void**>(&api_.stream_failure_status)},
        {"cugeo_geometry_cuda_geometry_collection_extract_device",
         reinterpret_cast<void**>(&api_.collection_extract_device)},
        {"cugeo_geometry_cuda_evaluate_selected_relate_device",
         reinterpret_cast<void**>(&api_.evaluate_selected_relate)},
        {"cugeo_geometry_cuda_result_copy_booleans_host",
         reinterpret_cast<void**>(&api_.result_copy_booleans_host)},
        {"cugeo_geometry_cuda_result_copy_relations_host",
         reinterpret_cast<void**>(&api_.result_copy_relations_host)},
        {"cugeo_geometry_cuda_result_release",
         reinterpret_cast<void**>(&api_.result_release)},
        {"cugeo_geometry_cuda_geometry_derive_device",
         reinterpret_cast<void**>(&api_.geometry_derive_device)},
        {"cugeo_geometry_cuda_geometry_measure_device",
         reinterpret_cast<void**>(&api_.geometry_measure_device)},
        {"cugeo_geometry_cuda_geometry_overlay_device",
         reinterpret_cast<void**>(&api_.geometry_overlay_device)},
        {"cugeo_geometry_cuda_geometry_export_arrow_device",
         reinterpret_cast<void**>(&api_.export_arrow_device)}};
    for (const auto& spec : specs) {
      if (!load_symbol(api_.library, spec.name, spec.target, error_)) {
        status_ = CUGEO_GEOMETRY_CUDA_UNSUPPORTED;
        return;
      }
    }

    const char* loaded_digest = api_.contract_digest();
    if (loaded_digest == nullptr ||
        std::string(loaded_digest) != CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST) {
      status_ = CUGEO_GEOMETRY_CUDA_UNSUPPORTED;
      error_ = "cuGeo CUDA contract digest mismatch: headers expect " +
               std::string(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST) + ", library reports " +
               (loaded_digest == nullptr ? std::string("<null>") : std::string(loaded_digest));
      return;
    }

    NoCurrentCudaContext no_current;
    if (!no_current.ok(error_)) {
      status_ = CUGEO_GEOMETRY_CUDA_UNSUPPORTED;
      return;
    }

    // Size the cuGeo device budget from the actually-free device memory at
    // context creation (the heavydb buffer pool is already reserved by then),
    // leaving headroom for heavydb's own per-query buffers. A fixed cap makes
    // large inputs fail with "owned device allocation exceeds budget" long
    // before the device is full. CUGEO_OWNED_DEVICE_FRACTION sets the share of
    // free memory to claim (default 0.75); CUGEO_OWNED_DEVICE_BYTES overrides
    // outright.
    double owned_fraction = 0.75;
    if (const char* env_fraction = std::getenv("CUGEO_OWNED_DEVICE_FRACTION")) {
      try {
        const double parsed = std::stod(env_fraction);
        if (parsed > 0.0 && parsed <= 1.0) {
          owned_fraction = parsed;
        }
      } catch (...) {
      }
    }
    uint64_t owned_device_bytes = UINT64_C(512) * 1024 * 1024;
    {
      CUdevice device = 0;
      CUcontext primary = nullptr;
      if (cuInit(0) == CUDA_SUCCESS &&
          cuDeviceGet(&device, 0) == CUDA_SUCCESS &&
          cuDevicePrimaryCtxRetain(&primary, device) == CUDA_SUCCESS) {
        cuCtxSetCurrent(primary);
        size_t free_bytes = 0, total_bytes = 0;
        if (cuMemGetInfo(&free_bytes, &total_bytes) == CUDA_SUCCESS) {
          owned_device_bytes =
              static_cast<uint64_t>(static_cast<double>(free_bytes) * owned_fraction);
        }
        cuCtxSetCurrent(nullptr);
        cuDevicePrimaryCtxRelease(device);
      }
    }
    if (const char* env_bytes = std::getenv("CUGEO_OWNED_DEVICE_BYTES")) {
      try {
        owned_device_bytes = std::stoull(env_bytes);
      } catch (...) {
      }
    }
    auto options = cugeo_descriptor<cugeo_geometry_cuda_context_options>();
    options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    options.device_ordinal = 0;
    options.owned_device_bytes = owned_device_bytes;
    options.host_output_bytes = UINT64_C(64) * 1024 * 1024;
    options.output_rows = UINT64_C(1) << 30;
    options.point_tile = 128;
    options.work_per_launch = 128;

    auto diagnostic = cugeo_descriptor<cugeo_geometry_cuda_diagnostic>();
    status_ = api_.context_create(
        CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST, &options, &context_, &diagnostic);
    if (status_ != CUGEO_GEOMETRY_CUDA_SUCCESS) {
      error_ = diagnostic_message(status_, diagnostic);
      return;
    }
    status_ = api_.context_cuda_identity(
        context_, &cuda_context_, &device_ordinal_, &diagnostic);
    if (status_ != CUGEO_GEOMETRY_CUDA_SUCCESS) {
      error_ = diagnostic_message(status_, diagnostic);
      api_.context_release(context_);
      context_ = nullptr;
    }
  }

  ~CuGeoRuntime() {
    if (context_ != nullptr) {
      api_.context_release(context_);
    }
  }

  CuGeoApi api_{};
  cugeo_geometry_cuda_context* context_{nullptr};
  CUcontext cuda_context_{nullptr};
  int32_t device_ordinal_{-1};
  cugeo_geometry_cuda_status status_{CUGEO_GEOMETRY_CUDA_UNSUPPORTED};
  std::string error_;
};

class CuContextScope {
 public:
  explicit CuContextScope(CUcontext context) : context_(context) {
    if (context_ != nullptr) {
      result_ = cuCtxPushCurrent(context_);
      pushed_ = result_ == CUDA_SUCCESS;
    } else {
      result_ = CUDA_ERROR_INVALID_VALUE;
      pushed_ = false;
    }
  }
  ~CuContextScope() {
    if (pushed_) {
      CUcontext ignored;
      cuCtxPopCurrent(&ignored);
    }
  }
  bool ok(std::string& error) const {
    if (result_ == CUDA_SUCCESS) {
      return true;
    }
    error = "cuCtxPushCurrent failed with CUDA status " + std::to_string(result_);
    return false;
  }

 private:
  CUcontext context_{nullptr};
  CUresult result_{CUDA_SUCCESS};
  bool pushed_{true};
};

struct DeviceBuffer {
  CUdeviceptr ptr{0};
  uint64_t bytes{0};

  DeviceBuffer() = default;
  DeviceBuffer(CUdeviceptr ptr_, uint64_t bytes_) : ptr(ptr_), bytes(bytes_) {}
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept { std::swap(ptr, other.ptr); std::swap(bytes, other.bytes); }
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    std::swap(ptr, other.ptr);
    std::swap(bytes, other.bytes);
    return *this;
  }
  ~DeviceBuffer() {
    if (ptr != 0) {
      cuMemFree(ptr);
    }
  }
};

bool cuda_check(const CUresult status, const char* operation, std::string& error) {
  if (status == CUDA_SUCCESS) {
    return true;
  }
  const char* name = nullptr;
  const char* text = nullptr;
  cuGetErrorName(status, &name);
  cuGetErrorString(status, &text);
  error = std::string(operation) + " failed with CUDA status " + std::to_string(status) +
          (name ? std::string(" (") + name + ")" : "") +
          (text ? std::string(": ") + text : "");
  return false;
}

bool device_alloc(DeviceBuffer& out, const uint64_t bytes, std::string& error) {
  if (bytes == 0) {
    return true;
  }
  CUdeviceptr ptr = 0;
  if (!cuda_check(cuMemAlloc(&ptr, bytes), "cuMemAlloc", error)) {
    return false;
  }
  out = DeviceBuffer(ptr, bytes);
  return true;
}

bool device_upload(DeviceBuffer& out,
                   const void* source,
                   const uint64_t bytes,
                   CUstream stream,
                   std::string& error) {
  if (!device_alloc(out, bytes, error) || bytes == 0) {
    return bytes == 0;
  }
  return cuda_check(
      cuMemcpyHtoDAsync(out.ptr, source, bytes, stream), "cuMemcpyHtoDAsync", error);
}

bool device_download(void* destination,
                     const DeviceBuffer& source,
                     const uint64_t bytes,
                     CUstream stream,
                     std::string& error) {
  if (bytes == 0) {
    return true;
  }
  return cuda_check(
      cuMemcpyDtoHAsync(destination, source.ptr, bytes, stream), "cuMemcpyDtoHAsync", error);
}

bool device_clear(const DeviceBuffer& buffer, CUstream stream, std::string& error) {
  if (buffer.bytes == 0) {
    return true;
  }
  return cuda_check(
      cuMemsetD8Async(buffer.ptr, 0, buffer.bytes, stream), "cuMemsetD8Async", error);
}

struct GeometryHandle {
  cugeo_geometry_cuda_geometry* value{nullptr};
  ~GeometryHandle() {
    if (value != nullptr) {
      CuGeoRuntime::instance().api().geometry_release(value);
    }
  }
};

struct IndexHandle {
  cugeo_geometry_cuda_index* value{nullptr};
  ~IndexHandle() {
    if (value != nullptr) {
      CuGeoRuntime::instance().api().index_release(value);
    }
  }
};

struct LeaseHandle {
  cugeo_geometry_cuda_device_lease* value{nullptr};
  ~LeaseHandle() {
    if (value != nullptr) {
      auto diagnostic = cugeo_descriptor<cugeo_geometry_cuda_diagnostic>();
      CuGeoRuntime::instance().api().device_lease_release(value, &diagnostic);
    }
  }
};

struct ResultHandle {
  cugeo_geometry_cuda_result* value{nullptr};
  ~ResultHandle() {
    if (value != nullptr) {
      CuGeoRuntime::instance().api().result_release(value);
    }
  }
};

bool prepare_index(const GeometryHandle& geometry,
                   const uint64_t rows,
                   IndexHandle& output,
                   std::string& error) {
  auto& runtime = CuGeoRuntime::instance();
  // ROW_ORDINALS: row i carries key i; every row is valid.
  auto group_keys = cugeo_descriptor<cugeo_geometry_cuda_group_keys>();
  group_keys.form = CUGEO_GEOMETRY_CUDA_GROUP_KEYS_ROW_ORDINALS;
  group_keys.rows = rows;
  auto diagnostic = cugeo_descriptor<cugeo_geometry_cuda_diagnostic>();
  const auto status = runtime.api().index_prepare(
      runtime.context(), geometry.value, &group_keys, &output.value, nullptr, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    error = diagnostic_message(status, diagnostic);
    return false;
  }
  return true;
}

bool decode_wkb(const WkbColumn& input,
                const uint64_t identity_tag,
                GeometryHandle& output,
                std::string& error) {
  auto& runtime = CuGeoRuntime::instance();
  auto desc = cugeo_descriptor<cugeo_geometry_cuda_wkb_host_column_desc>();
  desc.kind = CUGEO_GEOMETRY_CUDA_ANY;
  desc.flags =
      CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY | CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID;
  desc.rows = input.offsets.empty() ? 0 : input.offsets.size() - 1;
  desc.payload = input.payload.data();
  desc.payload_bytes = input.payload.size();
  desc.offsets = input.offsets.data();
  desc.offsets_bytes = input.offsets.size() * sizeof(int32_t);
  desc.validity = input.validity.data();
  desc.validity_bytes = input.validity.size();
  desc.validity_encoding = CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;
  desc.identity.hi = identity_tag;
  desc.identity.lo = identity_tag + 1;
  desc.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
  desc.identity.srid = 4326;
  desc.identity.srid_mode = CUGEO_GEOMETRY_CUDA_SRID_UNIFORM;

  auto diagnostic = cugeo_descriptor<cugeo_geometry_cuda_diagnostic>();
  const auto status =
      runtime.api().decode_wkb_host(runtime.context(), &desc, &output.value, nullptr, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    error = diagnostic_message(status, diagnostic);
    return false;
  }
  return true;
}

const char* geoarrow_extension_name(const GeoArrowFamily family) {
  switch (family) {
    case GeoArrowFamily::Point: return "geoarrow.point";
    case GeoArrowFamily::LineString: return "geoarrow.linestring";
    case GeoArrowFamily::Polygon: return "geoarrow.polygon";
    case GeoArrowFamily::MultiPoint: return "geoarrow.multipoint";
    case GeoArrowFamily::MultiLineString: return "geoarrow.multilinestring";
    case GeoArrowFamily::MultiPolygon: return "geoarrow.multipolygon";
  }
  return "geoarrow.point";
}

void arrow_schema_mark_released(struct ArrowSchema* schema) {
  schema->release = nullptr;
}

void arrow_array_mark_released(struct ArrowArray* array) {
  array->release = nullptr;
}

// The Arrow C Data/Device structs the import consumes; vectors are reserved to
// node_count up front so element addresses stay stable while children arrays
// point at them. release must be non-null on every live node — the SDK reads
// a null release as an already-consumed struct.
struct GeoArrowAbi {
  std::vector<ArrowSchema> schemas;
  std::vector<ArrowArray> arrays;
  std::vector<std::vector<ArrowSchema*>> schema_children;
  std::vector<std::vector<ArrowArray*>> array_children;
  std::vector<std::vector<const void*>> buffers;
  std::vector<uint8_t> metadata;
  ArrowDeviceArray device{};
};

bool build_geoarrow_abi(const GeoArrowColumn& input,
                        const std::vector<CUdeviceptr>& offsets_dev,
                        const CUdeviceptr coords_dev,
                        const CUdeviceptr validity_dev,
                        const int64_t device_ordinal,
                        GeoArrowAbi& abi,
                        std::string& error) {
  const int depth = input.depth;
  const int nodes = depth + 2;  // `depth` list nodes + fixed_size_list + f64 leaf
  const int64_t verts = static_cast<int64_t>(input.coords_size() / 2);
  int64_t null_count = 0;
  for (int64_t row = 0; row < input.rows; ++row) {
    if (!input.is_valid(row)) {
      ++null_count;
    }
  }

  abi.schemas.assign(nodes, ArrowSchema{});
  abi.arrays.assign(nodes, ArrowArray{});
  abi.schema_children.assign(nodes, {});
  abi.array_children.assign(nodes, {});
  abi.buffers.assign(nodes, {});

  const char* formats[] = {nullptr, nullptr, nullptr, nullptr, nullptr};
  const int fsl = depth;      // fixed_size_list node index
  const int leaf = depth + 1; // float64 leaf node index
  for (int i = 0; i < depth; ++i) formats[i] = "+l";
  formats[fsl] = "+w:2";
  formats[leaf] = "g";

  for (int i = 0; i < nodes; ++i) {
    auto& schema = abi.schemas[i];
    schema.format = formats[i];
    schema.name = "";
    schema.flags = (i == 0) ? ARROW_FLAG_NULLABLE : 0;
    schema.children = nullptr;
    schema.dictionary = nullptr;
    schema.release = &arrow_schema_mark_released;
    schema.private_data = nullptr;
    if (i == leaf) {
      schema.name = "xy";  // interleaved coordinate child name
    }
    if (i < nodes - 1) {
      abi.schema_children[i] = {&abi.schemas[i + 1]};
      schema.n_children = 1;
      schema.children = abi.schema_children[i].data();
    }
  }

  // ARROW:extension:name on the top-level field, serialized per the Arrow C
  // Data metadata convention (int32 pair count, then len+bytes pairs).
  const std::string ext_name = geoarrow_extension_name(input.family);
  const std::string key = "ARROW:extension:name";
  const auto push_i32 = [&abi](const int32_t v) {
    for (int b = 0; b < 4; ++b) abi.metadata.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xFF));
  };
  const auto push_bytes = [&abi](const std::string& v) {
    abi.metadata.insert(abi.metadata.end(), v.begin(), v.end());
  };
  push_i32(1);
  push_i32(static_cast<int32_t>(key.size()));
  push_bytes(key);
  push_i32(static_cast<int32_t>(ext_name.size()));
  push_bytes(ext_name);
  abi.schemas[0].metadata = reinterpret_cast<const char*>(abi.metadata.data());

  for (int i = 0; i < nodes; ++i) {
    auto& array = abi.arrays[i];
    array.offset = 0;
    array.null_count = (i == 0) ? null_count : 0;
    array.dictionary = nullptr;
    array.release = &arrow_array_mark_released;
    array.private_data = nullptr;
    array.n_children = (i < nodes - 1) ? 1 : 0;
    if (i < nodes - 1) {
      abi.array_children[i] = {&abi.arrays[i + 1]};
      array.children = abi.array_children[i].data();
    }

    if (i < depth) {
      // list node: offsets for level (depth-1-i); length is the parent level's
      // element count (rows for the top list).
      array.n_buffers = 2;
      const int level = depth - 1 - i;
      array.length = (i == 0)
                         ? input.rows
                         : static_cast<int64_t>(input.offsets_last(level + 1));
      abi.buffers[i] = {(i == 0) ? reinterpret_cast<const void*>(validity_dev) : nullptr,
                        reinterpret_cast<const void*>(offsets_dev[level])};
    } else if (i == fsl) {
      // fixed_size_list<float64> width 2: one validity buffer.
      array.n_buffers = 1;
      array.length = (depth == 0) ? input.rows : static_cast<int64_t>(input.offsets_last(0));
      abi.buffers[i] = {(depth == 0) ? reinterpret_cast<const void*>(validity_dev) : nullptr};
    } else {
      // float64 leaf: validity + data.
      array.n_buffers = 2;
      array.length = verts * 2;
      abi.buffers[i] = {nullptr, reinterpret_cast<const void*>(coords_dev)};
    }
    array.buffers = abi.buffers[i].data();
  }

  abi.device.device_type = ARROW_DEVICE_CUDA;
  abi.device.device_id = device_ordinal;
  abi.device.sync_event = nullptr;
  abi.device.array = abi.arrays[0];
  return true;
}

// Device buffers backing a GeoArrow import. In stream-ordered mode the SDK
// borrows them until the producer stream passes the work enqueued after the
// import call — the caller must keep this object alive until its final
// cuStreamSynchronize.
struct GeoArrowUpload {
  DeviceBuffer coords;
  DeviceBuffer offsets[3];
  DeviceBuffer validity;
  DeviceBuffer failure;
  DeviceBuffer extract_failure;
};

bool geoarrow_blocking() {
  static const bool blocking = [] {
    const char* env = std::getenv("CUGEO_GEOARROW_BLOCKING");
    return env != nullptr && std::string(env) == "1";
  }();
  return blocking;
}

bool import_geoarrow(const GeoArrowColumn& input,
                     const uint64_t identity_tag,
                     const CUstream stream,
                     GeoArrowUpload& up,
                     GeometryHandle& output,
                     std::string& error) {
  auto& runtime = CuGeoRuntime::instance();
  const bool blocking = geoarrow_blocking();

  if (!device_upload(up.coords,
                     input.coords_data(),
                     input.coords_size() * sizeof(double),
                     stream,
                     error)) {
    return false;
  }
  std::vector<CUdeviceptr> offsets_dev(3, 0);
  for (int level = 0; level < input.depth; ++level) {
    if (!device_upload(up.offsets[level],
                       input.offsets_data(level),
                       input.offsets_size(level) * sizeof(int32_t),
                       stream,
                       error)) {
      return false;
    }
    offsets_dev[level] = up.offsets[level].ptr;
  }
  if (!device_upload(up.validity,
                     input.validity_data(),
                     input.validity_size(),
                     stream,
                     error)) {
    return false;
  }
  if (blocking &&
      !cuda_check(cuStreamSynchronize(stream), "cuStreamSynchronize", error)) {
    return false;
  }
  if (!blocking &&
      (!device_alloc(up.failure, sizeof(uint64_t), error) ||
       !device_clear(up.failure, stream, error))) {
    return false;
  }

  GeoArrowAbi abi;
  if (!build_geoarrow_abi(input,
                          offsets_dev,
                          up.coords.ptr,
                          up.validity.ptr,
                          runtime.device_ordinal(),
                          abi,
                          error)) {
    return false;
  }

  auto desc = cugeo_descriptor<cugeo_geometry_cuda_cuda_geoarrow_desc>();
  desc.kind = CUGEO_GEOMETRY_CUDA_ANY;
  desc.schema = &abi.schemas[0];
  desc.array = &abi.device;
  desc.identity.hi = identity_tag;
  desc.identity.lo = identity_tag + 1;
  desc.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
  desc.identity.srid = 4326;
  desc.identity.srid_mode = CUGEO_GEOMETRY_CUDA_SRID_UNIFORM;
  desc.wkb_payload_bytes = 0;
  if (blocking) {
    // Blocking import: the SDK copies into its own storage.
    desc.stream = nullptr;
    desc.failure = nullptr;
  } else {
    // Stream-ordered: borrows our buffers in place, returns a pending
    // geometry; the failure word reports invalid rows.
    desc.stream = stream;
    desc.failure = reinterpret_cast<uint64_t*>(up.failure.ptr);
  }

  auto diagnostic = cugeo_descriptor<cugeo_geometry_cuda_diagnostic>();
  const auto status = runtime.api().import_arrow_device(
      runtime.context(), &desc, &output.value, nullptr, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    error = diagnostic_message(status, diagnostic);
    return false;
  }
  if (blocking) {
    return true;
  }

  // Pending import output accepts only stream-ordered consumers. A
  // collection-extract with the column's base family and identity row order
  // re-emits every row as stored and resolves it into geometry consumers take.
  if (!device_alloc(up.extract_failure, sizeof(uint64_t), error) ||
      !device_clear(up.extract_failure, stream, error)) {
    return false;
  }
  auto extract =
      cugeo_descriptor<cugeo_geometry_cuda_cuda_geometry_collection_extract_desc>();
  switch (input.family) {
    case GeoArrowFamily::Point:
    case GeoArrowFamily::MultiPoint:
      extract.family = 1;
      break;
    case GeoArrowFamily::LineString:
    case GeoArrowFamily::MultiLineString:
      extract.family = 2;
      break;
    default:
      extract.family = 3;
      break;
  }
  extract.count = static_cast<uint64_t>(input.rows);
  extract.rows = nullptr;
  extract.rows_bytes = 0;
  extract.selected = nullptr;
  extract.selected_bytes = 0;
  extract.identity.hi = identity_tag;
  extract.identity.lo = identity_tag + 1;
  extract.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
  extract.identity.srid = 4326;
  extract.identity.srid_mode = CUGEO_GEOMETRY_CUDA_SRID_UNIFORM;
  extract.cuda_context = runtime.cuda_context();
  extract.producer_stream = stream;
  extract.device_ordinal = runtime.device_ordinal();
  extract.failure = reinterpret_cast<uint64_t*>(up.extract_failure.ptr);

  GeometryHandle resolved;
  auto extract_diag = cugeo_descriptor<cugeo_geometry_cuda_diagnostic>();
  const auto extract_status = runtime.api().collection_extract_device(
      runtime.context(),
      output.value,
      &extract,
      &resolved.value,
      nullptr,
      &extract_diag);
  if (extract_status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    error = diagnostic_message(extract_status, extract_diag);
    return false;
  }

  uint64_t failure_word = 0;
  if (!cuda_check(cuMemcpyDtoHAsync(&failure_word,
                                  up.extract_failure.ptr,
                                  sizeof(failure_word),
                                  stream),
                  "cuMemcpyDtoHAsync",
                  error) ||
      !cuda_check(cuStreamSynchronize(stream), "cuStreamSynchronize", error)) {
    return false;
  }
  if (failure_word != 0) {
    auto failure_diag = cugeo_descriptor<cugeo_geometry_cuda_diagnostic>();
    const auto fstatus =
        runtime.api().stream_failure_status(failure_word, &failure_diag);
    error = "GeoArrow stream extract failure: " +
            diagnostic_message(fstatus, failure_diag);
    return false;
  }

  // Consumers of the extracted geometry require the inspection first.
  auto info = cugeo_descriptor<cugeo_geometry_cuda_geometry_info>();
  auto info_diag = cugeo_descriptor<cugeo_geometry_cuda_diagnostic>();
  const auto info_status = runtime.api().geometry_get_info(
      runtime.context(), resolved.value, &info, &info_diag);
  if (info_status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    error = diagnostic_message(info_status, info_diag);
    return false;
  }
  runtime.api().geometry_release(output.value);
  output.value = resolved.value;
  resolved.value = nullptr;
  return true;
}

uint64_t column_rows(const WkbColumn& input) {
  return input.offsets.empty() ? 0 : input.offsets.size() - 1;
}

uint64_t column_rows(const GeoArrowColumn& input) {
  return static_cast<uint64_t>(input.rows);
}

bool decode_input(const WkbColumn& input,
                  const uint64_t identity_tag,
                  const CUstream,
                  GeoArrowUpload&,
                  GeometryHandle& output,
                  std::string& error) {
  return decode_wkb(input, identity_tag, output, error);
}

bool decode_input(const GeoArrowColumn& input,
                  const uint64_t identity_tag,
                  const CUstream stream,
                  GeoArrowUpload& up,
                  GeometryHandle& output,
                  std::string& error) {
  return import_geoarrow(input, identity_tag, stream, up, output, error);
}

// The relate and selected-region-pairs entry points require completed Point
// or Region storage; WKB decode produces deferred storage. Deriving with
// INTERSECTS_OPERAND completes it, preserving each input's declared identity.
bool derive_operand(const GeometryHandle& input,
                    const CUstream stream,
                    GeometryHandle& output,
                    std::string& error) {
  auto& runtime = CuGeoRuntime::instance();
  auto diagnostic = cugeo_descriptor<cugeo_geometry_cuda_diagnostic>();
  auto info = cugeo_descriptor<cugeo_geometry_cuda_geometry_info>();
  const auto info_status = runtime.api().geometry_get_info(
      runtime.context(), input.value, &info, &diagnostic);
  if (info_status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    error = diagnostic_message(info_status, diagnostic);
    return false;
  }
  auto desc = cugeo_descriptor<cugeo_geometry_cuda_cuda_geometry_derive_desc>();
  desc.operation = CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_INTERSECTS_OPERAND;
  desc.identity = info.identity;
  desc.cuda_context = runtime.cuda_context();
  desc.producer_stream = stream;
  desc.device_ordinal = runtime.device_ordinal();
  const auto status = runtime.api().geometry_derive_device(
      runtime.context(), input.value, &desc, &output.value, nullptr, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    error = diagnostic_message(status, diagnostic);
    return false;
  }
  return true;
}

template <typename ColumnT>
bool run_measure(const ColumnT& left,
                 const ColumnT& right,
                 const bool dwithin,
                 const double radius_m,
                 std::vector<double>& distances,
                 std::vector<uint8_t>& booleans,
                 std::vector<uint8_t>& valid,
                 std::string& error) {
  auto& runtime = CuGeoRuntime::instance();
  if (!runtime.ready(error)) {
    return false;
  }

  const uint64_t rows = column_rows(left);
  std::vector<uint64_t> row_ids(rows);
  for (uint64_t i = 0; i < rows; ++i) {
    row_ids[i] = i;
  }

  CuContextScope context_scope(runtime.cuda_context());
  if (!context_scope.ok(error)) {
    return false;
  }

  CUstream stream = nullptr;
  if (!cuda_check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate", error)) {
    return false;
  }
  struct StreamGuard {
    CUstream stream;
    ~StreamGuard() {
      if (stream != nullptr) {
        cuStreamDestroy(stream);
      }
    }
  } stream_guard{stream};

  DeviceBuffer d_rows;
  DeviceBuffer d_values;
  DeviceBuffer d_valid;
  if (!device_upload(
          d_rows, row_ids.data(), rows * sizeof(uint64_t), stream, error)) {
    return false;
  }
  const uint64_t value_bytes = rows * (dwithin ? 1 : sizeof(double));
  if (!device_alloc(d_values, value_bytes, error) ||
      !device_alloc(d_valid, rows, error) ||
      !device_clear(d_values, stream, error) ||
      !device_clear(d_valid, stream, error)) {
    return false;
  }
  if (!cuda_check(cuStreamSynchronize(stream), "cuStreamSynchronize", error)) {
    return false;
  }

  GeometryHandle left_geometry;
  GeometryHandle right_geometry;
  GeoArrowUpload left_upload;
  GeoArrowUpload right_upload;
  if (!decode_input(left, 0x4845415659ULL, stream, left_upload, left_geometry, error) ||
      !decode_input(right, 0x484541565AULL, stream, right_upload, right_geometry, error)) {
    return false;
  }

  auto request = cugeo_descriptor<cugeo_geometry_cuda_cuda_distance_pairs_desc>();
  request.operation = dwithin ? CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN
                              : CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DISTANCE;
  request.distance_mode = CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHEROID;
  request.count = rows;
  request.left_rows = reinterpret_cast<const uint64_t*>(d_rows.ptr);
  request.right_rows = reinterpret_cast<const uint64_t*>(d_rows.ptr);
  request.left_rows_bytes = rows * sizeof(uint64_t);
  request.right_rows_bytes = rows * sizeof(uint64_t);
  request.radius = dwithin ? radius_m : 0.0;
  request.values = reinterpret_cast<void*>(d_values.ptr);
  request.values_bytes = value_bytes;
  request.valid = reinterpret_cast<uint8_t*>(d_valid.ptr);
  request.valid_bytes = rows;
  request.cuda_context = runtime.cuda_context();
  request.producer_stream = stream;
  request.device_ordinal = runtime.device_ordinal();

  auto diagnostic = cugeo_descriptor<cugeo_geometry_cuda_diagnostic>();
  const auto status = runtime.api().measure_distance_pairs(
      runtime.context(), left_geometry.value, right_geometry.value, &request, nullptr, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    error = diagnostic_message(status, diagnostic);
    return false;
  }

  if (dwithin) {
    booleans.assign(rows, 0);
  } else {
    distances.assign(rows, 0.0);
  }
  valid.assign(rows, 0);
  if (!device_download(dwithin ? static_cast<void*>(booleans.data())
                               : static_cast<void*>(distances.data()),
                       d_values,
                       value_bytes,
                       stream,
                       error) ||
      !device_download(valid.data(), d_valid, rows, stream, error) ||
      !cuda_check(cuStreamSynchronize(stream), "cuStreamSynchronize", error)) {
    return false;
  }
  return true;
}

template <typename ColumnT>
bool run_region_pairs(const ColumnT& left,
                      const ColumnT& right,
                      const uint32_t operation,
                      std::vector<uint8_t>& booleans,
                      std::vector<uint8_t>& valid,
                      std::string& error) {
  auto& runtime = CuGeoRuntime::instance();
  if (!runtime.ready(error)) {
    return false;
  }

  const uint64_t rows = column_rows(left);
  std::vector<uint64_t> row_ids(rows);
  for (uint64_t i = 0; i < rows; ++i) {
    row_ids[i] = i;
  }

  CuContextScope context_scope(runtime.cuda_context());
  if (!context_scope.ok(error)) {
    return false;
  }

  CUstream stream = nullptr;
  if (!cuda_check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate", error)) {
    return false;
  }
  struct StreamGuard {
    CUstream stream;
    ~StreamGuard() {
      if (stream != nullptr) {
        cuStreamDestroy(stream);
      }
    }
  } stream_guard{stream};

  DeviceBuffer d_rows;
  if (!device_upload(
          d_rows, row_ids.data(), rows * sizeof(uint64_t), stream, error)) {
    return false;
  }
  if (!cuda_check(cuStreamSynchronize(stream), "cuStreamSynchronize", error)) {
    return false;
  }

  GeometryHandle left_geometry;
  GeometryHandle right_geometry;
  GeoArrowUpload left_upload;
  GeoArrowUpload right_upload;
  if (!decode_input(left, 0x4845415659ULL, stream, left_upload, left_geometry, error) ||
      !decode_input(right, 0x484541565AULL, stream, right_upload, right_geometry, error)) {
    return false;
  }

  IndexHandle left_index;
  IndexHandle right_index;
  if (!prepare_index(left_geometry, rows, left_index, error) ||
      !prepare_index(right_geometry, rows, right_index, error)) {
    return false;
  }

  auto request = cugeo_descriptor<cugeo_geometry_cuda_cuda_region_pairs_desc>();
  request.operation = static_cast<cugeo_geometry_cuda_operation>(operation);
  request.count = rows;
  request.left_rows = reinterpret_cast<const uint64_t*>(d_rows.ptr);
  request.right_rows = reinterpret_cast<const uint64_t*>(d_rows.ptr);
  request.left_rows_bytes = rows * sizeof(uint64_t);
  request.right_rows_bytes = rows * sizeof(uint64_t);
  request.cuda_context = runtime.cuda_context();
  request.producer_stream = stream;
  request.device_ordinal = runtime.device_ordinal();

  cugeo_geometry_cuda_result* result = nullptr;
  auto diagnostic = cugeo_descriptor<cugeo_geometry_cuda_diagnostic>();
  const auto status = runtime.api().evaluate_region_pairs(
      runtime.context(),
      left_index.value,
      right_index.value,
      &request,
      &result,
      nullptr,
      &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    error = diagnostic_message(status, diagnostic);
    return false;
  }
  if (result == nullptr) {
    error = "cuGeo region-pairs evaluation returned no result";
    return false;
  }

  auto view = cugeo_descriptor<cugeo_geometry_cuda_cuda_result_view>();
  LeaseHandle lease;
  const auto borrow_status = runtime.api().result_borrow_device(
      result, stream, &view, &lease.value, &diagnostic);
  if (borrow_status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    error = diagnostic_message(borrow_status, diagnostic);
    return false;
  }
  if (view.length != rows || view.values == nullptr || view.validity == nullptr) {
    error = "cuGeo region-pairs result view is malformed";
    return false;
  }

  booleans.assign(rows, 0);
  valid.assign(rows, 0);
  // The view points at context-owned device memory; download without taking
  // ownership (DeviceBuffer's destructor would cuMemFree it).
  const auto value_ptr = reinterpret_cast<CUdeviceptr>(view.values);
  const auto valid_ptr = reinterpret_cast<CUdeviceptr>(view.validity);
  if (!cuda_check(cuMemcpyDtoHAsync(booleans.data(), value_ptr, rows, stream),
                  "cuMemcpyDtoHAsync",
                  error) ||
      !cuda_check(cuMemcpyDtoHAsync(valid.data(), valid_ptr, rows, stream),
                  "cuMemcpyDtoHAsync",
                  error) ||
      !cuda_check(cuStreamSynchronize(stream), "cuStreamSynchronize", error)) {
    return false;
  }
  return true;
}

// Selected DE-9IM relate evaluation. requirements == nullptr selects matrix
// mode (cells gets 9 row-major ASCII bytes per row); otherwise boolean mode
// with per-cell admit-sets (cells gets one value byte per row). Relate takes
// completed geometry handles and the same device (i,i) row maps as
// region_pairs — no index preparation.
template <typename ColumnT>
bool run_selected_relate(const ColumnT& left,
                         const ColumnT& right,
                         const uint8_t* requirements,
                         std::vector<uint8_t>& cells,
                         std::vector<uint8_t>& valid,
                         std::string& error) {
  auto& runtime = CuGeoRuntime::instance();
  if (!runtime.ready(error)) {
    return false;
  }

  const uint64_t rows = column_rows(left);
  std::vector<uint64_t> row_ids(rows);
  for (uint64_t i = 0; i < rows; ++i) {
    row_ids[i] = i;
  }

  CuContextScope context_scope(runtime.cuda_context());
  if (!context_scope.ok(error)) {
    return false;
  }

  CUstream stream = nullptr;
  if (!cuda_check(
          cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate", error)) {
    return false;
  }
  struct StreamGuard {
    CUstream stream;
    ~StreamGuard() {
      if (stream != nullptr) {
        cuStreamDestroy(stream);
      }
    }
  } stream_guard{stream};

  DeviceBuffer d_rows;
  if (!device_upload(
          d_rows, row_ids.data(), rows * sizeof(uint64_t), stream, error)) {
    return false;
  }
  if (!cuda_check(cuStreamSynchronize(stream), "cuStreamSynchronize", error)) {
    return false;
  }

  GeometryHandle left_decoded;
  GeometryHandle right_decoded;
  GeoArrowUpload left_upload;
  GeoArrowUpload right_upload;
  if (!decode_input(
          left, 0x4845415659ULL, stream, left_upload, left_decoded, error) ||
      !decode_input(
          right, 0x484541565AULL, stream, right_upload, right_decoded, error)) {
    return false;
  }
  GeometryHandle left_geometry;
  GeometryHandle right_geometry;
  if (!derive_operand(left_decoded, stream, left_geometry, error) ||
      !derive_operand(right_decoded, stream, right_geometry, error)) {
    return false;
  }

  auto selection =
      cugeo_descriptor<cugeo_geometry_cuda_cuda_region_pair_selection_desc>();
  selection.count = rows;
  selection.left_rows = reinterpret_cast<const uint64_t*>(d_rows.ptr);
  selection.right_rows = reinterpret_cast<const uint64_t*>(d_rows.ptr);
  selection.left_rows_bytes = rows * sizeof(uint64_t);
  selection.right_rows_bytes = rows * sizeof(uint64_t);
  selection.cuda_context = runtime.cuda_context();
  selection.producer_stream = stream;
  selection.device_ordinal = runtime.device_ordinal();

  auto request = cugeo_descriptor<cugeo_geometry_cuda_relate_request>();
  request.result_kind = requirements != nullptr
                            ? CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS
                            : CUGEO_GEOMETRY_CUDA_RESULT_RELATIONS;
  if (requirements != nullptr) {
    std::memcpy(request.requirements, requirements, 9);
  }

  ResultHandle result;

  auto diagnostic = cugeo_descriptor<cugeo_geometry_cuda_diagnostic>();
  const auto status = runtime.api().evaluate_selected_relate(
      runtime.context(),
      left_geometry.value,
      right_geometry.value,
      &request,
      &selection,
      &result.value,
      nullptr,
      &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    error = diagnostic_message(status, diagnostic);
    return false;
  }
  if (result.value == nullptr) {
    error = "cuGeo relate evaluation returned no result";
    return false;
  }

  cells.assign(requirements != nullptr ? rows : 9 * rows, 0);
  valid.assign(rows, 0);
  const auto copy_status =
      requirements != nullptr
          ? runtime.api().result_copy_booleans_host(
                result.value, cells.data(), valid.data(), rows, &diagnostic)
          : runtime.api().result_copy_relations_host(
                result.value, cells.data(), valid.data(), rows, &diagnostic);
  if (copy_status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    error = diagnostic_message(copy_status, diagnostic);
    return false;
  }
  return true;
}

bool export_region_to_polygons(cugeo_geometry_cuda_geometry* out_geometry_value,
                               const uint64_t rows,
                               const CUstream stream,
                               std::vector<std::vector<std::vector<std::vector<double>>>>&
                                   polygons,
                               std::vector<uint8_t>& valid,
                               std::string& error);

// G3: overlay two geometries row-by-row (INTERSECTION / DIFFERENCE / UNION /
// SYM_DIFFERENCE). The SDK overlay emits every result row's polygonal part in
// REGION storage when contacts is supplied (contacts[i]==1 marks rows whose
// full result also carried lines or points — those parts are dropped, the TF
// reports them in dropped_parts). The output is exported as GeoArrow with the
// declared MultiPolygon type (Polygon rows write as one part), int32 offsets
// and separated float64 x/y children — the blocking call leaves the buffers
// ready on every stream, we DtoH each level and assemble the nested
// vector<vector<vector<double>>> shape Column<GeoMultiPolygon>::fromCoords
// takes (open rings: the SDK exports XY-closed rings, so a repeated first
// vertex is dropped).
template <typename ColumnT>
bool run_overlay(const ColumnT& left,
                 const ColumnT& right,
                 const uint32_t operation,
                 std::vector<std::vector<std::vector<std::vector<double>>>>& polygons,
                 std::vector<uint8_t>& valid,
                 std::vector<uint8_t>& dropped_parts,
                 std::string& error) {
  auto& runtime = CuGeoRuntime::instance();
  if (!runtime.ready(error)) {
    return false;
  }

  const uint64_t rows = column_rows(left);
  std::vector<uint64_t> row_ids(rows);
  for (uint64_t i = 0; i < rows; ++i) {
    row_ids[i] = i;
  }

  CuContextScope context_scope(runtime.cuda_context());
  if (!context_scope.ok(error)) {
    return false;
  }

  CUstream stream = nullptr;
  if (!cuda_check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate", error)) {
    return false;
  }
  struct StreamGuard {
    CUstream stream;
    ~StreamGuard() {
      if (stream != nullptr) {
        cuStreamDestroy(stream);
      }
    }
  } stream_guard{stream};

  DeviceBuffer d_rows;
  DeviceBuffer d_contacts;
  if (!device_upload(d_rows, row_ids.data(), rows * sizeof(uint64_t), stream, error) ||
      !device_alloc(d_contacts, rows, error) ||
      !device_clear(d_contacts, stream, error) ||
      !cuda_check(cuStreamSynchronize(stream), "cuStreamSynchronize", error)) {
    return false;
  }

  GeometryHandle left_decoded;
  GeometryHandle right_decoded;
  GeoArrowUpload left_upload;
  GeoArrowUpload right_upload;
  if (!decode_input(left, 0x4845415659ULL, stream, left_upload, left_decoded, error) ||
      !decode_input(right, 0x484541565AULL, stream, right_upload, right_decoded, error)) {
    return false;
  }
  GeometryHandle left_geometry;
  GeometryHandle right_geometry;
  if (!derive_operand(left_decoded, stream, left_geometry, error) ||
      !derive_operand(right_decoded, stream, right_geometry, error)) {
    return false;
  }

  auto overlay = cugeo_descriptor<cugeo_geometry_cuda_cuda_geometry_overlay_desc>();
  overlay.operation = static_cast<cugeo_geometry_cuda_geometry_overlay>(operation);
  overlay.count = rows;
  overlay.left_rows = reinterpret_cast<const uint64_t*>(d_rows.ptr);
  overlay.right_rows = reinterpret_cast<const uint64_t*>(d_rows.ptr);
  overlay.left_rows_bytes = rows * sizeof(uint64_t);
  overlay.right_rows_bytes = rows * sizeof(uint64_t);
  overlay.contacts = reinterpret_cast<uint8_t*>(d_contacts.ptr);
  overlay.contacts_bytes = rows;
  overlay.identity.hi = 0x484541565FULL;
  overlay.identity.lo = 0x4845415660ULL;
  // ASSURANCE_MISSING: a VALID assurance binds to the specific geometry
  // version the tag was issued for — minting one here is rejected.
  overlay.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
  overlay.identity.srid = 4326;
  overlay.identity.srid_mode = CUGEO_GEOMETRY_CUDA_SRID_UNIFORM;
  overlay.cuda_context = runtime.cuda_context();
  overlay.producer_stream = stream;
  overlay.device_ordinal = runtime.device_ordinal();

  cugeo_geometry_cuda_geometry* out_geometry = nullptr;
  auto diagnostic = cugeo_descriptor<cugeo_geometry_cuda_diagnostic>();
  const auto overlay_status = runtime.api().geometry_overlay_device(
      runtime.context(),
      left_geometry.value,
      right_geometry.value,
      &overlay,
      &out_geometry,
      nullptr,
      &diagnostic);
  if (overlay_status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    error = diagnostic_message(overlay_status, diagnostic);
    return false;
  }
  if (out_geometry == nullptr) {
    error = "cuGeo overlay returned no geometry";
    return false;
  }
  GeometryHandle output_geometry;
  output_geometry.value = out_geometry;
  out_geometry = nullptr;

  dropped_parts.assign(rows, 0);
  if (!device_download(
          dropped_parts.data(), d_contacts, rows, stream, error)) {
    return false;
  }

  return export_region_to_polygons(output_geometry.value, rows, stream, polygons, valid, error);
}

// Blocking GeoArrow export (no stream): on return the buffers are ready on
// every stream; the array holds a geometry reference so the geometry may be
// released once the call returns. Shared by the overlay and derive paths —
// both emit REGION-storage polygonal rows. Walks the exported
// ArrowDeviceArray tree (row list -> poly list -> ring list -> struct{x,y})
// into the nested vector shape Column<GeoMultiPolygon>::fromCoords takes,
// unclosing each ring (heavydb rings are open — the closing vertex is
// implied).
bool export_region_to_polygons(cugeo_geometry_cuda_geometry* out_geometry_value,
                               const uint64_t rows,
                               const CUstream stream,
                               std::vector<std::vector<std::vector<std::vector<double>>>>&
                                   polygons,
                               std::vector<uint8_t>& valid,
                               std::string& error) {
  auto& runtime = CuGeoRuntime::instance();
  auto diagnostic = cugeo_descriptor<cugeo_geometry_cuda_diagnostic>();
  auto export_desc = cugeo_descriptor<cugeo_geometry_cuda_cuda_geometry_export_desc>();
  export_desc.encoding = CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW;
  export_desc.flags = CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_OFFSETS;
  export_desc.first_row = 0;
  export_desc.row_count = rows;
  export_desc.geometry_type = 6;  // ISO MultiPolygon: Polygon rows export as one part
  ArrowSchema export_schema{};
  ArrowDeviceArray export_array{};
  auto export_info = cugeo_descriptor<cugeo_geometry_cuda_geometry_export_info>();
  const auto export_status = runtime.api().export_arrow_device(
      runtime.context(),
      out_geometry_value,
      &export_desc,
      &export_schema,
      &export_array,
      &export_info,
      nullptr,
      &diagnostic);
  struct ExportRelease {
    ArrowSchema* schema;
    ArrowDeviceArray* array;
    ~ExportRelease() {
      if (schema != nullptr && schema->release != nullptr) {
        schema->release(schema);
      }
      if (array != nullptr && array->array.release != nullptr) {
        array->array.release(&array->array);
      }
    }
  } export_release{&export_schema, &export_array};
  if (export_status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    error = diagnostic_message(export_status, diagnostic);
    return false;
  }

  // Walk the ArrowDeviceArray tree: row list -> poly list -> ring list ->
  // struct{x, y} vertices. Only the root carries a validity bitmap; nested
  // levels are non-nullable.
  const ArrowArray& root = export_array.array;
  const ArrowArray* polys_level = root.n_children >= 1 ? root.children[0] : nullptr;
  const ArrowArray* rings_level =
      polys_level != nullptr && polys_level->n_children >= 1 ? polys_level->children[0]
                                                             : nullptr;
  const ArrowArray* verts_struct =
      rings_level != nullptr && rings_level->n_children >= 1 ? rings_level->children[0]
                                                             : nullptr;
  const ArrowArray* x_child =
      verts_struct != nullptr && verts_struct->n_children >= 1 ? verts_struct->children[0]
                                                               : nullptr;
  const ArrowArray* y_child =
      verts_struct != nullptr && verts_struct->n_children >= 2 ? verts_struct->children[1]
                                                               : nullptr;
  if (polys_level == nullptr || rings_level == nullptr || verts_struct == nullptr ||
      x_child == nullptr || y_child == nullptr || root.n_buffers < 2 ||
      polys_level->n_buffers < 2 || rings_level->n_buffers < 2 ||
      x_child->n_buffers < 2 || y_child->n_buffers < 2) {
    error = "cuGeo GeoArrow export tree is malformed";
    return false;
  }

  const int64_t npolys = polys_level->length;
  const int64_t nrings = rings_level->length;
  const int64_t nverts = verts_struct->length;
  std::vector<int32_t> poly_offsets(static_cast<size_t>(rows) + 1);
  std::vector<int32_t> ring_offsets(static_cast<size_t>(npolys) + 1);
  std::vector<int32_t> vert_offsets(static_cast<size_t>(nrings) + 1);
  std::vector<double> xs(static_cast<size_t>(nverts));
  std::vector<double> ys(static_cast<size_t>(nverts));
  std::vector<uint8_t> validity(static_cast<size_t>((rows + 7) / 8), 0);
  // The export buffers live inside the SDK allocation — borrow pointers, do
  // not wrap them in DeviceBuffer (whose destructor would cuMemFree them).
  auto borrow_download = [&](void* dst, const void* src, uint64_t bytes) -> bool {
    if (bytes == 0) {
      return true;
    }
    return cuda_check(
        cuMemcpyDtoHAsync(dst, reinterpret_cast<CUdeviceptr>(src), bytes, stream),
        "cuMemcpyDtoHAsync",
        error);
  };
  if (!borrow_download(poly_offsets.data(),
                       root.buffers[1],
                       static_cast<uint64_t>((rows + 1) * sizeof(int32_t))) ||
      !borrow_download(ring_offsets.data(),
                       polys_level->buffers[1],
                       static_cast<uint64_t>((npolys + 1) * sizeof(int32_t))) ||
      !borrow_download(vert_offsets.data(),
                       rings_level->buffers[1],
                       static_cast<uint64_t>((nrings + 1) * sizeof(int32_t))) ||
      !borrow_download(
          xs.data(), x_child->buffers[1], static_cast<uint64_t>(nverts * sizeof(double))) ||
      !borrow_download(
          ys.data(), y_child->buffers[1], static_cast<uint64_t>(nverts * sizeof(double)))) {
    return false;
  }
  if (root.null_count > 0 && root.n_buffers >= 1 && root.buffers[0] != nullptr) {
    if (!borrow_download(validity.data(),
                         root.buffers[0],
                         static_cast<uint64_t>((rows + 7) / 8))) {
      return false;
    }
  } else {
    std::fill(validity.begin(), validity.end(), 0xFF);
  }
  if (!cuda_check(cuStreamSynchronize(stream), "cuStreamSynchronize", error)) {
    return false;
  }

  polygons.assign(rows, {});
  valid.assign(rows, 0);
  for (uint64_t i = 0; i < rows; ++i) {
    const bool row_valid = (validity[static_cast<size_t>(i / 8)] >> (i % 8)) & 1;
    if (!row_valid) {
      continue;
    }
    valid[i] = 1;
    auto& row_polys = polygons[static_cast<size_t>(i)];
    for (int32_t p = poly_offsets[i]; p < poly_offsets[i + 1]; ++p) {
      std::vector<std::vector<double>> poly;
      for (int32_t r = ring_offsets[p]; r < ring_offsets[p + 1]; ++r) {
        std::vector<double> ring;
        const int32_t v0 = vert_offsets[r];
        const int32_t v1 = vert_offsets[r + 1];
        ring.reserve(static_cast<size_t>(2 * (v1 - v0)));
        for (int32_t v = v0; v < v1; ++v) {
          ring.push_back(xs[static_cast<size_t>(v)]);
          ring.push_back(ys[static_cast<size_t>(v)]);
        }
        // Unclose: heavydb rings are open (closing vertex implied).
        const size_t n = ring.size() / 2;
        if (n > 1 && ring[0] == ring[ring.size() - 2] &&
            ring[1] == ring[ring.size() - 1]) {
          ring.resize(ring.size() - 2);
        }
        poly.push_back(std::move(ring));
      }
      row_polys.push_back(std::move(poly));
    }
  }
  return true;
}

// Shared decode+derive head for the row-by-row derive ops (G4/G5): the
// caller owns the context/stream scope; the tail is a family-specific
// export. distance and quadrant_segments apply only to BUFFER; other
// operations pass 0 (the SDK ignores them outside BUFFER).
template <typename ColumnT>
bool derive_geometry(const ColumnT& input,
                     const uint64_t identity_tag,
                     const uint32_t operation,
                     const uint32_t flags,
                     const double distance,
                     const uint32_t quadrant_segments,
                     const CUstream stream,
                     GeometryHandle& output_geometry,
                     std::string& error) {
  auto& runtime = CuGeoRuntime::instance();
  auto diagnostic = cugeo_descriptor<cugeo_geometry_cuda_diagnostic>();
  GeometryHandle decoded;
  GeoArrowUpload upload;
  if (!decode_input(input, identity_tag, stream, upload, decoded, error)) {
    return false;
  }
  auto info = cugeo_descriptor<cugeo_geometry_cuda_geometry_info>();
  const auto info_status = runtime.api().geometry_get_info(
      runtime.context(), decoded.value, &info, &diagnostic);
  if (info_status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    error = diagnostic_message(info_status, diagnostic);
    return false;
  }

  auto desc = cugeo_descriptor<cugeo_geometry_cuda_cuda_geometry_derive_desc>();
  desc.operation = static_cast<cugeo_geometry_cuda_geometry_derive>(operation);
  desc.flags = static_cast<cugeo_geometry_cuda_geometry_derive_flags>(flags);
  desc.distance = distance;
  desc.quadrant_segments = quadrant_segments;
  desc.identity = info.identity;
  desc.cuda_context = runtime.cuda_context();
  desc.producer_stream = stream;
  desc.device_ordinal = runtime.device_ordinal();

  cugeo_geometry_cuda_geometry* out_geometry = nullptr;
  const auto derive_status = runtime.api().geometry_derive_device(
      runtime.context(), decoded.value, &desc, &out_geometry, nullptr, &diagnostic);
  if (derive_status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    error = diagnostic_message(derive_status, diagnostic);
    return false;
  }
  if (out_geometry == nullptr) {
    error = "cuGeo derive returned no geometry";
    return false;
  }
  output_geometry.value = out_geometry;
  return true;
}

// Shared GeoArrow export preamble for derive outputs: declares the ISO type
// (1=Point, 5=MultiLineString, 6=MultiPolygon) and returns schema+array in a
// guard whose destructor runs the release callbacks.
struct ExportGuard {
  ArrowSchema schema{};
  ArrowDeviceArray array{};
  ~ExportGuard() {
    if (schema.release != nullptr) {
      schema.release(&schema);
    }
    if (array.array.release != nullptr) {
      array.array.release(&array.array);
    }
  }
};

bool export_geometry(cugeo_geometry_cuda_geometry* out_geometry_value,
                     const uint32_t geometry_type,
                     const uint64_t rows,
                     ExportGuard& exported,
                     std::string& error) {
  auto& runtime = CuGeoRuntime::instance();
  auto diagnostic = cugeo_descriptor<cugeo_geometry_cuda_diagnostic>();
  auto export_desc = cugeo_descriptor<cugeo_geometry_cuda_cuda_geometry_export_desc>();
  export_desc.encoding = CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW;
  export_desc.flags = CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_OFFSETS;
  export_desc.first_row = 0;
  export_desc.row_count = rows;
  export_desc.geometry_type = geometry_type;
  auto export_info = cugeo_descriptor<cugeo_geometry_cuda_geometry_export_info>();
  const auto export_status = runtime.api().export_arrow_device(
      runtime.context(),
      out_geometry_value,
      &export_desc,
      &exported.schema,
      &exported.array,
      &export_info,
      nullptr,
      &diagnostic);
  if (export_status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    error = diagnostic_message(export_status, diagnostic);
    return false;
  }
  return true;
}

// The export buffers live inside the SDK allocation — borrow pointers, do
// not wrap them in DeviceBuffer (whose destructor would cuMemFree them).
// Shares the borrow_download shape with export_region_to_polygons.
bool export_borrow_download(void* dst,
                            const void* src,
                            const uint64_t bytes,
                            const CUstream stream,
                            std::string& error) {
  if (bytes == 0) {
    return true;
  }
  return cuda_check(
      cuMemcpyDtoHAsync(dst, reinterpret_cast<CUdeviceptr>(src), bytes, stream),
      "cuMemcpyDtoHAsync",
      error);
}

// Root validity bitmap → per-row valid bytes (defaults all-valid when the
// export reports no nulls).
bool export_download_validity(const ArrowArray& root,
                              const uint64_t rows,
                              const CUstream stream,
                              std::vector<uint8_t>& valid,
                              std::string& error) {
  std::vector<uint8_t> validity(static_cast<size_t>((rows + 7) / 8), 0);
  if (root.null_count > 0 && root.n_buffers >= 1 && root.buffers[0] != nullptr) {
    if (!export_borrow_download(
            validity.data(), root.buffers[0], (rows + 7) / 8, stream, error)) {
      return false;
    }
  } else {
    std::fill(validity.begin(), validity.end(), 0xFF);
  }
  valid.assign(static_cast<size_t>(rows), 0);
  for (uint64_t i = 0; i < rows; ++i) {
    valid[i] =
        static_cast<uint8_t>((validity[static_cast<size_t>(i / 8)] >> (i % 8)) & 1);
  }
  return true;
}

// Declared-Point export (CENTROID): the root is the {x,y} struct, one slot
// per row; children hold the ordinate planes.
bool export_geometry_to_points(cugeo_geometry_cuda_geometry* out_geometry_value,
                               const uint64_t rows,
                               const CUstream stream,
                               std::vector<double>& xs,
                               std::vector<double>& ys,
                               std::vector<uint8_t>& valid,
                               std::string& error) {
  ExportGuard exported;
  if (!export_geometry(out_geometry_value, /* Point */ 1, rows, exported, error)) {
    return false;
  }
  const ArrowArray& root = exported.array.array;
  const ArrowArray* x_child = root.n_children >= 1 ? root.children[0] : nullptr;
  const ArrowArray* y_child = root.n_children >= 2 ? root.children[1] : nullptr;
  if (x_child == nullptr || y_child == nullptr || x_child->n_buffers < 2 ||
      y_child->n_buffers < 2 || x_child->length < static_cast<int64_t>(rows) ||
      y_child->length < static_cast<int64_t>(rows)) {
    error = "cuGeo GeoArrow point export tree is malformed";
    return false;
  }
  xs.assign(static_cast<size_t>(rows), 0.0);
  ys.assign(static_cast<size_t>(rows), 0.0);
  if (!export_borrow_download(
          xs.data(), x_child->buffers[1], rows * sizeof(double), stream, error) ||
      !export_borrow_download(
          ys.data(), y_child->buffers[1], rows * sizeof(double), stream, error) ||
      !export_download_validity(root, rows, stream, valid, error) ||
      !cuda_check(cuStreamSynchronize(stream), "cuStreamSynchronize", error)) {
    return false;
  }
  return true;
}

// Parse one WKT coordinate list "x y,x y,..." into interleaved xy doubles.
static bool wkt_parse_coord_list(const std::string& text,
                                 std::vector<double>& out) {
  size_t pos = 0;
  const size_t n = text.size();
  while (pos < n) {
    char* end = nullptr;
    const double x = std::strtod(text.c_str() + pos, &end);
    if (end == text.c_str() + pos) {
      return false;
    }
    pos = static_cast<size_t>(end - text.c_str());
    while (pos < n && (text[pos] == ' ' || text[pos] == '\t')) {
      ++pos;
    }
    const double y = std::strtod(text.c_str() + pos, &end);
    if (end == text.c_str() + pos) {
      return false;
    }
    pos = static_cast<size_t>(end - text.c_str());
    out.push_back(x);
    out.push_back(y);
    while (pos < n && (text[pos] == ' ' || text[pos] == '\t' || text[pos] == ',')) {
      ++pos;
    }
  }
  return true;
}

// Parse a LINESTRING or MULTILINESTRING WKT into per-part coordinate vectors.
static bool wkt_parse_lines(const std::string& wkt,
                            std::vector<std::vector<double>>& parts) {
  const size_t open = wkt.find('(');
  if (open == std::string::npos) {
    return wkt.find("EMPTY") != std::string::npos;  // EMPTY parses as zero parts
  }
  const bool multi = wkt.compare(0, open, "MULTILINESTRING") == 0 ||
                     wkt.compare(0, open, "MULTILINESTRING ") == 0;
  size_t pos = open + 1;
  while (pos < wkt.size()) {
    if (multi) {
      while (pos < wkt.size() && (wkt[pos] == ' ' || wkt[pos] == ',')) {
        ++pos;
      }
      if (pos >= wkt.size() || wkt[pos] != '(') {
        break;
      }
      ++pos;
    }
    const size_t close = wkt.find(')', pos);
    if (close == std::string::npos) {
      return false;
    }
    std::vector<double> part;
    if (!wkt_parse_coord_list(wkt.substr(pos, close - pos), part)) {
      return false;
    }
    parts.push_back(std::move(part));
    pos = close + 1;
    if (!multi) {
      break;
    }
    if (pos < wkt.size() && wkt[pos] == ')') {
      break;
    }
  }
  return !parts.empty() || multi;
}

// BOUNDARY output exports as WKT, not GeoArrow: the derived geometry is
// WKB-stored, and the SDK's export contract refuses GeoArrow for WKB storage.
// The Arrow result is a root struct -> large_utf8 column, one WKT row each.
bool export_geometry_to_lines(cugeo_geometry_cuda_geometry* out_geometry_value,
                              const uint64_t rows,
                              const CUstream stream,
                              std::vector<std::vector<std::vector<double>>>& lines,
                              std::vector<uint8_t>& valid,
                              std::string& error) {
  auto& runtime = CuGeoRuntime::instance();
  auto diagnostic = cugeo_descriptor<cugeo_geometry_cuda_diagnostic>();
  auto export_desc = cugeo_descriptor<cugeo_geometry_cuda_cuda_geometry_export_desc>();
  export_desc.encoding = CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKT;
  export_desc.flags = CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_OFFSETS;
  export_desc.first_row = 0;
  export_desc.row_count = rows;
  export_desc.geometry_type = 0;
  ExportGuard exported;
  auto export_info = cugeo_descriptor<cugeo_geometry_cuda_geometry_export_info>();
  const auto export_status = runtime.api().export_arrow_device(
      runtime.context(),
      out_geometry_value,
      &export_desc,
      &exported.schema,
      &exported.array,
      &export_info,
      nullptr,
      &diagnostic);
  if (export_status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    error = diagnostic_message(export_status, diagnostic);
    return false;
  }

  // WKT export: the root node IS the utf8 column (no struct wrapper) —
  // buffers = {validity, offsets, payload}.
  const ArrowArray& root = exported.array.array;
  if (root.n_buffers < 3 || root.length < static_cast<int64_t>(rows)) {
    error = "cuGeo WKT export tree is malformed";
    return false;
  }
  const ArrowArray* utf8_col = &root;
  std::vector<int32_t> offsets(static_cast<size_t>(rows) + 1);
  if (!export_borrow_download(offsets.data(),
                              utf8_col->buffers[1],
                              static_cast<uint64_t>((rows + 1) * sizeof(int32_t)),
                              stream,
                              error) ||
      !cuda_check(cuStreamSynchronize(stream), "cuStreamSynchronize", error)) {
    return false;
  }
  const int64_t total_bytes = offsets[rows];
  std::vector<char> payload(static_cast<size_t>(total_bytes) + 1, '\0');
  if (total_bytes > 0 &&
      !export_borrow_download(payload.data(),
                              utf8_col->buffers[2],
                              static_cast<uint64_t>(total_bytes),
                              stream,
                              error)) {
    return false;
  }
  if (!export_download_validity(root, rows, stream, valid, error) ||
      !cuda_check(cuStreamSynchronize(stream), "cuStreamSynchronize", error)) {
    return false;
  }

  lines.assign(static_cast<size_t>(rows), {});
  for (uint64_t i = 0; i < rows; ++i) {
    if (!valid[static_cast<size_t>(i)]) {
      continue;
    }
    const std::string wkt(payload.data() + offsets[i],
                          static_cast<size_t>(offsets[i + 1] - offsets[i]));
    if (!wkt_parse_lines(wkt, lines[static_cast<size_t>(i)])) {
      error = "cuGeo boundary WKT row could not be parsed: " + wkt;
      return false;
    }
    if (lines[static_cast<size_t>(i)].empty()) {
      valid[static_cast<size_t>(i)] = 0;  // EMPTY boundary maps to NULL
    }
  }
  return true;
}

// G4: derive new geometry from one input geometry row-by-row (BUFFER /
// UNARY_UNION). Both emit polygonal REGION storage like the overlay, so the
// export/assembly tail is shared. distance and quadrant_segments apply only
// to BUFFER; other operations pass 0 (the SDK ignores them outside BUFFER).
template <typename ColumnT>
bool run_derive(const ColumnT& input,
                const uint32_t operation,
                const double distance,
                const uint32_t quadrant_segments,
                std::vector<std::vector<std::vector<std::vector<double>>>>& polygons,
                std::vector<uint8_t>& valid,
                std::string& error) {
  auto& runtime = CuGeoRuntime::instance();
  if (!runtime.ready(error)) {
    return false;
  }

  const uint64_t rows = column_rows(input);
  CuContextScope context_scope(runtime.cuda_context());
  if (!context_scope.ok(error)) {
    return false;
  }

  CUstream stream = nullptr;
  if (!cuda_check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate", error)) {
    return false;
  }
  struct StreamGuard {
    CUstream stream;
    ~StreamGuard() {
      if (stream != nullptr) {
        cuStreamDestroy(stream);
      }
    }
  } stream_guard{stream};

  GeometryHandle output_geometry;
  if (!derive_geometry(input,
                       0x4845415661ULL,
                       operation,
                       0,
                       distance,
                       quadrant_segments,
                       stream,
                       output_geometry,
                       error)) {
    return false;
  }

  return export_region_to_polygons(
      output_geometry.value, rows, stream, polygons, valid, error);
}

// Point derive (CENTROID): one XY ordinate pair per row.
template <typename ColumnT>
bool run_derive_points(const ColumnT& input,
                       const uint32_t operation,
                       const uint32_t flags,
                       std::vector<double>& xs,
                       std::vector<double>& ys,
                       std::vector<uint8_t>& valid,
                       std::string& error) {
  auto& runtime = CuGeoRuntime::instance();
  if (!runtime.ready(error)) {
    return false;
  }

  const uint64_t rows = column_rows(input);
  CuContextScope context_scope(runtime.cuda_context());
  if (!context_scope.ok(error)) {
    return false;
  }

  CUstream stream = nullptr;
  if (!cuda_check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate", error)) {
    return false;
  }
  struct StreamGuard {
    CUstream stream;
    ~StreamGuard() {
      if (stream != nullptr) {
        cuStreamDestroy(stream);
      }
    }
  } stream_guard{stream};

  GeometryHandle output_geometry;
  if (!derive_geometry(input,
                       0x4845415662ULL,
                       operation,
                       flags,
                       0.0,
                       0,
                       stream,
                       output_geometry,
                       error)) {
    return false;
  }

  return export_geometry_to_points(
      output_geometry.value, rows, stream, xs, ys, valid, error);
}

// MultiLineString derive (BOUNDARY over polygonal input): per-row line
// lists. The SDK's polymorphic boundary (line->MultiPoint) is not surfaced —
// the TF restricts TL to polygonal families.
template <typename ColumnT>
bool run_derive_lines(const ColumnT& input,
                      const uint32_t operation,
                      const uint32_t flags,
                      std::vector<std::vector<std::vector<double>>>& lines,
                      std::vector<uint8_t>& valid,
                      std::string& error) {
  auto& runtime = CuGeoRuntime::instance();
  if (!runtime.ready(error)) {
    return false;
  }

  const uint64_t rows = column_rows(input);
  CuContextScope context_scope(runtime.cuda_context());
  if (!context_scope.ok(error)) {
    return false;
  }

  CUstream stream = nullptr;
  if (!cuda_check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate", error)) {
    return false;
  }
  struct StreamGuard {
    CUstream stream;
    ~StreamGuard() {
      if (stream != nullptr) {
        cuStreamDestroy(stream);
      }
    }
  } stream_guard{stream};

  GeometryHandle output_geometry;
  if (!derive_geometry(input,
                       0x4845415663ULL,
                       operation,
                       flags,
                       0.0,
                       0,
                       stream,
                       output_geometry,
                       error)) {
    return false;
  }

  return export_geometry_to_lines(output_geometry.value, rows, stream, lines, valid, error);
}

// G5: unary scalar measures — one geometry_measure_device call, values +
// validity copied back. values holds rows * value_width bytes (BOX: width
// 32 = 4 planes of rows doubles, plane k at element k * rows).
template <typename ColumnT>
bool run_measure_unary(const ColumnT& input,
                       const uint32_t measure,
                       const uint32_t flags,
                       const uint64_t value_width,
                       std::vector<uint8_t>& values,
                       std::vector<uint8_t>& valid,
                       std::string& error) {
  auto& runtime = CuGeoRuntime::instance();
  if (!runtime.ready(error)) {
    return false;
  }

  const uint64_t rows = column_rows(input);
  CuContextScope context_scope(runtime.cuda_context());
  if (!context_scope.ok(error)) {
    return false;
  }

  CUstream stream = nullptr;
  if (!cuda_check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate", error)) {
    return false;
  }
  struct StreamGuard {
    CUstream stream;
    ~StreamGuard() {
      if (stream != nullptr) {
        cuStreamDestroy(stream);
      }
    }
  } stream_guard{stream};

  const uint64_t value_bytes = rows * value_width;
  DeviceBuffer d_values;
  DeviceBuffer d_valid;
  if (!device_alloc(d_values, value_bytes, error) ||
      !device_alloc(d_valid, rows, error) ||
      !device_clear(d_values, stream, error) ||
      !device_clear(d_valid, stream, error)) {
    return false;
  }

  GeometryHandle decoded;
  GeoArrowUpload upload;
  if (!decode_input(input, 0x4845415664ULL, stream, upload, decoded, error)) {
    return false;
  }

  auto desc = cugeo_descriptor<cugeo_geometry_cuda_cuda_geometry_measure_desc>();
  desc.measure = static_cast<cugeo_geometry_cuda_geometry_measure>(measure);
  desc.flags = static_cast<cugeo_geometry_cuda_geometry_measure_flags>(flags);
  desc.values = reinterpret_cast<void*>(d_values.ptr);
  desc.values_bytes = value_bytes;
  desc.valid = reinterpret_cast<uint8_t*>(d_valid.ptr);
  desc.valid_bytes = rows;
  desc.cuda_context = runtime.cuda_context();
  desc.producer_stream = stream;
  desc.device_ordinal = runtime.device_ordinal();
  // selected stays nullptr: every row is measured (the descriptor is
  // zero-initialized).

  auto diagnostic = cugeo_descriptor<cugeo_geometry_cuda_diagnostic>();
  const auto status = runtime.api().geometry_measure_device(
      runtime.context(), decoded.value, &desc, nullptr, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    error = diagnostic_message(status, diagnostic);
    return false;
  }

  values.assign(static_cast<size_t>(value_bytes), 0);
  valid.assign(static_cast<size_t>(rows), 0);
  if (!device_download(values.data(), d_values, value_bytes, stream, error) ||
      !device_download(valid.data(), d_valid, rows, stream, error) ||
      !cuda_check(cuStreamSynchronize(stream), "cuStreamSynchronize", error)) {
    return false;
  }
  return true;
}

}  // namespace

int32_t measure_distance_pairs(const WkbColumn& left,
                               const WkbColumn& right,
                               const bool dwithin,
                               const double radius_m,
                               std::vector<double>& distances,
                               std::vector<uint8_t>& booleans,
                               std::vector<uint8_t>& valid,
                               std::string& error) {
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  return run_measure(
             left, right, dwithin, radius_m, distances, booleans, valid, error)
             ? 0
             : 1;
}

int32_t evaluate_region_pairs(const WkbColumn& left,
                              const WkbColumn& right,
                              const uint32_t operation,
                              std::vector<uint8_t>& booleans,
                              std::vector<uint8_t>& valid,
                              std::string& error) {
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  return run_region_pairs(left, right, operation, booleans, valid, error) ? 0 : 1;
}

int32_t measure_distance_pairs(const GeoArrowColumn& left,
                               const GeoArrowColumn& right,
                               const bool dwithin,
                               const double radius_m,
                               std::vector<double>& distances,
                               std::vector<uint8_t>& booleans,
                               std::vector<uint8_t>& valid,
                               std::string& error) {
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  return run_measure(
             left, right, dwithin, radius_m, distances, booleans, valid, error)
             ? 0
             : 1;
}

int32_t evaluate_region_pairs(const GeoArrowColumn& left,
                              const GeoArrowColumn& right,
                              const uint32_t operation,
                              std::vector<uint8_t>& booleans,
                              std::vector<uint8_t>& valid,
                              std::string& error) {
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  return run_region_pairs(left, right, operation, booleans, valid, error) ? 0 : 1;
}

int32_t evaluate_relate_booleans(const WkbColumn& left,
                                 const WkbColumn& right,
                                 const std::array<uint8_t, 9>& requirements,
                                 std::vector<uint8_t>& booleans,
                                 std::vector<uint8_t>& valid,
                                 std::string& error) {
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  return run_selected_relate(
             left, right, requirements.data(), booleans, valid, error)
             ? 0
             : 1;
}

int32_t evaluate_relate_cells(const WkbColumn& left,
                              const WkbColumn& right,
                              std::vector<uint8_t>& cells,
                              std::vector<uint8_t>& valid,
                              std::string& error) {
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  return run_selected_relate(left, right, nullptr, cells, valid, error) ? 0 : 1;
}

int32_t evaluate_relate_booleans(const GeoArrowColumn& left,
                                 const GeoArrowColumn& right,
                                 const std::array<uint8_t, 9>& requirements,
                                 std::vector<uint8_t>& booleans,
                                 std::vector<uint8_t>& valid,
                                 std::string& error) {
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  return run_selected_relate(
             left, right, requirements.data(), booleans, valid, error)
             ? 0
             : 1;
}

int32_t evaluate_relate_cells(const GeoArrowColumn& left,
                              const GeoArrowColumn& right,
                              std::vector<uint8_t>& cells,
                              std::vector<uint8_t>& valid,
                              std::string& error) {
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  return run_selected_relate(left, right, nullptr, cells, valid, error) ? 0 : 1;
}

#endif  // HAVE_CUDA



#endif  // __CUDACC__

int32_t evaluate_overlay(const WkbColumn& left,
                         const WkbColumn& right,
                         const uint32_t operation,
                         std::vector<std::vector<std::vector<std::vector<double>>>>& polygons,
                         std::vector<uint8_t>& valid,
                         std::vector<uint8_t>& dropped_parts,
                         std::string& error) {
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  return run_overlay(left, right, operation, polygons, valid, dropped_parts, error)
             ? 0
             : 1;
}

int32_t evaluate_overlay(const GeoArrowColumn& left,
                         const GeoArrowColumn& right,
                         const uint32_t operation,
                         std::vector<std::vector<std::vector<std::vector<double>>>>& polygons,
                         std::vector<uint8_t>& valid,
                         std::vector<uint8_t>& dropped_parts,
                         std::string& error) {
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  return run_overlay(left, right, operation, polygons, valid, dropped_parts, error)
             ? 0
             : 1;
}

int32_t evaluate_derive(const WkbColumn& input,
                        const uint32_t operation,
                        const double distance,
                        const uint32_t quadrant_segments,
                        std::vector<std::vector<std::vector<std::vector<double>>>>& polygons,
                        std::vector<uint8_t>& valid,
                        std::string& error) {
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  return run_derive(
             input, operation, distance, quadrant_segments, polygons, valid, error)
             ? 0
             : 1;
}

int32_t evaluate_derive(const GeoArrowColumn& input,
                        const uint32_t operation,
                        const double distance,
                        const uint32_t quadrant_segments,
                        std::vector<std::vector<std::vector<std::vector<double>>>>& polygons,
                        std::vector<uint8_t>& valid,
                        std::string& error) {
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  return run_derive(
             input, operation, distance, quadrant_segments, polygons, valid, error)
             ? 0
             : 1;
}

int32_t evaluate_derive_points(const WkbColumn& input,
                               const uint32_t operation,
                               const uint32_t flags,
                               std::vector<double>& xs,
                               std::vector<double>& ys,
                               std::vector<uint8_t>& valid,
                               std::string& error) {
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  return run_derive_points(input, operation, flags, xs, ys, valid, error) ? 0 : 1;
}

int32_t evaluate_derive_points(const GeoArrowColumn& input,
                               const uint32_t operation,
                               const uint32_t flags,
                               std::vector<double>& xs,
                               std::vector<double>& ys,
                               std::vector<uint8_t>& valid,
                               std::string& error) {
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  return run_derive_points(input, operation, flags, xs, ys, valid, error) ? 0 : 1;
}

int32_t evaluate_derive_lines(
    const WkbColumn& input,
    const uint32_t operation,
    const uint32_t flags,
    std::vector<std::vector<std::vector<double>>>& lines,
    std::vector<uint8_t>& valid,
    std::string& error) {
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  return run_derive_lines(input, operation, flags, lines, valid, error) ? 0 : 1;
}

int32_t evaluate_derive_lines(
    const GeoArrowColumn& input,
    const uint32_t operation,
    const uint32_t flags,
    std::vector<std::vector<std::vector<double>>>& lines,
    std::vector<uint8_t>& valid,
    std::string& error) {
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  return run_derive_lines(input, operation, flags, lines, valid, error) ? 0 : 1;
}

int32_t evaluate_measure(const WkbColumn& input,
                         const uint32_t measure,
                         const uint32_t flags,
                         const uint64_t value_width,
                         std::vector<uint8_t>& values,
                         std::vector<uint8_t>& valid,
                         std::string& error) {
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  return run_measure_unary(input, measure, flags, value_width, values, valid, error)
             ? 0
             : 1;
}

int32_t evaluate_measure(const GeoArrowColumn& input,
                         const uint32_t measure,
                         const uint32_t flags,
                         const uint64_t value_width,
                         std::vector<uint8_t>& values,
                         std::vector<uint8_t>& valid,
                         std::string& error) {
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  return run_measure_unary(input, measure, flags, value_width, values, valid, error)
             ? 0
             : 1;
}


// G2-B seam entry — marshal+pack for TableFunctionExecutionContext. The
// blob lives in the query's RowSetMemoryOwner; the TF adopts it zero-copy.
// CUGEO_PACKED_VERIFY=1: adopt the blob and compare every section against
// the marshal — the pack/adopt round-trip must be byte-exact.
const int8_t* pack_geoarrow_column(const SQLTypeInfo& ti,
                                   const int8_t* col_buf,
                                   int64_t num_rows,
                                   RowSetMemoryOwner* owner) {
  const auto geo_col = flatbuffer_column_to_geoarrow(ti, col_buf, num_rows);
  const size_t size = geoarrow_packed_size(geo_col);
  int8_t* packed = owner->allocate(size);
  geoarrow_pack(geo_col, packed, static_cast<int64_t>(size));
  static const bool verify = [] {
    const char* env = std::getenv("CUGEO_PACKED_VERIFY");
    return env != nullptr && std::string(env) == "1";
  }();
  if (verify) {
    const auto adopted = geoarrow_adopt(packed);
    const bool ok =
        adopted.family == geo_col.family && adopted.depth == geo_col.depth &&
        adopted.rows == geo_col.rows &&
        adopted.coords_size() == geo_col.coords.size() &&
        adopted.validity_size() == geo_col.validity.size() &&
        adopted.empties_size() == geo_col.empties.size() &&
        std::memcmp(adopted.coords_data(),
                    geo_col.coords.data(),
                    geo_col.coords.size() * sizeof(double)) == 0 &&
        std::memcmp(adopted.validity_data(),
                    geo_col.validity.data(),
                    geo_col.validity.size()) == 0 &&
        std::memcmp(adopted.empties_data(),
                    geo_col.empties.data(),
                    geo_col.empties.size()) == 0;
    bool offs_ok = true;
    for (int level = 0; level < geo_col.depth; ++level) {
      offs_ok &= adopted.offsets_size(level) == geo_col.level_offsets[level].size() &&
                 std::memcmp(adopted.offsets_data(level),
                             geo_col.level_offsets[level].data(),
                             geo_col.level_offsets[level].size() * sizeof(int32_t)) == 0;
    }
    if (!ok || !offs_ok) {
      throw std::runtime_error("cuGeo packed column: pack/adopt round-trip mismatch");
    }
  }
  return packed;
}

}  // namespace cugeo_tf_detail
