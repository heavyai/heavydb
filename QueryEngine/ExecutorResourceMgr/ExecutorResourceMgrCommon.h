/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <math.h>
#include <string>

#include "Logger/Logger.h"
#include "QueryEngine/ExecutorDeviceType.h"
#include "Shared/StringTransform.h"

namespace ExecutorResourceMgr_Namespace {

// Type declarations and using aliases
using ChunkKey = std::vector<int>;
using RequestId = size_t;

/**
 * @brief Categorizes an `ExecutorResourceMgrError` so that callers can react to a
 * specific failure mode without pattern-matching on the error message, which is
 * stringified as it is carried between the requesting thread and the resource
 * manager's queue thread.
 *
 * Kinds are assigned by `get_executor_resource_mgr_error_kind`, which must be updated
 * when a kind is added.
 */
enum class ExecutorResourceMgrErrorKind {
  OTHER = 0,
  CPU_RESULT_MEM_TOO_LARGE,
};

class ExecutorResourceMgrError {
 public:
  ExecutorResourceMgrError(
      std::optional<RequestId> const request_id,
      std::string error_msg,
      ExecutorResourceMgrErrorKind error_kind = ExecutorResourceMgrErrorKind::OTHER)
      : request_id_(request_id)
      , error_msg_(std::move(error_msg))
      , error_kind_(error_kind) {}
  std::optional<RequestId> getRequestId() const { return request_id_; }
  std::string getErrorMsg() const { return error_msg_; }
  ExecutorResourceMgrErrorKind getErrorKind() const { return error_kind_; }

 private:
  std::optional<RequestId> request_id_;
  std::string error_msg_;
  ExecutorResourceMgrErrorKind error_kind_;
};

class QueryTimedOutWaitingInQueue : public std::runtime_error {
 public:
  QueryTimedOutWaitingInQueue(const size_t timeout_ms)
      : std::runtime_error("Query exceeded queue timeout threshold " +
                           std::to_string(timeout_ms) + "ms.") {}
};

class QueryNeedsTooMuchBufferPoolMem : public std::runtime_error {
 public:
  QueryNeedsTooMuchBufferPoolMem(const size_t max_buffer_pool_mem,
                                 const size_t requested_buffer_pool_mem,
                                 const ExecutorDeviceType device_type)
      : std::runtime_error(
            "Query requested more " + get_device_type_string(device_type) +
            " buffer pool mem (" + format_num_bytes(requested_buffer_pool_mem) +
            ") than max available for query (" + format_num_bytes(max_buffer_pool_mem) +
            ") in executor resource pool") {}

 private:
  std::string get_device_type_string(const ExecutorDeviceType device_type) {
    switch (device_type) {
      case ExecutorDeviceType::CPU:
        return "CPU";
      case ExecutorDeviceType::GPU:
        return "GPU";
      default:
        UNREACHABLE();
        return "";
    }
  }
};

class QueryNeedsTooManyCpuSlots : public std::runtime_error {
 public:
  QueryNeedsTooManyCpuSlots(const size_t max_cpu_slots, const size_t requested_cpu_slots)
      : std::runtime_error(
            "Query requested more CPU slots (" + std::to_string(requested_cpu_slots) +
            ") than max available for query (" + std::to_string(max_cpu_slots) +
            ") in executor resource pool") {}
};

class QueryNeedsTooManyGpuSlots : public std::runtime_error {
 public:
  QueryNeedsTooManyGpuSlots(const size_t max_gpu_slots, const size_t requested_gpu_slots)
      : std::runtime_error(
            "Query requested more GPU slots (" + std::to_string(requested_gpu_slots) +
            ") than available per query (" + std::to_string(max_gpu_slots) +
            ") in executor resource pool") {}
};

// The opening of every "request exceeds the CPU result memory a query may be granted"
// message. Callers identify the error by type (QueryNeedsTooMuchCpuResultMem), not by
// this text; it is shared so that the messages stay identical, which tests rely on.
inline std::string cpu_result_mem_exceeded_message(
    const size_t max_cpu_result_mem,
    const size_t requested_cpu_result_mem) {
  return "Query requested more CPU result memory (" +
         format_num_bytes(requested_cpu_result_mem) + ") than available per query (" +
         format_num_bytes(max_cpu_result_mem) + ") in executor resource pool";
}

class QueryNeedsTooMuchCpuResultMem : public std::runtime_error {
 public:
  QueryNeedsTooMuchCpuResultMem(const size_t max_cpu_result_mem,
                                const size_t requested_cpu_result_mem)
      : std::runtime_error(cpu_result_mem_exceeded_message(max_cpu_result_mem,
                                                           requested_cpu_result_mem)) {}
  // For a rejection whose text has more in it than the two sizes: a pool error that was
  // wrapped with a prefix, or an explanation that a caller appended.
  explicit QueryNeedsTooMuchCpuResultMem(const std::string& message)
      : std::runtime_error(message) {}
};

/**
 * @brief The `ExecutorResourceMgrErrorKind` for an exception thrown by
 * `ExecutorResourcePool`. All classification happens here, so that adding a kind only
 * requires a case here rather than a new catch clause at every site that wraps pool
 * errors into an `ExecutorResourceMgrError`.
 */
inline ExecutorResourceMgrErrorKind get_executor_resource_mgr_error_kind(
    std::runtime_error const& e) {
  if (dynamic_cast<QueryNeedsTooMuchCpuResultMem const*>(&e)) {
    return ExecutorResourceMgrErrorKind::CPU_RESULT_MEM_TOO_LARGE;
  }
  return ExecutorResourceMgrErrorKind::OTHER;
}

/**
 * @type ResourceType
 * @brief Stores the resource type for a ExecutorResourcePool request
 */
enum class ResourceType {
  CPU_SLOTS = 0,
  GPU_SLOTS = 1,
  CPU_RESULT_MEM = 2,
  GPU_RESULT_MEM = 3,
  CPU_BUFFER_POOL_MEM = 4,
  GPU_BUFFER_POOL_MEM = 5,
  INVALID_TYPE = 6,
  NUM_RESOURCE_TYPES = 6,
};

static constexpr size_t ResourceTypeSize =
    static_cast<size_t>(ResourceType::NUM_RESOURCE_TYPES);

static const char* ResourceTypeStrings[] = {"cpu_slots",
                                            "gpu_slots",
                                            "cpu_result_mem",
                                            "gpu_result_mem",
                                            "cpu_buffer_pool_mem",
                                            "gpu_buffer_pool_mem"};

inline std::string resource_type_to_string(const ResourceType resource_type) {
  return ResourceTypeStrings[static_cast<size_t>(resource_type)];
}

/**
 * @type ResourceSubtype
 * @brief Stores the resource sub-type for a ExecutorResourcePool request
 *
 * The concept of a ResourceSubtype needs to be distinguished from
 * ResourceType as certain categories of resource requests, i.e. buffer
 * pool mem, can be further distinguished by whether the memory
 * is pinned or pageable (i.e. input chunks, which can be evicted, are considered
 * pageable, while kernel result memory is considered pinned as it cannot currently
 * be evicted or deleted during a query).
 *
 * Note that CPU_RESULT_MEM_IN_POOL and CPU_RESULT_MEM both represent kernel result
 * memory, and exactly one of them is in use for a given server configuration:
 * CPU_RESULT_MEM_IN_POOL when result buffers are drawn from the CPU buffer pool
 * (i.e. use-cpu-mem-pool-for-output-buffers), CPU_RESULT_MEM when result memory is
 * tracked as its own independent resource. Result memory drawn from the buffer pool
 * must not share a subtype with PINNED_CPU_BUFFER_POOL_MEM (input chunks), as the
 * two are requested independently and carry separate per-request grant policies.
 */
enum class ResourceSubtype {
  CPU_SLOTS = 0,
  GPU_SLOTS = 1,
  CPU_RESULT_MEM = 2,
  GPU_RESULT_MEM = 3,
  PINNED_CPU_BUFFER_POOL_MEM = 4,
  PAGEABLE_CPU_BUFFER_POOL_MEM = 5,
  PINNED_GPU_BUFFER_POOL_MEM = 6,
  PAGEABLE_GPU_BUFFER_POOL_MEM = 7,
  CPU_RESULT_MEM_IN_POOL = 8,
  INVALID_SUBTYPE = 9,
  NUM_RESOURCE_SUBTYPES = 9,
};

static constexpr size_t ResourceSubtypeSize =
    static_cast<size_t>(ResourceSubtype::NUM_RESOURCE_SUBTYPES);

inline std::string resource_subtype_to_string(const ResourceSubtype resource_subtype) {
  switch (resource_subtype) {
    case ResourceSubtype::CPU_SLOTS:
      return "cpu_slots";
    case ResourceSubtype::GPU_SLOTS:
      return "gpu_slots";
    case ResourceSubtype::CPU_RESULT_MEM:
      return "cpu_result_mem";
    case ResourceSubtype::GPU_RESULT_MEM:
      return "gpu_result_mem";
    case ResourceSubtype::PINNED_CPU_BUFFER_POOL_MEM:
      return "pinned_cpu_buffer_pool_mem";
    case ResourceSubtype::PAGEABLE_CPU_BUFFER_POOL_MEM:
      return "pageable_cpu_buffer_pool_mem";
    case ResourceSubtype::PINNED_GPU_BUFFER_POOL_MEM:
      return "pinned_gpu_buffer_pool_mem";
    case ResourceSubtype::PAGEABLE_GPU_BUFFER_POOL_MEM:
      return "pageable_gpu_buffer_pool_mem";
    case ResourceSubtype::CPU_RESULT_MEM_IN_POOL:
      return "cpu_result_mem_in_pool";
    case ResourceSubtype::INVALID_SUBTYPE:
      return "invalid_type";
    default:
      UNREACHABLE();
      return "invalid_type";
  }
}

struct CPUResultMemResourceType {
  ResourceType resource_type;
  ResourceSubtype resource_subtype;
};

}  // namespace ExecutorResourceMgr_Namespace
