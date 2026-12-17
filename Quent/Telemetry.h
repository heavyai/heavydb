/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

namespace heavydb::telemetry {

enum class PlanKind { Calcite, Native };

struct PlanNode {
  // The key is local to the plan and is never exported.
  uintptr_t key;
  uint64_t id;
  std::string_view type;
  std::vector<uintptr_t> inputs;
};

#ifdef HEAVYDB_ENABLE_QUENT

namespace detail {
struct Operation;
struct Scope;
}  // namespace detail

using Token = std::shared_ptr<const detail::Scope>;
Token capture() noexcept;
void startExecution() noexcept;
bool isCapturing() noexcept;
void addOperatorCounter(const char* name, uint64_t value = 1) noexcept;
void setOperatorLabel(const char* name, const char* value) noexcept;
void recordOperatorOutput(std::optional<uint64_t> rows, uint64_t capacity_bytes) noexcept;
void bindCalciteNode(uintptr_t key, const std::shared_ptr<const void>& node) noexcept;
void inheritCalciteNodes(const std::shared_ptr<const void>& node,
                         const std::vector<const void*>& sources) noexcept;
void recordScanSource(uintptr_t node,
                      uint64_t physical_rows,
                      uint64_t fragments) noexcept;

// Owns the telemetry for a task from actual enqueue until a worker starts it.
class PendingTask {
 public:
  explicit PendingTask(const char* name = nullptr) noexcept;
  ~PendingTask();
  PendingTask(PendingTask&&) noexcept;
  PendingTask& operator=(PendingTask&&) noexcept;

  void enqueue(const char* name) noexcept;
  static std::shared_ptr<PendingTask> shared(const char* name) noexcept;

 private:
  friend class Span;
  std::unique_ptr<detail::Operation> operation_;
};

class Attach {
 public:
  explicit Attach(Token token) noexcept;
  ~Attach();
  Attach(const Attach&) = delete;
  Attach& operator=(const Attach&) = delete;

 private:
  Token previous_;
};

class Server {
 public:
  explicit Server(uint64_t gpu_count = 0) noexcept;
  ~Server();
  Server(const Server&) = delete;
  Server& operator=(const Server&) = delete;
};

class Request {
 public:
  explicit Request(const char* workload, std::string_view nonce = {}) noexcept;
  ~Request();
  Request(const Request&) = delete;
  Request& operator=(const Request&) = delete;

 private:
  Token previous_;
  bool attached_{false};
};

// Publishes a relational plan and associates operations in this scope with its nodes.
class Plan {
 public:
  Plan() noexcept = default;
  ~Plan();
  Plan(const Plan&) = delete;
  Plan& operator=(const Plan&) = delete;

  explicit operator bool() const noexcept { return previous_ != nullptr; }
  void declare(std::string_view name,
               const std::vector<PlanNode>& nodes,
               PlanKind kind = PlanKind::Native) noexcept;

 private:
  Token previous_;
};

class Span {
 public:
  explicit Span(const char* name,
                uint64_t input_bytes = 0,
                std::optional<uintptr_t> plan_node = std::nullopt) noexcept;
  explicit Span(PendingTask* pending) noexcept;
  ~Span();
  Span(const Span&) = delete;
  Span& operator=(const Span&) = delete;

  explicit operator bool() const noexcept { return operation_ != nullptr; }
  void count(const char* name, uint64_t value) noexcept;
  void label(const char* name, const char* value) noexcept;
  void attributeDurationToOperator(const char* counter) noexcept;

 private:
  std::unique_ptr<detail::Operation> operation_;
};

void renderCompleted(uint32_t width,
                     uint32_t height,
                     uint64_t png_bytes,
                     uint64_t execution_ms,
                     uint64_t render_ms) noexcept;

#else

struct Token {};
inline Token capture() noexcept {
  return {};
}
inline void startExecution() noexcept {}
inline bool isCapturing() noexcept {
  return false;
}
inline void addOperatorCounter(const char*, uint64_t = 1) noexcept {}
inline void setOperatorLabel(const char*, const char*) noexcept {}
inline void recordOperatorOutput(std::optional<uint64_t>, uint64_t) noexcept {}
inline void bindCalciteNode(uintptr_t, const std::shared_ptr<const void>&) noexcept {}
inline void inheritCalciteNodes(const std::shared_ptr<const void>&,
                                const std::vector<const void*>&) noexcept {}
inline void recordScanSource(uintptr_t, uint64_t, uint64_t) noexcept {}
struct PendingTask {
  explicit PendingTask(const char* = nullptr) noexcept {}
  void enqueue(const char*) noexcept {}
  static std::shared_ptr<PendingTask> shared(const char*) noexcept { return {}; }
};
struct Attach {
  explicit Attach(Token) noexcept {}
};
struct Server {
  explicit Server(uint64_t = 0) noexcept {}
};
struct Request {
  explicit Request(const char*, std::string_view = {}) noexcept {}
};
struct Plan {
  Plan() noexcept {}
  explicit operator bool() const noexcept { return false; }
  void declare(std::string_view,
               const std::vector<PlanNode>&,
               PlanKind = PlanKind::Native) noexcept {}
};
struct Span {
  explicit Span(const char*,
                uint64_t = 0,
                std::optional<uintptr_t> = std::nullopt) noexcept {}
  explicit Span(PendingTask*) noexcept {}
  explicit operator bool() const noexcept { return false; }
  void count(const char*, uint64_t) noexcept {}
  void label(const char*, const char*) noexcept {}
  void attributeDurationToOperator(const char*) noexcept {}
};
inline void renderCompleted(uint32_t, uint32_t, uint64_t, uint64_t, uint64_t) noexcept {}

#endif

}  // namespace heavydb::telemetry
