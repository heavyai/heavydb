/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "Telemetry.h"

#include "Resources.h"

#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>

#include "ResourceCapture.h"
#include "ResourceSampler.h"
#include "heavydb-quent/gen/quent.hpp"

namespace heavydb::telemetry {
namespace detail {

struct Runtime {
  quent::Context context;
  quent::Handle<quent::Engine> engine;
  quent::Handle<quent::Worker> worker;
  quent::Handle<quent::TaskExecutor> executor;
  std::atomic<uint64_t> next_request{0};
  std::jthread resource_sampler;

  std::unique_ptr<ResourceCapture> resources;

  void sampleResources(const std::vector<std::string>& gpu_uuids, PoolProbe pools) {
    const auto period = resourcePeriod();
    if (period.count() == 0 || resource_sampler.joinable()) {
      return;
    }
    resource_sampler = std::jthread(
        [this, period, gpu_uuids, pools = std::move(pools)](std::stop_token stop) {
          try {
            Nvml nvml(gpu_uuids);
            auto host = resources->device("HeavyDB CPU and host memory");
            std::vector<SampledDevice> gpus;
            gpus.reserve(gpu_uuids.size());
            for (size_t i = 0; i < gpu_uuids.size(); ++i) {
              gpus.push_back(resources->device("GPU " + std::to_string(i), i, gpu_uuids[i]));
            }
            std::condition_variable_any wake;
            std::mutex mutex;
            while (!stop.stop_requested()) {
              const auto next_sample = std::chrono::steady_clock::now() + period;
              resources->observe(host, sampleProcess());
              for (size_t i = 0; i < gpus.size(); ++i) {
                resources->observe(gpus[i], nvml.sample(i));
              }
              if (pools) {
                for (const auto& pool : pools()) {
                  if (pool.device < 0) {
                    resources->observePool(host, pool);
                  } else if (static_cast<size_t>(pool.device) < gpus.size()) {
                    resources->observePool(gpus[pool.device], pool);
                  }
                }
              }
              std::unique_lock lock(mutex);
              // NVML can take longer than one interval on a multi-GPU host.
              const auto resume =
                  std::max(next_sample, std::chrono::steady_clock::now() + period / 2);
              wake.wait_until(lock, stop, resume, [] { return false; });
            }
          } catch (...) {
          }
        });
  }

  Runtime(const char* directory, uint64_t gpu_count)
      : context(quent::Context::ndjson(directory))
      , engine(context.engine_observer()->handle())
      , worker(context.worker_observer()->handle())
      , executor(context.task_executor_observer()->handle()) {
    const char* label = std::getenv("HEAVYDB_QUENT_RUN_LABEL");
    engine.init(
        {.implementation = {.name = "HeavyDB",
                            .version = HEAVYDB_QUENT_REVISION,
                            .custom_attributes = {}},
         .instance_name = label && *label ? std::string(label) : "HeavyDB",
         .configuration = {.workers = 1,
                           .threads_per_worker = std::thread::hardware_concurrency(),
                           .gpus_per_worker = gpu_count,
                           .num_workloads = 0,
                           .num_queries = 0}});
    worker.init({.parent_engine_id = engine.id(), .instance_name = "HeavyDB worker"});
    executor.declaration({.instance_name = "Process threads", .worker_id = worker.id()});
    resources = std::make_unique<ResourceCapture>(context, worker.id());
  }

  ~Runtime() {
    stopResources();
    try {
      worker.exit();
      engine.exit();
    } catch (...) {
    }
  }

  void stopResources() {
    if (resource_sampler.joinable()) {
      resource_sampler.request_stop();
      resource_sampler.join();
    }
  }
};

using Planning = quent::FsmHandle<quent::Query, quent::query_state::Planning>;
using Executing = quent::FsmHandle<quent::Query, quent::query_state::Executing>;

using PlanId = quent::plan::PlanId;
using OperatorId = quent::operator_::OperatorId;
using PortId = quent::port::PortId;
using ActivityId = quent::activity::ActivityId;
using Clock = std::chrono::steady_clock;

uint64_t nanosSince(Clock::time_point start) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start)
      .count();
}

struct OutputMetrics {
  uint64_t samples{0};
  uint64_t row_samples{0};
  uint64_t rows{0};
  uint64_t max_capacity_bytes{0};

  void append(quent::DynamicAttributes& attrs, bool upstream) const {
    attrs.add(upstream ? "upstream_output_samples" : "output_samples", samples);
    attrs.add(
        upstream ? "upstream_max_buffer_capacity_bytes" : "max_buffer_capacity_bytes",
        max_capacity_bytes);
    if (row_samples) {
      attrs.add(upstream ? "upstream_output_rows" : "output_rows", rows);
      attrs.add(upstream ? "upstream_row_count_samples" : "row_count_samples",
                row_samples);
    }
  }
};

struct ScanSource {
  uint64_t physical_rows;
  uint64_t fragments;

  void append(quent::DynamicAttributes& attrs, bool upstream) const {
    attrs.add(upstream ? "upstream_source_physical_rows" : "source_physical_rows",
              physical_rows);
    attrs.add(upstream ? "upstream_source_fragments" : "source_fragments", fragments);
  }
};

struct NodeMetrics {
  OperatorId op;
  PortId output;
  std::vector<std::pair<PortId, uintptr_t>> inputs;
  std::map<std::string, uint64_t, std::less<>> counters;
  std::map<std::string, std::string, std::less<>> labels;
  OutputMetrics produced;
  std::optional<ScanSource> scan;

  void add(const char* name, uint64_t value) {
    if (auto found = counters.find(name); found != counters.end()) {
      found->second += value;
    } else {
      counters.emplace(name, value);
    }
  }
};

struct RelationalPlan {
  PlanId id;
  std::shared_ptr<Runtime> runtime;
  std::unordered_map<uintptr_t, NodeMetrics> nodes;
  std::mutex mutex;

  RelationalPlan(PlanId id, std::shared_ptr<Runtime> runtime)
      : id(id), runtime(std::move(runtime)) {}

  // A trace can retain this plan on several worker threads. Emit one completed
  // summary per operator and port after the last worker releases its reference.
  ~RelationalPlan() {
    try {
      auto op_observer = runtime->context.operator_observer();
      auto port_observer = runtime->context.port_observer();
      for (const auto& [key, node] : nodes) {
        if (!node.counters.empty() || !node.labels.empty() || node.produced.samples ||
            node.scan) {
          quent::DynamicAttributes attrs;
          for (const auto& [name, value] : node.counters) {
            attrs.add(name, value);
          }
          for (const auto& [name, value] : node.labels) {
            attrs.add(name, value);
          }
          if (node.produced.samples) {
            node.produced.append(attrs, false);
          }
          if (node.scan) {
            node.scan->append(attrs, false);
          }
          op_observer->handle(node.op).statistics(
              {.custom_attributes = std::move(attrs)});
        }
        if (node.produced.samples || node.scan) {
          quent::DynamicAttributes output;
          if (node.produced.samples) {
            node.produced.append(output, false);
          }
          if (node.scan) {
            node.scan->append(output, false);
          }
          port_observer->handle(node.output)
              .statistics({.custom_attributes = std::move(output)});
        }
        for (const auto& [port, producer] : node.inputs) {
          const auto& upstream = nodes.at(producer);
          if (upstream.produced.samples || upstream.scan) {
            quent::DynamicAttributes input;
            if (upstream.produced.samples) {
              upstream.produced.append(input, true);
            }
            if (upstream.scan) {
              upstream.scan->append(input, true);
            }
            port_observer->handle(port).statistics(
                {.custom_attributes = std::move(input)});
          }
        }
      }
    } catch (...) {
    }
  }
};

struct CalciteLineage {
  std::weak_ptr<const void> native_node;
  PlanId plan;
  std::vector<OperatorId> operators;
};

struct Trace {
  std::shared_ptr<Runtime> runtime;
  std::optional<Planning> planning;
  std::optional<Executing> executing;
  const quent::query::QueryId query_id;
  std::mutex query_mutex;
  std::mutex plan_mutex;
  std::optional<PlanId> root_plan;
  std::unordered_map<const void*, CalciteLineage> lineage;

  Trace(std::shared_ptr<Runtime> owner, const char* workload, std::string_view nonce)
      : runtime(std::move(owner))
      , planning(startQuery(*runtime, workload, nonce))
      , query_id(planning->id()) {}

  ~Trace() {
    try {
      if (!root_plan) {
        runtime->context.plan_observer()->handle().declaration(
            {.parent = {.query_id = query_id, .plan_id = std::nullopt},
             .instance_name = "No relational plan",
             .edges = {},
             .worker_id = runtime->worker.id()});
      }
      startExecution();
      if (executing) {
        std::move(*executing).done();
      }
    } catch (...) {
    }
  }

  void startExecution() {
    std::lock_guard<std::mutex> lock(query_mutex);
    if (planning) {
      // Consume the planning handle once even when two workers reach this boundary.
      auto start = std::exchange(planning, std::nullopt);
      executing.emplace(std::move(*start).executing());
    }
  }

  // Call under plan_mutex. The weak reference disambiguates addresses reused by
  // optimizer nodes or by a later Calcite plan built in the same request.
  const CalciteLineage* sourcesOf(const void* node) const {
    const auto found = lineage.find(node);
    return found != lineage.end() && !found->second.native_node.expired() ? &found->second
                                                                          : nullptr;
  }

  void declareRelationalPlan(quent::Handle<quent::Plan>& plan,
                             std::string_view name,
                             std::vector<quent::records::Edge> edges,
                             std::optional<PlanId> parent) {
    std::lock_guard<std::mutex> lock(plan_mutex);
    plan.declaration(
        {.parent = {.query_id = query_id, .plan_id = parent ? parent : root_plan},
         .instance_name = std::string(name),
         .edges = std::move(edges),
         .worker_id = runtime->worker.id()});
    if (!root_plan) {
      root_plan = plan.id();
    }
  }

  static Planning startQuery(Runtime& runtime,
                             const char* workload,
                             std::string_view nonce) {
    const auto sequence = runtime.next_request.fetch_add(1, std::memory_order_relaxed);
    std::string name = std::string(workload) + " " + std::to_string(sequence + 1);
    uint64_t query_index = sequence;
    // Only consume the numeric benchmark nonce. Client-provided SQL and arbitrary
    // nonce strings must stay out of telemetry.
    constexpr std::string_view prefix = "quent-tpch-q";
    if (nonce.size() == prefix.size() + 2 && nonce.substr(0, prefix.size()) == prefix) {
      const auto digits = nonce.substr(prefix.size());
      unsigned number = 0;
      const auto result = std::from_chars(digits.begin(), digits.end(), number);
      if (result.ptr == digits.end() && result.ec == std::errc{} && number >= 1 &&
          number <= 22) {
        workload = "TPC-H";
        query_index = number;
        name = "TPC-H Q" + std::string(digits);
      }
    }
    auto query = runtime.context.query_observer()->handle();
    return std::move(query)
        .init({.instance_name = name,
               .engine_id = runtime.engine.id(),
               .workload = workload,
               .query_index = query_index})
        .planning();
  }
};

struct Scope {
  std::shared_ptr<Trace> trace;
  std::optional<ActivityId> parent;
  std::shared_ptr<RelationalPlan> plan;
  std::optional<uintptr_t> node;
};

using QueuedHandle = quent::FsmHandle<quent::Task, quent::task_state::Queueing>;
using TaskHandle = quent::FsmHandle<quent::Task, quent::task_state::Computing>;

quent::EntityId<quent::TaskExecutorThread> threadId(
    const std::shared_ptr<Runtime>& runtime) {
  struct ThreadResource {
    std::weak_ptr<Runtime> runtime;
    std::optional<quent::EntityId<quent::TaskExecutorThread>> id;
  };
  thread_local ThreadResource thread;
  if (thread.runtime.lock() != runtime) {
    auto handle = runtime->context.task_executor_thread_observer()->handle();
    handle.declaration({.instance_name = "TID " + std::to_string(gettid()),
                        .task_executor_id = runtime->executor.id()});
    thread.id = handle.id();
    thread.runtime = runtime;
  }
  return *thread.id;
}

struct Operation {
  const Token owner;
  Token previous;
  const char* name;
  const uint64_t input_bytes;
  const std::optional<uintptr_t> plan_node;
  const std::optional<uintptr_t> attributed_node;
  const bool scheduled;
  const char* duration_counter{nullptr};
  quent::Handle<quent::Activity> activity;
  std::optional<OperatorId> operator_id;
  std::optional<QueuedHandle> queued;
  std::optional<TaskHandle> running;
  quent::DynamicAttributes counters;
  Clock::time_point enqueued;
  uint64_t enqueued_at_ns;
  std::optional<Clock::time_point> started;
  std::optional<uint64_t> started_at_ns;
  uint32_t thread_id;
  int exceptions{0};

  static uint64_t wallTimeNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
  }

  Operation(Token parent,
            const char* name,
            uint64_t input_bytes,
            std::optional<uintptr_t> plan_node,
            bool scheduled)
      : owner(std::move(parent))
      , name(name)
      , input_bytes(input_bytes)
      , plan_node(plan_node)
      , attributed_node(plan_node ? plan_node : owner->node)
      , scheduled(scheduled)
      , activity(owner->trace->runtime->context.activity_observer()->handle())
      , enqueued(Clock::now())
      , enqueued_at_ns(wallTimeNs())
      , thread_id(gettid()) {
    if (attributed_node && owner->plan) {
      const auto& nodes = owner->plan->nodes;
      if (const auto it = nodes.find(*attributed_node); it != nodes.end()) {
        operator_id = it->second.op;
      }
    }
    // The task FSM describes work scheduled on a real operator or execution of
    // that operator itself. Timing scopes within the work are recorded as activities.
    if (operator_id && (scheduled || plan_node)) {
      auto task = owner->trace->runtime->context.task_observer()->handle();
      queued.emplace(
          std::move(task).queueing({.instance_name = name, .operator_id = *operator_id}));
    }
    if (input_bytes) {
      counters.add("input_bytes", input_bytes);
    }
  }

  void start() {
    started = Clock::now();
    started_at_ns = wallTimeNs();
    thread_id = gettid();
    exceptions = std::uncaught_exceptions();
    if (scheduled) {
      counters.add(
          "queue_time_ns",
          static_cast<uint64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(*started - enqueued)
                  .count()));
    }
    if (queued) {
      const auto thread = threadId(owner->trace->runtime);
      auto pending = std::exchange(queued, std::nullopt);
      running.emplace(std::move(*pending)
                          .allocating({.use_thread = {.target = thread, .data = {}}})
                          .computing({.instance_name = name,
                                      .input_bytes = input_bytes,
                                      .use_thread = {.target = thread, .data = {}},
                                      .use_host_memory = std::nullopt,
                                      .use_gpu_memory = std::nullopt}));
    }
  }

  ~Operation() {
    try {
      const bool failed = started && std::uncaught_exceptions() > exceptions;
      const auto elapsed = started ? nanosSince(*started) : nanosSince(enqueued);
      if (running) {
        std::move(*running).exit();
      } else if (queued) {
        std::move(*queued).exit();
      }
      if (started) {
        counters.add("wall_time_ns", elapsed);
      } else if (scheduled) {
        counters.add("queue_time_ns", elapsed);
      }
      counters.add("outcome",
                   std::string(!started ? "cancelled"
                               : failed ? "error"
                                        : "ok"));
      activity.completed(
          {.query_id = owner->trace->query_id,
           .operator_id = operator_id,
           .parent_activity_id = owner->parent,
           .instance_name = name,
           .queued_at_ns = scheduled ? std::optional{enqueued_at_ns} : std::nullopt,
           .started_at_ns = started_at_ns,
           .finished_at_ns = started_at_ns.value_or(enqueued_at_ns) + elapsed,
           .thread_id = thread_id,
           .custom_attributes = std::move(counters)});
      if (started && attributed_node && owner->plan && (plan_node || duration_counter)) {
        auto& plan = *owner->plan;
        const std::lock_guard<std::mutex> lock(plan.mutex);
        if (auto node = plan.nodes.find(*attributed_node); node != plan.nodes.end()) {
          if (plan_node) {
            node->second.add("wall_time_ns", elapsed);
            node->second.add("executions", 1);
            if (failed) {
              node->second.add("failures", 1);
            }
          }
          if (duration_counter) {
            node->second.add(duration_counter, elapsed);
          }
        }
      }
    } catch (...) {
    }
  }
};

}  // namespace detail

namespace {
std::shared_ptr<detail::Runtime> active_runtime;
thread_local Token current_scope;
}  // namespace

Token capture() noexcept {
  return current_scope;
}

bool isCapturing() noexcept {
  return static_cast<bool>(current_scope);
}

void startExecution() noexcept {
  if (current_scope) {
    try {
      current_scope->trace->startExecution();
    } catch (...) {
    }
  }
}

Attach::Attach(Token token) noexcept
    : previous_(std::exchange(current_scope, std::move(token))) {}

Attach::~Attach() {
  current_scope = std::move(previous_);
}

Server::Server(uint64_t gpu_count) noexcept {
  const char* directory = std::getenv("HEAVYDB_QUENT_DIR");
  if (!directory || !*directory) {
    return;
  }
  try {
    std::atomic_store(&active_runtime, std::make_shared<detail::Runtime>(directory, gpu_count));
  } catch (const std::exception& error) {
    std::fprintf(stderr, "Could not start HeavyDB Quent export: %s\n", error.what());
  } catch (...) {
    std::fprintf(stderr, "Could not start HeavyDB Quent export\n");
  }
}

Server::~Server() {
  auto runtime =
      std::atomic_exchange(&active_runtime, std::shared_ptr<detail::Runtime>{});
  if (runtime) {
    runtime->stopResources();
  }
}

bool resourcesEnabled() noexcept {
  return std::atomic_load(&active_runtime) != nullptr;
}

void startResourceSampling(const std::vector<std::string>& gpu_uuids,
                           PoolProbe pools) noexcept {
  try {
    if (auto runtime = std::atomic_load(&active_runtime)) {
      runtime->sampleResources(gpu_uuids, std::move(pools));
    }
  } catch (...) {
  }
}

void recordMovement(const char* kind,
                    const char* source,
                    const char* destination,
                    uint64_t bytes,
                    int source_device,
                    int destination_device) noexcept {
  if (bytes == 0) {
    return;
  }
  try {
    auto runtime =
        current_scope ? current_scope->trace->runtime : std::atomic_load(&active_runtime);
    if (!runtime) {
      return;
    }
    std::optional<detail::OperatorId> op;
    if (current_scope && current_scope->plan && current_scope->node) {
      const auto& nodes = current_scope->plan->nodes;
      if (const auto found = nodes.find(*current_scope->node); found != nodes.end()) {
        op = found->second.op;
      }
    }
    runtime->resources->movement(
        kind,
        source,
        destination,
        bytes,
        source_device,
        destination_device,
        current_scope ? std::optional{current_scope->trace->query_id} : std::nullopt,
        op);
  } catch (...) {
  }
}

Request::Request(const char* workload, std::string_view nonce) noexcept {
  try {
    if (current_scope) {
      return;
    }
    auto runtime = std::atomic_load(&active_runtime);
    if (runtime) {
      auto trace = std::make_shared<detail::Trace>(std::move(runtime), workload, nonce);
      auto scope = std::make_shared<detail::Scope>(
          detail::Scope{std::move(trace), std::nullopt, nullptr, std::nullopt});
      previous_ = std::exchange(current_scope, std::move(scope));
      attached_ = true;
    }
  } catch (...) {
  }
}

Request::~Request() {
  if (attached_) {
    current_scope = std::move(previous_);
  }
}

Plan::~Plan() {
  if (previous_) {
    current_scope = std::move(previous_);
  }
}

void Plan::declare(std::string_view name,
                   const std::vector<PlanNode>& nodes,
                   PlanKind kind) noexcept {
  if (!current_scope || previous_ || nodes.empty()) {
    return;
  }

  try {
    auto& trace = *current_scope->trace;
    auto& context = trace.runtime->context;
    auto plan = context.plan_observer()->handle();
    auto relational_plan =
        std::make_shared<detail::RelationalPlan>(plan.id(), trace.runtime);
    auto& plan_nodes = relational_plan->nodes;
    plan_nodes.reserve(nodes.size());
    auto parent =
        current_scope->plan ? std::optional{current_scope->plan->id} : std::nullopt;
    {
      const std::lock_guard<std::mutex> lock(trace.plan_mutex);
      bool found_calcite_parent = false;
      for (const auto& node : nodes) {
        auto op = context.operator_observer()->handle();
        quent::DynamicAttributes attrs;
        attrs.add("rel_id", node.id);
        std::vector<detail::OperatorId> sources;
        if (kind == PlanKind::Native) {
          if (const auto* lineage =
                  trace.sourcesOf(reinterpret_cast<const void*>(node.key))) {
            sources = lineage->operators;
            if (!found_calcite_parent) {
              parent = lineage->plan;
              found_calcite_parent = true;
            }
          }
        }
        op.declaration(
            {.plan_id = plan.id(),
             .parent_operator_ids = std::move(sources),
             .instance_name = std::string(node.type) + " #" + std::to_string(node.id),
             .type_name = std::string(node.type),
             .custom_attributes = std::move(attrs)});
        auto port = context.port_observer()->handle();
        port.declaration({.operator_id = op.id(), .instance_name = "Output"});
        plan_nodes.emplace(node.key,
                           detail::NodeMetrics{op.id(), port.id(), {}, {}, {}, {}, {}});
      }
    }

    std::vector<quent::records::Edge> edges;
    for (const auto& node : nodes) {
      auto& consumer = plan_nodes.at(node.key);
      for (size_t i = 0; i < node.inputs.size(); ++i) {
        auto port = context.port_observer()->handle();
        port.declaration({.operator_id = consumer.op,
                          .instance_name = "Input " + std::to_string(i + 1)});
        const auto producer = node.inputs[i];
        consumer.inputs.emplace_back(port.id(), producer);
        edges.push_back({.source = plan_nodes.at(producer).output, .target = port.id()});
      }
    }

    auto scope = std::make_shared<detail::Scope>(detail::Scope{current_scope->trace,
                                                               current_scope->parent,
                                                               std::move(relational_plan),
                                                               std::nullopt});
    trace.declareRelationalPlan(plan, name, std::move(edges), parent);
    previous_ = std::exchange(current_scope, std::move(scope));
  } catch (...) {
  }
}

PendingTask::PendingTask(const char* name) noexcept {
  if (name) {
    enqueue(name);
  }
}

PendingTask::~PendingTask() = default;
PendingTask::PendingTask(PendingTask&&) noexcept = default;
PendingTask& PendingTask::operator=(PendingTask&&) noexcept = default;

void PendingTask::enqueue(const char* name) noexcept {
  if (current_scope) {
    try {
      operation_ =
          std::make_unique<detail::Operation>(current_scope, name, 0, std::nullopt, true);
    } catch (...) {
    }
  }
}

std::shared_ptr<PendingTask> PendingTask::shared(const char* name) noexcept {
  if (current_scope) {
    try {
      return std::make_shared<PendingTask>(name);
    } catch (...) {
    }
  }
  return {};
}

Span::Span(const char* name,
           uint64_t input_bytes,
           std::optional<uintptr_t> plan_node) noexcept {
  if (current_scope) {
    try {
      auto operation = std::make_unique<detail::Operation>(
          current_scope, name, input_bytes, plan_node, false);
      auto scope = std::make_shared<detail::Scope>(
          detail::Scope{current_scope->trace,
                        operation->activity.id(),
                        current_scope->plan,
                        plan_node ? plan_node : current_scope->node});
      operation->start();
      operation->previous = std::exchange(current_scope, std::move(scope));
      operation_ = std::move(operation);
    } catch (...) {
    }
  }
}

Span::Span(PendingTask* pending) noexcept {
  if (!pending || !pending->operation_) {
    return;
  }
  try {
    auto operation = std::move(pending->operation_);
    const auto& owner = operation->owner;
    auto scope = std::make_shared<detail::Scope>(
        detail::Scope{owner->trace, operation->activity.id(), owner->plan, owner->node});
    operation->start();
    operation->previous = std::exchange(current_scope, std::move(scope));
    operation_ = std::move(operation);
  } catch (...) {
  }
}

void Span::attributeDurationToOperator(const char* counter) noexcept {
  if (operation_) {
    operation_->duration_counter = counter;
  }
}

Span::~Span() {
  if (operation_) {
    current_scope = std::move(operation_->previous);
  }
}

namespace {

template <typename Function>
void withNode(std::optional<uintptr_t> key, Function&& update) noexcept {
  if (!current_scope || !current_scope->plan || !key) {
    return;
  }
  try {
    auto& plan = *current_scope->plan;
    const std::lock_guard<std::mutex> lock(plan.mutex);
    if (auto node = plan.nodes.find(*key); node != plan.nodes.end()) {
      update(node->second);
    }
  } catch (...) {
  }
}

template <typename Function>
void withCurrentNode(Function&& update) noexcept {
  if (current_scope) {
    withNode(current_scope->node, std::forward<Function>(update));
  }
}

}  // namespace

void addOperatorCounter(const char* name, uint64_t value) noexcept {
  withCurrentNode([&](auto& node) { node.add(name, value); });
}

void setOperatorLabel(const char* name, const char* value) noexcept {
  withCurrentNode([&](auto& node) { node.labels.insert_or_assign(name, value); });
}

void recordOperatorOutput(std::optional<uint64_t> rows,
                          uint64_t capacity_bytes) noexcept {
  withCurrentNode([&](auto& node) {
    auto& output = node.produced;
    ++output.samples;
    output.max_capacity_bytes = std::max(output.max_capacity_bytes, capacity_bytes);
    if (rows) {
      output.rows += *rows;
      ++output.row_samples;
    }
  });
}

void bindCalciteNode(uintptr_t key, const std::shared_ptr<const void>& node) noexcept {
  if (!current_scope || !current_scope->plan) {
    return;
  }
  try {
    auto& trace = *current_scope->trace;
    auto& plan = *current_scope->plan;
    const auto calcite = plan.nodes.find(key);
    if (calcite == plan.nodes.end()) {
      return;
    }
    const std::lock_guard<std::mutex> lock(trace.plan_mutex);
    trace.lineage.insert_or_assign(
        node.get(), detail::CalciteLineage{node, plan.id, {calcite->second.op}});
  } catch (...) {
  }
}

void inheritCalciteNodes(const std::shared_ptr<const void>& node,
                         const std::vector<const void*>& sources) noexcept {
  if (!current_scope) {
    return;
  }
  try {
    auto& trace = *current_scope->trace;
    const std::lock_guard<std::mutex> lock(trace.plan_mutex);
    std::optional<detail::CalciteLineage> combined;
    for (const auto* source : sources) {
      if (const auto* lineage = trace.sourcesOf(source)) {
        if (!combined) {
          combined = detail::CalciteLineage{node, lineage->plan, {}};
        }
        for (const auto& op : lineage->operators) {
          auto& operators = combined->operators;
          if (std::find(operators.begin(), operators.end(), op) == operators.end()) {
            operators.push_back(op);
          }
        }
      }
    }
    if (combined) {
      trace.lineage.insert_or_assign(node.get(), std::move(*combined));
    }
  } catch (...) {
  }
}

void recordScanSource(uintptr_t node,
                      uint64_t physical_rows,
                      uint64_t fragments) noexcept {
  withNode(node, [&](auto& metrics) {
    metrics.scan = detail::ScanSource{physical_rows, fragments};
  });
}

void Span::count(const char* name, uint64_t value) noexcept {
  if (operation_) {
    try {
      operation_->counters.add(name, value);
    } catch (...) {
    }
  }
}

void Span::label(const char* name, const char* value) noexcept {
  if (operation_) {
    try {
      operation_->counters.add(name, std::string(value));
    } catch (...) {
    }
  }
}

void renderCompleted(uint32_t width,
                     uint32_t height,
                     uint64_t png_bytes,
                     uint64_t execution_ms,
                     uint64_t render_ms) noexcept {
  if (current_scope) {
    try {
      auto& trace = *current_scope->trace;
      trace.runtime->context.render_request_observer()->handle().completed(
          {.query_id = trace.query_id,
           .width_px = width,
           .height_px = height,
           .png_bytes = png_bytes,
           .execution_ms = execution_ms,
           .render_ms = render_ms});
    } catch (...) {
    }
  }
}

}  // namespace heavydb::telemetry
