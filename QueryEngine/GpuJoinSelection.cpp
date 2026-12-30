/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "GpuJoinSelection.h"

bool g_enable_gpu_join_selection{false};

#ifdef HAVE_CUDA

#include <tbb/parallel_for.h>
#include <algorithm>
#include <atomic>
#include <future>
#include <map>
#include <optional>
#include <unordered_set>
#include "Catalog/Catalog.h"
#include "ColumnFetcher.h"
#include "DataMgr/Allocators/CudaAllocator.h"
#include "DataMgr/BufferMgr/BufferMgr.h"
#include "Descriptors/RelAlgExecutionDescriptor.h"
#include "ErrorHandling.h"
#include "Execute.h"
#include "ExpressionRange.h"
#include "GpuJoinSelectionKernels.h"
#include "InputMetadata.h"
#include "RelAlgDag.h"
#include "RelAlgExecutionUnit.h"
#include "Shared/scope.h"
#include "StringDictionary/StringDictionaryProxy.h"
#include "ThriftHandler/CommandLineOptions.h"

namespace gpu_join_selection {

struct Plan {
  const RelCompound* source;
  const RelCompound* target;
  shared::TableKey probe;
  int key;
  int date;
  int32_t lower;
  int32_t upper;
};

namespace {
const RelScan* stored(const RelAlgNode* node) {
  auto scan = dynamic_cast<const RelScan*>(node);
  if (!scan)
    return nullptr;
  const auto* td = scan->getTableDescriptor();
  if (!td || td->isView || td->isForeignTable() || td->isTemporaryTable() ||
      td->nShards || td->tableId <= 0 || td->shard >= 0 || !td->storageType.empty())
    return nullptr;
  return scan;
}

const ColumnDescriptor* column(const RelScan* scan, const RexInput* input) {
  if (!input || input->getSourceNode() != scan || input->getIndex() >= scan->size())
    return nullptr;
  auto* cd = scan->getCatalog().getMetadataForColumnBySpi(
      scan->getTableDescriptor()->tableId, input->getIndex() + 1);
  return cd && !cd->isVirtualCol && !cd->isSystemCol ? cd : nullptr;
}

const ColumnDescriptor* key_column(const RelScan* scan, const RexInput* input) {
  auto* cd = column(scan, input);
  return cd && cd->columnType.get_type() == kBIGINT &&
                 cd->columnType.get_compression() == kENCODING_NONE &&
                 cd->columnType.get_notnull()
             ? cd
             : nullptr;
}

// A direct inner equality is necessary for every output row. Do not infer
// anything from an OR branch, a cast, or a predicate on a nullable join side.
struct Chain {
  const RelScan* scan{};
  const RexInput* key{};
  const ColumnDescriptor* date{};
  std::optional<int32_t> lower, upper;
};

// Packed keys need not retain the physical order of the original DISTINCT.
// Never let a recycled row ordinal address payloads in this projection.
bool membership_only(const RaExecutionSequence& seq,
                     const RelCompound* source,
                     const RelCompound* mid) {
  std::unordered_set<const RelAlgNode*> visited;
  std::vector<const RelAlgNode*> todo;
  for (size_t i = 0; i < seq.size(); ++i)
    todo.push_back(seq.getDescriptor(i)->getBody());
  size_t uses = 0;
  while (!todo.empty()) {
    const auto* node = todo.back();
    todo.pop_back();
    if (!visited.insert(node).second)
      continue;
    for (size_t i = 0; i < node->inputCount(); ++i) {
      auto* input = node->getInput(i);
      if (input == source && (node != mid->getInput(0) || ++uses != 1))
        return false;
      todo.push_back(input);
    }
  }
  for (size_t i = 0; i < mid->getScalarSourcesSize(); ++i) {
    const auto* scalar = mid->getScalarSource(i);
    if (dynamic_cast<const RexRef*>(scalar))
      continue;
    const auto* input = dynamic_cast<const RexInput*>(scalar);
    if (!input || input->getSourceNode() == source)
      return false;
  }
  return uses == 1;
}

bool conjuncts(const RexScalar* expr,
               const RelAlgNode* build,
               size_t index,
               Chain& chain) {
  auto op = dynamic_cast<const RexOperator*>(expr);
  if (!op)
    return false;
  if (op->getOperator() == kAND) {
    for (size_t i = 0; i < op->size(); ++i)
      if (!conjuncts(op->getOperand(i), build, index, chain))
        return false;
    return true;
  }
  if (op->size() != 2)
    return false;
  auto* a = dynamic_cast<const RexInput*>(op->getOperand(0));
  auto* b = dynamic_cast<const RexInput*>(op->getOperand(1));
  if (!a)
    return false;
  if (op->getOperator() == kEQ && b) {
    if (a->getSourceNode() == build)
      std::swap(a, b);
    if (b->getSourceNode() == build && b->getIndex() == index &&
        key_column(chain.scan, a)) {
      chain.key = a;
    }
    return true;
  }
  auto* date = column(chain.scan, a);
  auto* bound = dynamic_cast<const RexLiteral*>(op->getOperand(1));
  if (!date || date->columnType.get_type() != kDATE ||
      date->columnType.get_compression() != kENCODING_DATE_IN_DAYS ||
      date->columnType.get_size() != 4 || !bound || bound->getType() != kDATE ||
      (chain.date && chain.date != date))
    return false;
  const auto days = bound->getVal<int64_t>();
  if (days <= INT32_MIN || days > INT32_MAX)
    return false;
  chain.date = date;
  if (op->getOperator() == kGE)
    chain.lower = days;
  else if (op->getOperator() == kLT)
    chain.upper = days;
  else
    return false;
  return true;
}

Chain join(const RelCompound* node, const RelAlgNode* build, size_t index) {
  if (!node || node->inputCount() != 1 || !node->isAggregate() ||
      node->isUpdateViaSelect() || node->isDeleteViaSelect())
    return {};
  auto* j = dynamic_cast<const RelLeftDeepInnerJoin*>(node->getInput(0));
  if (!j || j->inputCount() < 2 || j->getOuterConditionsSize() + 1 != j->inputCount())
    return {};
  Chain result;
  result.scan = stored(j->getInput(0));
  if (!result.scan)
    return {};
  bool found = false;
  for (size_t i = 1; i < j->inputCount(); ++i) {
    if (j->getJoinType(i) != JoinType::INNER || j->getOuterCondition(i))
      return {};
    found |= j->getInput(i) == build;
  }
  if (!found || !conjuncts(j->getInnerCondition(), build, index, result) ||
      (node->getFilterExpr() && !conjuncts(node->getFilterExpr(), build, index, result)))
    return {};
  return result;
}
}  // namespace

std::shared_ptr<const Plan> match(const RaExecutionSequence& seq,
                                  const RelCompound* source) {
  if (!source->isAggregate() || source->size() != 1 || source->getGroupByCount() != 1 ||
      source->getAggExprSize() || !source->getFilterExpr() || source->inputCount() != 1)
    return {};
  auto* scan = stored(source->getInput(0));
  auto* ref = dynamic_cast<const RexRef*>(source->getTargetExpr(0));
  if (!scan || !ref || ref->getIndex() != 1 || !source->getScalarSourcesSize() ||
      !key_column(scan, dynamic_cast<const RexInput*>(source->getScalarSource(0))) ||
      scan->getCatalog().getDeletedColumnIfRowsDeleted(scan->getTableDescriptor()))
    return {};

  // DISTINCT D(k) -> GROUP BY M.k after M.k=D.k -> F.k=M.k.
  // Follow actual inputs and output ordinals, independent of scheduling order.
  for (size_t i = 0; i < seq.size(); ++i) {
    auto* mid = dynamic_cast<const RelCompound*>(seq.getDescriptor(i)->getBody());
    auto first = join(mid, source, 0);
    if (!first.key || !membership_only(seq, source, mid))
      continue;
    for (size_t out = 0; out < mid->size(); ++out) {
      auto* group = dynamic_cast<const RexRef*>(mid->getTargetExpr(out));
      if (!group || !group->getIndex() || group->getIndex() > mid->getGroupByCount() ||
          group->getIndex() > mid->getScalarSourcesSize())
        continue;
      auto* src =
          dynamic_cast<const RexInput*>(mid->getScalarSource(group->getIndex() - 1));
      if (!src || src->getSourceNode() != first.scan ||
          src->getIndex() != first.key->getIndex())
        continue;
      for (size_t k = i + 1; k < seq.size(); ++k) {
        auto* target = dynamic_cast<const RelCompound*>(seq.getDescriptor(k)->getBody());
        auto last = join(target, mid, out);
        if (!last.key || !last.lower || !last.upper || *last.lower >= *last.upper ||
            target->getInput(0)->inputCount() != 2 || !target->getGroupByCount() ||
            target->getAggExprSize() != 1 || target->getAggExpr(0)->getKind() != kSUM ||
            target->getAggExpr(0)->isDistinct())
          continue;
        const auto* agg = target->getAggExpr(0);
        if (agg->size() != 1 || agg->getOperand(0) >= target->getScalarSourcesSize())
          continue;
        auto* arg = target->getScalarSource(agg->getOperand(0));
        auto* cast = dynamic_cast<const RexOperator*>(arg);
        if (cast && (cast->getOperator() != kCAST || cast->size() != 1))
          continue;
        auto* amount = column(
            last.scan, dynamic_cast<const RexInput*>(cast ? cast->getOperand(0) : arg));
        if (!amount ||
            !(amount->columnType.is_integer() || amount->columnType.is_decimal()))
          continue;
        const auto& type = amount->columnType;
        if (cast && (type.get_type() != cast->getType().get_type() ||
                     type.get_dimension() != cast->getType().get_dimension() ||
                     type.get_scale() != cast->getType().get_scale()))
          continue;
        bool plain = true;
        for (size_t g = 0; g < target->getGroupByCount(); ++g) {
          if (g >= target->getScalarSourcesSize() ||
              !dynamic_cast<const RexInput*>(target->getScalarSource(g)))
            plain = false;
        }
        if (!plain)
          continue;
        return std::make_shared<Plan>(Plan{source,
                                           target,
                                           {last.scan->getCatalog().getDatabaseId(),
                                            last.scan->getTableDescriptor()->tableId},
                                           key_column(last.scan, last.key)->columnId,
                                           last.date->columnId,
                                           *last.lower,
                                           *last.upper});
      }
    }
  }
  return {};
}

namespace {
using namespace Data_Namespace;
using CudaMgr_Namespace::check_error;

// Keep the dense bitsets and sparse exchange bounded independently of
// server memory. Exceeding a limit is a miss, not a SQL cardinality limit.
constexpr size_t max_words = 8u << 20;
constexpr size_t max_fragments = 4096;
constexpr size_t max_slices_per_gpu = 512;
constexpr size_t max_ids_per_gpu = 8u << 20;

struct Input {
  Input() = default;
  Input(const Input&) = delete;
  Input& operator=(const Input&) = delete;
  std::vector<int> fragments;
  std::vector<BufferFetchRequest> requests;
  std::vector<Slice> slices;
  std::vector<AbstractBuffer*> pins;

  ~Input() { unpin(); }
  void unpin() {
    for (auto* p : pins)
      p->unPin();
    pins.clear();
    slices.clear();
  }
  bool pin(DataMgr* dm, int id) {
    if (requests.empty())
      return false;
    for (const auto& r : requests)
      if (!dm->isBufferOnDevice(r.key, GPU_LEVEL, id))
        return false;
    pins = dm->getChunkBuffers(requests, GPU_LEVEL, id);
    if (pins.size() != requests.size())
      return false;
    for (size_t i = 0; i < requests.size(); i += 2) {
      if (pins[i]->size() != requests[i].num_bytes ||
          pins[i + 1]->size() != requests[i + 1].num_bytes)
        return false;
      slices.push_back({reinterpret_cast<const int64_t*>(pins[i]->getMemoryPtr()),
                        reinterpret_cast<const int32_t*>(pins[i + 1]->getMemoryPtr()),
                        uint32_t(pins[i]->size() / 8)});
    }
    return true;
  }
};

struct Device {
  Input build, probe;
  std::unique_ptr<CudaAllocator> storage;
  uint32_t* mask{};
  uint32_t* packed{};
  std::vector<uint32_t> counts;
  int64_t* offsets{};
  size_t capacity{};
};

using Devices = std::map<int, std::unique_ptr<Device>>;

bool schedule(const shared::TableKey& table,
              const Fragmenter_Namespace::TableInfo& info,
              int key,
              int value,
              Devices& devices,
              bool build) {
  if (info.fragments.empty() || info.fragments.size() > max_fragments)
    return false;
  // Use the same first-appearance remapping as update_input_fragment_device_ids.
  // Verify residency here and actual input pointers again at consumption.
  std::map<int, int> remap;
  auto next = devices.begin();
  for (size_t i = 0; i < info.fragments.size(); ++i) {
    const auto& f = info.fragments[i];
    if (f.physicalTableId != table.table_id || f.shard >= 0 ||
        f.deviceIds.size() <= GPU_LEVEL || !f.getNumTuples() ||
        f.getNumTuples() > (1u << 27))
      return false;
    int original = f.deviceIds[GPU_LEVEL];
    if (!remap.count(original)) {
      if (next == devices.end())
        return false;
      remap[original] = (next++)->first;
    }
    auto& device = *devices.at(remap.at(original));
    Input& input = build ? device.build : device.probe;
    input.fragments.push_back(i);
    if (input.fragments.size() > max_slices_per_gpu)
      return false;
    for (int col : {key, value}) {
      const size_t bytes = f.getNumTuples() * (col == key ? 8 : 4);
      auto& meta = f.getChunkMetadataMap();
      auto it = meta.find(col);
      if (it == meta.end() || !it->second || it->second->numBytes != bytes)
        return false;
      input.requests.push_back({{table.db_id, table.table_id, col, f.fragmentId}, bytes});
    }
  }
  return next == devices.end();
}

// Wait even after a miss or an exception. Never release a pinned input
// while a different task can still be accessing it.
template <class F>
bool each_device(Devices& devices, DataMgr* dm, F fn) {
  std::vector<std::future<bool>> jobs;
  for (auto& entry : devices) {
    jobs.push_back(
        std::async(std::launch::async, [&, id = entry.first, d = entry.second.get()] {
          dm->getCudaMgr()->setContext(id);
          try {
            return fn(id, *d);
          } catch (const OutOfMemory&) {
            return false;
          }
        }));
  }
  bool ok = true;
  for (auto& j : jobs)
    ok &= j.get();
  return ok;
}

struct Domain {
  int64_t base;
  size_t bits;
  size_t words;
};

bool scan_keys(int id,
               Device& d,
               DataMgr* dm,
               Domain domain,
               const std::vector<int64_t>& matches,
               size_t entries,
               uint32_t* positions,
               std::atomic<size_t>& size) {
  if (!d.build.pin(dm, id))
    return false;
  ScopeGuard release_build = [&] { d.build.unpin(); };
  CUstream stream{};
  check_error(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
  ScopeGuard close = [&] { cuStreamDestroy(stream); };
  d.storage = std::make_unique<CudaAllocator>(dm, id, nullptr);
  auto& storage = *d.storage;
  d.mask =
      reinterpret_cast<uint32_t*>(storage.alloc((domain.words + 1) * sizeof(uint32_t)));
  d.packed =
      reinterpret_cast<uint32_t*>(storage.alloc((domain.words + 1) * sizeof(uint32_t)));
  CudaAllocator scratch(dm, id, stream);
  auto* mask = reinterpret_cast<uint32_t*>(
      scratch.alloc(((entries + 31) / 32) * sizeof(uint32_t)));
  auto* ids = reinterpret_cast<int64_t*>(scratch.alloc(matches.size() * sizeof(int64_t)));
  uint32_t count{}, invalid{};
  ScopeGuard finish = [&] { cuStreamSynchronize(stream); };
  check_error(cuMemsetD32Async(CUdeviceptr(d.mask), 0, domain.words + 1, stream));
  check_error(cuMemsetD32Async(CUdeviceptr(mask), 0, (entries + 31) / 32, stream));
  check_error(cuMemcpyHtoDAsync(
      CUdeviceptr(ids), matches.data(), matches.size() * sizeof(int64_t), stream));
  dictionaryMask(mask, ids, matches.size(), entries, stream);
  for (auto& slice : d.build.slices)
    distinctKeys(d.mask, domain.base, domain.bits, slice, mask, entries, stream);
  check_error(cuMemsetD32Async(CUdeviceptr(d.packed), 0, 1, stream));
  pack(d.mask, domain.words, d.packed, domain.words, stream);
  check_error(cuMemcpyDtoHAsync(&count, CUdeviceptr(d.packed), sizeof(count), stream));
  check_error(cuMemcpyDtoHAsync(
      &invalid, CUdeviceptr(d.mask + domain.words), sizeof(invalid), stream));
  check_error(cuStreamSynchronize(stream));
  const size_t offset = size.fetch_add(count);
  if (invalid || offset + count > domain.words)
    return false;
  if (count) {
    check_error(cuMemcpyDtoHAsync(
        positions + offset, CUdeviceptr(d.packed + 1), count * sizeof(uint32_t), stream));
    check_error(cuStreamSynchronize(stream));
  }
  return true;
}

bool publish_keys(Device& d, Domain domain, const uint32_t* positions, size_t n) {
  CUstream stream{};
  check_error(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
  uint32_t duplicate{};
  ScopeGuard close = [&] {
    cuStreamSynchronize(stream);
    cuStreamDestroy(stream);
  };
  check_error(cuMemsetD32Async(CUdeviceptr(d.mask), 0, domain.words + 1, stream));
  check_error(
      cuMemcpyHtoDAsync(CUdeviceptr(d.packed), positions, n * sizeof(uint32_t), stream));
  publish(d.mask, d.packed, n, d.mask + domain.words, stream);
  check_error(cuMemcpyDtoHAsync(
      &duplicate, CUdeviceptr(d.mask + domain.words), sizeof(duplicate), stream));
  check_error(cuStreamSynchronize(stream));
  return !duplicate;
}

bool select(int id, Device& d, DataMgr* dm, Domain domain, const Plan& plan) {
  if (!d.probe.pin(dm, id)) {
    VLOG(1) << "GPU join selection skipped nonresident probe on device " << id;
    return false;
  }
  const auto n = d.probe.slices.size();
  const auto largest =
      std::max_element(d.probe.slices.begin(),
                       d.probe.slices.end(),
                       [](const auto& a, const auto& b) { return a.rows < b.rows; })
          ->rows;
  // Up to one offset per 256 input rows, bounded across all fragments.
  d.capacity = std::min(max_ids_per_gpu / n, size_t(largest / 256 + 1));
  d.counts.resize(n);
  auto* raw = d.storage->alloc(
      n * (d.capacity * sizeof(int64_t) + sizeof(Slice) + sizeof(uint32_t)));
  d.offsets = reinterpret_cast<int64_t*>(raw);
  auto* slices = reinterpret_cast<Slice*>(d.offsets + n * d.capacity);
  auto* counts = reinterpret_cast<uint32_t*>(slices + n);
  CUstream stream{};
  check_error(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
  ScopeGuard close = [&] {
    cuStreamSynchronize(stream);
    cuStreamDestroy(stream);
  };
  check_error(cuMemcpyHtoDAsync(
      CUdeviceptr(slices), d.probe.slices.data(), n * sizeof(Slice), stream));
  check_error(cuMemsetD32Async(CUdeviceptr(counts), 0, n, stream));
  selectRows(slices,
             n,
             d.mask,
             domain.base,
             domain.bits,
             plan.lower,
             plan.upper,
             d.capacity,
             counts,
             d.offsets,
             stream);
  check_error(cuMemcpyDtoHAsync(
      d.counts.data(), CUdeviceptr(counts), n * sizeof(uint32_t), stream));
  check_error(cuStreamSynchronize(stream));
  if (*std::max_element(d.counts.begin(), d.counts.end()) > d.capacity) {
    VLOG(1) << "GPU join selection exceeded offset capacity on device " << id;
    return false;
  }
  return true;
}
}  // namespace

struct Selection {
  Devices devices;
  shared::TableKey table;
};

struct Pending {
  const RelCompound* target;
  std::future<std::shared_ptr<Selection>> ready;
};

std::shared_ptr<ResultSet> produce(const Plan& plan,
                                   const RelAlgExecutionUnit& u,
                                   Executor* ex,
                                   std::shared_ptr<Pending>& pending) {
  if (u.input_descs.size() != 1 || u.quals.size() != 1 || !u.simple_quals.empty() ||
      u.groupby_exprs.size() != 1 || u.target_exprs.size() != 1 ||
      !u.join_quals.empty() || u.scan_limit || u.estimator || u.union_all)
    return {};
  auto* key = dynamic_cast<const Analyzer::ColumnVar*>(u.groupby_exprs.front().get());
  auto* like = dynamic_cast<const Analyzer::LikeExpr*>(u.quals.front().get());
  if (!key || !like || like->get_escape_expr() || !key->get_type_info().get_notnull() ||
      key->get_type_info().get_type() != kBIGINT ||
      key->get_type_info().get_compression() != kENCODING_NONE)
    return {};
  auto* cast = dynamic_cast<const Analyzer::UOper*>(like->get_arg());
  auto* pat = dynamic_cast<const Analyzer::Constant*>(like->get_like_expr());
  if (!cast || cast->get_optype() != kCAST || !pat || pat->get_is_null() ||
      !pat->get_type_info().is_string() ||
      pat->get_type_info().get_compression() != kENCODING_NONE ||
      !pat->get_constval().stringval)
    return {};
  auto* dict = dynamic_cast<const Analyzer::ColumnVar*>(cast->get_operand());
  if (!dict || dict->getTableKey() != key->getTableKey() || dict->get_rte_idx() ||
      key->get_rte_idx())
    return {};
  const auto& dt = dict->get_type_info();
  const auto* scan = stored(plan.source->getInput(0));
  const auto* cd = scan->getCatalog().getMetadataForColumn(
      scan->getTableDescriptor()->tableId, dict->getColumnKey().column_id);
  if (!cd || cd->isVirtualCol || cd->isSystemCol || cd->columnType != dt ||
      !dt.is_dict_encoded_string() || dt.get_size() != 4 ||
      dict->getTableKey().table_id != scan->getTableDescriptor()->tableId ||
      dict->getTableKey().db_id != scan->getCatalog().getDatabaseId())
    return {};
  const auto proxy = ex->getStringDictionaryProxy(
      dt.getStringDictKey(), ex->getRowSetMemoryOwner(), true);
  const auto entries = proxy->storageEntryCount();
  if (!entries || entries > 200000000 || proxy->transientEntryCount() ||
      proxy->getDictKey().isTransientDict())
    return {};
  auto infos = get_table_infos(u, ex);
  auto range = getExpressionRange(key, infos, ex);
  if (range.getType() != ExpressionRangeType::Integer ||
      range.getIntMin() > range.getIntMax() || range.getIntMin() == INT64_MIN ||
      range.getIntMax() == INT64_MAX)
    return {};
  const uint64_t width = uint64_t(range.getIntMax()) - uint64_t(range.getIntMin());
  if (width >= max_words * 32)
    return {};
  const Domain domain{range.getIntMin(), width + 1, (width + 32) / 32};
  auto selection = std::make_shared<Selection>();
  selection->table = plan.probe;
  auto& devices = selection->devices;
  for (int id : ex->getAvailableDevicesToProcessQuery())
    devices[id] = std::make_unique<Device>();
  if (devices.empty() ||
      !schedule(key->getTableKey(),
                infos.front().info,
                key->getColumnKey().column_id,
                dict->getColumnKey().column_id,
                devices,
                true) ||
      !schedule(
          plan.probe, ex->getTableInfo(plan.probe), plan.key, plan.date, devices, false))
    return {};
  const auto check_interrupt = [&] {
    if (g_enable_non_kernel_time_query_interrupt && ex->checkNonKernelTimeInterrupted()) {
      throw QueryExecutionError(ErrorCode::INTERRUPTED);
    }
  };
  check_interrupt();
  auto matches = proxy->getLikeShared<int64_t>(
      *pat->get_constval().stringval, like->get_is_ilike(), like->get_is_simple(), '\\');
  if (!matches || matches->empty() || matches->size() > max_words / 2)
    return {};
  auto* dm = ex->getDataMgr();
  std::unique_ptr<uint32_t[]> positions(new uint32_t[domain.words]);
  std::atomic<size_t> size{0};
  if (!each_device(
          devices,
          dm,
          [&](int id, Device& device) {
            return scan_keys(
                id, device, dm, domain, *matches, entries, positions.get(), size);
          }) ||
      !size)
    return {};
  const auto n = size.load();
  check_interrupt();
  if (!each_device(devices, dm, [&](int, Device& device) {
        return publish_keys(device, domain, positions.get(), n);
      }))
    return {};
  check_interrupt();

  // A real projection permits ordinary consumer scheduling and fallback,
  // including CPU retry. No prior statement's result or index is required.
  QueryMemoryDescriptor descriptor(ex, n, QueryDescriptionType::Projection);
  descriptor.addColSlotInfo({std::make_tuple(8, 8)});
  auto target = get_target_info(u.target_exprs.front(), false);
  if (target.is_agg || target.sql_type.get_type() != kBIGINT ||
      descriptor.getRowSize() != 8)
    return {};
  descriptor.setOutputColumnar(true);
  if (descriptor.getColOffInBytes(0) != 0)
    return {};
  auto result = std::make_shared<ResultSet>(std::vector<TargetInfo>{target},
                                            ExecutorDeviceType::CPU,
                                            descriptor,
                                            ex->getRowSetMemoryOwner(),
                                            1,
                                            1);
  auto* keys =
      reinterpret_cast<int64_t*>(result->allocateStorage()->getUnderlyingBuffer());
  pending = std::make_shared<Pending>();
  pending->target = plan.target;
  pending->ready = std::async(std::launch::async, [selection, dm, domain, plan] {
    const bool ok = each_device(selection->devices, dm, [&](int id, Device& d) {
      return select(id, d, dm, domain, plan);
    });
    return ok ? selection : std::shared_ptr<Selection>{};
  });
  tbb::parallel_for(size_t(0), (n + 8191) / 8192, [&](size_t block) {
    for (size_t i = block * 8192; i < std::min(n, (block + 1) * 8192); ++i)
      keys[i] = domain.base + positions[i];
  });
  result->setCachedRowCount(n);
  result->setTargetMetaInfo(plan.source->getOutputMetainfo());
  VLOG(1) << "GPU join selection produced " << n << " distinct keys";
  return result;
}

std::shared_ptr<const Selection> finish(std::shared_ptr<Pending>& pending,
                                        const RelCompound* target,
                                        const RelAlgExecutionUnit& unit) {
  if (pending->target != target)
    return {};
  auto task = std::move(pending);
  auto data = task->ready.get();
  if (!data || unit.input_descs.size() != 2 ||
      unit.input_descs.front().getTableKey() != data->table || unit.scan_limit ||
      unit.estimator || unit.union_all || unit.join_quals.size() != 1 ||
      unit.join_quals.front().type != JoinType::INNER || unit.groupby_exprs.empty())
    return {};
  return data;
}

void bind(const Selection& s, int id, FetchResult& result) {
  auto it = s.devices.find(id);
  if (it == s.devices.end() || !result.selected_rowids.empty())
    return;
  const auto& d = *it->second;
  auto& info = result.fragment_info;
  const auto& frags = d.probe.fragments;
  std::vector<std::vector<const int64_t*>> offsets;
  std::vector<size_t> indices;
  size_t total = 0;
  for (size_t i = 0; i < info.num_rows.size(); ++i) {
    const auto frag = info.frag_ids.at(i).at(0);
    auto p = std::lower_bound(frags.begin(), frags.end(), frag);
    if (p == frags.end() || *p != frag) {
      VLOG(1) << "GPU join selection fragment rescheduled on device " << id;
      return;
    }
    const size_t idx = p - frags.begin();
    auto& slice = d.probe.slices[idx];
    if (info.num_rows[i].at(0) != slice.rows)
      return;
    auto& cols = result.col_buffers.at(i);
    for (auto ptr : {reinterpret_cast<const int8_t*>(slice.keys),
                     reinterpret_cast<const int8_t*>(slice.values)})
      if (std::find(cols.begin(), cols.end(), ptr) == cols.end()) {
        VLOG(1) << "GPU join selection input changed on device " << id;
        return;
      }
    offsets.push_back({d.offsets + idx * d.capacity});
    indices.push_back(idx);
    total += d.counts[idx];
  }
  if (!total)
    return;
  result.selected_rowids = std::move(offsets);
  for (size_t i = 0; i < indices.size(); ++i)
    info.num_rows[i][0] = d.counts[indices[i]];
  VLOG(1) << "GPU join selection consumed " << total << " offsets on device " << id;
}
}  // namespace gpu_join_selection
#endif
