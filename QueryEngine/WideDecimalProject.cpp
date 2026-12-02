/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "WideDecimalProject.h"

#include "Catalog/Catalog.h"
#include "QueryEngine/RelAlgDag.h"

namespace wide_decimal_project {
namespace {
bool is_supported_group_key(const RelCompound& producer, const Rex* target) {
  const auto ref = dynamic_cast<const RexRef*>(target);
  if (!ref || !ref->getIndex() || ref->getIndex() > producer.getGroupByCount() ||
      ref->getIndex() > producer.getScalarSourcesSize()) {
    return false;
  }
  const auto input =
      dynamic_cast<const RexInput*>(producer.getScalarSource(ref->getIndex() - 1));
  const auto scan =
      input ? dynamic_cast<const RelScan*>(input->getSourceNode()) : nullptr;
  if (!scan || input->getIndex() >= scan->size()) {
    return false;
  }
  const auto cd = scan->getCatalog().getMetadataForColumn(
      scan->getTableDescriptor()->tableId, scan->getFieldName(input->getIndex()));
  return cd && cd->columnType.is_integer() &&
         cd->columnType.get_compression() == kENCODING_NONE;
}
}  // namespace

std::optional<Plan> match(const RelAlgNode* root, const RelCompound* producer) {
  const auto project = dynamic_cast<const RelProject*>(root);
  if (!producer || !producer->isAggregate() || !project || project->inputCount() != 1 ||
      project->getInput(0) != producer || project->isUpdateViaSelect() ||
      project->isDeleteViaSelect() || producer->isUpdateViaSelect() ||
      producer->isDeleteViaSelect()) {
    return std::nullopt;
  }
  for (int i = 0; i < static_cast<int>(QueryHint::kHintCount); ++i) {
    if (project->hasHintEnabled(static_cast<QueryHint>(i))) {
      return std::nullopt;
    }
  }
  Plan slots;
  bool has_cast = false;
  for (size_t i = 0; i < project->size(); ++i) {
    auto expr = project->getProjectAt(i);
    std::optional<SQLTypeInfo> cast;
    if (const auto op = dynamic_cast<const RexOperator*>(expr)) {
      const auto& ti = op->getType();
      if (op->getOperator() != kCAST || op->size() != 1 || !ti.is_decimal() ||
          ti.get_compression() != kENCODING_NONE || ti.get_precision() < 1 ||
          ti.get_precision() > 38 || ti.get_scale() < 0 ||
          ti.get_scale() > ti.get_precision()) {
        return std::nullopt;
      }
      cast = ti;
      has_cast = true;
      expr = op->getOperand(0);
    }
    const auto input = dynamic_cast<const RexInput*>(expr);
    if (!input || input->getSourceNode() != producer ||
        input->getIndex() >= producer->size()) {
      return std::nullopt;
    }
    const auto target = producer->getTargetExpr(input->getIndex());
    const auto agg = dynamic_cast<const RexAgg*>(target);
    if (agg) {
      const auto kind = agg->getKind();
      const bool extremum = (kind == kMIN || kind == kMAX) && agg->size() == 1;
      const bool sum = (kind == kSUM || kind == kSUM_IF) && !agg->isDistinct();
      if (!((extremum || sum) && agg->getType().is_decimal()) &&
          !(kind == kCOUNT && !cast) && !(kind == kAVG && !cast)) {
        return std::nullopt;
      }
    } else if (cast || !is_supported_group_key(*producer, target)) {
      return std::nullopt;
    }
    slots.push_back({input->getIndex(), cast});
  }
  return has_cast ? std::optional<Plan>(std::move(slots)) : std::nullopt;
}
}  // namespace wide_decimal_project
