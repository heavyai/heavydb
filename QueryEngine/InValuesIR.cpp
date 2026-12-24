/*
 * SPDX-FileCopyrightText: Copyright (c) 2017-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "CodeGenerator.h"
#include "Execute.h"
#include "StringDictionary/StringDictionary.h"

#include <future>
#include <memory>

extern size_t g_watchdog_in_clause_max_num_elem_non_bitmap;

namespace {

int64_t in_values_bitmap_null_val(const SQLTypeInfo& ti) {
  if (ti.is_string() && ti.get_compression() == kENCODING_DICT) {
    return StringDictionary::INVALID_STR_ID;
  }
  return inline_int_null_val(ti);
}

std::optional<int64_t> in_values_bitmap_alternate_null_val(const SQLTypeInfo& ti) {
  if (ti.is_string() && ti.get_compression() == kENCODING_DICT) {
    return inline_int_null_val(ti);
  }
  return std::nullopt;
}

std::optional<int64_t> in_values_bitmap_dict_entry_count(const SQLTypeInfo& ti,
                                                         Executor* executor) {
  if (ti.is_string() && ti.get_compression() == kENCODING_DICT) {
    auto* const sdp = executor->getStringDictionaryProxy(
        ti.getStringDictKey(), executor->getRowSetMemoryOwner(), true);
    CHECK(sdp);
    return static_cast<int64_t>(sdp->storageEntryCount());
  }
  return std::nullopt;
}

}  // namespace

llvm::Value* CodeGenerator::codegen(const Analyzer::InValues* expr,
                                    const CompilationOptions& co) {
  AUTOMATIC_IR_METADATA(cgen_state_);
  const auto in_arg = expr->get_arg();
  if (is_unnest(in_arg)) {
    throw std::runtime_error("IN not supported for unnested expressions");
  }
  const auto& expr_ti = expr->get_type_info();
  CHECK(expr_ti.is_boolean());
  const auto lhs_lvs = codegen(in_arg, true, co);
  llvm::Value* result{nullptr};
  if (expr_ti.get_notnull()) {
    result = llvm::ConstantInt::get(llvm::IntegerType::getInt1Ty(cgen_state_->context_),
                                    false);
  } else {
    result = cgen_state_->llInt(int8_t(0));
  }
  CHECK(result);
  bool rhs_has_null = false;
  if (co.hoist_literals) {  // TODO(alex): remove this constraint
    auto in_vals_bitmap = createInValuesBitmap(expr, co);
    if (in_vals_bitmap) {
      if (in_vals_bitmap->isEmpty() && in_vals_bitmap->hasNull()) {
        return cgen_state_->inlineIntNull(SQLTypeInfo(kBOOLEAN, false));
      }
      CHECK_EQ(size_t(1), lhs_lvs.size());
      return cgen_state_->addInValuesBitmap(in_vals_bitmap)
          ->codegen(lhs_lvs.front(), executor());
    }
  }
  if (expr_ti.get_notnull()) {
    for (auto in_val : expr->get_value_list()) {
      const auto in_val_const =
          dynamic_cast<const Analyzer::Constant*>(extract_cast_arg(in_val.get()));
      if (in_val_const && in_val_const->get_is_null()) {
        continue;
      }
      result = cgen_state_->ir_builder_.CreateOr(
          result,
          toBool(
              codegenCmp(kEQ, kONE, lhs_lvs, in_arg->get_type_info(), in_val.get(), co)));
    }
  } else {
    for (auto in_val : expr->get_value_list()) {
      const auto in_val_const =
          dynamic_cast<const Analyzer::Constant*>(extract_cast_arg(in_val.get()));
      if (in_val_const && in_val_const->get_is_null()) {
        rhs_has_null = true;
        continue;
      }
      const auto crt =
          codegenCmp(kEQ, kONE, lhs_lvs, in_arg->get_type_info(), in_val.get(), co);
      // Individual non-null comparisons return i1; SQL three-valued OR takes i8.
      const auto sql_bool =
          cgen_state_->ir_builder_.CreateZExtOrBitCast(crt, result->getType());
      result = cgen_state_->emitCall(
          "logical_or", {result, sql_bool, cgen_state_->inlineIntNull(expr_ti)});
    }
    if (rhs_has_null) {
      result = cgen_state_->emitCall("logical_or",
                                     {result,
                                      cgen_state_->inlineIntNull(expr_ti),
                                      cgen_state_->inlineIntNull(expr_ti)});
    }
  }
  return result;
}

llvm::Value* CodeGenerator::codegen(const Analyzer::InIntegerSet* in_integer_set,
                                    const CompilationOptions& co) {
  AUTOMATIC_IR_METADATA(cgen_state_);
  const auto in_arg = in_integer_set->get_arg();
  if (is_unnest(in_arg)) {
    throw std::runtime_error("IN not supported for unnested expressions");
  }
  const auto& ti = in_integer_set->get_arg()->get_type_info();
  const auto needle_null_val = in_values_bitmap_null_val(ti);
  const auto& values = in_integer_set->get_value_list();
  const auto& expr_ti = in_integer_set->get_type_info();
  CHECK(expr_ti.is_boolean());
  const auto lhs_lvs = codegen(in_arg, true, co);
  CHECK_EQ(size_t(1), lhs_lvs.size());
  if (co.hoist_literals) {
    std::unique_ptr<InValuesBitmap> bitmap;
    try {
      bitmap = std::make_unique<InValuesBitmap>(
          values,
          needle_null_val,
          co.device_type == ExecutorDeviceType::GPU ? Data_Namespace::GPU_LEVEL
                                                    : Data_Namespace::CPU_LEVEL,
          executor(),
          co,
          in_values_bitmap_alternate_null_val(ti),
          in_values_bitmap_dict_entry_count(ti, executor()));
    } catch (const FailedToCreateBitmap&) {
      // A sparse numeric range may exceed the bitmap budget even for a small set.
    }
    if (bitmap) {
      return cgen_state_->addInValuesBitmap(bitmap)->codegen(lhs_lvs.front(), executor());
    }
  }
  if (values.size() > g_watchdog_in_clause_max_num_elem_non_bitmap) {
    throw std::runtime_error(
        "Membership test exceeds the comparison limit (" +
        std::to_string(g_watchdog_in_clause_max_num_elem_non_bitmap) +
        ") without a bitmap");
  }
  // The set contains physical integer values, including dictionary IDs, not
  // string-valued Analyzer constants. Compare them in the encoded domain.
  auto& ir = cgen_state_->ir_builder_;
  auto* probe = cgen_state_->castToTypeIn(lhs_lvs.front(), 64);
  const auto alternate_null = in_values_bitmap_alternate_null_val(ti);
  bool rhs_has_null = false;
  llvm::Value* matched = ir.getFalse();
  for (auto value : values) {
    if (value == needle_null_val || (alternate_null && value == *alternate_null)) {
      rhs_has_null = true;
    } else {
      matched = ir.CreateOr(matched, ir.CreateICmpEQ(probe, cgen_state_->llInt(value)));
    }
  }
  if (expr_ti.get_notnull()) {
    return matched;
  }
  auto* unknown = ir.CreateICmpEQ(probe, cgen_state_->llInt(needle_null_val));
  if (alternate_null) {
    unknown =
        ir.CreateOr(unknown, ir.CreateICmpEQ(probe, cgen_state_->llInt(*alternate_null)));
    auto generation = in_values_bitmap_dict_entry_count(ti, executor());
    unknown =
        ir.CreateOr(unknown, ir.CreateICmpSGE(probe, cgen_state_->llInt(*generation)));
  }
  if (rhs_has_null) {
    unknown = ir.CreateOr(unknown, ir.CreateNot(matched));
  }
  return ir.CreateSelect(unknown,
                         cgen_state_->inlineIntNull(expr_ti),
                         ir.CreateZExt(matched, ir.getInt8Ty()));
}

std::unique_ptr<InValuesBitmap> CodeGenerator::createInValuesBitmap(
    const Analyzer::InValues* in_values,
    const CompilationOptions& co) {
  AUTOMATIC_IR_METADATA(cgen_state_);
  const auto& value_list = in_values->get_value_list();
  const auto val_count = value_list.size();
  const auto& ti = in_values->get_arg()->get_type_info();
  if (!(ti.is_integer() || (ti.is_string() && ti.get_compression() == kENCODING_DICT))) {
    return nullptr;
  }
  const auto sdp =
      ti.is_string()
          ? executor()->getStringDictionaryProxy(
                ti.getStringDictKey(), executor()->getRowSetMemoryOwner(), true)
          : nullptr;
  if (val_count > 3) {
    using ListIterator = decltype(value_list.begin());
    std::vector<int64_t> values;
    const auto needle_null_val = in_values_bitmap_null_val(ti);
    if (ti.is_string()) {
      CHECK(sdp);
      std::vector<std::string> string_values;
      string_values.reserve(val_count);
      size_t null_count{0};
      bool has_empty_string = false;
      for (const auto& in_val : value_list) {
        const auto in_val_const =
            dynamic_cast<const Analyzer::Constant*>(extract_cast_arg(in_val.get()));
        if (!in_val_const) {
          return nullptr;
        }
        const auto& in_val_ti = in_val->get_type_info();
        CHECK(get_nullable_type_info(in_val_ti) == get_nullable_type_info(ti));
        if (in_val_const->get_is_null()) {
          ++null_count;
        } else {
          CHECK(in_val_const->get_constval().stringval);
          const auto& str = *in_val_const->get_constval().stringval;
          if (str.empty()) {
            has_empty_string = true;
          } else {
            string_values.push_back(str);
          }
        }
      }
      values.assign(null_count, needle_null_val);
      // Bulk lookup encodes empty input as NULL. A literal '' is a value, not NULL.
      if (has_empty_string) {
        const auto id = sdp->getIdOfString("");
        if (id != StringDictionary::INVALID_STR_ID &&
            id != inline_int_null_value<int32_t>()) {
          values.push_back(id);
        }
      }
      const auto string_ids = sdp->getTransientBulk(string_values);
      for (const auto string_id : string_ids) {
        if (string_id != StringDictionary::INVALID_STR_ID) {
          values.push_back(string_id);
        }
      }
    } else {
      const int worker_count = val_count > 10000 ? cpu_threads() : int(1);
      std::vector<std::vector<int64_t>> values_set(worker_count, std::vector<int64_t>());
      std::vector<std::future<bool>> worker_threads;
      auto start_it = value_list.begin();
      for (size_t i = 0,
                  start_val = 0,
                  stride = (val_count + worker_count - 1) / worker_count;
           i < val_count && start_val < val_count;
           ++i, start_val += stride, std::advance(start_it, stride)) {
        auto end_it = start_it;
        std::advance(end_it, std::min(stride, val_count - start_val));
        const auto do_work = [&](std::vector<int64_t>& out_vals,
                                 const ListIterator start,
                                 const ListIterator end) -> bool {
          for (auto val_it = start; val_it != end; ++val_it) {
            const auto& in_val = *val_it;
            const auto in_val_const =
                dynamic_cast<const Analyzer::Constant*>(extract_cast_arg(in_val.get()));
            if (!in_val_const) {
              return false;
            }
            const auto& in_val_ti = in_val->get_type_info();
            CHECK(get_nullable_type_info(in_val_ti) == get_nullable_type_info(ti));
            out_vals.push_back(CodeGenerator::codegenIntConst(in_val_const, cgen_state_)
                                   ->getSExtValue());
          }
          return true;
        };
        if (worker_count > 1) {
          worker_threads.push_back(std::async(
              std::launch::async, do_work, std::ref(values_set[i]), start_it, end_it));
        } else {
          if (!do_work(std::ref(values), start_it, end_it)) {
            return nullptr;
          }
        }
      }
      bool success = true;
      for (auto& worker : worker_threads) {
        success &= worker.get();
      }
      if (!success) {
        return nullptr;
      }
      if (worker_count > 1) {
        size_t total_val_count = 0;
        for (auto& vals : values_set) {
          total_val_count += vals.size();
        }
        values.reserve(total_val_count);
        for (auto& vals : values_set) {
          values.insert(values.end(), vals.begin(), vals.end());
        }
      }
    }
    // A short list of sparse integer keys is cheaper to compare directly.
    constexpr size_t max_sparse_comparisons = 100;
    constexpr uint64_t max_short_bitmap_bits = 64 * 1024;
    if (ti.is_integer() && values.size() <= max_sparse_comparisons) {
      int64_t lo = std::numeric_limits<int64_t>::max();
      int64_t hi = std::numeric_limits<int64_t>::min();
      for (auto value : values) {
        if (value != needle_null_val) {
          lo = std::min(lo, value);
          hi = std::max(hi, value);
        }
      }
      if (lo <= hi && static_cast<uint64_t>(hi) - static_cast<uint64_t>(lo) >=
                          max_short_bitmap_bits) {
        return nullptr;
      }
    }
    try {
      return std::make_unique<InValuesBitmap>(
          values,
          needle_null_val,
          co.device_type == ExecutorDeviceType::GPU ? Data_Namespace::GPU_LEVEL
                                                    : Data_Namespace::CPU_LEVEL,
          executor(),
          co,
          in_values_bitmap_alternate_null_val(ti),
          in_values_bitmap_dict_entry_count(ti, executor()));
    } catch (...) {
      return nullptr;
    }
  }
  return nullptr;
}
