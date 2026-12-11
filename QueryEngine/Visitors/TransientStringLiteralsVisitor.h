/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "Logger/Logger.h"
#include "QueryEngine/ResultSetDictionaryKey.h"
#include "QueryEngine/ScalarExprVisitor.h"
#include "Shared/DbObjectKeys.h"
#include "StringOps/StringOps.h"

extern bool g_enable_query_like_cache;

class TransientStringLiteralsVisitor : public ScalarExprVisitor<void*> {
 public:
  TransientStringLiteralsVisitor(StringDictionaryProxy* sdp, Executor* executor)
      : sdp_(sdp), executor_(executor) {
    CHECK(sdp);
  }

  void* visitConstant(const Analyzer::Constant* constant) const override {
    if (constant->get_type_info().is_string() && !constant->get_is_null()) {
      CHECK(constant->get_constval().stringval);
      addPresentLiteral(*constant->get_constval().stringval);
    }
    return defaultResult();
  }

  void flushStringLiterals() const {
    if (pending_string_literals_.empty()) {
      return;
    }
    const auto& first = pending_string_literals_.front();
    // Bulk lookup checks length and can avoid recovering the stored hash table.
    if (pending_string_literals_.size() == 1 &&
        !g_enable_lazy_string_dictionary_hash_recovery &&
        first.size() <= StringDictionary::MAX_STRLEN) {
      sdp_->getOrAddTransient(first);
    } else {
      sdp_->getOrAddTransientBulk(pending_string_literals_);
    }
    pending_string_literals_.clear();
  }

  // visitUOper is for handling casts between dictionary encoded text
  // columns that do not share string dictionaries. Re-run translation so transient
  // literals added by string-to-string casts are interpreted correctly.

  void* visitUOper(const Analyzer::UOper* uoper) const override {
    const auto& uoper_ti = uoper->get_type_info();
    const auto& operand_ti = uoper->get_operand()->get_type_info();
    if (!(uoper->get_optype() == kCAST && uoper_ti.is_dict_encoded_string())) {
      return defaultResult();
    }
    // Reserve the logical empty ID before a consuming map captures its source domain.
    stored_empty_id_for_logical_cast(uoper, executor_);
    const bool outputs_target_sdp = uoper_ti.getStringDictKey() == sdp_->getDictKey();

    if (!parent_feeds_sdp_ && !outputs_target_sdp) {
      // If we are not casting to our dictionary (sdp_)
      return defaultResult();
    }
    if (uoper_ti.is_dict_intersection()) {
      // Intersection translations don't add transients to the dest proxy,
      // and hence can be ignored for the purposes of populating transients
      return defaultResult();
    }
    const bool parent_feeds_sdp_already_set = parent_feeds_sdp_;
    parent_feeds_sdp_ = true;

    visit(uoper->get_operand());

    if (!parent_feeds_sdp_already_set) {
      parent_feeds_sdp_ = false;
    }

    if (operand_ti.is_dict_encoded_string() &&
        uoper_ti.getStringDictKey() != operand_ti.getStringDictKey()) {
      flushStringLiterals();
      executor_->getStringProxyTranslationMap(
          operand_ti.getStringDictKey(),
          uoper_ti.getStringDictKey(),
          RowSetMemoryOwner::StringTranslationType::SOURCE_UNION,
          {},
          executor_->getRowSetMemoryOwner(),
          true);  // with_generation
    }
    return defaultResult();
  }

  void* visitStringOper(const Analyzer::StringOper* string_oper) const override {
    CHECK_GE(string_oper->getArity(), 1UL);
    const auto str_operand = string_oper->getArg(0);
    const auto& string_oper_ti = string_oper->get_type_info();
    const auto& str_operand_ti = str_operand->get_type_info();
    const auto string_oper_kind = string_oper->get_kind();
    if (!string_oper_ti.is_string() || !str_operand_ti.is_string()) {
      return defaultResult();
    }
    if (string_oper->getNonLiteralsArity() >= 2UL) {
      return defaultResult();
    }
    const bool parent_feeds_sdp_already_set = parent_feeds_sdp_;
    const bool outputs_target_sdp =
        string_oper_ti.getStringDictKey() == sdp_->getDictKey();
    if (string_oper_ti.is_dict_encoded_string() &&
        str_operand_ti.is_dict_encoded_string() &&
        (parent_feeds_sdp_ || outputs_target_sdp)) {
      parent_feeds_sdp_ = true;
      visit(str_operand);
      if (!parent_feeds_sdp_already_set) {
        parent_feeds_sdp_ = false;
      }
      // Todo(todd): Dedup the code to get string_op_infos from the same
      // in StringOpsIR.cpp (needs thought as Analyzer and StringOps
      // deliberately are oblivious to each other)

      std::vector<StringOps_Namespace::StringOpInfo> string_op_infos;
      const auto chained_string_op_exprs = string_oper->getChainedStringOpExprs();
      for (const auto& chained_string_op_expr : chained_string_op_exprs) {
        auto chained_string_op =
            dynamic_cast<const Analyzer::StringOper*>(chained_string_op_expr.get());
        CHECK(chained_string_op);
        StringOps_Namespace::StringOpInfo string_op_info(
            chained_string_op->get_kind(),
            chained_string_op->get_type_info(),
            chained_string_op->getLiteralArgs());
        string_op_infos.emplace_back(string_op_info);
      }

      flushStringLiterals();
      executor_->getStringProxyTranslationMap(
          str_operand_ti.getStringDictKey(),
          string_oper_ti.getStringDictKey(),
          RowSetMemoryOwner::StringTranslationType::SOURCE_UNION,
          string_op_infos,
          executor_->getRowSetMemoryOwner(),
          true);  // with_generation
    } else if ((parent_feeds_sdp_ || outputs_target_sdp) &&
               (string_oper->getLiteralsArity() == string_oper->getArity())) {
      // This is likely dead code due to ExpressionRewrite of all-literal string ops
      // (meaning when this visitor gets to a string op with all literal args it
      // (would have already been rewritten as a literal string)
      // Todo(todd): Verify and remove if so
      const StringOps_Namespace::StringOpInfo string_op_info(
          string_oper_kind, string_oper->get_type_info(), string_oper->getLiteralArgs());
      CHECK_EQ(string_op_info.numLiterals(), string_oper->getArity());
      const auto str_result_and_null_status =
          StringOps_Namespace::apply_string_op_to_literals(string_op_info);
      if (!str_result_and_null_status.second) {
        addPresentLiteral(str_result_and_null_status.first);
      }
    }
    return defaultResult();
  }

 protected:
  void* defaultResult() const override { return nullptr; }

 private:
  void addPresentLiteral(const std::string& text) const {
    if (text.empty()) {
      // Stored bulk lookup treats zero bytes as NULL. This literal is a value:
      // register it in the proxy, in encounter order, before sizing groups.
      flushStringLiterals();
      sdp_->getOrAddTransientEmpty();
    } else if (g_enable_query_like_cache ||
               g_enable_lazy_string_dictionary_hash_recovery) {
      pending_string_literals_.push_back(text);
    } else if (text.size() <= StringDictionary::MAX_STRLEN) {
      sdp_->getOrAddTransient(text);
    } else {
      // Preserve bulk lookup's treatment of overlength literals.
      sdp_->getOrAddTransientBulk({text});
    }
  }

  mutable StringDictionaryProxy* sdp_;
  mutable Executor* executor_;
  mutable bool parent_feeds_sdp_{false};
  mutable std::vector<std::string> pending_string_literals_;
};

class TransientDictIdVisitor : public ScalarExprVisitor<shared::StringDictKey> {
 public:
  shared::StringDictKey visitUOper(const Analyzer::UOper* uoper) const override {
    const auto& expr_ti = uoper->get_type_info();
    if (uoper->get_optype() == kCAST && expr_ti.is_string() &&
        expr_ti.get_compression() == kENCODING_DICT) {
      return expr_ti.getStringDictKey();
    }
    return defaultResult();
  }

  shared::StringDictKey visitCaseExpr(
      const Analyzer::CaseExpr* case_expr) const override {
    const auto& expr_ti = case_expr->get_type_info();
    if (expr_ti.is_string() && expr_ti.get_compression() == kENCODING_DICT) {
      return expr_ti.getStringDictKey();
    }
    return defaultResult();
  }

  shared::StringDictKey visitStringOper(
      const Analyzer::StringOper* string_oper) const override {
    const auto& expr_ti = string_oper->get_type_info();
    if (expr_ti.is_string() && expr_ti.get_compression() == kENCODING_DICT) {
      return expr_ti.getStringDictKey();
    }
    return defaultResult();
  }

 protected:
  shared::StringDictKey defaultResult() const override { return {}; }
};
