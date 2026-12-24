/*
 * SPDX-FileCopyrightText: Copyright (c) 2017-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "CodeGenerator.h"
#include "Codec.h"
#include "CodegenHelper.h"
#include "Execute.h"
#include "WindowContext.h"

extern bool g_enable_result_reduction_pipeline;

// Code generation routines and helpers for working with column expressions.

namespace {

// Return the right decoder for a given column expression. Doesn't handle
// variable length data. The decoder encapsulates the code generation logic.
std::shared_ptr<Decoder> get_col_decoder(const Analyzer::ColumnVar* col_var,
                                         CgenState* cgen_state) {
  const auto enc_type = col_var->get_compression();
  const auto& ti = col_var->get_type_info();
  switch (enc_type) {
    case kENCODING_NONE: {
      const auto int_type = ti.is_decimal() ? decimal_to_int_type(ti) : ti.get_type();
      switch (int_type) {
        case kBOOLEAN:
          return std::make_shared<FixedWidthInt>(1);
        case kTINYINT:
          return std::make_shared<FixedWidthInt>(1);
        case kSMALLINT:
          return std::make_shared<FixedWidthInt>(2);
        case kINT:
          return std::make_shared<FixedWidthInt>(4);
        case kBIGINT:
          return std::make_shared<FixedWidthInt>(8);
        case kFLOAT:
          return std::make_shared<FixedWidthReal>(false);
        case kDOUBLE:
          return std::make_shared<FixedWidthReal>(true);
        case kTIME:
        case kTIMESTAMP:
        case kDATE:
          return std::make_shared<FixedWidthInt>(8);
        default:
          CHECK(false) << "ti=" << ti;
      }
    }
    case kENCODING_DICT:
      CHECK(ti.is_string());
      // For dictionary-encoded columns encoded on less than 4 bytes, we can use
      // unsigned representation for double the maximum cardinality. The inline
      // null value is going to be the maximum value of the underlying type.
      if (ti.get_size() < ti.get_logical_size()) {
        return std::make_shared<FixedWidthUnsigned>(ti.get_size());
      }
      return std::make_shared<FixedWidthInt>(ti.get_size());
    case kENCODING_FIXED: {
      const auto bit_width = col_var->get_type_info().get_comp_param();
      CHECK_EQ(0, bit_width % 8);
      return std::make_shared<FixedWidthInt>(bit_width / 8);
    }
    case kENCODING_DATE_IN_DAYS: {
      CHECK(ti.is_date_in_days());
      auto const col_var_size = col_var->get_type_info().get_comp_param() == 16 ? 2 : 4;
      if (cgen_state->isCountDistinctOnEncodedDate(col_var)) {
        return std::make_shared<FixedWidthInt>(col_var_size);
      }
      return col_var_size == 2 ? std::make_shared<FixedWidthSmallDate>(2)
                               : std::make_shared<FixedWidthSmallDate>(4);
    }
    default:
      abort();
  }
}

size_t get_col_bit_width(const Analyzer::ColumnVar* col_var) {
  const auto& type_info = col_var->get_type_info();
  return get_bit_width(type_info);
}

int adjusted_range_table_index(const Analyzer::ColumnVar* col_var) {
  return col_var->get_rte_idx() == -1 ? 0 : col_var->get_rte_idx();
}

}  // namespace

std::vector<llvm::Value*> CodeGenerator::codegenColumn(const Analyzer::ColumnVar* col_var,
                                                       const bool fetch_column,
                                                       const CompilationOptions& co) {
  AUTOMATIC_IR_METADATA(cgen_state_);
  if (col_var->get_rte_idx() <= 0 ||
      cgen_state_->outer_join_match_found_per_level_.empty() ||
      !foundOuterJoinMatch(col_var->get_rte_idx())) {
    return codegenColVar(col_var, fetch_column, true, co);
  }
  return codegenOuterJoinNullPlaceholder(col_var, fetch_column, co);
}

std::vector<llvm::Value*> CodeGenerator::codegenColVar(const Analyzer::ColumnVar* col_var,
                                                       const bool fetch_column,
                                                       const bool update_query_plan,
                                                       const CompilationOptions& co) {
  AUTOMATIC_IR_METADATA(cgen_state_);
  const bool hoist_literals = co.hoist_literals;
  const int rte_idx = adjusted_range_table_index(col_var);
  CHECK_LT(static_cast<size_t>(rte_idx), cgen_state_->frag_offsets_.size());
  const auto& column_key = col_var->getColumnKey();
  if (column_key.table_id > 0) {
    const auto cd = get_column_descriptor(column_key);
    if (cd->isVirtualCol) {
      CHECK(cd->columnName == "rowid");
      return {codegenRowId(col_var, co)};
    }
    const auto col_ti = cd->columnType;
    if (col_ti.usesFlatBuffer()) {
      throw std::runtime_error(
          "Flatbuffer storage in a real table column not supported yet");
    }
    if (col_ti.get_physical_coord_cols() > 0) {
      std::vector<llvm::Value*> cols;
      const auto col_id = column_key.column_id;
      auto temp_column_key = column_key;
      bool fetch_physical_columns = fetch_column;
      for (auto i = 0; i < col_ti.get_physical_coord_cols(); i++) {
        temp_column_key.column_id = col_id + i + 1;
        const auto cd0 = get_column_descriptor(temp_column_key);
        CHECK(cd0);
        const auto col0_ti = cd0->columnType;
        CHECK(!cd0->isVirtualCol);
        const auto col0_var =
            makeExpr<Analyzer::ColumnVar>(col0_ti, temp_column_key, rte_idx);
        if (plan_state_->isColumnToFetch(temp_column_key)) {
          // sync the fetch status for all physical columns
          fetch_physical_columns = true;
        }
        const auto col = codegenColVar(col0_var.get(), fetch_physical_columns, false, co);
        cols.insert(cols.end(), col.begin(), col.end());
        if (!fetch_physical_columns && plan_state_->isLazyFetchColumn(col_var)) {
          plan_state_->addColumnToNotFetch(temp_column_key);
        }
      }
      if (!fetch_physical_columns && plan_state_->isLazyFetchColumn(col_var)) {
        plan_state_->addColumnToNotFetch(column_key);
      } else {
        plan_state_->addColumnToFetch(column_key);
      }
      return cols;
    }
  }
  const auto grouped_col_lv = resolveGroupedColumnReference(col_var);
  if (grouped_col_lv) {
    return {grouped_col_lv};
  }
  auto col_var_hash = boost::hash_value(col_var->toString());
  if (cgen_state_->isCountDistinctOnEncodedDate(col_var)) {
    boost::hash_combine(col_var_hash, "AVOID_DECODING");
  }
  const auto window_func_context =
      WindowProjectNodeContext::getActiveWindowFunctionContext(executor());
  // only generate the decoding code once; if a column has been previously
  // fetched in the generated IR, we'll reuse it
  // here, we do not just use (local) column id since our analyzer may cast the same
  // col_var with different types depending on the (aggregate) function that the col_var
  // is used i.e., SELECT COUNT(DISTINCT x), MIN(x) FROM ...
  if (!window_func_context) {
    auto it = cgen_state_->fetch_cache_.find(col_var_hash);
    if (it != cgen_state_->fetch_cache_.end()) {
      return {it->second};
    }
  }
  const auto hash_join_lhs = hashJoinLhs(col_var);
  // Note(jclay): This has been prone to cause failures in some bounding box intersection.
  // I believe most of the issues are worked out now, but a good place to check if
  // failures are happening.

  // Use the already fetched left-hand side of an equi-join if the types are identical.
  // Currently, types can only be different because of different underlying dictionaries.
  if (hash_join_lhs && hash_join_lhs->get_type_info() == col_var->get_type_info()) {
    if (plan_state_->isLazyFetchColumn(col_var)) {
      plan_state_->addColumnToFetch(col_var->getColumnKey(), true);
    }
    return codegen(hash_join_lhs.get(), fetch_column, co);
  }
  const auto& col_ti = col_var->get_type_info();
  const InputColDescriptor col_desc(column_key.column_id,
                                    column_key.table_id,
                                    column_key.db_id,
                                    col_var->get_rte_idx());
  auto pos_arg = posArg(col_var);
  if (window_func_context) {
    pos_arg = codegenWindowPosition(window_func_context, pos_arg);
  }
  auto col_byte_stream = colByteStream(col_var, fetch_column, hoist_literals);
  // A plain projection may request lazy fetch after another expression has already
  // required this column. Its decoding must still match the plan-wide input layout.
  if (update_query_plan && plan_state_->isColumnToFetch(column_key) &&
      plan_state_->canUseSegmentedColumnFetch(col_desc, col_ti, co.device_type)) {
    plan_state_->addColumnToFetchSegmented(col_desc);
  }
  const bool use_segmented_column_fetch =
      plan_state_->isColumnToFetchSegmented(col_desc) && !col_ti.is_varlen() &&
      !col_ti.usesFlatBuffer() && col_ti.get_size() > 0;
  if (plan_state_->isLazyFetchColumn(col_var)) {
    if (update_query_plan) {
      plan_state_->addColumnToNotFetch(col_var->getColumnKey());
    }
    return {codegenLazyFetchRowId(col_var, pos_arg)};
  }
  if (const auto fb_var =
          dynamic_cast<const Analyzer::GeoFlatBufferArrayVar*>(col_var)) {
    // One encoding part of a FlatBuffer-materialized temp geo column,
    // resolved to the row's (ptr,size) pair like a physical array column.
    auto* const i32_type = get_int_type(32, cgen_state_->context_);
    const auto part_idx = fb_var->partIndex();
    if (part_idx == Analyzer::GeoFlatBufferArrayVar::kBoundsPartIndex) {
      return {llvm::ConstantPointerNull::get(
                  llvm::Type::getDoublePtrTy(cgen_state_->context_)),
              cgen_state_->llInt(int32_t(0))};
    }
    if (part_idx == 0) {
      return {cgen_state_->emitExternalCall(
                  "flatbuffer_geo_coords",
                  llvm::Type::getInt8PtrTy(cgen_state_->context_),
                  {col_byte_stream, pos_arg}),
              cgen_state_->emitExternalCall(
                  "flatbuffer_geo_coords_size",
                  i32_type,
                  {col_byte_stream, pos_arg, cgen_state_->llInt(int64_t(0))})};
    }
    const int32_t sizes_level = fb_var->coordCols() - part_idx - 1;
    return {cgen_state_->emitExternalCall(
                "flatbuffer_geo_sizes",
                llvm::Type::getInt32PtrTy(cgen_state_->context_),
                {col_byte_stream, pos_arg, cgen_state_->llInt(sizes_level)}),
            cgen_state_->emitExternalCall(
                "flatbuffer_geo_sizes_count",
                i32_type,
                {col_byte_stream, pos_arg, cgen_state_->llInt(sizes_level)})};
  }
  if (col_ti.is_geometry() && column_key.table_id <= 0) {
    // Temp-table geo columns are materialized as a single FlatBuffer varlen
    // column. Emit already row-resolved (ptr,size) part values matching the
    // convention geo operator codegenLoads expects for non-column operands
    // (int32 sizes; coords size is a byte count).
    const int coord_cols = col_ti.get_physical_coord_cols();
    std::vector<llvm::Value*> geo_lvs;
    geo_lvs.emplace_back(cgen_state_->emitExternalCall(
        "flatbuffer_geo_coords",
        llvm::Type::getInt8PtrTy(cgen_state_->context_),
        {col_byte_stream, pos_arg}));
    geo_lvs.emplace_back(cgen_state_->emitExternalCall(
        "flatbuffer_geo_coords_size",
        get_int_type(32, cgen_state_->context_),
        {col_byte_stream, pos_arg, cgen_state_->llInt(int64_t(0))}));
    for (int i = 1; i < coord_cols; i++) {
      // Physical part i maps to sizes buffer (coord_cols - i - 1):
      // ring_sizes is innermost, poly_rings outermost.
      const int32_t sizes_level = coord_cols - i - 1;
      geo_lvs.emplace_back(cgen_state_->emitExternalCall(
          "flatbuffer_geo_sizes",
          llvm::Type::getInt32PtrTy(cgen_state_->context_),
          {col_byte_stream, pos_arg, cgen_state_->llInt(sizes_level)}));
      geo_lvs.emplace_back(cgen_state_->emitExternalCall(
          "flatbuffer_geo_sizes_count",
          get_int_type(32, cgen_state_->context_),
          {col_byte_stream, pos_arg, cgen_state_->llInt(sizes_level)}));
    }
    return geo_lvs;
  }
  if (col_ti.is_string() && col_ti.get_compression() == kENCODING_NONE) {
    const auto varlen_str_column_lvs =
        codegenVariableLengthStringColVar(col_byte_stream, pos_arg);
    if (!window_func_context) {
      auto it_ok = cgen_state_->fetch_cache_.insert(
          std::make_pair(col_var_hash, varlen_str_column_lvs));
      CHECK(it_ok.second);
    }
    return varlen_str_column_lvs;
  }
  if (col_ti.usesFlatBuffer()) {
    return {col_byte_stream};
  }
  if (col_ti.is_array() || col_ti.get_type() == kPOINT) {
    return {col_byte_stream};
  }
  if (window_func_context) {
    return {codegenFixedLengthColVarInWindow(
        col_var, col_byte_stream, pos_arg, co, window_func_context)};
  }
  llvm::Value* decode_byte_stream = col_byte_stream;
  llvm::Value* decode_pos = pos_arg;
  if (fetch_column &&
      plan_state_->isColumnToFetchSelectedDense(col_var->getColumnKey())) {
    auto* dense_pos = get_arg_by_name(cgen_state_->row_func_, "dense_pos");
    CHECK(dense_pos->getType()->isIntegerTy(64));
    decode_pos = dense_pos;
  }
  if (use_segmented_column_fetch) {
    decode_byte_stream = cgen_state_->emitCall(
        "segmented_column_ptr",
        {col_byte_stream,
         cgen_state_->castToTypeIn(pos_arg, 64),
         cgen_state_->llInt(static_cast<int64_t>(col_ti.get_size()))});
    decode_pos = cgen_state_->llInt(int64_t(0));
  }
  const auto fixed_length_column_lv =
      codegenFixedLengthColVar(col_var, decode_byte_stream, decode_pos);
  auto it_ok = cgen_state_->fetch_cache_.insert(
      std::make_pair(col_var_hash, std::vector<llvm::Value*>{fixed_length_column_lv}));
  return {it_ok.first->second};
}

llvm::Value* CodeGenerator::codegenWindowPosition(
    const WindowFunctionContext* window_func_context,
    llvm::Value* pos_arg) {
  AUTOMATIC_IR_METADATA(cgen_state_);
  if (window_func_context->elementCount() == 0) {
    // Empty windows have no position buffer. The row loop will not execute.
    return pos_arg;
  }
  const auto window_position = cgen_state_->emitCall(
      "row_number_window_func",
      {cgen_state_->llInt(reinterpret_cast<const int64_t>(window_func_context->output())),
       pos_arg});
  return window_position;
}

// Generate code for fixed length column types (number, timestamp or date,
// dictionary-encoded string)
llvm::Value* CodeGenerator::codegenFixedLengthColVar(
    const Analyzer::ColumnVar* col_var,
    llvm::Value* col_byte_stream,
    llvm::Value* pos_arg,
    const WindowFunctionContext* window_function_context) {
  AUTOMATIC_IR_METADATA(cgen_state_);
  const auto decoder = get_col_decoder(col_var, cgen_state_);
  auto dec_val = decoder->codegenDecode(col_byte_stream, pos_arg, cgen_state_->module_);
  cgen_state_->ir_builder_.Insert(dec_val);
  auto dec_type = dec_val->getType();
  llvm::Value* dec_val_cast{nullptr};
  const auto& col_ti = col_var->get_type_info();
  if (dec_type->isIntegerTy()) {
    auto dec_width = static_cast<llvm::IntegerType*>(dec_type)->getBitWidth();
    auto col_width = get_col_bit_width(col_var);
    dec_val_cast = cgen_state_->ir_builder_.CreateCast(
        static_cast<size_t>(col_width) > dec_width ? llvm::Instruction::CastOps::SExt
                                                   : llvm::Instruction::CastOps::Trunc,
        dec_val,
        get_int_type(col_width, cgen_state_->context_));
    bool adjust_fixed_enc_null = true;
    if (window_function_context &&
        window_function_context->getWindowFunction()->hasRangeModeFraming()) {
      // we only need to cast it to 8 byte iff it is encoded type
      // (i.e., the size of non-encoded timestamp type is 8 byte)
      const auto order_key_ti =
          window_function_context->getOrderKeyColumnBufferTypes().front();
      if (order_key_ti.is_timestamp() && order_key_ti.get_size() == 4) {
        adjust_fixed_enc_null = false;
      }
    }
    if (adjust_fixed_enc_null &&
        (col_ti.get_compression() == kENCODING_FIXED ||
         (col_ti.get_compression() == kENCODING_DICT && col_ti.get_size() < 4)) &&
        !col_ti.get_notnull()) {
      dec_val_cast = codgenAdjustFixedEncNull(dec_val_cast, col_ti);
    }
  } else {
    CHECK_EQ(kENCODING_NONE, col_ti.get_compression());
    CHECK(dec_type->isFloatTy() || dec_type->isDoubleTy());
    if (dec_type->isDoubleTy()) {
      CHECK(col_ti.get_type() == kDOUBLE);
    } else if (dec_type->isFloatTy()) {
      CHECK(col_ti.get_type() == kFLOAT);
    }
    dec_val_cast = dec_val;
  }
  CHECK(dec_val_cast);
  return dec_val_cast;
}

llvm::Value* CodeGenerator::codegenFixedLengthColVarInWindow(
    const Analyzer::ColumnVar* col_var,
    llvm::Value* col_byte_stream,
    llvm::Value* pos_arg,
    const CompilationOptions& co,
    const WindowFunctionContext* window_function_context) {
  AUTOMATIC_IR_METADATA(cgen_state_);
  const auto orig_bb = cgen_state_->ir_builder_.GetInsertBlock();
  const auto pos_valid_bb = llvm::BasicBlock::Create(
      cgen_state_->context_, "window.pos_valid", cgen_state_->current_func_);
  const auto pos_notvalid_bb = llvm::BasicBlock::Create(
      cgen_state_->context_, "window.pos_notvalid", cgen_state_->current_func_);
  const auto pos_is_valid =
      cgen_state_->ir_builder_.CreateICmpSGE(pos_arg, cgen_state_->llInt(int64_t(0)));
  if (window_function_context->getWindowFunction()->getKind() ==
      SqlWindowFunctionKind::NTH_VALUE) {
    // NTH_VALUE needs to return null if N > partition size
    // To do this, we store null value to the output buffer of the current row
    // if following requirements for processing NTH_VALUE are not satisfied
    // 1. current row is valid
    // 2. N < partition size that the current row is included
    const auto window_func_args = window_function_context->getWindowFunction()->getArgs();
    auto n_value_ptr = dynamic_cast<Analyzer::Constant*>(window_func_args[1].get());
    auto n_value_lv = cgen_state_->llInt((int64_t)n_value_ptr->get_constval().intval);
    CHECK(n_value_lv);

    auto partition_index_lv = executor_->codegenCurrentPartitionIndex(
        window_function_context, this, co, pos_arg);
    // # elems per partition
    const auto pi32_type =
        llvm::PointerType::get(get_int_type(32, cgen_state_->context_), 0);
    auto* partition_count_buf = window_function_context->getCountBuf(co.device_type);
    CHECK(partition_count_buf);
    auto const partition_count_buf_ptr_lvs = CodegenUtil::createPtrWithHoistedMemoryAddr(
        cgen_state_,
        this,
        co,
        cgen_state_->llInt(reinterpret_cast<int64_t>(partition_count_buf)),
        pi32_type,
        executor_->getAvailableDevicesToProcessQuery());
    CHECK_EQ(partition_count_buf_ptr_lvs.size(), 1u);
    auto partition_count_buf_ptr_lv = partition_count_buf_ptr_lvs.begin()->second;

    // # elems of the given partition
    const auto num_elem_current_partition_ptr =
        cgen_state_->ir_builder_.CreateGEP(get_int_type(32, cgen_state_->context_),
                                           partition_count_buf_ptr_lv,
                                           partition_index_lv);
    const auto num_elem_current_partition_lv = cgen_state_->castToTypeIn(
        cgen_state_->ir_builder_.CreateLoad(
            num_elem_current_partition_ptr->getType()->getPointerElementType(),
            num_elem_current_partition_ptr),
        64);
    auto is_valid_n_value_lv = cgen_state_->ir_builder_.CreateICmpSLT(
        n_value_lv, num_elem_current_partition_lv, "is_valid_nth_value");
    auto cond_lv = cgen_state_->ir_builder_.CreateAnd(
        is_valid_n_value_lv, pos_is_valid, "is_valid_row_for_nth_value");
    // return the current row value iff 1) it is a valid row and 2) N < partition_size
    cgen_state_->ir_builder_.CreateCondBr(cond_lv, pos_valid_bb, pos_notvalid_bb);
  } else {
    // return the current row value if it is valid
    cgen_state_->ir_builder_.CreateCondBr(pos_is_valid, pos_valid_bb, pos_notvalid_bb);
  }
  cgen_state_->ir_builder_.SetInsertPoint(pos_valid_bb);
  const auto fixed_length_column_lv = codegenFixedLengthColVar(
      col_var, col_byte_stream, pos_arg, window_function_context);
  cgen_state_->ir_builder_.CreateBr(pos_notvalid_bb);
  cgen_state_->ir_builder_.SetInsertPoint(pos_notvalid_bb);
  const auto window_func_call_phi =
      cgen_state_->ir_builder_.CreatePHI(fixed_length_column_lv->getType(), 2);
  window_func_call_phi->addIncoming(fixed_length_column_lv, pos_valid_bb);
  const auto& col_ti = col_var->get_type_info();
  const auto null_lv =
      col_ti.is_fp() ? static_cast<llvm::Value*>(cgen_state_->inlineFpNull(col_ti))
                     : static_cast<llvm::Value*>(cgen_state_->inlineIntNull(col_ti));
  window_func_call_phi->addIncoming(null_lv, orig_bb);
  return window_func_call_phi;
}

std::vector<llvm::Value*> CodeGenerator::codegenVariableLengthStringColVar(
    llvm::Value* col_byte_stream,
    llvm::Value* pos_arg) {
  AUTOMATIC_IR_METADATA(cgen_state_);
  // real (not dictionary-encoded) strings; store the pointer to the payload
  auto* const string_view = cgen_state_->emitExternalCall(
      "string_decode", createStringViewStructType(), {col_byte_stream, pos_arg});
  auto* str_lv = cgen_state_->ir_builder_.CreateExtractValue(string_view, 0);
  auto* len_lv = cgen_state_->ir_builder_.CreateExtractValue(string_view, 1);
  len_lv = cgen_state_->ir_builder_.CreateTrunc(
      len_lv, llvm::Type::getInt32Ty(cgen_state_->context_));
  return {string_view, str_lv, len_lv};
}

llvm::Value* CodeGenerator::codegenRowId(const Analyzer::ColumnVar* col_var,
                                         const CompilationOptions& co) {
  AUTOMATIC_IR_METADATA(cgen_state_);
  const auto offset_lv = cgen_state_->frag_offsets_[adjusted_range_table_index(col_var)];
  llvm::Value* start_rowid_lv{nullptr};
  const auto& table_generation = executor()->getTableGeneration(col_var->getTableKey());
  if (table_generation.start_rowid > 0) {
    // Apply table-generation start rowid offset to produce globally unique row ids.
    Datum d;
    d.bigintval = table_generation.start_rowid;
    const auto start_rowid = makeExpr<Analyzer::Constant>(kBIGINT, false, d);
    const auto start_rowid_lvs = codegen(start_rowid.get(), kENCODING_NONE, {}, co);
    CHECK_EQ(size_t(1), start_rowid_lvs.size());
    start_rowid_lv = start_rowid_lvs.front();
  }
  auto rowid_lv = posArg(col_var);
  if (offset_lv) {
    rowid_lv = cgen_state_->ir_builder_.CreateAdd(rowid_lv, offset_lv);
  } else if (col_var->get_rte_idx() > 0) {
    auto frag_off_ptr = get_arg_by_name(cgen_state_->row_func_, "frag_row_off");
    auto input_off_ptr = cgen_state_->ir_builder_.CreateGEP(
        frag_off_ptr->getType()->getScalarType()->getPointerElementType(),
        frag_off_ptr,
        cgen_state_->llInt(int32_t(col_var->get_rte_idx())));
    auto rowid_offset_lv = cgen_state_->ir_builder_.CreateLoad(
        input_off_ptr->getType()->getPointerElementType(), input_off_ptr);
    rowid_lv = cgen_state_->ir_builder_.CreateAdd(rowid_lv, rowid_offset_lv);
  }
  if (table_generation.start_rowid > 0) {
    CHECK(start_rowid_lv);
    rowid_lv = cgen_state_->ir_builder_.CreateAdd(rowid_lv, start_rowid_lv);
  }
  return rowid_lv;
}

llvm::Value* CodeGenerator::codegenLazyFetchRowId(const Analyzer::ColumnVar* col_var,
                                                  llvm::Value* pos_arg) {
  AUTOMATIC_IR_METADATA(cgen_state_);
  const int rte_idx = adjusted_range_table_index(col_var);
  CHECK_LT(static_cast<size_t>(rte_idx), cgen_state_->frag_offsets_.size());

  const auto offset_lv = cgen_state_->frag_offsets_[rte_idx];
  if (!g_enable_result_reduction_pipeline) {
    return rte_idx > 0 && offset_lv
               ? cgen_state_->ir_builder_.CreateAdd(pos_arg, offset_lv)
               : pos_arg;
  }
  if (offset_lv) {
    return cgen_state_->ir_builder_.CreateAdd(pos_arg, offset_lv);
  }

  if (rte_idx <= 0) {
    return pos_arg;
  }

  auto frag_off_ptr = get_arg_by_name(cgen_state_->row_func_, "frag_row_off");
  auto input_off_ptr = cgen_state_->ir_builder_.CreateGEP(
      frag_off_ptr->getType()->getScalarType()->getPointerElementType(),
      frag_off_ptr,
      cgen_state_->llInt(int32_t(rte_idx)));
  auto rowid_offset_lv = cgen_state_->ir_builder_.CreateLoad(
      input_off_ptr->getType()->getPointerElementType(), input_off_ptr);
  return cgen_state_->ir_builder_.CreateAdd(pos_arg, rowid_offset_lv);
}

namespace {

SQLTypes get_phys_int_type(const size_t byte_sz) {
  switch (byte_sz) {
    case 1:
      return kBOOLEAN;
    // TODO: kTINYINT
    case 2:
      return kSMALLINT;
    case 4:
      return kINT;
    case 8:
      return kBIGINT;
    default:
      CHECK(false);
  }
  return kNULLT;
}

}  // namespace

llvm::Value* CodeGenerator::codgenAdjustFixedEncNull(llvm::Value* val,
                                                     const SQLTypeInfo& col_ti) {
  AUTOMATIC_IR_METADATA(cgen_state_);
  CHECK_LT(col_ti.get_size(), col_ti.get_logical_size());
  const auto col_phys_width = col_ti.get_size() * 8;
  auto from_typename = "int" + std::to_string(col_phys_width) + "_t";
  auto adjusted = cgen_state_->ir_builder_.CreateCast(
      llvm::Instruction::CastOps::Trunc,
      val,
      get_int_type(col_phys_width, cgen_state_->context_));
  if (col_ti.get_compression() == kENCODING_DICT) {
    from_typename = "u" + from_typename;
    llvm::Value* from_null{nullptr};
    switch (col_ti.get_size()) {
      case 1:
        from_null = cgen_state_->llInt(std::numeric_limits<uint8_t>::max());
        break;
      case 2:
        from_null = cgen_state_->llInt(std::numeric_limits<uint16_t>::max());
        break;
      default:
        CHECK(false);
    }
    return cgen_state_->emitCall(
        "cast_" + from_typename + "_to_" + numeric_type_name(col_ti) + "_nullable",
        {adjusted, from_null, cgen_state_->inlineIntNull(col_ti)});
  }
  SQLTypeInfo col_phys_ti(get_phys_int_type(col_ti.get_size()),
                          col_ti.get_dimension(),
                          col_ti.get_scale(),
                          false,
                          kENCODING_NONE,
                          0,
                          col_ti.get_subtype());
  return cgen_state_->emitCall(
      "cast_" + from_typename + "_to_" + numeric_type_name(col_ti) + "_nullable",
      {adjusted,
       cgen_state_->inlineIntNull(col_phys_ti),
       cgen_state_->inlineIntNull(col_ti)});
}

llvm::Value* CodeGenerator::foundOuterJoinMatch(const size_t nesting_level) const {
  CHECK_GE(nesting_level, size_t(1));
  CHECK_LE(nesting_level,
           static_cast<size_t>(cgen_state_->outer_join_match_found_per_level_.size()));
  return cgen_state_->outer_join_match_found_per_level_[nesting_level - 1];
}

llvm::Value* CodeGenerator::replaceStoredEmptyText(llvm::Value* value,
                                                   int32_t storage_sentinel,
                                                   int32_t empty_id,
                                                   const CompilationOptions& co) {
  CHECK(value->getType()->isIntegerTy(32));
  Datum id{};
  id.intval = empty_id;
  const auto literal = makeExpr<Analyzer::Constant>(SQLTypeInfo(kINT), false, id);
  auto* empty_lv = codegen(literal.get(), true, co).front();
  auto& ir = cgen_state_->ir_builder_;
  return ir.CreateSelect(
      ir.CreateICmpEQ(value, cgen_state_->llInt(storage_sentinel)), empty_lv, value);
}

std::vector<llvm::Value*> CodeGenerator::codegenOuterJoinNullPlaceholder(
    const Analyzer::ColumnVar* col_var,
    const bool fetch_column,
    const CompilationOptions& co) {
  AUTOMATIC_IR_METADATA(cgen_state_);
  const auto grouped_col_lv = resolveGroupedColumnReference(col_var);
  if (grouped_col_lv) {
    return {grouped_col_lv};
  }
  const auto outer_join_args_bb = llvm::BasicBlock::Create(
      cgen_state_->context_, "outer_join_args", cgen_state_->current_func_);
  const auto outer_join_nulls_bb = llvm::BasicBlock::Create(
      cgen_state_->context_, "outer_join_nulls", cgen_state_->current_func_);
  const auto phi_bb = llvm::BasicBlock::Create(
      cgen_state_->context_, "outer_join_phi", cgen_state_->current_func_);
  const auto outer_join_match_lv = foundOuterJoinMatch(col_var->get_rte_idx());
  CHECK(outer_join_match_lv);
  cgen_state_->ir_builder_.CreateCondBr(
      outer_join_match_lv, outer_join_args_bb, outer_join_nulls_bb);
  const auto back_from_outer_join_bb = llvm::BasicBlock::Create(
      cgen_state_->context_, "back_from_outer_join", cgen_state_->current_func_);
  cgen_state_->ir_builder_.SetInsertPoint(outer_join_args_bb);
  Executor::FetchCacheAnchor anchor(cgen_state_);
  const auto empty_id = !col_var->get_type_info().get_notnull()
                            ? executor()->getStoredEmptyTextId(col_var)
                            : std::nullopt;
  if (empty_id) {
    plan_state_->addColumnToFetch(col_var->getColumnKey());
  }
  auto orig_lvs = codegenColVar(col_var, fetch_column || empty_id.has_value(), true, co);
  if (empty_id) {
    orig_lvs.front() = replaceStoredEmptyText(orig_lvs.front(), NULL_INT, *empty_id, co);
  }
  // sometimes col_var used in the join qual needs to cast its column to sync with
  // the target join column's type which generates a code with a new bb like cast_bb
  // if so, we need to keep that bb to correctly construct phi_bb
  // i.e., use cast_bb instead of outer_join_args_bb for the "casted" column
  // which is the right end point
  const auto needs_casting_col_var = needCastForHashJoinLhs(col_var);
  auto* cast_bb = cgen_state_->ir_builder_.GetInsertBlock();
  cgen_state_->ir_builder_.CreateBr(phi_bb);
  cgen_state_->ir_builder_.SetInsertPoint(outer_join_nulls_bb);
  const auto& null_ti = col_var->get_type_info();
  // since this represents a null constant, what value the datum object contains is
  // meaningless we need to know what type we need to create a null constant and `null_ti`
  // contains it
  const auto null_constant = makeExpr<Analyzer::Constant>(null_ti, true, Datum{0});
  auto const null_target_lvs = codegen(null_constant.get(), fetch_column, co);
  cgen_state_->ir_builder_.CreateBr(phi_bb);
  CHECK_EQ(orig_lvs.size(), null_target_lvs.size());
  cgen_state_->ir_builder_.SetInsertPoint(phi_bb);
  std::vector<llvm::Value*> target_lvs;
  for (size_t i = 0; i < orig_lvs.size(); ++i) {
    const auto target_type = orig_lvs[i]->getType();
    const auto null_type = null_target_lvs[i]->getType();
    CHECK_EQ(target_type, null_type);
    auto target_phi = cgen_state_->ir_builder_.CreatePHI(target_type, 2);
    const auto orig_lvs_bb = needs_casting_col_var ? cast_bb : outer_join_args_bb;
    target_phi->addIncoming(orig_lvs[i], orig_lvs_bb);
    target_phi->addIncoming(null_target_lvs[i], outer_join_nulls_bb);
    target_lvs.push_back(target_phi);
  }
  cgen_state_->ir_builder_.CreateBr(back_from_outer_join_bb);
  cgen_state_->ir_builder_.SetInsertPoint(back_from_outer_join_bb);
  return target_lvs;
}

llvm::Value* CodeGenerator::resolveGroupedColumnReference(
    const Analyzer::ColumnVar* col_var) {
  if (col_var->get_rte_idx() >= 0) {
    return nullptr;
  }
  const auto& column_key = col_var->getColumnKey();
  CHECK((column_key.column_id == 0) ||
        (col_var->get_rte_idx() >= 0 && column_key.table_id > 0));
  const auto var = dynamic_cast<const Analyzer::Var*>(col_var);
  CHECK(var);
  const auto var_no = var->get_varno();
  CHECK_GE(var_no, 1);
  if (var->get_which_row() == Analyzer::Var::kGROUPBY) {
    CHECK_LE(static_cast<size_t>(var_no), cgen_state_->group_by_expr_cache_.size());
    return cgen_state_->group_by_expr_cache_[var_no - 1];
  }
  return nullptr;
}

// returns the byte stream argument and the position for the given column
llvm::Value* CodeGenerator::colByteStream(const Analyzer::ColumnVar* col_var,
                                          const bool fetch_column,
                                          const bool hoist_literals) {
  CHECK_GE(cgen_state_->row_func_->arg_size(), size_t(3));
  const auto stream_arg_name =
      "col_buf" + std::to_string(plan_state_->getLocalColumnId(col_var, fetch_column));
  auto* arg = get_arg_by_name(cgen_state_->row_func_, stream_arg_name);
  CHECK(arg->getType() == llvm::Type::getInt8PtrTy(cgen_state_->context_));
  return arg;
}

llvm::Value* CodeGenerator::posArg(const Analyzer::Expr* expr) const {
  AUTOMATIC_IR_METADATA(cgen_state_);
  const auto col_var = dynamic_cast<const Analyzer::ColumnVar*>(expr);
  if (col_var && col_var->get_rte_idx() > 0) {
    const auto hash_pos_it =
        cgen_state_->scan_idx_to_hash_pos_.find(col_var->get_rte_idx());
    CHECK(hash_pos_it != cgen_state_->scan_idx_to_hash_pos_.end());
    if (hash_pos_it->second->getType()->isPointerTy()) {
      CHECK(hash_pos_it->second->getType()->getPointerElementType()->isIntegerTy(32));
      llvm::Value* result = cgen_state_->ir_builder_.CreateLoad(
          hash_pos_it->second->getType()->getPointerElementType(), hash_pos_it->second);
      result = cgen_state_->ir_builder_.CreateSExt(
          result, get_int_type(64, cgen_state_->context_));
      return result;
    }
    return hash_pos_it->second;
  }
  auto* arg = get_arg_by_name(cgen_state_->row_func_, "pos");
  CHECK(arg->getType()->isIntegerTy(64));
  return arg;
}

llvm::Value* CodeGenerator::codegenOffsetInFragment(
    const Analyzer::OffsetInFragment* offset_in_fragment) const {
  AUTOMATIC_IR_METADATA(cgen_state_);
  // get rte_idx from col var and validate
  auto col_var = offset_in_fragment->getColVar();
  CHECK(col_var);
  return codegenOffsetInFragmentImpl(col_var.get());
}

llvm::Value* CodeGenerator::codegenOffsetInFragmentImpl(
    const Analyzer::ColumnVar* col_var) const {
  return posArg(col_var);
}

llvm::Value* CodeGenerator::codegenFragmentId(
    const Analyzer::FragmentId* fragment_id) const {
  AUTOMATIC_IR_METADATA(cgen_state_);
  // get rte_idx from col var and validate
  auto col_var = fragment_id->getColVar();
  CHECK(col_var);
  return codegenFragmentIdImpl(col_var.get());
}

llvm::Value* CodeGenerator::codegenFragmentIdImpl(
    const Analyzer::ColumnVar* col_var) const {
  auto const rte_idx = col_var->get_rte_idx();
  CHECK_GE(rte_idx, 0);
  // get frag_id base ptr and ensure type
  auto* frag_id_ptr = get_arg_by_name(cgen_state_->row_func_, "frag_id");
  CHECK(frag_id_ptr->getType()->isPointerTy());
  CHECK(frag_id_ptr->getType()->getPointerElementType()->isIntegerTy(32));
  // offset for rte idx
  auto frag_id_for_rte_idx_ptr = cgen_state_->ir_builder_.CreateGEP(
      frag_id_ptr->getType()->getScalarType()->getPointerElementType(),
      frag_id_ptr,
      cgen_state_->llInt(rte_idx));
  // get pointer and ensure type
  CHECK(frag_id_for_rte_idx_ptr->getType()->isPointerTy());
  CHECK(frag_id_for_rte_idx_ptr->getType()->getPointerElementType()->isIntegerTy(32));
  // fetch the value
  llvm::Value* value = cgen_state_->ir_builder_.CreateLoad(
      frag_id_for_rte_idx_ptr->getType()->getPointerElementType(),
      frag_id_for_rte_idx_ptr);
  // sign-extend to i64 and return
  return cgen_state_->ir_builder_.CreateSExt(value,
                                             get_int_type(64, cgen_state_->context_));
}

llvm::Value* CodeGenerator::codegenFragmentIdAndOffset(
    const Analyzer::FragmentIdAndOffset* fragment_id_and_offset) const {
  AUTOMATIC_IR_METADATA(cgen_state_);
  // get rte_idx from col var and validate
  auto col_var = fragment_id_and_offset->getColVar();
  CHECK(col_var);
  llvm::Value* fragment_id = codegenFragmentIdImpl(col_var.get());
  llvm::Value* offset_in_fragment = codegenOffsetInFragmentImpl(col_var.get());
  CHECK(fragment_id->getType()->isIntegerTy(64));
  CHECK(offset_in_fragment->getType()->isIntegerTy(64));
  // result = (fragment_id << 32) | offset_in_fragment;
  llvm::Value* k32 = llvm::ConstantInt::get(get_int_type(64, cgen_state_->context_), 32u);
  return cgen_state_->ir_builder_.CreateOr(
      cgen_state_->ir_builder_.CreateShl(fragment_id, k32), offset_in_fragment);
}

// todo (yoonmin) : we have to revisit this logic and its usage
// when supporting join between more types beyond integer-like types, i.e., float
const Analyzer::Expr* remove_cast_to_int(const Analyzer::Expr* expr) {
  const auto uoper = dynamic_cast<const Analyzer::UOper*>(expr);
  if (!uoper || uoper->get_optype() != kCAST) {
    return nullptr;
  }
  const auto& target_ti = uoper->get_type_info();
  if (!target_ti.is_integer()) {
    return nullptr;
  }
  return uoper->get_operand();
}

std::shared_ptr<const Analyzer::Expr> CodeGenerator::hashJoinLhs(
    const Analyzer::ColumnVar* rhs) const {
  for (const auto& tautological_eq : plan_state_->join_info_.equi_join_tautologies_) {
    CHECK(IS_EQUIVALENCE(tautological_eq->get_optype()));
    if (dynamic_cast<const Analyzer::ExpressionTuple*>(
            tautological_eq->get_left_operand())) {
      auto lhs_col = hashJoinLhsTuple(rhs, tautological_eq.get());
      if (lhs_col) {
        return lhs_col;
      }
    } else {
      auto eq_right_op = tautological_eq->get_right_operand();
      if (!rhs->get_type_info().is_string()) {
        eq_right_op = remove_cast_to_int(eq_right_op);
      }
      if (!eq_right_op) {
        eq_right_op = tautological_eq->get_right_operand();
      }
      if (*eq_right_op == *rhs) {
        auto eq_left_op = tautological_eq->get_left_operand();
        if (!eq_left_op->get_type_info().is_string()) {
          eq_left_op = remove_cast_to_int(eq_left_op);
        }
        if (!eq_left_op) {
          eq_left_op = tautological_eq->get_left_operand();
        }
        if (eq_left_op->get_type_info().is_geometry()) {
          // skip cast for a geospatial lhs, since the rhs is likely to be a geospatial
          // physical col without geospatial type info
          return nullptr;
        }
        if (is_constructed_point(eq_left_op)) {
          // skip cast for a constructed point lhs
          return nullptr;
        }
        auto eq_left_op_col = dynamic_cast<const Analyzer::ColumnVar*>(eq_left_op);
        if (!eq_left_op_col) {
          if (dynamic_cast<const Analyzer::StringOper*>(eq_left_op)) {
            return nullptr;
          }
          if (dynamic_cast<const Analyzer::FunctionOper*>(eq_left_op)) {
            return nullptr;
          }
          auto const cast_expr = dynamic_cast<const Analyzer::UOper*>(eq_left_op);
          if (cast_expr && cast_expr->get_type_info().is_date()) {
            // sometimes we add cast operator explicitly when dealing w/ a join between
            // (encoded) date types. And we have necessary casting logic for hash join
            // depending on encoding types for date column.
            // Therefore, we can just pass the column variable it is originated from
            eq_left_op_col =
                dynamic_cast<const Analyzer::ColumnVar*>(cast_expr->get_operand());
          }
        }
        CHECK(eq_left_op_col) << "Expect Analyzer::ColumnVar* type expression: "
                              << eq_left_op->toString();
        if (eq_left_op_col->get_rte_idx() != 0) {
          return nullptr;
        }
        if (rhs->get_type_info().is_string()) {
          return eq_left_op->deep_copy();
        }
        if (rhs->get_type_info().is_array()) {
          // Note(jclay): Can this be restored from copy as above?
          // If we fall through to the below return statement,
          // a superfulous cast from DOUBLE[] to DOUBLE[] is made and
          // this fails at a later stage in codegen.
          return nullptr;
        }
        return makeExpr<Analyzer::UOper>(
            rhs->get_type_info(), false, kCAST, eq_left_op->deep_copy());
      }
    }
  }
  return nullptr;
}

bool CodeGenerator::needCastForHashJoinLhs(const Analyzer::ColumnVar* rhs) const {
  for (const auto& tautological_eq : plan_state_->join_info_.equi_join_tautologies_) {
    CHECK(IS_EQUIVALENCE(tautological_eq->get_optype()));
    if (dynamic_cast<const Analyzer::ExpressionTuple*>(
            tautological_eq->get_left_operand())) {
      auto lhs_col = hashJoinLhsTuple(rhs, tautological_eq.get());
      if (lhs_col) {
        // our join column normalizer falls back to the loop join
        // when columns of two join tables do not have the same types
        // todo (yoonmin): relax this
        return false;
      }
    } else {
      auto eq_right_op = tautological_eq->get_right_operand();
      if (!rhs->get_type_info().is_string()) {
        eq_right_op = remove_cast_to_int(eq_right_op);
      }
      if (!eq_right_op) {
        eq_right_op = tautological_eq->get_right_operand();
      }
      if (*eq_right_op == *rhs) {
        auto eq_left_op = tautological_eq->get_left_operand();
        if (!eq_left_op->get_type_info().is_string()) {
          eq_left_op = remove_cast_to_int(eq_left_op);
        }
        if (!eq_left_op) {
          eq_left_op = tautological_eq->get_left_operand();
        }
        if (eq_left_op->get_type_info().is_geometry()) {
          // skip cast for a geospatial lhs, since the rhs is likely to be a geospatial
          // physical col without geospatial type info
          return false;
        }
        if (is_constructed_point(eq_left_op)) {
          // skip cast for a constructed point lhs
          return false;
        }
        auto eq_left_op_col = dynamic_cast<const Analyzer::ColumnVar*>(eq_left_op);
        if (!eq_left_op_col) {
          if (dynamic_cast<const Analyzer::StringOper*>(eq_left_op)) {
            return false;
          }
          if (dynamic_cast<const Analyzer::FunctionOper*>(eq_left_op)) {
            return false;
          }
        }
        CHECK(eq_left_op_col);
        if (eq_left_op_col->get_rte_idx() != 0) {
          return false;
        }
        if (rhs->get_type_info().is_string()) {
          return false;
        }
        if (rhs->get_type_info().is_array()) {
          return false;
        }
        return true;
      }
    }
  }
  return false;
}

std::shared_ptr<const Analyzer::ColumnVar> CodeGenerator::hashJoinLhsTuple(
    const Analyzer::ColumnVar* rhs,
    const Analyzer::BinOper* tautological_eq) const {
  const auto lhs_tuple_expr =
      dynamic_cast<const Analyzer::ExpressionTuple*>(tautological_eq->get_left_operand());
  const auto rhs_tuple_expr = dynamic_cast<const Analyzer::ExpressionTuple*>(
      tautological_eq->get_right_operand());
  CHECK(lhs_tuple_expr && rhs_tuple_expr);
  const auto& lhs_tuple = lhs_tuple_expr->getTuple();
  const auto& rhs_tuple = rhs_tuple_expr->getTuple();
  CHECK_EQ(lhs_tuple.size(), rhs_tuple.size());
  for (size_t i = 0; i < lhs_tuple.size(); ++i) {
    if (*rhs_tuple[i] == *rhs) {
      const auto lhs_col =
          std::static_pointer_cast<const Analyzer::ColumnVar>(lhs_tuple[i]);
      return lhs_col->get_rte_idx() == 0 ? lhs_col : nullptr;
    }
  }
  return nullptr;
}
