/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file    StringDictionaryTranslationMgr.cpp
 * @brief
 *
 */

#include "StringDictionaryTranslationMgr.h"

#include "CodeGenerator.h"
#include "Execute.h"
#ifdef HAVE_CUDA
#include "DataMgr/Allocators/CudaAllocator.h"
#include "GpuMemUtils.h"
#endif  // HAVE_CUDA
#include "Parser/ParserNode.h"
#include "ResultSetDictionaryKey.h"
#include "RuntimeFunctions.h"
#include "Shared/StringTransform.h"
#include "Shared/checked_alloc.h"
#include "StringDictionary/StringDictionaryProxy.h"

#ifdef HAVE_TBB
#include <tbb/parallel_for.h>
#endif  // HAVE_TBB

#include <algorithm>
#include <map>
#include <utility>

extern bool g_enable_result_reduction_pipeline;
extern size_t g_jump_buffer_min_h2d_transfer_threshold;
bool g_enable_parallel_dictionary_uploads{false};
bool g_enable_packed_dictionary_uploads{false};

bool one_or_more_string_ops_is_null(
    const std::vector<StringOps_Namespace::StringOpInfo>& string_op_infos) {
  for (const auto& string_op_info : string_op_infos) {
    if (string_op_info.hasNullLiteralArg()) {
      return true;
    }
  }
  return false;
}

namespace {
#ifdef HAVE_CUDA
auto upload_translation_buffer(Data_Namespace::DataMgr* data_mgr,
                               CUstream stream,
                               const int8_t* src,
                               size_t num_bytes,
                               int device_id,
                               std::string_view tag) {
  auto buffer = std::shared_ptr<Data_Namespace::AbstractBuffer>(
      CudaAllocator::allocGpuAbstractBuffer(data_mgr, num_bytes, device_id),
      [data_mgr](auto* owned_buffer) noexcept {
        try {
          data_mgr->free(owned_buffer);
        } catch (const std::exception& e) {
          LOG(ERROR) << "Failed to release string translation GPU buffer: " << e.what();
        } catch (...) {
          LOG(ERROR) << "Failed to release string translation GPU buffer";
        }
      });
  copy_to_nvidia_gpu(data_mgr,
                     stream,
                     reinterpret_cast<CUdeviceptr>(buffer->getMemoryPtr()),
                     src,
                     num_bytes,
                     device_id,
                     tag);
  return buffer;
}
#endif
}  // namespace

StringDictionaryTranslationMgr::StringDictionaryTranslationMgr(
    const shared::StringDictKey& source_string_dict_key,
    const shared::StringDictKey& dest_string_dict_key,
    const bool translate_intersection_only,
    const SQLTypeInfo& output_ti,
    const std::vector<StringOps_Namespace::StringOpInfo>& string_op_infos,
    const Data_Namespace::MemoryLevel memory_level,
    const std::set<int>& device_ids,
    Executor* executor,
    Data_Namespace::DataMgr* data_mgr,
    const bool delay_translation,
    int32_t const* src_to_tmp_trans_map)
    : source_string_dict_key_(source_string_dict_key)
    , dest_string_dict_key_(dest_string_dict_key)
    , translate_intersection_only_(translate_intersection_only)
    , output_ti_(output_ti)
    , string_op_infos_(string_op_infos)
    , has_null_string_op_(one_or_more_string_ops_is_null(string_op_infos))
    , memory_level_(memory_level)
    , device_ids_(device_ids)
    , executor_(executor)
    , data_mgr_(data_mgr)
    , dest_type_is_string_(true)
    , source_sd_to_temp_sd_translation_map_(src_to_tmp_trans_map) {
#ifdef HAVE_CUDA
  CHECK(memory_level_ == Data_Namespace::CPU_LEVEL ||
        memory_level_ == Data_Namespace::GPU_LEVEL);
#else
  CHECK_EQ(Data_Namespace::CPU_LEVEL, memory_level_);
#endif  // HAVE_CUDA
  if (!delay_translation && !has_null_string_op_) {
    buildTranslationMap();
    createKernelBuffers();
  }
}

StringDictionaryTranslationMgr::StringDictionaryTranslationMgr(
    const shared::StringDictKey& source_string_dict_key,
    const SQLTypeInfo& output_ti,
    const std::vector<StringOps_Namespace::StringOpInfo>& string_op_infos,
    const Data_Namespace::MemoryLevel memory_level,
    const std::set<int>& device_ids,
    Executor* executor,
    Data_Namespace::DataMgr* data_mgr,
    const bool delay_translation)
    : source_string_dict_key_(source_string_dict_key)
    , dest_string_dict_key_({-1, -1})
    , translate_intersection_only_(true)
    , output_ti_(output_ti)
    , string_op_infos_(string_op_infos)
    , has_null_string_op_(one_or_more_string_ops_is_null(string_op_infos))
    , memory_level_(memory_level)
    , device_ids_(device_ids)
    , executor_(executor)
    , data_mgr_(data_mgr)
    , dest_type_is_string_(false)
    , source_sd_to_temp_sd_translation_map_(nullptr) {
#ifdef HAVE_CUDA
  CHECK(memory_level_ == Data_Namespace::CPU_LEVEL ||
        memory_level == Data_Namespace::GPU_LEVEL);
#else
  CHECK_EQ(Data_Namespace::CPU_LEVEL, memory_level_);
#endif  // HAVE_CUDA
  const auto& last_string_op_info = string_op_infos.back();
  CHECK(!last_string_op_info.getReturnType().is_string());
  if (!delay_translation && !has_null_string_op_) {
    buildTranslationMap();
    createKernelBuffers();
  }
}

void StringDictionaryTranslationMgr::buildTranslationMap() {
  if (dest_type_is_string_) {
    host_translation_map_ = executor_->getStringProxyTranslationMap(
        source_string_dict_key_,
        dest_string_dict_key_,
        translate_intersection_only_
            ? RowSetMemoryOwner::StringTranslationType::SOURCE_INTERSECTION
            : RowSetMemoryOwner::StringTranslationType::SOURCE_UNION,
        string_op_infos_,
        executor_->getRowSetMemoryOwner(),
        true);
  } else {
    host_numeric_translation_map_ =
        executor_->getStringProxyNumericTranslationMap(source_string_dict_key_,
                                                       string_op_infos_,
                                                       executor_->getRowSetMemoryOwner(),
                                                       true);
  }
}

void StringDictionaryTranslationMgr::createKernelBuffers() {
#ifdef HAVE_CUDA
  if (memory_level_ == Data_Namespace::GPU_LEVEL) {
    size_t translation_map_size_bytes = mapSize();
    const auto row_set_mem_owner =
        g_enable_result_reduction_pipeline ? executor_->getRowSetMemoryOwner() : nullptr;
    const auto* host_data = data();
    std::shared_ptr<const int8_t[]> packed;
    if (g_enable_packed_dictionary_uploads && g_enable_parallel_dictionary_uploads &&
        row_set_mem_owner && dest_type_is_string_ && source_string_dict_key_.db_id > 0 &&
        source_string_dict_key_ == dest_string_dict_key_ &&
        output_ti_.get_logical_size() == sizeof(int32_t) && !string_op_infos_.empty() &&
        device_ids_.size() > 1 && host_translation_map_ &&
        host_translation_map_->size() >= g_jump_buffer_min_h2d_transfer_threshold) {
      auto* proxy = executor_->getStringDictionaryProxy(source_string_dict_key_, true);
      packed = proxy->packedSelfTranslation(host_translation_map_);
    }
    // Preserve the immutable map's identity for device reuse. The owner also
    // keys on byte count, so the full-width and packed layouts cannot alias.
    packed_ids_ = bool(packed);
    const auto* payload = packed ? packed.get() : host_data;
    if (packed) {
      translation_map_size_bytes = host_translation_map_->size();
      VLOG(1) << "Packed dictionary bytes=" << translation_map_size_bytes;
    }
    if (g_enable_parallel_dictionary_uploads && row_set_mem_owner &&
        device_ids_.size() > 1 && translation_map_size_bytes &&
        translation_map_size_bytes >= g_jump_buffer_min_h2d_transfer_threshold) {
      std::map<int, CUstream> streams;
      for (const int id : device_ids_) {
        streams.emplace(id, executor_->getCudaStream(id));
      }
      row_set_mem_owner->prefetchStringProxyTranslationDeviceBuffers(
          host_data,
          device_ids_,
          translation_map_size_bytes,
          [&, data_mgr = data_mgr_](int id) {
            return upload_translation_buffer(data_mgr,
                                             std::as_const(streams).at(id),
                                             payload,
                                             translation_map_size_bytes,
                                             id,
                                             "Dictionary translation buffer");
          });
    }
    for (auto device_id : device_ids_) {
      auto cuda_stream = executor_->getCudaStream(device_id);
      auto upload = [&] {
        return upload_translation_buffer(data_mgr_,
                                         cuda_stream,
                                         payload,
                                         translation_map_size_bytes,
                                         device_id,
                                         "Dictionary translation buffer");
      };

      Data_Namespace::AbstractBuffer* abstract_buffer{nullptr};
      if (row_set_mem_owner) {
        abstract_buffer = row_set_mem_owner->getOrAddStringProxyTranslationDeviceBuffer(
            host_data, device_id, translation_map_size_bytes, upload);
      } else {
        abstract_buffer =
            device_buffers_.emplace(device_id, upload()).first->second.get();
      }
      kernel_translation_maps_.emplace(
          device_id, reinterpret_cast<int8_t*>(abstract_buffer->getMemoryPtr()));
    }

    if (source_string_dict_key_.db_id < 0) {
      auto const buf_size =
          executor_->getRowSetMemoryOwner()->getSourceSDToTempSDTransMapSize(
              source_string_dict_key_.hash()) *
          sizeof(int32_t);
      CHECK_GT(buf_size, 0);
      CHECK(source_sd_to_temp_sd_translation_map_);
      for (auto device_id : device_ids_) {
        source_sd_to_temp_sd_translation_map_device_buffer_.emplace(
            device_id,
            upload_translation_buffer(
                data_mgr_,
                executor_->getCudaStream(device_id),
                reinterpret_cast<const int8_t*>(source_sd_to_temp_sd_translation_map_),
                buf_size,
                device_id,
                "Dictionary source_id to temp_id translation buffer"));
      }
    }
  }
#else
  CHECK_EQ(1, device_ids_.size());
#endif  // HAVE_CUDA
  if (memory_level_ == Data_Namespace::CPU_LEVEL) {
    kernel_translation_maps_.emplace(0, data());
  }
}

namespace {
template <typename T>
std::unordered_map<int, T*> get_raw_pointers(
    std::unordered_map<int, std::shared_ptr<T>> const& owned) {
  std::unordered_map<int, T*> raw_pointers;
  for (auto& kv : owned) {
    raw_pointers.emplace(kv.first, kv.second.get());
  }
  return raw_pointers;
}

void check_has_encoding_none(std::pair<int, Analyzer::Constant const*> const& kv) {
  CHECK_EQ(kENCODING_NONE, kv.second->get_type_info().get_compression())
      << kv.second->toString();
}

std::shared_ptr<Analyzer::Constant const> to_constant(void const* ptr) {
  auto shared_expr = Parser::IntLiteral::analyzeValue(reinterpret_cast<int64_t>(ptr));
  auto shared_constant = std::dynamic_pointer_cast<Analyzer::Constant const>(shared_expr);
  CHECK(shared_constant);
  return shared_constant;
}
}  // namespace

std::unordered_map<int, std::shared_ptr<Analyzer::Constant const>>
StringDictionaryTranslationMgr::getConstants() const {
  std::unordered_map<int, std::shared_ptr<Analyzer::Constant const>> constants_owned;
  for (auto& kv : kernel_translation_maps_) {
    constants_owned.emplace(kv.first, to_constant(kv.second));
  }
  return constants_owned;
}

std::unordered_map<int, std::shared_ptr<Analyzer::Constant const>>
StringDictionaryTranslationMgr::getTranslationMappedConstants() const {
  std::unordered_map<int, std::shared_ptr<Analyzer::Constant const>> constants_owned;
  for (auto& kv : source_sd_to_temp_sd_translation_map_device_buffer_) {
    constants_owned.emplace(kv.first, to_constant(kv.second->getMemoryPtr()));
  }
  return constants_owned;
}

llvm::Value* StringDictionaryTranslationMgr::codegen(
    llvm::Value* input_str_id_lv,
    const SQLTypeInfo& input_ti,
    const bool add_nullcheck,
    const CompilationOptions& co,
    const Analyzer::Expr* source_expr) const {
  CHECK(kernel_translation_maps_.size() == device_ids_.size() || has_null_string_op_);
  if (!co.hoist_literals && kernel_translation_maps_.size() > 1UL) {
    // Currently the only way to have multiple kernel translation maps is
    // to be running on GPU, where we would need to have a different pointer
    // per GPU to the translation map, as the address space is not shared
    // between GPUs

    CHECK(memory_level_ == Data_Namespace::GPU_LEVEL);
    CHECK(co.device_type == ExecutorDeviceType::GPU);

    // Since we currently cannot support different code per device, the only
    // way to allow for a different kernel translation map/kernel per
    // device(i.e. GPU) is via hoisting the map handle literal so that
    // it can be paramertized as a kernel argument. Hence if literal
    // hoisting is disabled (generally b/c we have an update query),
    // the surest fire way of ensuring one and only one translation map
    // that can have a hard-coded handle in the generated code is by running
    // on CPU (which per the comment above currently always has a device
    // count of 1).

    // This is not currently a major limitation as we currently run
    // all update queries on CPU, but it would be if we want to run
    // on multiple GPUs.

    // Todo(todd): Examine ways around the above limitation, likely either
    // a dedicated kernel parameter for translation maps (like we have for
    // join hash tables), or perhaps better for a number of reasons, reworking
    // the translation map plumbing to use the join infra (which would also
    // mean we could use pieces like the baseline hash join for multiple
    // input string dictionaries, i.e. CONCAT on two string columns).

    throw QueryMustRunOnCpu();
  }
  CHECK(co.hoist_literals || kernel_translation_maps_.size() == 1UL);

  auto cgen_state_ptr = executor_->getCgenStatePtr();
  AUTOMATIC_IR_METADATA(cgen_state_ptr);

  if (has_null_string_op_) {
    // If any of the string ops can statically be determined to output all nulls
    // (currently determined by whether any of the constant literal inputs to the
    // string operation are null), then simply generate codegen a null
    // dictionary-encoded value
    const auto null_ti = SQLTypeInfo(kTEXT, true /* is_nullable */, kENCODING_DICT);
    return static_cast<llvm::Value*>(executor_->cgen_state_->inlineIntNull(null_ti));
  }

  // Shared pointers are used because Parser::IntLiteral::analyzeValue() returns them.
  std::unordered_map<int, std::shared_ptr<Analyzer::Constant const>> constants_owned =
      getConstants();
  std::unordered_map<int, Analyzer::Constant const*> constants =
      get_raw_pointers(constants_owned);
  std::for_each(constants.begin(), constants.end(), check_has_encoding_none);
  CHECK_GE(constants.size(), 1UL);
  CHECK(co.hoist_literals || constants.size() == 1UL);

  CodeGenerator code_generator(executor_);

  const auto translation_map_handle_lvs =
      co.hoist_literals
          ? code_generator.codegenHoistedConstants(constants, kENCODING_NONE, {})
          : code_generator.codegen(constants[0], false, co);
  CHECK_EQ(size_t(1), translation_map_handle_lvs.size());

  std::unique_ptr<CodeGenerator::NullCheckCodegen> nullcheck_codegen;
  const bool needs_present_empty =
      source_expr && StringOps_Namespace::needsPresentEmptyInput(string_op_infos_);
  if (needs_present_empty && source_string_dict_key_.db_id > 0 &&
      is_stored_notnull_dictionary_target(source_expr, executor_)) {
    // Physical NOT NULL text and SQL NULL must not address the same map entry.
    const auto& ti = source_expr->get_type_info();
    const auto* col = dynamic_cast<const Analyzer::ColumnVar*>(source_expr);
    const auto marker = col->getColumnKey().table_id > 0
                            ? static_cast<int32_t>(inline_fixed_encoding_null_val(ti))
                            : static_cast<int32_t>(NULL_INT);
    auto* proxy = executor_->getStringDictionaryProxy(source_string_dict_key_, true);
    Datum d{};
    d.intval = proxy->getOrAddTransientEmpty();
    if (d.intval < minSourceStringId()) {
      throw std::runtime_error(
          "String input translation map is missing the empty text ID");
    }
    auto literal = makeExpr<Analyzer::Constant>(SQLTypeInfo(kINT), false, d);
    auto* empty = code_generator.codegen(literal.get(), true, co).front();
    auto& ir = cgen_state_ptr->ir_builder_;
    input_str_id_lv =
        ir.CreateSelect(ir.CreateICmpEQ(input_str_id_lv, cgen_state_ptr->llInt(marker)),
                        empty,
                        input_str_id_lv);
  }
  const bool is_nullable = needs_present_empty || !input_ti.get_notnull();
  const auto decoded_input_ti = SQLTypeInfo(kTEXT, is_nullable, kENCODING_DICT);
  if (add_nullcheck && is_nullable) {
    nullcheck_codegen = std::make_unique<CodeGenerator::NullCheckCodegen>(
        cgen_state_ptr,
        executor_,
        input_str_id_lv,
        decoded_input_ti,
        "dict_encoded_str_cast_nullcheck");
  }
  llvm::Value* ret;
  if (dest_type_is_string_) {
    if (source_string_dict_key_.db_id < 0) {
      CHECK(source_sd_to_temp_sd_translation_map_);
      std::unordered_map<int, std::shared_ptr<Analyzer::Constant const>>
          trans_map_constants_owned = getTranslationMappedConstants();
      std::unordered_map<int, Analyzer::Constant const*> trans_map_constants =
          get_raw_pointers(trans_map_constants_owned);
      std::for_each(trans_map_constants.begin(),
                    trans_map_constants.end(),
                    check_has_encoding_none);

      const auto src_to_tmp_translation_map_handle_lvs =
          co.hoist_literals ? code_generator.codegenHoistedConstants(
                                  trans_map_constants, kENCODING_NONE, {})
                            : code_generator.codegen(trans_map_constants[0], false, co);
      CHECK_EQ(size_t(1), src_to_tmp_translation_map_handle_lvs.size());
      input_str_id_lv = cgen_state_ptr->emitCall(
          "map_src_id_to_temp_id",
          {input_str_id_lv,
           cgen_state_ptr->castToTypeIn(src_to_tmp_translation_map_handle_lvs.front(),
                                        64)});
    }
    llvm::Value* transient_offset_lv = cgen_state_ptr->llInt(minSourceStringId());
    if (packed_ids_) {
      // Match map_string_dict_id's domain, including negative transient IDs.
      // INT8_MIN is reserved for the SQL NULL sentinel, never a valid ID.
      auto& ir = cgen_state_ptr->ir_builder_;
      auto* index = ir.CreateSub(input_str_id_lv, transient_offset_lv);
      auto* base = ir.CreateIntToPtr(
          cgen_state_ptr->castToTypeIn(translation_map_handle_lvs.front(), 64),
          ir.getInt8PtrTy());
      auto* cell = ir.CreateGEP(ir.getInt8Ty(), base, index);
      auto* value = ir.CreateSExt(ir.CreateLoad(ir.getInt8Ty(), cell), ir.getInt32Ty());
      ret = ir.CreateSelect(
          ir.CreateICmpEQ(value, ir.getInt32(INT8_MIN)), ir.getInt32(INT32_MIN), value);
    } else {
      ret = cgen_state_ptr->emitCall(
          "map_string_dict_id",
          {input_str_id_lv,
           cgen_state_ptr->castToTypeIn(translation_map_handle_lvs.front(), 64),
           transient_offset_lv});
    }
  } else {
    std::string fn_call = "map_string_to_datum_";
    const auto sql_type = output_ti_.get_type();
    switch (sql_type) {
      case kBOOLEAN: {
        fn_call += "bool";
        break;
      }
      case kTINYINT:
      case kSMALLINT:
      case kINT:
      case kBIGINT:
      case kFLOAT:
      case kDOUBLE: {
        fn_call += to_lower(toString(sql_type));
        break;
      }
      case kNUMERIC:
      case kDECIMAL:
      case kTIME:
      case kTIMESTAMP:
      case kDATE: {
        fn_call += "bigint";
        break;
      }
      default: {
        throw std::runtime_error("Unimplemented type for string-to-numeric translation");
      }
    }
    ret = cgen_state_ptr->emitCall(
        fn_call,
        {input_str_id_lv,
         cgen_state_ptr->castToTypeIn(translation_map_handle_lvs.front(), 64),
         cgen_state_ptr->llInt(minSourceStringId())});
  }

  if (nullcheck_codegen) {
    ret = nullcheck_codegen->finalize(cgen_state_ptr->inlineNull(output_ti_), ret);
  }
  return ret;
}

bool StringDictionaryTranslationMgr::isMapValid() const {
  if (dest_type_is_string_) {
    return host_translation_map_ && !host_translation_map_->empty();
  } else {
    return host_numeric_translation_map_ && !host_numeric_translation_map_->empty();
  }
}

const int8_t* StringDictionaryTranslationMgr::data() const {
  if (isMapValid()) {
    if (dest_type_is_string_) {
      return reinterpret_cast<const int8_t*>(host_translation_map_->data());
    } else {
      return reinterpret_cast<const int8_t*>(host_numeric_translation_map_->data());
    }
  }
  return nullptr;
}

int32_t StringDictionaryTranslationMgr::minSourceStringId() const {
  if (isMapValid()) {
    return dest_type_is_string_ ? host_translation_map_->domainStart()
                                : host_numeric_translation_map_->domainStart();
  }
  return 0;
}

size_t StringDictionaryTranslationMgr::mapSize() const {
  if (isMapValid()) {
    const size_t num_elems = dest_type_is_string_
                                 ? host_translation_map_->getVectorMap().size()
                                 : host_numeric_translation_map_->getVectorMap().size();
    const size_t elem_size =
        dest_type_is_string_ ? output_ti_.get_logical_size() : sizeof(Datum);
    return num_elems * elem_size;
  }
  return 0UL;
}
