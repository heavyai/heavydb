/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file    StringDictionaryTranslationMgr.h
 * @brief
 *
 */

#pragma once

#include "DataMgr/MemoryLevel.h"
#include "Shared/DbObjectKeys.h"
#include "StringOps/StringOpInfo.h"

#include <vector>

class StringDictionaryProxy;
struct StringDictionaryProxyTranslationMgr;
struct CompilationOptions;

namespace Data_Namespace {
class DataMgr;
class AbstractBuffer;
}  // namespace Data_Namespace

class Executor;
namespace llvm {
class Value;
}

namespace StringFunctors {
enum StringFunctorType : unsigned int;
}
class StringDictionaryTranslationMgr {
 public:
  StringDictionaryTranslationMgr(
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
      int32_t const* src_to_tmp_trans_map);

  StringDictionaryTranslationMgr(
      const shared::StringDictKey& source_string_dict_key,
      const SQLTypeInfo& output_ti,
      const std::vector<StringOps_Namespace::StringOpInfo>& string_op_infos,
      const Data_Namespace::MemoryLevel memory_level,
      const std::set<int>& device_ids,
      Executor* executor,
      Data_Namespace::DataMgr* data_mgr,
      const bool delay_translation);

  StringDictionaryTranslationMgr(const StringDictionaryTranslationMgr&) = delete;
  StringDictionaryTranslationMgr& operator=(const StringDictionaryTranslationMgr&) =
      delete;
  void buildTranslationMap();
  void createKernelBuffers();
  llvm::Value* codegen(llvm::Value* str_id_input,
                       const SQLTypeInfo& input_ti,
                       const bool add_nullcheck,
                       const CompilationOptions& co,
                       const Analyzer::Expr* source_expr = nullptr) const;

  bool isMapValid() const;
  const int8_t* data() const;
  int32_t minSourceStringId() const;
  size_t mapSize() const;

 private:
  friend class DictionaryTranslationBuffers;
  std::unordered_map<int, std::shared_ptr<Analyzer::Constant const>> getConstants() const;
  std::unordered_map<int, std::shared_ptr<Analyzer::Constant const>>
  getTranslationMappedConstants() const;

  const shared::StringDictKey source_string_dict_key_;
  const shared::StringDictKey dest_string_dict_key_;
  const bool translate_intersection_only_;
  const SQLTypeInfo output_ti_;
  const std::vector<StringOps_Namespace::StringOpInfo> string_op_infos_;
  const bool has_null_string_op_;
  const Data_Namespace::MemoryLevel memory_level_;
  const std::set<int> device_ids_;
  Executor* executor_;
  Data_Namespace::DataMgr* data_mgr_;
  const bool dest_type_is_string_;
  bool packed_ids_{false};
  const StringDictionaryProxy::IdMap* host_translation_map_{nullptr};
  const StringDictionaryProxy::TranslationMap<Datum>* host_numeric_translation_map_{
      nullptr};
  std::unordered_map<int, const int8_t*> kernel_translation_maps_;
  std::unordered_map<int, std::shared_ptr<Data_Namespace::AbstractBuffer>>
      device_buffers_;
  int32_t const* source_sd_to_temp_sd_translation_map_;
  std::unordered_map<int, std::shared_ptr<Data_Namespace::AbstractBuffer>>
      source_sd_to_temp_sd_translation_map_device_buffer_;
};
