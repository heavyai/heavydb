/*
 * SPDX-FileCopyrightText: Copyright (c) 2018-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "TargetValueConvertersFactories.h"
#include "Shared/SqlTypesLayout.h"
#include "TargetValueConvertersImpl.h"

namespace {
// InsertData holds logical i64 elements even for FIXED columns. The fixed
// encoder expects its *physical* minimum as NULL in that input buffer.
class FinalizedDecimalInsertConverter final
    : public NumericValueConverter<int64_t, int64_t> {
 public:
  FinalizedDecimalInsertConverter(const ColumnDescriptor* target,
                                  size_t num_rows,
                                  uint64_t max_coefficient,
                                  int64_t physical_null)
      : NumericValueConverter(target,
                              num_rows,
                              physical_null,
                              INT64_MIN,
                              !target->columnType.get_notnull())
      , max_coefficient_(max_coefficient) {}

  void convertToColumnarFormat(size_t row, const TargetValue* value) override {
    const auto* exact = boost::get<result_set::FinalizedDecimalTarget>(value);
    if (!exact || exact->scale != column_descriptor_->columnType.get_scale()) {
      throw std::runtime_error("Finalized DECIMAL does not match the INSERT source");
    }
    if (!exact->coefficient) {
      if (!do_null_check_) {
        throw std::runtime_error("Cannot insert NULL into a NOT NULL DECIMAL column");
      }
      column_data_.get()[row] = null_value_;
      return;
    }
    const auto lo = exact->coefficient->words[0];
    const auto hi = exact->coefficient->words[1];
    if (!hi && lo <= max_coefficient_) {
      column_data_.get()[row] = static_cast<int64_t>(lo);
    } else if (hi == UINT64_MAX && lo >= uint64_t(0) - max_coefficient_) {
      column_data_.get()[row] = -static_cast<int64_t>(uint64_t(0) - lo);
    } else {
      throw std::runtime_error("DECIMAL value is out of range for INSERT column " +
                               column_descriptor_->columnName);
    }
  }

 private:
  const uint64_t max_coefficient_;
};
}  // namespace

std::unique_ptr<TargetValueConverter>
TargetValueConverterFactory::createForFinalizedDecimal(const ColumnDescriptor* target,
                                                       const SQLTypeInfo& source,
                                                       size_t num_rows) {
  const auto& dest = target->columnType;
  if (!source.is_decimal() || !dest.is_decimal() || dest.get_precision() < 1 ||
      dest.get_precision() > sql_constants::kMaxNumericPrecision ||
      dest.get_scale() < 0 || dest.get_scale() > dest.get_precision() ||
      source.get_scale() != dest.get_scale()) {
    throw std::runtime_error(
        "INSERT of a finalized DECIMAL requires a persisted DECIMAL column at the same "
        "scale");
  }
  const auto bytes = dest.get_size();
  const bool plain = dest.get_compression() == kENCODING_NONE && bytes == 8;
  const bool fixed = dest.get_compression() == kENCODING_FIXED &&
                     ((bytes == 2 && dest.get_precision() <= 4) ||
                      (bytes == 4 && dest.get_precision() <= 9)) &&
                     dest.get_comp_param() == bytes * 8;
  if (!plain && !fixed) {
    throw std::runtime_error("Unsupported DECIMAL encoding for INSERT");
  }
  const uint64_t physical_max = (uint64_t(1) << (bytes * 8 - 1)) - 1;
  const uint64_t sql_max = exp_to_scale(dest.get_precision()) - 1;
  return std::make_unique<FinalizedDecimalInsertConverter>(
      target, num_rows, sql_max, -int64_t(physical_max) - 1);
}

template <typename SOURCE_TYPE, typename TARGET_TYPE>
struct NumericConverterFactory {
  using ConverterType = NumericValueConverter<SOURCE_TYPE, TARGET_TYPE>;

  std::unique_ptr<ConverterType> create(ConverterCreateParameter param) {
    SOURCE_TYPE source_null_value =
        static_cast<SOURCE_TYPE>(inline_int_null_value<SOURCE_TYPE>());

    using CasterFunc = std::function<TARGET_TYPE(SOURCE_TYPE, bool, TARGET_TYPE)>;

    CasterFunc caster = nullptr;

    switch (param.type.get_size()) {
      case 8:
        source_null_value = static_cast<SOURCE_TYPE>(inline_int_null_value<int64_t>());
        caster = checked_cast<SOURCE_TYPE, TARGET_TYPE, int64_t>;
        break;
      case 4:
        source_null_value = static_cast<SOURCE_TYPE>(inline_int_null_value<int32_t>());
        if (param.source.get_physical_type_info().get_size() > 4) {
          caster = checked_cast<SOURCE_TYPE, TARGET_TYPE, int32_t>;
        }
        break;
      case 2:
        source_null_value = static_cast<SOURCE_TYPE>(inline_int_null_value<int16_t>());
        if (param.source.get_physical_type_info().get_size() > 2) {
          caster = checked_cast<SOURCE_TYPE, TARGET_TYPE, int16_t>;
        }
        break;
      case 1:
        source_null_value = static_cast<SOURCE_TYPE>(inline_int_null_value<int8_t>());
        if (param.source.get_physical_type_info().get_size() > 1) {
          caster = checked_cast<SOURCE_TYPE, TARGET_TYPE, int8_t>;
        }
        break;
      default:
        CHECK(false);
    }

    TARGET_TYPE target_null_value =
        static_cast<TARGET_TYPE>(inline_int_null_value<TARGET_TYPE>());

    auto ret = std::make_unique<NumericValueConverter<SOURCE_TYPE, TARGET_TYPE>>(
        param.target,
        param.num_rows,
        source_null_value,
        target_null_value,
        param.can_be_null);

    if (param.type.is_integer()) {
      // only apply overflow checks for
      // the types using the fixed encoder
      ret->setValueCaster(std::move(caster));
    }

    return ret;
  }

  std::unique_ptr<TargetValueConverter> operator()(ConverterCreateParameter param) {
    return create(param);
  }
};

template <>
std::unique_ptr<NumericValueConverter<double, double>>
NumericConverterFactory<double, double>::create(ConverterCreateParameter param) {
  double null_value = inline_fp_null_value<double>();
  return std::make_unique<NumericValueConverter<double, double>>(
      param.target, param.num_rows, null_value, null_value, param.can_be_null);
}

template <>
std::unique_ptr<NumericValueConverter<float, float>>
NumericConverterFactory<float, float>::create(ConverterCreateParameter param) {
  float null_value = inline_fp_null_value<float>();
  return std::make_unique<NumericValueConverter<float, float>>(
      param.target, param.num_rows, null_value, null_value, param.can_be_null);
}

template <typename TARGET_TYPE>
struct DictionaryConverterFactory {
  using ConverterType = DictionaryValueConverter<TARGET_TYPE>;

  std::unique_ptr<ConverterType> create(ConverterCreateParameter param) {
    TARGET_TYPE target_null_value =
        static_cast<TARGET_TYPE>(inline_int_null_value<TARGET_TYPE>());

    switch (param.type.get_size()) {
      case 4:
        target_null_value = static_cast<TARGET_TYPE>(inline_int_null_value<int32_t>());
        break;
      case 2:
        target_null_value = static_cast<TARGET_TYPE>(inline_int_null_value<uint16_t>());
        break;
      case 1:
        target_null_value = static_cast<TARGET_TYPE>(inline_int_null_value<uint8_t>());
        break;
      default:
        CHECK(false);
    }

    return std::make_unique<DictionaryValueConverter<TARGET_TYPE>>(
        param.source.get_type_info().getStringDictKey(),
        param.target,
        param.target_cat,
        param.num_rows,
        target_null_value,
        NULL_INT,
        param.can_be_null,
        param.literals_dictionary,
        param.source_dictionary_proxy);
  }

  std::unique_ptr<TargetValueConverter> operator()(ConverterCreateParameter param) {
    return create(param);
  }
};

struct TextConverterFactory {
  std::unique_ptr<TargetValueConverter> operator()(ConverterCreateParameter param) {
    if (param.target->columnType.get_compression() == kENCODING_NONE) {
      bool dictEncodedSource =
          param.source.get_type_info().get_compression() == kENCODING_DICT;
      shared::StringDictKey source_dict_key;
      if (dictEncodedSource) {
        source_dict_key = param.source.get_type_info().getStringDictKey();
      }
      return std::make_unique<StringValueConverter>(param.target,
                                                    param.num_rows,
                                                    dictEncodedSource,
                                                    source_dict_key,
                                                    param.literals_dictionary);
    } else if (param.target->columnType.get_compression() == kENCODING_DICT) {
      auto size = param.target->columnType.get_size();
      if (4 == size) {
        DictionaryConverterFactory<int32_t> factory;
        return factory.create(param);
      } else if (2 == size) {
        DictionaryConverterFactory<uint16_t> factory;
        return factory.create(param);
      } else if (1 == size) {
        DictionaryConverterFactory<uint8_t> factory;
        return factory.create(param);
      }
    }

    throw std::runtime_error("Unsupported text column type");
  }
};

template <typename ELEMENT_FACTORY>
struct ArrayConverterFactory {
  ELEMENT_FACTORY element_factory_;

  std::unique_ptr<ArrayValueConverter<typename ELEMENT_FACTORY::ConverterType>> create(
      ConverterCreateParameter param) {
    auto elem_type = param.target->columnType.get_elem_type();
    ConverterCreateParameter elementConverterFactoryParam{0,
                                                          param.source,
                                                          param.target,
                                                          param.target_cat,
                                                          elem_type,
                                                          true,
                                                          param.literals_dictionary};

    auto elementConverter = element_factory_.create(elementConverterFactoryParam);
    return std::make_unique<ArrayValueConverter<typename ELEMENT_FACTORY::ConverterType>>(
        param.target, param.num_rows, std::move(elementConverter), param.can_be_null);
  }

  std::unique_ptr<TargetValueConverter> operator()(ConverterCreateParameter param) {
    return create(param);
  }
};

struct ArraysConverterFactory {
  std::unique_ptr<TargetValueConverter> operator()(ConverterCreateParameter param) {
    const static std::map<std::tuple<SQLTypes, EncodingType>,
                          std::function<std::unique_ptr<TargetValueConverter>(
                              ConverterCreateParameter param)>>
        array_converter_factories{
            {{kBIGINT, kENCODING_NONE},
             ArrayConverterFactory<NumericConverterFactory<int64_t, int64_t>>()},
            {{kINT, kENCODING_NONE},
             ArrayConverterFactory<NumericConverterFactory<int64_t, int32_t>>()},
            {{kSMALLINT, kENCODING_NONE},
             ArrayConverterFactory<NumericConverterFactory<int64_t, int16_t>>()},
            {{kTINYINT, kENCODING_NONE},
             ArrayConverterFactory<NumericConverterFactory<int64_t, int8_t>>()},
            {{kDECIMAL, kENCODING_NONE},
             ArrayConverterFactory<NumericConverterFactory<int64_t, int64_t>>()},
            {{kNUMERIC, kENCODING_NONE},
             ArrayConverterFactory<NumericConverterFactory<int64_t, int64_t>>()},
            {{kTIMESTAMP, kENCODING_NONE},
             ArrayConverterFactory<NumericConverterFactory<int64_t, int64_t>>()},
            {{kDATE, kENCODING_NONE},
             ArrayConverterFactory<NumericConverterFactory<int64_t, int64_t>>()},
            {{kTIME, kENCODING_NONE},
             ArrayConverterFactory<NumericConverterFactory<int64_t, int64_t>>()},
            {{kBOOLEAN, kENCODING_NONE},
             ArrayConverterFactory<NumericConverterFactory<int64_t, int8_t>>()},
            {{kDOUBLE, kENCODING_NONE},
             ArrayConverterFactory<NumericConverterFactory<double, double>>()},
            {{kFLOAT, kENCODING_NONE},
             ArrayConverterFactory<NumericConverterFactory<float, float>>()},
            {{kTEXT, kENCODING_DICT},
             ArrayConverterFactory<DictionaryConverterFactory<int32_t>>()},
            {{kCHAR, kENCODING_DICT},
             ArrayConverterFactory<DictionaryConverterFactory<int32_t>>()},
            {{kVARCHAR, kENCODING_DICT},
             ArrayConverterFactory<DictionaryConverterFactory<int32_t>>()}};

    auto elem_type = param.target->columnType.get_elem_type();
    auto factory = array_converter_factories.find(
        {elem_type.get_type(), elem_type.get_compression()});

    if (factory != array_converter_factories.end()) {
      return factory->second(param);
    }

    throw std::runtime_error("Unsupported array column type");
  }
};

template <typename CONVERTER, class Enable = void>
struct GeoConverterFactory {
  std::unique_ptr<TargetValueConverter> operator()(ConverterCreateParameter param) {
    return std::make_unique<CONVERTER>(param.target_cat, param.num_rows, param.target);
  }
};

template <typename CONVERTER>
struct GeoConverterFactory<
    CONVERTER,
    typename std::enable_if_t<std::is_same_v<GeoPolygonValueConverter, CONVERTER> ||
                              std::is_same_v<GeoMultiPolygonValueConverter, CONVERTER>>> {
  std::unique_ptr<TargetValueConverter> operator()(ConverterCreateParameter param) {
    return std::make_unique<CONVERTER>(param.target_cat, param.num_rows, param.target);
  }
};

std::unique_ptr<TargetValueConverter> TargetValueConverterFactory::create(
    ConverterCreateParameter param) {
  static const std::map<SQLTypes,
                        std::function<std::unique_ptr<TargetValueConverter>(
                            ConverterCreateParameter param)>>
      factories{
          {kBIGINT, NumericConverterFactory<int64_t, int64_t>()},
          {kINT, NumericConverterFactory<int64_t, int32_t>()},
          {kSMALLINT, NumericConverterFactory<int64_t, int16_t>()},
          {kTINYINT, NumericConverterFactory<int64_t, int8_t>()},
          {kDECIMAL, NumericConverterFactory<int64_t, int64_t>()},
          {kNUMERIC, NumericConverterFactory<int64_t, int64_t>()},
          {kTIMESTAMP, NumericConverterFactory<int64_t, int64_t>()},
          {kDATE, NumericConverterFactory<int64_t, int64_t>()},
          {kTIME, NumericConverterFactory<int64_t, int64_t>()},
          {kBOOLEAN, NumericConverterFactory<int64_t, int8_t>()},
          {kDOUBLE, NumericConverterFactory<double, double>()},
          {kFLOAT, NumericConverterFactory<float, float>()},
          {kTEXT, TextConverterFactory()},
          {kCHAR, TextConverterFactory()},
          {kVARCHAR, TextConverterFactory()},
          {kARRAY, ArraysConverterFactory()},
          {kPOINT, GeoConverterFactory<GeoPointValueConverter>()},
          {kMULTIPOINT, GeoConverterFactory<GeoMultiPointValueConverter>()},
          {kLINESTRING, GeoConverterFactory<GeoLinestringValueConverter>()},
          {kMULTILINESTRING, GeoConverterFactory<GeoMultiLinestringValueConverter>()},
          {kPOLYGON, GeoConverterFactory<GeoPolygonValueConverter>()},
          {kMULTIPOLYGON, GeoConverterFactory<GeoMultiPolygonValueConverter>()}};

  auto factory = factories.find(param.target->columnType.get_type());

  if (factory != factories.end()) {
    return factory->second(param);
  } else {
    throw std::runtime_error("Unsupported column type: " +
                             param.target->columnType.get_type_name());
  }
}
