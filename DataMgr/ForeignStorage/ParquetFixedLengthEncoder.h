/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cmath>

#include "ParquetInPlaceEncoder.h"

namespace foreign_storage {

// ParquetFixedLengthEncoder is used in two separate use cases: metadata
// scanning & chunk loading.  During metadata scan the type of metadata (& in
// some cases data) must be known, while during chunk loading only the type of
// data needs to be known.
//
// The following semantics apply to the templated types below.
//
// At metadata scan:
// V - type of metadata (for loading metadata)
// T - physical type of parquet data
//
// At chunk load:
// V - type of data (to load data)
// T - physical type of parquet data
// NullType - the type to use for encoding nulls
template <typename V, typename T, typename NullType = V>
class ParquetFixedLengthEncoder : public TypedParquetInPlaceEncoder<V, T, NullType>,
                                  public ParquetMetadataValidator {
 public:
  ParquetFixedLengthEncoder(Data_Namespace::AbstractBuffer* buffer,
                            const ColumnDescriptor* column_desciptor,
                            const parquet::ColumnDescriptor* parquet_column_descriptor)
      : TypedParquetInPlaceEncoder<V, T, NullType>(buffer,
                                                   column_desciptor,
                                                   parquet_column_descriptor) {}

  ParquetFixedLengthEncoder(Data_Namespace::AbstractBuffer* buffer,
                            const size_t omnisci_data_type_byte_size,
                            const size_t parquet_data_type_byte_size)
      : TypedParquetInPlaceEncoder<V, T, NullType>(buffer,
                                                   omnisci_data_type_byte_size,
                                                   parquet_data_type_byte_size) {}

  void encodeAndCopy(const int8_t* parquet_data_bytes,
                     int8_t* omnisci_data_bytes) override {
    const auto& parquet_data_value = reinterpret_cast<const T*>(parquet_data_bytes)[0];
    auto& omnisci_data_value = reinterpret_cast<V*>(omnisci_data_bytes)[0];
    // NaN is the standard missing-value representation in the parquet/arrow
    // ecosystem. HeavyDB represents floating-point nulls with an inline
    // sentinel, so map NaN to that sentinel instead of storing a raw NaN
    // (which no IS NULL / null-aware operator would recognize). For
    // non-nullable columns the row is rejected during validation, so this
    // conversion only ever persists for nullable columns. +/-inf are
    // untouched: they are finite-range overflow concerns, not missing data.
    if constexpr (std::is_floating_point<T>::value && std::is_floating_point<V>::value) {
      if (std::isnan(parquet_data_value)) {
        omnisci_data_value = get_null_value<NullType>();
        return;
      }
    }
    omnisci_data_value = parquet_data_value;
  }

  void validate(std::shared_ptr<parquet::Statistics> stats,
                const SQLTypeInfo& column_type) const override {
    validateIntegralOrFloatingPointMetadata(stats, column_type);
  }

  void validate(const int8_t* parquet_data,
                const int64_t j,
                const SQLTypeInfo& column_type) const override {
    const auto& parquet_data_value = reinterpret_cast<const T*>(parquet_data)[j];
    validateIntegralOrFloatingPointValue(parquet_data_value, column_type);
  }

  bool encodingIsIdentityForSameTypes() const override {
    // Floating-point encoding is not a pure identity: NaN values must be
    // remapped to the inline null sentinel (see encodeAndCopy), so the bulk
    // memcpy fast path must not skip per-element encoding for fp types.
    return !std::is_floating_point<V>::value;
  }

 private:
  template <
      typename TT = T,
      std::enable_if_t<(!std::is_integral<TT>::value || std::is_same<TT, bool>::value) &&
                           !std::is_floating_point<TT>::value,
                       int> = 0>
  void validateIntegralOrFloatingPointValue(const T& value,
                                            const SQLTypeInfo& column_type) const {
    // do nothing when type `T` is non-integral and non-floating-point (case
    // for which this can happen are when `T` is bool)
  }

  template <typename TT = T, std::enable_if_t<std::is_floating_point<TT>::value, int> = 0>
  void validateIntegralOrFloatingPointValue(const T& value,
                                            const SQLTypeInfo& column_type) const {
    if (column_type.is_fp()) {
      // NaN is the parquet/arrow ecosystem's missing-value representation for
      // floating-point data. In a nullable column it is imported as null
      // (remapped to the inline null sentinel during encoding), so it is not
      // a validation failure. In a NOT NULL column there is no legal
      // representation for it, so it falls through to the bounds validator,
      // which rejects it (NaN fails all ordering comparisons). Note that
      // NaN can never be "in bounds" anyway, so skipping validation here is
      // the only behavioral change.
      if (!column_type.get_notnull() && std::isnan(value)) {
        return;
      }
      FloatPointValidator<T>::validateValue(value, column_type);
    } else {
      UNREACHABLE();
    }
  }

  template <
      typename TT = T,
      std::enable_if_t<std::is_integral<TT>::value && !std::is_same<TT, bool>::value,
                       int> = 0>
  void validateIntegralOrFloatingPointValue(const T& value,
                                            const SQLTypeInfo& column_type) const {
    if (column_type.is_integer()) {
      IntegralFixedLengthBoundsValidator<T>::validateValue(value, column_type);
    } else if (column_type.is_timestamp()) {
      TimestampBoundsValidator<T>::validateValue(value, column_type);
    } else if (column_type.is_date()) {
      DateInDaysBoundsValidator<T>::validateValue(value, column_type);
    }
  }

  void validateIntegralOrFloatingPointMetadata(std::shared_ptr<parquet::Statistics> stats,
                                               const SQLTypeInfo& column_type) const {
    if (!column_type.is_integer() && !column_type.is_timestamp() &&
        !column_type.is_fp()) {
      return;
    }
    auto [unencoded_stats_min, unencoded_stats_max] =
        TypedParquetInPlaceEncoder<V, T, NullType>::getUnencodedStats(stats);
    validateIntegralOrFloatingPointValue(unencoded_stats_min, column_type);
    validateIntegralOrFloatingPointValue(unencoded_stats_max, column_type);
  }
};

// ParquetUnsignedFixedLengthEncoder is used in two separate use cases:
// metadata scanning & chunk loading.  During metadata scan the type of
// metadata (& in some cases data) must be known, while during chunk loading
// only the type of data needs to be known.
//
// The following semantics apply to the templated types below.
//
// At metadata scan:
// V - type of metadata (for loading metadata)
// T - physical type of parquet data
// U - unsigned type that the parquet data represents
//
// At chunk load:
// V - type of data (to load data)
// T - physical type of parquet data
// U - unsigned type that the parquet data represents
// NullType - the type to use for encoding nulls
template <typename V, typename T, typename U, typename NullType = V>
class ParquetUnsignedFixedLengthEncoder
    : public TypedParquetInPlaceEncoder<V, T, NullType>,
      public ParquetMetadataValidator {
 public:
  ParquetUnsignedFixedLengthEncoder(
      Data_Namespace::AbstractBuffer* buffer,
      const ColumnDescriptor* column_desciptor,
      const parquet::ColumnDescriptor* parquet_column_descriptor)
      : TypedParquetInPlaceEncoder<V, T, NullType>(buffer,
                                                   column_desciptor,
                                                   parquet_column_descriptor) {}

  ParquetUnsignedFixedLengthEncoder(Data_Namespace::AbstractBuffer* buffer,
                                    const size_t omnisci_data_type_byte_size,
                                    const size_t parquet_data_type_byte_size)
      : TypedParquetInPlaceEncoder<V, T, NullType>(buffer,
                                                   omnisci_data_type_byte_size,
                                                   parquet_data_type_byte_size) {}

  void encodeAndCopy(const int8_t* parquet_data_bytes,
                     int8_t* omnisci_data_bytes) override {
    const auto& parquet_data_value = reinterpret_cast<const T*>(parquet_data_bytes)[0];
    auto& omnisci_data_value = reinterpret_cast<V*>(omnisci_data_bytes)[0];
    omnisci_data_value = static_cast<U>(parquet_data_value);
  }

  void validate(std::shared_ptr<parquet::Statistics> stats,
                const SQLTypeInfo& column_type) const override {
    if (!column_type.is_integer()) {  // do not validate non-integral types
      return;
    }
    auto [unencoded_stats_min, unencoded_stats_max] =
        TypedParquetInPlaceEncoder<V, T, NullType>::getUnencodedStats(stats);
    IntegralFixedLengthBoundsValidator<U>::validateValue(unencoded_stats_max,
                                                         column_type);
    IntegralFixedLengthBoundsValidator<U>::validateValue(unencoded_stats_min,
                                                         column_type);
  }

  void validate(const int8_t* parquet_data,
                const int64_t j,
                const SQLTypeInfo& column_type) const override {
    const auto& parquet_data_value = reinterpret_cast<const T*>(parquet_data)[j];
    IntegralFixedLengthBoundsValidator<U>::validateValue(parquet_data_value, column_type);
  }
};

}  // namespace foreign_storage
