/*
 * Copyright 2026 HEAVY.AI, Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include "ParquetDetectStringEncoder.h"

namespace foreign_storage {

// Detect-path encoder for geometry-typed parquet columns (GeoParquet).
// The scan/import geospatial encoders populate logical + physical
// sub-chunks, which the detect preview path never materializes — routing
// a geometry column through them CHECK-fails on chunk count. For detect
// we only need one printable value per row in the TypedParquetDetectBuffer:
// WKT payloads pass through as-is, WKB payloads are hex-encoded so sample
// rows stay valid UTF-8.
class ParquetDetectGeoEncoder : public ParquetDetectStringEncoder {
 public:
  ParquetDetectGeoEncoder(Data_Namespace::AbstractBuffer* buffer, const bool hex_encode)
      : ParquetDetectStringEncoder(buffer), hex_encode_(hex_encode) {}

  void appendData(const int16_t* def_levels,
                  const int16_t* rep_levels,
                  const int64_t values_read,
                  const int64_t levels_read,
                  int8_t* values) override {
    if (!hex_encode_) {
      ParquetDetectStringEncoder::appendData(
          def_levels, rep_levels, values_read, levels_read, values);
      return;
    }
    CHECK(levels_read > 0);

    auto parquet_data_ptr = reinterpret_cast<const parquet::ByteArray*>(values);

    for (int64_t i = 0, j = 0; i < levels_read; ++i) {
      if (def_levels[i]) {
        CHECK(j < values_read);
        auto& byte_array = parquet_data_ptr[j++];
        if (is_error_tracking_enabled_ &&
            byte_array.len > StringDictionary::MAX_STRLEN) {
          ParquetEncoder::invalid_indices_.insert(ParquetEncoder::current_chunk_offset_ +
                                                  i);
          detect_buffer_->appendValue({});
        } else {
          detect_buffer_->appendValue(hex_encode(byte_array));
        }
      } else {
        detect_buffer_->appendValue("NULL");
      }
    }
    if (is_error_tracking_enabled_) {
      ParquetEncoder::current_chunk_offset_ += levels_read;
    }
  }

 private:
  static std::string hex_encode(const parquet::ByteArray& byte_array) {
    static constexpr char hex_digits[] = "0123456789abcdef";
    std::string hex;
    hex.reserve(static_cast<size_t>(byte_array.len) * 2);
    for (uint32_t k = 0; k < byte_array.len; ++k) {
      const auto byte = static_cast<unsigned char>(byte_array.ptr[k]);
      hex.push_back(hex_digits[byte >> 4]);
      hex.push_back(hex_digits[byte & 0x0f]);
    }
    return hex;
  }

  const bool hex_encode_;
};

}  // namespace foreign_storage
