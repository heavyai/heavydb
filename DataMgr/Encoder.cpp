/*
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "Encoder.h"
#include "ArrayNoneEncoder.h"
#include "DateDaysEncoder.h"
#include "FixedLengthArrayNoneEncoder.h"
#include "FixedLengthEncoder.h"
#include "Logger/Logger.h"
#include "NoneEncoder.h"
#include "StringNoneEncoder.h"

Encoder* Encoder::Create(Data_Namespace::AbstractBuffer* buffer,
                         const SQLTypeInfo sqlType) {
  switch (sqlType.get_compression()) {
    case kENCODING_NONE: {
      switch (sqlType.get_type()) {
        case kBOOLEAN: {
          return new NoneEncoder<int8_t>(buffer);
          break;
        }
        case kTINYINT: {
          return new NoneEncoder<int8_t>(buffer);
          break;
        }
        case kSMALLINT: {
          return new NoneEncoder<int16_t>(buffer);
          break;
        }
        case kINT: {
          return new NoneEncoder<int32_t>(buffer);
          break;
        }
        case kBIGINT:
        case kNUMERIC:
        case kDECIMAL: {
          return new NoneEncoder<int64_t>(buffer);
          break;
        }
        case kFLOAT: {
          return new NoneEncoder<float>(buffer);
          break;
        }
        case kDOUBLE: {
          return new NoneEncoder<double>(buffer);
          break;
        }
        case kTEXT:
        case kVARCHAR:
        case kCHAR:
          return new StringNoneEncoder(buffer);
        case kARRAY: {
          if (sqlType.get_size() > 0) {
            return new FixedLengthArrayNoneEncoder(buffer, sqlType.get_size());
          }
          return new ArrayNoneEncoder(buffer);
        }
        case kTIME:
        case kTIMESTAMP:
        case kDATE:
          return new NoneEncoder<int64_t>(buffer);
        case kPOINT:
        case kMULTIPOINT:
        case kLINESTRING:
        case kMULTILINESTRING:
        case kPOLYGON:
        case kMULTIPOLYGON:
          return new StringNoneEncoder(buffer);
        default: {
          return 0;
        }
      }
      break;
    }
    case kENCODING_DATE_IN_DAYS: {
      switch (sqlType.get_type()) {
        case kDATE:
          switch (sqlType.get_comp_param()) {
            case 0:
            case 32:
              return new DateDaysEncoder<int64_t, int32_t>(buffer);
              break;
            case 16:
              return new DateDaysEncoder<int64_t, int16_t>(buffer);
              break;
            default:
              return 0;
              break;
          }
          break;
        default:
          return 0;
          break;
      }
    }
    case kENCODING_FIXED: {
      switch (sqlType.get_type()) {
        case kSMALLINT: {
          switch (sqlType.get_comp_param()) {
            case 8:
              return new FixedLengthEncoder<int16_t, int8_t>(buffer);
              break;
            case 16:
              return new NoneEncoder<int16_t>(buffer);
              break;
            default:
              return 0;
              break;
          }
          break;
        }
        case kINT: {
          switch (sqlType.get_comp_param()) {
            case 8:
              return new FixedLengthEncoder<int32_t, int8_t>(buffer);
              break;
            case 16:
              return new FixedLengthEncoder<int32_t, int16_t>(buffer);
              break;
            case 32:
              return new NoneEncoder<int32_t>(buffer);
              break;
            default:
              return 0;
              break;
          }
          break;
        }
        case kBIGINT:
        case kNUMERIC:
        case kDECIMAL: {
          switch (sqlType.get_comp_param()) {
            case 8:
              return new FixedLengthEncoder<int64_t, int8_t>(buffer);
              break;
            case 16:
              return new FixedLengthEncoder<int64_t, int16_t>(buffer);
              break;
            case 32:
              return new FixedLengthEncoder<int64_t, int32_t>(buffer);
              break;
            case 64:
              return new NoneEncoder<int64_t>(buffer);
              break;
            default:
              return 0;
              break;
          }
          break;
        }
        case kTIME:
        case kTIMESTAMP:
        case kDATE:
          return new FixedLengthEncoder<int64_t, int32_t>(buffer);
          break;
        default: {
          return 0;
          break;
        }
      }  // switch (sqlType)
      break;
    }  // Case: kENCODING_FIXED
    case kENCODING_DICT: {
      if (sqlType.get_type() == kARRAY) {
        CHECK(IS_STRING(sqlType.get_subtype()));
        if (sqlType.get_size() > 0) {
          return new FixedLengthArrayNoneEncoder(buffer, sqlType.get_size());
        }
        return new ArrayNoneEncoder(buffer);
      } else {
        CHECK(sqlType.is_string());
        switch (sqlType.get_size()) {
          case 1:
            return new NoneEncoder<uint8_t>(buffer);
            break;
          case 2:
            return new NoneEncoder<uint16_t>(buffer);
            break;
          case 4:
            return new NoneEncoder<int32_t>(buffer);
            break;
          default:
            CHECK(false);
            break;
        }
      }
      break;
    }
    case kENCODING_GEOINT: {
      switch (sqlType.get_type()) {
        case kPOINT:
        case kMULTIPOINT:
        case kLINESTRING:
        case kMULTILINESTRING:
        case kPOLYGON:
        case kMULTIPOLYGON:
          return new StringNoneEncoder(buffer);
        default: {
          return 0;
        }
      }
      break;
    }
    default: {
      return 0;
      break;
    }
  }  // switch (encodingType)
  return 0;
}

Encoder::Encoder(Data_Namespace::AbstractBuffer* buffer)
    : num_elems_(0)
    , buffer_(buffer)
    , decimal_overflow_validator_(buffer ? buffer->getSqlType() : SQLTypeInfo())
    , date_days_overflow_validator_(buffer ? buffer->getSqlType() : SQLTypeInfo()){};

ChunkMetadata Encoder::getMetadata() const {
  CHECK(buffer_);
  ChunkMetadata metadata(
      buffer_->getSqlType(), buffer_->size(), num_elems_, getChunkStats(), raster_tile_);
  metadata.positionalMin = positional_min_values_;
  metadata.positionalMax = positional_max_values_;
  metadata.positionalStatsValid = positional_stats_valid_;
  return metadata;
}

ChunkMetadata Encoder::getMetadata(const SQLTypeInfo& ti) {
  ChunkMetadata metadata(ti, 0, 0, synthesizeChunkStats(ti), raster_tile_);
  metadata.positionalMin = positional_min_values_;
  metadata.positionalMax = positional_max_values_;
  metadata.positionalStatsValid = positional_stats_valid_;
  return metadata;
}

void Encoder::readMetadata(FILE* f, int32_t version) {
  // assumes pointer is already in right place
  CHECK_EQ(fread(reinterpret_cast<int8_t*>(&num_elems_), sizeof(size_t), size_t(1), f),
           1U);
  readChunkStats(f);
  if (version >= MetadataVersion::kRaster) {
    auto& [width, height, local_coords] = raster_tile_;
    auto& [file_id, x, y] = local_coords;
    CHECK_EQ(fread(reinterpret_cast<int8_t*>(&width), sizeof(width), 1, f), 1U);
    CHECK_EQ(fread(reinterpret_cast<int8_t*>(&height), sizeof(height), 1, f), 1U);
    CHECK_EQ(fread(reinterpret_cast<int8_t*>(&file_id), sizeof(file_id), 1, f), 1U);
    CHECK_EQ(fread(reinterpret_cast<int8_t*>(&x), sizeof(x), 1, f), 1U);
    CHECK_EQ(fread(reinterpret_cast<int8_t*>(&y), sizeof(y), 1, f), 1U);
  }
  positional_min_values_.clear();
  positional_max_values_.clear();
  positional_stats_valid_ = true;
  if (version >= MetadataVersion::kGeoPositional) {
    uint32_t num_positions{0};
    CHECK_EQ(fread(reinterpret_cast<int8_t*>(&num_positions), sizeof(num_positions), 1, f),
             1U);
    positional_min_values_.resize(num_positions);
    positional_max_values_.resize(num_positions);
    if (num_positions > 0) {
      CHECK_EQ(fread(reinterpret_cast<int8_t*>(positional_min_values_.data()),
                     sizeof(double),
                     num_positions,
                     f),
               static_cast<size_t>(num_positions));
      CHECK_EQ(fread(reinterpret_cast<int8_t*>(positional_max_values_.data()),
                     sizeof(double),
                     num_positions,
                     f),
               static_cast<size_t>(num_positions));
    }
    uint8_t positional_stats_valid{1};
    CHECK_EQ(fread(reinterpret_cast<int8_t*>(&positional_stats_valid),
                   sizeof(positional_stats_valid),
                   1,
                   f),
             1U);
    positional_stats_valid_ = positional_stats_valid != 0;
    if (!positional_stats_valid_) {
      positional_min_values_.clear();
      positional_max_values_.clear();
    }
  } else if (num_elems_ > 0) {
    // Positional stats did not exist when this chunk was written. Do not allow future
    // appends to build partial stats covering only the newly appended rows.
    positional_stats_valid_ = false;
  }
}

void Encoder::writeMetadata(FILE* f) {
  // assumes pointer is already in right place
  CHECK_EQ(fwrite(reinterpret_cast<int8_t*>(&num_elems_), sizeof(size_t), 1, f), 1U);
  writeChunkStats(f);
  const auto& [width, height, local_coords] = raster_tile_;
  const auto& [file_id, x, y] = local_coords;
  CHECK_EQ(fwrite(reinterpret_cast<const int8_t*>(&width), sizeof(width), 1, f), 1U);
  CHECK_EQ(fwrite(reinterpret_cast<const int8_t*>(&height), sizeof(height), 1, f), 1U);
  CHECK_EQ(fwrite(reinterpret_cast<const int8_t*>(&file_id), sizeof(file_id), 1, f), 1U);
  CHECK_EQ(fwrite(reinterpret_cast<const int8_t*>(&x), sizeof(x), 1, f), 1U);
  CHECK_EQ(fwrite(reinterpret_cast<const int8_t*>(&y), sizeof(y), 1, f), 1U);
  CHECK_EQ(positional_min_values_.size(), positional_max_values_.size());
  // The positional block is only present when there are stats to persist, which
  // is also the condition under which FileBuffer bumps the stamped metadata
  // version to kGeoPositional. Chunks written at lower versions therefore carry
  // no trailing bytes that a version-gated reader could misinterpret.
  if (positional_min_values_.empty()) {
    return;
  }
  const uint32_t num_positions =
      positional_stats_valid_ ? static_cast<uint32_t>(positional_min_values_.size()) : 0U;
  CHECK_EQ(
      fwrite(reinterpret_cast<const int8_t*>(&num_positions), sizeof(num_positions), 1, f),
      1U);
  if (num_positions > 0) {
    CHECK_EQ(fwrite(reinterpret_cast<const int8_t*>(positional_min_values_.data()),
                    sizeof(double),
                    num_positions,
                    f),
             static_cast<size_t>(num_positions));
    CHECK_EQ(fwrite(reinterpret_cast<const int8_t*>(positional_max_values_.data()),
                    sizeof(double),
                    num_positions,
                    f),
             static_cast<size_t>(num_positions));
  }
  const uint8_t positional_stats_valid = positional_stats_valid_ ? 1U : 0U;
  CHECK_EQ(fwrite(reinterpret_cast<const int8_t*>(&positional_stats_valid),
                  sizeof(positional_stats_valid),
                  1,
                  f),
           1U);
}

void Encoder::copyMetadata(const Encoder* copy_from_encoder) {
  num_elems_ = copy_from_encoder->getNumElems();
  raster_tile_ = copy_from_encoder->getRasterTileInfo();
  copyChunkStats(copy_from_encoder);
  // Positional stats are copied after copyChunkStats because encoder overrides may
  // invalidate positional stats while replacing element stats.
  positional_min_values_ = copy_from_encoder->getPositionalMinStats();
  positional_max_values_ = copy_from_encoder->getPositionalMaxStats();
  positional_stats_valid_ = copy_from_encoder->getPositionalStatsValid();
}

void Encoder::setMetadata(const ChunkMetadata& meta) {
  setNumElems(meta.numElements);
  setRasterTileInfo(meta.rasterTile);
  setChunkStats(meta.chunkStats);
  positional_min_values_ = meta.positionalMin;
  positional_max_values_ = meta.positionalMax;
  positional_stats_valid_ = meta.positionalStatsValid;
  if (positional_stats_valid_ &&
      (positional_min_values_.size() != positional_max_values_.size() ||
       (positional_min_values_.empty() && num_elems_ > 0))) {
    // Positional stats are missing or inconsistent for a non-empty chunk. Do not
    // allow future appends to build partial stats covering only the newly appended
    // rows; degrade to conservative no-prune instead.
    positional_stats_valid_ = false;
    positional_min_values_.clear();
    positional_max_values_.clear();
  }
}

void Encoder::updatePositionalStats(const size_t position, const double value) {
  constexpr size_t max_positional_stats_positions = 8;
  if (!positional_stats_valid_ || position >= max_positional_stats_positions) {
    return;
  }
  if (!std::isfinite(value)) {
    invalidatePositionalStats();
    return;
  }
  if (positional_min_values_.size() <= position) {
    positional_min_values_.resize(position + 1,
                                  std::numeric_limits<double>::infinity());
    positional_max_values_.resize(position + 1,
                                  -std::numeric_limits<double>::infinity());
  }
  positional_min_values_[position] = std::min(positional_min_values_[position], value);
  positional_max_values_[position] = std::max(positional_max_values_[position], value);
}

void Encoder::resetPositionalStats() {
  positional_min_values_.clear();
  positional_max_values_.clear();
  positional_stats_valid_ = true;
}

void Encoder::invalidatePositionalStats() {
  positional_min_values_.clear();
  positional_max_values_.clear();
  positional_stats_valid_ = false;
}
