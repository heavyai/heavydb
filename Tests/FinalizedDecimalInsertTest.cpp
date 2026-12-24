/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <gtest/gtest.h>
#include "Fragmenter/TargetValueConvertersFactories.h"

namespace {
TEST(FinalizedDecimalInsert, ChecksFullValueBeforeWritingEncodedInput) {
  const SQLTypeInfo source(kDECIMAL, 38, 2, false);
  ColumnDescriptor dest;
  dest.columnId = 3;
  dest.columnName = "v";
  dest.columnType = SQLTypeInfo(kDECIMAL, 4, 2, false, kENCODING_FIXED, 16, kNULLT);
  auto converter =
      TargetValueConverterFactory::createForFinalizedDecimal(&dest, source, 3);
  auto put = [&](size_t row, std::optional<wide_decimal::Int128> c) {
    const TargetValue value = result_set::FinalizedDecimalTarget{c, 2};
    converter->convertToColumnarFormat(row, &value);
  };
  put(0, wide_decimal::Int128{{9999, 0}});
  put(1, wide_decimal::Int128{{uint64_t(-9999), UINT64_MAX}});
  put(2, std::nullopt);
  EXPECT_THROW(put(0, (wide_decimal::Int128{{uint64_t(-32768), UINT64_MAX}})),
               std::runtime_error);
  EXPECT_THROW(put(0, (wide_decimal::Int128{{32768, 0}})), std::runtime_error);
  // A small low word alone does not establish that the coefficient fits.
  EXPECT_THROW(put(0, (wide_decimal::Int128{{7, 1}})), std::runtime_error);
  Fragmenter_Namespace::InsertData block{};
  converter->addDataBlocksToInsertData(block);
  ASSERT_EQ(1u, block.data.size());
  const auto* data = reinterpret_cast<const int64_t*>(block.data[0].numbersPtr);
  EXPECT_EQ(9999, data[0]);
  EXPECT_EQ(-9999, data[1]);
  EXPECT_EQ(-32768, data[2]);
}

TEST(FinalizedDecimalInsert, HonorsDeclaredPrecisionScaleAndNullability) {
  const SQLTypeInfo source(kDECIMAL, 30, 5, false);
  ColumnDescriptor dest;
  dest.columnId = 2;
  dest.columnName = "v";
  dest.columnType = SQLTypeInfo(kDECIMAL, 7, 5, true);
  auto converter =
      TargetValueConverterFactory::createForFinalizedDecimal(&dest, source, 1);
  auto put = [&](const TargetValue& x) { converter->convertToColumnarFormat(0, &x); };
  const auto v = [](uint64_t low) -> TargetValue {
    return result_set::FinalizedDecimalTarget{wide_decimal::Int128{{low, 0}}, 5};
  };
  put(v(9999999));
  EXPECT_THROW(put(v(10000000)), std::runtime_error);
  EXPECT_THROW(put(result_set::FinalizedDecimalTarget{std::nullopt, 5}),
               std::runtime_error);
  Fragmenter_Namespace::InsertData block{};
  converter->addDataBlocksToInsertData(block);
  ASSERT_EQ(1u, block.data.size());
  EXPECT_EQ(9999999, *reinterpret_cast<const int64_t*>(block.data[0].numbersPtr));
  dest.columnType = SQLTypeInfo(kDECIMAL, 7, 2, true);
  EXPECT_THROW(TargetValueConverterFactory::createForFinalizedDecimal(&dest, source, 1),
               std::runtime_error);
  dest.columnType = SQLTypeInfo(kDECIMAL, 19, 5, false);
  EXPECT_THROW(TargetValueConverterFactory::createForFinalizedDecimal(&dest, source, 1),
               std::runtime_error);
}
}  // namespace
