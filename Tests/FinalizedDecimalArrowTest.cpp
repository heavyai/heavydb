/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "QueryEngine/ArrowDecimalTarget.h"

#include <arrow/io/api.h>
#include <arrow/ipc/api.h>
#include <gtest/gtest.h>

using namespace result_set;

TEST(FinalizedDecimalArrow, RoundsScaledValueOnlyAtPresentation) {
  // At 2^64 a binary64 ULP is 4096. Decimal coefficients one unit apart
  // straddle the tie, including when the last digit is fractional.
  EXPECT_EQ(0x1p64, presentDecimalAsDouble({{2048, 1}}, 0));
  EXPECT_EQ(0x1.0000000000001p64, presentDecimalAsDouble({{2049, 1}}, 0));
  EXPECT_EQ(0x1p64, presentDecimalAsDouble({{20479, 10}}, 1));
  EXPECT_EQ(0x1.0000000000001p64, presentDecimalAsDouble({{20481, 10}}, 1));
  EXPECT_EQ(-1e-38, presentDecimalAsDouble({{UINT64_MAX, UINT64_MAX}}, 38));
  wide_decimal::Int256 total{{0, 0, 1, 0}};
  ASSERT_TRUE(wide_decimal::add(total, {{10, 0, UINT64_MAX, UINT64_MAX}}));
  wide_decimal::Int128 result;
  ASSERT_EQ(wide_decimal::Status::Ok, wide_decimal::finalize(total, 39, 38, 38, result));
  EXPECT_EQ(1e-38, presentDecimalAsDouble(result, 38));
}

TEST(FinalizedDecimalArrow, ExactCellsRoundTripThroughIpc) {
  auto type = arrow::decimal128(38, 5);
  auto schema = arrow::schema({arrow::field("amount", type, true)});
  arrow::Decimal128Builder builder(type);
  // Independent physical columns: they need not be adjacent in a columnar result.
  const uint64_t low[] = {12345, uint64_t{0} - 12345, uint64_t{1} << 63, 0, 42};
  const uint64_t high[] = {1, UINT64_MAX - 1, 0, 0, 1};
  const uint64_t valid[] = {1, 1, 1, 1, 0};
  for (size_t i = 0; i < 5; ++i) {
    const auto target = readFinalizedDecimal({{{low[i], high[i]}}, valid[i]}, 5);
    ASSERT_TRUE(appendFinalizedDecimal(builder, target, true).ok());
  }

  std::shared_ptr<arrow::Array> values;
  ASSERT_TRUE(builder.Finish(&values).ok());
  auto batch = arrow::RecordBatch::Make(schema, 5, {values});
  ASSERT_TRUE(batch->ValidateFull().ok());
  auto sink = arrow::io::BufferOutputStream::Create().ValueOrDie();
  auto writer = arrow::ipc::MakeStreamWriter(sink, schema).ValueOrDie();
  ASSERT_TRUE(writer->WriteRecordBatch(*batch).ok());
  ASSERT_TRUE(writer->Close().ok());
  auto input = std::make_shared<arrow::io::BufferReader>(sink->Finish().ValueOrDie());
  auto reader = arrow::ipc::RecordBatchStreamReader::Open(input).ValueOrDie();
  std::shared_ptr<arrow::RecordBatch> restored;
  ASSERT_TRUE(reader->ReadNext(&restored).ok());
  ASSERT_TRUE(restored);
  const auto& array = static_cast<const arrow::Decimal128Array&>(*restored->column(0));
  const char* expected[] = {"184467440737095.63961",
                            "-184467440737095.63961",
                            "92233720368547.75808",
                            "0.00000"};
  ASSERT_EQ(5, array.length());
  ASSERT_EQ(1, array.null_count());
  for (int64_t i = 0; i < 4; ++i) {
    EXPECT_EQ(expected[i], array.FormatValue(i));
    const auto target = readArrowDecimal(array, i);
    ASSERT_TRUE(target.coefficient);
    EXPECT_EQ(low[i], target.coefficient->words[0]);
    EXPECT_EQ(high[i], target.coefficient->words[1]);
    EXPECT_EQ(5, target.scale);
  }
  EXPECT_FALSE(readArrowDecimal(array, 4).coefficient);
}

TEST(FinalizedDecimalArrow, RejectsIncompatibleLayoutOrFieldBeforeAppend) {
  arrow::Decimal128Builder builder(arrow::decimal128(18, 5));
  const FinalizedDecimalSlots zero{{{0, 0}}, 1};
  EXPECT_THROW(readFinalizedDecimal((FinalizedDecimalSlots{{{0, 0}}, 2}), 5),
               std::invalid_argument);
  EXPECT_FALSE(appendFinalizedDecimal(builder, readFinalizedDecimal(zero, 4), true).ok());
  EXPECT_FALSE(
      appendFinalizedDecimal(builder, readFinalizedDecimal({{{0, 1}}, 1}, 5), true).ok());
  EXPECT_FALSE(
      appendFinalizedDecimal(builder, readFinalizedDecimal({{{0, 0}}, 0}, 5), false)
          .ok());
  EXPECT_EQ(0, builder.length());
}

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
