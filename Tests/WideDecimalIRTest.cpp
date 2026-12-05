/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "Parser/ParserNode.h"
#include "QueryEngine/CodeGenerator.h"
#include "QueryEngine/WideDecimalExtremaState.h"
#include "Shared/ScalableDecimalOps.h"
#include "Shared/scope.h"

#include <gtest/gtest.h>
#include <llvm/ExecutionEngine/MCJIT.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/TargetSelect.h>
#include <algorithm>

extern "C" int64_t cast_wide_decimal_to_i64(uint64_t,
                                            uint64_t,
                                            uint64_t,
                                            uint64_t,
                                            uint32_t,
                                            uint32_t,
                                            uint32_t);

namespace {
std::shared_ptr<Analyzer::ColumnVar> factor(int id, int precision, int scale) {
  return makeExpr<Analyzer::ColumnVar>(
      SQLTypeInfo(kDECIMAL, precision, scale, false), shared::ColumnKey{1, 7, id}, 0);
}

// Model decoded nullable decimal columns as dynamic arguments of a row function.
class ArgumentGenerator : public CodeGenerator {
 public:
  ArgumentGenerator(CgenState& state, llvm::Function* row)
      : CodeGenerator(&state, nullptr), row_(row) {}

 private:
  std::vector<llvm::Value*> codegenColumn(const Analyzer::ColumnVar* col,
                                          const bool,
                                          const CompilationOptions&) override {
    return {row_->getArg(col->getColumnKey().column_id)};
  }
  llvm::Function* row_;
};

TEST(WideDecimalIR, OrdinaryMultiplyKeepsMasterTypes) {
  const SQLTypeInfo a(kDECIMAL, 15, 2, true);
  const SQLTypeInfo b(kDECIMAL, 15, 3, false);
  const bool saved = g_enable_scalable_decimal_ops;
  ScopeGuard restore = [&] { g_enable_scalable_decimal_ops = saved; };
  for (const bool scalable : {false, true}) {
    g_enable_scalable_decimal_ops = scalable;
    SQLTypeInfo lhs, rhs;
    const auto product =
        Analyzer::BinOper::analyze_type_info(kMULTIPLY, a, b, &lhs, &rhs);
    EXPECT_EQ(SQLTypeInfo(kDECIMAL, 30, 5, false), product);
    EXPECT_EQ(SQLTypeInfo(kDECIMAL, 30, 2, true), lhs);
    EXPECT_EQ(SQLTypeInfo(kDECIMAL, 30, 3, false), rhs);
    for (const auto fp : {kFLOAT, kDOUBLE}) {
      const SQLTypeInfo f(fp, false);
      EXPECT_EQ(
          fp,
          Analyzer::BinOper::analyze_type_info(kMULTIPLY, a, f, &lhs, &rhs).get_type());
      EXPECT_EQ(
          fp,
          Analyzer::BinOper::analyze_type_info(kMULTIPLY, f, a, &lhs, &rhs).get_type());
    }
  }
}

TEST(WideDecimalIR, ExactProductUsesOriginalScales) {
  auto a = factor(1, 15, 2);
  auto b = factor(2, 15, 3);
  auto product = Analyzer::BinOper::make_wide_decimal_product(a, b);
  EXPECT_EQ(kWIDE_DECIMAL_PRODUCT, product->get_optype());
  EXPECT_EQ(30, product->get_type_info().get_dimension());
  EXPECT_EQ(5, product->get_type_info().get_scale());
  EXPECT_EQ(a.get(), product->get_left_operand());
  EXPECT_EQ(b.get(), product->get_right_operand());
  EXPECT_EQ(product->toString(), product->deep_copy()->toString());
  auto floating = makeExpr<Analyzer::ColumnVar>(
      SQLTypeInfo(kDOUBLE, false), shared::ColumnKey{1, 7, 3}, 0);
  EXPECT_FALSE(Analyzer::BinOper::supports_wide_decimal_product(a.get(), floating.get()));
  EXPECT_FALSE(
      Analyzer::BinOper::supports_wide_decimal_product(product.get(), product.get()));

  Datum one{};
  one.intval = 1;
  auto literal = makeExpr<Analyzer::Constant>(kINT, false, one);
  auto discount = Parser::OperExpr::normalize(kMINUS, kONE, literal, factor(2, 15, 2));
  auto tax = Parser::OperExpr::normalize(kPLUS, kONE, literal, factor(3, 15, 2));
  auto discounted = Analyzer::BinOper::make_wide_decimal_product(a, discount);
  auto charge = Analyzer::BinOper::make_wide_decimal_product(discounted, tax);
  EXPECT_EQ(tax.get(), charge->get_right_operand());
  EXPECT_EQ(discount.get(), discounted->get_right_operand());
  EXPECT_EQ(38, charge->get_type_info().get_dimension());
  EXPECT_EQ(6, charge->get_type_info().get_scale());
  auto cast = b->add_cast(SQLTypeInfo(kDECIMAL, 15, 2, false));
  auto rounded_input = Analyzer::BinOper::make_wide_decimal_product(a, cast);
  EXPECT_EQ(cast.get(), rounded_input->get_right_operand());
  EXPECT_EQ(4, rounded_input->get_type_info().get_scale());
  const auto approximate = Parser::OperExpr::normalize(kMULTIPLY, kONE, a, floating);
  EXPECT_EQ(kDOUBLE, approximate->get_type_info().get_type());
}

TEST(WideDecimalIR, NativeTermAndFinalizedProjection) {
  llvm::InitializeNativeTarget();
  llvm::InitializeNativeTargetAsmPrinter();
  llvm::LLVMContext ctx;
  auto mod = std::make_unique<llvm::Module>("wide-decimal", ctx);
  CgenState state(ctx);
  state.module_ = mod.get();
  auto& b = state.ir_builder_;
  const auto co = CompilationOptions::defaults(ExecutorDeviceType::CPU);
  const auto pair =
      Analyzer::BinOper::make_wide_decimal_product(factor(1, 18, 2), factor(2, 18, 3));
  const auto triple =
      Analyzer::BinOper::make_wide_decimal_product(pair, factor(3, 18, 1));
  const auto signature = llvm::FunctionType::get(
      b.getInt32Ty(),
      {b.getInt64Ty()->getPointerTo(), b.getInt64Ty(), b.getInt64Ty(), b.getInt64Ty()},
      false);
  for (const std::string name : {"pair", "triple", "term"}) {
    auto* row = llvm::Function::Create(
        signature, llvm::Function::ExternalLinkage, name, mod.get());
    state.current_func_ = row;
    state.row_func_ = row;
    b.SetInsertPoint(llvm::BasicBlock::Create(ctx, "entry", row));
    ArgumentGenerator cg(state, row);
    auto store = [&](unsigned slot, llvm::Value* lv) {
      b.CreateStore(lv, b.CreateGEP(b.getInt64Ty(), row->getArg(0), b.getInt32(slot)));
    };
    if (name == "term") {
      const auto term = cg.codegenWideDecimalAggregateTerm(triple.get(), co);
      for (unsigned i = 0; i < term.words.size(); ++i) {
        store(i, term.words[i]);
      }
      store(4, b.CreateZExt(term.valid, b.getInt64Ty()));
    } else {
      const auto value =
          cg.codegenWideDecimalProduct(name == "pair" ? pair.get() : triple.get(), co);
      store(0, value.low);
      store(1, value.high);
      store(4, b.CreateZExt(value.valid, b.getInt64Ty()));
    }
    b.CreateRet(b.getInt32(0));
  }
  ASSERT_FALSE(llvm::verifyModule(*mod, &llvm::errs()));
  std::string message;
  std::unique_ptr<llvm::ExecutionEngine> jit(llvm::EngineBuilder(std::move(mod))
                                                 .setEngineKind(llvm::EngineKind::JIT)
                                                 .setErrorStr(&message)
                                                 .create());
  ASSERT_TRUE(jit) << message;
  using Row = int32_t (*)(uint64_t*, int64_t, int64_t, int64_t);
  auto get = [&](const char* name) {
    return reinterpret_cast<Row>(jit->getFunctionAddress(name));
  };
  const auto project = get("pair");
  const auto project3 = get("triple");
  const auto term = get("term");
  ASSERT_TRUE(project && project3 && term);
  std::array<uint64_t, 5> out{};
  for (auto [a, bval] : {std::pair<int, int>{200, 150}, {300, 100}}) {
    ASSERT_EQ(0, project(out.data(), a, bval, 0));
    EXPECT_EQ(30000u, out[0]);
    EXPECT_EQ(0u, out[1]);
    EXPECT_EQ(1u, out[4]);
  }
  constexpr int64_t v = INT64_C(1000000000000000);
  ASSERT_EQ(0, term(out.data(), v, v, v));
  const std::array<uint64_t, 5> positive{UINT64_C(0xb22a00000000000),
                                         UINT64_C(0xe086b93ce2f768a0),
                                         UINT64_C(0x2cd76f),
                                         0,
                                         1};
  EXPECT_EQ(positive, out);  // 10^45: must reach SUM intact.
  ASSERT_EQ(0, term(out.data(), v, -v, v));
  const std::array<uint64_t, 5> negative{UINT64_C(0xf4dd600000000000),
                                         UINT64_C(0x1f7946c31d08975f),
                                         UINT64_C(0xffffffffffd32890),
                                         UINT64_MAX,
                                         1};
  EXPECT_EQ(negative, out);
  EXPECT_EQ(int32_t(heavyai::ErrorCode::OVERFLOW_OR_UNDERFLOW),
            project3(out.data(), v, -v, v));  // Same value cannot be a DECIMAL(38,6).
  EXPECT_EQ(negative, out);                   // No partial publication.
  ASSERT_EQ(0, term(out.data(), v, INT64_MIN, v));
  const std::array<uint64_t, 5> null{};
  EXPECT_EQ(null, out);
  ASSERT_EQ(0, project3(out.data(), v, INT64_MIN, v));
  EXPECT_EQ(null, out);

  // A full term can lose without overflow, or win and fit only after a final cast.
  constexpr int64_t large = INT64_C(100000000000000);
  for (const int sign : {-1, 1}) {
    wide_decimal_sum::Partial big{}, small{}, absent{};
    auto make_term =
        [&](int64_t a, int64_t bval, int64_t c, wide_decimal_sum::Partial& p) {
          std::array<uint64_t, 5> row{};
          ASSERT_EQ(0, term(row.data(), a, bval, c));
          std::copy_n(row.begin(), 4, p.total.words);
          p.seen = row[4];
        };
    make_term(sign * large, large, large, big);  // +/-10^42 at scale 6.
    make_term(sign * 7, 1, 1, small);
    make_term(INT64_MIN, 1, 1, absent);
    for (const bool big_first : {false, true}) {
      wide_decimal_sum::Partial min{}, max{};
      for (const auto& p : {absent, big_first ? big : small, big_first ? small : big}) {
        wide_decimal_extrema::merge_private<true>(wide_decimal_sum::slots(min), p);
        wide_decimal_extrema::merge_private<false>(wide_decimal_sum::slots(max), p);
      }
      const auto& near_zero = sign < 0 ? max : min;
      const auto& far_from_zero = sign < 0 ? min : max;
      EXPECT_EQ(1u, near_zero.seen);
      EXPECT_EQ(1u, far_from_zero.seen);
      wide_decimal::Int128 result{};
      ASSERT_EQ(wide_decimal::Status::Ok,
                wide_decimal::finalize(near_zero.total, 6, 38, 6, result));
      EXPECT_EQ(uint64_t(sign * 7), result.words[0]);
      EXPECT_EQ(sign < 0 ? UINT64_MAX : 0, result.words[1]);
      EXPECT_EQ(wide_decimal::Status::Overflow,
                wide_decimal::finalize(far_from_zero.total, 6, 38, 6, result));
      ASSERT_EQ(wide_decimal::Status::Ok,
                wide_decimal::finalize(far_from_zero.total, 6, 38, 0, result));
      EXPECT_EQ(sign < 0 ? UINT64_C(0x4cb460f000000000) : UINT64_C(0xb34b9f1000000000),
                result.words[0]);  // +/-10^36.
      EXPECT_EQ(sign < 0 ? UINT64_C(0xff3f68318436f8ea) : UINT64_C(0x00c097ce7bc90715),
                result.words[1]);
    }
  }
}
TEST(WideDecimalIR, ExplicitCastRoundsFullTermBeforeSum) {
  llvm::InitializeNativeTarget();
  llvm::InitializeNativeTargetAsmPrinter();
  llvm::LLVMContext ctx;
  auto mod = std::make_unique<llvm::Module>("wide-cast", ctx);
  CgenState state(ctx);
  state.module_ = mod.get();
  auto& b = state.ir_builder_;
  auto* i64 = b.getInt64Ty();
  auto* i32 = b.getInt32Ty();
  auto* abi = llvm::FunctionType::get(i64, {i64, i64, i64, i64, i32, i32, i32}, false);
  // The isolated row module has no executor runtime module. Forward its IR
  // call to the actual linked host runtime implementation, with the same ABI.
  auto native = mod->getOrInsertFunction("native_cast_for_test", abi);
  auto* bridge = llvm::Function::Create(
      abi, llvm::Function::ExternalLinkage, "cast_wide_decimal_to_i64", mod.get());
  b.SetInsertPoint(llvm::BasicBlock::Create(ctx, "entry", bridge));
  std::vector<llvm::Value*> args;
  for (auto& arg : bridge->args()) {
    args.push_back(&arg);
  }
  b.CreateRet(b.CreateCall(native, args));
  auto row_type =
      llvm::FunctionType::get(i32, {i64->getPointerTo(), i64, i64, i64}, false);
  const auto co = CompilationOptions::defaults(ExecutorDeviceType::CPU);
  for (const bool three : {false, true}) {
    auto src = Analyzer::BinOper::make_wide_decimal_product(
        factor(1, 18, three ? 12 : 2), factor(2, 18, three ? 12 : 2));
    if (three) {
      src = Analyzer::BinOper::make_wide_decimal_product(src, factor(3, 18, 12));
    }
    auto cast =
        makeExpr<Analyzer::UOper>(SQLTypeInfo(kDECIMAL, 18, 2, false), false, kCAST, src);
    ASSERT_TRUE(Analyzer::BinOper::is_wide_decimal_aggregate_arg(cast.get()));
    auto* row = llvm::Function::Create(
        row_type, llvm::Function::ExternalLinkage, three ? "three" : "two", mod.get());
    state.current_func_ = state.row_func_ = row;
    b.SetInsertPoint(llvm::BasicBlock::Create(ctx, "entry", row));
    ArgumentGenerator cg(state, row);
    auto term = cg.codegenWideDecimalAggregateTerm(cast.get(), co);
    for (unsigned i = 0; i < term.words.size(); ++i) {
      b.CreateStore(term.words[i], b.CreateGEP(i64, row->getArg(0), b.getInt32(i)));
    }
    b.CreateStore(b.CreateZExt(term.valid, i64),
                  b.CreateGEP(i64, row->getArg(0), b.getInt32(4)));
    b.CreateRet(b.getInt32(0));
  }
  ASSERT_FALSE(llvm::verifyModule(*mod, &llvm::errs()));
  std::unique_ptr<llvm::ExecutionEngine> jit(
      llvm::EngineBuilder(std::move(mod)).setEngineKind(llvm::EngineKind::JIT).create());
  ASSERT_TRUE(jit);
  jit->addGlobalMapping("native_cast_for_test",
                        reinterpret_cast<uintptr_t>(&cast_wide_decimal_to_i64));
  using Row = int32_t (*)(uint64_t*, int64_t, int64_t, int64_t);
  auto two = reinterpret_cast<Row>(jit->getFunctionAddress("two"));
  auto three = reinterpret_cast<Row>(jit->getFunctionAddress("three"));
  ASSERT_TRUE(two && three);
  std::array<uint64_t, 5> out{};
  for (int sign : {1, -1}) {
    const uint64_t ext = sign < 0 ? UINT64_MAX : 0;
    ASSERT_EQ(0, two(out.data(), sign * 49, INT64_C(188232082384791343), 0));
    EXPECT_EQ(uint64_t(sign * INT64_C(92233720368547758)), out[0]);
    EXPECT_EQ(1u, out[4]);
    ASSERT_EQ(0, two(out.data(), sign * 50, 1, 0));
    const std::array<uint64_t, 5> tied{uint64_t(sign), ext, ext, ext, 1};
    EXPECT_EQ(tied, out);
    ASSERT_EQ(0, two(out.data(), sign * 49, 1, 0));
    EXPECT_EQ(0u, out[0]);  // Each +/-0.0049 rounds to zero *before* SUM.
    EXPECT_EQ(1u, out[4]);
  }
  constexpr int64_t v = INT64_C(10000000000000000);
  ASSERT_EQ(0, three(out.data(), v, v, v));  // raw 10^48, dropped 34 places.
  const std::array<uint64_t, 5> large{UINT64_C(100000000000000), 0, 0, 0, 1};
  EXPECT_EQ(large, out);
  EXPECT_EQ(int32_t(heavyai::ErrorCode::OVERFLOW_OR_UNDERFLOW), two(out.data(), v, v, 0));
  EXPECT_EQ(large, out);
  ASSERT_EQ(0, two(out.data(), INT64_MIN, v, 0));
  const std::array<uint64_t, 5> null{};
  EXPECT_EQ(null, out);
}
}  // namespace
