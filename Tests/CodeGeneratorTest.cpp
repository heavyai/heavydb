/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/raw_os_ostream.h>
#include <llvm/Transforms/Utils/Cloning.h>

#include "Analyzer/Analyzer.h"
#include "QueryEngine/CgenState.h"
#include "QueryEngine/CodeGenerator.h"
#include "QueryEngine/Descriptors/QueryCompilationDescriptor.h"
#include "QueryEngine/Execute.h"
#include "QueryEngine/IRCodegenUtils.h"
#include "QueryEngine/LLVMGlobalContext.h"
#include "QueryEngine/QueryIR.h"
#include "QueryEngine/Visitors/TransientStringLiteralsVisitor.h"
#include "Shared/DbObjectKeys.h"
#include "TestHelpers.h"

TEST(CodeGeneratorTest, CloneSegmentedDecoderOnDemand) {
  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  CgenState state(1, false, executor.get());
  state.set_module_shallow_copy(executor->get_rt_module(), true);
  std::unique_ptr<llvm::Module> module(state.module_);
  auto* decoder = module->getFunction("segmented_column_ptr");
  ASSERT_NE(nullptr, decoder);
  ASSERT_TRUE(decoder->isDeclaration());
  ASSERT_EQ(3U, decoder->arg_size());

  auto* caller = llvm::Function::Create(decoder->getFunctionType(),
                                        llvm::GlobalValue::InternalLinkage,
                                        "decode_test",
                                        module.get());
  auto* entry = llvm::BasicBlock::Create(module->getContext(), "entry", caller);
  state.ir_builder_.SetInsertPoint(entry);
  std::vector<llvm::Value*> args;
  for (auto& arg : caller->args()) {
    args.push_back(&arg);
  }
  state.ir_builder_.CreateRet(state.emitCall("segmented_column_ptr", args));
  EXPECT_FALSE(decoder->isDeclaration());
  EXPECT_FALSE(llvm::verifyFunction(*decoder));
  EXPECT_FALSE(llvm::verifyFunction(*caller));
}

TEST(CodeGeneratorTest, QuietGpuCompilationRetainsDiagnosticIR) {
  llvm::LLVMContext context;
  llvm::Module module("diagnostic", context);
  const auto make_func = [&](const char* name) {
    auto* type = llvm::FunctionType::get(llvm::Type::getVoidTy(context), false);
    return llvm::Function::Create(type, llvm::Function::ExternalLinkage, name, module);
  };
  const auto multifrag = make_func("multifrag");
  const auto query = make_func("query");
  const auto row = make_func("row");
  const auto filter = make_func("filter");
  const auto expected = serialize_llvm_object(multifrag) + serialize_llvm_object(query) +
                        serialize_llvm_object(row);
  for (auto device : {ExecutorDeviceType::CPU, ExecutorDeviceType::GPU}) {
    for (bool requested : {false, true}) {
      for (auto* optional_filter : {static_cast<llvm::Function*>(nullptr), filter}) {
        CompilationResult result{};
        result.llvm_ir =
            capture_query_ir(device, requested, multifrag, query, row, optional_filter);
        const auto want =
            requested || device == ExecutorDeviceType::GPU
                ? expected + (optional_filter ? serialize_llvm_object(filter) : "")
                : std::string{};
        EXPECT_EQ(want, result.llvm_ir);
        std::ostringstream diagnostic;
        diagnostic << result;
        EXPECT_NE(std::string::npos,
                  diagnostic.str().find("BEGIN LLVM IR\n" + want + "END LLVM IR"));
      }
    }
  }
}

TEST(CodeGeneratorTest, PendingStringLiteralFlushPreservesBulkIds) {
  const shared::StringDictKey key{-1, 108};
  auto dictionary = std::make_shared<StringDictionary>(key, "", true, false, false);
  ASSERT_EQ(0, dictionary->getOrAdd("stored"));
  ASSERT_EQ(1, dictionary->getOrAdd("after_generation"));
  StringDictionaryProxy actual(dictionary, key, 1);
  StringDictionaryProxy expected(dictionary, key, 1);
  TransientStringLiteralsVisitor visitor(&actual, nullptr);
  const std::vector<std::vector<std::string>> groups{
      {},
      {"stored"},
      {"first"},
      {"first"},
      {"after_generation"},
      {""},
      {"second", "stored", "first", "second", "third"}};
  for (const auto& group : groups) {
    for (const auto& text : group) {
      Datum value{};
      value.stringval = new std::string(text);  // Constant owns its string.
      const Analyzer::Constant literal(kTEXT, false, value);
      visitor.visitConstant(&literal);
    }
    EXPECT_EQ(expected.transientEntryCount(), actual.transientEntryCount());
    expected.getOrAddTransientBulk(group);
    visitor.flushStringLiterals();
    EXPECT_EQ(expected.transientEntryCount(), actual.transientEntryCount());
    for (const auto& text : group) {
      EXPECT_EQ(expected.getIdOfString(text), actual.getIdOfString(text)) << text;
    }
  }
}

TEST(CodeGeneratorTest, IntegerConstant) {
  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID).get();
  auto llvm_module = llvm::CloneModule(*executor->get_rt_module());
  ScalarCodeGenerator code_generator(executor, std::move(llvm_module));
  CompilationOptions co = CompilationOptions::defaults(ExecutorDeviceType::CPU);
  co.hoist_literals = false;

  Datum d;
  d.intval = 42;
  auto constant = makeExpr<Analyzer::Constant>(kINT, false, d);
  const auto compiled_expr = code_generator.compile(constant.get(), true, co);
  verify_function_ir(compiled_expr.func);
  ASSERT_TRUE(compiled_expr.inputs.empty());

  using FuncPtr = int (*)(int*);
  auto func_ptr = reinterpret_cast<FuncPtr>(
      code_generator.generateNativeCode(executor, compiled_expr, co).begin()->second);
  CHECK(func_ptr);
  int out;
  int err = func_ptr(&out);
  ASSERT_EQ(err, 0);
  ASSERT_EQ(out, d.intval);
}

TEST(CodeGeneratorTest, IntegerAdd) {
  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID).get();
  auto llvm_module = llvm::CloneModule(*executor->get_rt_module());
  ScalarCodeGenerator code_generator(executor, std::move(llvm_module));
  CompilationOptions co = CompilationOptions::defaults(ExecutorDeviceType::CPU);
  co.hoist_literals = false;

  Datum d;
  d.intval = 42;
  auto lhs = makeExpr<Analyzer::Constant>(kINT, false, d);
  auto rhs = makeExpr<Analyzer::Constant>(kINT, false, d);
  auto plus = makeExpr<Analyzer::BinOper>(kINT, kPLUS, kONE, lhs, rhs);
  const auto compiled_expr = code_generator.compile(plus.get(), true, co);
  verify_function_ir(compiled_expr.func);
  ASSERT_TRUE(compiled_expr.inputs.empty());

  using FuncPtr = int (*)(int*);
  auto func_ptr = reinterpret_cast<FuncPtr>(
      code_generator.generateNativeCode(executor, compiled_expr, co).begin()->second);
  CHECK(func_ptr);
  int out;
  int err = func_ptr(&out);
  ASSERT_EQ(err, 0);
  ASSERT_EQ(out, d.intval + d.intval);
}

TEST(CodeGeneratorTest, IntegerColumn) {
  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID).get();
  auto llvm_module = llvm::CloneModule(*executor->get_rt_module());
  ScalarCodeGenerator code_generator(executor, std::move(llvm_module));
  CompilationOptions co = CompilationOptions::defaults(ExecutorDeviceType::CPU);
  co.hoist_literals = false;

  SQLTypeInfo ti(kINT, false);
  shared::ColumnKey column_key{1, 1, 5};
  int32_t rte_idx = 0;
  auto col = makeExpr<Analyzer::ColumnVar>(ti, column_key, rte_idx);
  const auto compiled_expr = code_generator.compile(col.get(), true, co);
  verify_function_ir(compiled_expr.func);
  ASSERT_EQ(compiled_expr.inputs.size(), size_t(1));
  ASSERT_TRUE(*compiled_expr.inputs.front() == *col);

  using FuncPtr = int (*)(int*, int);
  auto func_ptr = reinterpret_cast<FuncPtr>(
      code_generator.generateNativeCode(executor, compiled_expr, co).begin()->second);
  CHECK(func_ptr);
  int out;
  int err = func_ptr(&out, 17);
  ASSERT_EQ(err, 0);
  ASSERT_EQ(out, 17);
}

TEST(CodeGeneratorTest, IntegerExpr) {
  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID).get();
  auto llvm_module = llvm::CloneModule(*executor->get_rt_module());
  ScalarCodeGenerator code_generator(executor, std::move(llvm_module));
  CompilationOptions co = CompilationOptions::defaults(ExecutorDeviceType::CPU);
  co.hoist_literals = false;

  SQLTypeInfo ti(kINT, false);
  shared::ColumnKey column_key{1, 1, 5};
  int rte_idx = 0;
  auto lhs = makeExpr<Analyzer::ColumnVar>(ti, column_key, rte_idx);
  Datum d;
  d.intval = 42;
  auto rhs = makeExpr<Analyzer::Constant>(kINT, false, d);
  auto plus = makeExpr<Analyzer::BinOper>(kINT, kPLUS, kONE, lhs, rhs);
  const auto compiled_expr = code_generator.compile(plus.get(), true, co);
  verify_function_ir(compiled_expr.func);
  ASSERT_EQ(compiled_expr.inputs.size(), size_t(1));
  ASSERT_TRUE(*compiled_expr.inputs.front() == *lhs);

  using FuncPtr = int (*)(int*, int);
  auto func_ptr = reinterpret_cast<FuncPtr>(
      code_generator.generateNativeCode(executor, compiled_expr, co).begin()->second);
  CHECK(func_ptr);
  int out;
  int err = func_ptr(&out, 58);
  ASSERT_EQ(err, 0);
  ASSERT_EQ(out, 100);
}

#ifdef HAVE_CUDA
void free_param_pointers(const std::vector<void*>& param_ptrs,
                         CudaMgr_Namespace::CudaMgr* cuda_mgr) {
  for (const auto param_ptr : param_ptrs) {
    const auto device_ptr =
        reinterpret_cast<int8_t*>(*reinterpret_cast<CUdeviceptr*>(param_ptr));
    cuda_mgr->freeDeviceMem(device_ptr);
  }
}

TEST(CodeGeneratorTest, IntegerConstantGPU) {
  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID).get();
  auto llvm_module = llvm::CloneModule(*executor->get_rt_module());
  ScalarCodeGenerator code_generator(executor, std::move(llvm_module));
  CompilationOptions co = CompilationOptions::defaults(ExecutorDeviceType::GPU);
  co.hoist_literals = false;

  Datum d;
  d.intval = 42;
  auto constant = makeExpr<Analyzer::Constant>(kINT, false, d);
  const auto compiled_expr = code_generator.compile(constant.get(), true, co);
  verify_function_ir(compiled_expr.func);
  ASSERT_TRUE(compiled_expr.inputs.empty());

  const auto native_function_per_device =
      code_generator.generateNativeCode(executor, compiled_expr, co);

  for (auto [gpu_idx, native_function_pointer] : native_function_per_device) {
    auto func_ptr = reinterpret_cast<CUfunction>(native_function_pointer);

    std::vector<void*> param_ptrs;
    CUdeviceptr err = reinterpret_cast<CUdeviceptr>(
        code_generator.getCudaMgr()->allocateDeviceMem(4, gpu_idx));
    CUdeviceptr out = reinterpret_cast<CUdeviceptr>(
        code_generator.getCudaMgr()->allocateDeviceMem(4, gpu_idx));
    param_ptrs.push_back(&err);
    param_ptrs.push_back(&out);
    cuLaunchKernel(func_ptr, 1, 1, 1, 1, 1, 1, 0, nullptr, &param_ptrs[0], nullptr);
    int32_t host_err;
    int32_t host_out;
    code_generator.getCudaMgr()->copyDeviceToHost(reinterpret_cast<int8_t*>(&host_err),
                                                  reinterpret_cast<const int8_t*>(err),
                                                  4,
                                                  "");
    code_generator.getCudaMgr()->copyDeviceToHost(reinterpret_cast<int8_t*>(&host_out),
                                                  reinterpret_cast<const int8_t*>(out),
                                                  4,
                                                  "");

    ASSERT_EQ(host_err, 0);
    ASSERT_EQ(host_out, d.intval);
    free_param_pointers(param_ptrs, code_generator.getCudaMgr());
  }
}

TEST(CodeGeneratorTest, IntegerAddGPU) {
  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID).get();
  auto llvm_module = llvm::CloneModule(*executor->get_rt_module());
  ScalarCodeGenerator code_generator(executor, std::move(llvm_module));
  CompilationOptions co = CompilationOptions::defaults(ExecutorDeviceType::GPU);
  co.hoist_literals = false;

  Datum d;
  d.intval = 42;
  auto lhs = makeExpr<Analyzer::Constant>(kINT, false, d);
  auto rhs = makeExpr<Analyzer::Constant>(kINT, false, d);
  auto plus = makeExpr<Analyzer::BinOper>(kINT, kPLUS, kONE, lhs, rhs);
  const auto compiled_expr = code_generator.compile(plus.get(), true, co);
  verify_function_ir(compiled_expr.func);
  ASSERT_TRUE(compiled_expr.inputs.empty());

  const auto native_function_per_device =
      code_generator.generateNativeCode(executor, compiled_expr, co);

  for (auto [gpu_idx, native_function_pointer] : native_function_per_device) {
    auto func_ptr = reinterpret_cast<CUfunction>(native_function_pointer);

    std::vector<void*> param_ptrs;
    CUdeviceptr err = reinterpret_cast<CUdeviceptr>(
        code_generator.getCudaMgr()->allocateDeviceMem(4, gpu_idx));
    CUdeviceptr out = reinterpret_cast<CUdeviceptr>(
        code_generator.getCudaMgr()->allocateDeviceMem(4, gpu_idx));
    param_ptrs.push_back(&err);
    param_ptrs.push_back(&out);
    cuLaunchKernel(func_ptr, 1, 1, 1, 1, 1, 1, 0, nullptr, &param_ptrs[0], nullptr);
    int32_t host_err;
    int32_t host_out;
    code_generator.getCudaMgr()->copyDeviceToHost(reinterpret_cast<int8_t*>(&host_err),
                                                  reinterpret_cast<const int8_t*>(err),
                                                  4,
                                                  "");
    code_generator.getCudaMgr()->copyDeviceToHost(reinterpret_cast<int8_t*>(&host_out),
                                                  reinterpret_cast<const int8_t*>(out),
                                                  4,
                                                  "");

    ASSERT_EQ(host_err, 0);
    ASSERT_EQ(host_out, d.intval + d.intval);
    free_param_pointers(param_ptrs, code_generator.getCudaMgr());
  }
}

TEST(CodeGeneratorTest, IntegerColumnGPU) {
  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID).get();
  auto llvm_module = llvm::CloneModule(*executor->get_rt_module());
  ScalarCodeGenerator code_generator(executor, std::move(llvm_module));
  CompilationOptions co = CompilationOptions::defaults(ExecutorDeviceType::GPU);
  co.hoist_literals = false;

  SQLTypeInfo ti(kINT, false);
  shared::ColumnKey column_key{1, 1, 5};
  int rte_idx = 0;
  auto col = makeExpr<Analyzer::ColumnVar>(ti, column_key, rte_idx);
  const auto compiled_expr = code_generator.compile(col.get(), true, co);
  verify_function_ir(compiled_expr.func);
  ASSERT_EQ(compiled_expr.inputs.size(), size_t(1));
  ASSERT_TRUE(*compiled_expr.inputs.front() == *col);

  const auto native_function_per_device =
      code_generator.generateNativeCode(executor, compiled_expr, co);

  for (auto [gpu_idx, native_function_pointer] : native_function_per_device) {
    auto func_ptr = reinterpret_cast<CUfunction>(native_function_pointer);

    std::vector<void*> param_ptrs;
    CUdeviceptr err = reinterpret_cast<CUdeviceptr>(
        code_generator.getCudaMgr()->allocateDeviceMem(4, gpu_idx));
    CUdeviceptr out = reinterpret_cast<CUdeviceptr>(
        code_generator.getCudaMgr()->allocateDeviceMem(4, gpu_idx));
    CUdeviceptr in = reinterpret_cast<CUdeviceptr>(
        code_generator.getCudaMgr()->allocateDeviceMem(4, gpu_idx));
    int host_in = 17;
    code_generator.getCudaMgr()->copyHostToDevice(
        reinterpret_cast<int8_t*>(in),
        reinterpret_cast<const int8_t*>(&host_in),
        4,
        gpu_idx,
        "");
    param_ptrs.push_back(&err);
    param_ptrs.push_back(&out);
    param_ptrs.push_back(&in);
    cuLaunchKernel(func_ptr, 1, 1, 1, 1, 1, 1, 0, nullptr, &param_ptrs[0], nullptr);
    int32_t host_err;
    int32_t host_out;
    code_generator.getCudaMgr()->copyDeviceToHost(reinterpret_cast<int8_t*>(&host_err),
                                                  reinterpret_cast<const int8_t*>(err),
                                                  4,
                                                  "");
    code_generator.getCudaMgr()->copyDeviceToHost(reinterpret_cast<int8_t*>(&host_out),
                                                  reinterpret_cast<const int8_t*>(out),
                                                  4,
                                                  "");

    ASSERT_EQ(host_err, 0);
    ASSERT_EQ(host_out, 17);
    free_param_pointers(param_ptrs, code_generator.getCudaMgr());
  }
}

TEST(CodeGeneratorTest, IntegerExprGPU) {
  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID).get();
  auto llvm_module = llvm::CloneModule(*executor->get_rt_module());
  ScalarCodeGenerator code_generator(executor, std::move(llvm_module));
  CompilationOptions co = CompilationOptions::defaults(ExecutorDeviceType::GPU);
  co.hoist_literals = false;

  SQLTypeInfo ti(kINT, false);
  shared::ColumnKey column_key{1, 1, 5};
  int rte_idx = 0;
  auto lhs = makeExpr<Analyzer::ColumnVar>(ti, column_key, rte_idx);
  Datum d;
  d.intval = 42;
  auto rhs = makeExpr<Analyzer::Constant>(kINT, false, d);
  auto plus = makeExpr<Analyzer::BinOper>(kINT, kPLUS, kONE, lhs, rhs);
  const auto compiled_expr = code_generator.compile(plus.get(), true, co);
  verify_function_ir(compiled_expr.func);
  ASSERT_EQ(compiled_expr.inputs.size(), size_t(1));
  ASSERT_TRUE(*compiled_expr.inputs.front() == *lhs);

  const auto native_function_per_device =
      code_generator.generateNativeCode(executor, compiled_expr, co);

  for (auto [gpu_idx, native_function_pointer] : native_function_per_device) {
    auto func_ptr = reinterpret_cast<CUfunction>(native_function_pointer);

    std::vector<void*> param_ptrs;
    CUdeviceptr err = reinterpret_cast<CUdeviceptr>(
        code_generator.getCudaMgr()->allocateDeviceMem(4, gpu_idx));
    CUdeviceptr out = reinterpret_cast<CUdeviceptr>(
        code_generator.getCudaMgr()->allocateDeviceMem(4, gpu_idx));
    CUdeviceptr in = reinterpret_cast<CUdeviceptr>(
        code_generator.getCudaMgr()->allocateDeviceMem(4, gpu_idx));
    int host_in = 58;
    code_generator.getCudaMgr()->copyHostToDevice(
        reinterpret_cast<int8_t*>(in),
        reinterpret_cast<const int8_t*>(&host_in),
        4,
        gpu_idx,
        "");
    param_ptrs.push_back(&err);
    param_ptrs.push_back(&out);
    param_ptrs.push_back(&in);
    cuLaunchKernel(func_ptr, 1, 1, 1, 1, 1, 1, 0, nullptr, &param_ptrs[0], nullptr);
    int32_t host_err;
    int32_t host_out;
    code_generator.getCudaMgr()->copyDeviceToHost(reinterpret_cast<int8_t*>(&host_err),
                                                  reinterpret_cast<const int8_t*>(err),
                                                  4,
                                                  "");
    code_generator.getCudaMgr()->copyDeviceToHost(reinterpret_cast<int8_t*>(&host_out),
                                                  reinterpret_cast<const int8_t*>(out),
                                                  4,
                                                  "");

    ASSERT_EQ(host_err, 0);
    ASSERT_EQ(host_out, 100);
    free_param_pointers(param_ptrs, code_generator.getCudaMgr());
  }
}
#endif  // HAVE_CUDA

int main(int argc, char** argv) {
  TestHelpers::init_logger_stderr_only(argc, argv);
  testing::InitGoogleTest(&argc, argv);
  int err = RUN_ALL_TESTS();
  return err;
}
