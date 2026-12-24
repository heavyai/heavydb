/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <llvm/Transforms/Utils/Cloning.h>

#include "CodegenHelper.h"
#include "GpuSharedMemoryUtils.h"
#include "ResultSetReductionJIT.h"
#include "RuntimeFunctions.h"

bool g_enable_smem_keyed_group_by{false};

void gpu_shared_memory::claim_group_key(llvm::IRBuilder<>& builder,
                                        llvm::Value* dest,
                                        llvm::ArrayRef<llvm::Value*> key) {
  CHECK(!key.empty());
  // A bin has one owner for its key, not for its aggregates. Consumers read the
  // key after the CTA barrier (shared) or kernel completion (global).
  auto* claim = builder.CreateAtomicCmpXchg(dest,
                                            builder.getInt64(EMPTY_KEY_64),
                                            key.front(),
                                            llvm::Align(8),
                                            llvm::AtomicOrdering::Monotonic,
                                            llvm::AtomicOrdering::Monotonic);
  if (key.size() > 1) {
    auto* function = builder.GetInsertBlock()->getParent();
    auto* owner = llvm::BasicBlock::Create(builder.getContext(), "key_owner", function);
    auto* done = llvm::BasicBlock::Create(builder.getContext(), "key_done", function);
    builder.CreateCondBr(builder.CreateExtractValue(claim, 1), owner, done);
    builder.SetInsertPoint(owner);
    for (size_t i = 1; i < key.size(); ++i) {
      builder.CreateStore(
          key[i], builder.CreateGEP(builder.getInt64Ty(), dest, builder.getInt64(i)));
    }
    builder.CreateBr(done);
    builder.SetInsertPoint(done);
  }
}

GpuSharedMemCodeBuilder::GpuSharedMemCodeBuilder(
    llvm::Module* llvm_module,
    llvm::LLVMContext& context,
    const QueryMemoryDescriptor& qmd,
    const std::vector<TargetInfo>& targets,
    const std::vector<int64_t>& init_agg_values,
    const size_t executor_id)
    : executor_id_(executor_id)
    , module_(llvm_module)
    , context_(context)
    , reduction_func_(nullptr)
    , init_func_(nullptr)
    , query_mem_desc_(qmd)
    , targets_(targets)
    , init_agg_values_(init_agg_values) {
  // todo (yoonmin): update this comments when opening more cases exploiting the share mem
  /**
   * This class currently works only with:
   * 1. row-wise output memory layout
   * 2. GroupByPerfectHash
   * 3. small output buffers that fit in per-block shared memory
   *
   * All conditions can be relaxed if proper code is added to support them in the future.
   */
  CHECK(!query_mem_desc_.didOutputColumnar());
  CHECK(query_mem_desc_.getQueryDescriptionType() ==
        QueryDescriptionType::GroupByPerfectHash);
}

void GpuSharedMemCodeBuilder::codegen() {
  auto timer = DEBUG_TIMER(__func__);

  // codegen the init function
  init_func_ = createInitFunction();
  CHECK(init_func_);
  codegenInitialization();
  verify_function_ir(init_func_);

  // codegen the reduction function:
  reduction_func_ = createReductionFunction();
  CHECK(reduction_func_);
  codegenReduction();
  verify_function_ir(reduction_func_);
}

/**
 * The reduction function is going to be used to reduce group by buffer
 * stored in the shared memory, back into global memory buffer. The general
 * procedure is very similar to the what we have ResultSetReductionJIT, with some
 * major differences that will be discussed below:
 *
 * The general procedure is as follows:
 * 1. the function takes three arguments: 1) dest_buffer_ptr which points to global memory
 * group by buffer (what existed before), 2) src_buffer_ptr which points to the shared
 * memory group by buffer, exclusively accessed by each specific GPU thread-block, 3)
 * total buffer size.
 * 2. We assign each thread to a specific entry (all targets within that entry), so any
 * thread with an index larger than max entries, will have an early return from this
 * function
 * 3. It is assumed here that there are at least as many threads in the GPU as there are
 * entries in the group by buffer. In practice, given the buffer sizes that we deal with,
 * this is a reasonable asumption, but can be easily relaxed in the future if needed to:
 * threads can form a loop and process all entries until all are finished. It should be
 * noted that we currently don't use shared memory if there are more entries than number
 * of threads.
 * 4. We loop over all slots corresponding to a specific entry, and use
 * ResultSetReductionJIT's reduce_one_entry_idx to reduce one slot from the destination
 * buffer into source buffer. The only difference is that we should replace all agg_*
 * funcitons within this code with their agg_*_shared counterparts, which use atomics
 * operations and are used on the GPU.
 * 5. Once all threads are done, we return from the function.
 */
void GpuSharedMemCodeBuilder::codegenReduction() {
  CHECK(reduction_func_);
  // adding names to input arguments:
  auto arg_it = reduction_func_->arg_begin();
  auto dest_buffer_ptr = &*arg_it;
  dest_buffer_ptr->setName("dest_buffer_ptr");
  arg_it++;
  auto src_buffer_ptr = &*arg_it;
  src_buffer_ptr->setName("src_buffer_ptr");
  arg_it++;
  auto buffer_size = &*arg_it;
  buffer_size->setName("buffer_size");

  auto bb_entry = llvm::BasicBlock::Create(context_, ".entry", reduction_func_);
  auto bb_preheader =
      llvm::BasicBlock::Create(context_, ".loop.preheader", reduction_func_);
  auto bb_forbody = llvm::BasicBlock::Create(context_, ".forbody", reduction_func_);
  auto bb_exit = llvm::BasicBlock::Create(context_, ".exit", reduction_func_);
  llvm::IRBuilder<> ir_builder(bb_entry);

  // synchronize all threads within a threadblock:
  const auto sync_threadblock = getFunction("sync_threadblock");
  ir_builder.CreateCall(sync_threadblock, {});

  const auto func_thread_index = getFunction("get_thread_index");
  const auto thread_idx = ir_builder.CreateCall(func_thread_index, {}, "thread_index");
  const auto func_block_dim = getFunction("get_block_dim");
  const auto block_dim = ir_builder.CreateCall(func_block_dim, {}, "block_dim");
  // cast src/dest buffers into byte streams:
  auto src_byte_stream = ir_builder.CreatePointerCast(
      src_buffer_ptr, llvm::Type::getInt8PtrTy(context_, 0), "src_byte_stream");
  const auto dest_byte_stream = ir_builder.CreatePointerCast(
      dest_buffer_ptr, llvm::Type::getInt8PtrTy(context_, 0), "dest_byte_stream");
  // branching out of out of bound:
  const auto entry_count = ll_int(query_mem_desc_.getEntryCount(), context_);
  const auto is_thread_inbound =
      ir_builder.CreateICmpSLT(thread_idx, entry_count, "is_thread_inbound");
  ir_builder.CreateCondBr(is_thread_inbound, bb_preheader, bb_exit);

  ir_builder.SetInsertPoint(bb_preheader);
  ir_builder.CreateSExt(thread_idx, get_int_type(64, context_), "");
  ir_builder.CreateBr(bb_forbody);

  ir_builder.SetInsertPoint(bb_forbody);
  llvm::PHINode* pos = ir_builder.CreatePHI(get_int_type(64, context_), 2, "pos");
  llvm::Value* pos_inc = ir_builder.CreateAdd(pos, block_dim);
  pos->addIncoming(thread_idx, bb_preheader);
  pos->addIncoming(pos_inc, bb_forbody);

  // running the result set reduction JIT code to get reduce_one_entry_idx function
  auto fixup_query_mem_desc = ResultSet::fixupQueryMemoryDescriptor(query_mem_desc_);
  auto rs_reduction_jit = std::make_unique<GpuReductionHelperJIT>(
      fixup_query_mem_desc, targets_, init_agg_values_, executor_id_);
  auto reduction_code = rs_reduction_jit->codegen();
  CHECK(reduction_code.module);
  reduction_code.module->setDataLayout(
      "e-p:64:64:64-i1:8:8-i8:8:8-"
      "i16:16:16-i32:32:32-i64:64:64-"
      "f32:32:32-f64:64:64-v16:16:16-"
      "v32:32:32-v64:64:64-v128:128:128-n16:32:64");
  llvm::Linker linker(*module_);
  std::unique_ptr<llvm::Module> owner(reduction_code.module);
  bool link_error = linker.linkInModule(std::move(owner));
  CHECK(!link_error);

  // go through the reduction code and replace all agg. functions used in the logic
  // with their _shared counterparts, which are specifically used in GPUs
  auto reduce_one_entry_func = getFunction("reduce_one_entry");
  bool agg_func_found = true;
  while (agg_func_found) {
    agg_func_found = false;
    for (auto it = llvm::inst_begin(reduce_one_entry_func);
         it != llvm::inst_end(reduce_one_entry_func);
         it++) {
      if (!llvm::isa<llvm::CallInst>(*it)) {
        continue;
      }
      auto& func_call = llvm::cast<llvm::CallInst>(*it);
      auto const func_name = CodegenUtil::getCalledFunctionName(func_call);
      if (func_name) {
        std::string_view func_name_str = *func_name;
        if (func_name_str.substr(0, 4) == "agg_") {
          if (func_name_str.substr(func_name_str.length() - 7) == "_shared") {
            continue;
          }
          agg_func_found = true;
          std::vector<llvm::Value*> args;
          args.reserve(func_call.getNumOperands());
          for (size_t i = 0; i < func_call.getNumOperands() - 1; ++i) {
            args.push_back(func_call.getArgOperand(i));
          }
          auto gpu_agg_func = getFunction(std::string(func_name_str) + "_shared");
          llvm::ReplaceInstWithInst(&func_call,
                                    llvm::CallInst::Create(gpu_agg_func, args, ""));
          break;
        }
      }
    }
  }
  const auto reduce_one_entry_idx_func = getFunction("reduce_one_entry_idx");
  CHECK(reduce_one_entry_idx_func);

  // qmd_handles are only used with count distinct and baseline group by
  // serialized varlen buffer is only used with SAMPLE on varlen types, which we will
  // disable for current shared memory support.
  const auto null_ptr_ll =
      llvm::ConstantPointerNull::get(llvm::Type::getInt8PtrTy(context_, 0));
  ir_builder.CreateCall(reduce_one_entry_idx_func,
                        {dest_byte_stream,
                         src_byte_stream,
                         pos,
                         entry_count,
                         null_ptr_ll,
                         null_ptr_ll,
                         null_ptr_ll},
                        "");
  auto is_pos_inbound = ir_builder.CreateICmpSLT(pos_inc, entry_count, "is_pos_inbound");
  ir_builder.CreateCondBr(is_pos_inbound, bb_forbody, bb_exit);
  llvm::ReturnInst::Create(context_, bb_exit);
}

namespace {
// given a particular destination ptr to the beginning of an entry, this function creates
// proper cast for a specific slot index.
// it also assumes these pointers are within shared memory address space (3)
llvm::Value* codegen_smem_dest_slot_ptr(llvm::LLVMContext& context,
                                        const QueryMemoryDescriptor& query_mem_desc,
                                        llvm::IRBuilder<>& ir_builder,
                                        const size_t slot_idx,
                                        const TargetInfo& target_info,
                                        llvm::Value* dest_byte_stream,
                                        llvm::Value* byte_offset) {
  const auto sql_type = get_compact_type(target_info);
  const auto slot_bytes = query_mem_desc.getPaddedSlotWidthBytes(slot_idx);
  auto ptr_type = [&context](const size_t slot_bytes, const SQLTypeInfo& sql_type) {
    if (slot_bytes == sizeof(int32_t)) {
      return llvm::Type::getInt32PtrTy(context, /*address_space=*/3);
    } else {
      CHECK(slot_bytes == sizeof(int64_t));
      return llvm::Type::getInt64PtrTy(context, /*address_space=*/3);
    }
    UNREACHABLE() << "Invalid slot size encountered: " << std::to_string(slot_bytes);
    return llvm::Type::getInt32PtrTy(context, /*address_space=*/3);
  };

  const auto casted_dest_slot_address = ir_builder.CreatePointerCast(
      ir_builder.CreateGEP(
          dest_byte_stream->getType()->getScalarType()->getPointerElementType(),
          dest_byte_stream,
          byte_offset),
      ptr_type(slot_bytes, sql_type),
      "dest_slot_adr_" + std::to_string(slot_idx));
  return casted_dest_slot_address;
}
}  // namespace

/**
 * This function generates code to initialize the shared memory buffer, the way we
 * initialize the group by output buffer on the host. Similar to the reduction function,
 * it is assumed that there are at least as many threads as there are entries in the
 * buffer. Each entry is assigned to a single thread, and then all slots corresponding to
 * that entry are initialized with aggregate init values.
 */
void GpuSharedMemCodeBuilder::codegenInitialization() {
  CHECK(init_func_);
  // similar to the rest of the system, we used fixup QMD to be able to handle reductions
  // it should be removed in the future.
  auto fixup_query_mem_desc = ResultSet::fixupQueryMemoryDescriptor(query_mem_desc_);
  CHECK(!fixup_query_mem_desc.didOutputColumnar());

  // .entry defines constant values used throughout the loop
  auto bb_entry = llvm::BasicBlock::Create(context_, ".entry", init_func_);
  llvm::IRBuilder<> ir_builder(bb_entry);
  const auto func_thread_index = getFunction("get_thread_index");
  const auto thread_idx = ir_builder.CreateCall(func_thread_index, {}, "thread_index");
  const auto func_block_dim = getFunction("get_block_dim");
  const auto block_dim = ir_builder.CreateCall(func_block_dim, {}, "block_dim");

  // .loop.preheader increases each thread's target row index, i.e., pos, by using block
  // dimension i.e., a target row id of a thread at i-th iteration (i > 1) = thread_idx *
  // (i * block_dim)
  auto bb_preheader = llvm::BasicBlock::Create(context_, ".loop.preheader", init_func_);
  // in .forbody, each thread initializes its corresponding shared (query output) buffer
  // address
  auto bb_forbody = llvm::BasicBlock::Create(context_, ".forbody", init_func_);
  // finalize the logic
  auto bb_exit = llvm::BasicBlock::Create(context_, ".exit", init_func_);

  const auto row_size_bytes = ll_int(fixup_query_mem_desc.getRowSize(), context_);
  const auto entry_count = ll_int(fixup_query_mem_desc.getEntryCount(), context_);

  // declare dynamic shared memory:
  const auto declare_smem_func = getFunction("declare_dynamic_shared_memory");
  const auto shared_mem_buffer =
      ir_builder.CreateCall(declare_smem_func, {}, "shared_mem_buffer");
  const auto dest_byte_stream = ir_builder.CreatePointerCast(
      shared_mem_buffer, llvm::Type::getInt8PtrTy(context_), "dest_byte_stream");

  // check whether the current thread is valid w.r.t the query's entry count
  const auto is_thread_inbound =
      ir_builder.CreateICmpSLT(thread_idx, entry_count, "is_thread_inbound");
  ir_builder.CreateCondBr(is_thread_inbound, bb_preheader, bb_exit);

  ir_builder.SetInsertPoint(bb_preheader);
  ir_builder.CreateSExt(thread_idx, get_int_type(64, context_), "");
  ir_builder.CreateBr(bb_forbody);

  ir_builder.SetInsertPoint(bb_forbody);
  llvm::PHINode* pos = ir_builder.CreatePHI(get_int_type(64, context_), 2, "pos");
  llvm::Value* pos_inc = ir_builder.CreateAdd(pos, block_dim);
  // at the first loop, `pos` is defined by the original thread_idx
  pos->addIncoming(thread_idx, bb_preheader);
  // but starting from the second loop, `pos` is updated by considering `block_dim`
  pos->addIncoming(pos_inc, bb_forbody);
  // compute byte offset of the thread at the current iteration
  auto byte_offset_ll = ir_builder.CreateMul(row_size_bytes, pos, "byte_offset");

  if (!fixup_query_mem_desc.hasKeylessHash()) {
    const auto key_count = fixup_query_mem_desc.getGroupbyColCount();
    const auto key_width = fixup_query_mem_desc.getEffectiveKeyWidth();
    auto key_byte_offset_ll = byte_offset_ll;
    for (size_t key_idx = 0; key_idx < key_count; ++key_idx) {
      auto key_address = ir_builder.CreateGEP(
          dest_byte_stream->getType()->getScalarType()->getPointerElementType(),
          dest_byte_stream,
          key_byte_offset_ll);
      if (key_width == sizeof(int32_t)) {
        auto key_ptr = ir_builder.CreatePointerCast(
            key_address, llvm::Type::getInt32PtrTy(context_, 3));
        ir_builder.CreateStore(ll_int(static_cast<int32_t>(EMPTY_KEY_32), context_),
                               key_ptr);
      } else {
        CHECK_EQ(key_width, sizeof(int64_t));
        auto key_ptr = ir_builder.CreatePointerCast(
            key_address, llvm::Type::getInt64PtrTy(context_, 3));
        ir_builder.CreateStore(ll_int(static_cast<int64_t>(EMPTY_KEY_64), context_),
                               key_ptr);
      }
      key_byte_offset_ll = ir_builder.CreateAdd(
          key_byte_offset_ll, ll_int(static_cast<size_t>(key_width), context_));
    }
    byte_offset_ll = ir_builder.CreateAdd(
        byte_offset_ll, ll_int(fixup_query_mem_desc.getColOffInBytes(0), context_));
  }

  // each thread will be responsible for one
  const auto& col_slot_context = fixup_query_mem_desc.getColSlotContext();
  size_t init_agg_idx = 0;
  for (size_t target_logical_idx = 0; target_logical_idx < targets_.size();
       ++target_logical_idx) {
    const auto& target_info = targets_[target_logical_idx];
    const auto& slots_for_target = col_slot_context.getSlotsForCol(target_logical_idx);
    for (size_t slot_idx = slots_for_target.front(); slot_idx <= slots_for_target.back();
         slot_idx++) {
      const auto slot_size = fixup_query_mem_desc.getPaddedSlotWidthBytes(slot_idx);
      if (slot_size == 0) {
        continue;
      }
      auto casted_dest_slot_address = codegen_smem_dest_slot_ptr(context_,
                                                                 fixup_query_mem_desc,
                                                                 ir_builder,
                                                                 slot_idx,
                                                                 target_info,
                                                                 dest_byte_stream,
                                                                 byte_offset_ll);
      llvm::Value* init_value_ll = nullptr;
      CHECK_LT(init_agg_idx, init_agg_values_.size());
      if (slot_size == sizeof(int32_t)) {
        init_value_ll =
            ll_int(static_cast<int32_t>(init_agg_values_[init_agg_idx++]), context_);
      } else if (slot_size == sizeof(int64_t)) {
        init_value_ll =
            ll_int(static_cast<int64_t>(init_agg_values_[init_agg_idx++]), context_);
      } else {
        UNREACHABLE() << "Invalid slot size encountered.";
      }
      CHECK(init_value_ll);
      ir_builder.CreateStore(init_value_ll, casted_dest_slot_address);

      byte_offset_ll = ir_builder.CreateAdd(
          byte_offset_ll, ll_int(static_cast<size_t>(slot_size), context_));
    }
  }

  // check whether we are at the valid status w.r.t `pos` and `entry_coun`
  auto is_pos_inbound = ir_builder.CreateICmpSLT(pos_inc, entry_count, "is_pos_inbound");
  // continue the loop is we are at valid status, otherwise exit the loop
  ir_builder.CreateCondBr(is_pos_inbound, bb_forbody, bb_exit);

  ir_builder.SetInsertPoint(bb_exit);
  // synchronize all threads within a threadblock:
  const auto sync_threadblock = getFunction("sync_threadblock");
  ir_builder.CreateCall(sync_threadblock, {});
  ir_builder.CreateRet(shared_mem_buffer);
}

llvm::Function* GpuSharedMemCodeBuilder::createReductionFunction() const {
  std::vector<llvm::Type*> input_arguments;
  input_arguments.push_back(llvm::Type::getInt64PtrTy(context_));
  input_arguments.push_back(llvm::Type::getInt64PtrTy(context_));
  input_arguments.push_back(llvm::Type::getInt32Ty(context_));

  llvm::FunctionType* ft =
      llvm::FunctionType::get(llvm::Type::getVoidTy(context_), input_arguments, false);
  const auto reduction_function = llvm::Function::Create(
      ft, llvm::Function::ExternalLinkage, "reduce_from_smem_to_gmem", module_);
  return reduction_function;
}

llvm::Function* GpuSharedMemCodeBuilder::createInitFunction() const {
  std::vector<llvm::Type*> input_arguments;
  input_arguments.push_back(
      llvm::Type::getInt64PtrTy(context_));                     // a pointer to the buffer
  input_arguments.push_back(llvm::Type::getInt32Ty(context_));  // buffer size in bytes

  llvm::FunctionType* ft = llvm::FunctionType::get(
      llvm::Type::getInt64PtrTy(context_), input_arguments, false);
  const auto init_function = llvm::Function::Create(
      ft, llvm::Function::ExternalLinkage, "init_smem_func", module_);
  return init_function;
}

llvm::Function* GpuSharedMemCodeBuilder::getFunction(const std::string& func_name) const {
  const auto function = module_->getFunction(func_name);
  CHECK(function) << func_name << " is not found in the module.";
  return function;
}

namespace {
/**
 * searches through the main function for the first appearance of called function
 * "target_func_name", and if found it replaces it with replace_func while keeping the
 * same arguments
 */
void replace_called_function_with(llvm::Function* main_func,
                                  const std::string& target_func_name,
                                  llvm::Function* replace_func) {
  for (auto it = llvm::inst_begin(main_func), e = llvm::inst_end(main_func); it != e;
       ++it) {
    if (!llvm::isa<llvm::CallInst>(*it)) {
      continue;
    }
    auto& instruction = llvm::cast<llvm::CallInst>(*it);
    auto const inst_func_name = CodegenUtil::getCalledFunctionName(instruction);
    if (inst_func_name && *inst_func_name == target_func_name) {
      std::vector<llvm::Value*> args;
      for (size_t i = 0; i < instruction.getNumOperands() - 1; ++i) {
        args.push_back(instruction.getArgOperand(i));
      }
      llvm::ReplaceInstWithInst(&instruction,
                                llvm::CallInst::Create(replace_func, args, ""));
      return;
    }
  }
  UNREACHABLE() << "Target function " << target_func_name << " was not found in "
                << replace_func->getName().str();
}

}  // namespace

void GpuSharedMemCodeBuilder::injectFunctionsInto(llvm::Function* query_func) {
  CHECK(reduction_func_);
  CHECK(init_func_);
  replace_called_function_with(query_func, "init_shared_mem", init_func_);
  replace_called_function_with(query_func, "write_back_nop", reduction_func_);
}

std::string GpuSharedMemCodeBuilder::reductionCalleeCacheKey() const {
  // Printing the wrapper includes call names, not the generated callee bodies.
  std::string ir;
  llvm::raw_string_ostream out(ir);
  for (const auto* name :
       {"reduce_one_entry_idx", "reduce_one_entry", "is_empty_entry"}) {
    out << *getFunction(name);
  }
  out.flush();
  return ir;
}

std::string GpuSharedMemCodeBuilder::toString() const {
  CHECK(reduction_func_);
  CHECK(init_func_);
  return serialize_llvm_object(init_func_) + serialize_llvm_object(reduction_func_);
}
