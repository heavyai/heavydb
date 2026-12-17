/*
 * SPDX-FileCopyrightText: Copyright (c) 2017-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "QueryEngine/Execute.h"

#if LLVM_VERSION_MAJOR < 14
static_assert(false, "LLVM Version >= 14 is required.");
#endif

#include <llvm/Analysis/ScopedNoAliasAA.h>
#include <llvm/Analysis/TypeBasedAliasAnalysis.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/ExecutionEngine/MCJIT.h>
#include <llvm/IR/Attributes.h>
#include <llvm/IR/GlobalValue.h>
#include <llvm/IR/InstIterator.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/LegacyPassManager.h>
#include <llvm/IR/Verifier.h>
#include <llvm/IRReader/IRReader.h>
#include <llvm/MC/TargetRegistry.h>
#include <llvm/Support/Casting.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/FormattedStream.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/TargetSelect.h>
#if LLVM_VERSION_MAJOR >= 16
#include <llvm/Support/Threading.h>
#endif
#include <llvm/Support/raw_os_ostream.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Transforms/IPO.h>
#include <llvm/Transforms/IPO/AlwaysInliner.h>
#include <llvm/Transforms/IPO/InferFunctionAttrs.h>
#include <llvm/Transforms/IPO/PassManagerBuilder.h>
#include <llvm/Transforms/InstCombine/InstCombine.h>
#include <llvm/Transforms/Instrumentation.h>
#include <llvm/Transforms/Scalar.h>
#include <llvm/Transforms/Scalar/GVN.h>
#include <llvm/Transforms/Scalar/InstSimplifyPass.h>
#include <llvm/Transforms/Utils.h>
#include <llvm/Transforms/Utils/BasicBlockUtils.h>
#include <llvm/Transforms/Utils/Cloning.h>

#if LLVM_VERSION_MAJOR >= 17
#include <llvm/TargetParser/Host.h>
#else
#include <llvm/Support/Host.h>
#endif

#include <boost/filesystem.hpp>
#include <boost/filesystem/operations.hpp>
#include <boost/system/errc.hpp>
#include <boost/system/error_code.hpp>

#include <openssl/evp.h>

#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <charconv>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <mutex>
#include <optional>
#include <string_view>
#include <thread>

#include "CudaMgr/CudaMgr.h"
#include "Geospatial/GeosVersion.h"
#include "QueryEngine/CachedCubinLoad.h"
#include "QueryEngine/CodeGenerator.h"
#include "QueryEngine/CodegenHelper.h"
#include "QueryEngine/DotProductReturnTypes.h"
#include "QueryEngine/ExtensionFunctionsWhitelist.h"
#include "QueryEngine/GpuSharedMemoryUtils.h"
#include "QueryEngine/LLVMFunctionAttributesUtil.h"
#include "QueryEngine/Optimization/AnnotateInternalFunctionsPass.h"
#include "QueryEngine/OutputBufferInitialization.h"
#include "QueryEngine/QueryEngine.h"
#include "QueryEngine/QueryIR.h"
#include "QueryEngine/QueryTemplateGenerator.h"
#include "QueryEngine/UsedColumnsVisitor.h"
#include "Shared/InlineNullValues.h"
#include "Shared/MathUtils.h"
#include "Shared/heavyai_path.h"
#include "Shared/scope.h"
#include "StreamingTopN.h"

using heavyai::ErrorCode;

float g_fraction_code_cache_to_evict = 0.2;
std::string g_gpu_cubin_cache_path;
#ifdef HAVE_CUDA
namespace gpu_cubin_cache {
namespace {
std::atomic<std::uint64_t> executable_hits{0};
}
std::uint64_t executable_hit_count() {
  return executable_hits.load(std::memory_order_relaxed);
}
}  // namespace gpu_cubin_cache
#endif
size_t g_gpu_cubin_cache_max_size_in_bytes = size_t{1} << 30;
extern bool g_enable_gpu_aggregate_payload_host_mapping;
extern bool g_enable_gpu_selected_dense_aggregate_payload_fetch;
extern bool g_enable_result_reduction_pipeline;

#ifdef ENABLE_GEOS

#include <llvm/Support/DynamicLibrary.h>

#include "QueryEngine/WKB.h"

// from Geospatial/GeosValidation.cpp
extern std::unique_ptr<std::string> g_libgeos_so_filename;

static llvm::sys::DynamicLibrary geos_dynamic_library;
static std::mutex geos_init_mutex;
static bool geos_failed_to_load_previously = false;

namespace {

void load_geos_dynamic_library() {
  std::lock_guard<std::mutex> guard(geos_init_mutex);

  if (geos_failed_to_load_previously) {
    std::string exception_message(
        "Failed to load GEOS library previously. See earlier error messages.");
    LOG(ERROR) << exception_message;
    throw std::runtime_error(exception_message);
  }

  if (!geos_dynamic_library.isValid()) {
    // validate filename
    if (!g_libgeos_so_filename || g_libgeos_so_filename->empty()) {
      LOG(WARNING) << "Misconfigured GEOS library file name, trying 'libgeos_c.so'";
      g_libgeos_so_filename.reset(new std::string("libgeos_c.so"));
    }
    auto filename = *g_libgeos_so_filename;

    auto log_ld_library_path = []() {
      auto const* llp = getenv("LD_LIBRARY_PATH");
      if (llp) {
        LOG(ERROR) << "  LD_LIBRARY_PATH is set to '" << llp << "'";
      } else {
        LOG(ERROR) << "  LD_LIBRARY_PATH is unset";
      }
    };

    // get handle to GEOS DSO
    std::string error_message;
    geos_dynamic_library =
        llvm::sys::DynamicLibrary::getPermanentLibrary(filename.c_str(), &error_message);
    if (!geos_dynamic_library.isValid()) {
      std::string exception_message(
          "Failed to load GEOS library. To use ST functions that require GEOS, ensure "
          "that the GEOS library files are separately installed and that their location "
          "is set in $LD_LIBRARY_PATH in the server environment.");
      LOG(ERROR) << exception_message;
      LOG(ERROR) << "  " << error_message;
      log_ld_library_path();
      throw std::runtime_error(exception_message);
    }

    // validate GEOS version
    // any failure here permanently disables GEOS-backed ST functions
    // @TODO(se) move version validation to startup
    using PFN_GEOSversion = const char* (*)();
    PFN_GEOSversion pfn_GEOSversion =
        (PFN_GEOSversion)geos_dynamic_library.SearchForAddressOfSymbol("GEOSversion");
    if (!pfn_GEOSversion) {
      // report
      std::string exception_message =
          "Loaded GEOS library but failed to determine version. Version " +
          Geospatial::geos_version_required() + " or higher is required.";
      LOG(ERROR) << exception_message;
      log_ld_library_path();
      // don't try again
      geos_failed_to_load_previously = true;
      throw std::runtime_error(exception_message);
    }
    std::string geos_version = pfn_GEOSversion();
    if (!Geospatial::geos_validate_version(geos_version)) {
      // report
      std::string exception_message =
          "Invalid GEOS library version found (" + geos_version + "). Version " +
          Geospatial::geos_version_required() + " or higher is required.";
      LOG(ERROR) << exception_message;
      log_ld_library_path();
      // don't try again
      geos_failed_to_load_previously = true;
      throw std::runtime_error(exception_message);
    }
    LOG(INFO) << "Loaded GEOS library v" << geos_version
              << ". GEOS-backed ST functions enabled.";
  }
}

}  // namespace
#endif

namespace {

void throw_parseIR_error(const llvm::SMDiagnostic& parse_error,
                         std::string src = "",
                         const bool is_gpu = false) {
  std::string excname = (is_gpu ? "NVVM IR ParseError: " : "LLVM IR ParseError: ");
  llvm::raw_string_ostream ss(excname);
  parse_error.print(src.c_str(), ss, false, false);
  throw ParseIRError(ss.str());
}

/* SHOW_DEFINED(<llvm::Module instance>) prints the function names
   that are defined in the given LLVM Module instance.

   SHOW_FUNCTIONS(<llvm::Module instance>) prints the function names
   of all used functions in the given LLVM Module
   instance. Declarations are marked with `[decl]` as a name suffix.

   Useful for debugging.
*/

#define SHOW_DEFINED(MODULE)                                         \
  {                                                                  \
    std::cout << __func__ << "#" << __LINE__ << ": " #MODULE << " "; \
    ::show_defined(MODULE);                                          \
  }

#define SHOW_FUNCTIONS(MODULE)                                       \
  {                                                                  \
    std::cout << __func__ << "#" << __LINE__ << ": " #MODULE << " "; \
    ::show_functions(MODULE);                                        \
  }

template <typename T = void>
void show_defined(llvm::Module& llvm_module) {
  std::cout << "defines: ";
  for (auto& f : llvm_module.getFunctionList()) {
    if (!f.isDeclaration()) {
      std::cout << f.getName().str() << ", ";
    }
  }
  std::cout << std::endl;
}

template <typename T = void>
void show_defined(llvm::Module* llvm_module) {
  if (llvm_module == nullptr) {
    std::cout << "is null" << std::endl;
  } else {
    show_defined(*llvm_module);
  }
}

template <typename T = void>
void show_defined(std::unique_ptr<llvm::Module>& llvm_module) {
  show_defined(llvm_module.get());
}

/*
  scan_function_calls(module, defined, undefined, ignored) computes
  defined and undefined sets of function names:

  - defined functions are those that are defined in the given module

  - undefined functions are those that are called by defined functions
    but that are not defined in the given module

  - ignored functions are functions that may be undefined but will not
    be listed in the set of undefined functions.

   Useful for debugging.
*/
template <typename T = void>
void scan_function_calls(llvm::Function& F,
                         std::unordered_set<std::string>& defined,
                         std::unordered_set<std::string>& undefined,
                         const std::unordered_set<std::string>& ignored) {
  for (llvm::inst_iterator I = llvm::inst_begin(F), E = llvm::inst_end(F); I != E; ++I) {
    if (auto* CI = llvm::dyn_cast<llvm::CallInst>(&*I)) {
      auto* F2 = CI->getCalledFunction();
      if (F2 != nullptr) {
        auto F2name = F2->getName().str();
        if (F2->isDeclaration()) {
          if (F2name.rfind("__", 0) !=
                  0  // assume symbols with double underscore are defined
              && F2name.rfind("llvm.", 0) !=
                     0  // TODO: this may give false positive for NVVM intrinsics
              && ignored.find(F2name) == ignored.end()  // not in ignored list
          ) {
            undefined.emplace(F2name);
          }
        } else {
          if (defined.find(F2name) == defined.end()) {
            defined.emplace(F2name);
            scan_function_calls<T>(*F2, defined, undefined, ignored);
          }
        }
      }
    }
  }
}

template <typename T = void>
void scan_function_calls(llvm::Module& llvm_module,
                         std::unordered_set<std::string>& defined,
                         std::unordered_set<std::string>& undefined,
                         const std::unordered_set<std::string>& ignored) {
  for (auto& F : llvm_module) {
    if (!F.isDeclaration()) {
      scan_function_calls(F, defined, undefined, ignored);
    }
  }
}

template <typename T = void>
std::tuple<std::unordered_set<std::string>, std::unordered_set<std::string>>
scan_function_calls(llvm::Module& llvm_module,
                    const std::unordered_set<std::string>& ignored = {}) {
  std::unordered_set<std::string> defined, undefined;
  scan_function_calls(llvm_module, defined, undefined, ignored);
  return std::make_tuple(defined, undefined);
}

#if defined(HAVE_CUDA) || !defined(WITH_JIT_DEBUG)
void eliminate_dead_self_recursive_funcs(
    llvm::Module& M,
    const std::unordered_set<llvm::Function*>& live_funcs) {
  std::vector<llvm::Function*> dead_funcs;
  for (auto& F : M) {
    bool bAlive = false;
    if (live_funcs.count(&F)) {
      continue;
    }
    for (auto U : F.users()) {
      auto* C = llvm::dyn_cast<const llvm::CallInst>(U);
      if (!C || C->getParent()->getParent() != &F) {
        bAlive = true;
        break;
      }
    }
    if (!bAlive) {
      dead_funcs.push_back(&F);
    }
  }
  for (auto pFn : dead_funcs) {
    pFn->eraseFromParent();
  }
}

#ifdef HAVE_CUDA

// check if linking with libdevice is required
// libdevice functions have a __nv_* prefix
bool check_module_requires_libdevice(llvm::Module* llvm_module) {
  auto timer = DEBUG_TIMER(__func__);
  for (llvm::Function& F : *llvm_module) {
    if (F.hasName() && F.getName().startswith("__nv_")) {
      LOG(INFO) << "Module requires linking with libdevice: " << std::string(F.getName());
      return true;
    }
  }
  LOG(DEBUG1) << "module does not require linking against libdevice";
  return false;
}

// Adds the missing intrinsics declarations to the given module
void add_intrinsics_to_module(llvm::Module* llvm_module) {
  for (llvm::Function& F : *llvm_module) {
    for (llvm::Instruction& I : instructions(F)) {
      if (llvm::IntrinsicInst* ii = llvm::dyn_cast<llvm::IntrinsicInst>(&I)) {
        if (llvm::Intrinsic::isOverloaded(ii->getIntrinsicID())) {
          llvm::Type* Tys[] = {ii->getFunctionType()->getReturnType()};
          llvm::Function& decl_fn =
              *llvm::Intrinsic::getDeclaration(llvm_module, ii->getIntrinsicID(), Tys);
          ii->setCalledFunction(&decl_fn);
        } else {
          // inserts the declaration into the module if not present
          llvm::Intrinsic::getDeclaration(llvm_module, ii->getIntrinsicID());
        }
      }
    }
  }
}

#endif

void optimize_ir(llvm::Function* query_func,
                 llvm::Module* llvm_module,
                 llvm::legacy::PassManager& pass_manager,
                 const std::unordered_set<llvm::Function*>& live_funcs,
                 const bool is_gpu_smem_used,
                 const CompilationOptions& co) {
  auto timer = DEBUG_TIMER(__func__);
  // the always inliner legacy pass must always run first
  pass_manager.add(llvm::createVerifierPass());
  pass_manager.add(llvm::createAlwaysInlinerLegacyPass());

  pass_manager.add(new AnnotateInternalFunctionsPass());

  pass_manager.add(llvm::createSROAPass());
  // mem ssa drops unused load and store instructions, e.g. passing variables directly
  // where possible
  pass_manager.add(
      llvm::createEarlyCSEPass(/*enable_mem_ssa=*/true));  // Catch trivial redundancies

  if (!is_gpu_smem_used) {
    // thread jumps can change the execution order around SMEM sections guarded by
    // `__syncthreads()`, which results in race conditions. For now, disable jump
    // threading for shared memory queries. In the future, consider handling shared
    // memory aggregations with a separate kernel launch
    pass_manager.add(llvm::createJumpThreadingPass());  // Thread jumps.
  }
  pass_manager.add(llvm::createCFGSimplificationPass());

  // remove load/stores in PHIs if instructions can be accessed directly post thread jumps
  pass_manager.add(llvm::createNewGVNPass());

  pass_manager.add(llvm::createDeadStoreEliminationPass());
  pass_manager.add(llvm::createLICMPass());

  pass_manager.add(llvm::createInstructionCombiningPass());

  // module passes
  pass_manager.add(llvm::createPromoteMemoryToRegisterPass());
  pass_manager.add(llvm::createGlobalOptimizerPass());

  pass_manager.add(llvm::createCFGSimplificationPass());  // cleanup after everything

  pass_manager.run(*llvm_module);

  eliminate_dead_self_recursive_funcs(*llvm_module, live_funcs);
}
#endif

}  // namespace

ExecutionEngineWrapper::ExecutionEngineWrapper() {}

ExecutionEngineWrapper::ExecutionEngineWrapper(llvm::ExecutionEngine* execution_engine)
    : execution_engine_(execution_engine) {}

ExecutionEngineWrapper::ExecutionEngineWrapper(llvm::ExecutionEngine* execution_engine,
                                               const CompilationOptions& co)
    : execution_engine_(execution_engine) {
  if (execution_engine_) {
    if (co.register_intel_jit_listener) {
#ifdef ENABLE_INTEL_JIT_LISTENER
      intel_jit_listener_.reset(llvm::JITEventListener::createIntelJITEventListener());
      CHECK(intel_jit_listener_);
      execution_engine_->RegisterJITEventListener(intel_jit_listener_.get());
      LOG(INFO) << "Registered IntelJITEventListener";
#else
      LOG(WARNING) << "This build is not Intel JIT Listener enabled. Ignoring Intel JIT "
                      "listener configuration parameter.";
#endif  // ENABLE_INTEL_JIT_LISTENER
    }
  }
}

ExecutionEngineWrapper& ExecutionEngineWrapper::operator=(
    llvm::ExecutionEngine* execution_engine) {
  execution_engine_.reset(execution_engine);
  intel_jit_listener_ = nullptr;
  return *this;
}

void verify_function_ir(const llvm::Function* func) {
  std::stringstream err_ss;
  llvm::raw_os_ostream err_os(err_ss);
  err_os << "\n-----\n";
  if (llvm::verifyFunction(*func, &err_os)) {
    err_os << "\n-----\n";
    func->print(err_os, nullptr);
    err_os << "\n-----\n";
    LOG(FATAL) << err_ss.str();
  }
}

namespace {

std::string assemblyForCPU(ExecutionEngineWrapper& execution_engine,
                           llvm::Module* llvm_module) {
  llvm::legacy::PassManager pass_manager;
  auto cpu_target_machine = execution_engine->getTargetMachine();
  CHECK(cpu_target_machine);
  llvm::SmallString<256> code_str;
  llvm::raw_svector_ostream os(code_str);
  cpu_target_machine->addPassesToEmitFile(
      pass_manager, os, nullptr, llvm::CGFT_AssemblyFile);
  pass_manager.run(*llvm_module);
  return "Assembly for the CPU:\n" + std::string(code_str.str()) + "\nEnd of assembly";
}

ExecutionEngineWrapper create_execution_engine(llvm::Module* llvm_module,
                                               llvm::EngineBuilder& eb,
                                               const CompilationOptions& co) {
  auto timer = DEBUG_TIMER(__func__);
  ExecutionEngineWrapper execution_engine(eb.create(), co);
  CHECK(execution_engine.get());
  // Force the module data layout to match the layout for the selected target
  llvm_module->setDataLayout(execution_engine->getDataLayout());

  LOG(ASM) << assemblyForCPU(execution_engine, llvm_module);

  execution_engine->finalizeObject();
  return execution_engine;
}

}  // namespace

std::mutex CodeGenerator::initialize_cpu_backend_mutex_;

ExecutionEngineWrapper CodeGenerator::generateNativeCPUCode(
    llvm::Function* func,
    const std::unordered_set<llvm::Function*>& live_funcs,
    const CompilationOptions& co) {
  auto timer = DEBUG_TIMER(__func__);
  llvm::Module* llvm_module = func->getParent();
  CHECK(llvm_module);
  // run optimizations
#ifndef WITH_JIT_DEBUG
  llvm::legacy::PassManager pass_manager;
  optimize_ir(
      func, llvm_module, pass_manager, live_funcs, /*is_gpu_smem_used=*/false, co);
#endif  // WITH_JIT_DEBUG

  // The following lock avoids a data race in two places:
  // 1) in initializaiton of the CPU backend targets
  // 1) in llvm::sys::DynamicLibrary::getPermanentLibrary and
  // GDBJITRegistrationListener::notifyObjectLoaded while creating a
  // new ExecutionEngine instance in the child call create_execution_engine.

  // Todo: Initialize backend CPU (and perhaps GPU?) targets at startup
  // instead of for every compilation, and see if we can reduce
  // the scope of the below lock

  std::lock_guard<std::mutex> lock(initialize_cpu_backend_mutex_);
  auto init_err = llvm::InitializeNativeTarget();
  CHECK(!init_err);

  llvm::InitializeAllTargetMCs();
  llvm::InitializeNativeTargetAsmPrinter();
  llvm::InitializeNativeTargetAsmParser();

  std::string err_str;
  std::unique_ptr<llvm::Module> owner(llvm_module);
  CHECK(owner);
  llvm::EngineBuilder eb(std::move(owner));
  eb.setErrorStr(&err_str);
  eb.setEngineKind(llvm::EngineKind::JIT);
  llvm::TargetOptions to;
  to.EnableFastISel = true;
  eb.setTargetOptions(to);
  if (co.opt_level == ExecutorOptLevel::ReductionJIT) {
    eb.setOptLevel(llvm::CodeGenOpt::None);
  }

  return create_execution_engine(llvm_module, eb, co);
}

std::shared_ptr<CompilationContext> Executor::optimizeAndCodegenCPU(
    llvm::Function* query_func,
    llvm::Function* multifrag_query_func,
    const std::unordered_set<llvm::Function*>& live_funcs,
    const CompilationOptions& co) {
  CodeCacheKey key{serialize_llvm_object(query_func),
                   serialize_llvm_object(cgen_state_->row_func_)};

  llvm::Module* M = query_func->getParent();
  auto* flag = llvm::mdconst::extract_or_null<llvm::ConstantInt>(
      M->getModuleFlag("manage_memory_buffer"));
  if (flag and flag->getZExtValue() == 1 and M->getFunction("allocate_varlen_buffer") and
      M->getFunction("register_buffer_with_executor_rsm")) {
    LOG(INFO) << "including executor addr to cache key\n";
    key.push_back(std::to_string(reinterpret_cast<int64_t>(this)));
  }
  if (cgen_state_->filter_func_) {
    key.push_back(serialize_llvm_object(cgen_state_->filter_func_));
  }
  for (const auto helper : cgen_state_->helper_functions_) {
    key.push_back(serialize_llvm_object(helper));
  }
  auto cached_code = QueryEngine::getInstance()->cpu_code_accessor->get_value(key);
  if (cached_code) {
    return cached_code;
  }

  auto llvm_module = multifrag_query_func->getParent();

  if (cgen_state_->needs_geos_) {
#ifdef ENABLE_GEOS
    load_geos_dynamic_library();

    // Read geos runtime module and bind GEOS API function references to GEOS library
    auto rt_geos_module_copy = llvm::CloneModule(
        *get_geos_module(), cgen_state_->vmap_, [](const llvm::GlobalValue* gv) {
          auto func = llvm::dyn_cast<llvm::Function>(gv);
          if (!func) {
            return true;
          }
          switch (func->getLinkage()) {
            case llvm::GlobalValue::LinkageTypes::InternalLinkage:
            case llvm::GlobalValue::LinkageTypes::PrivateLinkage:
            case llvm::GlobalValue::LinkageTypes::ExternalLinkage:
            case llvm::GlobalValue::LinkageTypes::LinkOnceODRLinkage:
              return true;
            default:
              return false;
          }
        });
    CodeGenerator::link_udf_module(rt_geos_module_copy,
                                   *llvm_module,
                                   cgen_state_.get(),
                                   llvm::Linker::Flags::LinkOnlyNeeded);
#else
    throw std::runtime_error("GEOS is disabled in this build");
#endif
  }

  // link H3 module
  CodeGenerator::link_udf_module(get_h3_module(),
                                 *llvm_module,
                                 cgen_state_.get(),
                                 llvm::Linker::Flags::LinkOnlyNeeded);

  auto execution_engine =
      CodeGenerator::generateNativeCPUCode(query_func, live_funcs, co);

#ifdef ENABLE_GEOS
  if (cgen_state_->needs_geos_) {
    // Ensure ExecutionEngine knows about the toWkb and fromWkb functions, required for
    // run-time linking of code in GeosRuntime.cpp/bc. Only one of the functions needs
    // to be added here in order for both of them to be found and linked. It is still
    // unclear why those functions do not get automatically linked without this, and
    // why that failure to link is also not reported. Also requires #include "WKB.h".
    execution_engine->addGlobalMapping("toWkb", reinterpret_cast<uint64_t>(&toWkb));
  }
#endif

  auto cpu_compilation_context =
      std::make_shared<CpuCompilationContext>(std::move(execution_engine));
  cpu_compilation_context->setFunctionPointer(multifrag_query_func);
  QueryEngine::getInstance()->cpu_code_accessor->put(key, cpu_compilation_context);
  return std::dynamic_pointer_cast<CompilationContext>(cpu_compilation_context);
}

void CodeGenerator::link_udf_module(const std::unique_ptr<llvm::Module>& udf_module,
                                    llvm::Module& llvm_module,
                                    CgenState* cgen_state,
                                    llvm::Linker::Flags flags) {
  auto timer = DEBUG_TIMER(__func__);
  // throw a runtime error if the target module contains functions
  // with the same name as in module of UDF functions.
  for (auto& f : *udf_module) {
    auto func = llvm_module.getFunction(f.getName());
    if (!(func == nullptr) && !f.isDeclaration() && flags == llvm::Linker::Flags::None) {
      LOG(ERROR) << "  Attempt to overwrite " << f.getName().str() << " in "
                 << llvm_module.getModuleIdentifier() << " from `"
                 << udf_module->getModuleIdentifier() << "`" << std::endl;
      throw std::runtime_error(
          "link_udf_module: *** attempt to overwrite a runtime function with a UDF "
          "function ***");
    } else {
      VLOG(1) << "  Adding " << f.getName().str() << " to "
              << llvm_module.getModuleIdentifier() << " from `"
              << udf_module->getModuleIdentifier() << "`" << std::endl;
    }
  }

  auto udf_module_copy = llvm::CloneModule(*udf_module, cgen_state->vmap_);

  udf_module_copy->setDataLayout(llvm_module.getDataLayout());
  udf_module_copy->setTargetTriple(llvm_module.getTargetTriple());

  // Initialize linker with module for RuntimeFunctions.bc
  llvm::Linker ld(llvm_module);
  bool link_error = false;

  link_error = ld.linkInModule(std::move(udf_module_copy), flags);

  if (link_error) {
    throw std::runtime_error("link_udf_module: *** error linking module ***");
  }
}

namespace {

std::string cpp_to_llvm_name(const std::string& s) {
  if (s == "int8_t") {
    return "i8";
  }
  if (s == "int16_t") {
    return "i16";
  }
  if (s == "int32_t") {
    return "i32";
  }
  if (s == "int64_t") {
    return "i64";
  }
  CHECK(s == "float" || s == "double");
  return s;
}

std::string gen_array_any_all_sigs() {
  std::string result;
  for (const std::string any_or_all : {"any", "all"}) {
    for (const std::string elem_type :
         {"int8_t", "int16_t", "int32_t", "int64_t", "float", "double"}) {
      for (const std::string needle_type :
           {"int8_t", "int16_t", "int32_t", "int64_t", "float", "double"}) {
        for (const std::string op_name : {"eq", "ne", "lt", "le", "gt", "ge"}) {
          result += ("declare i1 @array_" + any_or_all + "_" + op_name + "_" + elem_type +
                     "_" + needle_type + "(i8*, i64, " + cpp_to_llvm_name(needle_type) +
                     ", " + cpp_to_llvm_name(elem_type) + ");\n");
        }
      }
    }
  }
  return result;
}

struct DotProductType {
  char const* long_name;
  char const* short_name;
  SQLTypes sql_type;
};

struct MatchesSQLType {
  SQLTypes const sql_type;
  bool operator()(DotProductType const dpt) const { return sql_type == dpt.sql_type; }
};

// Generate 84=2*2*(6*(6+1)/2) @array_dot_product_* declarations.
std::string gen_array_dot_product_sigs() {
  // Does not include DECIMAL because it has been converted to one of these types.
  constexpr std::array<DotProductType, 6u> types{
      DotProductType{"_int8_t", "i8", kTINYINT},
      DotProductType{"_int16_t", "i16", kSMALLINT},
      DotProductType{"_int32_t", "i32", kINT},
      DotProductType{"_int64_t", "i64", kBIGINT},
      DotProductType{"_float", "float", kFLOAT},
      DotProductType{"_double", "double", kDOUBLE}};
  static_assert(types.size() + /*decimal*/ 1u == heavyai::dot_product::types.size());
  constexpr char const* structs[2]{"_Chunk", "_Literal"};
  std::ostringstream oss;
  for (unsigned i = 0; i < types.size(); ++i) {
    for (unsigned j = 0; j <= i; ++j) {
      SQLTypes ret_type =
          heavyai::dot_product::ret_types[heavyai::dot_product::types.size() * i + j];
      auto ritr = std::find_if(types.rbegin(), types.rend(), MatchesSQLType{ret_type});
      assert(ritr != types.rend());
      for (unsigned m = 0; m < 2; ++m) {
        for (unsigned n = 0; n < 2; ++n) {
          oss << "declare " << ritr->short_name << " @array_dot_product" << structs[m]
              << types[i].long_name << structs[n] << types[j].long_name
              << "(i8*, i64, i32, i8*, i64, i32, " << ritr->short_name << ");\n";
        }
      }
    }
  }
  return oss.str();
}

std::string gen_translate_null_key_sigs() {
  std::string result;
  for (const std::string key_type : {"int8_t", "int16_t", "int32_t", "int64_t"}) {
    const auto key_llvm_type = cpp_to_llvm_name(key_type);
    result += "declare i64 @translate_null_key_" + key_type + "(" + key_llvm_type + ", " +
              key_llvm_type + ", i64);\n";
  }
  return result;
}

const std::string cuda_rt_decls =
    R"(
declare void @llvm.dbg.declare(metadata, metadata, metadata)
declare void @llvm.dbg.value(metadata, metadata, metadata)
declare double @llvm.fmuladd.f64(double, double, double)
declare void @llvm.lifetime.start(i64, i8* nocapture) nounwind
declare void @llvm.lifetime.end(i64, i8* nocapture) nounwind
declare void @llvm.lifetime.start.p0i8(i64, i8* nocapture) nounwind
declare void @llvm.lifetime.end.p0i8(i64, i8* nocapture) nounwind
declare i32 @llvm.ctpop.i32(i32)
declare { i64, i1 } @llvm.smul.with.overflow.i64(i64, i64)
declare i64 @get_thread_index();
declare i64 @get_block_dim();
declare i64 @get_block_index();
declare i32 @pos_start_impl(i32*);
declare i32 @group_buff_idx_impl();
declare i32 @pos_step_impl();
declare i8 @thread_warp_idx(i8);
declare i64* @init_shared_mem(i64*, i32);
declare i64* @init_shared_mem_nop(i64*, i32);
declare i64* @declare_dynamic_shared_memory();
declare void @write_back_nop(i64*, i64*, i32);
declare void @write_back_non_grouped_agg(i64*, i64*, i32);
declare void @write_back_non_grouped_agg_sum_skip_val(i64*, i64*, i32, i64);
declare void @init_group_by_buffer_gpu(i64*, i64*, i32, i32, i32, i1, i8);
declare i64* @get_group_value(i64*, i32, i64*, i32, i32, i32);
declare i64* @get_group_value_with_watchdog(i64*, i32, i64*, i32, i32, i32);
declare i32 @get_group_value_columnar_slot(i64*, i32, i64*, i32, i32);
declare i32 @get_group_value_columnar_slot_with_watchdog(i64*, i32, i64*, i32, i32);
declare i64* @get_group_value_fast(i64*, i64, i64, i64, i32);
declare i64* @get_group_value_fast_with_original_key(i64*, i64, i64, i64, i64, i32);
declare i32 @get_columnar_group_bin_offset(i64*, i64, i64, i64);
declare i64 @baseline_hash_join_idx_32(i8*, i8*, i64, i64);
declare i64 @baseline_hash_join_idx_64(i8*, i8*, i64, i64);
declare i64 @get_composite_key_index_32(i32*, i64, i32*, i64);
declare i64 @get_composite_key_index_64(i64*, i64, i64*, i64);
declare i64 @get_bucket_key_for_range_compressed(i8*, i64, double);
declare i64 @get_bucket_key_for_range_double(i8*, i64, double);
declare i32 @get_num_buckets_for_bounds(i8*, i32, double, double);
declare i64 @get_candidate_rows(i32*, i32*, i32, i8*, i32, double, double, i32, i64, i64*, i64, i64, i64, i32);
declare void @merge_wide_decimal_sum(i64*, i64*, i64*, i64*, i64*, i64, i64, i64, i64, i64);
declare void @merge_wide_decimal_sum_shared(i64*, i64*, i64*, i64*, i64*, i64, i64, i64, i64, i64);
declare void @merge_wide_decimal_sum_row_shared(i8*, i8*);
declare void @merge_wide_decimal_avg(i64*, i64*, i64*, i64*, i64*, i64, i64, i64, i64, i64);
declare void @merge_wide_decimal_avg_shared(i64*, i64*, i64*, i64*, i64*, i64, i64, i64, i64, i64);
declare void @merge_wide_decimal_avg_row_shared(i8*, i8*);
declare void @merge_wide_decimal_min(i64*, i64*, i64*, i64*, i64*, i64, i64, i64, i64, i64);
declare void @merge_wide_decimal_max(i64*, i64*, i64*, i64*, i64*, i64, i64, i64, i64, i64);
declare void @merge_wide_decimal_min_shared(i64*, i64*, i64*, i64*, i64*, i64, i64, i64, i64, i64);
declare void @merge_wide_decimal_max_shared(i64*, i64*, i64*, i64*, i64*, i64, i64, i64, i64, i64);
declare void @merge_wide_decimal_min_row_shared(i8*, i8*);
declare void @merge_wide_decimal_max_row_shared(i8*, i8*);
declare void @agg_grouped_decimal_sum_i64(i64*, i64*, i64*, i64*, i64*, i64, i64, i32);
declare void @agg_grouped_decimal_avg_i64(i64*, i64*, i64*, i64*, i64*, i64, i64, i32);
declare i64 @agg_count_shared(i64*, i64);
declare i64 @agg_count_skip_val_shared(i64*, i64, i64);
declare i32 @agg_count_int32_shared(i32*, i32);
declare i32 @agg_count_int32_skip_val_shared(i32*, i32, i32);
declare i64 @agg_count_double_shared(i64*, double);
declare i64 @agg_count_double_skip_val_shared(i64*, double, double);
declare i32 @agg_count_float_shared(i32*, float);
declare i32 @agg_count_float_skip_val_shared(i32*, float, float);
declare i64 @agg_count_if_shared(i64*, i64);
declare i64 @agg_count_if_skip_val_shared(i64*, i64, i64);
declare i32 @agg_count_if_int32_shared(i32*, i32);
declare i32 @agg_count_if_int32_skip_val_shared(i32*, i32, i32);
declare i64 @agg_sum_shared(i64*, i64);
declare i64 @agg_sum_skip_val_shared(i64*, i64, i64);
declare i32 @agg_sum_int32_shared(i32*, i32);
declare i32 @agg_sum_int32_skip_val_shared(i32*, i32, i32);
declare void @agg_sum_double_shared(i64*, double);
declare void @agg_sum_double_skip_val_shared(i64*, double, double);
declare void @agg_sum_float_shared(i32*, float);
declare void @agg_sum_float_skip_val_shared(i32*, float, float);
declare i64 @agg_sum_if_shared(i64*, i64, i8);
declare i64 @agg_sum_if_skip_val_shared(i64*, i64, i64, i8);
declare i32 @agg_sum_if_int32_shared(i32*, i32, i8);
declare i32 @agg_sum_if_int32_skip_val_shared(i32*, i32, i32, i8);
declare void @agg_sum_if_double_shared(i64*, double, i8);
declare void @agg_sum_if_double_skip_val_shared(i64*, double, double, i8);
declare void @agg_sum_if_float_shared(i32*, float, i8);
declare void @agg_sum_if_float_skip_val_shared(i32*, float, float, i8);
declare void @agg_max_shared(i64*, i64);
declare void @agg_max_skip_val_shared(i64*, i64, i64);
declare void @agg_max_int32_shared(i32*, i32);
declare void @agg_max_int32_skip_val_shared(i32*, i32, i32);
declare void @agg_max_int16_shared(i16*, i16);
declare void @agg_max_int16_skip_val_shared(i16*, i16, i16);
declare void @agg_max_int8_shared(i8*, i8);
declare void @agg_max_int8_skip_val_shared(i8*, i8, i8);
declare void @agg_max_double_shared(i64*, double);
declare void @agg_max_double_skip_val_shared(i64*, double, double);
declare void @agg_max_float_shared(i32*, float);
declare void @agg_max_float_skip_val_shared(i32*, float, float);
declare void @agg_min_shared(i64*, i64);
declare void @agg_min_skip_val_shared(i64*, i64, i64);
declare void @agg_min_int32_shared(i32*, i32);
declare void @agg_min_int32_skip_val_shared(i32*, i32, i32);
declare void @agg_min_int16_shared(i16*, i16);
declare void @agg_min_int16_skip_val_shared(i16*, i16, i16);
declare void @agg_min_int8_shared(i8*, i8);
declare void @agg_min_int8_skip_val_shared(i8*, i8, i8);
declare void @agg_min_double_shared(i64*, double);
declare void @agg_min_double_skip_val_shared(i64*, double, double);
declare void @agg_min_float_shared(i32*, float);
declare void @agg_min_float_skip_val_shared(i32*, float, float);
declare void @agg_id_shared(i64*, i64);
declare i8* @agg_id_varlen_shared(i8*, i64, i8*, i64);
declare void @agg_id_int32_shared(i32*, i32);
declare void @agg_id_int16_shared(i16*, i16);
declare void @agg_id_int8_shared(i8*, i8);
declare void @agg_id_double_shared(i64*, double);
declare void @agg_id_double_shared_slow(i64*, double*);
declare void @agg_id_float_shared(i32*, float);
declare i32 @checked_single_agg_id_shared(i64*, i64, i64);
declare i32 @checked_single_agg_id_double_shared(i64*, double, double);
declare i32 @checked_single_agg_id_double_shared_slow(i64*, double*, double);
declare i32 @checked_single_agg_id_float_shared(i32*, float, float);
declare i1 @slotEmptyKeyCAS(i64*, i64, i64);
declare i1 @slotEmptyKeyCAS_int32(i32*, i32, i32);
declare i1 @slotEmptyKeyCAS_int16(i16*, i16, i16);
declare i1 @slotEmptyKeyCAS_int8(i8*, i8, i8);
declare i64 @datetrunc_century(i64);
declare i64 @datetrunc_day(i64);
declare i64 @datetrunc_decade(i64);
declare i64 @datetrunc_hour(i64);
declare i64 @datetrunc_millennium(i64);
declare i64 @datetrunc_minute(i64);
declare i64 @datetrunc_month(i64);
declare i64 @datetrunc_quarter(i64);
declare i64 @datetrunc_quarterday(i64);
declare i64 @datetrunc_week_monday(i64);
declare i64 @datetrunc_week_sunday(i64);
declare i64 @datetrunc_week_saturday(i64);
declare i64 @datetrunc_year(i64);
declare i64 @extract_epoch(i64);
declare i64 @extract_dateepoch(i64);
declare i64 @extract_quarterday(i64);
declare i64 @extract_hour(i64);
declare i64 @extract_minute(i64);
declare i64 @extract_second(i64);
declare i64 @extract_millisecond(i64);
declare i64 @extract_microsecond(i64);
declare i64 @extract_nanosecond(i64);
declare i64 @extract_dow(i64);
declare i64 @extract_isodow(i64);
declare i64 @extract_day(i64);
declare i64 @extract_week_monday(i64);
declare i64 @extract_week_sunday(i64);
declare i64 @extract_week_saturday(i64);
declare i64 @extract_day_of_year(i64);
declare i64 @extract_month(i64);
declare i64 @extract_quarter(i64);
declare i64 @extract_year(i64);
declare i64 @ExtractTimeFromHPTimestamp(i64,i64);
declare i64 @ExtractTimeFromHPTimestampNullable(i64,i64,i64);
declare i64 @ExtractTimeFromLPTimestamp(i64);
declare i64 @ExtractTimeFromLPTimestampNullable(i64,i64);
declare i64 @DateTruncateHighPrecisionToDate(i64, i64);
declare i64 @DateTruncateHighPrecisionToDateNullable(i64, i64, i64);
declare i64 @DateDiff(i32, i64, i64);
declare i64 @DateDiffNullable(i32, i64, i64, i64);
declare i64 @DateDiffHighPrecision(i32, i64, i64, i32, i32);
declare i64 @DateDiffHighPrecisionNullable(i32, i64, i64, i32, i32, i64);
declare i64 @DateAdd(i32, i64, i64);
declare i64 @DateAddNullable(i32, i64, i64, i64);
declare i64 @DateAddHighPrecision(i32, i64, i64, i32);
declare i64 @DateAddHighPrecisionNullable(i32, i64, i64, i32, i64);
declare {i8*,i64} @string_decode(i8*, i64);
declare i8* @segmented_column_ptr(i8*, i64, i64);
declare i32 @array_size(i8*, i64, i32);
declare i32 @array_size_nullable(i8*, i64, i32, i32);
declare i32 @array_size_1_nullable(i8*, i64, i32);
declare i32 @fast_fixlen_array_size(i8*, i32);
declare i1 @array_is_null(i8*, i64);
declare i1 @point_coord_array_is_null(i8*, i64);
declare i8* @array_buff(i8*, i64);
declare i8* @fast_fixlen_array_buff(i8*, i64);
declare i64 @determine_fixed_array_len(i8*, i64);
declare i8 @array_at_int8_t(i8*, i64, i32);
declare i16 @array_at_int16_t(i8*, i64, i32);
declare i32 @array_at_int32_t(i8*, i64, i32);
declare i64 @array_at_int64_t(i8*, i64, i32);
declare float @array_at_float(i8*, i64, i32);
declare double @array_at_double(i8*, i64, i32);
declare i8 @varlen_array_at_int8_t(i8*, i64, i32);
declare i16 @varlen_array_at_int16_t(i8*, i64, i32);
declare i32 @varlen_array_at_int32_t(i8*, i64, i32);
declare i64 @varlen_array_at_int64_t(i8*, i64, i32);
declare float @varlen_array_at_float(i8*, i64, i32);
declare double @varlen_array_at_double(i8*, i64, i32);
declare i8 @varlen_notnull_array_at_int8_t(i8*, i64, i32);
declare i16 @varlen_notnull_array_at_int16_t(i8*, i64, i32);
declare i32 @varlen_notnull_array_at_int32_t(i8*, i64, i32);
declare i64 @varlen_notnull_array_at_int64_t(i8*, i64, i32);
declare float @varlen_notnull_array_at_float(i8*, i64, i32);
declare double @varlen_notnull_array_at_double(i8*, i64, i32);
declare i8 @array_at_int8_t_checked(i8*, i64, i64, i8);
declare i16 @array_at_int16_t_checked(i8*, i64, i64, i16);
declare i32 @array_at_int32_t_checked(i8*, i64, i64, i32);
declare i64 @array_at_int64_t_checked(i8*, i64, i64, i64);
declare float @array_at_float_checked(i8*, i64, i64, float);
declare double @array_at_double_checked(i8*, i64, i64, double);
declare i32 @char_length(i8*, i32);
declare i32 @char_length_nullable(i8*, i32, i32);
declare i32 @char_length_encoded(i8*, i32);
declare i32 @char_length_encoded_nullable(i8*, i32, i32);
declare i32 @key_for_string_encoded(i32);
declare i1 @sample_ratio(double, i64);
declare double @width_bucket(double, double, double, double, i32);
declare double @width_bucket_reverse(double, double, double, double, i32);
declare double @width_bucket_nullable(double, double, double, double, i32, double);
declare double @width_bucket_reversed_nullable(double, double, double, double, i32, double);
declare double @width_bucket_no_oob_check(double, double, double);
declare double @width_bucket_reverse_no_oob_check(double, double, double);
declare double @width_bucket_expr(double, i1, double, double, i32);
declare double @width_bucket_expr_nullable(double, i1, double, double, i32, double);
declare double @width_bucket_expr_no_oob_check(double, i1, double, double, i32);
declare i1 @string_like(i8*, i32, i8*, i32, i8);
declare i1 @string_ilike(i8*, i32, i8*, i32, i8);
declare i8 @string_like_nullable(i8*, i32, i8*, i32, i8, i8);
declare i8 @string_ilike_nullable(i8*, i32, i8*, i32, i8, i8);
declare i1 @string_like_simple(i8*, i32, i8*, i32, i8);
declare i1 @string_ilike_simple(i8*, i32, i8*, i32, i8);
declare i8 @string_like_simple_nullable(i8*, i32, i8*, i32, i8, i8);
declare i8 @string_ilike_simple_nullable(i8*, i32, i8*, i32, i8, i8);
declare i1 @string_lt(i8*, i32, i8*, i32);
declare i1 @string_le(i8*, i32, i8*, i32);
declare i1 @string_gt(i8*, i32, i8*, i32);
declare i1 @string_ge(i8*, i32, i8*, i32);
declare i1 @string_eq(i8*, i32, i8*, i32);
declare i1 @string_ne(i8*, i32, i8*, i32);
declare i8 @string_lt_nullable(i8*, i32, i8*, i32, i8);
declare i8 @string_le_nullable(i8*, i32, i8*, i32, i8);
declare i8 @string_gt_nullable(i8*, i32, i8*, i32, i8);
declare i8 @string_ge_nullable(i8*, i32, i8*, i32, i8);
declare i8 @string_eq_nullable(i8*, i32, i8*, i32, i8);
declare i8 @string_ne_nullable(i8*, i32, i8*, i32, i8);
declare i1 @regexp_like(i8*, i32, i8*, i32, i8);
declare i8 @regexp_like_nullable(i8*, i32, i8*, i32, i8, i8);
declare void @linear_probabilistic_count(i8*, i32, i8*, i32);
declare void @hll_probabilistic_count(i8*, i32, i8*, i32);
declare void @agg_count_distinct_bitmap_gpu(i64*, i64, i64, i64, i64, i64, i64, i64);
declare void @agg_count_distinct_bitmap_skip_val_gpu(i64*, i64, i64, i64, i64, i64, i64, i64, i64);
declare void @agg_approximate_count_distinct_gpu(i64*, i64, i32, i64, i64);
declare i32 @agg_mode_func_gpu(i64*, i64, i64);
declare i64 @decimal_division_gpu(i64, i64, i64, i64);
declare i64 @cast_wide_decimal_to_i64_gpu(i64, i64, i64, i64, i32, i32, i32);
declare void @record_error_code(i32, i32*);
declare i32 @get_error_code(i32*);
declare i1 @dynamic_watchdog();
declare i1 @dynamic_watchdog_with_critical_edge(i1);
declare i1 @check_interrupt();
declare void @force_sync();
declare void @sync_warp();
declare void @sync_warp_protected(i64, i64);
declare void @sync_threadblock();
declare i64* @get_bin_from_k_heap_int32_t(i64*, i32, i32, i32, i1, i1, i1, i32, i32);
declare i64* @get_bin_from_k_heap_int64_t(i64*, i32, i32, i32, i1, i1, i1, i64, i64);
declare i64* @get_bin_from_k_heap_float(i64*, i32, i32, i32, i1, i1, i1, float, float);
declare i64* @get_bin_from_k_heap_double(i64*, i32, i32, i32, i1, i1, i1, double, double);
declare double @decompress_x_coord_geoint(i32);
declare double @decompress_y_coord_geoint(i32);
declare i32 @compress_x_coord_geoint(double);
declare i32 @compress_y_coord_geoint(double);
declare i64 @fixed_width_date_encode(i64, i32, i64);
declare i64 @fixed_width_date_decode(i64, i32, i64);
)" + gen_array_any_all_sigs() +
    gen_array_dot_product_sigs() + gen_translate_null_key_sigs();

#ifdef HAVE_CUDA

namespace {
bool check_any_operand_is_stacksave_intrinsic(llvm::Instruction& inst) {
  for (auto op_it = inst.op_begin(); op_it != inst.op_end(); op_it++) {
    if (const llvm::IntrinsicInst* inst2 = llvm::dyn_cast<llvm::IntrinsicInst>(*op_it)) {
      if (inst2->getIntrinsicID() == llvm::Intrinsic::stacksave) {
        return true;
      }
    }
  }
  return false;
}
}  // namespace

std::string extension_function_decls(const std::unordered_set<std::string>& udf_decls) {
  const auto decls =
      ExtensionFunctionsWhitelist::getLLVMDeclarations(udf_decls, /*is_gpu=*/true);
  return boost::algorithm::join(decls, "\n");
}

void legalize_nvvm_ir(llvm::Function* query_func) {
  // optimizations might add attributes to the function
  // and NVPTX doesn't understand all of them; play it
  // safe and clear all attributes
  clear_function_attributes(query_func);
  verify_function_ir(query_func);

  std::vector<llvm::Instruction*> stackrestore_intrinsics;
  std::vector<llvm::Instruction*> stacksave_intrinsics;
  std::vector<llvm::Instruction*> lifetime;
  for (auto& BB : *query_func) {
    for (llvm::Instruction& I : BB) {
      if (llvm::dyn_cast<llvm::PHINode>(&I)) {
        if (check_any_operand_is_stacksave_intrinsic(I)) {
          // AFAIK, the only case we have to remove an non-intrinsic inst is a PHI node
          // iff at least its one of operands is llvm::stacksave intrinsic
          stacksave_intrinsics.push_back(&I);
          VLOG(2) << "Remove PHI node having llvm::stacksave intrinsic as its operand";
        }
      } else if (const llvm::IntrinsicInst* II =
                     llvm::dyn_cast<llvm::IntrinsicInst>(&I)) {
        if (II->getIntrinsicID() == llvm::Intrinsic::stacksave) {
          stacksave_intrinsics.push_back(&I);
        } else if (II->getIntrinsicID() == llvm::Intrinsic::stackrestore) {
          stackrestore_intrinsics.push_back(&I);
        } else if (II->getIntrinsicID() == llvm::Intrinsic::lifetime_start ||
                   II->getIntrinsicID() == llvm::Intrinsic::lifetime_end) {
          lifetime.push_back(&I);
        }
      }
    }
  }

  // stacksave and stackrestore intrinsics appear together, and
  // stackrestore uses stacksaved result as its argument
  // so it should be removed first.
  for (auto& II : stackrestore_intrinsics) {
    II->eraseFromParent();
  }
  for (auto& II : stacksave_intrinsics) {
    II->eraseFromParent();
  }
  // Remove lifetime intrinsics as well. NVPTX don't like them
  for (auto& II : lifetime) {
    II->eraseFromParent();
  }
}
#endif  // HAVE_CUDA

}  // namespace

llvm::StringRef get_gpu_target_triple_string() {
  return llvm::StringRef("nvptx64-nvidia-cuda");
}

llvm::StringRef get_gpu_data_layout() {
  return llvm::StringRef(
      "e-p:64:64:64-i1:8:8-i8:8:8-"
      "i16:16:16-i32:32:32-i64:64:64-"
      "f32:32:32-f64:64:64-v16:16:16-"
      "v32:32:32-v64:64:64-v128:128:128-n16:32:64");
}

std::map<std::string, std::string> get_device_parameters(bool cpu_only) {
  std::map<std::string, std::string> result;

  result.insert(std::make_pair("cpu_name", llvm::sys::getHostCPUName()));
  result.insert(std::make_pair("cpu_triple", llvm::sys::getProcessTriple()));
#if LLVM_VERSION_MAJOR >= 16
  auto const cpu_cores = llvm::get_physical_cores();
#else
  auto const cpu_cores = llvm::sys::getHostNumPhysicalCores();
#endif
  result.insert(std::make_pair("cpu_cores", std::to_string(cpu_cores)));
  result.insert(std::make_pair("cpu_threads", std::to_string(cpu_threads())));

  // https://en.cppreference.com/w/cpp/language/types
  std::string sizeof_types;
  sizeof_types += "bool:" + std::to_string(sizeof(bool)) + ";";
  sizeof_types += "size_t:" + std::to_string(sizeof(size_t)) + ";";
  sizeof_types += "ssize_t:" + std::to_string(sizeof(ssize_t)) + ";";
  sizeof_types += "char:" + std::to_string(sizeof(char)) + ";";
  sizeof_types += "uchar:" + std::to_string(sizeof(unsigned char)) + ";";
  sizeof_types += "short:" + std::to_string(sizeof(short)) + ";";
  sizeof_types += "ushort:" + std::to_string(sizeof(unsigned short int)) + ";";
  sizeof_types += "int:" + std::to_string(sizeof(int)) + ";";
  sizeof_types += "uint:" + std::to_string(sizeof(unsigned int)) + ";";
  sizeof_types += "long:" + std::to_string(sizeof(long int)) + ";";
  sizeof_types += "ulong:" + std::to_string(sizeof(unsigned long int)) + ";";
  sizeof_types += "longlong:" + std::to_string(sizeof(long long int)) + ";";
  sizeof_types += "ulonglong:" + std::to_string(sizeof(unsigned long long int)) + ";";
  sizeof_types += "float:" + std::to_string(sizeof(float)) + ";";
  sizeof_types += "double:" + std::to_string(sizeof(double)) + ";";
  sizeof_types += "longdouble:" + std::to_string(sizeof(long double)) + ";";
  sizeof_types += "voidptr:" + std::to_string(sizeof(void*)) + ";";

  result.insert(std::make_pair("type_sizeof", sizeof_types));

  std::string null_values;
  null_values += "boolean1:" + std::to_string(serialized_null_value<bool>()) + ";";
  null_values += "boolean8:" + std::to_string(serialized_null_value<int8_t>()) + ";";
  null_values += "int8:" + std::to_string(serialized_null_value<int8_t>()) + ";";
  null_values += "int16:" + std::to_string(serialized_null_value<int16_t>()) + ";";
  null_values += "int32:" + std::to_string(serialized_null_value<int32_t>()) + ";";
  null_values += "int64:" + std::to_string(serialized_null_value<int64_t>()) + ";";
  null_values += "uint8:" + std::to_string(serialized_null_value<uint8_t>()) + ";";
  null_values += "uint16:" + std::to_string(serialized_null_value<uint16_t>()) + ";";
  null_values += "uint32:" + std::to_string(serialized_null_value<uint32_t>()) + ";";
  null_values += "uint64:" + std::to_string(serialized_null_value<uint64_t>()) + ";";
  null_values += "float32:" + std::to_string(serialized_null_value<float>()) + ";";
  null_values += "float64:" + std::to_string(serialized_null_value<double>()) + ";";
  null_values +=
      "Array<boolean8>:" + std::to_string(serialized_null_value<int8_t, true>()) + ";";
  null_values +=
      "Array<int8>:" + std::to_string(serialized_null_value<int8_t, true>()) + ";";
  null_values +=
      "Array<int16>:" + std::to_string(serialized_null_value<int16_t, true>()) + ";";
  null_values +=
      "Array<int32>:" + std::to_string(serialized_null_value<int32_t, true>()) + ";";
  null_values +=
      "Array<int64>:" + std::to_string(serialized_null_value<int64_t, true>()) + ";";
  null_values +=
      "Array<float32>:" + std::to_string(serialized_null_value<float, true>()) + ";";
  null_values +=
      "Array<float64>:" + std::to_string(serialized_null_value<double, true>()) + ";";

  result.insert(std::make_pair("null_values", null_values));

  llvm::StringMap<bool> cpu_features;
  if (llvm::sys::getHostCPUFeatures(cpu_features)) {
    std::string features_str = "";
    for (auto it = cpu_features.begin(); it != cpu_features.end(); ++it) {
      features_str += (it->getValue() ? " +" : " -");
      features_str += it->getKey().str();
    }
    result.insert(std::make_pair("cpu_features", features_str));
  }

  result.insert(std::make_pair("llvm_version",
                               std::to_string(LLVM_VERSION_MAJOR) + "." +
                                   std::to_string(LLVM_VERSION_MINOR) + "." +
                                   std::to_string(LLVM_VERSION_PATCH)));

#ifdef HAVE_CUDA
  if (!cpu_only) {
    int device_count = 0;
    checkCudaErrors(cuDeviceGetCount(&device_count));
    if (device_count) {
      CUdevice device{};
      char device_name[256];
      int major = 0, minor = 0;
      int driver_version;
      checkCudaErrors(cuDeviceGet(&device, 0));  // assuming homogeneous multi-GPU system
      checkCudaErrors(cuDeviceGetName(device_name, 256, device));
      checkCudaErrors(cuDeviceGetAttribute(
          &major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device));
      checkCudaErrors(cuDeviceGetAttribute(
          &minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device));
      checkCudaErrors(cuDriverGetVersion(&driver_version));

      result.insert(std::make_pair("gpu_name", device_name));
      result.insert(std::make_pair("gpu_count", std::to_string(device_count)));
      result.insert(std::make_pair("gpu_compute_capability",
                                   std::to_string(major) + "." + std::to_string(minor)));
      result.insert(std::make_pair("gpu_triple", get_gpu_target_triple_string()));
      result.insert(std::make_pair("gpu_datalayout", get_gpu_data_layout()));
      result.insert(std::make_pair("gpu_driver",
                                   "CUDA " + std::to_string(driver_version / 1000) + "." +
                                       std::to_string((driver_version % 1000) / 10)));

      auto rt_libdevice_path = get_cuda_libdevice_dir() + "/libdevice.10.bc";
      result.insert(
          std::make_pair("gpu_has_libdevice",
                         std::to_string(boost::filesystem::exists(rt_libdevice_path))));
    }
  }
#endif

  return result;
}

namespace {

#ifdef HAVE_CUDA
std::unordered_set<llvm::Function*> findAliveRuntimeFuncs(
    llvm::Module& llvm_module,
    const std::vector<llvm::Function*>& roots) {
  std::queue<llvm::Function*> queue;
  std::unordered_set<llvm::Function*> visited;
  for (llvm::Function* F : roots) {
    queue.push(F);
  }

  while (!queue.empty()) {
    llvm::Function* F = queue.front();
    queue.pop();
    if (visited.find(F) != visited.end()) {
      continue;
    }
    visited.insert(F);

    for (llvm::inst_iterator I = inst_begin(F), E = inst_end(F); I != E; ++I) {
      if (llvm::CallInst* CI = llvm::dyn_cast<llvm::CallInst>(&*I)) {
        if (CI->isInlineAsm()) {  // libdevice calls inline assembly code
          continue;
        }
        llvm::Function* called = CI->getCalledFunction();
        if (!called || visited.find(called) != visited.end()) {
          continue;
        }
        queue.push(called);
      }
    }
  }
  return visited;
}

std::string format_sha1(const unsigned char* digest, const unsigned int digest_size) {
  std::ostringstream out;
  out << std::hex << std::setfill('0');
  for (size_t i = 0; i < digest_size; ++i) {
    out << std::setw(2) << static_cast<unsigned int>(digest[i]);
  }
  return out.str();
}

std::string sha1_hex(const void* const data, const size_t size) {
  std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
  unsigned int digest_size{0};
  if (EVP_Digest(data, size, digest.data(), &digest_size, EVP_sha1(), nullptr) != 1 ||
      digest_size != size_t{20}) {
    throw std::runtime_error("Failed to compute GPU cubin cache SHA-1 digest");
  }
  return format_sha1(digest.data(), digest_size);
}

std::string sha1_hex(const std::string& data) {
  return sha1_hex(data.data(), data.size());
}

std::string hash_file_contents(const boost::filesystem::path& path) {
  std::ifstream input(path.string(), std::ios::binary);
  if (!input) {
    throw std::runtime_error("Failed to open GPU code cache input file: " +
                             path.string());
  }
  std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(),
                                                              EVP_MD_CTX_free);
  if (!ctx || EVP_DigestInit_ex(ctx.get(), EVP_sha1(), nullptr) != 1) {
    throw std::runtime_error("Failed to initialize GPU cache fingerprint");
  }
  std::array<char, 64 * 1024> chunk;
  while (input) {
    input.read(chunk.data(), chunk.size());
    if (EVP_DigestUpdate(ctx.get(), chunk.data(), input.gcount()) != 1) {
      throw std::runtime_error("Failed to hash GPU cache input: " + path.string());
    }
  }
  std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
  unsigned int digest_size{0};
  if (input.bad() || !input.eof() ||
      EVP_DigestFinal_ex(ctx.get(), digest.data(), &digest_size) != 1 ||
      digest_size != size_t{20}) {
    throw std::runtime_error("Failed to finish GPU cache fingerprint: " + path.string());
  }
  return format_sha1(digest.data(), digest_size);
}

boost::filesystem::path gpu_runtime_input_path(const std::string& filename) {
  boost::filesystem::path path{heavyai::get_root_abs_path()};
  path /= "QueryEngine";
  path /= filename;
  if (!boost::filesystem::exists(path)) {
    throw std::runtime_error("GPU code cache input file not found: " + path.string());
  }
  return path;
}

std::string gpu_cubin_cache_static_salt(const CudaMgr_Namespace::CudaMgr* cuda_mgr) {
  if (!cuda_mgr) {
    throw std::invalid_argument("GPU cubin cache requires a CUDA manager");
  }
  static std::once_flag once;
  static std::string salt;
  std::call_once(once, [cuda_mgr] {
    int driver_version = 0;
    const auto driver_status = cuDriverGetVersion(&driver_version);
    if (driver_status != CUDA_SUCCESS) {
      throw std::runtime_error(CudaMgr_Namespace::error_message(driver_status));
    }
    const auto* device_properties = cuda_mgr->getDeviceProperties(0);
    if (!device_properties) {
      throw std::runtime_error("GPU cubin cache could not inspect CUDA device 0");
    }
    std::ostringstream out;
    // The serialized query IR is part of each entry key. Keep the generation stable
    // across unrelated HeavyDB rebuilds, and validate cross-binary hits against the PTX
    // produced by the current executable before loading them.
    out << "heavydb-gpu-cubin-cache-v3\n";
    // Bump this when ptx_to_cubin changes a linker input or an output-affecting JIT
    // option that is not already fingerprinted below.
    out << "codegen_abi=1\n";
    out << "llvm=" << LLVM_VERSION_MAJOR << "." << LLVM_VERSION_MINOR << "."
        << LLVM_VERSION_PATCH << "\n";
    out << "cuda_driver=" << driver_version << "\n";
    out << "compute=" << device_properties->computeMajor << "."
        << device_properties->computeMinor << "\n";
    out << "llvm_gpu_arch="
        << CudaMgr_Namespace::CudaMgr::deviceArchToSM(cuda_mgr->getDeviceArch()) << "\n";
    out << "cuda_rt_fatbin="
        << hash_file_contents(gpu_runtime_input_path("cuda_mapd_rt.fatbin")) << "\n";
    out << "cuda_table_functions="
        << hash_file_contents(gpu_runtime_input_path("CudaTableFunctions.a")) << "\n";
    const auto append_extension_module_hash = [&out](const Executor::ExtModuleKinds kind,
                                                     const char* const label) {
      const auto source_it = Executor::extension_module_sources.find(kind);
      if (source_it == Executor::extension_module_sources.end() ||
          !boost::filesystem::exists(source_it->second)) {
        return;
      }
      out << label << "=" << hash_file_contents(source_it->second) << "\n";
    };
    append_extension_module_hash(Executor::ExtModuleKinds::template_module,
                                 "runtime_functions");
    append_extension_module_hash(Executor::ExtModuleKinds::rt_h3_module, "h3_runtime");
    append_extension_module_hash(Executor::ExtModuleKinds::rt_libdevice_module,
                                 "libdevice");
    salt = out.str();
  });
  return salt;
}

const std::string& gpu_cubin_cache_executable_digest() {
  static const auto digest = hash_file_contents("/proc/self/exe");
  return digest;
}

bool is_sha1_hex_digest(const std::string& digest) {
  return digest.size() == size_t{40} &&
         std::all_of(digest.begin(), digest.end(), [](const unsigned char c) {
           return std::isxdigit(c) != 0;
         });
}

bool can_use_persistent_gpu_cubin_cache(const Executor* executor) {
  CHECK(executor);
  // Runtime registration clears the in-memory cache, but the persistent key does not
  // contain UDF module bodies. Avoid reloading stale native code until those modules have
  // a stable content fingerprint in the cache key.
  return !g_gpu_cubin_cache_path.empty() && !executor->has_udf_module(/*is_gpu=*/true) &&
         !executor->has_rt_udf_module(/*is_gpu=*/true);
}

std::string gpu_cubin_cache_key(const CodeCacheKey& code_cache_key,
                                const CudaMgr_Namespace::CudaMgr* cuda_mgr) {
  std::ostringstream key_material;
  key_material << gpu_cubin_cache_static_salt(cuda_mgr);
  for (const auto& part : code_cache_key) {
    key_material << part.size() << '\n' << part << '\n';
  }
  return sha1_hex(key_material.str());
}

std::string gpu_cubin_cache_generation(const CudaMgr_Namespace::CudaMgr* cuda_mgr) {
  return sha1_hex(gpu_cubin_cache_static_salt(cuda_mgr));
}

std::optional<boost::filesystem::path> gpu_cubin_cache_file(
    const CodeCacheKey& code_cache_key,
    const CudaMgr_Namespace::CudaMgr* cuda_mgr) {
  if (g_gpu_cubin_cache_path.empty() || code_cache_key.empty()) {
    return std::nullopt;
  }
  boost::filesystem::path cache_dir{g_gpu_cubin_cache_path};
  return cache_dir / gpu_cubin_cache_generation(cuda_mgr) /
         (gpu_cubin_cache_key(code_cache_key, cuda_mgr) + ".cubin");
}

struct CachedCubin {
  boost::filesystem::path path;
  CubinResult cubin;
  std::string ptx_digest;
};

constexpr std::string_view kGpuCubinCacheFileMagic{"heavydb-cubin-cache-v2"};

std::mutex& gpu_cubin_cache_filesystem_mutex() {
  static std::mutex mutex;
  return mutex;
}

void touch_gpu_cubin_cache_file(const boost::filesystem::path& cache_file) {
  boost::system::error_code ec;
  boost::filesystem::last_write_time(cache_file, std::time(nullptr), ec);
}

void remove_gpu_cubin_cache_file_unlocked(const boost::filesystem::path& cache_file,
                                          const std::string& reason) {
  boost::system::error_code ec;
  boost::filesystem::remove(cache_file, ec);
  LOG(WARNING) << "Removed GPU cubin cache file " << cache_file.string() << ": " << reason
               << (ec ? " (remove failed: " + ec.message() + ")" : "");
}

void remove_gpu_cubin_cache_file(const boost::filesystem::path& cache_file,
                                 const std::string& reason) {
  std::lock_guard<std::mutex> lock(gpu_cubin_cache_filesystem_mutex());
  remove_gpu_cubin_cache_file_unlocked(cache_file, reason);
}

std::shared_ptr<GpuCompilationContext> load_cached_cubin(
    CachedCubin& cached,
    const std::string& function_name,
    const std::set<int>& device_ids,
    const CudaMgr_Namespace::CudaMgr* cuda_mgr) {
  return gpu_cubin_cache::load_or_invalidate(
      [&] {
        auto context = std::make_shared<GpuCompilationContext>(std::move(cached.cubin),
                                                               function_name);
        context->createGpuDeviceCompilationContextForDevices(
            device_ids, cuda_mgr, /*parallel_load=*/true);
        return context;
      },
      [&](const auto& error) {
        remove_gpu_cubin_cache_file(
            cached.path,
            "invalid cached module for " + function_name + ": " + error.what());
      });
}

void prune_gpu_cubin_cache_unlocked(
    const boost::filesystem::path& cache_dir,
    const boost::filesystem::path& current_generation_dir) {
  boost::system::error_code ec;
  if (!boost::filesystem::exists(cache_dir, ec)) {
    return;
  }

  struct CacheEntry {
    boost::filesystem::path path;
    uintmax_t size;
    std::time_t mtime;
    bool current_generation;
  };

  std::vector<CacheEntry> entries;
  uintmax_t total_size = 0;
  constexpr std::time_t stale_temp_file_age_seconds = 24 * 60 * 60;
  const auto now = std::time(nullptr);
  const auto inspect_file = [&](const boost::filesystem::path& path,
                                const bool current_generation) {
    if (!boost::filesystem::is_regular_file(path, ec)) {
      ec.clear();
      return;
    }
    if (path.extension() == ".tmp" &&
        path.filename().string().find(".cubin.") != std::string::npos) {
      const auto mtime = boost::filesystem::last_write_time(path, ec);
      if (ec) {
        ec.clear();
        return;
      }
      if (now >= mtime && now - mtime >= stale_temp_file_age_seconds) {
        boost::filesystem::remove(path, ec);
        if (ec) {
          LOG(WARNING) << "Failed to remove stale GPU cubin cache temporary file "
                       << path.string() << ": " << ec.message();
          ec.clear();
        }
      }
      return;
    }
    if (path.extension() != ".cubin") {
      return;
    }
    const auto size = boost::filesystem::file_size(path, ec);
    if (ec) {
      ec.clear();
      return;
    }
    const auto mtime = boost::filesystem::last_write_time(path, ec);
    if (ec) {
      ec.clear();
      return;
    }
    entries.push_back({path, size, mtime, current_generation});
    total_size += size;
  };

  for (boost::filesystem::directory_iterator it(cache_dir, ec), end; !ec && it != end;
       it.increment(ec)) {
    const auto& path = it->path();
    if (boost::filesystem::is_directory(path, ec)) {
      if (ec) {
        ec.clear();
        continue;
      }
      const bool current_generation = path == current_generation_dir;
      for (boost::filesystem::directory_iterator generation_it(path, ec), generation_end;
           !ec && generation_it != generation_end;
           generation_it.increment(ec)) {
        inspect_file(generation_it->path(), current_generation);
      }
      if (ec) {
        break;
      }
    } else {
      ec.clear();
      inspect_file(path, false);
    }
  }

  if (ec) {
    LOG(WARNING) << "Failed to scan GPU cubin cache directory " << cache_dir.string()
                 << ": " << ec.message();
    return;
  }

  if (g_gpu_cubin_cache_max_size_in_bytes == 0) {
    return;
  }

  const auto max_size = static_cast<uintmax_t>(g_gpu_cubin_cache_max_size_in_bytes);
  if (total_size <= max_size) {
    return;
  }

  std::sort(entries.begin(), entries.end(), [](const auto& lhs, const auto& rhs) {
    if (lhs.current_generation != rhs.current_generation) {
      return !lhs.current_generation;
    }
    return std::tie(lhs.mtime, lhs.path) < std::tie(rhs.mtime, rhs.path);
  });

  for (const auto& entry : entries) {
    if (total_size <= max_size) {
      break;
    }
    boost::filesystem::remove(entry.path, ec);
    if (ec) {
      LOG(WARNING) << "Failed to prune GPU cubin cache file " << entry.path.string()
                   << ": " << ec.message();
      ec.clear();
      continue;
    }
    total_size -= entry.size;
  }
}

std::optional<CachedCubin> read_gpu_cubin_cache(
    const CodeCacheKey& code_cache_key,
    const CudaMgr_Namespace::CudaMgr* cuda_mgr,
    const bool require_current_executable) {
  try {
    std::lock_guard<std::mutex> lock(gpu_cubin_cache_filesystem_mutex());
    const auto cache_file = gpu_cubin_cache_file(code_cache_key, cuda_mgr);
    if (!cache_file) {
      return std::nullopt;
    }

    boost::system::error_code file_error;
    if (!boost::filesystem::exists(*cache_file, file_error)) {
      if (file_error &&
          file_error != boost::system::errc::make_error_condition(
                            boost::system::errc::no_such_file_or_directory)) {
        LOG(WARNING) << "Failed to inspect GPU cubin cache file: " << cache_file->string()
                     << ": " << file_error.message();
      }
      return std::nullopt;
    }

    const auto cache_file_size = boost::filesystem::file_size(*cache_file, file_error);
    if (file_error) {
      LOG(WARNING) << "Failed to inspect GPU cubin cache file: " << cache_file->string()
                   << ": " << file_error.message();
      return std::nullopt;
    }
    if (cache_file_size == 0 || (g_gpu_cubin_cache_max_size_in_bytes > 0 &&
                                 cache_file_size > g_gpu_cubin_cache_max_size_in_bytes)) {
      remove_gpu_cubin_cache_file_unlocked(*cache_file, "invalid cached module size");
      return std::nullopt;
    }

    std::ifstream input(cache_file->string(), std::ios::binary);
    if (!input) {
      LOG(WARNING) << "Failed to read GPU cubin cache file: " << cache_file->string();
      return std::nullopt;
    }
    std::string magic;
    std::string payload_size_text;
    std::string expected_digest;
    std::string ptx_digest;
    std::string validated_executable_digest;
    if (!std::getline(input, magic) || !std::getline(input, payload_size_text) ||
        !std::getline(input, expected_digest) || !std::getline(input, ptx_digest) ||
        !std::getline(input, validated_executable_digest) ||
        magic != kGpuCubinCacheFileMagic) {
      remove_gpu_cubin_cache_file_unlocked(*cache_file, "invalid cached module header");
      return std::nullopt;
    }
    uint64_t payload_size_u64{0};
    const auto parse_result =
        std::from_chars(payload_size_text.data(),
                        payload_size_text.data() + payload_size_text.size(),
                        payload_size_u64);
    const auto header_end = input.tellg();
    if (parse_result.ec != std::errc{} ||
        parse_result.ptr != payload_size_text.data() + payload_size_text.size() ||
        payload_size_u64 == 0 || payload_size_u64 > std::numeric_limits<size_t>::max() ||
        header_end < 0 ||
        payload_size_u64 >
            static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max()) ||
        static_cast<uintmax_t>(header_end) > cache_file_size ||
        payload_size_u64 != cache_file_size - static_cast<uintmax_t>(header_end) ||
        !is_sha1_hex_digest(expected_digest) || !is_sha1_hex_digest(ptx_digest) ||
        !is_sha1_hex_digest(validated_executable_digest)) {
      remove_gpu_cubin_cache_file_unlocked(*cache_file, "invalid cached module header");
      return std::nullopt;
    }
    if (require_current_executable &&
        validated_executable_digest != gpu_cubin_cache_executable_digest()) {
      return std::nullopt;
    }
    const auto payload_size = static_cast<size_t>(payload_size_u64);
    std::vector<int8_t> bytes(payload_size);
    input.read(reinterpret_cast<char*>(bytes.data()), payload_size);
    if (input.gcount() != static_cast<std::streamsize>(payload_size) ||
        sha1_hex(bytes.data(), bytes.size()) != expected_digest) {
      remove_gpu_cubin_cache_file_unlocked(*cache_file,
                                           "cached module checksum mismatch");
      return std::nullopt;
    }
    touch_gpu_cubin_cache_file(*cache_file);
    return CachedCubin{*cache_file,
                       CubinResult::fromCubinBytes(std::move(bytes)),
                       std::move(ptx_digest)};
  } catch (const std::exception& e) {
    LOG(WARNING) << "Failed to read GPU cubin cache: " << e.what();
    return std::nullopt;
  }
}

void write_gpu_cubin_cache(const CodeCacheKey& code_cache_key,
                           const CudaMgr_Namespace::CudaMgr* cuda_mgr,
                           const CubinResult& cubin_result,
                           const std::string& ptx_digest) {
  try {
    std::lock_guard<std::mutex> lock(gpu_cubin_cache_filesystem_mutex());
    const auto cache_file = gpu_cubin_cache_file(code_cache_key, cuda_mgr);
    if (!cache_file || !is_sha1_hex_digest(ptx_digest) ||
        cubin_result.moduleSize() == 0 || !cubin_result.moduleImage() ||
        (g_gpu_cubin_cache_max_size_in_bytes > 0 &&
         cubin_result.moduleSize() > g_gpu_cubin_cache_max_size_in_bytes)) {
      return;
    }

    std::ostringstream header_stream;
    header_stream << kGpuCubinCacheFileMagic << '\n'
                  << cubin_result.moduleSize() << '\n'
                  << sha1_hex(cubin_result.moduleImage(), cubin_result.moduleSize())
                  << '\n'
                  << ptx_digest << '\n'
                  << gpu_cubin_cache_executable_digest() << '\n';
    const auto header = header_stream.str();
    if (g_gpu_cubin_cache_max_size_in_bytes > 0 &&
        (header.size() > g_gpu_cubin_cache_max_size_in_bytes ||
         cubin_result.moduleSize() >
             g_gpu_cubin_cache_max_size_in_bytes - header.size())) {
      return;
    }

    boost::filesystem::create_directories(cache_file->parent_path());
    static std::atomic<uint64_t> temp_file_counter{0};
    const auto tmp_file =
        cache_file->string() + "." + std::to_string(::getpid()) + "." +
        std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id())) + "." +
        std::to_string(temp_file_counter.fetch_add(1, std::memory_order_relaxed)) +
        ".tmp";
    ScopeGuard remove_tmp_file = [&tmp_file] {
      boost::system::error_code remove_error;
      boost::filesystem::remove(tmp_file, remove_error);
    };
    {
      std::ofstream output(tmp_file, std::ios::binary | std::ios::trunc);
      if (!output) {
        LOG(WARNING) << "Failed to create GPU cubin cache file: " << tmp_file;
        return;
      }
      output.write(header.data(), header.size());
      output.write(static_cast<const char*>(cubin_result.moduleImage()),
                   cubin_result.moduleSize());
      output.close();
      if (!output) {
        LOG(WARNING) << "Failed to write complete GPU cubin cache file: " << tmp_file;
        return;
      }
    }
    boost::filesystem::rename(tmp_file, *cache_file);
    const boost::filesystem::path cache_dir{g_gpu_cubin_cache_path};
    prune_gpu_cubin_cache_unlocked(cache_dir, cache_file->parent_path());
  } catch (const std::exception& e) {
    LOG(WARNING) << "Failed to store GPU cubin cache file: " << e.what();
  }
}
#endif

}  // namespace

void CodeGenerator::linkModuleWithLibdevice(
    Executor* executor,
    llvm::Module& llvm_module,
    llvm::PassManagerBuilder& pass_manager_builder,
    const GPUTarget& gpu_target) {
#ifdef HAVE_CUDA
  auto timer = DEBUG_TIMER(__func__);

  if (!executor->has_libdevice_module()) {
    // raise error
    throw std::runtime_error(
        "libdevice library is not available but required by the UDF module");
  }

  // Saves functions \in module
  std::vector<llvm::Function*> roots;
  for (llvm::Function& fn : llvm_module) {
    if (!fn.isDeclaration()) {
      roots.emplace_back(&fn);
    }
  }

  // Bind libdevice to the current module
  CodeGenerator::link_udf_module(executor->get_libdevice_module(),
                                 llvm_module,
                                 gpu_target.cgen_state,
                                 llvm::Linker::Flags::OverrideFromSrc);

  std::unordered_set<llvm::Function*> live_funcs =
      findAliveRuntimeFuncs(llvm_module, roots);

  std::vector<llvm::Function*> funcs_to_delete;
  for (llvm::Function& fn : llvm_module) {
    if (!live_funcs.count(&fn)) {
      // deleting the function were would invalidate the iterator
      funcs_to_delete.emplace_back(&fn);
    }
  }

  for (llvm::Function* f : funcs_to_delete) {
    f->eraseFromParent();
  }

  // activate nvvm-reflect-ftz flag on the module
  llvm::LLVMContext& ctx = llvm_module.getContext();
  llvm_module.setModuleFlag(llvm::Module::Override,
                            "nvvm-reflect-ftz",
                            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                                llvm::Type::getInt32Ty(ctx), uint32_t(1))));
  for (llvm::Function& fn : llvm_module) {
    fn.addFnAttr("nvptx-f32ftz", "true");
  }

  // add nvvm reflect pass replacing any NVVM conditionals with constants
  gpu_target.nvptx_target_machine->adjustPassManager(pass_manager_builder);
  llvm::legacy::FunctionPassManager FPM(&llvm_module);
  pass_manager_builder.populateFunctionPassManager(FPM);

  // Run the NVVMReflectPass here rather than inside optimize_ir
  FPM.doInitialization();
  for (auto& F : llvm_module) {
    FPM.run(F);
  }
  FPM.doFinalization();
#endif
}

CodeGenerator::GpuCompileStart CodeGenerator::startGpuCompileTimerWithoutDiskCache() {
  if (!g_gpu_cubin_cache_path.empty()) {
    return std::nullopt;
  }
  return timer_start();
}

std::shared_ptr<GpuCompilationContext> CodeGenerator::generateNativeGPUCode(
    Executor* executor,
    llvm::Function* func,
    llvm::Function* wrapper_func,
    const std::unordered_set<llvm::Function*>& live_funcs,
    const bool is_gpu_smem_used,
    const CompilationOptions& co,
    const GPUTarget& gpu_target,
    const CodeCacheKey& code_cache_key,
    GpuCompileStart caller_start) {
#ifdef HAVE_CUDA
  auto timer = DEBUG_TIMER(__func__);
  const auto compile_start = caller_start ? *caller_start : timer_start();
  auto llvm_module = func->getParent();
  /*
    `func` is one of the following generated functions:
    - `call_table_function(i8** %input_col_buffers, i64*
      %input_row_count, i64** %output_buffers, i64* %output_row_count)`
      that wraps the user-defined table function.
    - `multifrag_query`
    - `multifrag_query_hoisted_literals`
    - ...

    `wrapper_func` is table_func_kernel(i32*, i8**, i64*, i64**,
    i64*) that wraps `call_table_function`.

    `llvm_module` is from `build/QueryEngine/RuntimeFunctions.bc` and it
    contains `func` and `wrapper_func`.  `llvm_module` should also contain
    the definitions of user-defined table functions.

    `live_funcs` contains table_func_kernel and call_table_function

    `gpu_target.cgen_state->module_` appears to be the same as `llvm_module`
   */
  CHECK(gpu_target.cgen_state->module_ == llvm_module);
  CHECK(func->getParent() == wrapper_func->getParent());
  llvm_module->setDataLayout(
      "e-p:64:64:64-i1:8:8-i8:8:8-"
      "i16:16:16-i32:32:32-i64:64:64-"
      "f32:32:32-f64:64:64-v16:16:16-"
      "v32:32:32-v64:64:64-v128:128:128-n16:32:64");
  llvm_module->setTargetTriple("nvptx64-nvidia-cuda");
  CHECK(gpu_target.nvptx_target_machine);
  llvm::PassManagerBuilder pass_manager_builder = llvm::PassManagerBuilder();

  pass_manager_builder.OptLevel = 0;
  llvm::legacy::PassManager module_pass_manager;
  pass_manager_builder.populateModulePassManager(module_pass_manager);

  bool requires_libdevice = check_module_requires_libdevice(llvm_module);

  if (requires_libdevice) {
    linkModuleWithLibdevice(executor, *llvm_module, pass_manager_builder, gpu_target);
  }

  // run optimizations
  optimize_ir(func, llvm_module, module_pass_manager, live_funcs, is_gpu_smem_used, co);
  legalize_nvvm_ir(func);

  std::stringstream ss;
  llvm::raw_os_ostream os(ss);

  llvm::LLVMContext& ctx = llvm_module->getContext();
  // Get "nvvm.annotations" metadata node
  llvm::NamedMDNode* md = llvm_module->getOrInsertNamedMetadata("nvvm.annotations");

  llvm::Metadata* md_vals[] = {llvm::ConstantAsMetadata::get(wrapper_func),
                               llvm::MDString::get(ctx, "kernel"),
                               llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                                   llvm::Type::getInt32Ty(ctx), 1))};

  // Append metadata to nvvm.annotations
  md->addOperand(llvm::MDNode::get(ctx, md_vals));

  std::unordered_set<llvm::Function*> roots{wrapper_func, func};
  if (gpu_target.row_func_not_inlined) {
    clear_function_attributes(gpu_target.cgen_state->row_func_);
    roots.insert(gpu_target.cgen_state->row_func_);
    if (gpu_target.cgen_state->filter_func_) {
      roots.insert(gpu_target.cgen_state->filter_func_);
    }
  }

  // prevent helper functions from being removed
  for (auto f : gpu_target.cgen_state->helper_functions_) {
    roots.insert(f);
  }

  if (requires_libdevice) {
    for (llvm::Function& F : *llvm_module) {
      // Some libdevice functions calls another functions that starts with "__internal_"
      // prefix.
      // __internal_trig_reduction_slowpathd
      // __internal_accurate_pow
      // __internal_lgamma_pos
      // Those functions have a "noinline" attribute which prevents the optimizer from
      // inlining them into the body of @query_func
      if (F.hasName() && F.getName().startswith("__internal") && !F.isDeclaration()) {
        roots.insert(&F);
      }
      legalize_nvvm_ir(&F);
    }
  }

  // Prevent the udf function(s) from being removed the way the runtime functions are
  std::unordered_set<std::string> udf_declarations;

  if (executor->has_udf_module(/*is_gpu=*/true)) {
    for (auto& f : executor->get_udf_module(/*is_gpu=*/true)->getFunctionList()) {
      llvm::Function* udf_function = llvm_module->getFunction(f.getName());

      if (udf_function) {
        legalize_nvvm_ir(udf_function);
        roots.insert(udf_function);

        // If we have a udf that declares a external function
        // note it so we can avoid duplicate declarations
        if (f.isDeclaration()) {
          udf_declarations.insert(f.getName().str());
        }
      }
    }
  }

  if (executor->has_rt_udf_module(/*is_gpu=*/true)) {
    for (auto& f : executor->get_rt_udf_module(/*is_gpu=*/true)->getFunctionList()) {
      llvm::Function* udf_function = llvm_module->getFunction(f.getName());
      if (udf_function) {
        legalize_nvvm_ir(udf_function);
        roots.insert(udf_function);

        // If we have a udf that declares a external function
        // note it so we can avoid duplicate declarations
        if (f.isDeclaration()) {
          udf_declarations.insert(f.getName().str());
        }
      }
    }
  }

  std::vector<llvm::Function*> rt_funcs;
  for (auto& Fn : *llvm_module) {
    if (roots.count(&Fn)) {
      continue;
    }
    rt_funcs.push_back(&Fn);
  }
  for (auto& pFn : rt_funcs) {
    pFn->removeFromParent();
  }

  if (requires_libdevice) {
    add_intrinsics_to_module(llvm_module);
  }

  if (!llvm_module->getModuleFlag("Debug Info Version")) {
    // Fixes QE-705
    llvm_module->addModuleFlag(
        llvm::Module::Error, "Debug Info Version", llvm::DEBUG_METADATA_VERSION);
  }

  llvm_module->print(os, nullptr);
  os.flush();

  for (auto& pFn : rt_funcs) {
    llvm_module->getFunctionList().push_back(pFn);
  }
  llvm_module->eraseNamedMetadata(md);

  auto cuda_llir = ss.str() + cuda_rt_decls + extension_function_decls(udf_declarations);
  std::string ptx;
  try {
    ptx = generatePTX(
        cuda_llir, gpu_target.nvptx_target_machine, gpu_target.cgen_state->context_);
  } catch (ParseIRError& e) {
    LOG(WARNING) << "Failed to generate PTX: " << e.what()
                 << ". Switching to CPU execution target.";
    throw QueryMustRunOnCpu();
  }
  LOG(PTX) << "PTX for the GPU:\n" << ptx << "\nEnd of PTX";
  const auto use_persistent_cache = can_use_persistent_gpu_cubin_cache(executor);
  const auto ptx_digest = use_persistent_cache ? sha1_hex(ptx) : std::string{};
  if (use_persistent_cache) {
    auto cached_cubin = read_gpu_cubin_cache(
        code_cache_key, gpu_target.cuda_mgr, /*require_current_executable=*/false);
    if (cached_cubin && cached_cubin->ptx_digest == ptx_digest) {
      if (auto gpu_compilation_context =
              load_cached_cubin(*cached_cubin,
                                wrapper_func->getName().str(),
                                executor->getAvailableDevicesToProcessQuery(),
                                gpu_target.cuda_mgr)) {
        // Record trust only after this exact executable reproduced the cached PTX and
        // CUDA loaded the module on every selected device. Future restarts can then skip
        // GPU code generation entirely.
        write_gpu_cubin_cache(code_cache_key,
                              gpu_target.cuda_mgr,
                              gpu_compilation_context->cubinResult(),
                              ptx_digest);
        return gpu_compilation_context;
      }
    }
  }
  CubinResult cubin_result = ptx_to_cubin(
      ptx, gpu_target.cuda_mgr, *executor->getAvailableDevicesToProcessQuery().begin());
  VLOG(1) << "GPU code compilation finished: " << timer_stop(compile_start) << " ms";
  if (use_persistent_cache) {
    const auto bytes = static_cast<const int8_t*>(cubin_result.cubin);
    cubin_result.cubin_storage.assign(bytes, bytes + cubin_result.cubin_size);
    write_gpu_cubin_cache(code_cache_key, gpu_target.cuda_mgr, cubin_result, ptx_digest);
  }
  auto gpu_compilation_context = std::make_shared<GpuCompilationContext>(
      std::move(cubin_result), wrapper_func->getName().str());
  gpu_compilation_context->createGpuDeviceCompilationContextForDevices(
      executor->getAvailableDevicesToProcessQuery(), gpu_target.cuda_mgr);
  return gpu_compilation_context;
#else
  return {};
#endif
}

std::shared_ptr<CompilationContext> Executor::optimizeAndCodegenGPU(
    llvm::Function* query_func,
    llvm::Function* multifrag_query_func,
    std::unordered_set<llvm::Function*>& live_funcs,
    const bool no_inline,
    const CudaMgr_Namespace::CudaMgr* cuda_mgr,
    const bool is_gpu_smem_used,
    std::string grouped_smem_callee_ir,
    const CompilationOptions& co) {
#ifdef HAVE_CUDA
  auto timer = DEBUG_TIMER(__func__);

  CHECK(cuda_mgr);
  CodeCacheKey key{serialize_llvm_object(query_func),
                   serialize_llvm_object(cgen_state_->row_func_)};
  if (cgen_state_->filter_func_) {
    key.push_back(serialize_llvm_object(cgen_state_->filter_func_));
  }
  for (const auto helper : cgen_state_->helper_functions_) {
    key.push_back(serialize_llvm_object(helper));
  }
  if (!grouped_smem_callee_ir.empty()) {
    key.push_back(std::move(grouped_smem_callee_ir));
  }
  auto cached_code = QueryEngine::getInstance()->gpu_code_accessor->get_value(key);
  if (cached_code) {
    cached_code->createGpuDeviceCompilationContextForDevices(
        getAvailableDevicesToProcessQuery(), cuda_mgr);
    return cached_code;
  }

  const auto compile_start = CodeGenerator::startGpuCompileTimerWithoutDiskCache();
  std::optional<CachedCubin> cached_cubin;
  if (can_use_persistent_gpu_cubin_cache(this)) {
    cached_cubin =
        read_gpu_cubin_cache(key, cuda_mgr, /*require_current_executable=*/true);
  }
  if (cached_cubin) {
    if (auto compilation_context =
            load_cached_cubin(*cached_cubin,
                              multifrag_query_func->getName().str(),
                              getAvailableDevicesToProcessQuery(),
                              cuda_mgr)) {
      QueryEngine::getInstance()->gpu_code_accessor->put(key, compilation_context);
      gpu_cubin_cache::executable_hits.fetch_add(1, std::memory_order_relaxed);
      return compilation_context;
    }
  }

  bool row_func_not_inlined = false;
  if (no_inline) {
    for (auto it = llvm::inst_begin(cgen_state_->row_func_),
              e = llvm::inst_end(cgen_state_->row_func_);
         it != e;
         ++it) {
      if (llvm::isa<llvm::CallInst>(*it)) {
        auto& get_gv_call = llvm::cast<llvm::CallInst>(*it);
        auto const func_name = CodegenUtil::getCalledFunctionName(get_gv_call);
        if (func_name &&
            (*func_name == "array_size" || *func_name == "linear_probabilistic_count" ||
             *func_name == "hll_probabilistic_count")) {
          mark_function_never_inline(cgen_state_->row_func_);
          row_func_not_inlined = true;
          break;
        }
      }
    }
  }

  initializeNVPTXBackend();
  CodeGenerator::GPUTarget gpu_target{
      nvptx_target_machine_.get(), cuda_mgr, cgen_state_.get(), row_func_not_inlined};
  std::shared_ptr<GpuCompilationContext> compilation_context;

  try {
    compilation_context = CodeGenerator::generateNativeGPUCode(this,
                                                               query_func,
                                                               multifrag_query_func,
                                                               live_funcs,
                                                               is_gpu_smem_used,
                                                               co,
                                                               gpu_target,
                                                               key,
                                                               compile_start);
  } catch (const gpu_cubin_cache::LoadOutOfMemory&) {
    throw;
  } catch (const CudaMgr_Namespace::CudaErrorException& cuda_error) {
    if (cuda_error.getStatus() == CUDA_ERROR_OUT_OF_MEMORY) {
      // Thrown if memory not able to be allocated on gpu
      // Retry once after evicting portion of code cache
      auto& code_cache_accessor = QueryEngine::getInstance()->gpu_code_accessor;
      auto const num_entries_to_evict =
          code_cache_accessor->computeNumEntriesToEvict(g_fraction_code_cache_to_evict);
      code_cache_accessor->evictEntries(num_entries_to_evict);
      compilation_context = CodeGenerator::generateNativeGPUCode(this,
                                                                 query_func,
                                                                 multifrag_query_func,
                                                                 live_funcs,
                                                                 is_gpu_smem_used,
                                                                 co,
                                                                 gpu_target,
                                                                 key,
                                                                 compile_start);
    } else {
      throw;
    }
  }
  QueryEngine::getInstance()->gpu_code_accessor->put(key, compilation_context);
  return std::dynamic_pointer_cast<CompilationContext>(compilation_context);
#else
  return nullptr;
#endif
}

std::string CodeGenerator::generatePTX(const std::string& cuda_llir,
                                       llvm::TargetMachine* nvptx_target_machine,
                                       llvm::LLVMContext& context) {
  auto timer = DEBUG_TIMER(__func__);
  auto mem_buff = llvm::MemoryBuffer::getMemBuffer(cuda_llir, "", false);

  llvm::SMDiagnostic parse_error;

  auto llvm_module = llvm::parseIR(mem_buff->getMemBufferRef(), parse_error, context);
  if (!llvm_module) {
    LOG(IR) << "CodeGenerator::generatePTX:NVVM IR:\n" << cuda_llir << "\nEnd of NNVM IR";
    throw_parseIR_error(parse_error, "generatePTX", /* is_gpu= */ true);
  }

  llvm::SmallString<256> code_str;
  llvm::raw_svector_ostream formatted_os(code_str);
  CHECK(nvptx_target_machine);
  {
    llvm::legacy::PassManager ptxgen_pm;
    llvm_module->setDataLayout(nvptx_target_machine->createDataLayout());

    nvptx_target_machine->addPassesToEmitFile(
        ptxgen_pm, formatted_os, nullptr, llvm::CGFT_AssemblyFile);
    ptxgen_pm.run(*llvm_module);
  }

  return std::string(code_str);
}

std::mutex CodeGenerator::initialize_nvptx_mutex_;

std::unique_ptr<llvm::TargetMachine> CodeGenerator::initializeNVPTXBackend(
    const CudaMgr_Namespace::NvidiaDeviceArch arch) {
  auto timer = DEBUG_TIMER(__func__);

  std::lock_guard<std::mutex> lock(initialize_nvptx_mutex_);

  llvm::InitializeAllTargets();
  llvm::InitializeAllTargetMCs();
  llvm::InitializeAllAsmPrinters();
  std::string err;
  auto target = llvm::TargetRegistry::lookupTarget("nvptx64", err);
  if (!target) {
    LOG(FATAL) << err;
  }
  return std::unique_ptr<llvm::TargetMachine>(
      target->createTargetMachine("nvptx64-nvidia-cuda",
                                  CudaMgr_Namespace::CudaMgr::deviceArchToSM(arch),
                                  "",
                                  llvm::TargetOptions(),
                                  llvm::Reloc::Static));
}

std::string Executor::generatePTX(const std::string& cuda_llir) const {
  return CodeGenerator::generatePTX(
      cuda_llir, nvptx_target_machine_.get(), cgen_state_->context_);
}

void Executor::initializeNVPTXBackend() const {
  if (nvptx_target_machine_) {
    return;
  }
  const auto arch = cudaMgr()->getDeviceArch();
  nvptx_target_machine_ = CodeGenerator::initializeNVPTXBackend(arch);
}

// A small number of runtime functions don't get through CgenState::emitCall. List them
// explicitly here and always clone their implementation from the runtime module.
constexpr std::array<std::string_view, 18> TARGET_RUNTIME_FUNCTIONS_FOR_MODULE_CLONING{
    {"query_stub_hoisted_literals",
     "multifrag_query_hoisted_literals",
     "query_stub",
     "multifrag_query",
     "fixed_width_int_decode",
     "fixed_width_unsigned_decode",
     "diff_fixed_width_int_decode",
     "fixed_width_double_decode",
     "fixed_width_float_decode",
     "fixed_width_small_date_decode",
     "record_error_code",
     "get_error_code",
     "pos_start_impl",
     "pos_step_impl",
     "group_buff_idx_impl",
     "init_shared_mem",
     "init_shared_mem_nop",
     "write_back_nop"}};
bool CodeGenerator::alwaysCloneRuntimeFunction(const llvm::Function* func) {
  auto const candidate_func_name = func->getName().str();
  return std::any_of(TARGET_RUNTIME_FUNCTIONS_FOR_MODULE_CLONING.begin(),
                     TARGET_RUNTIME_FUNCTIONS_FOR_MODULE_CLONING.end(),
                     [candidate_func_name](std::string_view func_name) {
                       return candidate_func_name == func_name;
                     });
}

std::unique_ptr<llvm::Module> read_llvm_module_from_bc_file(
    const std::string& bc_filename,
    llvm::LLVMContext& context) {
  llvm::SMDiagnostic err;

  auto buffer_or_error = llvm::MemoryBuffer::getFile(bc_filename);
  CHECK(!buffer_or_error.getError()) << "bc_filename=" << bc_filename;
  llvm::MemoryBuffer* buffer = buffer_or_error.get().get();

  auto owner = llvm::parseBitcodeFile(buffer->getMemBufferRef(), context);
  CHECK(!owner.takeError());
  CHECK(owner->get());
  return std::move(owner.get());
}

std::unique_ptr<llvm::Module> read_llvm_module_from_ir_file(
    const std::string& udf_ir_filename,
    llvm::LLVMContext& ctx,
    bool is_gpu = false) {
  llvm::SMDiagnostic parse_error;

  llvm::StringRef file_name_arg(udf_ir_filename);

  auto owner = llvm::parseIRFile(file_name_arg, parse_error, ctx);
  if (!owner) {
    throw_parseIR_error(parse_error, udf_ir_filename, is_gpu);
  }

  if (is_gpu) {
    llvm::Triple gpu_triple(owner->getTargetTriple());
    if (!gpu_triple.isNVPTX()) {
      LOG(WARNING)
          << "Expected triple nvptx64-nvidia-cuda for NVVM IR of loadtime UDFs but got "
          << gpu_triple.str() << ". Disabling the NVVM IR module.";
      return std::unique_ptr<llvm::Module>();
    }
  }
  return owner;
}

std::unique_ptr<llvm::Module> read_llvm_module_from_ir_string(
    const std::string& udf_ir_string,
    llvm::LLVMContext& ctx,
    bool is_gpu = false) {
  llvm::SMDiagnostic parse_error;

  auto buf = std::make_unique<llvm::MemoryBufferRef>(udf_ir_string,
                                                     "Runtime UDF/UDTF LLVM/NVVM IR");

  auto owner = llvm::parseIR(*buf, parse_error, ctx);
  if (!owner) {
    LOG(IR) << "read_llvm_module_from_ir_string:\n"
            << udf_ir_string << "\nEnd of LLVM/NVVM IR";
    throw_parseIR_error(parse_error, "", /* is_gpu= */ is_gpu);
  }

  if (is_gpu) {
    llvm::Triple gpu_triple(owner->getTargetTriple());
    if (!gpu_triple.isNVPTX()) {
      LOG(IR) << "read_llvm_module_from_ir_string:\n"
              << udf_ir_string << "\nEnd of NNVM IR";
      LOG(WARNING) << "Expected triple nvptx64-nvidia-cuda for NVVM IR but got "
                   << gpu_triple.str()
                   << ". Executing runtime UDF/UDTFs on GPU will be disabled.";
      return std::unique_ptr<llvm::Module>();
      ;
    }
  }
  return owner;
}

namespace {

void bind_pos_placeholders(const std::string& pos_fn_name,
                           const bool use_resume_param,
                           llvm::Function* query_func,
                           llvm::Module* llvm_module) {
  for (auto it = llvm::inst_begin(query_func), e = llvm::inst_end(query_func); it != e;
       ++it) {
    if (!llvm::isa<llvm::CallInst>(*it)) {
      continue;
    }
    auto& pos_call = llvm::cast<llvm::CallInst>(*it);
    auto const func_name = CodegenUtil::getCalledFunctionName(pos_call);
    if (func_name && *func_name == pos_fn_name) {
      if (use_resume_param) {
        auto* const row_index_resume = get_arg_by_name(query_func, "row_index_resume");
        llvm::ReplaceInstWithInst(
            &pos_call,
            llvm::CallInst::Create(llvm_module->getFunction(pos_fn_name + "_impl"),
                                   row_index_resume));
      } else {
        llvm::ReplaceInstWithInst(
            &pos_call,
            llvm::CallInst::Create(llvm_module->getFunction(pos_fn_name + "_impl")));
      }
      break;
    }
  }
}

void set_row_func_argnames(llvm::Function* row_func,
                           const size_t in_col_count,
                           const size_t agg_col_count,
                           const bool hoist_literals,
                           const bool use_dense_pos) {
  auto arg_it = row_func->arg_begin();

  if (agg_col_count) {
    for (size_t i = 0; i < agg_col_count; ++i) {
      arg_it->setName("out");
      ++arg_it;
    }
  } else {
    arg_it->setName("group_by_buff");
    ++arg_it;
    arg_it->setName("varlen_output_buff");
    ++arg_it;
    arg_it->setName("crt_matched");
    ++arg_it;
    arg_it->setName("total_matched");
    ++arg_it;
    arg_it->setName("old_total_matched");
    ++arg_it;
    arg_it->setName("max_matched");
    ++arg_it;
  }

  arg_it->setName("agg_init_val");
  ++arg_it;

  arg_it->setName("pos");
  ++arg_it;

  if (use_dense_pos) {
    arg_it->setName("dense_pos");
    ++arg_it;
  }

  arg_it->setName("frag_row_off");
  ++arg_it;

  arg_it->setName("frag_id");
  ++arg_it;

  arg_it->setName("num_rows_per_scan");
  ++arg_it;

  if (hoist_literals) {
    arg_it->setName("literals");
    ++arg_it;
  }

  for (size_t i = 0; i < in_col_count; ++i) {
    arg_it->setName("col_buf" + std::to_string(i));
    ++arg_it;
  }

  arg_it->setName("join_hash_tables");
  ++arg_it;
  arg_it->setName("row_func_mgr");
}

llvm::Function* create_row_function(const size_t in_col_count,
                                    const size_t agg_col_count,
                                    const bool hoist_literals,
                                    llvm::Module* llvm_module,
                                    llvm::LLVMContext& context,
                                    const bool use_dense_pos) {
  std::vector<llvm::Type*> row_process_arg_types;

  if (agg_col_count) {
    // output (aggregate) arguments
    for (size_t i = 0; i < agg_col_count; ++i) {
      row_process_arg_types.push_back(llvm::Type::getInt64PtrTy(context));
    }
  } else {
    // group by buffer
    row_process_arg_types.push_back(llvm::Type::getInt64PtrTy(context));
    // varlen output buffer
    row_process_arg_types.push_back(llvm::Type::getInt64PtrTy(context));
    // current match count
    row_process_arg_types.push_back(llvm::Type::getInt32PtrTy(context));
    // total match count passed from the caller
    row_process_arg_types.push_back(llvm::Type::getInt32PtrTy(context));
    // old total match count returned to the caller
    row_process_arg_types.push_back(llvm::Type::getInt32PtrTy(context));
    // max matched (total number of slots in the output buffer)
    row_process_arg_types.push_back(llvm::Type::getInt32PtrTy(context));
  }

  // aggregate init values
  row_process_arg_types.push_back(llvm::Type::getInt64PtrTy(context));

  // position argument
  row_process_arg_types.push_back(llvm::Type::getInt64Ty(context));

  if (use_dense_pos) {
    // Dense position argument, used by selected-row layouts.
    row_process_arg_types.push_back(llvm::Type::getInt64Ty(context));
  }

  // fragment row offset argument
  row_process_arg_types.push_back(llvm::Type::getInt64PtrTy(context));

  // fragment ids argument
  row_process_arg_types.push_back(llvm::Type::getInt32PtrTy(context));

  // number of rows for each scan
  row_process_arg_types.push_back(llvm::Type::getInt64PtrTy(context));

  // literals buffer argument
  if (hoist_literals) {
    row_process_arg_types.push_back(llvm::Type::getInt8PtrTy(context));
  }

  // column buffer arguments
  for (size_t i = 0; i < in_col_count; ++i) {
    row_process_arg_types.emplace_back(llvm::Type::getInt8PtrTy(context));
  }

  // join hash table argument
  row_process_arg_types.push_back(llvm::Type::getInt64PtrTy(context));

  // row function manager
  row_process_arg_types.push_back(llvm::Type::getInt8PtrTy(context));

  // generate the function
  auto ft =
      llvm::FunctionType::get(get_int_type(32, context), row_process_arg_types, false);

  auto row_func = llvm::Function::Create(
      ft, llvm::Function::ExternalLinkage, "row_func", llvm_module);

  // set the row function argument names; for debugging purposes only
  set_row_func_argnames(
      row_func, in_col_count, agg_col_count, hoist_literals, use_dense_pos);

  return row_func;
}

// Iterate through multifrag_query_func, replacing calls to query_fname with query_func.
void bind_query(llvm::Function* query_func,
                const std::string& query_fname,
                llvm::Function* multifrag_query_func,
                llvm::Module* llvm_module) {
  std::vector<llvm::CallInst*> query_stubs;
  for (auto it = llvm::inst_begin(multifrag_query_func),
            e = llvm::inst_end(multifrag_query_func);
       it != e;
       ++it) {
    if (!llvm::isa<llvm::CallInst>(*it)) {
      continue;
    }
    auto& query_call = llvm::cast<llvm::CallInst>(*it);
    auto const call_func_name = CodegenUtil::getCalledFunctionName(query_call);
    if (call_func_name && *call_func_name == query_fname) {
      query_stubs.push_back(&query_call);
    }
  }
  for (auto& S : query_stubs) {
    std::vector<llvm::Value*> args;
    for (size_t i = 0; i < S->getNumOperands() - 1; ++i) {
      args.push_back(S->getArgOperand(i));
    }
    llvm::ReplaceInstWithInst(S, llvm::CallInst::Create(query_func, args, ""));
  }
}

std::vector<std::string> get_agg_fnames(const std::vector<Analyzer::Expr*>& target_exprs,
                                        const bool is_group_by) {
  std::vector<std::string> result;
  for (size_t target_idx = 0, agg_col_idx = 0; target_idx < target_exprs.size();
       ++target_idx, ++agg_col_idx) {
    const auto target_expr = target_exprs[target_idx];
    CHECK(target_expr);
    const auto target_type_info = target_expr->get_type_info();
    const auto agg_expr = dynamic_cast<Analyzer::AggExpr*>(target_expr);
    const bool is_varlen =
        (target_type_info.is_string() &&
         target_type_info.get_compression() == kENCODING_NONE) ||
        target_type_info.is_array();  // TODO: should it use is_varlen_array() ?
    if (!agg_expr || agg_expr->get_aggtype() == kSAMPLE) {
      result.emplace_back(target_type_info.is_fp() ? "agg_id_double" : "agg_id");
      if (is_varlen) {
        result.emplace_back("agg_id");
      }
      if (target_type_info.is_geometry()) {
        result.emplace_back("agg_id");
        for (auto i = 2; i < 2 * target_type_info.get_physical_coord_cols(); ++i) {
          result.emplace_back("agg_id");
        }
      }
      continue;
    }
    const auto agg_type = agg_expr->get_aggtype();
    SQLTypeInfo agg_type_info;
    switch (agg_type) {
      case kCOUNT:
      case kCOUNT_IF:
        agg_type_info = target_type_info;
        break;
      default:
        agg_type_info = agg_expr->get_arg()->get_type_info();
        break;
    }
    switch (agg_type) {
      case kAVG: {
        if (!agg_type_info.is_integer() && !agg_type_info.is_decimal() &&
            !agg_type_info.is_fp()) {
          throw std::runtime_error("AVG is only valid on integer and floating point");
        }
        result.emplace_back((agg_type_info.is_integer() || agg_type_info.is_time())
                                ? "agg_sum"
                                : "agg_sum_double");
        result.emplace_back((agg_type_info.is_integer() || agg_type_info.is_time())
                                ? "agg_count"
                                : "agg_count_double");
        break;
      }
      case kMIN: {
        if (agg_type_info.is_string() || agg_type_info.is_array() ||
            agg_type_info.is_geometry()) {
          throw std::runtime_error(
              "MIN on strings, arrays or geospatial types not supported yet");
        }
        result.emplace_back((agg_type_info.is_integer() || agg_type_info.is_time())
                                ? "agg_min"
                                : "agg_min_double");
        break;
      }
      case kMAX: {
        if (agg_type_info.is_string() || agg_type_info.is_array() ||
            agg_type_info.is_geometry()) {
          throw std::runtime_error(
              "MAX on strings, arrays or geospatial types not supported yet");
        }
        result.emplace_back((agg_type_info.is_integer() || agg_type_info.is_time())
                                ? "agg_max"
                                : "agg_max_double");
        break;
      }
      case kSUM:
      case kSUM_IF: {
        if (!agg_type_info.is_integer() && !agg_type_info.is_decimal() &&
            !agg_type_info.is_fp()) {
          throw std::runtime_error(
              "SUM and SUM_IF is only valid on integer and floating point");
        }
        std::string func_name = (agg_type_info.is_integer() || agg_type_info.is_time())
                                    ? "agg_sum"
                                    : "agg_sum_double";
        if (agg_type == kSUM_IF) {
          func_name += "_if";
        }
        result.emplace_back(func_name);
        break;
      }
      case kCOUNT:
        result.emplace_back(agg_expr->get_is_distinct() ? "agg_count_distinct"
                                                        : "agg_count");
        break;
      case kCOUNT_IF:
        result.emplace_back("agg_count_if");
        break;
      case kSINGLE_VALUE: {
        result.emplace_back(agg_type_info.is_fp() ? "agg_id_double" : "agg_id");
        break;
      }
      case kSAMPLE: {
        // Note that varlen SAMPLE arguments are handled separately above
        result.emplace_back(agg_type_info.is_fp() ? "agg_id_double" : "agg_id");
        break;
      }
      case kAPPROX_COUNT_DISTINCT:
        result.emplace_back("agg_approximate_count_distinct");
        break;
      case kAPPROX_QUANTILE:
        result.emplace_back("agg_approx_quantile");
        break;
      case kMODE:
        result.emplace_back("agg_mode_func");
        break;
      default:
        UNREACHABLE() << "Usupported agg_type: " << agg_type;
    }
  }
  return result;
}

}  // namespace

void Executor::addUdfIrToModule(const std::string& udf_ir_filename,
                                const bool is_cuda_ir) {
  Executor::extension_module_sources[is_cuda_ir
                                         ? Executor::ExtModuleKinds::udf_gpu_module
                                         : Executor::ExtModuleKinds::udf_cpu_module] =
      udf_ir_filename;
}

std::unordered_set<llvm::Function*> CodeGenerator::markDeadRuntimeFuncs(
    llvm::Module& llvm_module,
    const std::vector<llvm::Function*>& roots,
    const std::vector<llvm::Function*>& leaves) {
  auto timer = DEBUG_TIMER(__func__);
  std::unordered_set<llvm::Function*> live_funcs;
  live_funcs.insert(roots.begin(), roots.end());
  live_funcs.insert(leaves.begin(), leaves.end());

  if (auto F = llvm_module.getFunction("init_shared_mem_nop")) {
    live_funcs.insert(F);
  }
  if (auto F = llvm_module.getFunction("write_back_nop")) {
    live_funcs.insert(F);
  }

  for (const llvm::Function* F : roots) {
    for (const llvm::BasicBlock& BB : *F) {
      for (const llvm::Instruction& I : BB) {
        if (const llvm::CallInst* CI = llvm::dyn_cast<const llvm::CallInst>(&I)) {
          live_funcs.insert(CI->getCalledFunction());
        }
      }
    }
  }

  for (llvm::Function& F : llvm_module) {
    if (!live_funcs.count(&F) && !F.isDeclaration()) {
      F.setLinkage(llvm::GlobalValue::InternalLinkage);
    }
  }

  return live_funcs;
}

namespace {
// searches for a particular variable within a specific basic block (or all if bb_name is
// empty)
template <typename InstType>
llvm::Value* find_variable_in_basic_block(llvm::Function* func,
                                          std::string bb_name,
                                          std::string variable_name) {
  llvm::Value* result = nullptr;
  if (func == nullptr || variable_name.empty()) {
    return result;
  }
  bool is_found = false;
  for (auto bb_it = func->begin(); bb_it != func->end() && !is_found; ++bb_it) {
    if (!bb_name.empty() && bb_it->getName() != bb_name) {
      continue;
    }
    for (auto inst_it = bb_it->begin(); inst_it != bb_it->end(); inst_it++) {
      if (llvm::isa<InstType>(*inst_it)) {
        if (inst_it->getName() == variable_name) {
          result = &*inst_it;
          is_found = true;
          break;
        }
      }
    }
  }
  return result;
}
};  // namespace

void Executor::createErrorCheckControlFlow(
    llvm::Function* query_func,
    bool run_with_dynamic_watchdog,
    bool run_with_allowing_runtime_interrupt,
    const std::vector<JoinLoop>& join_loops,
    ExecutorDeviceType device_type,
    const std::vector<InputTableInfo>& input_table_infos) {
  AUTOMATIC_IR_METADATA(cgen_state_.get());

  // check whether the row processing was successful; currently, it can
  // fail by running out of group by buffer slots

  if (run_with_dynamic_watchdog && run_with_allowing_runtime_interrupt) {
    // when both dynamic watchdog and runtime interrupt turns on
    // we use dynamic watchdog
    run_with_allowing_runtime_interrupt = false;
  }

  {
    // disable injecting query interrupt checker if the session info is invalid
    heavyai::shared_lock<heavyai::shared_mutex> session_read_lock(
        executor_session_mutex_);
    if (current_query_session_.empty()) {
      run_with_allowing_runtime_interrupt = false;
    }
  }

  llvm::Value* row_count = nullptr;
  if ((run_with_dynamic_watchdog || run_with_allowing_runtime_interrupt) &&
      device_type == ExecutorDeviceType::GPU) {
    row_count =
        find_variable_in_basic_block<llvm::LoadInst>(query_func, ".entry", "row_count");
  }

  bool done_splitting = false;
  for (auto bb_it = query_func->begin(); bb_it != query_func->end() && !done_splitting;
       ++bb_it) {
    llvm::Value* pos = nullptr;
    for (auto inst_it = bb_it->begin(); inst_it != bb_it->end(); ++inst_it) {
      if ((run_with_dynamic_watchdog || run_with_allowing_runtime_interrupt) &&
          llvm::isa<llvm::PHINode>(*inst_it)) {
        if (inst_it->getName() == "pos") {
          pos = &*inst_it;
        }
        continue;
      }
      if (!llvm::isa<llvm::CallInst>(*inst_it)) {
        continue;
      }
      auto& row_func_call = llvm::cast<llvm::CallInst>(*inst_it);
      auto const row_func_name = CodegenUtil::getCalledFunctionName(row_func_call);
      if (row_func_name && *row_func_name == "row_process") {
        auto next_inst_it = inst_it;
        ++next_inst_it;
        auto new_bb = bb_it->splitBasicBlock(next_inst_it);
        auto& br_instr = bb_it->back();
        llvm::IRBuilder<> ir_builder(&br_instr);
        llvm::Value* err_lv = &*inst_it;
        if (run_with_dynamic_watchdog) {
          CHECK(pos);
          llvm::Value* call_watchdog_lv = nullptr;
          llvm::Value* watchdog_critical_edge_lv = nullptr;
          if (device_type == ExecutorDeviceType::GPU) {
            // Full blocks use the block-synchronous watchdog. The final partial block
            // uses a warp-synchronous path that is safe when the row-count boundary has
            // made some lanes inactive.
            CHECK(row_count);
            auto crit_edge_rem =
                (blockSize() & (blockSize() - 1))
                    ? ir_builder.CreateSRem(
                          row_count,
                          cgen_state_->llInt(static_cast<int64_t>(blockSize())))
                    : ir_builder.CreateAnd(
                          row_count,
                          cgen_state_->llInt(static_cast<int64_t>(blockSize() - 1)));
            auto crit_edge_threshold = ir_builder.CreateSub(row_count, crit_edge_rem);
            crit_edge_threshold->setName("crit_edge_threshold");
            watchdog_critical_edge_lv =
                ir_builder.CreateICmp(llvm::ICmpInst::ICMP_SGE, pos, crit_edge_threshold);
            call_watchdog_lv = cgen_state_->llBool(true);
          } else {
            // CPU path: run watchdog for every 64th row
            auto dw_predicate = ir_builder.CreateAnd(pos, uint64_t(0x3f));
            call_watchdog_lv = ir_builder.CreateICmp(
                llvm::ICmpInst::ICMP_EQ, dw_predicate, cgen_state_->llInt(int64_t(0LL)));
          }
          CHECK(call_watchdog_lv);
          auto error_check_bb = bb_it->splitBasicBlock(
              llvm::BasicBlock::iterator(br_instr), ".error_check");
          auto& watchdog_br_instr = bb_it->back();

          auto watchdog_check_bb = llvm::BasicBlock::Create(
              cgen_state_->context_, ".watchdog_check", query_func, error_check_bb);
          llvm::IRBuilder<> watchdog_ir_builder(watchdog_check_bb);
          llvm::Value* detected_timeout = nullptr;
          if (device_type == ExecutorDeviceType::GPU) {
            CHECK(watchdog_critical_edge_lv);
            auto watchdog_with_critical_edge = cgen_state_->module_->getOrInsertFunction(
                "dynamic_watchdog_with_critical_edge",
                llvm::FunctionType::get(llvm::Type::getInt1Ty(cgen_state_->context_),
                                        {llvm::Type::getInt1Ty(cgen_state_->context_)},
                                        false));
            detected_timeout = watchdog_ir_builder.CreateCall(
                watchdog_with_critical_edge, {watchdog_critical_edge_lv});
          } else {
            detected_timeout = watchdog_ir_builder.CreateCall(
                cgen_state_->module_->getFunction("dynamic_watchdog"), {});
          }
          auto timeout_err_lv = watchdog_ir_builder.CreateSelect(
              detected_timeout,
              cgen_state_->llInt(int32_t(ErrorCode::OUT_OF_TIME)),
              err_lv);
          watchdog_ir_builder.CreateBr(error_check_bb);

          llvm::ReplaceInstWithInst(
              &watchdog_br_instr,
              llvm::BranchInst::Create(
                  watchdog_check_bb, error_check_bb, call_watchdog_lv));
          ir_builder.SetInsertPoint(&br_instr);
          auto unified_err_lv = ir_builder.CreatePHI(err_lv->getType(), 2);

          unified_err_lv->addIncoming(timeout_err_lv, watchdog_check_bb);
          unified_err_lv->addIncoming(err_lv, &*bb_it);
          err_lv = unified_err_lv;
        } else if (run_with_allowing_runtime_interrupt) {
          CHECK(pos);
          llvm::Value* call_check_interrupt_lv{nullptr};
          llvm::Value* interrupt_err_lv{nullptr};
          llvm::BasicBlock* error_check_bb{nullptr};
          llvm::BasicBlock* interrupt_check_bb{nullptr};
          llvm::Instruction* check_interrupt_br_instr{nullptr};

          auto has_loop_join = std::any_of(
              join_loops.begin(), join_loops.end(), [](const JoinLoop& join_loop) {
                return join_loop.isNestedLoopJoin();
              });
          auto codegen_interrupt_checker = [&]() {
            error_check_bb = bb_it->splitBasicBlock(llvm::BasicBlock::iterator(br_instr),
                                                    ".error_check");
            check_interrupt_br_instr = &bb_it->back();

            interrupt_check_bb = llvm::BasicBlock::Create(
                cgen_state_->context_, ".interrupt_check", query_func, error_check_bb);
            llvm::IRBuilder<> interrupt_checker_ir_builder(interrupt_check_bb);
            auto detected_interrupt = interrupt_checker_ir_builder.CreateCall(
                cgen_state_->module_->getFunction("check_interrupt"), {});
            interrupt_err_lv = interrupt_checker_ir_builder.CreateSelect(
                detected_interrupt,
                cgen_state_->llInt(int32_t(ErrorCode::INTERRUPTED)),
                err_lv);
            interrupt_checker_ir_builder.CreateBr(error_check_bb);
          };
          if (has_loop_join) {
            codegen_interrupt_checker();
            CHECK(interrupt_check_bb);
            CHECK(check_interrupt_br_instr);
            llvm::ReplaceInstWithInst(check_interrupt_br_instr,
                                      llvm::BranchInst::Create(interrupt_check_bb));
            ir_builder.SetInsertPoint(&br_instr);
            err_lv = interrupt_err_lv;
          } else {
            if (device_type == ExecutorDeviceType::GPU) {
              // approximate how many times the %pos variable
              // is increased --> the number of iteration
              // here we calculate the # bit shift by considering grid/block/fragment
              // sizes since if we use the fixed one (i.e., per 64-th increment) some CUDA
              // threads cannot enter the interrupt checking block depending on the
              // fragment size --> a thread may not take care of 64 threads if an outer
              // table is not sufficiently large, and so cannot be interrupted
              int32_t num_shift_by_gridDim = shared::getExpOfTwo(gridSize());
              int32_t num_shift_by_blockDim = shared::getExpOfTwo(blockSize());
              int64_t total_num_shift = num_shift_by_gridDim + num_shift_by_blockDim;
              uint64_t interrupt_checking_freq = 32;
              auto freq_control_knob = g_running_query_interrupt_freq;
              CHECK_GT(freq_control_knob, 0);
              CHECK_LE(freq_control_knob, 1.0);
              if (!input_table_infos.empty()) {
                const auto& outer_table_info = *input_table_infos.begin();
                auto num_outer_table_tuples =
                    outer_table_info.info.getFragmentNumTuplesUpperBound();
                if (num_outer_table_tuples > 0) {
                  // gridSize * blockSize --> pos_step (idx of the next row per thread)
                  // we additionally multiply two to pos_step since the number of
                  // dispatched blocks are double of the gridSize
                  // # tuples (of fragment) / pos_step --> maximum # increment (K)
                  // also we multiply 1 / freq_control_knob to K to control the frequency
                  // So, needs to check the interrupt status more frequently? make K
                  // smaller
                  auto max_inc = uint64_t(
                      floor(num_outer_table_tuples / (gridSize() * blockSize() * 2)));
                  if (max_inc < 2) {
                    // too small `max_inc`, so this correction is necessary to make
                    // `interrupt_checking_freq` be valid (i.e., larger than zero)
                    max_inc = 2;
                  }
                  auto calibrated_inc =
                      uint64_t(floor(max_inc * (1 - freq_control_knob)));
                  interrupt_checking_freq =
                      uint64_t(pow(2, shared::getExpOfTwo(calibrated_inc)));
                  // add the coverage when interrupt_checking_freq > K
                  // if so, some threads still cannot be branched to the interrupt checker
                  // so we manually use smaller but close to the max_inc as freq
                  if (interrupt_checking_freq > max_inc) {
                    interrupt_checking_freq = max_inc / 2;
                  }
                  if (interrupt_checking_freq < 8) {
                    // such small freq incurs too frequent interrupt status checking,
                    // so we fixup to the minimum freq value at some reasonable degree
                    interrupt_checking_freq = 8;
                  }
                }
              }
              VLOG(1) << "Set the running query interrupt checking frequency: "
                      << interrupt_checking_freq;
              // check the interrupt flag for every interrupt_checking_freq-th iteration
              llvm::Value* pos_shifted_per_iteration =
                  ir_builder.CreateLShr(pos, cgen_state_->llInt(total_num_shift));
              auto interrupt_predicate = ir_builder.CreateAnd(pos_shifted_per_iteration,
                                                              interrupt_checking_freq);
              call_check_interrupt_lv =
                  ir_builder.CreateICmp(llvm::ICmpInst::ICMP_EQ,
                                        interrupt_predicate,
                                        cgen_state_->llInt(int64_t(0LL)));
            } else {
              // CPU path: run interrupt checker for every 64th row
              auto interrupt_predicate = ir_builder.CreateAnd(pos, uint64_t(0x3f));
              call_check_interrupt_lv =
                  ir_builder.CreateICmp(llvm::ICmpInst::ICMP_EQ,
                                        interrupt_predicate,
                                        cgen_state_->llInt(int64_t(0LL)));
            }
            codegen_interrupt_checker();
            CHECK(call_check_interrupt_lv);
            CHECK(interrupt_err_lv);
            CHECK(interrupt_check_bb);
            CHECK(error_check_bb);
            CHECK(check_interrupt_br_instr);
            llvm::ReplaceInstWithInst(
                check_interrupt_br_instr,
                llvm::BranchInst::Create(
                    interrupt_check_bb, error_check_bb, call_check_interrupt_lv));
            ir_builder.SetInsertPoint(&br_instr);
            auto unified_err_lv = ir_builder.CreatePHI(err_lv->getType(), 2);

            unified_err_lv->addIncoming(interrupt_err_lv, interrupt_check_bb);
            unified_err_lv->addIncoming(err_lv, &*bb_it);
            err_lv = unified_err_lv;
          }
        }
        auto has_error = ir_builder.CreateICmpNE(err_lv, cgen_state_->llInt(int32_t(0)));
        auto error_bb = llvm::BasicBlock::Create(
            cgen_state_->context_, ".record_error", query_func, new_bb);
        llvm::IRBuilder<> error_builder(error_bb);
        error_builder.CreateCall(cgen_state_->module_->getFunction("record_error_code"),
                                 {err_lv, get_arg_by_name(query_func, "error_code")});
        if (device_type == ExecutorDeviceType::GPU && run_with_dynamic_watchdog) {
          // Record ordinary row errors, but keep the lane participating in the
          // watchdog's barriers. Only a coordinated timeout can exit early.
          auto exit_bb = llvm::BasicBlock::Create(
              cgen_state_->context_, ".error_exit", query_func, new_bb);
          auto timed_out = error_builder.CreateICmpEQ(
              err_lv, cgen_state_->llInt(int32_t(ErrorCode::OUT_OF_TIME)));
          error_builder.CreateCondBr(timed_out, exit_bb, new_bb);
          error_builder.SetInsertPoint(exit_bb);
        }
        error_builder.CreateRetVoid();
        llvm::ReplaceInstWithInst(&br_instr,
                                  llvm::BranchInst::Create(error_bb, new_bb, has_error));
        done_splitting = true;
        break;
      }
    }
  }
  CHECK(done_splitting);
}

void Executor::AutoTrackBuffersInRuntimeIR() {
  llvm::Module* M = cgen_state_->module_;
  if (M->getFunction("allocate_varlen_buffer") == nullptr) {
    return;
  }

  // read metadata
  bool should_track = false;
  auto* flag = M->getModuleFlag("manage_memory_buffer");
  if (auto* cnt = llvm::mdconst::extract_or_null<llvm::ConstantInt>(flag)) {
    if (cnt->getZExtValue() == 1) {
      should_track = true;
    }
  }

  if (!should_track) {
    // metadata is not present
    return;
  }

  LOG(INFO) << "Found 'manage_memory_buffer' metadata.";
  llvm::SmallVector<llvm::CallInst*, 4> calls_to_analyze;

  for (llvm::Function& F : *M) {
    for (llvm::BasicBlock& BB : F) {
      for (llvm::Instruction& I : BB) {
        if (llvm::CallInst* CI = llvm::dyn_cast<llvm::CallInst>(&I)) {
          // Keep track of calls to "allocate_varlen_buffer" for later processing
          auto const called_func_name = CodegenUtil::getCalledFunctionName(*CI);
          if (called_func_name && *called_func_name == "allocate_varlen_buffer") {
            calls_to_analyze.push_back(CI);
          }
        }
      }
    }
  }

  // for each call to "allocate_varlen_buffer", check if there's a corresponding
  // call to "register_buffer_with_executor_rsm". If not, add a call to it
  llvm::IRBuilder<> Builder(cgen_state_->context_);
  auto i64 = get_int_type(64, cgen_state_->context_);
  auto i8p = get_int_ptr_type(8, cgen_state_->context_);
  auto void_ = llvm::Type::getVoidTy(cgen_state_->context_);
  llvm::FunctionType* fnty = llvm::FunctionType::get(void_, {i64, i8p}, false);
  llvm::FunctionCallee register_buffer_fn =
      M->getOrInsertFunction("register_buffer_with_executor_rsm", fnty, {});

  int64_t executor_addr = reinterpret_cast<int64_t>(this);
  for (llvm::CallInst* CI : calls_to_analyze) {
    bool found = false;
    // for each user of the function, check if its a callinst
    // and if the callinst is calling "register_buffer_with_executor_rsm"
    // if no such instruction exist, add one registering the buffer
    for (llvm::User* U : CI->users()) {
      if (llvm::CallInst* call = llvm::dyn_cast<llvm::CallInst>(U)) {
        auto const func_name = CodegenUtil::getCalledFunctionName(*call);
        if (func_name && *func_name == "register_buffer_with_executor_rsm") {
          found = true;
          break;
        }
      }
    }
    if (!found) {
      Builder.SetInsertPoint(CI->getNextNode());
      Builder.CreateCall(register_buffer_fn,
                         {ll_int(executor_addr, cgen_state_->context_), CI});
    }
  }
}

std::vector<llvm::Value*> Executor::inlineHoistedLiterals() {
  AUTOMATIC_IR_METADATA(cgen_state_.get());

  std::vector<llvm::Value*> hoisted_literals;

  // row_func_ is using literals whose defs have been hoisted up to the query_func_,
  // extend row_func_ signature to include extra args to pass these literal values.
  std::vector<llvm::Type*> row_process_arg_types;

  for (llvm::Function::arg_iterator I = cgen_state_->row_func_->arg_begin(),
                                    E = cgen_state_->row_func_->arg_end();
       I != E;
       ++I) {
    row_process_arg_types.push_back(I->getType());
  }

  for (auto& element : cgen_state_->query_func_literal_loads_) {
    for (auto value : element.second) {
      row_process_arg_types.push_back(value->getType());
    }
  }

  auto ft = llvm::FunctionType::get(
      get_int_type(32, cgen_state_->context_), row_process_arg_types, false);
  auto row_func_with_hoisted_literals =
      llvm::Function::Create(ft,
                             llvm::Function::ExternalLinkage,
                             "row_func_hoisted_literals",
                             cgen_state_->row_func_->getParent());

  auto row_func_arg_it = row_func_with_hoisted_literals->arg_begin();
  for (llvm::Function::arg_iterator I = cgen_state_->row_func_->arg_begin(),
                                    E = cgen_state_->row_func_->arg_end();
       I != E;
       ++I) {
    if (I->hasName()) {
      row_func_arg_it->setName(I->getName());
    }
    ++row_func_arg_it;
  }

  decltype(row_func_with_hoisted_literals) filter_func_with_hoisted_literals{nullptr};
  decltype(row_func_arg_it) filter_func_arg_it{nullptr};
  if (cgen_state_->filter_func_) {
    // filter_func_ is using literals whose defs have been hoisted up to the row_func_,
    // extend filter_func_ signature to include extra args to pass these literal values.
    std::vector<llvm::Type*> filter_func_arg_types;

    for (llvm::Function::arg_iterator I = cgen_state_->filter_func_->arg_begin(),
                                      E = cgen_state_->filter_func_->arg_end();
         I != E;
         ++I) {
      filter_func_arg_types.push_back(I->getType());
    }

    for (auto& element : cgen_state_->query_func_literal_loads_) {
      for (auto value : element.second) {
        filter_func_arg_types.push_back(value->getType());
      }
    }

    auto ft2 = llvm::FunctionType::get(
        get_int_type(32, cgen_state_->context_), filter_func_arg_types, false);
    filter_func_with_hoisted_literals =
        llvm::Function::Create(ft2,
                               llvm::Function::ExternalLinkage,
                               "filter_func_hoisted_literals",
                               cgen_state_->filter_func_->getParent());

    filter_func_arg_it = filter_func_with_hoisted_literals->arg_begin();
    for (llvm::Function::arg_iterator I = cgen_state_->filter_func_->arg_begin(),
                                      E = cgen_state_->filter_func_->arg_end();
         I != E;
         ++I) {
      if (I->hasName()) {
        filter_func_arg_it->setName(I->getName());
      }
      ++filter_func_arg_it;
    }
  }

  std::unordered_map<int, std::vector<llvm::Value*>>
      query_func_literal_loads_function_arguments,
      query_func_literal_loads_function_arguments2;

  for (auto& element : cgen_state_->query_func_literal_loads_) {
    std::vector<llvm::Value*> argument_values, argument_values2;

    for (auto value : element.second) {
      hoisted_literals.push_back(value);
      argument_values.push_back(&*row_func_arg_it);
      if (cgen_state_->filter_func_) {
        argument_values2.push_back(&*filter_func_arg_it);
        cgen_state_->filter_func_args_[&*row_func_arg_it] = &*filter_func_arg_it;
      }
      if (value->hasName()) {
        row_func_arg_it->setName("arg_" + value->getName());
        if (cgen_state_->filter_func_) {
          filter_func_arg_it->getContext();
          filter_func_arg_it->setName("arg_" + value->getName());
        }
      }
      ++row_func_arg_it;
      ++filter_func_arg_it;
    }

    query_func_literal_loads_function_arguments[element.first] = argument_values;
    query_func_literal_loads_function_arguments2[element.first] = argument_values2;
  }

  // copy the row_func function body over
  // see
  // https://stackoverflow.com/questions/12864106/move-function-body-avoiding-full-cloning/18751365
#if LLVM_VERSION_MAJOR >= 16
  row_func_with_hoisted_literals->splice(row_func_with_hoisted_literals->begin(),
                                         cgen_state_->row_func_);
#else
  row_func_with_hoisted_literals->getBasicBlockList().splice(
      row_func_with_hoisted_literals->begin(),
      cgen_state_->row_func_->getBasicBlockList());
#endif

  // also replace row_func arguments with the arguments from row_func_hoisted_literals
  for (llvm::Function::arg_iterator I = cgen_state_->row_func_->arg_begin(),
                                    E = cgen_state_->row_func_->arg_end(),
                                    I2 = row_func_with_hoisted_literals->arg_begin();
       I != E;
       ++I) {
    I->replaceAllUsesWith(&*I2);
    I2->takeName(&*I);
    cgen_state_->filter_func_args_.replace(&*I, &*I2);
    ++I2;
  }

  cgen_state_->row_func_ = row_func_with_hoisted_literals;

  // and finally replace  literal placeholders
  std::vector<llvm::Instruction*> placeholders;
  std::string prefix("__placeholder__literal_");
  for (auto it = llvm::inst_begin(row_func_with_hoisted_literals),
            e = llvm::inst_end(row_func_with_hoisted_literals);
       it != e;
       ++it) {
    if (it->hasName() && it->getName().startswith(prefix)) {
      auto offset_and_index_entry =
          cgen_state_->row_func_hoisted_literals_.find(llvm::dyn_cast<llvm::Value>(&*it));
      CHECK(offset_and_index_entry != cgen_state_->row_func_hoisted_literals_.end());

      int lit_off = offset_and_index_entry->second.offset_in_literal_buffer;
      int lit_idx = offset_and_index_entry->second.index_of_literal_load;

      it->replaceAllUsesWith(
          query_func_literal_loads_function_arguments[lit_off][lit_idx]);
      placeholders.push_back(&*it);
    }
  }
  for (auto placeholder : placeholders) {
    placeholder->removeFromParent();
  }

  if (cgen_state_->filter_func_) {
    // copy the filter_func function body over
    // see
    // https://stackoverflow.com/questions/12864106/move-function-body-avoiding-full-cloning/18751365
#if LLVM_VERSION_MAJOR >= 16
    filter_func_with_hoisted_literals->splice(filter_func_with_hoisted_literals->begin(),
                                              cgen_state_->filter_func_);
#else
    filter_func_with_hoisted_literals->getBasicBlockList().splice(
        filter_func_with_hoisted_literals->begin(),
        cgen_state_->filter_func_->getBasicBlockList());
#endif
    // also replace filter_func arguments with the arguments from
    // filter_func_hoisted_literals
    for (llvm::Function::arg_iterator I = cgen_state_->filter_func_->arg_begin(),
                                      E = cgen_state_->filter_func_->arg_end(),
                                      I2 = filter_func_with_hoisted_literals->arg_begin();
         I != E;
         ++I) {
      I->replaceAllUsesWith(&*I2);
      I2->takeName(&*I);
      ++I2;
    }

    cgen_state_->filter_func_ = filter_func_with_hoisted_literals;

    // and finally replace  literal placeholders
    std::vector<llvm::Instruction*> placeholders;
    std::string prefix("__placeholder__literal_");
    for (auto it = llvm::inst_begin(filter_func_with_hoisted_literals),
              e = llvm::inst_end(filter_func_with_hoisted_literals);
         it != e;
         ++it) {
      if (it->hasName() && it->getName().startswith(prefix)) {
        auto offset_and_index_entry = cgen_state_->row_func_hoisted_literals_.find(
            llvm::dyn_cast<llvm::Value>(&*it));
        CHECK(offset_and_index_entry != cgen_state_->row_func_hoisted_literals_.end());

        int lit_off = offset_and_index_entry->second.offset_in_literal_buffer;
        int lit_idx = offset_and_index_entry->second.index_of_literal_load;

        it->replaceAllUsesWith(
            query_func_literal_loads_function_arguments2[lit_off][lit_idx]);
        placeholders.push_back(&*it);
      }
    }
    for (auto placeholder : placeholders) {
      placeholder->removeFromParent();
    }
  }

  return hoisted_literals;
}

namespace {

size_t get_shared_memory_size(const bool shared_mem_used,
                              const QueryMemoryDescriptor* query_mem_desc_ptr) {
  return shared_mem_used
             ? (query_mem_desc_ptr->getRowSize() * query_mem_desc_ptr->getEntryCount())
             : 0;
}

bool has_count_expr(RelAlgExecutionUnit const& ra_exe_unit) {
  for (auto const expr : ra_exe_unit.target_exprs) {
    if (auto const agg_expr = dynamic_cast<Analyzer::AggExpr*>(expr)) {
      if (shared::is_any<SQLAgg::kCOUNT, SQLAgg::kCOUNT_IF>(agg_expr->get_aggtype())) {
        return true;
      }
    }
  }
  return false;
}

class CaseExprDetector : public ScalarExprVisitor<bool> {
 public:
  CaseExprDetector() : detect_case_expr_(false) {}

  bool detectCaseExpr(const Analyzer::Expr* expr) const {
    visit(expr);
    return detect_case_expr_;
  }

 protected:
  bool visitCaseExpr(const Analyzer::CaseExpr*) const override {
    detect_case_expr_ = true;
    return true;
  }

 private:
  mutable bool detect_case_expr_;
};

bool has_case_expr_within_groupby_expr(RelAlgExecutionUnit const& ra_exe_unit) {
  if (ra_exe_unit.groupby_exprs.empty() || !ra_exe_unit.groupby_exprs.front()) {
    return false;
  }
  CaseExprDetector detector;
  for (auto expr : ra_exe_unit.groupby_exprs) {
    if (detector.detectCaseExpr(expr.get())) {
      return true;
    }
  }
  return false;
}

using ColVarSet =
    std::set<const Analyzer::ColumnVar*,
             bool (*)(const Analyzer::ColumnVar*, const Analyzer::ColumnVar*)>;

ColVarSet make_colvar_set() {
  return ColVarSet(Analyzer::ColumnVar::colvar_comp);
}

void collect_colvars(const Analyzer::Expr* expr,
                     ColVarSet& colvar_set,
                     const bool include_agg) {
  if (expr) {
    expr->collect_column_var(colvar_set, include_agg);
  }
}

void collect_colvars(const std::list<std::shared_ptr<Analyzer::Expr>>& exprs,
                     ColVarSet& colvar_set,
                     const bool include_agg) {
  for (const auto& expr : exprs) {
    collect_colvars(expr.get(), colvar_set, include_agg);
  }
}

bool is_fixed_width_real_table_column(const Analyzer::ColumnVar* col_var,
                                      const shared::TableKey& table_key) {
  if (!col_var) {
    return false;
  }
  const auto& column_key = col_var->getColumnKey();
  if (column_key.db_id != table_key.db_id || column_key.table_id != table_key.table_id) {
    return false;
  }
  const auto cd = get_column_descriptor_maybe(column_key);
  if (!cd || cd->isVirtualCol) {
    return false;
  }
  const auto& ti = cd->columnType;
  return !ti.is_array() && !ti.is_geometry() && !ti.is_varlen() && !ti.usesFlatBuffer() &&
         !ti.is_string() && ti.get_size() > 0;
}

const Analyzer::ColumnVar* simple_qual_column_operand(const Analyzer::Expr* expr) {
  // The CPU selector compares physical column values directly. Cast semantics must
  // remain in the generated query, so casted predicates use the ordinary GPU path.
  return dynamic_cast<const Analyzer::ColumnVar*>(expr);
}

bool is_selected_dense_supported_simple_qual(const Analyzer::Expr* expr,
                                             const shared::TableKey& table_key) {
  const auto comp_expr = dynamic_cast<const Analyzer::BinOper*>(expr);
  if (!comp_expr) {
    return false;
  }
  switch (comp_expr->get_optype()) {
    case kGE:
    case kGT:
    case kLE:
    case kLT:
    case kEQ:
      break;
    default:
      return false;
  }
  const auto lhs_col = simple_qual_column_operand(comp_expr->get_left_operand());
  if (!lhs_col || !is_fixed_width_real_table_column(lhs_col, table_key) ||
      lhs_col->get_rte_idx() != 0) {
    return false;
  }
  const auto rhs_const =
      dynamic_cast<const Analyzer::Constant*>(comp_expr->get_right_operand());
  if (!rhs_const) {
    return false;
  }
  const auto& lhs_ti = lhs_col->get_type_info();
  return lhs_ti.is_integer() || lhs_ti.is_decimal() || lhs_ti.is_time() || lhs_ti.is_fp();
}

bool can_use_gpu_selected_dense_aggregate_payload_fetch(
    const RelAlgExecutionUnit& ra_exe_unit,
    const CompilationOptions& co) {
  if (!g_enable_gpu_selected_dense_aggregate_payload_fetch ||
      g_enable_gpu_aggregate_payload_host_mapping ||
      co.device_type != ExecutorDeviceType::GPU) {
    return false;
  }
  const bool has_groupby =
      ra_exe_unit.groupby_exprs.size() > 1 ||
      (ra_exe_unit.groupby_exprs.size() == 1 && ra_exe_unit.groupby_exprs.front());
  if (ra_exe_unit.estimator || ra_exe_unit.input_descs.size() != 1 ||
      ra_exe_unit.input_descs.front().getSourceType() != InputSourceType::TABLE ||
      !ra_exe_unit.join_quals.empty() || has_groupby ||
      ra_exe_unit.simple_quals.empty()) {
    return false;
  }
  const auto& table_key = ra_exe_unit.input_descs.front().getTableKey();
  for (const auto& simple_qual : ra_exe_unit.simple_quals) {
    if (!is_selected_dense_supported_simple_qual(simple_qual.get(), table_key)) {
      return false;
    }
  }
  if (!ra_exe_unit.quals.empty()) {
    return false;
  }

  auto predicate_colvars = make_colvar_set();
  collect_colvars(ra_exe_unit.simple_quals, predicate_colvars, true);
  std::unordered_set<shared::ColumnKey> predicate_columns;
  for (const auto col_var : predicate_colvars) {
    predicate_columns.emplace(col_var->getColumnKey());
  }

  auto payload_colvars = make_colvar_set();
  for (const auto target_expr : ra_exe_unit.target_exprs) {
    const auto agg_expr = dynamic_cast<const Analyzer::AggExpr*>(target_expr);
    if (!agg_expr || agg_expr->get_is_distinct()) {
      return false;
    }
    collect_colvars(agg_expr->get_arg(), payload_colvars, true);
    collect_colvars(agg_expr->get_arg1().get(), payload_colvars, true);
  }
  for (const auto col_var : payload_colvars) {
    if (!is_fixed_width_real_table_column(col_var, table_key)) {
      return false;
    }
  }
  return std::any_of(
      payload_colvars.begin(), payload_colvars.end(), [&](const auto col_var) {
        return !predicate_columns.count(col_var->getColumnKey());
      });
}

void mark_gpu_selected_dense_aggregate_payload_columns(
    PlanState& plan_state,
    const RelAlgExecutionUnit& ra_exe_unit) {
  const auto& table_key = ra_exe_unit.input_descs.front().getTableKey();
  auto predicate_colvars = make_colvar_set();
  collect_colvars(ra_exe_unit.simple_quals, predicate_colvars, true);
  std::unordered_set<shared::ColumnKey> predicate_columns;
  for (const auto col_var : predicate_colvars) {
    predicate_columns.emplace(col_var->getColumnKey());
  }

  auto payload_colvars = make_colvar_set();
  for (const auto target_expr : ra_exe_unit.target_exprs) {
    const auto agg_expr = dynamic_cast<const Analyzer::AggExpr*>(target_expr);
    CHECK(agg_expr);
    collect_colvars(agg_expr->get_arg(), payload_colvars, true);
    collect_colvars(agg_expr->get_arg1().get(), payload_colvars, true);
  }
  for (const auto col_var : payload_colvars) {
    if (!is_fixed_width_real_table_column(col_var, table_key)) {
      continue;
    }
    const auto& column_key = col_var->getColumnKey();
    if (predicate_columns.count(column_key)) {
      continue;
    }
    plan_state.addColumnToFetchSelectedDense(column_key);
  }
}

void mark_gpu_host_mapped_aggregate_payload_columns(
    PlanState* plan_state,
    const RelAlgExecutionUnit& ra_exe_unit,
    const CompilationOptions& co) {
  const bool has_groupby =
      ra_exe_unit.groupby_exprs.size() > 1 ||
      (ra_exe_unit.groupby_exprs.size() == 1 && ra_exe_unit.groupby_exprs.front());
  if (!g_enable_gpu_aggregate_payload_host_mapping ||
      co.device_type != ExecutorDeviceType::GPU || !plan_state || ra_exe_unit.estimator ||
      ra_exe_unit.input_descs.size() != 1 ||
      ra_exe_unit.input_descs.front().getSourceType() != InputSourceType::TABLE ||
      !ra_exe_unit.join_quals.empty() || has_groupby ||
      (ra_exe_unit.simple_quals.empty() && ra_exe_unit.quals.empty())) {
    return;
  }

  const auto& table_key = ra_exe_unit.input_descs.front().getTableKey();
  auto predicate_colvars = make_colvar_set();
  collect_colvars(ra_exe_unit.simple_quals, predicate_colvars, true);
  collect_colvars(ra_exe_unit.quals, predicate_colvars, true);
  for (const auto& groupby_expr : ra_exe_unit.groupby_exprs) {
    collect_colvars(groupby_expr.get(), predicate_colvars, true);
  }
  for (const auto& join_condition : ra_exe_unit.join_quals) {
    collect_colvars(join_condition.quals, predicate_colvars, true);
  }

  std::unordered_set<shared::ColumnKey> predicate_columns;
  for (const auto col_var : predicate_colvars) {
    predicate_columns.emplace(col_var->getColumnKey());
  }

  auto payload_colvars = make_colvar_set();
  for (const auto target_expr : ra_exe_unit.target_exprs) {
    const auto agg_expr = dynamic_cast<const Analyzer::AggExpr*>(target_expr);
    if (!agg_expr) {
      auto target_colvars = make_colvar_set();
      collect_colvars(target_expr, target_colvars, true);
      if (!target_colvars.empty()) {
        return;
      }
      continue;
    }
    if (agg_expr->get_is_distinct()) {
      return;
    }
    collect_colvars(agg_expr->get_arg(), payload_colvars, true);
    collect_colvars(agg_expr->get_arg1().get(), payload_colvars, true);
  }

  for (const auto col_var : payload_colvars) {
    if (!is_fixed_width_real_table_column(col_var, table_key)) {
      continue;
    }
    const auto& column_key = col_var->getColumnKey();
    if (predicate_columns.count(column_key)) {
      continue;
    }
    plan_state->addColumnToFetchHostMapped(column_key);
  }
}

bool is_gpu_shared_mem_supported(const QueryMemoryDescriptor* query_mem_desc_ptr,
                                 const RelAlgExecutionUnit& ra_exe_unit,
                                 const CudaMgr_Namespace::CudaMgr* cuda_mgr,
                                 const ExecutorDeviceType device_type,
                                 const unsigned cuda_blocksize,
                                 const unsigned num_blocks_per_mp,
                                 const bool allow_scalar_sum) {
  if (device_type == ExecutorDeviceType::CPU) {
    return false;
  }
  CHECK(query_mem_desc_ptr);
  if (query_mem_desc_ptr->didOutputColumnar()) {
    return false;
  }
  CHECK(cuda_mgr);
  // We only use shared memory strategy if GPU hardware provides native shared
  // memory atomics support. From CUDA Toolkit documentation:
  // https://docs.nvidia.com/cuda/pascal-tuning-guide/index.html#atomic-ops "Like
  // Pascal and later provide native shared memory atomic operations for 32-bit
  // integer arithmetic, along with native 32 or 64-bit compare-and-swap (CAS)."
  // *EXCEPT*
  // apparently it doesn't work on Pascal, only Volta or later
  if (cuda_mgr->isArchPascal() && !ra_exe_unit.join_quals.empty() &&
      has_count_expr(ra_exe_unit) && has_case_expr_within_groupby_expr(ra_exe_unit)) {
    return false;
  }

  if (query_mem_desc_ptr->getQueryDescriptionType() ==
          QueryDescriptionType::NonGroupedAggregate &&
      g_enable_smem_non_grouped_agg &&
      query_mem_desc_ptr->countDistinctDescriptorsLogicallyEmpty()) {
    // TODO: relax this, if necessary
    if (cuda_blocksize < query_mem_desc_ptr->getEntryCount()) {
      return false;
    }
    // Keep the established COUNT path available independently. The experimental
    // reduction pipeline additionally permits exact, null-aware SUM reductions.
    const auto target_infos =
        target_exprs_to_infos(ra_exe_unit.target_exprs, *query_mem_desc_ptr);
    return std::all_of(target_infos.begin(), target_infos.end(), [&](const auto& ti) {
      return gpu_shared_memory::supports_non_grouped_target(ti, allow_scalar_sum);
    });
  }
  if (query_mem_desc_ptr->getQueryDescriptionType() ==
          QueryDescriptionType::GroupByPerfectHash &&
      g_enable_smem_group_by && num_blocks_per_mp &&
      (query_mem_desc_ptr->hasKeylessHash() || g_enable_smem_keyed_group_by)) {
    // Fundamentally, we should use shared memory whenever the output buffer
    // is small enough so that we can fit it in the shared memory and yet expect
    // good occupancy.
    // For now, we allow row-wise layout, with or without explicit key columns,
    // and only for perfect hash group by operations.
    const size_t shared_memory_threshold_bytes =
        std::min(g_gpu_smem_threshold == 0 ? SIZE_MAX : g_gpu_smem_threshold,
                 cuda_mgr->getMinSharedMemoryPerBlockForAllDevices() / num_blocks_per_mp);
    if (gpu_shared_memory::supports_grouped_layout(*query_mem_desc_ptr,
                                                   g_enable_smem_keyed_group_by,
                                                   shared_memory_threshold_bytes)) {
      // skip shared memory usage when dealing with 1) variable length targets, 2)
      // non-basic aggregates (COUNT, SUM, MIN, MAX, AVG)
      // TODO: relax this if necessary
      const auto target_infos =
          target_exprs_to_infos(ra_exe_unit.target_exprs, *query_mem_desc_ptr);
      for (size_t i = 0; i < target_infos.size(); ++i) {
        const auto& ti = target_infos[i];
        if (!gpu_shared_memory::supports_grouped_target(
                ti, g_enable_smem_grouped_non_count_agg)) {
          return false;
        }
        // A projected key must be read from the claimed key words. An extra
        // agg_id slot would still be written concurrently without ownership.
        if (!query_mem_desc_ptr->hasKeylessHash() && !ti.is_agg &&
            (i >= query_mem_desc_ptr->targetGroupbyIndicesSize() ||
             query_mem_desc_ptr->getTargetGroupbyIndex(i) < 0)) {
          return false;
        }
      }
      return true;
    }
  }
  return false;
}

#ifndef NDEBUG
std::string serialize_llvm_metadata_footnotes(llvm::Function* query_func,
                                              CgenState* cgen_state) {
  std::string llvm_ir;
  std::unordered_set<llvm::MDNode*> md;

  // Loop over all instructions in the query function.
  for (auto bb_it = query_func->begin(); bb_it != query_func->end(); ++bb_it) {
    for (auto instr_it = bb_it->begin(); instr_it != bb_it->end(); ++instr_it) {
      llvm::SmallVector<std::pair<unsigned, llvm::MDNode*>, 100> imd;
      instr_it->getAllMetadata(imd);
      for (auto [kind, node] : imd) {
        md.insert(node);
      }
    }
  }

  // Loop over all instructions in the row function.
  for (auto bb_it = cgen_state->row_func_->begin(); bb_it != cgen_state->row_func_->end();
       ++bb_it) {
    for (auto instr_it = bb_it->begin(); instr_it != bb_it->end(); ++instr_it) {
      llvm::SmallVector<std::pair<unsigned, llvm::MDNode*>, 100> imd;
      instr_it->getAllMetadata(imd);
      for (auto [kind, node] : imd) {
        md.insert(node);
      }
    }
  }

  // Loop over all instructions in the filter function.
  if (cgen_state->filter_func_) {
    for (auto bb_it = cgen_state->filter_func_->begin();
         bb_it != cgen_state->filter_func_->end();
         ++bb_it) {
      for (auto instr_it = bb_it->begin(); instr_it != bb_it->end(); ++instr_it) {
        llvm::SmallVector<std::pair<unsigned, llvm::MDNode*>, 100> imd;
        instr_it->getAllMetadata(imd);
        for (auto [kind, node] : imd) {
          md.insert(node);
        }
      }
    }
  }

  // Sort the metadata by canonical number and convert to text.
  if (!md.empty()) {
    std::map<size_t, std::string> sorted_strings;
    for (auto p : md) {
      std::string str;
      llvm::raw_string_ostream os(str);
      p->print(os, cgen_state->module_, true);
      os.flush();
      auto fields = split(str, {}, 1);
      if (fields.empty() || fields[0].empty()) {
        continue;
      }
      sorted_strings.emplace(std::stoul(fields[0].substr(1)), str);
    }
    llvm_ir += "\n";
    for (auto [id, text] : sorted_strings) {
      llvm_ir += text;
      llvm_ir += "\n";
    }
  }

  return llvm_ir;
}
#endif  // NDEBUG

int64_t ndv_range_span(const ColRangeInfo& range) {
  if (range.max < range.min) {
    return 0;
  }
  const auto span = static_cast<uint64_t>(range.max) - static_cast<uint64_t>(range.min);
  return std::min<uint64_t>(span, std::numeric_limits<int64_t>::max());
}

std::optional<size_t> exact_distinct_input_rows(
    const RelAlgExecutionUnit& unit,
    const std::vector<InputTableInfo>& inputs) {
  if (unit.input_descs.size() != 1 || inputs.size() != 1 || !unit.join_quals.empty() ||
      unit.union_all || unit.groupby_exprs.size() != 1 ||
      inputs.front().table_key.table_id <= 0) {
    return std::nullopt;
  }
  const auto key =
      dynamic_cast<const Analyzer::ColumnVar*>(unit.groupby_exprs.front().get());
  if (!key || dynamic_cast<const Analyzer::Var*>(key) || key->get_rte_idx() != 0 ||
      key->getTableKey() != inputs.front().table_key ||
      !std::any_of(unit.target_exprs.begin(), unit.target_exprs.end(), [](auto target) {
        const auto agg = dynamic_cast<const Analyzer::AggExpr*>(target);
        return agg && agg->get_aggtype() == kCOUNT && agg->get_is_distinct();
      })) {
    return std::nullopt;
  }
  const auto td = Catalog_Namespace::get_metadata_for_table(key->getTableKey());
  if (!td || td->nShards || td->shard >= 0 || td->isTemporaryTable() ||
      td->isForeignTable() || td->isView || td->is_system_table) {
    return std::nullopt;
  }
  return inputs.front().info.getNumTuplesUpperBound();
}
}  // namespace

std::tuple<CompilationResult, std::unique_ptr<QueryMemoryDescriptor>>
Executor::compileWorkUnit(const std::vector<InputTableInfo>& query_infos,
                          const PlanState::DeletedColumnsMap& deleted_cols_map,
                          const RelAlgExecutionUnit& ra_exe_unit,
                          const CompilationOptions& co,
                          const ExecutionOptions& eo,
                          const CudaMgr_Namespace::CudaMgr* cuda_mgr,
                          const bool allow_lazy_fetch,
                          std::shared_ptr<RowSetMemoryOwner> row_set_mem_owner,
                          const size_t max_groups_buffer_entry_guess,
                          const int8_t crt_min_byte_width,
                          const bool has_cardinality_estimation,
                          ColumnCacheMap& column_cache,
                          RenderInfo* render_info) {
  auto timer = DEBUG_TIMER(__func__);

  if (co.device_type == ExecutorDeviceType::GPU) {
    if (!cuda_mgr) {
      throw QueryMustRunOnCpu();
    }
  }

#ifndef NDEBUG
  static std::atomic<uint64_t> counter = 0;
  ++counter;
  VLOG(1) << "CODEGEN #" << counter << ":";
  LOG(IR) << "CODEGEN #" << counter << ":";
  LOG(PTX) << "CODEGEN #" << counter << ":";
  LOG(ASM) << "CODEGEN #" << counter << ":";
#endif

  // cgenstate_manager uses RAII pattern to manage the live time of
  // CgenState instances.
  Executor::CgenStateManager cgenstate_manager(*this,
                                               allow_lazy_fetch,
                                               query_infos,
                                               deleted_cols_map,
                                               &ra_exe_unit);  // locks compilation_mutex
  addTransientStringLiterals(ra_exe_unit, row_set_mem_owner);

  GroupByAndAggregate group_by_and_aggregate(
      this,
      co.device_type,
      ra_exe_unit,
      query_infos,
      row_set_mem_owner,
      has_cardinality_estimation ? std::optional<int64_t>(max_groups_buffer_entry_guess)
                                 : std::nullopt,
      eo.with_watchdog);
  auto group_slots = max_groups_buffer_entry_guess;
  if (eo.allow_local_distinct_planning && !render_info && !eo.just_explain &&
      !eo.just_validate) {
    const auto rows = exact_distinct_input_rows(ra_exe_unit, query_infos);
    if (rows && (!has_cardinality_estimation || *rows < group_slots / 2)) {
      const auto range = group_by_and_aggregate.getColRangeInfo();
      if (range.hash_type_ == QueryDescriptionType::GroupByBaselineHash) {
        if (!has_cardinality_estimation) {
          // Size the final distinct states only after the ordinary NDV pass.
          throw CardinalityEstimationRequired(ndv_range_span(range));
        }
        // A direct grouping column cannot produce more groups than input rows.
        group_slots = std::max(size_t(1), 2 * *rows);
      }
    }
  }
  auto query_mem_desc =
      group_by_and_aggregate.initQueryMemoryDescriptor(eo.allow_multifrag,
                                                       group_slots,
                                                       crt_min_byte_width,
                                                       render_info,
                                                       eo.output_columnar_hint,
                                                       eo.allow_local_distinct_planning);

  if (query_mem_desc->getQueryDescriptionType() ==
          QueryDescriptionType::GroupByBaselineHash &&
      !has_cardinality_estimation && (!render_info || !render_info->isInSitu()) &&
      !eo.just_explain) {
    const auto col_range_info = group_by_and_aggregate.getColRangeInfo();
    throw CardinalityEstimationRequired(ndv_range_span(col_range_info));
  }

  const bool output_columnar = query_mem_desc->didOutputColumnar();
  const bool allow_scalar_shared_sum = g_enable_result_reduction_pipeline;
  const bool gpu_shared_mem_optimization =
      is_gpu_shared_mem_supported(query_mem_desc.get(),
                                  ra_exe_unit,
                                  cuda_mgr,
                                  co.device_type,
                                  cuda_mgr ? this->blockSize() : 1,
                                  cuda_mgr ? this->numBlocksPerMP() : 1,
                                  allow_scalar_shared_sum) &&
      (query_mem_desc->getQueryDescriptionType() !=
           QueryDescriptionType::GroupByPerfectHash ||
       query_mem_desc->hasKeylessHash() ||
       group_by_and_aggregate.canClaimSharedGroupKey(*query_mem_desc));
  if (gpu_shared_mem_optimization) {
    query_mem_desc->enableGpuSharedMemory();
    // disable interleaved bins optimization on the GPU
    query_mem_desc->setHasInterleavedBinsOnGpu(false);
    auto const used_shared_mem_size =
        get_shared_memory_size(gpu_shared_mem_optimization, query_mem_desc.get());
    auto const total_shared_mem_size =
        g_gpu_smem_threshold == 0 ? cuda_mgr->getMinSharedMemoryPerBlockForAllDevices()
                                  : g_gpu_smem_threshold;
    VLOG(1) << "GPU shared memory is enabled (query type: "
            << query_mem_desc->queryDescTypeToString() << ", " << used_shared_mem_size
            << " / " << total_shared_mem_size << " bytes are used)";
  }
  const GpuSharedMemoryContext gpu_smem_context(
      get_shared_memory_size(gpu_shared_mem_optimization, query_mem_desc.get()));

  if (co.device_type == ExecutorDeviceType::GPU) {
    const size_t num_count_distinct_descs =
        query_mem_desc->getCountDistinctDescriptorsSize();
    for (size_t i = 0; i < num_count_distinct_descs; i++) {
      const auto& count_distinct_descriptor =
          query_mem_desc->getCountDistinctDescriptor(i);
      if (count_distinct_descriptor.impl_type_ == CountDistinctImplType::UnorderedSet ||
          (count_distinct_descriptor.impl_type_ != CountDistinctImplType::Invalid &&
           !co.hoist_literals)) {
        throw QueryMustRunOnCpu();
      }
    }

    // we currently do not support varlen projection based on baseline groupby when
    // 1) target table is multi-fragmented and 2) multiple gpus are involved for query
    // processing in this case, we punt the query to cpu to avoid server crash
    for (const auto expr : ra_exe_unit.target_exprs) {
      if (auto gby_expr = dynamic_cast<Analyzer::AggExpr*>(expr)) {
        // device_ids_to_use_ can only have more than one id on multi-gpu environment
        bool const needs_multiple_gpu = device_ids_to_use_.size() > 1;
        if (gby_expr->get_aggtype() == SQLAgg::kSAMPLE && needs_multiple_gpu) {
          std::set<const Analyzer::ColumnVar*,
                   bool (*)(const Analyzer::ColumnVar*, const Analyzer::ColumnVar*)>
              colvar_set(Analyzer::ColumnVar::colvar_comp);
          gby_expr->collect_column_var(colvar_set, true);
          for (const auto cv : colvar_set) {
            if (cv->get_type_info().is_varlen()) {
              const auto tbl_key = cv->getTableKey();
              std::for_each(query_infos.begin(),
                            query_infos.end(),
                            [&tbl_key](const InputTableInfo& input_table_info) {
                              if (input_table_info.table_key == tbl_key &&
                                  input_table_info.info.fragments.size() > 1) {
                                throw QueryMustRunOnCpu();
                              }
                            });
            }
          }
        }
      }
    }
  }

  // Read the module template and target either CPU or GPU
  // by binding the stream position functions to the right implementation:
  // stride access for GPU, contiguous for CPU
  CHECK(cgen_state_->module_ == nullptr);
  cgen_state_->set_module_shallow_copy(get_rt_module(), /*always_clone=*/true);

  auto is_gpu = co.device_type == ExecutorDeviceType::GPU;
  if (is_gpu) {
    cgen_state_->module_->setDataLayout(get_gpu_data_layout());
    cgen_state_->module_->setTargetTriple(get_gpu_target_triple_string());
  }
  if (has_udf_module(/*is_gpu=*/is_gpu)) {
    CodeGenerator::link_udf_module(
        get_udf_module(/*is_gpu=*/is_gpu), *cgen_state_->module_, cgen_state_.get());
  }
  if (has_rt_udf_module(/*is_gpu=*/is_gpu)) {
    CodeGenerator::link_udf_module(
        get_rt_udf_module(/*is_gpu=*/is_gpu), *cgen_state_->module_, cgen_state_.get());
  }

  AUTOMATIC_IR_METADATA(cgen_state_.get());

  auto agg_fnames =
      get_agg_fnames(ra_exe_unit.target_exprs, !ra_exe_unit.groupby_exprs.empty());
  const bool is_group_by{query_mem_desc->isGroupBy()};
  const auto target_infos =
      gpu_smem_context.isSharedMemoryUsed()
          ? target_exprs_to_infos(ra_exe_unit.target_exprs, *query_mem_desc)
          : std::vector<TargetInfo>{};

  // A wide target's physical slots are updated together by one runtime call.
  // The non-grouped row signature, local accumulators and output columns still
  // need one pointer per physical slot, not one per aggregate function name.
  const bool has_wide_target =
      !is_group_by && !ra_exe_unit.estimator &&
      agg_fnames.size() != query_mem_desc->getSlotCount() &&
      std::any_of(ra_exe_unit.target_exprs.begin(),
                  ra_exe_unit.target_exprs.end(),
                  [](const auto expr) {
                    return get_target_info(expr, g_bigint_count).wide_decimal_layout !=
                           WideDecimalLayout::None;
                  });
  const auto agg_slot_count = ra_exe_unit.estimator ? size_t(1)
                              : has_wide_target     ? query_mem_desc->getSlotCount()
                                                    : agg_fnames.size();

  const bool selected_dense_payload =
      can_use_gpu_selected_dense_aggregate_payload_fetch(ra_exe_unit, co);
  const bool use_selected_rowids = !is_group_by && selected_dense_payload;
  std::vector<WideDecimalLayout> compact_decimal_layouts;
  auto gpu_decimal_reduction = GpuDecimalReduction::None;
  // A join may emit several matches per outer row, but the scalar template
  // still writes one partial per lane after processing the entire fragment.
  const bool single_scan = ra_exe_unit.input_descs.size() == 1 &&
                           ra_exe_unit.join_quals.empty() && query_infos.size() == 1;
  const bool inner_join = ra_exe_unit.input_descs.size() == 2 &&
                          ra_exe_unit.join_quals.size() == 1 &&
                          ra_exe_unit.join_quals.front().type == JoinType::INNER &&
                          ra_exe_unit.input_descs.back().getTableKey().table_id > 0 &&
                          query_infos.size() == 2;
  if (g_enable_result_reduction_pipeline && is_gpu && has_wide_target &&
      !gpu_smem_context.isSharedMemoryUsed() && !eo.optimize_cuda_block_and_grid_sizes &&
      !use_selected_rowids && !ra_exe_unit.union_all && (single_scan || inner_join) &&
      ra_exe_unit.input_descs.front().getTableKey().table_id > 0) {
    for (const auto* target : ra_exe_unit.target_exprs) {
      const auto layout = get_target_info(target, g_bigint_count).wide_decimal_layout;
      if (layout != WideDecimalLayout::Sum256 && layout != WideDecimalLayout::Avg256) {
        compact_decimal_layouts.clear();
        break;
      }
      compact_decimal_layouts.push_back(layout);
    }
    if (!compact_decimal_layouts.empty()) {
      if (eo.allow_multifrag && query_infos.front().info.fragments.size() > 1) {
        gpu_decimal_reduction = GpuDecimalReduction::SharedLanesAcrossFragments;
      } else {
        gpu_decimal_reduction = GpuDecimalReduction::PerFragmentLanes;
        compact_decimal_layouts.clear();  // Keep the scan's ordinary per-fragment stores.
      }
    }
  }
  auto& private_blocks = cgen_state_->private_decimal_blocks_;
  private_blocks.clear();
  if (has_wide_target && co.device_type == ExecutorDeviceType::CPU) {
    constexpr unsigned preferred_rows = 8192;
    for (size_t i = 0; i < ra_exe_unit.target_exprs.size(); ++i) {
      const auto* expr = ra_exe_unit.target_exprs[i];
      const auto layout = get_target_info(expr, g_bigint_count).wide_decimal_layout;
      if (layout != WideDecimalLayout::Sum256 && layout != WideDecimalLayout::Avg256) {
        continue;
      }
      const auto* agg = dynamic_cast<const Analyzer::AggExpr*>(expr);
      CHECK(agg);
      const auto bound =
          decimal_product_ir::block_term_bound(agg->get_arg(), preferred_rows);
      if (!bound) {
        continue;
      }
      const auto& slots = query_mem_desc->getColSlotContext().getSlotsForCol(i);
      CHECK_EQ(slots.size(), size_t(5));
      const auto cap = static_cast<uint32_t>(
          std::min<uint64_t>(preferred_rows, uint64_t(INT64_MAX) / bound));
      CHECK_GE(cap, 2u);
      private_blocks.push_back(
          {slots.front(), cap, bound, layout == WideDecimalLayout::Avg256});
      VLOG(1) << "Private decimal block aggregate: target=" << i << ", rows=" << cap
              << ", max_abs_term=" << bound;
    }
  }
  auto [query_func, row_func_call] = is_group_by
                                         ? query_group_by_template(cgen_state_->module_,
                                                                   co.hoist_literals,
                                                                   *query_mem_desc,
                                                                   co.device_type,
                                                                   ra_exe_unit.scan_limit,
                                                                   gpu_smem_context)
                                         : query_template(cgen_state_->module_,
                                                          agg_slot_count,
                                                          co.hoist_literals,
                                                          !!ra_exe_unit.estimator,
                                                          use_selected_rowids,
                                                          gpu_smem_context,
                                                          allow_scalar_shared_sum,
                                                          target_infos,
                                                          private_blocks,
                                                          compact_decimal_layouts);
  bind_pos_placeholders("pos_start", true, query_func, cgen_state_->module_);
  bind_pos_placeholders("group_buff_idx", false, query_func, cgen_state_->module_);
  bind_pos_placeholders("pos_step", false, query_func, cgen_state_->module_);

  cgen_state_->query_func_ = query_func;
  cgen_state_->row_func_call_ = row_func_call;
  cgen_state_->query_func_entry_ir_builder_.SetInsertPoint(
      &query_func->getEntryBlock().front());

  // Generate the function signature and column head fetches s.t.
  // double indirection isn't needed in the inner loop
  auto& fetch_bb = query_func->front();
  llvm::IRBuilder<> fetch_ir_builder(&fetch_bb);
  fetch_ir_builder.SetInsertPoint(&*fetch_bb.begin());
  auto col_heads = generate_column_heads_load(ra_exe_unit.input_col_descs.size(),
                                              get_arg_by_name(query_func, "byte_stream"),
                                              fetch_ir_builder,
                                              cgen_state_->context_);
  CHECK_EQ(ra_exe_unit.input_col_descs.size(), col_heads.size());

  cgen_state_->row_func_ = create_row_function(ra_exe_unit.input_col_descs.size(),
                                               is_group_by ? 0 : agg_slot_count,
                                               co.hoist_literals,
                                               cgen_state_->module_,
                                               cgen_state_->context_,
                                               use_selected_rowids);
  CHECK(cgen_state_->row_func_);
  cgen_state_->row_func_bb_ =
      llvm::BasicBlock::Create(cgen_state_->context_, "entry", cgen_state_->row_func_);

  if (g_enable_filter_function) {
    auto filter_func_ft =
        llvm::FunctionType::get(get_int_type(32, cgen_state_->context_), {}, false);
    cgen_state_->filter_func_ = llvm::Function::Create(filter_func_ft,
                                                       llvm::Function::ExternalLinkage,
                                                       "filter_func",
                                                       cgen_state_->module_);
    CHECK(cgen_state_->filter_func_);
    cgen_state_->filter_func_bb_ = llvm::BasicBlock::Create(
        cgen_state_->context_, "entry", cgen_state_->filter_func_);
  }

  cgen_state_->current_func_ = cgen_state_->row_func_;
  cgen_state_->ir_builder_.SetInsertPoint(cgen_state_->row_func_bb_);

  preloadFragOffsets(ra_exe_unit.input_descs, query_infos);
  RelAlgExecutionUnit body_execution_unit = ra_exe_unit;
  const auto join_loops =
      buildJoinLoops(body_execution_unit, co, eo, query_infos, column_cache);

  plan_state_->allocateLocalColumnIds(ra_exe_unit.input_col_descs);
  if (selected_dense_payload) {
    mark_gpu_selected_dense_aggregate_payload_columns(*plan_state_, ra_exe_unit);
  }
  mark_gpu_host_mapped_aggregate_payload_columns(plan_state_.get(), ra_exe_unit, co);
  if (g_enable_result_reduction_pipeline && co.device_type == ExecutorDeviceType::GPU &&
      !ra_exe_unit.join_quals.empty() && ra_exe_unit.input_descs.size() > 1) {
    for (const auto& col_desc : ra_exe_unit.input_col_descs) {
      CHECK(col_desc);
      SQLTypeInfo ti;
      if (col_desc->getScanDesc().getSourceType() == InputSourceType::TABLE) {
        if (col_desc->getScanDesc().getNestLevel() < 1) {
          continue;
        }
        const auto td = Catalog_Namespace::get_metadata_for_table(
            col_desc->getScanDesc().getTableKey());
        if (td && td->nShards > 0) {
          continue;
        }
        const auto cd = get_column_descriptor_maybe(col_desc->getColumnKey());
        if (!cd || cd->isVirtualCol) {
          continue;
        }
        ti = cd->columnType;
      } else if (col_desc->getScanDesc().getSourceType() == InputSourceType::RESULT) {
        CHECK_LT(col_desc->getScanDesc().getTableKey().table_id, 0);
        const auto temporary_tables = getTemporaryTables();
        if (!temporary_tables) {
          continue;
        }
        const auto it =
            temporary_tables->find(col_desc->getScanDesc().getTableKey().table_id);
        if (it == temporary_tables->end()) {
          continue;
        }
        ti = it->second->getColType(col_desc->getColId());
      } else {
        continue;
      }
      if (ti.is_array() || ti.is_geometry() ||
          (ti.is_string() && ti.get_compression() == kENCODING_NONE) ||
          ti.usesFlatBuffer() || ti.get_size() <= 0) {
        continue;
      }
      plan_state_->addColumnToFetchSegmented(*col_desc);
    }
  }
  for (auto& simple_qual : ra_exe_unit.simple_quals) {
    plan_state_->addSimpleQual(simple_qual);
  }
  const auto is_not_deleted_bb = codegenSkipDeletedOuterTableRow(ra_exe_unit, co);
  if (is_not_deleted_bb) {
    cgen_state_->row_func_bb_ = is_not_deleted_bb;
  }
  if (!join_loops.empty()) {
    codegenJoinLoops(join_loops,
                     body_execution_unit,
                     group_by_and_aggregate,
                     query_func,
                     cgen_state_->row_func_bb_,
                     *(query_mem_desc.get()),
                     co,
                     eo);
  } else {
    const bool can_return_error = compileBody(
        ra_exe_unit, group_by_and_aggregate, *query_mem_desc, co, gpu_smem_context);
    if (can_return_error || cgen_state_->needs_error_check_ || eo.with_dynamic_watchdog ||
        eo.allow_runtime_query_interrupt) {
      createErrorCheckControlFlow(query_func,
                                  eo.with_dynamic_watchdog,
                                  eo.allow_runtime_query_interrupt,
                                  join_loops,
                                  co.device_type,
                                  group_by_and_aggregate.query_infos_);
    }
  }
  std::vector<llvm::Value*> hoisted_literals;

  if (co.hoist_literals) {
    VLOG(1) << "number of hoisted literals: "
            << cgen_state_->query_func_literal_loads_.size()
            << " / literal buffer usage: " << cgen_state_->getLiteralBufferUsage(0)
            << " bytes";
  }

  if (co.hoist_literals && !cgen_state_->query_func_literal_loads_.empty()) {
    // we have some hoisted literals...
    hoisted_literals = inlineHoistedLiterals();
  }

  // replace the row func placeholder call with the call to the actual row func
  std::vector<llvm::Value*> row_func_args;
  for (size_t i = 0; i < cgen_state_->row_func_call_->getNumOperands() - 1; ++i) {
    row_func_args.push_back(cgen_state_->row_func_call_->getArgOperand(i));
  }
  row_func_args.insert(row_func_args.end(), col_heads.begin(), col_heads.end());
  row_func_args.push_back(get_arg_by_name(query_func, "join_hash_tables"));
  row_func_args.push_back(get_arg_by_name(query_func, "row_func_mgr"));
  // push hoisted literals arguments, if any
  row_func_args.insert(
      row_func_args.end(), hoisted_literals.begin(), hoisted_literals.end());
  llvm::ReplaceInstWithInst(
      cgen_state_->row_func_call_,
      llvm::CallInst::Create(cgen_state_->row_func_, row_func_args, ""));

  // replace the filter func placeholder call with the call to the actual filter func
  if (cgen_state_->filter_func_) {
    std::vector<llvm::Value*> filter_func_args;
    for (auto arg_it = cgen_state_->filter_func_args_.begin();
         arg_it != cgen_state_->filter_func_args_.end();
         ++arg_it) {
      filter_func_args.push_back(arg_it->first);
    }
    llvm::ReplaceInstWithInst(
        cgen_state_->filter_func_call_,
        llvm::CallInst::Create(cgen_state_->filter_func_, filter_func_args, ""));
  }

  // Aggregate
  plan_state_->init_agg_vals_ =
      init_agg_val_vec(ra_exe_unit.target_exprs, ra_exe_unit.quals, *query_mem_desc);

  /*
   * If we have decided to use GPU shared memory (decision is not made here), then
   * we generate proper code for extra components that it needs (buffer initialization and
   * gpu reduction from shared memory to global memory). We then replace these functions
   * into the already compiled query_func (replacing two placeholders, write_back_nop and
   * init_smem_nop). The rest of the code should be as before (row_func, etc.).
   */
  std::string grouped_smem_callee_ir;
  if (gpu_smem_context.isSharedMemoryUsed()) {
    if (query_mem_desc->getQueryDescriptionType() ==
        QueryDescriptionType::GroupByPerfectHash) {
      GpuSharedMemCodeBuilder gpu_smem_code(cgen_state_->module_,
                                            cgen_state_->context_,
                                            *query_mem_desc,
                                            target_infos,
                                            plan_state_->init_agg_vals_,
                                            executor_id_);
      gpu_smem_code.codegen();
      gpu_smem_code.injectFunctionsInto(query_func);

      // helper functions are used for caching purposes later
      cgen_state_->helper_functions_.push_back(gpu_smem_code.getReductionFunction());
      cgen_state_->helper_functions_.push_back(gpu_smem_code.getInitFunction());
      grouped_smem_callee_ir = gpu_smem_code.reductionCalleeCacheKey();
      VLOG(3) << "GPU shared memory optimization IR: \n" << gpu_smem_code.toString();
      LOG(IR) << gpu_smem_code.toString();
    }
  }

  auto multifrag_query_func = cgen_state_->module_->getFunction(
      "multifrag_query" + std::string(co.hoist_literals ? "_hoisted_literals" : ""));
  CHECK(multifrag_query_func);

  if (co.device_type == ExecutorDeviceType::GPU && eo.allow_multifrag) {
    insertErrorCodeChecker(multifrag_query_func,
                           get_index_by_name(query_func, "error_code"),
                           co.hoist_literals,
                           eo.allow_runtime_query_interrupt);
  }

  bind_query(query_func,
             "query_stub" + std::string(co.hoist_literals ? "_hoisted_literals" : ""),
             multifrag_query_func,
             cgen_state_->module_);

  std::vector<llvm::Function*> root_funcs{query_func, cgen_state_->row_func_};
  if (cgen_state_->filter_func_) {
    root_funcs.push_back(cgen_state_->filter_func_);
  }
  auto live_funcs = CodeGenerator::markDeadRuntimeFuncs(
      *cgen_state_->module_, root_funcs, {multifrag_query_func});

  // Always inline the row function and the filter function.
  // We don't want register spills in the inner loops.
  // LLVM seems to correctly free up alloca instructions
  // in these functions even when they are inlined.
  mark_function_always_inline(cgen_state_->row_func_);
  if (cgen_state_->filter_func_) {
    mark_function_always_inline(cgen_state_->filter_func_);
  }

#ifndef NDEBUG
  // Add helpful metadata to the LLVM IR for debugging.
  AUTOMATIC_IR_METADATA_DONE();
#endif

  auto const device_str = co.device_type == ExecutorDeviceType::CPU ? "CPU:\n" : "GPU:\n";
  const auto capture_ir = [&, query_func = query_func](const bool requested) {
    return capture_query_ir(co.device_type,
                            requested,
                            multifrag_query_func,
                            query_func,
                            cgen_state_->row_func_,
                            cgen_state_->filter_func_);
  };
  auto llvm_ir = capture_ir(eo.just_explain || VLOGGING(3));
  VLOG(3) << "Unoptimized IR for the " << device_str << "\n" << llvm_ir << "\nEnd of IR";
  if (eo.just_explain && co.explain_type == ExecutorExplainType::Optimized) {
#ifdef WITH_JIT_DEBUG
    throw std::runtime_error(
        "Explain optimized not available when JIT runtime debug symbols are enabled");
#else
    // Note that we don't run the NVVM reflect pass here. Use LOG(IR) to get the
    // optimized IR after NVVM reflect
    llvm::legacy::PassManager pass_manager;
    optimize_ir(query_func,
                cgen_state_->module_,
                pass_manager,
                live_funcs,
                gpu_smem_context.isSharedMemoryUsed(),
                co);
#endif  // WITH_JIT_DEBUG
    llvm_ir = capture_ir(true);
#ifndef NDEBUG
    llvm_ir += serialize_llvm_metadata_footnotes(query_func, cgen_state_.get());
#endif
  }
  LOG(IR) << "\n\n" << query_mem_desc->toString() << "\n";
  LOG(IR) << "IR for the " << device_str;
#ifdef NDEBUG
  LOG(IR) << serialize_llvm_object(query_func)
          << serialize_llvm_object(cgen_state_->row_func_)
          << (cgen_state_->filter_func_ ? serialize_llvm_object(cgen_state_->filter_func_)
                                        : "")
          << "\nEnd of IR";
#else
  LOG(IR) << serialize_llvm_object(cgen_state_->module_) << "\nEnd of IR";
#endif
  // Insert calls to "register_buffer_with_executor_rsm" for allocations
  // in runtime functions (i.e. from RBC) without it
  AutoTrackBuffersInRuntimeIR();

  // Run some basic validation checks on the LLVM IR before code is generated below.
  verify_function_ir(cgen_state_->row_func_);
  if (cgen_state_->filter_func_) {
    verify_function_ir(cgen_state_->filter_func_);
  }

  // Generate final native code from the LLVM IR.
  return std::make_tuple(
      CompilationResult{
          co.device_type == ExecutorDeviceType::CPU
              ? optimizeAndCodegenCPU(query_func, multifrag_query_func, live_funcs, co)
              : optimizeAndCodegenGPU(query_func,
                                      multifrag_query_func,
                                      live_funcs,
                                      is_group_by || ra_exe_unit.estimator,
                                      cuda_mgr,
                                      gpu_smem_context.isSharedMemoryUsed(),
                                      std::move(grouped_smem_callee_ir),
                                      co),
          cgen_state_->getLiterals(),
          output_columnar,
          llvm_ir,
          std::move(gpu_smem_context),
          gpu_decimal_reduction},
      std::move(query_mem_desc));
}

void Executor::insertErrorCodeChecker(llvm::Function* query_func,
                                      unsigned const error_code_idx,
                                      bool hoist_literals,
                                      bool allow_runtime_query_interrupt) {
  auto query_stub_func_name =
      "query_stub" + std::string(hoist_literals ? "_hoisted_literals" : "");
  for (auto bb_it = query_func->begin(); bb_it != query_func->end(); ++bb_it) {
    for (auto inst_it = bb_it->begin(); inst_it != bb_it->end(); ++inst_it) {
      if (!llvm::isa<llvm::CallInst>(*inst_it)) {
        continue;
      }
      auto& row_func_call = llvm::cast<llvm::CallInst>(*inst_it);
      auto const row_func_name = CodegenUtil::getCalledFunctionName(row_func_call);
      if (row_func_name && *row_func_name == query_stub_func_name) {
        auto next_inst_it = inst_it;
        ++next_inst_it;
        auto new_bb = bb_it->splitBasicBlock(next_inst_it);
        auto& br_instr = bb_it->back();
        llvm::IRBuilder<> ir_builder(&br_instr);
        llvm::Value* err_lv = &*inst_it;
        auto error_check_bb =
            bb_it->splitBasicBlock(llvm::BasicBlock::iterator(br_instr), ".error_check");
        // query_func does not have parameter names assigned.
        llvm::Value* const error_code_arg = get_arg_by_index(query_func, error_code_idx);
        CHECK(error_code_arg) << error_code_idx << '/' << query_func->arg_size();
        llvm::Value* err_code = nullptr;
        if (allow_runtime_query_interrupt) {
          // decide the final error code with a consideration of interrupt status
          auto& check_interrupt_br_instr = bb_it->back();
          auto interrupt_check_bb = llvm::BasicBlock::Create(
              cgen_state_->context_, ".interrupt_check", query_func, error_check_bb);
          llvm::IRBuilder<> interrupt_checker_ir_builder(interrupt_check_bb);
          auto detected_interrupt = interrupt_checker_ir_builder.CreateCall(
              cgen_state_->module_->getFunction("check_interrupt"), {});
          auto detected_error = interrupt_checker_ir_builder.CreateCall(
              cgen_state_->module_->getFunction("get_error_code"),
              std::vector<llvm::Value*>{error_code_arg});
          err_code = interrupt_checker_ir_builder.CreateSelect(
              detected_interrupt,
              cgen_state_->llInt(int32_t(ErrorCode::INTERRUPTED)),
              detected_error);
          interrupt_checker_ir_builder.CreateBr(error_check_bb);
          llvm::ReplaceInstWithInst(&check_interrupt_br_instr,
                                    llvm::BranchInst::Create(interrupt_check_bb));
          ir_builder.SetInsertPoint(&br_instr);
        } else {
          // uses error code returned from row_func and skip to check interrupt status
          ir_builder.SetInsertPoint(&br_instr);
          err_code =
              ir_builder.CreateCall(cgen_state_->module_->getFunction("get_error_code"),
                                    std::vector<llvm::Value*>{error_code_arg});
        }
        err_lv = ir_builder.CreateICmp(
            llvm::ICmpInst::ICMP_NE, err_code, cgen_state_->llInt(0));
        auto error_bb = llvm::BasicBlock::Create(
            cgen_state_->context_, ".error_exit", query_func, new_bb);
        llvm::CallInst::Create(cgen_state_->module_->getFunction("record_error_code"),
                               std::vector<llvm::Value*>{err_code, error_code_arg},
                               "",
                               error_bb);
        llvm::ReturnInst::Create(cgen_state_->context_, error_bb);
        llvm::ReplaceInstWithInst(&br_instr,
                                  llvm::BranchInst::Create(error_bb, new_bb, err_lv));
        break;
      }
    }
  }
}

llvm::BasicBlock* Executor::codegenSkipDeletedOuterTableRow(
    const RelAlgExecutionUnit& ra_exe_unit,
    const CompilationOptions& co) {
  AUTOMATIC_IR_METADATA(cgen_state_.get());
  if (!co.filter_on_deleted_column) {
    return nullptr;
  }
  CHECK(!ra_exe_unit.input_descs.empty());
  const auto& outer_input_desc = ra_exe_unit.input_descs[0];
  if (outer_input_desc.getSourceType() != InputSourceType::TABLE) {
    return nullptr;
  }
  const auto& table_key = outer_input_desc.getTableKey();
  const auto deleted_cd = plan_state_->getDeletedColForTable(table_key);
  if (!deleted_cd) {
    return nullptr;
  }
  CHECK(deleted_cd->columnType.is_boolean());
  const auto deleted_expr =
      makeExpr<Analyzer::ColumnVar>(deleted_cd->columnType,
                                    shared::ColumnKey{table_key, deleted_cd->columnId},
                                    outer_input_desc.getNestLevel());
  CodeGenerator code_generator(this);
  const auto is_deleted =
      code_generator.toBool(code_generator.codegen(deleted_expr.get(), true, co).front());
  const auto is_deleted_bb = llvm::BasicBlock::Create(
      cgen_state_->context_, "is_deleted", cgen_state_->row_func_);
  llvm::BasicBlock* bb = llvm::BasicBlock::Create(
      cgen_state_->context_, "is_not_deleted", cgen_state_->row_func_);
  cgen_state_->ir_builder_.CreateCondBr(is_deleted, is_deleted_bb, bb);
  cgen_state_->ir_builder_.SetInsertPoint(is_deleted_bb);
  cgen_state_->ir_builder_.CreateRet(cgen_state_->llInt<int32_t>(0));
  cgen_state_->ir_builder_.SetInsertPoint(bb);
  return bb;
}

bool Executor::compileBody(const RelAlgExecutionUnit& ra_exe_unit,
                           GroupByAndAggregate& group_by_and_aggregate,
                           QueryMemoryDescriptor& query_mem_desc,
                           const CompilationOptions& co,
                           const GpuSharedMemoryContext& gpu_smem_context) {
  AUTOMATIC_IR_METADATA(cgen_state_.get());

  // Switch the code generation into a separate filter function if enabled.
  // Note that accesses to function arguments are still codegenned from the
  // row function's arguments, then later automatically forwarded and
  // remapped into filter function arguments by redeclareFilterFunction().
  cgen_state_->row_func_bb_ = cgen_state_->ir_builder_.GetInsertBlock();
  llvm::Value* loop_done{nullptr};
  std::unique_ptr<Executor::FetchCacheAnchor> fetch_cache_anchor;
  if (cgen_state_->filter_func_) {
    if (cgen_state_->row_func_bb_->getName() == "loop_body") {
      auto row_func_entry_bb = &cgen_state_->row_func_->getEntryBlock();
      cgen_state_->ir_builder_.SetInsertPoint(row_func_entry_bb,
                                              row_func_entry_bb->begin());
      loop_done = cgen_state_->ir_builder_.CreateAlloca(
          get_int_type(1, cgen_state_->context_), nullptr, "loop_done");
      cgen_state_->ir_builder_.SetInsertPoint(cgen_state_->row_func_bb_);
      cgen_state_->ir_builder_.CreateStore(cgen_state_->llBool(true), loop_done);
    }
    cgen_state_->ir_builder_.SetInsertPoint(cgen_state_->filter_func_bb_);
    cgen_state_->current_func_ = cgen_state_->filter_func_;
    fetch_cache_anchor = std::make_unique<Executor::FetchCacheAnchor>(cgen_state_.get());
  }

  // generate the code for the filter
  std::vector<Analyzer::Expr*> primary_quals;
  std::vector<Analyzer::Expr*> deferred_quals;
  bool short_circuited = CodeGenerator::prioritizeQuals(
      ra_exe_unit, primary_quals, deferred_quals, plan_state_->hoisted_filters_);
  if (short_circuited) {
    VLOG(1) << "Prioritized " << std::to_string(primary_quals.size()) << " quals, "
            << "short-circuited and deferred " << std::to_string(deferred_quals.size())
            << " quals";
  }
  llvm::Value* filter_lv = cgen_state_->llBool(true);
  CodeGenerator code_generator(this);
  for (auto expr : primary_quals) {
    // Generate the filter for primary quals
    auto cond = code_generator.toBool(code_generator.codegen(expr, true, co).front());
    filter_lv = cgen_state_->ir_builder_.CreateAnd(filter_lv, cond);
  }
  CHECK(filter_lv->getType()->isIntegerTy(1));
  llvm::BasicBlock* sc_false{nullptr};
  if (!deferred_quals.empty()) {
    auto sc_true = llvm::BasicBlock::Create(
        cgen_state_->context_, "sc_true", cgen_state_->current_func_);
    sc_false = llvm::BasicBlock::Create(
        cgen_state_->context_, "sc_false", cgen_state_->current_func_);
    cgen_state_->ir_builder_.CreateCondBr(filter_lv, sc_true, sc_false);
    cgen_state_->ir_builder_.SetInsertPoint(sc_false);
    if (ra_exe_unit.join_quals.empty()) {
      cgen_state_->ir_builder_.CreateRet(cgen_state_->llInt(int32_t(0)));
    }
    cgen_state_->ir_builder_.SetInsertPoint(sc_true);
    filter_lv = cgen_state_->llBool(true);
  }
  for (auto expr : deferred_quals) {
    filter_lv = cgen_state_->ir_builder_.CreateAnd(
        filter_lv, code_generator.toBool(code_generator.codegen(expr, true, co).front()));
  }

  CHECK(filter_lv->getType()->isIntegerTy(1));
  auto ret = group_by_and_aggregate.codegen(
      filter_lv, sc_false, query_mem_desc, co, gpu_smem_context);

  // Switch the code generation back to the row function if a filter
  // function was enabled.
  if (cgen_state_->filter_func_) {
    if (cgen_state_->row_func_bb_->getName() == "loop_body") {
      cgen_state_->ir_builder_.CreateStore(cgen_state_->llBool(false), loop_done);
      cgen_state_->ir_builder_.CreateRet(cgen_state_->llInt<int32_t>(0));
    }

    cgen_state_->ir_builder_.SetInsertPoint(cgen_state_->row_func_bb_);
    cgen_state_->current_func_ = cgen_state_->row_func_;
    cgen_state_->filter_func_call_ =
        cgen_state_->ir_builder_.CreateCall(cgen_state_->filter_func_, {});

    // Create real filter function declaration after placeholder call
    // is emitted.
    redeclareFilterFunction();

    if (cgen_state_->row_func_bb_->getName() == "loop_body") {
      auto loop_done_true = llvm::BasicBlock::Create(
          cgen_state_->context_, "loop_done_true", cgen_state_->row_func_);
      auto loop_done_false = llvm::BasicBlock::Create(
          cgen_state_->context_, "loop_done_false", cgen_state_->row_func_);
      auto loop_done_flag = cgen_state_->ir_builder_.CreateLoad(
          loop_done->getType()->getPointerElementType(), loop_done);
      cgen_state_->ir_builder_.CreateCondBr(
          loop_done_flag, loop_done_true, loop_done_false);
      cgen_state_->ir_builder_.SetInsertPoint(loop_done_true);
      cgen_state_->ir_builder_.CreateRet(cgen_state_->filter_func_call_);
      cgen_state_->ir_builder_.SetInsertPoint(loop_done_false);
    } else {
      cgen_state_->ir_builder_.CreateRet(cgen_state_->filter_func_call_);
    }
  }
  return ret;
}

std::vector<llvm::Value*> generate_column_heads_load(const int num_columns,
                                                     llvm::Value* byte_stream_arg,
                                                     llvm::IRBuilder<>& ir_builder,
                                                     llvm::LLVMContext& ctx) {
  CHECK(byte_stream_arg);
  const auto max_col_local_id = num_columns - 1;

  std::vector<llvm::Value*> col_heads;
  for (int col_id = 0; col_id <= max_col_local_id; ++col_id) {
    auto* gep = ir_builder.CreateGEP(
        byte_stream_arg->getType()->getScalarType()->getPointerElementType(),
        byte_stream_arg,
        llvm::ConstantInt::get(llvm::Type::getInt32Ty(ctx), col_id));
    auto* load_gep = ir_builder.CreateLoad(gep->getType()->getPointerElementType(), gep);
    load_gep->setName(byte_stream_arg->getName() + "_" + std::to_string(col_id) + "_ptr");
    col_heads.emplace_back(load_gep);
  }
  return col_heads;
}
