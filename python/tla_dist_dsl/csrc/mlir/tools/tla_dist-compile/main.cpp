// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This file is a part of the CANN Open Software.
// Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// CATCCOS command-line driver, based on Catlass's tla-compile frontend.
// Export launch metadata from the final module after successful lowering.
#include "Passes.h"
#include "Tools/CompilePipeline.h"
#include "Tools/TlaDistCompilePipeline.h"

#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassOptions.h"
#include "mlir/Support/FileUtilities.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/raw_ostream.h"

#include <memory>
#include <optional>
#include <string>

using namespace mlir;

static llvm::cl::opt<std::string> inputFilename(
    llvm::cl::Positional, llvm::cl::desc("<input mlir>"), llvm::cl::init("-"));

static llvm::cl::opt<std::string> outputFilename(
    "o", llvm::cl::desc("Output MLIR file"), llvm::cl::value_desc("filename"), llvm::cl::init("-"));

static llvm::cl::opt<bool> allowUnregistered(
    "allow-unregistered-dialect", llvm::cl::desc("Allow parsing unregistered dialects"), llvm::cl::init(true));

static llvm::cl::opt<std::string> emitAction(
    "emit", llvm::cl::desc("Output format"), llvm::cl::value_desc("tlair|tla-mlir|tla-mlir-no-verify|mlir|llvm"),
    llvm::cl::init("mlir"));

static llvm::cl::opt<std::string> printPipeline(
    "print-pipeline", llvm::cl::desc("Print the pass pipeline and exit"), llvm::cl::value_desc("none|mlir|all"),
    llvm::cl::init("none"));

static llvm::cl::opt<std::string> runtimeMetadataPath(
    "tla-dist-runtime-metadata", llvm::cl::desc("Write kernel launch metadata as JSON"),
    llvm::cl::value_desc("filename"), llvm::cl::init(""));

static FailureOr<llvm::json::Object> collectRuntimeMetadata(ModuleOp module)
{
    auto fail = [&](llvm::StringRef message) -> FailureOr<llvm::json::Object> {
        module.emitError(message);
        return failure();
    };
    auto target = module->getAttrOfType<hacc::TargetAttr>(hacc::TargetAttr::name);
    if (!target || target.getTarget().getValue() != "Ascend950PR_9589")
        return fail("unsupported or missing TLA_DIST runtime target");

    llvm::SmallVector<func::FuncOp> entries;
    for (auto function : module.getOps<func::FuncOp>())
        if (!function.isDeclaration() && function->hasAttr("hacc.entry"))
            entries.push_back(function);
    if (entries.empty() || entries.size() > 2)
        return fail("expected one kernel entrypoint or one MIX pair");

    bool singleMix = module->hasAttr("tla_dist.single_mix_aiv");
    bool mixed = entries.size() == 2;
    if (singleMix && mixed)
        return fail("AUTO cannot contain an AIC entry");
    std::string entrypoint, mode;
    int64_t subblocks = 1;
    unsigned coreMask = 0;
    for (auto function : entries) {
        auto core = function->getAttrOfType<hivm::TFuncCoreTypeAttr>(hivm::TFuncCoreTypeAttr::name);
        if (!core ||
            (core.getFuncCoreType() != hivm::TFuncCoreType::AIC && core.getFuncCoreType() != hivm::TFuncCoreType::AIV))
            return fail("missing concrete kernel core type");
        bool cube = core.getFuncCoreType() == hivm::TFuncCoreType::AIC;
        mode = cube ? "aic" : "aiv";
        llvm::StringRef name = function.getSymName();
        if (mixed) {
            auto ratio = function->getAttrOfType<hivm::TCoreRatioAttr>(hivm::TCoreRatioAttr::name);
            if (!ratio || ratio.getCube() != 1 || (ratio.getVector() != 1 && ratio.getVector() != 2) ||
                (coreMask && subblocks != ratio.getVector()) || !name.consume_back(cube ? "_mix_aic" : "_mix_aiv") ||
                (!entrypoint.empty() && name != entrypoint) || (coreMask & (cube ? 1 : 2)))
                return fail("inconsistent MIX entrypoints or core ratios");
            subblocks = ratio.getVector();
            coreMask |= cube ? 1 : 2;
        }
        if (singleMix) {
            auto ratio = function->getAttrOfType<hivm::TCoreRatioAttr>(hivm::TCoreRatioAttr::name);
            auto moduleCore = module->getAttrOfType<hivm::TModuleCoreTypeAttr>(hivm::TModuleCoreTypeAttr::name);
            if (cube || !ratio || ratio.getCube() != 0 || ratio.getVector() != 1 || !moduleCore ||
                moduleCore != hivm::TModuleCoreTypeAttr::get(module.getContext(), hivm::TModuleCoreType::MIX) ||
                !name.consume_back("_mix_aiv"))
                return fail("invalid single-side MIX_AIV_1_0 metadata");
        }
        entrypoint = name.str();
        // TLA_DIST's templates currently contain no device print helpers.
        if (function->hasAttr("tla.print.layout") || module->hasAttr("tla.simt_print.formats"))
            return fail("TLA_DIST runtime metadata does not support device print contexts");
    }
    int64_t stateAbi = 0;
    for (auto function : entries) {
        auto abi = function->getAttrOfType<IntegerAttr>("tla_dist.udma_state_abi");
        int64_t version = abi ? abi.getInt() : 0;
        if (version != 0 && version != 1)
            return fail("unsupported internal UDMA state ABI");
        if (function == entries.front())
            stateAbi = version;
        else if (stateAbi != version)
            return fail("MIX sides disagree on internal UDMA state ABI");
        unsigned marked = 0;
        for (unsigned index = 0; index < function.getNumArguments(); ++index) {
            if (!function.getArgAttr(index, "tla_dist.udma_state"))
                continue;
            ++marked;
            if (!version || index + 1 != function.getNumArguments() ||
                !function.getArgument(index).getType().isSignlessInteger(64))
                return fail("invalid internal UDMA state tail argument");
        }
        if (marked != static_cast<unsigned>(version))
            return fail("missing or duplicate internal UDMA state argument");
    }
    llvm::json::Array transports;
    unsigned transportMask = 0;
    if (auto mask = module->getAttrOfType<IntegerAttr>("tla_dist.collective_transports"))
        transportMask = mask.getInt();
    const char* transportNames[] = {"auto", "mte", "rdma", "udma"};
    for (unsigned index = 0; index < 4; ++index)
        if (transportMask & (1U << index))
            transports.push_back(transportNames[index]);
    if (transportMask & ~15U || static_cast<bool>(transportMask & 8U) != static_cast<bool>(stateAbi))
        return fail("collective transport metadata disagrees with internal state ABI");
    llvm::json::Array icachePrefetchCores;
    if (module.lookupSymbol<func::FuncOp>("_mlir_ciface_tla_icache_prefetch_aic"))
        icachePrefetchCores.push_back("aic");
    if (module.lookupSymbol<func::FuncOp>("_mlir_ciface_tla_icache_prefetch_aiv"))
        icachePrefetchCores.push_back("aiv");
    std::string launchMode = mode;
    if (singleMix)
        launchMode = "mix_aiv_1_0";
    else if (mixed)
        launchMode =
            module->hasAttr("tla_dist.mte_mixed_sync") ? (subblocks == 1 ? "mix_mte_1_1" : "mix_mte_1_2") : "mix";
    else if (module->hasAttr("tla_dist.mte_world_sync"))
        launchMode = "aiv_mte_sync";
    return llvm::json::Object{
        {"schema_version", 2},
        {"entrypoint", entrypoint},
        {"kernel_mode", launchMode},
        {"sync_state_abi", stateAbi},
        {"sync_state_tail_bytes", stateAbi ? 8 : 0},
        {"collective_transports", std::move(transports)},
        {"icache_prefetch_cores", std::move(icachePrefetchCores)},
        {"target_arch", "c310"},
        {"aiv_subblock_count", subblocks},
        {"uses_scalar_print", false},
        {"uses_tensor_print", false},
        {"uses_debug_tunnel", false},
        {"print_argument_layout", llvm::json::Array{}},
        {"simt_print_formats", nullptr},
        {"print_helper_core", nullptr},
        {"local_print_positions", llvm::json::Array{}},
        {"tensor_records", llvm::json::Array{}}};
}

int main(int argc, char** argv)
{
    llvm::InitLLVM y(argc, argv);

    DialectRegistry registry;
    tla::tools::registerTlaCompileDialectsAndTranslations(registry);
    tla::registerTlaPasses();

    mlir::registerPassManagerCLOptions();
    llvm::cl::ParseCommandLineOptions(argc, argv, "tla-dist-compile\n");

    MLIRContext context(registry);
    context.allowUnregisteredDialects(allowUnregistered);
    tla::tools::loadTlaCompileDialects(context);

    PassManager tlaPm(&context);
    tla::tools::buildTlaDistCompilePassManagers(context, tlaPm);
    auto _ignoreTla = mlir::applyPassManagerCLOptions(tlaPm);

    if (printPipeline == "all" || printPipeline == "mlir") {
        tlaPm.printAsTextualPipeline(llvm::outs());
        llvm::outs() << "\n";
        return 0;
    } else if (printPipeline != "none") {
        llvm::errs() << "--print-pipeline flag not recognized. Available values: {none, mlir, all}.\n";
        return 1;
    }

    if (!runtimeMetadataPath.empty() && emitAction != "mlir") {
        llvm::errs() << "--tla-dist-runtime-metadata requires --emit=mlir.\n";
        return 1;
    }
    if (!runtimeMetadataPath.empty() && runtimeMetadataPath == outputFilename) {
        llvm::errs() << "MLIR and runtime metadata require different output paths.\n";
        return 1;
    }

    std::string errorMessage;
    auto file = mlir::openInputFile(inputFilename, &errorMessage);
    if (!file) {
        llvm::errs() << "Failed to open input: " << errorMessage << "\n";
        return 1;
    }

    llvm::SourceMgr sourceMgr;
    sourceMgr.AddNewSourceBuffer(std::move(file), llvm::SMLoc());
    SourceMgrDiagnosticHandler diagnosticHandler(sourceMgr, &context);
    ParserConfig parseConfig(&context);
    OwningOpRef<ModuleOp> moduleRef = parseSourceFile<ModuleOp>(sourceMgr, parseConfig);
    if (!moduleRef) {
        llvm::errs() << "Failed to parse input MLIR.\n";
        return 1;
    }

    if (emitAction == "tlair") {
        std::unique_ptr<llvm::ToolOutputFile> outFile = mlir::openOutputFile(outputFilename, &errorMessage);
        if (!outFile) {
            llvm::errs() << "Failed to open output: " << errorMessage << "\n";
            return 1;
        }
        moduleRef->print(outFile->os());
        outFile->keep();
        return 0;
    }

    if (emitAction == "tla-mlir" || emitAction == "tla-mlir-no-verify") {
        PassManager frontendPm(&context);
        ::tla::buildTlaPipeline(frontendPm);
        if (emitAction == "tla-mlir-no-verify")
            frontendPm.enableVerifier(false);
        auto _ignoreFrontend = mlir::applyPassManagerCLOptions(frontendPm);
        if (failed(frontendPm.run(moduleRef.get()))) {
            llvm::errs() << "Failed to run Tla frontend pipeline.\n";
            return 1;
        }
        std::unique_ptr<llvm::ToolOutputFile> outFile = mlir::openOutputFile(outputFilename, &errorMessage);
        if (!outFile) {
            llvm::errs() << "Failed to open output: " << errorMessage << "\n";
            return 1;
        }
        moduleRef->print(outFile->os());
        outFile->keep();
        return 0;
    }

    std::string outputText;
    std::string pipelineError;
    if (!tla::tools::runTlaCompilePipelinesWithManagers(
            moduleRef.get(), emitAction, tlaPm, outputText, pipelineError)) {
        llvm::errs() << pipelineError << "\n";
        return 1;
    }

    // The pipeline has succeeded; inspect its final module before publishing outputs.
    std::optional<llvm::json::Object> metadata;
    if (!runtimeMetadataPath.empty()) {
        auto collected = collectRuntimeMetadata(moduleRef.get());
        if (failed(collected))
            return 1;
        metadata = std::move(*collected);
    }

    std::unique_ptr<llvm::ToolOutputFile> outFile = mlir::openOutputFile(outputFilename, &errorMessage);
    if (!outFile) {
        llvm::errs() << "Failed to open output: " << errorMessage << "\n";
        return 1;
    }
    std::unique_ptr<llvm::ToolOutputFile> metadataFile;
    if (metadata) {
        metadataFile = mlir::openOutputFile(runtimeMetadataPath, &errorMessage);
        if (!metadataFile) {
            llvm::errs() << "Failed to open runtime metadata output: " << errorMessage << "\n";
            return 1;
        }
        metadataFile->os() << llvm::json::Value(std::move(*metadata)) << '\n';
        metadataFile->os().flush();
        if (metadataFile->os().has_error()) {
            llvm::errs() << "Failed to write runtime metadata output.\n";
            return 1;
        }
    }
    outFile->os() << outputText;
    outFile->os().flush();
    if (outFile->os().has_error()) {
        llvm::errs() << "Failed to write MLIR output.\n";
        return 1;
    }
    outFile->keep();
    if (metadataFile)
        metadataFile->keep();
    return 0;
}
