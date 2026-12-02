// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This file is a part of the CANN Open Software.
// Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include <algorithm>

#include "Dialect/TlaDist/IR/TlaDistOps.h"
#include "Dialect/Tla/IR/TlaOps.h"
#include "Passes/TlaDistPasses.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/ADT/STLExtras.h"
using namespace mlir;
namespace tla_dist {
namespace {
constexpr int64_t userUbLimit = 188 * 1024;
// Prove uniformity among the AIVs of this launch, never from arbitrary GM loads.
// WORLD PEs using the same loop trip count remains the collective caller contract.
bool locallyUniform(Value value, func::FuncOp function, llvm::SmallPtrSetImpl<Operation*>& visiting, unsigned& budget)
{
    if (budget == 0)
        return false;
    --budget;
    if (auto arg = dyn_cast<BlockArgument>(value)) {
        if (arg.getOwner() == &function.getBody().front())
            return true;
        auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
        if (!loop || arg.getArgNumber() != 0)
            return false;
        return locallyUniform(loop.getLowerBound(), function, visiting, budget) &&
               locallyUniform(loop.getUpperBound(), function, visiting, budget) &&
               locallyUniform(loop.getStep(), function, visiting, budget);
    }
    auto* op = value.getDefiningOp();
    if (!op || !visiting.insert(op).second)
        return false;
    StringRef name = op->getName().getStringRef();
    bool arithmetic = llvm::StringSwitch<bool>(name)
                          .Case("arith.constant", true)
                          .Case("arith.addi", true)
                          .Case("arith.subi", true)
                          .Case("arith.muli", true)
                          .Case("arith.divsi", true)
                          .Case("arith.divui", true)
                          .Case("arith.remsi", true)
                          .Case("arith.remui", true)
                          .Case("arith.minsi", true)
                          .Case("arith.minui", true)
                          .Case("arith.maxsi", true)
                          .Case("arith.maxui", true)
                          .Case("arith.cmpi", true)
                          .Case("arith.select", true)
                          .Case("arith.index_cast", true)
                          .Case("arith.index_castui", true)
                          .Case("arith.extsi", true)
                          .Case("arith.extui", true)
                          .Case("arith.trunci", true)
                          .Case("arith.andi", true)
                          .Case("arith.ori", true)
                          .Case("arith.xori", true)
                          .Case("arith.shli", true)
                          .Case("arith.shrsi", true)
                          .Case("arith.shrui", true)
                          .Case("arith.ceildivsi", true)
                          .Case("arith.ceildivui", true)
                          .Case("arith.floordivsi", true)
                          .Default(false);
    bool allowed = arithmetic || name == "builtin.unrealized_conversion_cast" || name == "memref.dim" ||
                   name == "memref.extract_strided_metadata" || name == "tla.arch.block_num";
    bool result = allowed && op->getNumRegions() == 0 && llvm::all_of(op->getOperands(), [&](Value operand) {
                      return locallyUniform(operand, function, visiting, budget);
                  });
    visiting.erase(op);
    return result;
}
class ValidateSyncContractPass final : public PassWrapper<ValidateSyncContractPass, OperationPass<ModuleOp>> {
public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ValidateSyncContractPass)
    StringRef getArgument() const override { return "tla_dist-validate-sync-contract"; }
    void runOnOperation() override
    {
        auto result = getOperation().walk([&](Operation* op) {
            bool collective = isa<SyncAllOp, BarrierAllOp>(op);
            if (isa<SignalOp>(op)) {
                getOperation()->setAttr("tla_dist.sync_resources", UnitAttr::get(&getContext()));
            }
            if (!collective)
                return WalkResult::advance();
            auto fail = [&](StringRef text) {
                op->emitOpError(text);
                return WalkResult::interrupt();
            };
            auto function = op->getParentOfType<func::FuncOp>();
            if (!function)
                return fail("requires a lowered kernel function");
            auto core = function->getAttrOfType<hivm::TFuncCoreTypeAttr>(hivm::TFuncCoreTypeAttr::name);
            auto transport = cast<SyncTransportAttr>(op->getAttr("transport")).getValue();
            if (!core || core.getFuncCoreType() == hivm::TFuncCoreType::AIC ||
                (transport == SyncTransport::AUTO && core.getFuncCoreType() != hivm::TFuncCoreType::AIV))
                return fail("AUTO requires a single AIV entry; AIC participation is unsupported");
            unsigned mask = 0;
            if (auto old = getOperation()->getAttrOfType<IntegerAttr>("tla_dist.collective_transports"))
                mask = old.getInt();
            mask |= 1U << static_cast<unsigned>(transport);
            getOperation()->setAttr(
                "tla_dist.collective_transports", IntegerAttr::get(IntegerType::get(&getContext(), 32), mask));
            if (transport == SyncTransport::AUTO || transport == SyncTransport::RDMA)
                getOperation()->setAttr("tla_dist.sync_resources", UnitAttr::get(&getContext()));
            if (transport == SyncTransport::UDMA)
                function->setAttr("tla_dist.udma_state_abi", IntegerAttr::get(IntegerType::get(&getContext(), 32), 1));
            if (transport != SyncTransport::AUTO) {
                getOperation()->setAttr("tla_dist.mte_world_sync", UnitAttr::get(&getContext()));
                if (core.getFuncCoreType() == hivm::TFuncCoreType::MIX)
                    getOperation()->setAttr("tla_dist.mte_mixed_sync", UnitAttr::get(&getContext()));
            }
            for (Operation* parent = op->getParentOp(); parent != function.getOperation();
                 parent = parent->getParentOp()) {
                if (isa<scf::IfOp, scf::WhileOp>(parent))
                    return fail("collective cannot be nested in a dynamic if/while");
                if (auto loop = dyn_cast<scf::ForOp>(parent)) {
                    llvm::SmallPtrSet<Operation*, 16> visiting;
                    unsigned budget = 1024;
                    if (!locallyUniform(loop.getLowerBound(), function, visiting, budget) ||
                        !locallyUniform(loop.getUpperBound(), function, visiting, budget) ||
                        !locallyUniform(loop.getStep(), function, visiting, budget))
                        return fail("collective loop bounds and step must be uniform across local AIVs");
                }
            }
            if (transport == SyncTransport::AUTO ||
                ((transport == SyncTransport::RDMA || transport == SyncTransport::UDMA) &&
                 core.getFuncCoreType() == hivm::TFuncCoreType::AIV))
                getOperation()->setAttr("tla_dist.single_mix_aiv", UnitAttr::get(&getContext()));
            return WalkResult::advance();
        });
        if (result.wasInterrupted())
            signalPassFailure();
    }
};
class AppendSyncStatePass final : public PassWrapper<AppendSyncStatePass, OperationPass<ModuleOp>> {
public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AppendSyncStatePass)
    StringRef getArgument() const override { return "tla_dist-append-sync-state"; }
    void runOnOperation() override
    {
        for (auto function : getOperation().getOps<func::FuncOp>()) {
            if (!function->hasAttr("tla_dist.udma_state_abi") || function.isDeclaration())
                continue;
            unsigned tail = function.getNumArguments();
            function.insertArgument(
                tail, IntegerType::get(&getContext(), 64), DictionaryAttr::get(&getContext()), function.getLoc());
            function.setArgAttr(tail, "tla_dist.udma_state", UnitAttr::get(&getContext()));
        }
    }
};
class FinalizeSyncMetadataPass final : public PassWrapper<FinalizeSyncMetadataPass, OperationPass<ModuleOp>> {
public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FinalizeSyncMetadataPass)
    StringRef getArgument() const override { return "tla_dist-finalize-sync-metadata"; }
    void runOnOperation() override
    {
        auto module = getOperation();
        if (module->hasAttr("tla_dist.sync_resources")) {
            for (StringRef key : {"tla.ub_static_bytes", "tla.ub_dynamic_base"}) {
                auto size = module->getAttrOfType<IntegerAttr>(key);
                if (size && size.getInt() > userUbLimit) {
                    module.emitOpError("SHMEM synchronization resources reserve scratch; user UB exceeds 188 KiB");
                    signalPassFailure();
                    return;
                }
            }
            auto budget = module->getAttrOfType<IntegerAttr>("tla.ub_programmable_bytes");
            module->setAttr(
                "tla.ub_programmable_bytes", IntegerAttr::get(
                                                 IntegerType::get(&getContext(), 64),
                                                 budget ? std::min(budget.getInt(), userUbLimit) : userUbLimit));
            module->setAttr("tla_dist.sync_resource_abi", IntegerAttr::get(IntegerType::get(&getContext(), 32), 3));
        }
        if (!module->hasAttr("tla_dist.single_mix_aiv"))
            return;
        func::FuncOp entry;
        for (auto function : module.getOps<func::FuncOp>()) {
            if (function.isDeclaration() || !function->hasAttr("hacc.entry"))
                continue;
            auto core = function->getAttrOfType<hivm::TFuncCoreTypeAttr>(hivm::TFuncCoreTypeAttr::name);
            if (entry || !core || core.getFuncCoreType() != hivm::TFuncCoreType::AIV) {
                module.emitOpError("AUTO requires exactly one AIV entry and no AIC entry");
                signalPassFailure();
                return;
            }
            entry = function;
        }
        if (!entry) {
            module.emitOpError("AUTO is missing its AIV entry");
            signalPassFailure();
            return;
        }
        auto name = (entry.getSymName() + "_mix_aiv").str();
        if (module.lookupSymbol(name)) {
            entry.emitOpError("AUTO export name collision");
            signalPassFailure();
            return;
        }
        entry.setSymName(name);
        entry->setAttr(hivm::TCoreRatioAttr::name, hivm::TCoreRatioAttr::get(&getContext(), 0, 1));
        entry->setAttr("mix_mode", StringAttr::get(&getContext(), "mix"));
        module->setAttr(
            hivm::TModuleCoreTypeAttr::name, hivm::TModuleCoreTypeAttr::get(&getContext(), hivm::TModuleCoreType::MIX));
    }
};
} // namespace
std::unique_ptr<Pass> createValidateSyncContractPass() { return std::make_unique<ValidateSyncContractPass>(); }
std::unique_ptr<Pass> createAppendSyncStatePass() { return std::make_unique<AppendSyncStatePass>(); }
std::unique_ptr<Pass> createFinalizeSyncMetadataPass() { return std::make_unique<FinalizeSyncMetadataPass>(); }
} // namespace tla_dist
