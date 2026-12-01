// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This file is a part of the CANN Open Software.
// Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "Dialect/TlaDist/IR/TlaDistOps.h"
#include "Dialect/Tla/IR/TlaOps.h"
#include "Passes/TlaDistPasses.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include <algorithm>
using namespace mlir;
namespace tla_dist {
namespace {
constexpr int64_t userUbLimit = 188 * 1024;
class ValidateSyncContractPass final : public PassWrapper<ValidateSyncContractPass, OperationPass<ModuleOp>> {
public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ValidateSyncContractPass)
    StringRef getArgument() const override { return "tla_dist-validate-sync-contract"; }
    void runOnOperation() override
    {
        auto result = getOperation().walk([&](Operation* op) {
            bool collective = isa<SyncAllOp, BarrierAllOp>(op);
            if (auto signal = dyn_cast<SignalOp>(op)) {
                if (signal.getOp() == SignalKind::ADD)
                    getOperation()->setAttr("tla_dist.signal_add", UnitAttr::get(&getContext()));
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
            if (transport == SyncTransport::MTE) {
                getOperation()->setAttr("tla_dist.mte_world_sync", UnitAttr::get(&getContext()));
                if (core.getFuncCoreType() == hivm::TFuncCoreType::MIX)
                    getOperation()->setAttr("tla_dist.mte_mixed_sync", UnitAttr::get(&getContext()));
            }
            for (Operation* parent = op->getParentOp(); parent != function.getOperation();
                 parent = parent->getParentOp()) {
                if (isa<scf::IfOp, scf::WhileOp>(parent))
                    return fail("collective cannot be nested in a dynamic if/while");
                if (auto loop = dyn_cast<scf::ForOp>(parent)) {
                    APInt v;
                    if (!matchPattern(loop.getLowerBound(), m_ConstantInt(&v)) ||
                        !matchPattern(loop.getUpperBound(), m_ConstantInt(&v)) ||
                        !matchPattern(loop.getStep(), m_ConstantInt(&v)))
                        return fail("collective for bounds and step must be compile-time constants");
                }
            }
            if (cast<SyncTransportAttr>(op->getAttr("transport")).getValue() == SyncTransport::AUTO)
                getOperation()->setAttr("tla_dist.single_mix_aiv", UnitAttr::get(&getContext()));
            return WalkResult::advance();
        });
        if (result.wasInterrupted())
            signalPassFailure();
    }
};
class FinalizeSyncMetadataPass final : public PassWrapper<FinalizeSyncMetadataPass, OperationPass<ModuleOp>> {
public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FinalizeSyncMetadataPass)
    StringRef getArgument() const override { return "tla_dist-finalize-sync-metadata"; }
    void runOnOperation() override
    {
        auto module = getOperation();
        if (module->hasAttr("tla_dist.signal_add")) {
            for (StringRef key : {"tla.ub_static_bytes", "tla.ub_dynamic_base"}) {
                auto size = module->getAttrOfType<IntegerAttr>(key);
                if (size && size.getInt() > userUbLimit) {
                    module.emitOpError("signal ADD reserves SHMEM scratch; user UB exceeds 188 KiB");
                    signalPassFailure();
                    return;
                }
            }
            auto budget = module->getAttrOfType<IntegerAttr>("tla.ub_programmable_bytes");
            module->setAttr(
                "tla.ub_programmable_bytes", IntegerAttr::get(
                                                 IntegerType::get(&getContext(), 64),
                                                 budget ? std::min(budget.getInt(), userUbLimit) : userUbLimit));
            module->setAttr("tla_dist.signal_resource_abi", IntegerAttr::get(IntegerType::get(&getContext(), 32), 1));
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
std::unique_ptr<Pass> createFinalizeSyncMetadataPass() { return std::make_unique<FinalizeSyncMetadataPass>(); }
} // namespace tla_dist
