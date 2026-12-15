// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "Dialect/Tla/IR/TlaOps.h"
#include "Dialect/TlaDist/IR/TlaDistDialect.h"
#include "Dialect/TlaDist/IR/TlaDistOps.h"
#include "Passes/TlaDistPasses.h"
#include "host_device/shmem_common_types.h"

#include "Passes/PipelineExtension.h"
#include "Passes/TlaTensorDescriptor.h"
#include "bishengir/Dialect/HIVMRegbaseIntrins/IR/HIVMRegbaseIntrins.h"
#include "Passes/TlaTensorToMemref.h"

#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/InferIntRangeInterface.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <string>
#include <type_traits>
#include <optional>

using namespace mlir;

namespace tla_dist {
namespace {

constexpr llvm::StringLiteral kRdmaBackendAttr = "tla_dist.rdma_backend";

StringRef rdmaBackend(ModuleOp module)
{
    Attribute attr = module->getAttr(kRdmaBackendAttr);
    if (!attr)
        return "NONE";
    auto backend = dyn_cast<StringAttr>(attr);
    return backend ? backend.getValue() : StringRef();
}

bool rdmaEnabled(Operation* op) { return rdmaBackend(op->getParentOfType<ModuleOp>()) != "NONE"; }

bool isInsideVectorRegion(Operation* op)
{
    for (Operation* parent = op ? op->getParentOp() : nullptr; parent; parent = parent->getParentOp()) {
        if (parent->getName().getStringRef() == "tla.vector")
            return true;
    }
    return false;
}

void annotateAivRuntimeCall(func::FuncOp function)
{
    MLIRContext* context = function.getContext();
    function->setAttr(hacc::stringifyEnum(hacc::HACCToLLVMIRTranslateAttr::ALWAYS_INLINE), UnitAttr::get(context));
    function->setAttr(hivm::TFuncCoreTypeAttr::name, hivm::TFuncCoreTypeAttr::get(context, hivm::TFuncCoreType::AIV));
    function->setAttr("llvm.emit_c_interface", UnitAttr::get(context));
}

func::FuncOp getOrCreateAivRuntimeCall(
    ModuleOp module, StringRef name, ArrayRef<Type> operandTypes, ArrayRef<Type> resultTypes = {})
{
    func::FuncOp function = ::tla::getOrCreateRuntimeCall(module, name, operandTypes, resultTypes);
    annotateAivRuntimeCall(function);
    return function;
}

// SIMT callees take scalar values (including byte addresses) with the Davinci callable convention.
func::FuncOp getOrCreateSimtCallableFunc(
    ModuleOp module, StringRef name, ArrayRef<Type> operandTypes, ArrayRef<Type> resultTypes = {})
{
    auto fn = ::tla::getOrCreateRuntimeCall(module, name, operandTypes, resultTypes);
    auto* ctx = module.getContext();
    fn->setAttr(hacc::stringifyEnum(hacc::HACCToLLVMIRTranslateAttr::ALWAYS_INLINE), UnitAttr::get(ctx));
    fn->setAttr(hivm::TFuncCoreTypeAttr::name, hivm::TFuncCoreTypeAttr::get(ctx, hivm::TFuncCoreType::AIV));
    fn->setAttr(hivm_regbaseintrins::kDavinciCallingConvAttrName, hivm_regbaseintrins::SIMT_CallableAttr::get(ctx));
    return fn;
}

// Dynamic GM kernel arguments use a four-slot memref ABI, whereas linear
// pointer-backed GM views and the copy/SHMEM C-interface templates use rank 2.
// Build a private descriptor for a copy operand. Other users retain the
// original tensor descriptor and its base representation.
FailureOr<Value> normalizeLinearGmCopyOperand(Value tensor, OpBuilder& builder)
{
    auto operation = tensor.getDefiningOp<::tla::TensorDescOp>();
    if (!operation)
        return failure();
    Value base = operation.getBase();
    auto baseType = dyn_cast<MemRefType>(base.getType());
    if (!baseType || baseType.getRank() != 4)
        return failure();
    // Only a logical rank-2 tensor maps directly to the first two ABI dimensions.
    SmallVector<int64_t, 2> coordLeaves;
    if (failed(::tla::getTlaIndexTreeLeaves(operation.getResult().getType().getCoord().getTree(), coordLeaves)) ||
        coordLeaves.size() != 2)
        return failure();
    auto info = ::tla::decodeTensorTypeInfo(operation.getResult().getType());
    if (failed(info) || info->addressSpace != "gm" || info->rank != 2 || !::tla::isLinearLayout(info->layoutTag))
        return failure();

    auto metadata = builder.create<mlir::memref::ExtractStridedMetadataOp>(operation.getLoc(), base);
    auto layout = StridedLayoutAttr::get(
        builder.getContext(), ShapedType::kDynamic, ArrayRef<int64_t>{ShapedType::kDynamic, ShapedType::kDynamic});
    auto runtimeType = MemRefType::get(
        {ShapedType::kDynamic, ShapedType::kDynamic}, baseType.getElementType(), layout, baseType.getMemorySpace());
    // Preserve the storage offset and root layout. Tile coordinates remain in
    // tensor_desc and must not be applied here (the runtime applies them once).
    Value normalized = builder
                           .create<mlir::memref::ReinterpretCastOp>(
                               operation.getLoc(), runtimeType, base, metadata.getOffset(),
                               ValueRange{metadata.getSizes()[0], metadata.getSizes()[1]},
                               ValueRange{metadata.getStrides()[0], metadata.getStrides()[1]})
                           .getResult();
    Operation* copyDescriptor = builder.clone(*operation.getOperation());
    copyDescriptor->setOperand(0, normalized);
    return copyDescriptor->getResult(0);
}

// Mark the original kernel before SHMEM pointer lowering and MIX splitting.
constexpr llvm::StringLiteral kCommKernelAttr = "tla_dist.contains_communication";

bool containsCommunication(func::FuncOp function)
{
    return function
        .walk([](Operation* op) {
            return op->getName().getDialectNamespace() == TlaDistDialect::getDialectNamespace() ?
                       WalkResult::interrupt() :
                       WalkResult::advance();
        })
        .wasInterrupted();
}

int64_t constant(Value value)
{
    llvm::APInt bits;
    return matchPattern(value, m_ConstantInt(&bits)) ? bits.getSExtValue() : -1;
}

// MTE stages whole 32-byte UB blocks for each row, even when the last block
// contains only a few payload bytes. Dynamic extents remain caller-managed.
LogicalResult checkMteScratch(
    Operation* op, const ::tla::TensorDescriptor& src, const ::tla::TensorDescriptor& dst,
    const ::tla::TensorDescriptor& ub)
{
    auto capacity = ::tla::getStaticAllocationElementCount(ub.base);
    int64_t rows = std::min(constant(src.originShape[0]), constant(dst.originShape[0]));
    int64_t cols = std::min(constant(src.originShape[1]), constant(dst.originShape[1]));
    int64_t row = constant(ub.coord[0]), col = constant(ub.coord[1]);
    int64_t stride = constant(ub.stride[0]), colStride = constant(ub.stride[1]);
    if (failed(capacity) || rows <= 0 || cols <= 0 || row < 0 || col < 0 || stride <= 0 || colStride <= 0)
        return success();
    if (col > *capacity / colStride || row > (*capacity - col * colStride) / stride)
        return op->emitOpError("MTE scratch offset exceeds allocation");
    int64_t available = *capacity - col * colStride - row * stride;
    int64_t elementsPerBlock = 256 / ub.elementType.getIntOrFloatBitWidth();
    if ((cols - 1) / elementsPerBlock + 1 > available / rows / elementsPerBlock)
        return op->emitOpError("MTE scratch allocation is too small for 32-byte padded rows");
    return success();
}

struct ControlRange {
    Value address;
    int64_t offset;
    int64_t bytes;
};

// A zero requested size selects all contiguous WQE slots in the scratch tile.
FailureOr<ControlRange> controlRange(Operation* op, const ::tla::TensorDescriptor& desc, int64_t bytes)
{
    auto capacity = ::tla::getStaticAllocationElementCount(desc.base);
    if (failed(capacity) || desc.addrspace != "ub" || desc.layoutTag != ::LayoutTag::RowMajor ||
        !desc.elementType.isIntOrFloat() || cast<::tla::PtrType>(desc.base.getType()).getAlignment() % 32 != 0)
        return op->emitOpError("requires a statically sized, 32-byte aligned UB allocation"), failure();
    int64_t bits = desc.elementType.getIntOrFloatBitWidth();
    int64_t row = constant(desc.coord[0]), col = constant(desc.coord[1]);
    int64_t rows = constant(desc.originShape[0]), cols = constant(desc.originShape[1]);
    int64_t stride = constant(desc.stride[0]);
    if (bits < 8 || bits % 8 || row < 0 || col < 0 || rows <= 0 || cols <= 0 || stride < cols ||
        constant(desc.stride[1]) != 1)
        return op->emitOpError("requires a statically known contiguous UB scratch region"), failure();
    int64_t elementBytes = bits / 8;
    if (!bytes) {
        int64_t contiguousRows = stride == cols ? rows : 1;
        if (contiguousRows > *capacity / cols)
            return op->emitOpError("UDMA workspace exceeds allocation"), failure();
        bytes = contiguousRows * cols * elementBytes / 64 * 64;
        if (!bytes)
            return op->emitOpError("UDMA requires at least one 64-byte WQE slot"), failure();
    }
    int64_t requiredElements = (bytes + elementBytes - 1) / elementBytes;
    int64_t requiredRows = (requiredElements - 1) / cols + 1;
    if (rows < requiredRows || (requiredRows > 1 && stride != cols))
        return op->emitOpError("UB scratch tile has insufficient contiguous space"), failure();

    // Check the element offset before multiplying row by stride.
    if (col > *capacity || row > (*capacity - col) / stride)
        return op->emitOpError("UB scratch offset exceeds allocation"), failure();
    int64_t offsetElements = row * stride + col;
    if (*capacity - offsetElements < requiredElements)
        return op->emitOpError("UB scratch exceeds remaining allocation capacity"), failure();
    int64_t offsetBytes = offsetElements * elementBytes;
    if (offsetBytes % 32 != 0)
        return op->emitOpError("UB scratch tile start must be 32-byte aligned"), failure();

    auto ptr = desc.base.getDefiningOp<::tla::IntToPtrOp>();
    return ControlRange{ptr.getAddr(), offsetBytes, bytes};
}

FailureOr<Value> buildControlBuffer(
    Operation* op, const ::tla::TensorDescriptor& desc, int64_t bytes, PatternRewriter& rewriter)
{
    auto range = controlRange(op, desc, bytes);
    if (failed(range))
        return failure();
    Location loc = op->getLoc();
    Value address = ::tla::castValueToI64(rewriter, loc, range->address);
    if (range->offset)
        address =
            rewriter.create<arith::AddIOp>(loc, address, rewriter.create<arith::ConstantIntOp>(loc, range->offset, 64));
    auto space = cast<MemRefType>(desc.bridgedBaseMemrefType).getMemorySpace();
    auto bufferType = MemRefType::get({range->bytes}, rewriter.getI8Type(), AffineMap(), space);
    Value buffer = rewriter.create<hivm::PointerCastOp>(loc, bufferType, address).getResult();
    // Match the descriptor ABI of the device helper. A fully static memref
    // would let HIVMC select its bare-pointer calling convention for quiet.
    return ::tla::castMemrefToType(rewriter, loc, buffer, ::tla::getDynamicStridedMemrefType(bufferType));
}

bool usesAutoSync(Operation* op)
{
    for (auto* parent = op->getParentOp(); parent; parent = parent->getParentOp())
        if (parent->hasAttr("tla.auto_sync"))
            return true;
    return false;
}

void callUdma(OpBuilder& builder, ModuleOp module, Location loc, StringRef name, ValueRange args)
{
    SmallVector<Type> types(args.getTypes());
    builder.create<func::CallOp>(loc, getOrCreateAivRuntimeCall(module, name, types), args);
}

// Zero means the loop is empty or its execution count is not proven.
uint64_t positiveTrips(scf::ForOp loop)
{
    if (!loop)
        return 0;
    int64_t lo = constant(loop.getLowerBound()), hi = constant(loop.getUpperBound()), step = constant(loop.getStep());
    return lo >= 0 && hi > lo && step > 0 ? 1 + (hi - lo - 1) / step : 0;
}

// Never speculate a validation across a branch, a potentially empty loop
// or an input defined by the loop. Constants can be rematerialized.
Operation* validationPoint(Operation* op, ValueRange inputs)
{
    while (auto loop = dyn_cast<scf::ForOp>(op->getParentOp())) {
        if (!positiveTrips(loop) || llvm::any_of(inputs, [&](Value v) {
                return constant(v) < 0 && loop.getRegion().isAncestor(v.getParentRegion());
            }))
            break;
        op = loop;
    }
    return op;
}

// Use the actual SSA extents after cropping. A signed min with a constant
// alone does not exclude negative values wrapping to uint32_t in TensorDesc.
std::optional<ConstantIntRanges> extentRange(Value v, unsigned depth = 0)
{
    if (depth > 16)
        return std::nullopt;
    if (auto arg = dyn_cast<BlockArgument>(v)) {
        auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
        if (!positiveTrips(loop) || loop.getInductionVar() != v)
            return std::nullopt;
        unsigned width = ConstantIntRanges::getStorageBitwidth(v.getType());
        return ConstantIntRanges::fromSigned(
            llvm::APInt(width, constant(loop.getLowerBound())), llvm::APInt(width, constant(loop.getUpperBound()) - 1));
    }
    auto op = dyn_cast<InferIntRangeInterface>(v.getDefiningOp());
    if (!op || op->getNumResults() != 1 || op->getNumOperands() > 2)
        return std::nullopt;
    SmallVector<ConstantIntRanges, 2> inputs;
    for (Value operand : op->getOperands()) {
        auto range = extentRange(operand, depth + 1);
        if (!range)
            return std::nullopt;
        inputs.push_back(*range);
    }
    std::optional<ConstantIntRanges> result;
    op.inferResultRanges(inputs, [&](Value output, const ConstantIntRanges& range) {
        if (v == output)
            result = range;
    });
    return result;
}

uint64_t maxTileRequests(Operation* op)
{
    auto dst = op->getOperand(0).getDefiningOp<::tla::TensorDescOp>();
    auto src = op->getOperand(1).getDefiningOp<::tla::TensorDescOp>();
    if (!src || !dst)
        return 0;
    auto upper = [](Value extent) -> uint64_t {
        auto range = extentRange(extent);
        if (!range || range->smin().isNegative() || range->smax().ugt(UINT32_MAX))
            return 0;
        return range->smax().getZExtValue();
    };
    uint64_t rows = std::min(upper(src.getOriginShape0()), upper(dst.getOriginShape0()));
    uint64_t cols = std::min(upper(src.getOriginShape1()), upper(dst.getOriginShape1()));
    Type element = src.getResult().getType().getPtr().getPointee();
    if (!rows || !cols || !element.isIntOrFloat())
        return 0;
    uint64_t width = element.getIntOrFloatBitWidth();
    if (width < 8 || width % 8)
        return 0;
    // Counting each row separately is also an upper bound for a coalesced
    // transfer. Each row may itself split into several 256 MiB requests.
    uint64_t limit = (256ULL << 20) / (width / 8);
    return rows * (1 + (cols - 1) / limit);
}

// Track the DEFER sites that can still have live WQEs at a program point.
// Joins are unions. SUBMIT kills all reaching defers for just its own handle.
class SubmissionFlow {
    using Pending = llvm::SetVector<Operation*>;
    ModuleOp module;
    DenseMap<Value, Value> slots;
    DenseMap<Operation*, ControlRange> buffers;
    llvm::SmallPtrSet<Operation*, 4> dynamicTiles;

    static Value state(Operation* op) { return op->getNumOperands() == 6 ? op->getOperand(5) : Value{}; }

    // The frontend can emit a fresh integer conversion at every call site,
    // before CSE. Compare identical casts of the same input, never truncations.
    static Operation* indexCast(Value v)
    {
        Operation* op = v.getDefiningOp();
        if (!op || op->getNumOperands() != 1 || op->getNumResults() != 1)
            return nullptr;
        if (isa<arith::ExtSIOp, arith::ExtUIOp, UnrealizedConversionCastOp>(op) ||
            (isa<arith::IndexCastOp>(op) && v.getType().isInteger(64)))
            return op;
        return nullptr;
    }

    static bool equal(Value a, Value b)
    {
        if (a == b || (constant(a) >= 0 && constant(a) == constant(b)))
            return true;
        auto* lhs = indexCast(a);
        auto* rhs = indexCast(b);
        return lhs && rhs && lhs->getName() == rhs->getName() && a.getType() == b.getType() &&
               equal(lhs->getOperand(0), rhs->getOperand(0));
    }

    static bool distinct(Value a, Value b)
    {
        return constant(a) >= 0 && constant(b) >= 0 && constant(a) != constant(b);
    }

    // Queue metadata is fixed throughout a kernel. Reuse a check only if its
    // insertion point dominates this request in structured control flow.
    struct QueueCheck {
        Operation* before;
        Value pe, qp;
    };
    SmallVector<QueueCheck> queueChecks;
    llvm::SmallPtrSet<Operation*, 4> quiets;

    void prepareQueue(Operation* op)
    {
        if (!isa<GetNbiOp, PutNbiOp, QuietOp>(op) || op->getAttrOfType<StringAttr>("transport").getValue() != "udma")
            return;
        unsigned first = isa<QuietOp>(op) ? 0 : 2;
        Value pe = op->getOperand(first), qp = op->getOperand(first + 1);
        if (!state(op) && !quiets.contains(op) && pe.getType().isInteger(32) && qp.getType().isInteger(32))
            return;
        Operation* before = validationPoint(op, {pe, qp});
        bool checked = llvm::any_of(queueChecks, [&](const QueueCheck& check) {
            auto* ancestor = check.before->getBlock()->findAncestorOpInBlock(*op);
            return ancestor && (ancestor == check.before || check.before->isBeforeInBlock(ancestor)) &&
                   equal(check.pe, pe) && equal(check.qp, qp);
        });
        OpBuilder builder(before);
        if (!checked) {
            auto wide = [&](Value value) -> Value {
                if (constant(value) >= 0)
                    return builder.create<arith::ConstantIntOp>(op->getLoc(), constant(value), 64);
                return ::tla::castValueToI64(builder, op->getLoc(), value);
            };
            callUdma(builder, module, op->getLoc(), "shmem_udma_validate_queue", {wide(pe), wide(qp)});
            queueChecks.push_back({before, pe, qp});
        }
        builder.setInsertionPoint(op);
        for (unsigned i : {first, first + 1})
            if (op->getOperand(i).getType().isInteger(64))
                op->setOperand(
                    i, builder.create<arith::TruncIOp>(op->getLoc(), builder.getI32Type(), op->getOperand(i)));
    }

    // All uses of this state must be in a block ending in an unconditional
    // SUBMIT, or in fixed-trip DEFER loops inside it. The count starts at zero
    // after initialization and after every successful execution of that block.
    void proveCapacity(Value handle)
    {
        Operation* last = nullptr;
        for (Operation* op : handle.getUsers()) {
            if (op->getAttrOfType<StringAttr>("action").getValue() != "submit")
                continue;
            if (last && op->getBlock() != last->getBlock())
                return;
            if (!last || last->isBeforeInBlock(op))
                last = op;
        }
        if (!last)
            return;
        auto workspace = buffers.lookup(last);
        uint64_t capacity = std::min<int64_t>(workspace.bytes / 64, INT32_MAX);
        uint64_t total = 0;
        Operation* first = last;
        for (Operation* op : handle.getUsers()) {
            auto range = buffers.lookup(op);
            if (range.address != workspace.address || range.offset != workspace.offset ||
                range.bytes != workspace.bytes)
                return;
            uint64_t count = maxTileRequests(op);
            if (!count || count > capacity - total)
                return;
            while (op->getBlock() != last->getBlock()) {
                auto loop = dyn_cast<scf::ForOp>(op->getParentOp());
                uint64_t trips = positiveTrips(loop);
                if (!trips || trips > (capacity - total) / count)
                    return;
                count *= trips;
                op = loop;
            }
            if (last->isBeforeInBlock(op))
                return;
            if (op->isBeforeInBlock(first))
                first = op;
            total += count;
        }
        // controlRange already proved that the offset is a multiple of 32.
        if (!workspace.address.getParentRegion()->isAncestor(first->getParentRegion()))
            return;
        int64_t address = constant(workspace.address);
        if (address < 0) {
            OpBuilder builder(validationPoint(first, {workspace.address}));
            callUdma(
                builder, module, first->getLoc(), "shmem_udma_validate_alignment",
                {::tla::castValueToI64(builder, first->getLoc(), workspace.address)});
        } else if (address % 32) {
            return;
        }
        for (Operation* op : handle.getUsers())
            groupBounds[op] = static_cast<int32_t>(total);
    }

    static bool separateAllocations(Value a, Value b)
    {
        // Do not assume disjointness for addresses selected by control flow.
        auto allocation = [](Value v) {
            return v.getDefiningOp() && v.getDefiningOp()->hasAttr(::tla::kAllocSizeBytesMetadataAttrName);
        };
        return !equal(a, b) && allocation(a) && allocation(b);
    }

    static bool overlap(ControlRange a, ControlRange b)
    {
        if (a.address == b.address)
            return a.offset < b.offset + b.bytes && b.offset < a.offset + a.bytes;
        return !separateAllocations(a.address, b.address);
    }

    LogicalResult checkWrite(Operation* op, Value dst, const Pending& pending)
    {
        auto type = dyn_cast<::tla::TlaTensorType>(dst.getType());
        if (!type || type.getPtr().getAddrspace() != ::AddressSpace::ub)
            return success();
        auto desc = dst.getDefiningOp<::tla::TensorDescOp>();
        auto ptr = desc ? desc.getBase().getDefiningOp<::tla::IntToPtrOp>() : ::tla::IntToPtrOp{};
        for (Operation* prior : pending)
            if (!ptr || !separateAllocations(ptr.getAddr(), buffers.lookup(prior).address) ||
                op->getAttr("event_id") == prior->getAttr("event_id"))
                return op->emitOpError("write may clobber a deferred UDMA workspace or event");
        return success();
    }

    LogicalResult requireSubmitted(Operation* prior, OpBuilder& builder, bool emit)
    {
        // A conditional submit inside a runtime loop can close the group
        // on its last iteration. Check the actual native count on that path.
        auto loop = prior->getParentOfType<scf::ForOp>();
        bool conditionalSubmit = loop && llvm::any_of(state(prior).getUsers(), [&](Operation* user) {
                                     auto action = user->getAttrOfType<StringAttr>("action");
                                     return loop->isAncestor(user) && action && action.getValue() == "submit";
                                 });
        if (!conditionalSubmit && !dynamicTiles.contains(prior))
            return prior->emitOpError("unsubmitted UDMA DEFER at quiet or scope exit");
        if (emit)
            callUdma(builder, module, prior->getLoc(), "shmem_udma_require_submitted", {slots.lookup(state(prior))});
        return success();
    }

    LogicalResult check(Operation* op, Pending& pending, bool emit)
    {
        bool quiet = isa<QuietOp>(op);
        bool udma = op->getAttrOfType<StringAttr>("transport").getValue() == "udma";
        Value handle = state(op);
        auto action = op->getAttrOfType<StringAttr>("action");
        if (!quiet && (handle || !pending.empty())) {
            if (!udma)
                return op->emitOpError("cannot mix transports while UDMA requests are deferred");
            if (op->getNumOperands() < 5)
                return op->emitOpError("requires a UDMA workspace");
            auto ub = op->getOperand(4).getDefiningOp<::tla::TensorDescOp>();
            if (!ub)
                return op->emitOpError("requires a UDMA workspace descriptor");
            auto desc = ::tla::descriptorFromTensorDescOp(ub);
            if (failed(desc))
                return op->emitOpError("invalid UDMA workspace descriptor");
            auto range = controlRange(op, *desc, handle ? 0 : 256);
            if (failed(range))
                return failure();
            buffers[op] = *range;
        }
        if (handle) {
            for (Value tile : op->getOperands().take_front(2)) {
                auto descOp = tile.getDefiningOp<::tla::TensorDescOp>();
                if (!descOp)
                    return op->emitOpError("requires tensor descriptors");
                auto desc = ::tla::descriptorFromTensorDescOp(descOp);
                if (failed(desc))
                    return op->emitOpError("invalid UDMA tensor descriptor");
                for (unsigned i : {0, 1}) {
                    int64_t size = constant(desc->originShape[i]);
                    if (size < 0)
                        dynamicTiles.insert(op);
                    if (!size) {
                        if (action.getValue() == "submit")
                            return op->emitOpError("UDMA SUBMIT requires a non-empty tile");
                        return success();
                    }
                }
            }
        }
        if (!udma) {
            if (quiet && !pending.empty() && op->getNumOperands() == 3)
                return checkWrite(op, op->getOperand(2), pending);
            return success();
        }
        Value pe = op->getOperand(quiet ? 0 : 2), qp = op->getOperand(quiet ? 1 : 3);
        OpBuilder builder(op);
        for (Operation* prior : pending.getArrayRef()) {
            Value other = state(prior), oldPe = prior->getOperand(2), oldQp = prior->getOperand(3);
            bool same = equal(pe, oldPe) && equal(qp, oldQp);
            bool sameEvent = op->getAttr("event_id") == prior->getAttr("event_id");
            if (handle == other) {
                auto a = buffers.lookup(op), b = buffers.lookup(prior);
                if (!same || !sameEvent || op->getName() != prior->getName() || a.address != b.address ||
                    a.offset != b.offset || a.bytes != b.bytes)
                    return op->emitOpError("active SubmitState requires the same direction, PE, QP, UB and event");
                continue;
            }
            if (!quiet && (sameEvent || overlap(buffers.lookup(op), buffers.lookup(prior))))
                return op->emitOpError("deferred UDMA requests require distinct events and non-overlapping UB");
            if (same) {
                if (!quiet)
                    return op->emitOpError("UDMA queue already has deferred requests on another SubmitState");
                if (failed(requireSubmitted(prior, builder, emit)))
                    return failure();
            } else if (emit && !distinct(pe, oldPe) && !distinct(qp, oldQp)) {
                // Different runtime PE/QP inputs can still select the same physical queue.
                SmallVector<Value> args{slots.lookup(other)};
                for (Value v : {pe, qp, oldPe, oldQp}) {
                    if (constant(v) >= 0)
                        args.push_back(builder.create<arith::ConstantIntOp>(op->getLoc(), constant(v), 64));
                    else if (v.getParentRegion()->isAncestor(op->getParentRegion()))
                        args.push_back(::tla::castValueToI64(builder, op->getLoc(), v));
                    else
                        return op->emitOpError("requires loop-invariant UDMA PE and QP inputs");
                }
                callUdma(builder, module, op->getLoc(), "shmem_udma_check_distinct", args);
            }
        }
        if (quiet) {
            if (emit)
                quiets.insert(op);
            pending.remove_if(
                [&](Operation* prior) { return equal(pe, prior->getOperand(2)) && equal(qp, prior->getOperand(3)); });
        } else if (handle) {
            if (action.getValue() == "submit")
                pending.remove_if([&](Operation* prior) { return state(prior) == handle; });
            else
                pending.insert(op);
        }
        return success();
    }

    LogicalResult visit(Block& block, Pending& pending, bool emit)
    {
        for (Operation& op : block) {
            if (auto branch = dyn_cast<scf::IfOp>(op)) {
                Pending other = pending;
                if (failed(visit(branch.getThenRegion().front(), pending, emit)) ||
                    (!branch.getElseRegion().empty() && failed(visit(branch.getElseRegion().front(), other, emit))))
                    return failure();
                pending.insert(other.begin(), other.end());
            } else if (auto loop = dyn_cast<scf::ForOp>(op)) {
                // The transfer only generates or kills sites. One union with
                // the backedge reaches the fixed point, including zero trips.
                Pending backedge = pending;
                if (failed(visit(*loop.getBody(), backedge, false)))
                    return failure();
                for (Operation* prior : backedge)
                    for (Value v : {prior->getOperand(2), prior->getOperand(3), buffers.lookup(prior).address}) {
                        while (auto* cast = indexCast(v))
                            v = cast->getOperand(0);
                        if (constant(v) < 0 && loop.getRegion().isAncestor(v.getParentRegion()))
                            return prior->emitOpError("deferred UDMA resources must be loop invariant");
                    }
                pending.insert(backedge.begin(), backedge.end());
                if (emit) {
                    backedge = pending;
                    if (failed(visit(*loop.getBody(), backedge, true)))
                        return failure();
                }
            } else if (isa<GetNbiOp, PutNbiOp, QuietOp>(op)) {
                if (failed(check(&op, pending, emit)))
                    return failure();
            } else if (!pending.empty() && isa<GetOp, PutOp, BarrierOp, BarrierAllOp>(op)) {
                // Blocking copies may use SHMEM's configured scratch and event.
                // Automatic barriers can quiet the default direct queue (QP 0).
                auto transport = op.getAttrOfType<StringAttr>("transport");
                auto conflicts = [&](Operation* prior) {
                    return isa<GetOp, PutOp>(op) ||
                           ((!transport || transport.getValue() == "auto") && constant(prior->getOperand(3)) <= 0);
                };
                OpBuilder builder(&op);
                for (Operation* prior : pending)
                    if (conflicts(prior) && failed(requireSubmitted(prior, builder, emit)))
                        return failure();
                pending.remove_if(conflicts);
            } else if (!pending.empty() && isa<::tla::CopyOp, ::tla::ScalarStoreOp>(op)) {
                if (failed(checkWrite(&op, op.getOperand(0), pending)))
                    return failure();
            } else if (op.getNumRegions()) {
                auto nestedAction = op.walk([](Operation* nested) {
                    if (isa<SubmitStateOp>(nested) || (isa<GetNbiOp, PutNbiOp>(nested) && state(nested)))
                        return WalkResult::interrupt();
                    return WalkResult::advance();
                });
                if (!pending.empty() || nestedAction.wasInterrupted())
                    return op.emitOpError("unsupported UDMA submission control flow");
            }
        }
        OpBuilder builder = OpBuilder::atBlockEnd(&block);
        if (block.mightHaveTerminator())
            builder.setInsertionPoint(block.getTerminator());
        for (Operation* prior : pending)
            if (state(prior).getParentBlock() == &block && failed(requireSubmitted(prior, builder, emit)))
                return failure();
        pending.remove_if([&](Operation* prior) { return state(prior).getParentBlock() == &block; });
        return success();
    }

public:
    DenseMap<Operation*, int32_t> groupBounds;

    explicit SubmissionFlow(ModuleOp module) : module(module) {}

    LogicalResult lower()
    {
        SmallVector<SubmitStateOp> states;
        llvm::SetVector<Block*> bodies;
        module.walk([&](SubmitStateOp op) { states.push_back(op); });
        for (auto op : states) {
            auto function = op->getParentOfType<func::FuncOp>();
            if (!function || function.empty())
                return op.emitOpError("requires an AIV function");
            bodies.insert(&op->getParentOfType<::tla::VectorOp>().getBody().front());
            // Exactly one 8-byte object per site, even inside device loops.
            OpBuilder builder = OpBuilder::atBlockBegin(&function.getBody().front());
            Location loc = op.getLoc();
            auto one = builder.create<LLVM::ConstantOp>(loc, builder.getI32Type(), builder.getI32IntegerAttr(1));
            Value slot = builder.create<LLVM::AllocaOp>(
                loc, LLVM::LLVMPointerType::get(module.getContext()), builder.getI64Type(), one, 4);
            slots[op.getState()] = slot;
            builder.setInsertionPoint(op);
            callUdma(builder, module, loc, "shmem_udma_init", {slot});
        }
        for (Block* body : bodies) {
            Pending pending;
            if (failed(visit(*body, pending, true)))
                return failure();
        }
        module.walk([&](Operation* op) { prepareQueue(op); });
        for (auto op : states) {
            proveCapacity(op.getState());
            op.getState().replaceAllUsesWith(slots.lookup(op.getState()));
            op.erase();
        }
        return success();
    }
};

template <typename NbiOp>
class LowerNbiPattern final : public OpRewritePattern<NbiOp> {
public:
    LowerNbiPattern(
        MLIRContext* context, DenseMap<Value, Value>& baseMemrefCache, const DenseMap<Operation*, int32_t>& bounds)
        : OpRewritePattern<NbiOp>(context, /*benefit=*/3), baseMemrefCache(baseMemrefCache), bounds(bounds)
    {}

    LogicalResult matchAndRewrite(NbiOp operation, PatternRewriter& rewriter) const override
    {
        if (!isInsideVectorRegion(operation.getOperation()))
            return operation->emitOpError("must be nested inside a tla.vector region"), failure();
        constexpr bool isGet = std::is_same_v<NbiOp, GetNbiOp>;
        StringRef direction = isGet ? "get" : "put";
        StringRef transport = operation.getTransport();
        if (transport == "rdma" && !rdmaEnabled(operation))
            return operation.emitOpError("RDMA is not enabled for this module"), failure();
        if (transport != "mte" && transport != "rdma" && transport != "udma" && transport != "sdma")
            return operation->emitOpError("transport must be 'mte', 'rdma', 'udma', or 'sdma'"), failure();
        if (operation->hasAttr("copy_event_id"))
            return operation->emitOpError("copy_event_id was removed; use event_id"), failure();
        Value dstTile = operation.getDst();
        Value srcTile = operation.getSrc();
        Value pe = operation.getPe();

        auto dstDescOp = dstTile.getDefiningOp<::tla::TensorDescOp>();
        auto srcDescOp = srcTile.getDefiningOp<::tla::TensorDescOp>();
        if (!dstDescOp || !srcDescOp)
            return rewriter.notifyMatchFailure(
                operation.getOperation(), "expected tensor_desc operands from tla-lower-tensor-desc");
        FailureOr<::tla::TensorDescriptor> dstDescOr = ::tla::descriptorFromTensorDescOp(dstDescOp);
        FailureOr<::tla::TensorDescriptor> srcDescOr = ::tla::descriptorFromTensorDescOp(srcDescOp);
        if (failed(dstDescOr) || failed(srcDescOr))
            return rewriter.notifyMatchFailure(operation.getOperation(), "failed to decode tensor descriptors");
        const ::tla::TensorDescriptor& dstDesc = *dstDescOr;
        const ::tla::TensorDescriptor& srcDesc = *srcDescOr;
        bool gmToGm = srcDesc.addrspace == "gm" && dstDesc.addrspace == "gm";
        bool gmToUb = srcDesc.addrspace == "gm" && dstDesc.addrspace == "ub";
        bool ubToGm = srcDesc.addrspace == "ub" && dstDesc.addrspace == "gm";
        if (!gmToGm && !gmToUb && !ubToGm)
            return operation->emitOpError("requires GM -> GM, GM -> UB, or UB -> GM"), failure();
        if (!gmToGm && transport != "mte")
            return operation->emitOpError("GM <-> UB is only supported for MTE"), failure();
        if (gmToUb && !isGet)
            return operation->emitOpError("GM -> UB requires get_nbi"), failure();
        if (ubToGm && isGet)
            return operation->emitOpError("UB -> GM requires put_nbi"), failure();
        if (srcDesc.layoutTag != ::LayoutTag::RowMajor || dstDesc.layoutTag != ::LayoutTag::RowMajor)
            return operation->emitOpError("requires row-major src and dst"), failure();
        auto hasUnitColumnStride = [](const ::tla::TensorDescriptor& desc) {
            llvm::APInt stride;
            return matchPattern(desc.stride[1], m_ConstantInt(&stride)) && stride == 1;
        };
        if (!hasUnitColumnStride(srcDesc))
            return operation->emitOpError("requires src column stride of 1; dynamic strides must be provably 1"),
                   failure();
        if (!hasUnitColumnStride(dstDesc))
            return operation->emitOpError("requires dst column stride of 1; dynamic strides must be provably 1"),
                   failure();
        if (srcDesc.elementType != dstDesc.elementType)
            return operation->emitOpError("requires identical src/dst element types"), failure();
        std::string spelling;
        llvm::raw_string_ostream os(spelling);
        Type type = srcDesc.elementType;
        if (auto integer = dyn_cast<IntegerType>(type); integer && integer.isSigned())
            type = IntegerType::get(type.getContext(), integer.getWidth());
        type.print(os);
        StringRef dtype = llvm::StringSwitch<StringRef>(spelling)
#define RMA_TYPE(mlirName, device, suffix) .Case(mlirName, #device)
#include "RemoteCopyTypes.inc"
#undef RMA_TYPE
                              .Default("");
        if (dtype.empty())
            return operation->emitOpError("unsupported remote copy element type ") << srcDesc.elementType, failure();
        bool compact = operation->hasAttr("compact");
        if (compact && (!ubToGm || transport != "mte"))
            return operation->emitOpError("compact requires MTE UB -> GM"), failure();
        bool enableAtomicAdd = operation->hasAttr("atomic_add");
        if (enableAtomicAdd && (!srcDesc.elementType.isF32() || compact))
            return operation->emitOpError("atomic ADD requires f32 and non-compact copy"), failure();
        if (enableAtomicAdd && (transport != "mte" || dstDesc.addrspace != "gm"))
            return operation->emitOpError("atomic ADD requires MTE and a GM destination"), failure();

        auto resources = operation.getResources();
        Value ubTile = resources.empty() ? Value{} : resources.front();
        auto action = operation.getActionAttr();
        IntegerAttr eventId = operation.getEventIdAttr();
        std::optional<::tla::TensorDescriptor> ubDesc;
        if (gmToGm) {
            if (!ubTile || !eventId)
                return operation->emitOpError("requires both a UB scratch tensor and event_id"), failure();
            auto ubDescOp = ubTile.getDefiningOp<::tla::TensorDescOp>();
            if (!ubDescOp)
                return rewriter.notifyMatchFailure(operation, "expected UB tensor_desc operand");
            auto decoded = ::tla::descriptorFromTensorDescOp(ubDescOp);
            if (failed(decoded))
                return operation->emitOpError("failed to decode UB descriptor"), failure();
            ubDesc = *decoded;
            if (transport == "mte" && ubDesc->addrspace != "ub")
                return operation->emitOpError("requires its scratch tensor in UB"), failure();
            if (transport == "mte" && ubDesc->elementType != srcDesc.elementType)
                return operation->emitOpError("requires identical src and UB scratch element types"), failure();
            if (transport == "mte" && failed(checkMteScratch(operation, srcDesc, dstDesc, *ubDesc)))
                return failure();
        } else if (ubTile || eventId) {
            return operation->emitOpError("this route does not accept ub_tensor or event_id"), failure();
        }
        if (transport == "sdma")
            return operation->emitOpError() << transport << " device lowering is not implemented", failure();

        std::string route = gmToGm ? "gm_row_major_to_gm_row_major" :
                            gmToUb ? "gm_row_major_to_ub_row_major" :
                                     "ub_row_major_to_gm_row_major";
        std::string calleeName = "shmem_remote_" + direction.str() + "_" + route + "_" + dtype.str();
        if (compact)
            calleeName += "_compact";

        if (transport != "mte") {
            calleeName = "shmem_" + transport.str() + "_" + direction.str();
            if (action)
                calleeName += "_" + action.getValue().str();
            if (!srcDesc.elementType.isF32())
                calleeName += "_" + dtype.str();
        }

        auto buildRuntimeMemref = [&](const ::tla::TensorDescriptor& descriptor) -> FailureOr<Value> {
            FailureOr<Value> base = ::tla::getOrMaterializeDescriptorBaseMemref(
                rewriter, operation->getLoc(), descriptor, operation.getOperation(), baseMemrefCache);
            if (failed(base))
                return failure();
            auto baseType = dyn_cast<MemRefType>((*base).getType());
            if (!baseType)
                return failure();
            MemRefType runtimeType = ::tla::getDynamicStridedMemrefType(baseType);
            return ::tla::castMemrefToType(rewriter, operation->getLoc(), *base, runtimeType);
        };

        FailureOr<Value> srcMemref = buildRuntimeMemref(srcDesc);
        FailureOr<Value> dstMemref = buildRuntimeMemref(dstDesc);
        if (failed(srcMemref) || failed(dstMemref))
            return operation->emitOpError("failed to materialize runtime memrefs"), failure();

        SmallVector<Value, 40> operands = {*srcMemref, *dstMemref};
        if (ubDesc) {
            auto ubMemref = transport == "mte" ? buildRuntimeMemref(*ubDesc) :
                                                 buildControlBuffer(
                                                     operation, *ubDesc,
                                                     action              ? 0 :
                                                     transport == "rdma" ? 128 :
                                                                           256,
                                                     rewriter);
            if (failed(ubMemref))
                return operation->emitOpError("failed to materialize the UB scratch runtime memref"), failure();
            operands.push_back(*ubMemref);
        }
        auto payload = ::tla::buildCopyPayloadForRoute(rewriter, operation->getLoc(), srcDesc, dstDesc);
        operands.append(payload.begin(), payload.end());
        if (transport == "mte" && ubDesc) {
            auto ubPayload = ::tla::buildCopyPayloadForDescriptor(rewriter, operation->getLoc(), *ubDesc);
            operands.append(ubPayload.begin(), ubPayload.end());
        }
        operands.push_back(pe);
        if (transport == "rdma" || transport == "udma")
            operands.push_back(operation.getQpIdx());
        if (gmToGm)
            operands.push_back(rewriter.create<arith::ConstantIntOp>(operation.getLoc(), eventId.getInt(), 32));
        if (action) {
            operands.push_back(rewriter.create<arith::ConstantIntOp>(operation.getLoc(), bounds.lookup(operation), 32));
            operands.push_back(resources.back());
        }
        SmallVector<Type, 40> operandTypes;
        for (Value value : operands)
            operandTypes.push_back(value.getType());
        func::FuncOp callee =
            getOrCreateAivRuntimeCall(operation->template getParentOfType<ModuleOp>(), calleeName, operandTypes);

        // MTE GET/PUT accumulates at the local/remote destination respectively.
        Type dstElementType = cast<MemRefType>((*dstMemref).getType()).getElementType();
        if (enableAtomicAdd) {
            auto modeAttr = hivm::AtomicKindAttr::get(rewriter.getContext(), hivm::AtomicKind::ADD);
            rewriter.create<hivm::SetAtomicOp>(operation->getLoc(), modeAttr, TypeAttr::get(dstElementType));
        }
        rewriter.create<func::CallOp>(operation->getLoc(), callee, operands);
        if (enableAtomicAdd) {
            auto modeAttr = hivm::AtomicKindAttr::get(rewriter.getContext(), hivm::AtomicKind::NONE);
            rewriter.create<hivm::SetAtomicOp>(operation->getLoc(), modeAttr, TypeAttr::get(dstElementType));
        }
        rewriter.eraseOp(operation);
        return success();
    }

private:
    DenseMap<Value, Value>& baseMemrefCache;
    const DenseMap<Operation*, int32_t>& bounds;
};

static std::string getRmaElementTypeSuffix(Type ty)
{
    if (ty.isF16())
        return "half";
    if (ty.isBF16())
        return "bfloat16";
    if (ty.isF32())
        return "float";
    if (auto integer = dyn_cast<IntegerType>(ty)) {
        unsigned width = integer.getWidth();
        if (width == 8 || width == 16 || width == 32 || width == 64)
            return "int" + std::to_string(width); // Copies preserve signed and unsigned bits.
    }
    return {};
}

FailureOr<Value> getRmaViewAddress(PatternRewriter& rw, Location loc, Value tensor, bool simt)
{
    if (simt) {
        // SIMT outlining folds the view offset into the launch pointer and
        // resolves tensor_ptr_with_coord against the outlined buffer parameter.
        auto ptrType = cast<::tla::TlaTensorType>(tensor.getType()).getPtr();
        Value ptr = rw.create<::tla::TensorPtrWithCoordOp>(loc, ptrType, tensor);
        return rw.create<::tla::PtrToIntOp>(loc, rw.getI64Type(), ptr).getResult();
    }

    auto op = tensor.getDefiningOp<::tla::TensorDescOp>();
    if (!op)
        return failure();
    auto desc = ::tla::descriptorFromTensorDescOp(op);
    if (failed(desc))
        return failure();
    Value address;
    if (auto ptr = desc->base.getDefiningOp<::tla::IntToPtrOp>()) {
        address = ptr.getAddr();
    } else if (isa<MemRefType>(desc->base.getType())) {
        Value index = rw.create<memref::ExtractAlignedPointerAsIndexOp>(loc, desc->base);
        address = rw.create<arith::IndexCastOp>(loc, rw.getI64Type(), index);
    } else {
        return failure();
    }
    if (Value offset = ::tla::descriptorViewElementOffset(rw, loc, *desc)) {
        Value elements = rw.createOrFold<arith::IndexCastOp>(loc, rw.getI64Type(), offset);
        Value bytes = rw.create<arith::ConstantIntOp>(loc, desc->elementType.getIntOrFloatBitWidth() / 8, 64);
        Value byteOffset = rw.createOrFold<arith::MulIOp>(loc, elements, bytes);
        address = rw.createOrFold<arith::AddIOp>(loc, address, byteOffset);
    }
    return address;
}

LogicalResult replaceWithRmaCall(
    Operation* op, PatternRewriter& rw, StringRef name, SmallVectorImpl<Value>& args, bool simt)
{
    for (Value& arg : args) {
        if (!isa<::tla::TlaTensorType>(arg.getType()))
            continue;
        auto address = getRmaViewAddress(rw, op->getLoc(), arg, simt);
        if (failed(address))
            return op->emitOpError("cannot resolve the RMA tensor view address");
        arg = *address;
    }
    SmallVector<Type> inputs(ValueRange(args).getTypes()), outputs(op->getResultTypes());
    auto module = op->getParentOfType<ModuleOp>();
    auto fn = simt ? getOrCreateSimtCallableFunc(module, name, inputs, outputs) :
                     getOrCreateAivRuntimeCall(module, name, inputs, outputs);
    rw.replaceOpWithNewOp<func::CallOp>(op, fn, args);
    return success();
}

template <typename Op>
class LowerScalarRmaPattern final : public OpRewritePattern<Op> {
public:
    using OpRewritePattern<Op>::OpRewritePattern;
    LogicalResult matchAndRewrite(Op op, PatternRewriter& rw) const override
    {
        SmallVector<Value> args(op->getOperands());
        auto info = ::tla::decodeTensorTypeInfo(args.front().getType());
        if (failed(info))
            return rw.notifyMatchFailure(op, "cannot decode scalar RMA tensor type");
        StringRef mnemonic = op->getName().stripDialect();
        std::string name = "dist_" + mnemonic.str() + "_" + getRmaElementTypeSuffix(info->elementType);
        constexpr bool simt = std::is_same_v<Op, SimtPOp> || std::is_same_v<Op, SimtGOp>;
        return replaceWithRmaCall(op, rw, name, args, simt);
    }
};

template <typename Op>
class LowerLinearRmaCopyPattern final : public OpRewritePattern<Op> {
public:
    using OpRewritePattern<Op>::OpRewritePattern;
    LogicalResult matchAndRewrite(Op op, PatternRewriter& rw) const override
    {
        StringRef mnemonic = op->getName().stripDialect();
        bool simt = mnemonic.consume_front("simt_");
        std::string name = simt ? "dist_simt_" : "dist_";
        SmallVector<Value> args(op->getOperands());
        StringRef scope = "thread";
        if constexpr (!std::is_same_v<Op, PutOp> && !std::is_same_v<Op, GetOp>)
            scope = op.getScope();
        auto srcInfo = ::tla::decodeTensorTypeInfo(op.getSrc().getType());
        auto dstInfo = ::tla::decodeTensorTypeInfo(op.getDst().getType());
        if (failed(srcInfo) || failed(dstInfo))
            return rw.notifyMatchFailure(op, "cannot decode linear RMA tensor types");
        bool udma = false;
        if constexpr (std::is_same_v<Op, SimtPutNbiOp> || std::is_same_v<Op, SimtGetNbiOp>) {
            udma = static_cast<bool>(op.getQp());
            if (udma) {
                name += "udma_";
                // UDMA helpers take bytes; other copy helpers take elements.
                auto bytes = srcInfo->elementType.getIntOrFloatBitWidth() / 8;
                auto scale = rw.create<arith::ConstantIntOp>(op.getLoc(), bytes, 32);
                args[2] = rw.create<arith::MulIOp>(op.getLoc(), op.getCount(), scale);
            }
        }
        name += mnemonic.str();
        if (scope != "thread")
            name += "_" + scope.str();
        if (!udma) {
            bool ub = srcInfo->addressSpace == "ub" || dstInfo->addressSpace == "ub";
            name += (ub ? "_ub_" : "_gm_") + getRmaElementTypeSuffix(srcInfo->elementType);
        }
        return replaceWithRmaCall(op, rw, name, args, simt);
    }
};

class LowerSimtQuietPattern final : public OpRewritePattern<SimtQuietOp> {
public:
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(SimtQuietOp op, PatternRewriter& rewriter) const override
    {
        auto callee = getOrCreateSimtCallableFunc(
            op->getParentOfType<ModuleOp>(), "dist_simt_quiet_" + op.getScope().str(),
            {op.getPe().getType(), op.getQp().getType()});
        rewriter.replaceOpWithNewOp<func::CallOp>(op, callee, ValueRange{op.getPe(), op.getQp()});
        return success();
    }
};

template <typename Op>
class LowerShmemPtrPattern final : public OpRewritePattern<Op> {
public:
    using OpRewritePattern<Op>::OpRewritePattern;

    LogicalResult matchAndRewrite(Op op, PatternRewriter& rewriter) const override
    {
        Location loc = op.getLoc();
        Type addressType = rewriter.getI64Type();
        Value address = rewriter.create<::tla::PtrToIntOp>(loc, addressType, op.getPtr()).getResult();
        ModuleOp module = op->template getParentOfType<ModuleOp>();
        constexpr bool simt = std::is_same_v<Op, SimtShmemPtrOp>;
        Type inputs[] = {addressType, rewriter.getI32Type()};
        auto callee = simt ? getOrCreateSimtCallableFunc(module, "dist_simt_ptr", inputs, {addressType}) :
                             getOrCreateAivRuntimeCall(module, "shmem_ptr_addr", inputs, {addressType});
        Value remote = rewriter.create<func::CallOp>(loc, callee, ValueRange{address, op.getPe()}).getResult(0);
        rewriter.replaceOpWithNewOp<::tla::IntToPtrOp>(op, op.getRemote().getType(), remote);
        return success();
    }
};

template <typename Op, bool Simt = false>
class LowerPeQueryPattern final : public OpRewritePattern<Op> {
public:
    using OpRewritePattern<Op>::OpRewritePattern;

    LogicalResult matchAndRewrite(Op op, PatternRewriter& rewriter) const override
    {
        auto module = op->template getParentOfType<ModuleOp>();
        auto name = "tla_dist_" + op->getName().stripDialect().str();
        SmallVector<Type> inputs(op->getOperandTypes());
        auto callee = Simt ? getOrCreateSimtCallableFunc(module, name, inputs, {rewriter.getI32Type()}) :
                             getOrCreateAivRuntimeCall(module, name, inputs, {rewriter.getI32Type()});
        rewriter.replaceOpWithNewOp<func::CallOp>(op, callee, op->getOperands());
        return success();
    }
};

template <typename Op>
class LowerSignalOrWaitPattern final : public OpRewritePattern<Op> {
public:
    using OpRewritePattern<Op>::OpRewritePattern;

    LogicalResult matchAndRewrite(Op op, PatternRewriter& rewriter) const override
    {
        auto ptr = op.getAddr();
        std::string name = "tla_dist_" + op->getName().stripDialect().str();
        if constexpr (std::is_same_v<Op, WaitOp> || std::is_same_v<Op, WaitUntilOp>) {
            Type pointeeType = ptr.getType().getPointee();
            if (pointeeType.isF32()) {
                name += "_float";
            } else {
                auto integerType = cast<IntegerType>(pointeeType);
                name += (integerType.isUnsigned() ? "_uint" : "_int") + std::to_string(integerType.getWidth());
            }
        }

        SmallVector<Value> args(op->getOperands());
        args.front() = rewriter.create<::tla::PtrToIntOp>(op.getLoc(), rewriter.getI64Type(), ptr).getResult();
        SmallVector<Type> operandTypes(ValueRange(args).getTypes());
        SmallVector<Type> resultTypes(op->getResultTypes());
        ModuleOp module = op->template getParentOfType<ModuleOp>();
        auto callee = getOrCreateAivRuntimeCall(module, name, operandTypes, resultTypes);
        rewriter.replaceOpWithNewOp<func::CallOp>(op, callee, args);
        return success();
    }
};

class LowerShmemPtrAndSignalOrWaitPass final
    : public PassWrapper<LowerShmemPtrAndSignalOrWaitPass, OperationPass<ModuleOp>> {
public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerShmemPtrAndSignalOrWaitPass)

    StringRef getArgument() const override { return "tla_dist-lower-shmem-ptr-and-signal-or-wait"; }

    void getDependentDialects(DialectRegistry& registry) const override
    {
        registry.insert<
            ::tla::TlaDialect, arith::ArithDialect, func::FuncDialect, hivm::HIVMDialect,
            hivm_regbaseintrins::HIVMRegbaseIntrinsDialect, hacc::HACCDialect>();
    }

    void runOnOperation() override
    {
        ModuleOp module = getOperation();
        for (auto function : module.getOps<func::FuncOp>()) {
            if (containsCommunication(function))
                function->setAttr(kCommKernelAttr, UnitAttr::get(&getContext()));
        }
        ConversionTarget target(getContext());
        target.addIllegalOp<ShmemPtrOp, SimtShmemPtrOp, SignalOp, SignalWaitOp, WaitOp, WaitUntilOp>();
        target.addLegalOp<::tla::PtrToIntOp, ::tla::IntToPtrOp, func::CallOp>();
        RewritePatternSet patterns(&getContext());
        patterns.add<LowerShmemPtrPattern<ShmemPtrOp>, LowerShmemPtrPattern<SimtShmemPtrOp>>(&getContext());
        patterns.add<
            LowerSignalOrWaitPattern<SignalOp>, LowerSignalOrWaitPattern<SignalWaitOp>,
            LowerSignalOrWaitPattern<WaitOp>, LowerSignalOrWaitPattern<WaitUntilOp>>(&getContext());
        if (failed(applyPartialConversion(module, target, std::move(patterns))))
            signalPassFailure();
    }
};

class LowerQuietPattern final : public OpRewritePattern<QuietOp> {
public:
    using OpRewritePattern::OpRewritePattern;
    LogicalResult matchAndRewrite(QuietOp op, PatternRewriter& rewriter) const override
    {
        if (!isInsideVectorRegion(op))
            return op.emitOpError("requires a tla.vector region with explicit synchronization"), failure();
        StringRef transport = op.getTransport();
        if (transport == "rdma" && !rdmaEnabled(op))
            return op.emitOpError("RDMA is not enabled for this module"), failure();
        SmallVector<Value> args{op.getPe(), op.getQpIdx()};
        if (transport == "rdma") {
            if (!args[0].getType().isInteger(32) || !args[1].getType().isInteger(32))
                return op.emitOpError("requires i32 PE and QP indices");
            if (!op.getUbTensor() || !op.getEventIdAttr())
                return op.emitOpError("requires both a UB scratch tensor and event_id"), failure();
            auto tile = op.getUbTensor().getDefiningOp<::tla::TensorDescOp>();
            if (!tile)
                return rewriter.notifyMatchFailure(op, "expected UB tensor_desc operand");
            auto desc = ::tla::descriptorFromTensorDescOp(tile);
            if (failed(desc))
                return failure();
            auto buffer = buildControlBuffer(op, *desc, 128, rewriter);
            if (failed(buffer))
                return failure();
            args.push_back(*buffer);
            args.push_back(rewriter.create<arith::ConstantIntOp>(op.getLoc(), op.getEventIdAttr().getInt(), 32));
        } else if (transport != "udma" || op.getUbTensor() || op.getEventIdAttr()) {
            return op.emitOpError("expected rdma with both ub_tensor and event_id, or udma without either"), failure();
        }
        SmallVector<Type> operandTypes;
        for (Value arg : args)
            operandTypes.push_back(arg.getType());
        auto callee = getOrCreateAivRuntimeCall(
            op->getParentOfType<ModuleOp>(), "shmem_" + transport.str() + "_quiet", operandTypes);
        rewriter.create<func::CallOp>(op.getLoc(), callee, args);
        rewriter.eraseOp(op);
        return success();
    }
};

template <typename Op>
class LowerCollectivePattern final : public OpRewritePattern<Op> {
public:
    using OpRewritePattern<Op>::OpRewritePattern;

    LogicalResult matchAndRewrite(Op op, PatternRewriter& rewriter) const override
    {
        if (!isInsideVectorRegion(op) || op->template getParentOfType<::tla::VecFuncOp>())
            return op.emitOpError("must be nested inside a tla.vector region (scalar body)"), failure();
        StringRef transport = op.getTransport();
        bool isSync = isa<SyncOp, SyncAllOp>(op.getOperation());
        if (transport != "auto" && transport != "rdma" && !(transport == "mte" && isSync))
            return op.emitOpError("unsupported collective transport: ") << transport, failure();
        if constexpr (std::is_same_v<Op, SyncOp> || std::is_same_v<Op, BarrierOp>) {
            llvm::APInt team;
            if (transport == "rdma" && matchPattern(op.getTeam(), m_ConstantInt(&team)) &&
                (team.getSExtValue() < ACLSHMEM_TEAM_INVALID || team.getSExtValue() >= ACLSHMEM_MAX_TEAMS))
                return op.emitOpError("invalid RDMA team handle ")
                       << team.getSExtValue() << "; expected ACLSHMEM_TEAM_INVALID (-1) or a handle in [0, "
                       << ACLSHMEM_MAX_TEAMS << ")";
        }
        if (transport == "rdma" && !rdmaEnabled(op))
            return op.emitOpError("RDMA is not enabled for this module"), failure();
        std::string name = "tla_dist_" + transport.str() + "_" + op->getName().stripDialect().str();
        SmallVector<Type> operandTypes(op->getOperandTypes());
        auto callee = getOrCreateAivRuntimeCall(op->template getParentOfType<ModuleOp>(), name, operandTypes);
        rewriter.replaceOpWithNewOp<func::CallOp>(op, callee, op->getOperands());
        return success();
    }
};

class ValidateCommAutoSyncPass final : public PassWrapper<ValidateCommAutoSyncPass, OperationPass<ModuleOp>> {
public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ValidateCommAutoSyncPass)

    StringRef getArgument() const override { return "tla_dist-validate-comm-auto-sync"; }

    void runOnOperation() override
    {
        WalkResult result = getOperation().walk([&](Operation* operation) {
            auto transport = operation->getAttrOfType<StringAttr>("transport");
            bool needsExplicitSync = isa<QuietOp>(operation) ||
                                     (isa<GetNbiOp, PutNbiOp>(operation) && transport && transport.getValue() != "mte");
            if (needsExplicitSync && usesAutoSync(operation)) {
                operation->emitOpError("RDMA/UDMA requires explicit synchronization");
                return WalkResult::interrupt();
            }
            return WalkResult::advance();
        });
        if (result.wasInterrupted())
            signalPassFailure();
    }
};

class PrepareCommFlagsPass final : public PassWrapper<PrepareCommFlagsPass, OperationPass<ModuleOp>> {
public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PrepareCommFlagsPass)

    StringRef getArgument() const override { return "tla_dist-prepare-comm-flags"; }

    void getDependentDialects(DialectRegistry& registry) const override { registry.insert<::tla::TlaDialect>(); }

    void runOnOperation() override
    {
        ModuleOp module = getOperation();
        bool isHns1825 = rdmaBackend(module) == "HNS_1825";
        Builder builder(&getContext());
        llvm::SetVector<Attribute> reservations;
        if (Attribute attr = module->getAttr(::tla::reservedPipeEventsAttr)) {
            auto entries = dyn_cast<ArrayAttr>(attr);
            if (!entries) {
                module.emitOpError() << ::tla::reservedPipeEventsAttr << " must be an array";
                signalPassFailure();
                return;
            }
            reservations.insert(entries.begin(), entries.end());
        }
        module.walk([&](Operation* op) {
            bool copy = isa<GetNbiOp, PutNbiOp>(op);
            if (!copy && !isa<QuietOp>(op))
                return;
            IntegerAttr eventId = op->getAttrOfType<IntegerAttr>("event_id");
            if (!eventId)
                return;
            StringRef transport = op->getAttrOfType<StringAttr>("transport").getValue();
            auto reserve = [&](::Pipe src, ::Pipe dst) {
                reservations.insert(builder.getArrayAttr(
                    {::tla::PipeAttr::get(&getContext(), src), ::tla::PipeAttr::get(&getContext(), dst), eventId}));
            };
            if (copy && transport == "mte") {
                reserve(::Pipe::mte2, ::Pipe::mte3);
            } else if (transport == "rdma") {
                reserve(::Pipe::scalar, ::Pipe::mte3);
                reserve(::Pipe::mte3, ::Pipe::scalar);
                if (isHns1825)
                    reserve(::Pipe::mte2, ::Pipe::scalar);
            } else if (copy && transport == "udma") {
                reserve(::Pipe::scalar, ::Pipe::mte3);
                reserve(::Pipe::mte3, ::Pipe::scalar);
            }
        });
        if (!reservations.empty())
            module->setAttr(::tla::reservedPipeEventsAttr, builder.getArrayAttr(reservations.getArrayRef()));
    }
};

class LowerCommPass final : public PassWrapper<LowerCommPass, OperationPass<ModuleOp>> {
public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerCommPass)

    StringRef getArgument() const override { return "tla_dist-lower-comm"; }
    StringRef getName() const override { return "TlaDistLowerCommPass"; }
    StringRef getDescription() const override
    {
        return "Lower CATCCOS communication operations to SHMEM runtime calls";
    }

    void getDependentDialects(DialectRegistry& registry) const override
    {
        registry.insert<
            TlaDistDialect, arith::ArithDialect, func::FuncDialect, memref::MemRefDialect, ::tla::TlaDialect,
            hivm::HIVMDialect, hivm_regbaseintrins::HIVMRegbaseIntrinsDialect, hacc::HACCDialect, LLVM::LLVMDialect>();
    }

    void runOnOperation() override
    {
        ModuleOp module = getOperation();
        StringRef backend = rdmaBackend(module);
        if (backend != "NONE" && backend != "XSCALE" && backend != "HNS_1825") {
            module.emitOpError("expected tla_dist.rdma_backend to be NONE, XSCALE or HNS_1825");
            return signalPassFailure();
        }
        bool hasCommunication = false;
        for (auto function : module.getOps<func::FuncOp>()) {
            if (!function->removeAttr(kCommKernelAttr) && !containsCommunication(function))
                continue;
            hasCommunication = true;
            function.walk([](Operation* copy) {
                if (!isa<::tla::CopyOp, GetNbiOp, PutNbiOp>(copy))
                    return;
                OpBuilder builder(copy);
                for (unsigned index = 0; index < 2; ++index) {
                    auto operand = normalizeLinearGmCopyOperand(copy->getOperand(index), builder);
                    if (succeeded(operand))
                        copy->setOperand(index, *operand);
                }
            });
        }
        if (!hasCommunication) {
            module->removeAttr(kRdmaBackendAttr);
            return;
        }
        SubmissionFlow flow(module);
        if (failed(flow.lower())) {
            signalPassFailure();
            return;
        }
        DenseMap<Value, Value> baseMemrefCache;
        RewritePatternSet patterns(&getContext());
        patterns.add<
            LowerPeQueryPattern<MyPeOp>, LowerPeQueryPattern<NPesOp>, LowerPeQueryPattern<TeamMyPeOp>,
            LowerPeQueryPattern<TeamNPesOp>, LowerPeQueryPattern<SimtMyPeOp, true>,
            LowerPeQueryPattern<SimtNPesOp, true>, LowerPeQueryPattern<SimtTeamMyPeOp, true>,
            LowerPeQueryPattern<SimtTeamNPesOp, true>>(&getContext());
        patterns.add<
            LowerScalarRmaPattern<POp>, LowerScalarRmaPattern<GOp>, LowerScalarRmaPattern<SimtPOp>,
            LowerScalarRmaPattern<SimtGOp>>(&getContext());
        patterns.add<
            LowerLinearRmaCopyPattern<PutOp>, LowerLinearRmaCopyPattern<GetOp>, LowerLinearRmaCopyPattern<SimtPutOp>,
            LowerLinearRmaCopyPattern<SimtGetOp>, LowerLinearRmaCopyPattern<SimtPutNbiOp>,
            LowerLinearRmaCopyPattern<SimtGetNbiOp>>(&getContext());
        patterns.add<LowerSimtQuietPattern>(&getContext());
        patterns.add<LowerNbiPattern<GetNbiOp>, LowerNbiPattern<PutNbiOp>>(
            &getContext(), baseMemrefCache, flow.groupBounds);
        patterns.add<
            LowerQuietPattern, LowerCollectivePattern<SyncOp>, LowerCollectivePattern<SyncAllOp>,
            LowerCollectivePattern<BarrierOp>, LowerCollectivePattern<BarrierAllOp>>(&getContext());
        if (failed(applyPatternsGreedily(module, std::move(patterns)))) {
            signalPassFailure();
            return;
        }
        module->removeAttr(kRdmaBackendAttr);
        WalkResult remaining = module.walk([&](Operation* operation) {
            if (operation->getName().getDialectNamespace() == TlaDistDialect::getDialectNamespace()) {
                operation->emitOpError("was not lowered by tla_dist-lower-comm");
                return WalkResult::interrupt();
            }
            return WalkResult::advance();
        });
        if (remaining.wasInterrupted())
            signalPassFailure();
    }
};

} // namespace

std::unique_ptr<Pass> createValidateCommAutoSyncPass() { return std::make_unique<ValidateCommAutoSyncPass>(); }

std::unique_ptr<Pass> createLowerShmemPtrAndSignalOrWaitPass()
{
    return std::make_unique<LowerShmemPtrAndSignalOrWaitPass>();
}

std::unique_ptr<Pass> createPrepareCommFlagsPass() { return std::make_unique<PrepareCommFlagsPass>(); }

std::unique_ptr<Pass> createLowerCommPass() { return std::make_unique<LowerCommPass>(); }

void registerTlaDistPasses()
{
    PassRegistration<ValidateCommAutoSyncPass>();
    PassRegistration<LowerShmemPtrAndSignalOrWaitPass>();
    PassRegistration<PrepareCommFlagsPass>();
    PassRegistration<LowerCommPass>();
}

} // namespace tla_dist
