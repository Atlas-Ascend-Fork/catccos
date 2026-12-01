/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ASCEND950_ALLTOALL_MATMUL_FUSED_HOST_H
#define ASCEND950_ALLTOALL_MATMUL_FUSED_HOST_H

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "catccos/dgemm/kernel/ascend950_alltoall_matmul_fused.hpp"
#include "operator_registry.h"

namespace AllToAllMatmulExample {
namespace AllToAllLayout = Catccos::DGemm::Kernel::AllToAllMatmul;

inline void Check(int status, const char* operation)
{
    if (status != 0) {
        throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(status));
    }
}

inline uint32_t ParseUint(const std::string& text)
{
    size_t end = 0;
    const uint64_t value = std::stoull(text, &end);
    if (text.front() == '-' || end != text.size() || value > UINT32_MAX) {
        throw std::invalid_argument("invalid uint32: " + text);
    }
    return static_cast<uint32_t>(value);
}

inline uint32_t ReadEnvUint(const char* name, uint32_t fallback)
{
    const char* value = std::getenv(name);
    return value == nullptr || value[0] == '\0' ? fallback : ParseUint(value);
}

template <bool IsQuantized>
inline AllToAllLayout::Layout GetLayout(const CocTilingParams& tiling)
{
    AllToAllLayout::Layout layout;
    if (!AllToAllLayout::MakeLayout<IsQuantized>(
            tiling.m, tiling.n, tiling.k, tiling.rankSize, tiling.commTileM, layout, CATCCOS_MXFP8_ALLTOALL_GROUP_SIZE,
            ReadEnvUint("RING_SLOTS", AllToAllLayout::DEFAULT_RING_SLOTS))) {
        throw std::invalid_argument("unsupported AllToAll MatMul shape, window or ring slot count");
    }
    return layout;
}

// Bound Host staging memory even when a rank owns multi-gigabyte tensors.
inline void ReadDeviceFile(const std::string& path, uint8_t* device, size_t bytes)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || static_cast<uint64_t>(file.tellg()) != bytes) {
        throw std::runtime_error("missing or wrong-size input: " + path);
    }
    file.seekg(0);
    std::vector<uint8_t> buffer(std::min(bytes, size_t{8 * 1024 * 1024}));
    for (size_t offset = 0; offset < bytes; offset += buffer.size()) {
        const size_t count = std::min(buffer.size(), bytes - offset);
        if (!file.read(reinterpret_cast<char*>(buffer.data()), count)) {
            throw std::runtime_error("failed to read: " + path);
        }
        Check(aclrtMemcpy(device + offset, count, buffer.data(), count, ACL_MEMCPY_HOST_TO_DEVICE), "input H2D");
    }
}

inline void WriteDeviceFile(const std::string& path, const uint8_t* device, size_t bytes)
{
    std::ofstream file(path, std::ios::binary);
    std::vector<uint8_t> buffer(std::min(bytes, size_t{8 * 1024 * 1024}));
    for (size_t offset = 0; offset < bytes; offset += buffer.size()) {
        const size_t count = std::min(buffer.size(), bytes - offset);
        Check(aclrtMemcpy(buffer.data(), count, device + offset, count, ACL_MEMCPY_DEVICE_TO_HOST), "output D2H");
        if (!file.write(reinterpret_cast<const char*>(buffer.data()), count)) {
            throw std::runtime_error("failed to write: " + path);
        }
    }
}

inline void ResetControl(const AllToAllLayout::Layout& layout, uint8_t* symmetric, aclrtStream stream)
{
    const size_t bytes = layout.symmetricBytes - layout.ready;
    Check(aclrtMemsetAsync(symmetric + layout.ready, bytes, 0, bytes, stream), "reset window control");
}
} // namespace AllToAllMatmulExample

template <bool IsQuantized>
class Ascend950AllToAllMatmulOperator : public CatccosOperator {
public:
    void AllocateDeviceSpace(
        KernelParams& params, const CocTilingParams& tiling, uint32_t rankId, std::string dataFile) override
    {
        using namespace AllToAllMatmulExample;
        const auto layout = GetLayout<IsQuantized>(tiling);
        const std::string suffix = "_" + std::to_string(rankId) + ".bin";
        auto allocate = [&](uint8_t*& ptr, size_t bytes, const std::string& name, int defaultValue) {
            Check(aclrtMalloc(reinterpret_cast<void**>(&ptr), bytes, ACL_MEM_MALLOC_HUGE_FIRST), "allocate tensor");
            if (dataFile.empty()) {
                Check(aclrtMemset(ptr, bytes, defaultValue, bytes), "initialize input");
            } else {
                ReadDeviceFile(dataFile + "/" + name + suffix, ptr, bytes);
            }
        };
        allocate(params.ptrA, static_cast<size_t>(layout.m) * layout.rowBytes, "input_a", IsQuantized ? 0x38 : 0);
        allocate(params.ptrB, layout.BBytes(), "input_b", IsQuantized ? 0x38 : 0);
        Check(
            aclrtMalloc(reinterpret_cast<void**>(&params.ptrC), layout.CBytes(), ACL_MEM_MALLOC_HUGE_FIRST),
            "allocate C");
        if constexpr (IsQuantized) {
            params.SetKernelParams(
                params.ptrA, params.ptrB, params.ptrC, static_cast<uint8_t*>(nullptr), static_cast<uint8_t*>(nullptr));
            allocate(params.customPtrs[0], static_cast<size_t>(layout.m) * layout.scaleK, "input_a_scale", 127);
            allocate(params.customPtrs[1], layout.ScaleBBytes(), "input_b_scale", 127);
        }
    }

    void WriteResultFile(
        const KernelParams& params, const CocTilingParams& tiling, uint32_t rankId, std::string dataFile) override
    {
        using namespace AllToAllMatmulExample;
        const auto layout = GetLayout<IsQuantized>(tiling);
        WriteDeviceFile(
            (dataFile.empty() ? "." : dataFile) + "/output_" + std::to_string(rankId) + ".bin", params.ptrC,
            layout.CBytes());
    }

    size_t GetSymmetricSize(const CocTilingParams& tiling) override
    {
        return AllToAllMatmulExample::GetLayout<IsQuantized>(tiling).symmetricBytes;
    }
    size_t GetWorkspaceSize(const CocTilingParams&) override { return 0; }
    CocCommType GetActualKernelType(const CocTilingParams&) override
    {
        return IsQuantized ? CocCommType::ASCEND950_MXFP8_ALLTOALL_MATMUL : CocCommType::ASCEND950_BF16_ALLTOALL_MATMUL;
    }
    bool CheckCocTilingParams(uint32_t rankSize, const CocTilingParams& tiling) override
    {
        using namespace AllToAllMatmulExample;
        AllToAllLayout::Layout layout;
        return AllToAllLayout::MakeLayout<IsQuantized>(
            tiling.m, tiling.n, tiling.k, rankSize, tiling.commTileM, layout, CATCCOS_MXFP8_ALLTOALL_GROUP_SIZE,
            ReadEnvUint("RING_SLOTS", AllToAllLayout::DEFAULT_RING_SLOTS));
    }
};

class Ascend950MxFp8AllToAllMatmulOperator : public Ascend950AllToAllMatmulOperator<true> {};
class Ascend950Bf16AllToAllMatmulOperator : public Ascend950AllToAllMatmulOperator<false> {};
REGISTER_OPERATOR("Ascend950MxFp8AllToAllMatmul", Ascend950MxFp8AllToAllMatmulOperator);
REGISTER_OPERATOR("Ascend950Bf16AllToAllMatmul", Ascend950Bf16AllToAllMatmulOperator);

#endif // ASCEND950_ALLTOALL_MATMUL_FUSED_HOST_H
