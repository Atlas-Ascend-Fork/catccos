/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "ascend950_alltoall_matmul_fused_device.h"
#include "ascend950_alltoall_matmul_fused_host.h"

#include <chrono>
#include <iomanip>
#include <sstream>
#include <type_traits>

using namespace AscendC;
using namespace Catccos;
using namespace AllToAllMatmulExample;

using LayoutA = Catlass::layout::RowMajor;
using LayoutB = Catlass::layout::ColumnMajor;
using LayoutC = Catlass::layout::RowMajor;
template <uint32_t TileK, uint32_t ScaleFactorK = 1>
using MxFp8Config = Ascend950MxFp8AllToAllMatmulConfig<
    float8_e4m3_t, LayoutA, float8_e4m3_t, LayoutB, float8_e8m0_t, LayoutA, float8_e8m0_t, LayoutB, bfloat16_t, LayoutC,
    TileK, ScaleFactorK>;
using Bf16Config = Ascend950Bf16AllToAllMatmulConfig<bfloat16_t, LayoutA, bfloat16_t, LayoutB, bfloat16_t, LayoutC>;
using BarrierKernel = Comm::Kernel::HierarchicalBarrier;

struct Options {
    uint32_t ranks = 0;
    uint32_t rank = 0;
    uint32_t m = 0;
    uint32_t n = 0;
    uint32_t k = 0;
    uint32_t iterations = 25;
    uint32_t windowRows = 512;
    bool bf16 = false;
    std::string endpoint;
    std::string dataPath;
    std::vector<int> devices;

    void Parse(int argc, char** argv)
    {
        if (argc < 7 || argc > 9) {
            throw std::invalid_argument(
                "Usage: a2a_matmul rank_size rank_id ip_port M N K [data_path] [device_id_list]");
        }
        ranks = ParseUint(argv[1]);
        rank = ParseUint(argv[2]);
        endpoint = argv[3];
        m = ParseUint(argv[4]);
        n = ParseUint(argv[5]);
        k = ParseUint(argv[6]);
        if (argc > 7) {
            dataPath = argv[7];
        }
        const char* dtype = std::getenv("DTYPE");
        if (dtype != nullptr && std::strcmp(dtype, "bf16") != 0 && std::strcmp(dtype, "mxfp8") != 0) {
            throw std::invalid_argument("DTYPE must be bf16 or mxfp8");
        }
        bf16 = dtype != nullptr && std::strcmp(dtype, "bf16") == 0;
        iterations = ReadEnvUint("ITERATIONS", iterations);
        windowRows = ReadEnvUint("WINDOW_ROWS", windowRows);
        if (argc > 8) {
            std::istringstream list(argv[8]);
            std::string item;
            while (std::getline(list, item, ',')) {
                const uint32_t device = ParseUint(item);
                if (device >= AllToAllLayout::MAX_LOCAL_DEVICES ||
                    std::find(devices.begin(), devices.end(), static_cast<int>(device)) != devices.end()) {
                    throw std::invalid_argument("invalid or duplicate local device ID");
                }
                devices.push_back(static_cast<int>(device));
            }
        } else {
            for (uint32_t device = 0; device < CATCCOS_MXFP8_ALLTOALL_GROUP_SIZE; ++device) {
                devices.push_back(static_cast<int>(device));
            }
        }
        const uint32_t localRanks = static_cast<uint32_t>(devices.size());
        if (localRanks != CATCCOS_MXFP8_ALLTOALL_GROUP_SIZE || (ranks != localRanks && ranks != 2 * localRanks) ||
            rank >= ranks) {
            throw std::invalid_argument("rank topology must match the compiled GROUP_SIZE and local devices");
        }
        if (iterations == 0 || m > UINT32_MAX / ranks || k % ranks != 0) {
            throw std::invalid_argument("invalid iteration count, input row count or K/rank_size");
        }
    }
};

struct RuntimeResources {
    bool aclInitialized = false;
    bool deviceSet = false;
    bool shmemInitialized = false;
    bool failed = false;
    int device = 0;
    aclrtStream stream = nullptr;
    uint8_t* symmetric = nullptr;
    uint8_t* barrierWorkspace = nullptr;
    uint32_t barrierEpoch = 0;
    KernelParams tensors;

    ~RuntimeResources()
    {
        if (failed) {
            return;
        }
        FreeDeviceSpace(tensors);
        // Release the pinned pointer table before ACL shutdown.
        tensors.SetKernelParams(nullptr, nullptr, nullptr);
        if (barrierWorkspace != nullptr) {
            aclshmem_free(barrierWorkspace);
        }
        if (symmetric != nullptr) {
            aclshmem_free(symmetric);
        }
        if (shmemInitialized) {
            (void)aclshmem_finalize();
        }
        if (stream != nullptr) {
            (void)aclrtDestroyStream(stream);
        }
        if (deviceSet) {
            (void)aclrtResetDevice(device);
        }
        if (aclInitialized) {
            (void)aclFinalize();
        }
    }
};

void WorldBarrier(const Options& options, RuntimeResources& resources)
{
    if (resources.barrierEpoch == UINT32_MAX) {
        throw std::overflow_error("barrier epoch exhausted");
    }
    const BarrierKernel::Arguments args{
        options.rank, options.ranks, CATCCOS_MXFP8_ALLTOALL_GROUP_SIZE, ++resources.barrierEpoch};
    DGemm::Device::DeviceDGemm<BarrierKernel> barrier;
    Check(static_cast<int>(barrier.Initialize(args, resources.barrierWorkspace)), "initialize barrier");
    DGemm::Device::KernelAdapter<BarrierKernel>
        <<<1, nullptr, resources.stream>>>(barrier.params(), shmemx_get_ffts_config(), nullptr);
    Check(aclrtSynchronizeStream(resources.stream), "world barrier");
}

template <class Config>
void RunKernel(
    const Options& options, const CocTilingParams& tiling, const AllToAllLayout::Layout& layout,
    RuntimeResources& resources, uint32_t blockNum)
{
    using DeviceOp = typename Config::Device;
    const auto& tensors = resources.tensors;
    const Catlass::GemmCoord shape{tiling.m, tiling.n, tiling.k};
    const typename DeviceOp::Arguments args = [&]() -> typename DeviceOp::Arguments {
        if constexpr (std::is_same_v<Config, Bf16Config>) {
            return {
                shape,
                options.rank,
                options.ranks,
                options.windowRows,
                tensors.ptrA,
                tensors.ptrB,
                tensors.ptrC,
                resources.symmetric,
                0,
                layout.slotCount};
        } else {
            return {
                shape,
                options.rank,
                options.ranks,
                options.windowRows,
                tensors.ptrA,
                tensors.ptrB,
                tensors.customPtrs[0],
                tensors.customPtrs[1],
                tensors.ptrC,
                resources.symmetric,
                0,
                layout.slotCount};
        }
    }();
    DeviceOp device;
    Check(static_cast<int>(device.Initialize(args)), "initialize alltoall matmul");
    auto params = device.params();
    const uint64_t ffts = shmemx_get_ffts_config();
    std::vector<double> timings;
    timings.reserve(options.iterations);
    uint32_t baseTicket = 0;
    for (uint32_t iteration = 0; iteration < options.iterations; ++iteration) {
        // All peers finish the previous call before any rank reuses its control state.
        WorldBarrier(options, resources);
        if (uint64_t(baseTicket) + layout.windowCount > UINT32_MAX) {
            ResetControl(layout, resources.symmetric, resources.stream);
            WorldBarrier(options, resources);
            baseTicket = 0;
        }
        params.baseTicket = baseTicket;
        baseTicket += layout.windowCount;
        const auto begin = std::chrono::steady_clock::now();
        DGemm::Device::KernelAdapter<typename DeviceOp::Kernel>
            <<<blockNum, nullptr, resources.stream>>>(params, ffts, nullptr);
        Check(aclrtSynchronizeStream(resources.stream), "alltoall matmul");
        timings.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count());
    }
    WorldBarrier(options, resources);
    std::cout << std::fixed << std::setprecision(3);
    for (size_t iteration = 0; iteration < timings.size(); ++iteration) {
        std::cout << "TIMING rank=" << options.rank << " iter=" << iteration << " total_us=" << timings[iteration]
                  << '\n';
    }
}

// Bound scale buffering while keeping each group within one source's K segment.
template <uint32_t TileK, uint32_t ScaleFactorK = 4>
void RunMxFp8Kernel(
    const Options& options, const CocTilingParams& tiling, const AllToAllLayout::Layout& layout,
    RuntimeResources& resources, uint32_t blockNum)
{
    if (tiling.k % (TileK * ScaleFactorK) == 0) {
        RunKernel<MxFp8Config<TileK, ScaleFactorK>>(options, tiling, layout, resources, blockNum);
    } else if constexpr (ScaleFactorK > 1) {
        RunMxFp8Kernel<TileK, ScaleFactorK - 1>(options, tiling, layout, resources, blockNum);
    }
}

int main(int argc, char** argv)
{
    Options options;
    RuntimeResources resources;
    try {
        options.Parse(argc, argv);
        CocTilingParams tiling;
        tiling.m = options.m * options.ranks;
        tiling.n = options.n;
        tiling.k = options.k / options.ranks;
        tiling.rankSize = options.ranks;
        tiling.transB = 1;
        tiling.m0 = tiling.n0 = 256;
        tiling.k0 = options.bf16 ? 128 : AllToAllLayout::SelectTileK(tiling.k);
        tiling.commTileM = options.windowRows;
        const auto layout = options.bf16 ? GetLayout<false>(tiling) : GetLayout<true>(tiling);
        auto op = OperatorRegistry::Instance().CreateOperator(
            options.bf16 ? "Ascend950Bf16AllToAllMatmul" : "Ascend950MxFp8AllToAllMatmul");
        if (!op) {
            throw std::runtime_error("AllToAll MatMul operator not registered");
        }
        Check(aclInit(nullptr), "aclInit");
        resources.aclInitialized = true;
        resources.device = options.devices[options.rank % options.devices.size()];
        Check(aclrtSetDevice(resources.device), "aclrtSetDevice");
        resources.deviceSet = true;
        auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
        if (platform == nullptr || platform->GetCoreNumAic() == 0 ||
            platform->GetCoreNumAic() > AllToAllLayout::MAX_AIC_COUNT ||
            platform->GetCoreNumAiv() < static_cast<int>(options.ranks + 1) ||
            platform->GetCoreNumAic() * 2 < static_cast<int>(options.ranks + 1)) {
            throw std::runtime_error("insufficient AIC/AIV resources");
        }
        Check(aclrtCreateStream(&resources.stream), "aclrtCreateStream");
        const bool crossNode = options.ranks > options.devices.size();
        Check(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 1), "set UDMA QP count");
        if (crossNode) {
            Check(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_ROCE, 1), "set RDMA QP count");
        }
        aclshmemx_uniqueid_t uid{};
        aclshmemx_init_attr_t attributes{};
        if (options.endpoint.size() >= sizeof(attributes.ip_port)) {
            throw std::invalid_argument("SHMEM endpoint exceeds attribute buffer");
        }
        Check(
            set_attr(options.rank, options.ranks, layout.heapBytes, options.endpoint.c_str(), &attributes, &uid),
            "set SHMEM attributes");
        attributes.option_attr.data_op_engine_type =
            static_cast<data_op_engine_type_t>(ACLSHMEM_DATA_OP_UDMA | (crossNode ? ACLSHMEM_DATA_OP_ROCE : 0));
        attributes.runtime_config.udma_shared_jetty = ACLSHMEM_CONFIG_DISABLED;
        Check(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes), "initialize SHMEM");
        resources.shmemInitialized = true;
        resources.symmetric = static_cast<uint8_t*>(aclshmem_align(AllToAllLayout::ALIGNMENT, layout.symmetricBytes));
        const auto barrierBytes =
            BarrierKernel::GetWorkspaceSize({options.rank, options.ranks, CATCCOS_MXFP8_ALLTOALL_GROUP_SIZE, 0});
        resources.barrierWorkspace = static_cast<uint8_t*>(aclshmem_calloc(1, barrierBytes));
        if (resources.symmetric == nullptr || resources.barrierWorkspace == nullptr) {
            throw std::runtime_error("allocate SHMEM workspace failed");
        }
        op->AllocateDeviceSpace(resources.tensors, tiling, options.rank, options.dataPath);
        ResetControl(layout, resources.symmetric, resources.stream);
        std::cout << "CONFIG rank=" << options.rank << " world=" << options.ranks << " M=" << options.m
                  << " N=" << options.n << " K=" << options.k << " window_rows=" << options.windowRows
                  << " slots=" << layout.slotCount << " heap_bytes=" << layout.heapBytes << std::endl;
        const auto run = options.bf16 ?
                             &RunKernel<Bf16Config> :
                             (tiling.k0 == 256 ? &RunMxFp8Kernel<256> :
                                                 (tiling.k0 == 128 ? &RunMxFp8Kernel<128> : &RunMxFp8Kernel<64>));
        run(options, tiling, layout, resources, static_cast<uint32_t>(platform->GetCoreNumAic()));
        op->WriteResultFile(resources.tensors, tiling, options.rank, options.dataPath);
    } catch (const std::exception& error) {
        resources.failed = true;
        std::cerr << "rank " << options.rank << ": " << error.what() << std::endl;
        if (resources.shmemInitialized) {
            aclshmem_global_exit(1);
        }
        return 1;
    }
    return 0;
}
