// SPDX-License-Identifier: MIT
//
// Standalone 17-layer XeFG D3D12 micro-benchmark:
//   SM 6.10 LinAlg Wave Matrix (dx::linalg::Matrix 16x16x16 INT8->INT32) vs SM 6.6 dot4add_i8packed.
//
// Supports Agility SDK 1.621 Independent Devices API (ID3D12SDKConfiguration1::CreateDeviceFactory)
// so it can test SM 6.10 LinAlg on any Windows system without modifying a game's D3D12 runtime.
//
// Build (x64 Native Tools Command Prompt or via build_and_run.ps1):
//   cl /std:c++20 /O2 /EHsc /W4 xefg_linalg_bench.cpp /link d3d12.lib dxgi.lib dxguid.lib

#define NOMINMAX
#include <Windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include "phase0_verify.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace
{
constexpr uint32_t kAgilitySdkVersion = 621u;
constexpr uint32_t kShaderModel610    = 0x6Au;

// D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT as declared in the Agility SDK 1.621 retail d3d12.h
// (enum value 77, struct = one D3D12_LINEAR_ALGEBRA_TIER, TIER_1_0 = 0x10). Declared locally so the
// probe works with any d3d12.h (the tier is an enum, so it cannot be detected with #ifdef).
constexpr uint32_t kFeatureLinearAlgebraSupport = 77u;
constexpr uint32_t kLinearAlgebraTier1_0 = 0x10u;
struct LocalLinearAlgebraSupportData
{
    uint32_t LinearAlgebraTier;
};

// D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT (78), retail 1.621 layout:
// OperationType + union whose largest member (THREADGROUP_MATRIX_MULTIPLY_SUPPORT) is 36 bytes -> 40 bytes.
// WAVE_MATRIX_MULTIPLY_SUPPORT = Inputs {WaveSize, A, B, Acc} + Shape {M, K, N} + SupportFlags.
constexpr uint32_t kFeatureLinearAlgebraMatrixOperationSupport = 78u;
constexpr uint32_t kFeatureLinearAlgebraOperationEnumeration = 80u;
constexpr uint32_t kLinAlgOpWaveMatrixMultiply = 1u;
constexpr uint32_t kLinAlgDataTypeSint8 = 18u;
constexpr uint32_t kLinAlgDataTypeSint32 = 4u;
constexpr uint32_t kLinAlgMulSupported = 0x1u;
constexpr uint32_t kLinAlgMulEmulatedInputs = 0x2u;
constexpr uint32_t kLinAlgMulEmulatedOutputs = 0x4u;
struct LocalWaveMatrixMultiplySupport
{
    uint32_t WaveSize;
    uint32_t MatrixAComponentType;
    uint32_t MatrixBComponentType;
    uint32_t AccumulatorComponentType;
    uint32_t M, K, N;
    uint32_t SupportFlags;
};
struct LocalLinearAlgebraMatrixOperationSupport
{
    uint32_t OperationType;
    union
    {
        LocalWaveMatrixMultiplySupport WaveMatrixMultiply;
        uint32_t Raw[9]; // 36 bytes = THREADGROUP_MATRIX_MULTIPLY_SUPPORT
    };
};
static_assert(sizeof(LocalLinearAlgebraMatrixOperationSupport) == 40, "feature 78 struct must be 40 bytes");
struct LocalWaveMatrixMultiplyEnumEntry
{
    uint32_t MinWaveSize, MaxWaveSize;
    uint32_t MatrixAComponentType, MatrixBComponentType, AccumulatorComponentType;
    uint32_t SupportFlags;
    uint32_t M, K, N;
};
struct LocalLinearAlgebraOperationEnumeration
{
    uint32_t OperationType;
    uint32_t NumEntries;
    void* Entries;
};
static_assert(sizeof(LocalLinearAlgebraOperationEnumeration) == 16, "feature 80 struct must be 16 bytes on x64");

struct LayerSpec
{
    const char* program;
    const char* kernel;
    uint32_t family;   // 0 = PoolConv, 1 = UpSkip, 2 = Flow
    uint32_t inC;      // IN slices (each 16 ch)
    uint32_t outC;     // OUT slices (Family 0/1) or channels (Family 2)
    uint32_t pool;     // 1 = 2x2 maxpool
    uint32_t tileH;
    uint32_t zSplit;
    uint32_t scaleDiv; // Spatial pyramid divisor relative to full render resolution
};

// Exact 17 XeFG ported INT8 layers from src/MfgPort/Cuda/cuda_layers.h
constexpr LayerSpec kLayers[17] = {
    { "aa016078", "L_aa016078",     0,  1,  1, 1, 16, 1, 1 },
    { "198d6bf8", "L_198d6bf8",     0,  1,  2, 1,  8, 1, 2 },
    { "dcd8becf", "L_dcd8becf",     0,  2,  4, 1, 16, 2, 4 },
    { "efbe3788", "L_efbe3788",     0,  4,  8, 1,  8, 4, 8 },
    { "50f0c205", "L_50f0c205",     0,  8,  4, 0,  4, 4, 16 },
    { "a3c3caa1", "L_a3c3caa1",     0,  4,  2, 0,  8, 1, 8 },
    { "9481d452", "L_9481d452",     0,  1,  1, 0, 16, 1, 2 },
    { "06e97933", "L_06e97933",     0,  2,  1, 0, 16, 1, 1 },
    { "3ed03daf", "L_3ed03daf",     1,  1,  1, 0, 16, 1, 1 },
    { "748b0baf", "L_748b0baf",     1,  4,  4, 0,  8, 1, 4 },
    { "cb391582", "L_cb391582",     1,  2,  2, 0, 16, 1, 2 },
    { "fc1b8a04", "L_fc1b8a04",     2, 14,  8, 0,  8, 7, 8 },
    { "3459485",  "L_3459485",      2, 14,  8, 0,  8, 7, 4 },
    { "3452733",  "L_3452733",      2, 14,  8, 0,  8, 7, 2 },
    { "55e5d6b9", "L_flow16_acc17", 2,  4, 16, 0,  8, 2, 4 },
    { "34517926", "L_flow16_acc17", 2,  4, 16, 0,  8, 2, 2 },
    { "3453044",  "L_3453044",      2,  4, 16, 0,  8, 2, 8 },
};

struct BenchCB
{
    uint32_t actStrideBytes;
    uint32_t wgtStrideBytes;
    uint32_t outStrideBytes;
    uint32_t actMask;
    uint32_t verifyTilesPerZ; // 0 = benchmark addressing
};

struct LayerTiming
{
    double avgMs = 0.0;
    double p50Ms = 0.0;
    double minMs = 0.0;
    bool ok = false;
};

std::vector<uint8_t> ReadFileBytes(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in)
        return {};
    const auto sz = in.tellg();
    if (sz <= 0)
        return {};
    std::vector<uint8_t> data(static_cast<size_t>(sz));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(data.data()), sz);
    return in ? data : std::vector<uint8_t>{};
}

bool CreateDeviceWithOptionalAgility(
    IDXGIAdapter1* adapter,
    const std::string& agilityDir,
    ComPtr<ID3D12Device>& outDevice,
    bool& usedIndependentFactory)
{
    usedIndependentFactory = false;
    if (!agilityDir.empty())
    {
        ComPtr<ID3D12SDKConfiguration> sdkConfig;
        if (SUCCEEDED(D3D12GetInterface(CLSID_D3D12SDKConfiguration, IID_PPV_ARGS(&sdkConfig))) && sdkConfig)
        {
            ComPtr<ID3D12SDKConfiguration1> sdkConfig1;
            if (SUCCEEDED(sdkConfig.As(&sdkConfig1)) && sdkConfig1)
            {
                ComPtr<ID3D12DeviceFactory> factory;
                const HRESULT hrFactory = sdkConfig1->CreateDeviceFactory(kAgilitySdkVersion, agilityDir.c_str(), IID_PPV_ARGS(&factory));
                if (SUCCEEDED(hrFactory) && factory)
                {
                    const HRESULT hrDev = factory->CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&outDevice));
                    if (SUCCEEDED(hrDev) && outDevice)
                    {
                        usedIndependentFactory = true;
                        return true;
                    }
                    std::printf("[warn] ID3D12DeviceFactory::CreateDevice failed: 0x%08lX, falling back to D3D12CreateDevice\n",
                        static_cast<unsigned long>(hrDev));
                }
                else
                {
                    std::printf("[warn] CreateDeviceFactory(%u, \"%s\") failed: 0x%08lX, falling back to D3D12CreateDevice\n",
                        kAgilitySdkVersion, agilityDir.c_str(), static_cast<unsigned long>(hrFactory));
                }
            }
        }
    }

    const HRESULT hr = D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&outDevice));
    return SUCCEEDED(hr) && outDevice;
}

ComPtr<ID3D12Resource> CreateDefaultBuffer(ID3D12Device* dev, uint64_t bytes, D3D12_RESOURCE_FLAGS flags)
{
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = (bytes + 255ull) & ~255ull;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.Format = DXGI_FORMAT_UNKNOWN;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = flags;
    ComPtr<ID3D12Resource> res;
    if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&res))))
        return {};
    return res;
}

ComPtr<ID3D12Resource> CreateReadbackBuffer(ID3D12Device* dev, uint64_t bytes)
{
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = (bytes + 255ull) & ~255ull;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.Format = DXGI_FORMAT_UNKNOWN;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> res;
    if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&res))))
        return {};
    return res;
}

uint32_t LayerZBlocks(const LayerSpec& L) { return (L.family == 2u) ? 2u : std::max(1u, L.outC / std::max(1u, L.zSplit)); }
uint32_t LayerNumWaves(const LayerSpec& L) { return ((L.family != 2u) && (L.tileH >= 16u)) ? 8u : 4u; }

// Deterministic int8 data covering the full range (-128..127).
void FillPattern(uint8_t* dst, size_t bytes, uint32_t seed)
{
    uint32_t x = seed;
    for (size_t i = 0; i < bytes; ++i)
    {
        x = x * 1664525u + 1013904223u;
        dst[i] = static_cast<uint8_t>(x >> 24);
    }
}

bool UploadPatterns(ID3D12Device* dev, ID3D12CommandQueue* queue, ID3D12Resource* actBuf, ID3D12Resource* wgtBuf,
    uint64_t bytes, std::vector<uint8_t>& actHost, std::vector<uint8_t>& wgtHost)
{
    actHost.resize(bytes);
    wgtHost.resize(bytes);
    FillPattern(actHost.data(), bytes, 0x1234567u);
    FillPattern(wgtHost.data(), bytes, 0x89abcdefu);

    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_UPLOAD;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = bytes * 2u;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> upload;
    if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&upload))))
        return false;
    uint8_t* map = nullptr;
    if (FAILED(upload->Map(0, nullptr, reinterpret_cast<void**>(&map))) || !map)
        return false;
    std::memcpy(map, actHost.data(), bytes);
    std::memcpy(map + bytes, wgtHost.data(), bytes);
    upload->Unmap(0, nullptr);

    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> cmd;
    ComPtr<ID3D12Fence> fence;
    if (FAILED(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc))) ||
        FAILED(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&cmd))) ||
        FAILED(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))))
        return false;
    // Buffers in COMMON are implicitly promoted to COPY_DEST and decay back to COMMON after execution.
    cmd->CopyBufferRegion(actBuf, 0, upload.Get(), 0, bytes);
    cmd->CopyBufferRegion(wgtBuf, 0, upload.Get(), bytes, bytes);
    cmd->Close();
    ID3D12CommandList* lists[] = { cmd.Get() };
    queue->ExecuteCommandLists(1, lists);
    queue->Signal(fence.Get(), 1);
    HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!ev)
        return false;
    fence->SetEventOnCompletion(1, ev);
    WaitForSingleObject(ev, 30000);
    CloseHandle(ev);
    return fence->GetCompletedValue() >= 1;
}

// CPU reference for one verify dispatch. Both shaders read A identically; B differs:
// LinAlg loads B row-major (K x N, element (kk, n) at kk*16 + n), dot4 reads it as N x K (n*16 + kk).
void ReferenceTile(const LayerSpec& L, bool bRowMajor, uint32_t z, uint32_t rawTile, uint32_t zb,
    const std::vector<uint8_t>& act, const std::vector<uint8_t>& wgt, int32_t out[256])
{
    const uint32_t zBlocks = LayerZBlocks(L);
    const uint32_t kIters = L.inC * 9u;
    const uint32_t tileId = rawTile & 4095u;
    const size_t actBase = static_cast<size_t>(tileId) * 256u;
    const size_t wgtBaseZ = static_cast<size_t>((z * zBlocks + zb) & 15u) * (kIters * 256u);
    for (uint32_t m = 0; m < 16u; ++m)
        for (uint32_t n = 0; n < 16u; ++n)
        {
            int32_t sum = 0;
            for (uint32_t k = 0; k < kIters; ++k)
            {
                const size_t aRow = actBase + (k & 15u) * 16u + m * 16u;
                const size_t bTile = wgtBaseZ + static_cast<size_t>(k) * 256u;
                for (uint32_t kk = 0; kk < 16u; ++kk)
                {
                    const int32_t a = static_cast<int8_t>(act[aRow + kk]);
                    const int32_t b = static_cast<int8_t>(wgt[bTile + (bRowMajor ? (kk * 16u + n) : (n * 16u + kk))]);
                    sum += a * b;
                }
            }
            out[m * 16u + n] = sum;
        }
}

struct VerifyResult
{
    bool ran = false;
    uint64_t checked = 0;
    uint64_t mismatches = 0;
};

VerifyResult VerifyLayer(ID3D12Device* dev, ID3D12CommandQueue* queue, ID3D12RootSignature* rootSig,
    ID3D12Resource* actBuf, ID3D12Resource* wgtBuf, ID3D12Resource* outBuf,
    const std::filesystem::path& dxilPath, const LayerSpec& L, bool bRowMajor,
    const std::vector<uint8_t>& actHost, const std::vector<uint8_t>& wgtHost)
{
    VerifyResult r;
    const auto bytes = ReadFileBytes(dxilPath);
    if (bytes.empty())
        return r;
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature = rootSig;
    pd.CS.pShaderBytecode = bytes.data();
    pd.CS.BytecodeLength = bytes.size();
    ComPtr<ID3D12PipelineState> pso;
    if (FAILED(dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso))) || !pso)
        return r;

    const uint32_t gx = 4u, gz = std::min(2u, std::max(1u, L.zSplit));
    const uint32_t zBlocks = LayerZBlocks(L);
    const uint32_t tilesPerZ = gx * LayerNumWaves(L);
    const uint64_t outBytes = static_cast<uint64_t>(gz) * tilesPerZ * zBlocks * 1024u;
    auto readback = CreateReadbackBuffer(dev, outBytes);
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> cmd;
    ComPtr<ID3D12Fence> fence;
    if (!readback ||
        FAILED(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc))) ||
        FAILED(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), pso.Get(), IID_PPV_ARGS(&cmd))) ||
        FAILED(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))))
        return r;

    const BenchCB cb{ 16u, 16u, 64u, 4095u, tilesPerZ };
    cmd->SetComputeRootSignature(rootSig);
    cmd->SetComputeRoot32BitConstants(0, 5, &cb, 0);
    cmd->SetComputeRootShaderResourceView(1, actBuf->GetGPUVirtualAddress());
    cmd->SetComputeRootShaderResourceView(2, wgtBuf->GetGPUVirtualAddress());
    cmd->SetComputeRootUnorderedAccessView(3, outBuf->GetGPUVirtualAddress());
    cmd->Dispatch(gx, 1u, gz);
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = outBuf;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    cmd->ResourceBarrier(1, &b);
    cmd->CopyBufferRegion(readback.Get(), 0, outBuf, 0, outBytes);
    cmd->Close();
    ID3D12CommandList* lists[] = { cmd.Get() };
    queue->ExecuteCommandLists(1, lists);
    queue->Signal(fence.Get(), 1);
    HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!ev)
        return r;
    fence->SetEventOnCompletion(1, ev);
    WaitForSingleObject(ev, 60000);
    CloseHandle(ev);
    if (fence->GetCompletedValue() < 1)
        return r;

    void* mapped = nullptr;
    D3D12_RANGE range{ 0, static_cast<SIZE_T>(outBytes) };
    if (FAILED(readback->Map(0, &range, &mapped)) || !mapped)
        return r;
    const int32_t* gpu = static_cast<const int32_t*>(mapped);
    r.ran = true;
    int32_t ref[256];
    for (uint32_t z = 0; z < gz; ++z)
        for (uint32_t t = 0; t < tilesPerZ; ++t)
            for (uint32_t zb = 0; zb < zBlocks; ++zb)
            {
                ReferenceTile(L, bRowMajor, z, t, zb, actHost, wgtHost, ref);
                const int32_t* got = gpu + static_cast<size_t>((z * tilesPerZ + t) * zBlocks + zb) * 256u;
                for (uint32_t e = 0; e < 256u; ++e)
                {
                    ++r.checked;
                    if (got[e] != ref[e])
                    {
                        if (r.mismatches < 3u)
                            std::printf("    mismatch %s z=%u tile=%u zb=%u m=%u n=%u: gpu=%d ref=%d\n",
                                L.program, z, t, zb, e / 16u, e % 16u, got[e], ref[e]);
                        ++r.mismatches;
                    }
                }
            }
    D3D12_RANGE empty{ 0, 0 };
    readback->Unmap(0, &empty);
    return r;
}

bool RunModeBench(
    ID3D12Device* dev,
    ID3D12CommandQueue* queue,
    ID3D12RootSignature* rootSig,
    ID3D12Resource* actBuf,
    ID3D12Resource* wgtBuf,
    ID3D12Resource* outBuf,
    uint32_t renderW,
    uint32_t renderH,
    uint32_t warmupIters,
    uint32_t timedIters,
    const std::filesystem::path& shaderDir,
    const char* modeLabel,
    std::array<LayerTiming, 17>& outTimings)
{
    uint64_t freq = 0;
    if (FAILED(queue->GetTimestampFrequency(&freq)) || freq == 0)
        return false;

    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> cmd;
    ComPtr<ID3D12Fence> fence;
    if (FAILED(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc))) ||
        FAILED(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&cmd))) ||
        FAILED(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))))
        return false;
    cmd->Close();

    HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!ev)
        return false;

    const uint32_t queryCount = 2u * timedIters;
    D3D12_QUERY_HEAP_DESC qhd{};
    qhd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    qhd.Count = queryCount;
    ComPtr<ID3D12QueryHeap> qheap;
    if (FAILED(dev->CreateQueryHeap(&qhd, IID_PPV_ARGS(&qheap))))
    {
        CloseHandle(ev);
        return false;
    }
    auto readback = CreateReadbackBuffer(dev, static_cast<uint64_t>(queryCount) * sizeof(uint64_t));
    if (!readback)
    {
        CloseHandle(ev);
        return false;
    }

    uint64_t fenceVal = 0;
    bool anyOk = false;
    const BenchCB cb{ 16u, 16u, 64u, 4095u, 0u };

    for (size_t i = 0; i < 17; ++i)
    {
        const auto& L = kLayers[i];
        const auto dxilPath = shaderDir / (std::string(L.program) + ".dxil");
        const auto bytes = ReadFileBytes(dxilPath);
        if (bytes.empty())
        {
            std::printf("[%s] missing shader: %s\n", modeLabel, dxilPath.string().c_str());
            continue;
        }

        D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
        pd.pRootSignature = rootSig;
        pd.CS.pShaderBytecode = bytes.data();
        pd.CS.BytecodeLength = bytes.size();
        ComPtr<ID3D12PipelineState> pso;
        const HRESULT hrPso = dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso));
        if (FAILED(hrPso) || !pso)
        {
            std::printf("[%s] CreateComputePipelineState failed for %s (%s): 0x%08lX\n",
                modeLabel, L.program, L.kernel, static_cast<unsigned long>(hrPso));
            continue;
        }

        const uint32_t lw = std::max(16u, renderW / L.scaleDiv);
        const uint32_t lh = std::max(16u, renderH / L.scaleDiv);
        const uint32_t tileW = (L.pool != 0) ? 8u : 16u;
        const uint32_t gx = (lw + tileW - 1u) / tileW;
        const uint32_t gy = (lh + L.tileH - 1u) / L.tileH;
        const uint32_t gz = std::max(1u, L.zSplit);

        alloc->Reset();
        cmd->Reset(alloc.Get(), pso.Get());
        cmd->SetComputeRootSignature(rootSig);
        cmd->SetComputeRoot32BitConstants(0, 5, &cb, 0);
        cmd->SetComputeRootShaderResourceView(1, actBuf->GetGPUVirtualAddress());
        cmd->SetComputeRootShaderResourceView(2, wgtBuf->GetGPUVirtualAddress());
        cmd->SetComputeRootUnorderedAccessView(3, outBuf->GetGPUVirtualAddress());

        D3D12_RESOURCE_BARRIER uavBarrier{};
        uavBarrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        uavBarrier.UAV.pResource = outBuf;

        for (uint32_t w = 0; w < warmupIters; ++w)
        {
            cmd->Dispatch(gx, gy, gz);
            cmd->ResourceBarrier(1, &uavBarrier);
        }

        for (uint32_t it = 0; it < timedIters; ++it)
        {
            cmd->EndQuery(qheap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2u * it);
            cmd->Dispatch(gx, gy, gz);
            cmd->ResourceBarrier(1, &uavBarrier);
            cmd->EndQuery(qheap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2u * it + 1u);
        }

        cmd->ResolveQueryData(qheap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, queryCount, readback.Get(), 0);
        cmd->Close();

        ID3D12CommandList* lists[] = { cmd.Get() };
        queue->ExecuteCommandLists(1, lists);
        ++fenceVal;
        queue->Signal(fence.Get(), fenceVal);
        if (fence->GetCompletedValue() < fenceVal)
        {
            fence->SetEventOnCompletion(fenceVal, ev);
            WaitForSingleObject(ev, 15000);
        }

        uint64_t* ts = nullptr;
        D3D12_RANGE range{ 0, static_cast<SIZE_T>(queryCount) * sizeof(uint64_t) };
        if (SUCCEEDED(readback->Map(0, &range, reinterpret_cast<void**>(&ts))) && ts)
        {
            std::vector<double> samples;
            samples.reserve(timedIters);
            for (uint32_t it = 0; it < timedIters; ++it)
            {
                const uint64_t dt = (ts[2u * it + 1u] >= ts[2u * it]) ? (ts[2u * it + 1u] - ts[2u * it]) : 0ull;
                samples.push_back((static_cast<double>(dt) * 1000.0) / static_cast<double>(freq));
            }
            D3D12_RANGE empty{ 0, 0 };
            readback->Unmap(0, &empty);

            std::sort(samples.begin(), samples.end());
            const double sum = std::accumulate(samples.begin(), samples.end(), 0.0);
            outTimings[i].avgMs = sum / static_cast<double>(samples.size());
            outTimings[i].p50Ms = samples[samples.size() / 2];
            outTimings[i].minMs = samples.front();
            outTimings[i].ok = true;
            anyOk = true;
        }
    }

    CloseHandle(ev);
    return anyOk;
}
} // namespace

int main(int argc, char** argv)
{
    uint32_t renderW = 2560u, renderH = 1440u;
    uint32_t warmupIters = 20u, timedIters = 100u;
    uint32_t adapterIdx = 0u;
    std::string agilityDir = ".\\D3D12";
    std::filesystem::path shaderRoot = "shaders";
    std::string tsvPath = "xefg_linalg_17layer_results.tsv";
    bool useWarp = false;
    bool probeOnly = false;
    bool verify = false;
    bool forceSm610 = false;
    std::string verifyLayer;

    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg == "--res" && i + 1 < argc)
        {
            const std::string r = argv[++i];
            if (r == "1080p")      { renderW = 1920u; renderH = 1080u; }
            else if (r == "1440p") { renderW = 2560u; renderH = 1440u; }
            else if (r == "4k")    { renderW = 3840u; renderH = 2160u; }
            else
            {
                unsigned w = 0, h = 0;
                if (std::sscanf(r.c_str(), "%ux%u", &w, &h) == 2 && w >= 64 && h >= 64) { renderW = w; renderH = h; }
            }
        }
        else if (arg == "--iters" && i + 1 < argc)      timedIters = static_cast<uint32_t>(std::max(1, std::atoi(argv[++i])));
        else if (arg == "--warmup" && i + 1 < argc)     warmupIters = static_cast<uint32_t>(std::max(0, std::atoi(argv[++i])));
        else if (arg == "--adapter" && i + 1 < argc)    adapterIdx = static_cast<uint32_t>(std::max(0, std::atoi(argv[++i])));
        else if (arg == "--agility-dir" && i + 1 < argc) agilityDir = argv[++i];
        else if (arg == "--shaders" && i + 1 < argc)    shaderRoot = argv[++i];
        else if (arg == "--tsv" && i + 1 < argc)        tsvPath = argv[++i];
        else if (arg == "--warp")                       useWarp = true;
        else if (arg == "--probe-only")                 probeOnly = true;
        else if (arg == "--verify")                     verify = true;
        else if (arg == "--force-sm610")                forceSm610 = true;
        else if (arg == "--verify-layer" && i + 1 < argc) verifyLayer = argv[++i];
    }

    ComPtr<IDXGIFactory6> factory;
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))))
    {
        std::printf("[error] CreateDXGIFactory2 failed\n");
        return 1;
    }

    ComPtr<IDXGIAdapter1> adapter;
    if (useWarp)
    {
        if (FAILED(factory->EnumWarpAdapter(IID_PPV_ARGS(&adapter))))
        {
            std::printf("[error] EnumWarpAdapter failed\n");
            return 1;
        }
    }
    else if (FAILED(factory->EnumAdapterByGpuPreference(adapterIdx, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter))))
    {
        std::printf("[error] Failed to enumerate adapter %u\n", adapterIdx);
        return 1;
    }

    DXGI_ADAPTER_DESC1 ad{};
    adapter->GetDesc1(&ad);
    char gpuName[256]{};
    WideCharToMultiByte(CP_UTF8, 0, ad.Description, -1, gpuName, sizeof(gpuName), nullptr, nullptr);

    ComPtr<ID3D12Device> dev;
    bool usedIndependentFactory = false;
    if (!CreateDeviceWithOptionalAgility(adapter.Get(), agilityDir, dev, usedIndependentFactory))
    {
        std::printf("[error] D3D12 device creation failed\n");
        return 1;
    }

    // Probe HighestShaderModel (up to SM 6.10 = 0x6A)
    uint32_t highestSm = 0;
    HRESULT sm610Hr = E_FAIL;
    constexpr uint32_t kModels[] = { kShaderModel610, 0x69u, 0x68u, 0x67u, 0x66u };
    for (uint32_t m : kModels)
    {
        D3D12_FEATURE_DATA_SHADER_MODEL sm{};
        sm.HighestShaderModel = static_cast<D3D_SHADER_MODEL>(m);
        const HRESULT hr = dev->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm));
        if (m == kShaderModel610)
            sm610Hr = hr;
        if (SUCCEEDED(hr))
        {
            highestSm = static_cast<uint32_t>(sm.HighestShaderModel);
            break;
        }
    }

    D3D12_FEATURE_DATA_D3D12_OPTIONS1 opt1{};
    dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &opt1, sizeof(opt1));

    LocalLinearAlgebraSupportData la{};
    const HRESULT laHr = dev->CheckFeatureSupport(static_cast<D3D12_FEATURE>(kFeatureLinearAlgebraSupport), &la, sizeof(la));
    const uint32_t laTier = SUCCEEDED(laHr) ? la.LinearAlgebraTier : 0u;
    const bool laTier1 = laTier >= kLinearAlgebraTier1_0;

    std::printf("GPU: %s (VEN_%04X DEV_%04X)\n", gpuName, ad.VendorId, ad.DeviceId);
    std::printf("Device: %s | HighestSM=0x%02X | SM610_HR=0x%08lX | LinAlgTier=0x%X%s (HR=0x%08lX) | Wave=%u..%u\n",
        usedIndependentFactory ? "IndependentFactory(Agility621)" : "DefaultRuntime",
        highestSm, static_cast<unsigned long>(sm610Hr), laTier, laTier1 ? " (TIER_1_0)" : "", static_cast<unsigned long>(laHr),
        opt1.WaveLaneCountMin, opt1.WaveLaneCountMax);
    LocalLinearAlgebraMatrixOperationSupport mm{};
    mm.OperationType = kLinAlgOpWaveMatrixMultiply;
    mm.WaveMatrixMultiply.WaveSize = 32u;
    mm.WaveMatrixMultiply.MatrixAComponentType = kLinAlgDataTypeSint8;
    mm.WaveMatrixMultiply.MatrixBComponentType = kLinAlgDataTypeSint8;
    mm.WaveMatrixMultiply.AccumulatorComponentType = kLinAlgDataTypeSint32;
    mm.WaveMatrixMultiply.M = mm.WaveMatrixMultiply.K = mm.WaveMatrixMultiply.N = 16u;
    const HRESULT mmHr = dev->CheckFeatureSupport(static_cast<D3D12_FEATURE>(kFeatureLinearAlgebraMatrixOperationSupport), &mm, sizeof(mm));
    const uint32_t mmFlags = SUCCEEDED(mmHr) ? mm.WaveMatrixMultiply.SupportFlags : 0u;
    const bool mmNative = (mmFlags & kLinAlgMulSupported) && !(mmFlags & (kLinAlgMulEmulatedInputs | kLinAlgMulEmulatedOutputs));
    std::printf("LinAlg wave MMA s8*s8->s32 16x16x16 wave32: flags=0x%X (HR=0x%08lX)%s\n",
        mmFlags, static_cast<unsigned long>(mmHr), mmNative ? " -> native" : (mmFlags & kLinAlgMulSupported) ? " -> emulated" : " -> unsupported");

    LocalLinearAlgebraOperationEnumeration en{};
    en.OperationType = kLinAlgOpWaveMatrixMultiply;
    HRESULT enHr = dev->CheckFeatureSupport(static_cast<D3D12_FEATURE>(kFeatureLinearAlgebraOperationEnumeration), &en, sizeof(en));
    if (SUCCEEDED(enHr) && en.NumEntries > 0u && en.NumEntries < 4096u)
    {
        std::vector<LocalWaveMatrixMultiplyEnumEntry> entries(en.NumEntries);
        en.Entries = entries.data();
        enHr = dev->CheckFeatureSupport(static_cast<D3D12_FEATURE>(kFeatureLinearAlgebraOperationEnumeration), &en, sizeof(en));
        if (SUCCEEDED(enHr))
        {
            for (uint32_t e = 0; e < en.NumEntries; ++e)
            {
                const auto& x = entries[e];
                std::printf("  wave MMA entry %u: wave %u..%u A=%u B=%u Acc=%u M=%u K=%u N=%u flags=0x%X\n",
                    e, x.MinWaveSize, x.MaxWaveSize, x.MatrixAComponentType, x.MatrixBComponentType,
                    x.AccumulatorComponentType, x.M, x.K, x.N, x.SupportFlags);
            }
        }
    }
    std::printf("LinAlg wave MMA enumeration: %u entries (HR=0x%08lX)\n", en.NumEntries, static_cast<unsigned long>(enHr));
    if (probeOnly)
        return 0;

    // SM 6.10 (0x6A) LinAlg shaders are only created when the device reports SM 6.10 (or --force-sm610): vkd3d-proton
    // aborts the whole process in dxil-spirv on cs_6_10 DXIL instead of failing CreateComputePipelineState.
    const bool sm610Ok = forceSm610 || highestSm >= 0x6Au;
    if (!sm610Ok)
        std::printf("SM 6.10 shaders skipped: device HighestSM=0x%02X (use --force-sm610 to try them anyway)\n", highestSm);

    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ComPtr<ID3D12CommandQueue> queue;
    if (FAILED(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue))))
        return 1;

    if (!verifyLayer.empty())
        return phase0::RunVerifyLayer(dev.Get(), queue.Get(), verifyLayer, shaderRoot, renderW, renderH, warmupIters, timedIters,
            highestSm, sm610Ok);

    std::printf("Workload: 17 XeFG layers @ %ux%u (warmup=%u, timed=%u)\n\n", renderW, renderH, warmupIters, timedIters);

    // Root signature: b0 (5 root constants) + t0 SRV + t1 SRV + u0 UAV = 10 DWORDs (well below 62-DWORD safe ceiling)
    D3D12_ROOT_PARAMETER params[4]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants = { 0, 0, 5 };
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    params[1].Descriptor = { 0, 0 };
    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    params[2].Descriptor = { 1, 0 };
    params[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    params[3].Descriptor = { 0, 0 };

    D3D12_ROOT_SIGNATURE_DESC rsd{};
    rsd.NumParameters = 4;
    rsd.pParameters = params;
    ComPtr<ID3DBlob> sigBlob, errBlob;
    ComPtr<ID3D12RootSignature> rootSig;
    if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sigBlob, &errBlob)) ||
        FAILED(dev->CreateRootSignature(0, sigBlob->GetBufferPointer(), sigBlob->GetBufferSize(), IID_PPV_ARGS(&rootSig))))
    {
        std::printf("[error] RootSignature creation failed\n");
        return 1;
    }

    // 16 MB activations, 16 MB weights, 16 MB output (all 256-byte aligned, >128B LinAlg requirement)
    constexpr uint64_t kBufBytes = 16ull * 1024ull * 1024ull;
    auto actBuf = CreateDefaultBuffer(dev.Get(), kBufBytes, D3D12_RESOURCE_FLAG_NONE);
    auto wgtBuf = CreateDefaultBuffer(dev.Get(), kBufBytes, D3D12_RESOURCE_FLAG_NONE);
    auto outBuf = CreateDefaultBuffer(dev.Get(), kBufBytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    if (!actBuf || !wgtBuf || !outBuf)
    {
        std::printf("[error] Buffer allocation failed\n");
        return 1;
    }

    std::vector<uint8_t> actHost, wgtHost;
    if (!UploadPatterns(dev.Get(), queue.Get(), actBuf.Get(), wgtBuf.Get(), kBufBytes, actHost, wgtHost))
    {
        std::printf("[error] Uploading input patterns failed\n");
        return 1;
    }

    if (verify)
    {
        std::printf("Verify (GPU vs CPU reference, int8 x int8 -> int32, exact match required):\n");
        uint32_t dot4Ok = 0, linalgOk = 0, dot4Ran = 0, linalgRan = 0;
        for (const auto& L : kLayers)
        {
            const auto vd = VerifyLayer(dev.Get(), queue.Get(), rootSig.Get(), actBuf.Get(), wgtBuf.Get(), outBuf.Get(),
                shaderRoot / "dot4" / (std::string(L.program) + ".dxil"), L, false, actHost, wgtHost);
            const auto vl = sm610Ok
                ? VerifyLayer(dev.Get(), queue.Get(), rootSig.Get(), actBuf.Get(), wgtBuf.Get(), outBuf.Get(),
                      shaderRoot / "linalg" / (std::string(L.program) + ".dxil"), L, true, actHost, wgtHost)
                : VerifyResult{};
            dot4Ran += vd.ran; linalgRan += vl.ran;
            dot4Ok += (vd.ran && vd.mismatches == 0); linalgOk += (vl.ran && vl.mismatches == 0);
            auto st = [](const VerifyResult& v) -> std::string {
                if (!v.ran) return "not run";
                return v.mismatches ? (std::to_string(v.mismatches) + "/" + std::to_string(v.checked) + " MISMATCH")
                                    : (std::string("OK (") + std::to_string(v.checked) + ")");
            };
            std::printf("  %-10s %-16s dot4: %-24s linalg: %s\n", L.program, L.kernel, st(vd).c_str(), st(vl).c_str());
        }
        std::printf("VERIFY SUMMARY: dot4 %u/%u exact, linalg %u/%u exact\n\n", dot4Ok, dot4Ran, linalgOk, linalgRan);
    }

    std::array<LayerTiming, 17> dot4Timings{};
    std::array<LayerTiming, 17> linalgTimings{};

    RunModeBench(dev.Get(), queue.Get(), rootSig.Get(), actBuf.Get(), wgtBuf.Get(), outBuf.Get(),
        renderW, renderH, warmupIters, timedIters, shaderRoot / "dot4", "dot4", dot4Timings);

    if (sm610Ok)
        RunModeBench(dev.Get(), queue.Get(), rootSig.Get(), actBuf.Get(), wgtBuf.Get(), outBuf.Get(),
            renderW, renderH, warmupIters, timedIters, shaderRoot / "linalg", "linalg", linalgTimings);

    std::printf("%-10s %-16s %3s %3s %3s | %9s %9s | %9s %9s | %7s\n",
        "Program", "Kernel", "Fam", "IN", "OUT", "Dot4 avg", "Dot4 p50", "LinAlg av", "LinAlg50", "Speedup");
    std::printf("-----------------------------------------------------------------------------------------------\n");

    double totDot4 = 0.0, totLinAlg = 0.0;
    uint32_t okDot4 = 0, okLinAlg = 0;

    std::ofstream tsv(tsvPath, std::ios::trunc);
    if (tsv)
        tsv << "program\tkernel\tfamily\tin\tout\tdot4_avg_ms\tdot4_p50_ms\tdot4_min_ms\tlinalg_avg_ms\tlinalg_p50_ms\tlinalg_min_ms\tspeedup\n";

    for (size_t i = 0; i < 17; ++i)
    {
        const auto& L = kLayers[i];
        const auto& d = dot4Timings[i];
        const auto& l = linalgTimings[i];
        if (d.ok) { totDot4 += d.avgMs; ++okDot4; }
        if (l.ok) { totLinAlg += l.avgMs; ++okLinAlg; }
        const double sp = (d.ok && l.ok && l.avgMs > 0.0) ? (d.avgMs / l.avgMs) : 0.0;
        std::printf("%-10s %-16s %3u %3u %3u | %8.4fms %8.4fms | %8.4fms %8.4fms | %6.2fx\n",
            L.program, L.kernel, L.family, L.inC, L.outC,
            d.avgMs, d.p50Ms, l.avgMs, l.p50Ms, sp);
        if (tsv)
            tsv << L.program << '\t' << L.kernel << '\t' << L.family << '\t' << L.inC << '\t' << L.outC << '\t'
                << d.avgMs << '\t' << d.p50Ms << '\t' << d.minMs << '\t'
                << l.avgMs << '\t' << l.p50Ms << '\t' << l.minMs << '\t' << sp << '\n';
    }

    const double totSp = (okDot4 == 17 && okLinAlg == 17 && totLinAlg > 0.0) ? (totDot4 / totLinAlg) : 0.0;
    std::printf("-----------------------------------------------------------------------------------------------\n");
    std::printf("TOTAL (dot4=%u/17, linalg=%u/17)     | %8.4fms            | %8.4fms            | %6.2fx\n",
        okDot4, okLinAlg, totDot4, totLinAlg, totSp);
    std::printf("Wrote TSV: %s\n", tsvPath.c_str());
    return 0;
}
