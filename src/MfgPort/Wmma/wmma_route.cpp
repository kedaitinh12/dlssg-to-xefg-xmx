#include "wmma_route.h"
#include "../Dp4aNetworkPort.h"
#include "../WarpTimes.h"
#include "../OpticalD3d12.h"
#include "../WaveMatrix.h"
#include "RecordingTableRegistry.h"
#include "d3d12_native_wmma.h"
#include "MfgUNetChainRuntime.h"
#include "../Aco/AcoCompose.h"
#include "../Aco/AcoVulkanSide.h"
#include "../Aco/AcoUNetLatch.h"
#include "BarrierCount.h"
#include "DispatchGraphDumper.h"
#include "../../Timing/AbPolicy.h"
#include "VariantSelectionPolicy.h"
#include "WmmaLayerMaskPolicy.h"
#include "../../ShutdownAdmission.h"
#include "../../Util.h"
#include "../../WineCompat.h"
#include "../../vulkan/VulkanPolicy.h"
#include "../AdapterIdentity.h"
#include "../Cuda/OverlayNative.h"
#include "../Cuda/cuda_layers.h"
#include "../Sha256.h"
#include "../FallbackFlowScalePolicy.h"
#include "../XeFGFlowUp.h"
#include "../XeFGSplatPadded.h"
#include "../XeFGSplatPaddedInverted.h"
#include "../RuntimePayload.h"
#include "../SplatPaddedPolicy.h"
#include <wrl/client.h>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <fstream>
#include <optional>
#include <iterator>
#include <mutex>
#include <string_view>
#include <vector>

namespace xefg_wmma
{
namespace
{
using Microsoft::WRL::ComPtr;

std::mutex gMutex;
std::atomic<LogFunction> gLog{};
std::atomic<State> gState{State::NotAttempted};
std::atomic<Arch> gArch{Arch::Unknown};
std::atomic<bool> gActive{false};
uint32_t gVendorId{};
uint32_t gDeviceId{};
uint32_t gDxgiVendorId{};
uint32_t gDxgiDeviceId{};
bool gDxgiSpoofed{false};
uint32_t gWaveMmaTier{};
std::string gGpuName;
std::string gProbeSource;
std::string gReason;
std::atomic<bool> gIsRdna3Igpu{false};
std::atomic<bool> gForceRdna3IgpuVkWmma{false};
std::atomic<bool> gPreferD3D12Dot4{false};
std::atomic<bool> gNativeWmmaActive{false};
std::atomic<bool> gNvidiaLinAlgDeferredPending{false};
VulkanPolicy::NvidiaLinAlgDeferredMachine gNvidiaDeferredMachine{};
adapter_identity::ProbeResult gDeferredNvidiaProbe{};
std::filesystem::path gDeferredNvidiaWmmaDir{};
std::string gDeferredNvidiaHow;
std::atomic<uint8_t> gNativeWmmaBackend{0};
std::atomic<uint8_t> gAmdExtLayout{0};
std::atomic<bool> gUseD3D12Dot4{false};
std::atomic<uint8_t> gActiveResClass{static_cast<uint8_t>(xefg_wmma_variant::ResClass::Le1440p)};
std::atomic<bool> gDot4Split{false};
std::atomic<bool> gDot4Wave64{false};
std::atomic<bool> gRdna2Dot4OptIn{false};
std::atomic<uint32_t> gShapeRejectLoggedMask{0};
std::atomic<bool> gRdna2HybridActive{false};
std::atomic<uint32_t> gRdna2HybridW32Mask{0};
std::atomic<uint32_t> gRdna2HybridW64Mask{0};
// v17r58m: Live per-layer WMMA disable mask (env XEFG_WMMA_LAYER_OFF + 500ms-polled dlssg_to_xefg_wmma_layers.txt).
std::atomic<uint32_t> gWmmaLayerOff{0};
std::atomic<uint32_t> gWmmaLayerEnvOff{0};
std::atomic<uint64_t> gMaskedStock{0};
std::atomic<uint64_t> gLayerMaskLastPollTickMs{0};
std::atomic<uint64_t> gLayerMaskLastMtime{0};
std::atomic<bool> gLayerMaskFilePresent{false};
std::atomic<uint64_t> gRsOverrideApplied{0};
std::atomic<uint64_t> gRsOverrideSkippedRouteOff{0};
std::atomic<uint64_t> gDot4TaggedLayers{0};
void Log(const char* stage, const std::string& fields) noexcept;

constexpr bool WmmaMaskProgramsMatchKLayers() noexcept
{
    if (xefg_wmma_mask::kLayerPrograms.size() != std::size(xefg_cuda::kLayers))
        return false;
    for (size_t i = 0; i < std::size(xefg_cuda::kLayers); ++i)
    {
        if (xefg_wmma_mask::kLayerPrograms[i] != std::string_view(xefg_cuda::kLayers[i].info.program))
            return false;
    }
    return true;
}
static_assert(WmmaMaskProgramsMatchKLayers(), "WmmaLayerMaskPolicy kLayerPrograms must match xefg_cuda::kLayers");

void PollWmmaLayerMaskFile(bool force) noexcept
{
    const uint64_t nowMs = static_cast<uint64_t>(GetTickCount64());
    if (!force)
    {
        uint64_t lastMs = gLayerMaskLastPollTickMs.load(std::memory_order_relaxed);
        if (lastMs != 0u && nowMs >= lastMs && (nowMs - lastMs) < 500u)
            return;
        if (!gLayerMaskLastPollTickMs.compare_exchange_strong(lastMs, nowMs, std::memory_order_relaxed))
            return;
    }
    else
    {
        gLayerMaskLastPollTickMs.store(nowMs, std::memory_order_relaxed);
    }

    try
    {
        const auto maskPath = ThisModulePath().parent_path() / L"dlssg_to_xefg_wmma_layers.txt";
        WIN32_FILE_ATTRIBUTE_DATA fad{};
        if (GetFileAttributesExW(maskPath.wstring().c_str(), GetFileExInfoStandard, &fad))
        {
            const uint64_t mtime = (static_cast<uint64_t>(fad.ftLastWriteTime.dwHighDateTime) << 32) |
                                   static_cast<uint64_t>(fad.ftLastWriteTime.dwLowDateTime);
            const bool wasPresent = gLayerMaskFilePresent.load(std::memory_order_acquire);
            const uint64_t prevMtime = gLayerMaskLastMtime.load(std::memory_order_acquire);
            if (force || !wasPresent || mtime != prevMtime)
            {
                std::ifstream f(maskPath, std::ios::binary);
                if (f.is_open())
                {
                    std::string txt((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
                    const auto parsed = xefg_wmma_mask::ParseWmmaLayerOffDetailed(txt);
                    gLayerMaskLastMtime.store(mtime, std::memory_order_release);
                    gLayerMaskFilePresent.store(true, std::memory_order_release);
                    const uint32_t prevMask = gWmmaLayerOff.exchange(parsed.offMask, std::memory_order_acq_rel);
                    if (!wasPresent || prevMask != parsed.offMask || !parsed.unknown.empty())
                    {
                        Log("wmma_layer_mask", xefg_wmma_mask::FormatWmmaLayerOffJson(parsed.offMask, "file", parsed.unknown));
                    }
                }
            }
        }
        else if (gLayerMaskFilePresent.exchange(false, std::memory_order_acq_rel))
        {
            gLayerMaskLastMtime.store(0u, std::memory_order_release);
            const uint32_t envMask = gWmmaLayerEnvOff.load(std::memory_order_acquire);
            const uint32_t prevMask = gWmmaLayerOff.exchange(envMask, std::memory_order_acq_rel);
            if (prevMask != envMask)
            {
                Log("wmma_layer_mask", xefg_wmma_mask::FormatWmmaLayerOffJson(envMask, envMask ? "env" : "default", {}));
            }
        }
    }
    catch (...)
    {
    }
}

constexpr bool HybridLayerProgramsMatchKLayers() noexcept
{
    if (xefg_ab::kHybridLayerPrograms.size() != std::size(xefg_cuda::kLayers))
        return false;
    for (size_t i = 0; i < std::size(xefg_cuda::kLayers); ++i)
    {
        if (xefg_ab::kHybridLayerPrograms[i] != std::string_view(xefg_cuda::kLayers[i].info.program))
            return false;
    }
    return true;
}
static_assert(HybridLayerProgramsMatchKLayers(), "AbPolicy kHybridLayerPrograms must match xefg_cuda::kLayers");
std::atomic<uint32_t> gOverrideLayers{0};
ShutdownAdmission gPsoHookAdmission;
std::atomic<uint64_t> gLaunches{0};
std::atomic<uint64_t> gFallbacks{0};
std::atomic<uint64_t> gBinds{0};
std::atomic<uint64_t> gNativePsoFailures{0};
std::atomic<bool> gNativeDegraded{false};
std::atomic<bool> gContextShapeSupported{true};
std::atomic<uint32_t> gPartialTileLoggedMask{0};

std::array<std::vector<uint8_t>, std::size(xefg_cuda::kLayers)> gOverrideBlobs{};
// v17r56b: secondary dot4 blobs loaded ONLY when dlssg_to_xefg_ab.txt exists alongside native WMMA.
std::array<std::vector<uint8_t>, std::size(xefg_cuda::kLayers)> gAbDot4Blobs{};
std::atomic<bool> gAbDot4BlobsLoaded{false};
std::atomic<bool> gAbDot4PsoFailed{false};
// v17r58k: secondary wave64 blobs loaded on RDNA 2 ONLY when dlssg_to_xefg_ab.txt or XEFG_RDNA2_HYBRID is active.
std::array<std::vector<uint8_t>, std::size(xefg_cuda::kLayers)> gHybridW64Blobs{};
std::atomic<bool> gHybridW64BlobsLoaded{false};
std::atomic<bool> gAbPairActive{false};
std::atomic<uint8_t> gAbPairRoute{2};
std::atomic<bool> gAbPairChain{true};
std::atomic<uint32_t> gAbPairW32Mask{0};
std::atomic<uint32_t> gAbPairW64Mask{0};
std::atomic<void*> gAbPassUser{nullptr};
std::atomic<AbPassBeginFn> gAbBeginPass{nullptr};
std::atomic<AbPassEndFn> gAbEndPass{nullptr};
// Device owns the AMD Shader Intrinsics interface via SetPrivateDataInterface (avoids DLL_PROCESS_DETACH Release).
constexpr GUID kAmdExtIntrinsicsKeepAlive = {0x9d7a3c41, 0x5b12, 0x4f08, {0x8e,0x2a,0x11,0x73,0xc4,0x09,0x6b,0x52}};

// Stock owns its replacement until the provider releases the stock PSO after GPU use.
constexpr GUID kDot4Override = {0x2bed9bc4, 0xa21f, 0x4828, {0x92,0x17,0x96,0xa1,0x72,0xe0,0x10,0xc9}};
constexpr GUID kAbDot4PsoOverride = {0x7c41e903, 0x5b82, 0x4a19, {0x83,0x11,0x4d,0x2a,0x9f,0x0c,0x6e,0x55}};
constexpr GUID kHybridW64PsoOverride = {0x8d52fa14, 0x6c93, 0x4b2a, {0x94,0x22,0x5e,0x3b,0xaf,0x1d,0x7f,0x66}};
// v17r57c: uint16_t index into gPassNameTable attached to every provider compute PSO at creation time.
constexpr GUID kPassNameIndex = {0x4a7b91c3, 0x2e64, 0x4f18, {0x9c,0x15,0x73,0xd2,0x0a,0x8f,0x64,0x2e}};
std::mutex gPassNameMutex;
xefg_ab::PassNameTable gPassNameTable;
constexpr GUID kDot4Layer = {0x19c744a2, 0x1d55, 0x4c82, {0x88,0x10,0xec,0x99,0x65,0x36,0x7d,0x13}};
// Fallback (Dp4aModel) flow-scaling private data on stock PSOs.
constexpr GUID kFallbackFlowKind = {0x6c4a82d1, 0x91e4, 0x4b77, {0xa3,0x58,0x40,0x1f,0x8b,0x2e,0x94,0x0c}};
constexpr GUID kFallbackFlowUpOverride = {0x7e91b3a5, 0x24c8, 0x4d19, {0x86,0x0b,0x52,0xde,0x17,0x63,0xaf,0x41}};
constexpr GUID kSplatPaddedOverride = {0x9b4e2f10, 0x7d3a, 0x4c81, {0xa1,0x5e,0x33,0x82,0xc4,0x09,0x6f,0x27}};
std::atomic<bool> gFallbackFlowUpReady{false};
std::atomic<bool> gFallbackFlowUpFailed{false};
std::atomic<uint32_t> gPaddedSplatReadyMask{0u};
std::atomic<uint32_t> gPaddedSplatFailedMask{0u};
std::mutex gPaddedSplatMutex;
struct PaddedSplatPair
{
    ID3D12Device* device{};
    ComPtr<ID3D12PipelineState> stock;
    ComPtr<ID3D12PipelineState> padded;
    uint32_t kindBit{0u};
};
std::vector<PaddedSplatPair> gPaddedSplats;
std::vector<unsigned char> gPaddedSplatStdDxil;
std::vector<unsigned char> gPaddedSplatInvDxil;
std::set<std::string> gLoggedPsoSplats;

static void RecomputePaddedSplatReadyMaskLocked() noexcept
{
    uint32_t mask = 0u;
    for (const auto& s : gPaddedSplats)
        mask |= s.kindBit;
    gPaddedSplatReadyMask.store(mask, std::memory_order_release);
}

static void DetachAndReleasePaddedSplatPairs(std::vector<PaddedSplatPair>& pairs) noexcept
{
    for (auto& s : pairs)
    {
        if (s.stock)
            s.stock->SetPrivateDataInterface(kSplatPaddedOverride, nullptr);
        s.padded.Reset();
        s.stock.Reset();
    }
    pairs.clear();
}

// Collect pairs whose stock PSO is only held by gPaddedSplats (XeFG destroyed its previous context's PSO).
static void PruneOrphanedPaddedSplatsLocked(std::vector<PaddedSplatPair>& outToRelease) noexcept
{
    for (auto it = gPaddedSplats.begin(); it != gPaddedSplats.end(); )
    {
        bool orphaned = !it->stock;
        if (!orphaned)
        {
            it->stock->AddRef();
            orphaned = (it->stock->Release() == 1u);
        }
        if (orphaned)
        {
            outToRelease.push_back(std::move(*it));
            it = gPaddedSplats.erase(it);
        }
        else
        {
            ++it;
        }
    }
}
std::atomic<bool> gFallbackFlowScaledLogged{false};
std::mutex gShareFlowsMutex;
FallbackFlowScale::ShareFlowsCache gShareFlowsCache{};
std::atomic<bool> gShareFlowsLogged{false};
bool gShareFlowsOff = false;
std::atomic<bool> gShareFlowsUnshareLogged{false};
std::atomic<bool> gFallbackFlowShaderSetLogged{false};
std::atomic<RetireResourceFn> gRetireResourceFn{nullptr};
xefg_unet_chain::Runtime gUNetChain;
xefg_dispatch_dump::Dumper gDispatchDump;
std::atomic_uint32_t gBarriersCounted{0u}; // generated frames whose barriers were counted for the log: the second says what the first did
xefg_aco::Latch gAcoLatch, gAcoComposeLatch{L"aco_compose_crash_latch.txt"}, gAcoVulkanLatch{L"aco_unet_vulkan_crash_latch.txt"};
std::atomic<bool> gAcoWanted{false}, gAcoByHand{false}, gAcoSuspended{false};
std::atomic<bool> gAcoComposeWanted{false}, gAcoComposeByHand{false}, gAcoComposeSuspended{false};

void RetireUNetResource(ComPtr<ID3D12Resource>&& res) noexcept
{
    if (!res)
        return;
    if (const auto fn = gRetireResourceFn.load(std::memory_order_acquire))
    {
        fn(res.Get());
        res.Reset();
        return;
    }
    res.Reset();
}

struct Recording
{
    ID3D12GraphicsCommandList* list{};
    xefgd_handle_t context{};
    int32_t model{};
    xefg_unet_chain::ComputeRootState hostRootState{};
    uint64_t param0TablePtr{};
    uint64_t param1TablePtr{};
    uint32_t param2ConstW{};
    uint32_t param2ConstH{};
    xefg_unet_chain::FrameCapture unetCap{};
    ID3D12PipelineState* currentPso{};
    ComPtr<ID3D12PipelineState> stock;
    ComPtr<ID3D12PipelineState> replacement;
    ComPtr<ID3D12PipelineState> dot4Replacement;
    ComPtr<ID3D12PipelineState> w64Replacement;
    uint8_t layer{};
    bool dispatched{};
    bool sawDispatch{};
    bool rejectedShape{};
    bool missingTarget{};
    // v17r56b: pair-latched A/B route & pass-timing callbacks (captured at ExecuteDot4 entry)
    bool abOverrideActive{false};
    uint8_t abRoute{2};
    bool abChainEnabled{true};
    uint32_t abW32Mask{0};
    uint32_t abW64Mask{0};
    void* abPassUser{nullptr};
    AbPassBeginFn abBeginPass{nullptr};
    AbPassEndFn abEndPass{nullptr};
    const char* passName{nullptr};
    // Flow-scaling state (active when flowTime > 0.0f on either Dp4aModel or Model 16).
    float flowTime{0.0f};
    bool flowScaleOnly{false};
    uint32_t retimed{0};
    FallbackFlowScale::ShaderKind flowKind{FallbackFlowScale::ShaderKind::None};
    ComPtr<ID3D12PipelineState> flowStock;
    ComPtr<ID3D12PipelineState> flowUpReplacement;
    bool padSplat{false};
    bool dp4aDotPort{false};
    bool warpTimes{false}; // the rewritten warp and XeFG's take turns, or XeFG's stays
    bool opticalD3d12{false};
    ComPtr<ID3D12PipelineState> splatPaddedReplacement;
    std::array<FallbackFlowScale::RootConstantsSlot, FallbackFlowScale::kMaxTrackedRootSlots> rootConstants{};
    uint32_t rootConstantsCount{0};
    bool flowScaled{false};
    struct SkippedFlowDispatch
    {
        xefg_unet_chain::ComputeRootState rootState{};
        ID3D12PipelineState* pso{nullptr};
        UINT x{0};
        UINT y{0};
        UINT z{0};
    };
    FallbackFlowScale::ShareDispatchState shareState{};
    bool perBatchShare{false};
    FallbackFlowScale::VulkanShareBatchState batchShare{};
    std::vector<SkippedFlowDispatch> skippedFlowDispatches{};
    bool countBarriers{false};
    xefg_barriers::Count barriers;
    bool collectBarriers{false};
    uint32_t inHook{0}; // code of the mod's is recording, whose barriers stay where they are
    uint32_t barrierCalls{0}, barrierCallsMade{0};
    xefg_barriers::Held held;
    void (STDMETHODCALLTYPE* heldCall)(ID3D12GraphicsCommandList*, UINT, const D3D12_RESOURCE_BARRIER*){};

    void ClearRootConstants()
    {
        rootConstantsCount = 0;
        hostRootState.ClearAll();
        param0TablePtr = 0;
        param1TablePtr = 0;
        param2ConstW = 0;
        param2ConstH = 0;
        unetCap.Reset();
    }

    void Bind(ID3D12PipelineState* pso)
    {
        currentPso = pso;
        stock.Reset();
        replacement.Reset();
        dot4Replacement.Reset();
        w64Replacement.Reset();
        layer = 0;
        flowKind = FallbackFlowScale::ShaderKind::None;
        flowStock.Reset();
        flowUpReplacement.Reset();
        splatPaddedReplacement.Reset();
        passName = nullptr;
        if (!pso)
            return;

        if (padSplat)
        {
            if (ID3D12PipelineState* ov = PaddedSplatReplacementFor(pso))
                splatPaddedReplacement = ov;
        }

        // v17r57c: resolve pre-interned static pass name for every PSO when passes=1 (zero alloc).
        if (abBeginPass)
        {
            uint16_t nameIdx = xefg_ab::PassNameTable::kInvalidIndex;
            UINT nameSz = sizeof(nameIdx);
            if (SUCCEEDED(pso->GetPrivateData(kPassNameIndex, &nameSz, &nameIdx)) && nameSz == sizeof(nameIdx))
                passName = gPassNameTable.NameAt(nameIdx);
        }

        if (flowTime > 0.0f)
        {
            uint8_t kindByte = 0;
            UINT kSize = sizeof(kindByte);
            if (SUCCEEDED(pso->GetPrivateData(kFallbackFlowKind, &kSize, &kindByte)) && kSize == sizeof(kindByte))
            {
                flowKind = static_cast<FallbackFlowScale::ShaderKind>(kindByte);
                if (flowKind == FallbackFlowScale::ShaderKind::FlowUp)
                {
                    UINT ovSize = sizeof(ID3D12PipelineState*);
                    if (SUCCEEDED(pso->GetPrivateData(kFallbackFlowUpOverride, &ovSize, flowUpReplacement.GetAddressOf())) && flowUpReplacement)
                        flowStock = pso;
                }
                // Dp4aModel (flowScaleOnly) has no layer overrides. On Model 16 a classified flow shader still
                // looks up its WMMA/dot4 override below, so retiming never silently drops a layer to stock.
                if (flowScaleOnly)
                    return;
            }
            else if (flowScaleOnly)
                return;
        }
        // A flow-scale-only recording (also opened for padSplat alone, flowTime == 0) never resolves layer
        // overrides: the route chose not to run dot4/WMMA replacements here (e.g. RDNA2 stock default).
        if (flowScaleOnly)
            return;

        UINT size = sizeof(ID3D12PipelineState*);
        if (FAILED(pso->GetPrivateData(kDot4Override, &size, replacement.GetAddressOf())) || !replacement)
            return;
        size = sizeof(layer);
        if (FAILED(replacement->GetPrivateData(kDot4Layer, &size, &layer)) ||
            layer == 0 || layer > std::size(xefg_cuda::kLayers))
        {
            layer = 0;
            replacement.Reset();
            return;
        }
        stock = pso;
        UINT dot4Sz = sizeof(ID3D12PipelineState*);
        (void)pso->GetPrivateData(kAbDot4PsoOverride, &dot4Sz, dot4Replacement.GetAddressOf());
        UINT w64Sz = sizeof(ID3D12PipelineState*);
        (void)pso->GetPrivateData(kHybridW64PsoOverride, &w64Sz, w64Replacement.GetAddressOf());
        gBinds.fetch_add(1, std::memory_order_relaxed);
    }
};
thread_local Recording* gRecording{};

using ResetFn = HRESULT(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12CommandAllocator*, ID3D12PipelineState*);
using BindFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12PipelineState*);
using DispatchFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, UINT, UINT);
using BundleFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12GraphicsCommandList*);
using SetConstantFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, UINT, UINT);
using SetConstantsFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, UINT, const void*, UINT);
using SetRootSigFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12RootSignature*);
using SetRootTableFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_DESCRIPTOR_HANDLE);
using SetRootViewFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_VIRTUAL_ADDRESS);
using ResourceBarrierFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, const D3D12_RESOURCE_BARRIER*);
using SetDescriptorHeapsFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, ID3D12DescriptorHeap* const*);
using ClearUavUintFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE, ID3D12Resource*, const UINT[4], UINT, const D3D12_RECT*);
static void STDMETHODCALLTYPE CallCopyBufferRegion(
    ID3D12GraphicsCommandList* list, ID3D12Resource* dst, UINT64 dstOff,
    ID3D12Resource* src, UINT64 srcOff, UINT64 numBytes)
{
    list->CopyBufferRegion(dst, dstOff, src, srcOff, numBytes);
}

static void STDMETHODCALLTYPE CallCopyTextureRegion(
    ID3D12GraphicsCommandList* list, const D3D12_TEXTURE_COPY_LOCATION* dst, UINT x, UINT y, UINT z,
    const D3D12_TEXTURE_COPY_LOCATION* src, const D3D12_BOX* box)
{
    list->CopyTextureRegion(dst, x, y, z, src, box);
}

static void STDMETHODCALLTYPE CallExecuteIndirect(
    ID3D12GraphicsCommandList* list,
    ID3D12CommandSignature* pCommandSignature,
    UINT maxCommandCount,
    ID3D12Resource* pArgumentBuffer,
    UINT64 argumentBufferOffset,
    ID3D12Resource* pCountBuffer,
    UINT64 countBufferOffset) noexcept
{
    list->ExecuteIndirect(pCommandSignature, maxCommandCount, pArgumentBuffer,
                          argumentBufferOffset, pCountBuffer, countBufferOffset);
}

struct ListVtableOrig
{
    ResetFn reset{};
    BindFn clear{};
    DispatchFn dispatch{};
    BindFn bind{};
    BundleFn bundle{};
    SetRootSigFn setRootSig{};
    SetRootTableFn setRootTable{};
    SetConstantFn setConstant{};
    SetConstantsFn setConstants{};
    SetRootViewFn setRootCbv{};
    SetRootViewFn setRootSrv{};
    SetRootViewFn setRootUav{};
    ResourceBarrierFn resourceBarrier{};
    SetDescriptorHeapsFn setDescriptorHeaps{};
    ClearUavUintFn clearUavUint{};
    std::array<void*, 32> work{}; // kWorkSlots
};

inline void ReplayComputeRootState(ID3D12GraphicsCommandList* list, const ListVtableOrig& orig,
                                   const xefg_unet_chain::ComputeRootState& state) noexcept
{
    if (!state.rootSig || !orig.setRootSig)
        return;
    orig.setRootSig(list, state.rootSig);
    for (UINT pIdx = 0; pIdx < xefg_unet_chain::ComputeRootState::kMaxParams; ++pIdx)
    {
        const auto& p = state.params[pIdx];
        switch (p.kind)
        {
        case xefg_unet_chain::ComputeRootState::Kind::Table:
            if (orig.setRootTable)
                orig.setRootTable(list, pIdx, p.table);
            break;
        case xefg_unet_chain::ComputeRootState::Kind::Constants:
            if (orig.setConstants && p.validMask != 0ull)
            {
                UINT pos = 0;
                while (pos < xefg_unet_chain::ComputeRootState::kMaxConstWords)
                {
                    while (pos < xefg_unet_chain::ComputeRootState::kMaxConstWords && ((p.validMask & (1ull << pos)) == 0ull))
                        ++pos;
                    if (pos >= xefg_unet_chain::ComputeRootState::kMaxConstWords)
                        break;
                    const UINT start = pos;
                    while (pos < xefg_unet_chain::ComputeRootState::kMaxConstWords && ((p.validMask & (1ull << pos)) != 0ull))
                        ++pos;
                    orig.setConstants(list, pIdx, pos - start, &p.words[start], start);
                }
            }
            break;
        case xefg_unet_chain::ComputeRootState::Kind::Cbv:
            if (orig.setRootCbv)
                orig.setRootCbv(list, pIdx, p.gpuVa);
            break;
        case xefg_unet_chain::ComputeRootState::Kind::Srv:
            if (orig.setRootSrv)
                orig.setRootSrv(list, pIdx, p.gpuVa);
            break;
        case xefg_unet_chain::ComputeRootState::Kind::Uav:
            if (orig.setRootUav)
                orig.setRootUav(list, pIdx, p.gpuVa);
            break;
        case xefg_unet_chain::ComputeRootState::Kind::Empty:
        default:
            break;
        }
    }
}

bool IsEnvOff(const wchar_t* name) noexcept
{
    wchar_t env[16]{};
    const DWORD len = GetEnvironmentVariableW(name, env, 16);
    return len > 0 && len < 16 &&
        (env[0] == L'0' || _wcsicmp(env, L"off") == 0 || _wcsicmp(env, L"false") == 0 || _wcsicmp(env, L"no") == 0);
}

VulkanPolicy::NvidiaLinAlgProfileOverride ReadNvidiaLinAlgProfileOverride() noexcept
{
    wchar_t env[32]{};
    const DWORD len = GetEnvironmentVariableW(L"XEFG_NVIDIA_LINALG_PROFILE", env, 32);
    if (len == 0 || len >= 32)
        return VulkanPolicy::NvidiaLinAlgProfileOverride::Auto;
    if (_wcsicmp(env, L"rtx30") == 0 || _wcsicmp(env, L"30") == 0)
        return VulkanPolicy::NvidiaLinAlgProfileOverride::ForceRtx30;
    if (_wcsicmp(env, L"rtx50") == 0 || _wcsicmp(env, L"50") == 0)
        return VulkanPolicy::NvidiaLinAlgProfileOverride::ForceRtx50;
    return VulkanPolicy::NvidiaLinAlgProfileOverride::Auto;
}

bool IsEnvOn(const wchar_t* name) noexcept
{
    wchar_t env[16]{};
    const DWORD len = GetEnvironmentVariableW(name, env, 16);
    return len > 0 && len < 16 &&
        (env[0] == L'1' || _wcsicmp(env, L"on") == 0 || _wcsicmp(env, L"true") == 0 || _wcsicmp(env, L"yes") == 0);
}

// XEFG_ACO_UNET over OptiScaler.ini [XeFG] AcoUNet, and XEFG_ACO_COMPOSE over AcoCompose: 0 or 1, and 2 uses the kernels once they are compared, whatever the
// clock says. -1: not set
int AcoEnv(const wchar_t* name) noexcept
{
    wchar_t v[8]{};
    const DWORD n = GetEnvironmentVariableW(name, v, static_cast<DWORD>(std::size(v)));
    return n == 1u && v[0] >= L'0' && v[0] <= L'2' ? v[0] - L'0' : -1;
}

void TellAco() noexcept
{
    static const int env = AcoEnv(L"XEFG_ACO_UNET");
    const bool on = env >= 0 ? env != 0 : gAcoWanted.load(std::memory_order_acquire);
    const auto mode = !on || gAcoSuspended.load(std::memory_order_acquire) ? xefg_aco::Mode::Off : env == 2 ? xefg_aco::Mode::Keep : xefg_aco::Mode::Trial;
    gUNetChain.WantAco(mode);
    xefg_aco::TheVulkan().wanted.store(mode, std::memory_order_release);
}

bool BeginAco() noexcept
{
    return gAcoLatch.Begin(IsEnvOn(L"XEFG_ACO_UNET_FORCE") || gAcoByHand.exchange(false, std::memory_order_acq_rel));
}

// Without the root signature: what has crashed once is tried again in the other way (AcoUNetD3d12.h, Way). XEFG_ACO_ROOT=0 is without, 1 with it, whatever happened
bool AcoAlone(xefg_aco::Latch& latch) noexcept
{
    static const int env = AcoEnv(L"XEFG_ACO_ROOT");
    return env >= 0 ? env == 0 : latch.Retries();
}

void EndAco() noexcept
{
    gAcoLatch.End();
}

void TellAcoCompose() noexcept
{
    static const int env = AcoEnv(L"XEFG_ACO_COMPOSE");
    const bool on = env >= 0 ? env != 0 : gAcoComposeWanted.load(std::memory_order_acquire);
    xefg_aco::TheCompose().Want(!on || gAcoComposeSuspended.load(std::memory_order_acquire) ? xefg_aco::Mode::Off : env == 2 ? xefg_aco::Mode::Keep : xefg_aco::Mode::Trial);
}

bool BeginAcoCompose() noexcept
{
    return gAcoComposeLatch.Begin(IsEnvOn(L"XEFG_ACO_COMPOSE_FORCE") || gAcoComposeByHand.exchange(false, std::memory_order_acq_rel));
}

void EndAcoCompose() noexcept
{
    gAcoComposeLatch.End();
}

void InstallAcoCompose(const LUID& luid, uint32_t deviceId) noexcept
{
    gAcoComposeLatch.For(luid, deviceId);
    xefg_aco::Compose::Hooks hooks{};
    hooks.begin = &BeginAcoCompose;
    hooks.alone = []() noexcept { return AcoAlone(gAcoComposeLatch); };
    hooks.settled = &EndAcoCompose;
    hooks.retire = &RetireUNetResource;
    hooks.log = &Log;
    xefg_aco::TheCompose().Install(hooks);
    wchar_t test[8]{};
    const DWORD n = GetEnvironmentVariableW(L"XEFG_ACO_COMPOSE_TEST", test, static_cast<DWORD>(std::size(test)));
    xefg_aco::TheCompose().TestLate(n == 4u && _wcsicmp(test, L"late") == 0);
}

std::vector<uint8_t> LoadDxbcFile(const std::filesystem::path& path) noexcept
{
    try
    {
        std::error_code ec;
        const auto sz = std::filesystem::file_size(path, ec);
        if (ec || sz < 32 || sz > 4 * 1024 * 1024)
            return {};
        std::ifstream in(path, std::ios::binary);
        if (!in)
            return {};
        std::vector<uint8_t> bytes(static_cast<size_t>(sz));
        if (!in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(sz)))
            return {};
        if (std::memcmp(bytes.data(), "DXBC", 4) != 0)
            return {};
        return bytes;
    }
    catch (...)
    {
        return {};
    }
}

bool MatchesKnownLayerSize(size_t byteSize) noexcept
{
    for (const auto& l : xefg_cuda::kLayers)
    {
        if (l.bytes == byteSize || (l.ownBytes && l.ownBytes == byteSize))
            return true;
    }
    return false;
}

std::mutex gInstallMutex;
using ListRegistry = RecordingTableRegistry<ListVtableOrig, 8, kMaxCommandListVtableSlots>;
ListRegistry gLists;

// The list's own functions for AcoCompose.h
xefg_aco::ListCalls AcoCalls(const ListVtableOrig& orig) noexcept
{
    xefg_aco::ListCalls c{};
    c.setRootSig = orig.setRootSig;
    c.setPso = orig.bind;
    c.setRootTable = orig.setRootTable;
    c.setRootConsts = orig.setConstants;
    c.resourceBarrier = orig.resourceBarrier;
    c.dispatch = orig.dispatch;
    c.copyTextureRegion = &CallCopyTextureRegion;
    return c;
}

// After commands of this mod's own: XeFG's root signature, its arguments and its shader are set again
void SetXefgStateAgain(ID3D12GraphicsCommandList* list, const ListVtableOrig& orig, const Recording& recording) noexcept
{
    ReplayComputeRootState(list, orig, recording.hostRootState);
    if (auto* const pso = recording.splatPaddedReplacement ? recording.splatPaddedReplacement.Get() : recording.currentPso; pso && orig.bind)
        orig.bind(list, pso);
}

// The U-Net's last step was left to a composition, and something else comes next: it's recorded now
void RecordLastStepLate(ID3D12GraphicsCommandList* list, const ListVtableOrig& orig, const Recording& recording, const char* why) noexcept
{
    if (!xefg_aco::TheCompose().LeftOut(list))
        return;
    xefg_aco::TheCompose().Late(list, AcoCalls(orig), why);
    SetXefgStateAgain(list, orig, recording);
}

// TickBeforeExecute and the chain callbacks record synchronously. Latch their
// forwarders once per Execute, including across nested calls on the same thread.
thread_local const ListVtableOrig* gChainOriginal{};
struct ChainRecordingScope
{
    const ListVtableOrig* previous = gChainOriginal;
    explicit ChainRecordingScope(const ListVtableOrig* original) noexcept { gChainOriginal = original; }
    ~ChainRecordingScope() { gChainOriginal = previous; }
};

template<auto Method, class... Args>
void STDMETHODCALLTYPE ForwardChain(ID3D12GraphicsCommandList* list, Args... args)
{
    (gChainOriginal->*Method)(list, args...);
}

// The warp by the rewritten program, by XeFG's or by the one with constant weights, whichever's turn it is
bool WarpInTurn(ID3D12GraphicsCommandList* list, const ListVtableOrig& orig, const Recording& recording, UINT x, UINT y, UINT z) noexcept
{
    using Kind = xefg_unet_chain::ComputeRootState::Kind;
    using xefg_warp_times::Root;
    const auto& is = recording.hostRootState;
    Root root;
    root.Signature(is.rootSig);
    for (UINT i = 0u; i < Root::kTables; ++i)
        if (is.params[i].kind == Kind::Table)
            root.Table(i, is.params[i].table);
    if (const auto& p = is.params[Root::kConstants]; p.kind == Kind::Constants)
    {
        static_assert(xefg_unet_chain::ComputeRootState::kMaxConstWords == Root::kMost);
        root.words = p.words;
        root.wordsSet = p.validMask;
    }
    return xefg_warp_times::Dispatch(list, { orig.bind, orig.dispatch, orig.setRootSig, orig.setRootTable, orig.setConstants }, recording.currentPso, root,
        x, y, z, !recording.abBeginPass, "d3d12");
}

xefg_barriers::Change ChangeOf(const D3D12_RESOURCE_BARRIER& b) noexcept
{
    xefg_barriers::Change c;
    c.plain = b.Type != D3D12_RESOURCE_BARRIER_TYPE_ALIASING && b.Flags == D3D12_RESOURCE_BARRIER_FLAG_NONE;
    if (b.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION)
    {
        c.resource = b.Transition.pResource;
        c.part = b.Transition.Subresource;
        c.before = static_cast<uint32_t>(b.Transition.StateBefore);
        c.after = static_cast<uint32_t>(b.Transition.StateAfter);
    }
    else if (b.Type == D3D12_RESOURCE_BARRIER_TYPE_UAV)
        c.access = b.UAV.pResource;
    return c;
}

// What waits goes now, in one call
void FlushBarriers(ID3D12GraphicsCommandList* list) noexcept
{
    Recording* const r = gRecording;
    if (!r || r->list != list || r->held.Empty())
        return;
    std::array<D3D12_RESOURCE_BARRIER, xefg_barriers::Held::kMost> out{};
    for (size_t i = 0; i < r->held.Size(); ++i)
    {
        const xefg_barriers::Change& c = r->held.At(i);
        if (c.resource)
        {
            out[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            out[i].Transition.pResource = static_cast<ID3D12Resource*>(const_cast<void*>(c.resource));
            out[i].Transition.Subresource = c.part;
            out[i].Transition.StateBefore = static_cast<D3D12_RESOURCE_STATES>(c.before);
            out[i].Transition.StateAfter = static_cast<D3D12_RESOURCE_STATES>(c.after);
        }
        else
        {
            out[i].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
            out[i].UAV.pResource = static_cast<ID3D12Resource*>(const_cast<void*>(c.access));
        }
    }
    const UINT count = static_cast<UINT>(r->held.Size());
    r->held.Clear();
    ++r->barrierCallsMade;
    r->heldCall(list, count, out.data());
}

// Before whatever else XeFG records: it is work, or the mod's own code follows
struct HookScope
{
    explicit HookScope(ID3D12GraphicsCommandList* list) noexcept : recording(gRecording && gRecording->list == list ? gRecording : nullptr)
    {
        FlushBarriers(list);
        if (recording)
            ++recording->inHook;
    }
    ~HookScope()
    {
        if (recording)
            --recording->inHook;
    }
    HookScope(const HookScope&) = delete;
    HookScope& operator=(const HookScope&) = delete;
    Recording* recording;
};

// The other functions of a command list that do something, or end it. Nothing else of theirs is looked at, so these are as the calling convention of x64 passes them: pointers, and
// descriptor handles as the 64 bits that they are. The numbers are the places in the table, up to ID3D12GraphicsCommandList7
constexpr std::array<size_t, 32> kWorkSlots = {
    9, 12, 13, 15, 16, 17, 18, 19, 47, 48, 50, 51, 52, 53, 54, 55, 59, 60, 61, 64, 66, 68, 69, 70, 71, 72, 73, 74, 76, 79, 80, 0 };

template<size_t I, size_t K, class R, class... A>
R STDMETHODCALLTYPE WorkThunk(ID3D12GraphicsCommandList* list, A... with)
{
    if (gRecording && gRecording->list == list)
    {
        FlushBarriers(list);
        if (!gRecording->inHook)
            gRecording->barriers.Work();
    }
    return reinterpret_cast<R(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, A...)>(gLists.entries[I].original.work[K])(list, with...);
}

template<size_t I>
std::array<void*, 32> WorkThunks() noexcept
{
    using P = const void*;
    using Q = UINT64;
    const auto of = []<size_t K, class R, class... A>() { return reinterpret_cast<void*>(&WorkThunk<I, K, R, A...>); };
    return {
        of.template operator()<0, HRESULT>(),                                    // Close
        of.template operator()<1, void, UINT, UINT, UINT, UINT>(),               // DrawInstanced
        of.template operator()<2, void, UINT, UINT, UINT, INT, UINT>(),          // DrawIndexedInstanced
        of.template operator()<3, void, P, Q, P, Q, Q>(),                        // CopyBufferRegion
        of.template operator()<4, void, P, UINT, UINT, UINT, P, P>(),            // CopyTextureRegion
        of.template operator()<5, void, P, P>(),                                 // CopyResource
        of.template operator()<6, void, P, P, P, P, Q, UINT>(),                  // CopyTiles
        of.template operator()<7, void, P, UINT, P, UINT, UINT>(),               // ResolveSubresource
        of.template operator()<8, void, Q, UINT, FLOAT, UINT8, UINT, P>(),       // ClearDepthStencilView
        of.template operator()<9, void, Q, P, UINT, P>(),                        // ClearRenderTargetView
        of.template operator()<10, void, Q, Q, P, P, UINT, P>(),                 // ClearUnorderedAccessViewFloat
        of.template operator()<11, void, P, P>(),                                // DiscardResource
        of.template operator()<12, void, P, UINT, UINT>(),                       // BeginQuery
        of.template operator()<13, void, P, UINT, UINT>(),                       // EndQuery
        of.template operator()<14, void, P, UINT, UINT, UINT, P, Q>(),           // ResolveQueryData
        of.template operator()<15, void, P, Q, UINT>(),                          // SetPredication
        of.template operator()<16, void, P, UINT, P, Q, P, Q>(),                 // ExecuteIndirect
        of.template operator()<17, void, P, Q, P, Q, UINT, P, P>(),              // AtomicCopyBufferUINT
        of.template operator()<18, void, P, Q, P, Q, UINT, P, P>(),              // AtomicCopyBufferUINT64
        of.template operator()<19, void, P, UINT, UINT, UINT, P, UINT, P, UINT, UINT>(), // ResolveSubresourceRegion
        of.template operator()<20, void, UINT, P, P>(),                          // WriteBufferImmediate
        of.template operator()<21, void, UINT, P, P, UINT>(),                    // BeginRenderPass
        of.template operator()<22, void>(),                                      // EndRenderPass
        of.template operator()<23, void, P, P, Q>(),                             // InitializeMetaCommand
        of.template operator()<24, void, P, P, Q>(),                             // ExecuteMetaCommand
        of.template operator()<25, void, P, UINT, P>(),                          // BuildRaytracingAccelerationStructure
        of.template operator()<26, void, P, UINT, P>(),                          // EmitRaytracingAccelerationStructurePostbuildInfo
        of.template operator()<27, void, Q, Q, UINT>(),                          // CopyRaytracingAccelerationStructure
        of.template operator()<28, void, P>(),                                   // DispatchRays
        of.template operator()<29, void, UINT, UINT, UINT>(),                    // DispatchMesh
        of.template operator()<30, void, UINT, P>(),                             // Barrier
        nullptr };
}

// Whether XeFG's barriers wait for what it records next, and all go before it in one call. Only those between what shaders read and write
bool HoldBarriers(ID3D12GraphicsCommandList* list, ResourceBarrierFn call, UINT numBarriers, const D3D12_RESOURCE_BARRIER* barriers) noexcept
{
    Recording& r = *gRecording;
    r.barrierCalls += !r.inHook;
    bool may = r.collectBarriers && !r.inHook && barriers && numBarriers && !xefg_aco::TheCompose().LeftOut(list);
    for (UINT i = 0; may && i < numBarriers; ++i)
        may = xefg_barriers::ShaderOnly(ChangeOf(barriers[i]));
    if (!may)
    {
        FlushBarriers(list);
        r.barrierCallsMade += !r.inHook;
        return false;
    }
    r.heldCall = call;
    for (UINT i = 0; i < numBarriers; ++i)
    {
        const xefg_barriers::Change c = ChangeOf(barriers[i]);
        if (!r.held.Fits(c))
            FlushBarriers(list);
        r.held.Add(c);
    }
    return true;
}

template<size_t I>
HRESULT STDMETHODCALLTYPE HookReset(ID3D12GraphicsCommandList* list, ID3D12CommandAllocator* allocator, ID3D12PipelineState* pso)
{
    const HookScope scope(list);
    if (gRecording && gRecording->list == list)
    {
        gRecording->Bind(nullptr);
        gRecording->ClearRootConstants();
        if (gRecording->dp4aDotPort)
            xefg_dp4a_port::OnResetOrClear();
        if (gRecording->opticalD3d12)
            xefg_optical_d3d12::OnResetOrClearOrBundle(list);
    }
    return gLists.entries[I].original.reset(list, allocator, pso);
}

template<size_t I>
void STDMETHODCALLTYPE HookClear(ID3D12GraphicsCommandList* list, ID3D12PipelineState* pso)
{
    const HookScope scope(list);
    if (gRecording && gRecording->list == list)
    {
        gRecording->Bind(nullptr);
        gRecording->ClearRootConstants();
        if (gRecording->dp4aDotPort)
            xefg_dp4a_port::OnResetOrClear();
        if (gRecording->opticalD3d12)
            xefg_optical_d3d12::OnResetOrClearOrBundle(list);
    }
    gLists.entries[I].original.clear(list, pso);
}

template<size_t I>
void STDMETHODCALLTYPE HookBundle(ID3D12GraphicsCommandList* list, ID3D12GraphicsCommandList* bundle)
{
    const HookScope scope(list);
    if (gRecording && gRecording->list == list)
    {
        gRecording->Bind(nullptr);
        gRecording->ClearRootConstants();
        if (gRecording->dp4aDotPort)
            xefg_dp4a_port::OnResetOrClear();
        if (gRecording->opticalD3d12)
            xefg_optical_d3d12::OnResetOrClearOrBundle(list);
    }
    gLists.entries[I].original.bundle(list, bundle);
}

template<size_t I>
void STDMETHODCALLTYPE HookBind(ID3D12GraphicsCommandList* list, ID3D12PipelineState* pso)
{
    ID3D12PipelineState* bindPso = pso;
    if (gRecording && gRecording->list == list)
    {
        gRecording->Bind(pso);
        if (gRecording->dp4aDotPort)
            xefg_dp4a_port::OnSetPipelineState(pso);
        if (gRecording->splatPaddedReplacement)
            bindPso = gRecording->splatPaddedReplacement.Get();
    }
    gLists.entries[I].original.bind(list, bindPso);
}

template<size_t I>
void STDMETHODCALLTYPE HookSetComputeRootSignature(ID3D12GraphicsCommandList* list, ID3D12RootSignature* rootSig)
{
    if (gRecording && gRecording->list == list)
    {
        gRecording->hostRootState.OnSetRootSignature(rootSig);
        if (gRecording->dp4aDotPort)
            xefg_dp4a_port::OnSetRootSignature(rootSig);
        gRecording->param0TablePtr = 0;
        gRecording->param1TablePtr = 0;
        gRecording->param2ConstW = 0;
        gRecording->param2ConstH = 0;
    }
    gLists.entries[I].original.setRootSig(list, rootSig);
}

template<size_t I>
void STDMETHODCALLTYPE HookSetComputeRootDescriptorTable(ID3D12GraphicsCommandList* list, UINT rootParamIndex,
                                                         D3D12_GPU_DESCRIPTOR_HANDLE baseDescriptor)
{
    FlushBarriers(list); // What its descriptors show has to be in its state by now, not only at the kernel: they are static where a root signature doesn't say otherwise
    if (gRecording && gRecording->list == list)
    {
        gRecording->hostRootState.OnSetTable(rootParamIndex, baseDescriptor);
        if (gRecording->dp4aDotPort)
            xefg_dp4a_port::OnSetTable(rootParamIndex, baseDescriptor);
        if (rootParamIndex == 0u)
            gRecording->param0TablePtr = baseDescriptor.ptr;
        else if (rootParamIndex == 1u)
            gRecording->param1TablePtr = baseDescriptor.ptr;
    }
    gLists.entries[I].original.setRootTable(list, rootParamIndex, baseDescriptor);
}

template<size_t I>
void STDMETHODCALLTYPE HookSetComputeRoot32BitConstant(ID3D12GraphicsCommandList* list, UINT rootParamIndex,
                                                       UINT srcData, UINT destOffsetIn32BitValues)
{
    if (gRecording && gRecording->list == list)
    {
        gRecording->hostRootState.OnSetConstant(rootParamIndex, srcData, destOffsetIn32BitValues);
        if (gRecording->dp4aDotPort)
            xefg_dp4a_port::OnSetConstant(rootParamIndex, srcData, destOffsetIn32BitValues);
        if (rootParamIndex == 2u)
        {
            if (destOffsetIn32BitValues == 0u)
                gRecording->param2ConstW = srcData;
            else if (destOffsetIn32BitValues == 1u)
                gRecording->param2ConstH = srcData;
        }
    }
    gLists.entries[I].original.setConstant(list, rootParamIndex, srcData, destOffsetIn32BitValues);
}

template<size_t I>
void STDMETHODCALLTYPE HookSetComputeRoot32BitConstants(ID3D12GraphicsCommandList* list, UINT rootParamIndex,
                                                        UINT num32BitValues, const void* pSrcData,
                                                        UINT destOffsetIn32BitValues)
{
    if (gRecording && gRecording->list == list)
    {
        gRecording->hostRootState.OnSetConstants(rootParamIndex, num32BitValues, pSrcData, destOffsetIn32BitValues);
        if (gRecording->dp4aDotPort)
            xefg_dp4a_port::OnSetConstants(rootParamIndex, num32BitValues, pSrcData, destOffsetIn32BitValues);
        if (gRecording->flowTime > 0.0f)
        {
            FallbackFlowScale::RecordRootConstants(gRecording->rootConstants, gRecording->rootConstantsCount,
                                                   rootParamIndex, num32BitValues, pSrcData, destOffsetIn32BitValues);
        }
        if (!gRecording->flowScaleOnly && rootParamIndex == 2u && pSrcData && num32BitValues > 0u)
        {
            const auto* words = static_cast<const uint32_t*>(pSrcData);
            for (UINT i = 0; i < num32BitValues; ++i)
            {
                const UINT idx = destOffsetIn32BitValues + i;
                if (idx == 0u)
                    gRecording->param2ConstW = words[i];
                else if (idx == 1u)
                    gRecording->param2ConstH = words[i];
            }
        }
    }
    gLists.entries[I].original.setConstants(list, rootParamIndex, num32BitValues, pSrcData, destOffsetIn32BitValues);
}

template<size_t I>
void STDMETHODCALLTYPE HookSetComputeRootConstantBufferView(ID3D12GraphicsCommandList* list, UINT rootParamIndex,
                                                            D3D12_GPU_VIRTUAL_ADDRESS bufferLocation)
{
    if (gRecording && gRecording->list == list)
    {
        gRecording->hostRootState.OnSetCbv(rootParamIndex, bufferLocation);
        if (gRecording->dp4aDotPort)
            xefg_dp4a_port::OnSetCbv(rootParamIndex, bufferLocation);
    }
    gLists.entries[I].original.setRootCbv(list, rootParamIndex, bufferLocation);
}

template<size_t I>
void STDMETHODCALLTYPE HookSetComputeRootShaderResourceView(ID3D12GraphicsCommandList* list, UINT rootParamIndex,
                                                            D3D12_GPU_VIRTUAL_ADDRESS bufferLocation)
{
    FlushBarriers(list);
    if (gRecording && gRecording->list == list)
    {
        gRecording->hostRootState.OnSetSrv(rootParamIndex, bufferLocation);
        if (gRecording->dp4aDotPort)
            xefg_dp4a_port::OnSetSrv(rootParamIndex, bufferLocation);
    }
    gLists.entries[I].original.setRootSrv(list, rootParamIndex, bufferLocation);
}

template<size_t I>
void STDMETHODCALLTYPE HookSetComputeRootUnorderedAccessView(ID3D12GraphicsCommandList* list, UINT rootParamIndex,
                                                             D3D12_GPU_VIRTUAL_ADDRESS bufferLocation)
{
    FlushBarriers(list);
    if (gRecording && gRecording->list == list)
    {
        gRecording->hostRootState.OnSetUav(rootParamIndex, bufferLocation);
        if (gRecording->dp4aDotPort)
            xefg_dp4a_port::OnSetUav(rootParamIndex, bufferLocation);
    }
    gLists.entries[I].original.setRootUav(list, rootParamIndex, bufferLocation);
}

void CountBarriers(xefg_barriers::Count& count, UINT numBarriers, const D3D12_RESOURCE_BARRIER* barriers) noexcept
{
    try
    {
        std::vector<xefg_barriers::Change> changes(barriers ? numBarriers : 0u);
        for (size_t i = 0; i < changes.size(); ++i)
            changes[i] = ChangeOf(barriers[i]);
        count.Call(changes);
    }
    catch (...)
    {
    }
}

bool CollectsBarriers() noexcept
{
    static const int env = [] {
        wchar_t text[8]{};
        const DWORD n = GetEnvironmentVariableW(L"XEFG_SKIP_WAITS", text, static_cast<DWORD>(std::size(text)));
        return n == 1u && (text[0] == L'0' || text[0] == L'1') ? text[0] - L'0' : -1;
    }();
    return !xefg_barriers::gSuspended.load(std::memory_order_relaxed) && (env >= 0 ? env == 1 : xefg_barriers::gOn.load(std::memory_order_relaxed));
}

// The first two generated frames of a session, for the log
void LogBarriers(const Recording& recording, xefgd_result_t result) noexcept
{
    xefg_barriers::gAsked.store(recording.collectBarriers ? recording.barrierCalls : 0u, std::memory_order_relaxed);
    xefg_barriers::gRecorded.store(recording.collectBarriers ? recording.barrierCallsMade : 0u, std::memory_order_relaxed);
    if (!recording.countBarriers || result != XEFGD_RESULT_SUCCESS || !recording.barriers.Kernels())
        return;
    gBarriersCounted.fetch_add(1u, std::memory_order_acq_rel);
    try
    {
        Log("d3d12_barriers", "\"model\":" + std::to_string(XeFG::ContextModel(recording.context)) + "," + recording.barriers.Text() + ",\"collected\":" + (recording.collectBarriers ? "true" : "false") +
            ",\"calls_made\":" + std::to_string(recording.barrierCallsMade));
    }
    catch (...)
    {
    }
}

template<size_t I>
void STDMETHODCALLTYPE HookResourceBarrier(ID3D12GraphicsCommandList* list, UINT numBarriers,
                                           const D3D12_RESOURCE_BARRIER* pBarriers)
{
    if (gRecording && gRecording->list == list)
    {
        if (gDispatchDump.IsCapturing())
            gDispatchDump.OnResourceBarrier(numBarriers);
        if (gRecording->countBarriers && !gRecording->inHook)
            CountBarriers(gRecording->barriers, numBarriers, pBarriers);
        if (gRecording->opticalD3d12)
            xefg_optical_d3d12::OnResourceBarrier(list, numBarriers, pBarriers);
        if (const auto& orig = gLists.entries[I].original; xefg_aco::TheCompose().OnBarriers(list, AcoCalls(orig), numBarriers, pBarriers))
            SetXefgStateAgain(list, orig, *gRecording);
        if (HoldBarriers(list, gLists.entries[I].original.resourceBarrier, numBarriers, pBarriers))
            return;
    }
    gLists.entries[I].original.resourceBarrier(list, numBarriers, pBarriers);
}

template<size_t I>
void STDMETHODCALLTYPE HookSetDescriptorHeaps(ID3D12GraphicsCommandList* list, UINT numHeaps,
                                              ID3D12DescriptorHeap* const* ppHeaps)
{
    if (gRecording && gRecording->list == list)
    {
        if (gDispatchDump.IsCapturing())
            gDispatchDump.OnSetDescriptorHeaps(numHeaps, ppHeaps);
        ID3D12DescriptorHeap* views = nullptr;
        for (UINT h = 0; ppHeaps && h < numHeaps && !views; ++h)
            if (ppHeaps[h] && ppHeaps[h]->GetDesc().Type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                views = ppHeaps[h];
        // What step 11 needs is in the heap that is set now
        if (const auto& orig = gLists.entries[I].original;
            views && views != gRecording->hostRootState.heap && xefg_aco::TheCompose().End(list, AcoCalls(orig), "heap"))
            SetXefgStateAgain(list, orig, *gRecording);
        gRecording->hostRootState.OnSetHeap(views);
        if (gRecording->opticalD3d12)
            xefg_optical_d3d12::OnSetDescriptorHeap(list, views); // nothing for null
    }
    gLists.entries[I].original.setDescriptorHeaps(list, numHeaps, ppHeaps);
}

template<size_t I>
void STDMETHODCALLTYPE HookClearUnorderedAccessViewUint(
    ID3D12GraphicsCommandList* list,
    D3D12_GPU_DESCRIPTOR_HANDLE viewGpuHandleInCurrentHeap,
    D3D12_CPU_DESCRIPTOR_HANDLE viewCpuHandle,
    ID3D12Resource* pResource,
    const UINT values[4],
    UINT numRects,
    const D3D12_RECT* pRects)
{
    const HookScope scope(list);
    if (gRecording && gRecording->list == list)
        gRecording->barriers.Work();
    if (gRecording && gRecording->list == list && gRecording->opticalD3d12 &&
        xefg_optical_d3d12::NeedsColumnSplat())
    {
        const auto& orig = gLists.entries[I].original;
        xefg_optical_d3d12::CmdListCallbacks ocb{};
        ocb.setRootSig = orig.setRootSig;
        ocb.setPso = orig.bind;
        ocb.setRootTable = orig.setRootTable;
        ocb.setRootConsts = orig.setConstants;
        ocb.setRootCbv = orig.setRootCbv;
        ocb.setRootSrv = orig.setRootSrv;
        ocb.setRootUav = orig.setRootUav;
        ocb.resourceBarrier = orig.resourceBarrier;
        ocb.dispatch = orig.dispatch;
        ocb.executeIndirect = &CallExecuteIndirect;
        ocb.copyBufferRegion = &CallCopyBufferRegion;
        ocb.copyTextureRegion = &CallCopyTextureRegion;
        if (xefg_optical_d3d12::OnClearUnorderedAccessViewUint(
            list, ocb, gRecording->currentPso, gRecording->hostRootState,
            viewGpuHandleInCurrentHeap, viewCpuHandle, pResource, values, numRects, pRects))
            return;
    }
    gLists.entries[I].original.clearUavUint(
        list, viewGpuHandleInCurrentHeap, viewCpuHandle, pResource, values, numRects, pRects);
}

template<size_t I>
void STDMETHODCALLTYPE HookDispatch(ID3D12GraphicsCommandList* list, UINT x, UINT y, UINT z)
{
    const HookScope scope(list);
    auto* recording = gRecording;
    if (recording && recording->list == list)
    {
        recording->sawDispatch = true;
        recording->barriers.Work();
    }
    if (recording && recording->list == list && xefg_aco::TheCompose().LeftOut(list) && !xefg_optical_d3d12::IsCompositionPso(recording->currentPso))
        RecordLastStepLate(list, gLists.entries[I].original, *recording, "other_pass");
    const bool dumpCap = recording && recording->list == list && gDispatchDump.IsCapturing();
    // v17r57c: unified pass timing helper covering every GPU dispatch branch without double-timing.
    struct ScopedAbPass
    {
        Recording* rec;
        ID3D12GraphicsCommandList* cl;
        bool active{false};
        ScopedAbPass(Recording* r, ID3D12GraphicsCommandList* c, const char* name) noexcept : rec(r), cl(c)
        {
            if (rec && rec->list == cl && rec->abBeginPass && rec->abEndPass && name)
            {
                rec->abBeginPass(rec->abPassUser, cl, name);
                active = true;
            }
        }
        ~ScopedAbPass()
        {
            if (active)
                rec->abEndPass(rec->abPassUser, cl);
        }
    };
    if (recording && recording->list == list && recording->flowTime > 0.0f &&
        !gFallbackFlowUpFailed.load(std::memory_order_acquire))
    {
        auto replaySkippedDispatches = [&]() noexcept {
            if (recording->skippedFlowDispatches.empty())
                return;
            const auto& orig = gLists.entries[I].original;
            // The barriers XeFG recorded between the skipped dispatches already went by: order the replayed
            // layers with a UAV barrier after each, as upstream's Unshare does
            D3D12_RESOURCE_BARRIER uavBarrier{};
            uavBarrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
            uavBarrier.UAV.pResource = nullptr;
            for (const auto& cap : recording->skippedFlowDispatches)
            {
                ReplayComputeRootState(list, orig, cap.rootState);
                if (cap.pso && orig.bind)
                    orig.bind(list, cap.pso);
                orig.dispatch(list, cap.x, cap.y, cap.z);
                if (orig.resourceBarrier)
                    orig.resourceBarrier(list, 1, &uavBarrier);
            }
            recording->skippedFlowDispatches.clear();
            ReplayComputeRootState(list, orig, recording->hostRootState);
            if (recording->currentPso && orig.bind)
                orig.bind(list, recording->currentPso);
            if (!gShareFlowsUnshareLogged.exchange(true, std::memory_order_relaxed))
            {
                if (const auto fn = gLog.load(std::memory_order_relaxed))
                    fn("share_flows", "\"state\":\"unshare_fallback\",\"model\":18");
            }
        };

        auto& activeShareState = recording->perBatchShare ? recording->batchShare.dispatch : recording->shareState;
        uint32_t& activeRetimed = recording->perBatchShare ? recording->batchShare.retimed : recording->retimed;
        const float activeFlowTime = recording->perBatchShare ? recording->batchShare.flowTime : recording->flowTime;

        const auto shareAction = (activeShareState.mode != FallbackFlowScale::ShareMode::Off)
            ? FallbackFlowScale::StepShareDispatch(activeShareState, recording->flowKind)
            : FallbackFlowScale::ShareDispatchAction::PassThrough;

        if (shareAction == FallbackFlowScale::ShareDispatchAction::CaptureSkip)
        {
            Recording::SkippedFlowDispatch cap{};
            cap.rootState = recording->hostRootState;
            cap.pso = recording->currentPso;
            cap.x = x;
            cap.y = y;
            cap.z = z;
            recording->skippedFlowDispatches.push_back(cap);
            return;
        }
        if (shareAction == FallbackFlowScale::ShareDispatchAction::UnshareAndPassThrough)
        {
            replaySkippedDispatches();
            if (recording->perBatchShare)
            {
                recording->batchShare.unshared = true;
                recording->batchShare.dispatch.mode = FallbackFlowScale::ShareMode::Off;
                recording->flowTime = 0.0f;
            }
        }
        else if (shareAction == FallbackFlowScale::ShareDispatchAction::EndSkipFlowUp)
        {
            activeRetimed = 2u;
            if (recording->perBatchShare)
                recording->skippedFlowDispatches.clear();
        }

        const bool allowFlowPatch = !recording->perBatchShare ||
            (activeShareState.mode != FallbackFlowScale::ShareMode::Off);
        if (allowFlowPatch && recording->flowKind != FallbackFlowScale::ShaderKind::None)
        {
            if ((recording->flowKind == FallbackFlowScale::ShaderKind::CoarseIn ||
                 recording->flowKind == FallbackFlowScale::ShaderKind::RefineIn) &&
                gFallbackFlowUpReady.load(std::memory_order_acquire))
            {
                for (uint32_t i = 0; i < recording->rootConstantsCount; ++i)
                {
                    auto& slot = recording->rootConstants[i];
                    if (FallbackFlowScale::TryPatchNetConstants(slot.words.data(), slot.count, activeFlowTime, activeRetimed))
                    {
                        gLists.entries[I].original.setConstants(list, slot.index, slot.count, slot.words.data(), 0);
                        if (recording->dp4aDotPort)
                            xefg_dp4a_port::OnSetConstants(slot.index, slot.count, slot.words.data(), 0);
                    }
                }
            }
            else if (recording->flowKind == FallbackFlowScale::ShaderKind::FlowUp)
            {
                if (recording->flowUpReplacement && activeRetimed == 2u)
                {
                    bool scaled = false;
                    for (uint32_t i = 0; i < recording->rootConstantsCount; ++i)
                    {
                        auto& slot = recording->rootConstants[i];
                        if (FallbackFlowScale::TryPatchFlowUpConstants(slot.words.data(), slot.count, activeFlowTime, activeRetimed))
                        {
                            gLists.entries[I].original.setConstants(list, slot.index, slot.count, slot.words.data(), 0);
                            scaled = true;
                        }
                    }
                    if (scaled)
                    {
                        recording->flowScaled = true;
                        if (recording->perBatchShare)
                            recording->batchShare.flowScaled = true;
                        recording->skippedFlowDispatches.clear();
                        if (!gFallbackFlowScaledLogged.exchange(true, std::memory_order_relaxed))
                        {
                            if (const auto fn = gLog.load(std::memory_order_relaxed))
                                fn("fallback_flow_scale", "\"state\":\"active\",\"mode\":\"retime_0.5_linear_scale\"");
                        }
                        const uint32_t dumpIdx = dumpCap
                            ? gDispatchDump.BeforeDispatch(list, 0u, xefg_dispatch_dump::DispatchMode::Stock,
                                "FlowUp_scaled", recording->flowStock.Get(), x, y, z,
                                recording->hostRootState, recording->param0TablePtr, recording->param1TablePtr)
                            : UINT32_MAX;
                        gLists.entries[I].original.bind(list, recording->flowUpReplacement.Get());
                        {
                            ScopedAbPass pass(recording, list, recording->passName ? recording->passName : "FlowUp");
                            gLists.entries[I].original.dispatch(list, x, y, z);
                        }
                        if (dumpCap)
                            gDispatchDump.AfterDispatch(list, dumpIdx);
                        gLists.entries[I].original.bind(list, recording->flowStock.Get());
                        if (recording->perBatchShare)
                        {
                            FallbackFlowScale::AdvanceVulkanShareSubFrame(recording->batchShare);
                            recording->flowTime = (recording->batchShare.dispatch.mode != FallbackFlowScale::ShareMode::Off)
                                ? recording->batchShare.flowTime : 0.0f;
                        }
                        return;
                    }
                    if (shareAction == FallbackFlowScale::ShareDispatchAction::EndSkipFlowUp)
                    {
                        activeShareState.unshared = true;
                        if (recording->perBatchShare)
                            recording->batchShare.unshared = true;
                        replaySkippedDispatches();
                    }
                }
                if (recording->perBatchShare)
                {
                    FallbackFlowScale::AdvanceVulkanShareSubFrame(recording->batchShare);
                    recording->flowTime = (recording->batchShare.dispatch.mode != FallbackFlowScale::ShareMode::Off)
                        ? recording->batchShare.flowTime : 0.0f;
                }
            }
        }
    }
    if (recording && recording->list == list && recording->opticalD3d12)
    {
        const auto& orig = gLists.entries[I].original;
        xefg_optical_d3d12::CmdListCallbacks ocb{};
        ocb.setRootSig = orig.setRootSig;
        ocb.setPso = orig.bind;
        ocb.setRootTable = orig.setRootTable;
        ocb.setRootConsts = orig.setConstants;
        ocb.setRootCbv = orig.setRootCbv;
        ocb.setRootSrv = orig.setRootSrv;
        ocb.setRootUav = orig.setRootUav;
        ocb.resourceBarrier = orig.resourceBarrier;
        ocb.dispatch = orig.dispatch;
        ocb.executeIndirect = &CallExecuteIndirect;
        ocb.copyBufferRegion = &CallCopyBufferRegion;
        ocb.copyTextureRegion = &CallCopyTextureRegion;
        const bool paddedSplatActive = (recording->splatPaddedReplacement != nullptr);
        // Pass timing on: the warp and the composition are timed whole, whichever version runs
        if (recording->abBeginPass && xefg_optical_d3d12::IsTaggedPso(recording->currentPso))
        {
            ScopedAbPass pass(recording, list, recording->passName ? recording->passName : "optical_d3d12");
            if (xefg_optical_d3d12::OnDispatch(list, ocb, recording->currentPso, recording->hostRootState, x, y, z, paddedSplatActive))
                return;
            RecordLastStepLate(list, orig, *recording, "xefg_composition");
            if (!(recording->dp4aDotPort && xefg_dp4a_port::OnDispatch(list, x, y, z)))
                orig.dispatch(list, x, y, z);
            return;
        }
        if (xefg_optical_d3d12::OnDispatch(list, ocb, recording->currentPso, recording->hostRootState, x, y, z, paddedSplatActive))
            return;
    }
    if (recording && recording->list == list)
        RecordLastStepLate(list, gLists.entries[I].original, *recording, "xefg_composition");
    // The dispatches that the port leaves alone run below, and it may be timing them
    struct BehindPort
    {
        bool asked{false};
        ~BehindPort()
        {
            if (asked)
                xefg_dp4a_port::AfterDispatch();
        }
    } behindPort;
    if (recording && recording->list == list && recording->dp4aDotPort)
    {
        if (xefg_dp4a_port::OnDispatch(list, x, y, z))
        {
            recording->dispatched |= recording->layer != 0; // else the route would be reported as one that never ran
            return;
        }
        behindPort.asked = true;
    }
    if (recording && recording->list == list && recording->warpTimes &&
        WarpInTurn(list, gLists.entries[I].original, *recording, x, y, z))
        return;
    bool postDispatchAfterStock = false;
    if (recording && recording->list == list && recording->layer && !gNativeDegraded.load(std::memory_order_acquire))
    {
        const auto& layer = xefg_cuda::kLayers[recording->layer - 1];
        const char* layerPassName = recording->passName ? recording->passName : layer.info.program;
        const bool abActive = recording->abOverrideActive;
        const uint8_t abRoute = recording->abRoute;

        const auto curArch = gArch.load(std::memory_order_acquire);
        const auto policyArch = curArch == Arch::Rdna4 ? VulkanPolicy::AmdArch::Rdna4
                              : curArch == Arch::Rdna3 ? VulkanPolicy::AmdArch::Rdna3
                              : curArch == Arch::Rdna2 ? VulkanPolicy::AmdArch::Rdna2
                                                       : VulkanPolicy::AmdArch::Unknown;
        const bool nativeActive = gNativeWmmaActive.load(std::memory_order_acquire);
        const bool hybridMode = (abActive && abRoute == static_cast<uint8_t>(xefg_ab::AbRoute::Hybrid)) ||
            (!abActive && curArch == Arch::Rdna2 && gRdna2HybridActive.load(std::memory_order_acquire));

        ID3D12PipelineState* hybridTargetPso = nullptr;
        if (hybridMode)
        {
            const uint32_t w32Mask = abActive ? recording->abW32Mask : gRdna2HybridW32Mask.load(std::memory_order_acquire);
            const uint32_t w64Mask = abActive ? recording->abW64Mask : gRdna2HybridW64Mask.load(std::memory_order_acquire);
            const auto hv = xefg_ab::ResolveLayerVariant(
                xefg_ab::AbRoute::Hybrid, recording->layer, w32Mask, w64Mask,
                recording->replacement.Get() != nullptr, recording->w64Replacement.Get() != nullptr);
            if (hv == xefg_ab::HybridLayerVariant::Stock)
            {
                gLists.entries[I].original.bind(list, recording->stock.Get());
                {
                    ScopedAbPass pass(recording, list, layerPassName);
                    gLists.entries[I].original.dispatch(list, x, y, z);
                }
                recording->dispatched = true;
                return;
            }
            hybridTargetPso = (hv == xefg_ab::HybridLayerVariant::W64)
                ? recording->w64Replacement.Get()
                : recording->replacement.Get();
        }
        else
        {
            const auto effectiveRoute = VulkanPolicy::ResolveEffectiveD3D12ExecRoute(
                policyArch, nativeActive, gRdna2Dot4OptIn.load(std::memory_order_acquire), abActive, abRoute);

            // v17r56b / v17r58i: Stock route (A/B route=stock, or RDNA 2 default stock) dispatches stock PSO
            // verbatim (no grid recalc, no chain OnPreDispatch) while keeping dot4 PSOs & hooks armed.
            if (effectiveRoute == VulkanPolicy::EffectiveD3D12ExecRoute::Stock)
            {
                gLists.entries[I].original.bind(list, recording->stock.Get());
                {
                    ScopedAbPass pass(recording, list, layerPassName);
                    gLists.entries[I].original.dispatch(list, x, y, z);
                }
                recording->dispatched = true;
                return;
            }
        }

        // v17r58m: Per-layer live disable mask (dlssg_to_xefg_wmma_layers.txt / XEFG_WMMA_LAYER_OFF).
        const uint32_t layerOffMask = gWmmaLayerOff.load(std::memory_order_acquire);
        if (layerOffMask && !xefg_wmma_mask::WmmaLayerNativeEnabled(layerOffMask, recording->layer))
        {
            recording->unetCap.Reset();
            gLists.entries[I].original.bind(list, recording->stock.Get());
            {
                ScopedAbPass pass(recording, list, layerPassName);
                gLists.entries[I].original.dispatch(list, x, y, z);
            }
            recording->dispatched = true;
            gMaskedStock.fetch_add(1, std::memory_order_relaxed);
            return;
        }

        // Only enter U-Net chain when chain is allowed and no layer is masked off for bisection.
        const bool allowChain = (layerOffMask == 0u) && (!abActive || (abRoute == 2u && recording->abChainEnabled));
        if (allowChain && recording->context && gUNetChain.Ready())
        {
            const bool unetLayer =
                xefg_dispatch_dump::ClassifyLayerGroup(recording->layer) == xefg_dispatch_dump::DispatchGroup::Unet;
            const uint32_t dumpIdx = (dumpCap && unetLayer)
                ? gDispatchDump.BeforeDispatch(list, recording->layer, xefg_dispatch_dump::DispatchMode::Chain,
                    layer.info.program, recording->stock.Get(), x, y, z,
                    recording->hostRootState, recording->param0TablePtr, recording->param1TablePtr)
                : UINT32_MAX;
            // Record a single 'unet_chain' pass only on the final step that launches the chain;
            // intermediate skipped steps (0..10) emit no GPU work and record no pass.
            const bool isChainLaunch = recording->unetCap.skipping &&
                (recording->unetCap.step + 1u == xefg_unet_chain::kUNetSteps);
            bool chainConsumed = false;
            if (isChainLaunch && xefg_aco::TheCompose().Wanted() != xefg_aco::Mode::Off)
                xefg_aco::TheCompose().Expect(list, recording->opticalD3d12 && xefg_optical_d3d12::ComposesPlainly());
            if (recording->unetCap.step == 0u && recording->layer == xefg_unet_chain::kUNetDefs[0].layerIdx)
                xefg_dp4a_port::NextUNet();
            {
                ScopedAbPass chainPass(isChainLaunch ? recording : nullptr, list, "unet_chain");
                chainConsumed = gUNetChain.OnPreDispatch(recording->context, recording->model, list, recording->layer,
                                                         recording->param2ConstW, recording->param2ConstH,
                                                         recording->param0TablePtr, recording->param1TablePtr,
                                                         recording->hostRootState, recording->stock.Get(),
                                                         xefg_dp4a_port::WantedUNetScale(), xefg_dp4a_port::IsSideUNet(), recording->unetCap);
            }
            if (dumpIdx != UINT32_MAX)
                gDispatchDump.AfterDispatch(list, dumpIdx);
            if (chainConsumed)
            {
                recording->dispatched = true;
                gLaunches.fetch_add(1, std::memory_order_relaxed);
                return;
            }
        }

        // Select override PSO on the single existing RS (never switches root signature):
        //   - A/B route=dot4 while native active -> pre-created dot4Replacement
        //   - otherwise -> replacement (native or dot4 depending on startup route)
        const bool wantDot4Hot = abActive && abRoute == 1u && gNativeWmmaActive.load(std::memory_order_acquire);
        ID3D12PipelineState* targetPso = hybridMode ? hybridTargetPso
            : (wantDot4Hot ? recording->dot4Replacement.Get() : recording->replacement.Get());

        // The single override RS comes from the amd_ext blob, so root parameter 4 (StockBounds, b1) exists for every
        // PSO bound here: set it on every replacement dispatch, including A/B hybrid and dot4-hot targets, so an
        // amd_ext kernel never reads an unset root constant. Partial tiles only for the amd_ext replacement itself.
        const bool stockBoundsRs = gNativeWmmaActive.load(std::memory_order_acquire) &&
            gNativeWmmaBackend.load(std::memory_order_acquire) ==
                static_cast<uint8_t>(VulkanPolicy::D3D12NativeWmmaBackend::AmdDriverExt) &&
            gLists.entries[I].original.setConstants != nullptr;
        const bool useStockBounds = stockBoundsRs && !hybridMode && !wantDot4Hot;
        const auto grid = VulkanPolicy::ComputeWmmaDispatchGrid(
            x, y, layer.intelW, layer.intelH, layer.tileW, layer.tileH, useStockBounds);
        const UINT width = grid.ok ? grid.stockW : (x * layer.intelW);
        const UINT height = grid.ok ? grid.stockH : (y * layer.intelH);
        if (targetPso && xefg_cuda::DispatchShapeOk(layer, x, y, z) && grid.ok)
        {
            const UINT gx = grid.gx;
            const UINT gy = grid.gy;
            if (useStockBounds && ((width % layer.tileW) != 0u || (height % layer.tileH) != 0u))
            {
                const uint32_t bit = xefg_unet_chain::ShapeRejectLayerBit(recording->layer);
                if (bit && (gPartialTileLoggedMask.fetch_or(bit, std::memory_order_relaxed) & bit) == 0u)
                {
                    Log("wmma_route",
                        "\"event\":\"partial_tile_dispatch\",\"layer\":" + std::to_string(recording->layer) +
                        ",\"program\":\"" + std::string(layer.info.program) +
                        "\",\"stock_wh\":\"" + std::to_string(width) + "x" + std::to_string(height) +
                        "\",\"tile\":\"" + std::to_string(layer.tileW) + "x" + std::to_string(layer.tileH) +
                        "\",\"grid\":\"" + std::to_string(gx) + "x" + std::to_string(gy) + "x" + std::to_string(layer.gridZ) + "\"");
                }
            }
            const auto mode = (!wantDot4Hot && gNativeWmmaActive.load(std::memory_order_acquire))
                ? xefg_dispatch_dump::DispatchMode::Native
                : xefg_dispatch_dump::DispatchMode::Dot4;
            const uint32_t dumpIdx = dumpCap
                ? gDispatchDump.BeforeDispatch(list, recording->layer, mode,
                    layer.info.program, recording->stock.Get(), gx, gy, layer.gridZ,
                    recording->hostRootState, recording->param0TablePtr, recording->param1TablePtr)
                : UINT32_MAX;
            gLists.entries[I].original.bind(list, targetPso);
            if (stockBoundsRs)
            {
                const uint32_t stockBounds[2] = { grid.stockW, grid.stockH };
                gLists.entries[I].original.setConstants(list, 4u, 2u, stockBounds, 0u);
            }
            {
                ScopedAbPass pass(recording, list, layerPassName);
                gLists.entries[I].original.dispatch(list, gx, gy, layer.gridZ);
            }
            if (dumpCap)
                gDispatchDump.AfterDispatch(list, dumpIdx);
            gLists.entries[I].original.bind(list, recording->stock.Get());
            if (allowChain && recording->context && recording->unetCap.capturing)
            {
                gUNetChain.OnPostDispatch(recording->context, recording->model, list,
                                          recording->hostRootState, recording->stock.Get(), recording->unetCap);
            }
            recording->dispatched = true;
            gLaunches.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        recording->rejectedShape |= targetPso != nullptr;
        recording->missingTarget |= targetPso == nullptr;
        if (targetPso != nullptr)
        {
            const uint32_t bit = xefg_unet_chain::ShapeRejectLayerBit(recording->layer);
            if (bit && (gShapeRejectLoggedMask.fetch_or(bit, std::memory_order_relaxed) & bit) == 0u)
            {
                Log("wmma_route",
                    "\"event\":\"shape_reject\",\"layer\":" + std::to_string(recording->layer) +
                    ",\"program\":\"" + std::string(layer.info.program) +
                    "\",\"wh\":\"" + std::to_string(width) + "x" + std::to_string(height) +
                    "\",\"tile\":\"" + std::to_string(layer.tileW) + "x" + std::to_string(layer.tileH) +
                    "\",\"grid\":\"" + std::to_string(x) + "x" + std::to_string(y) + "x" + std::to_string(z) + "\"");
            }
        }
        if (xefg_unet_chain::ShouldPreserveUNetCaptureOnStockFallback(allowChain, recording->unetCap.capturing))
        {
            postDispatchAfterStock = (recording->context != nullptr);
        }
        else
        {
            recording->unetCap.Reset();
        }
        gFallbacks.fetch_add(1, std::memory_order_relaxed);
    }
    const uint32_t dumpIdx = dumpCap
        ? gDispatchDump.BeforeDispatch(list, 0u, xefg_dispatch_dump::DispatchMode::Stock,
            nullptr, recording->currentPso, x, y, z,
            recording->hostRootState, recording->param0TablePtr, recording->param1TablePtr)
        : UINT32_MAX;
    {
        ScopedAbPass pass(recording, list, (recording && recording->passName) ? recording->passName : "unknown_cs");
        gLists.entries[I].original.dispatch(list, x, y, z);
    }
    if (dumpCap)
        gDispatchDump.AfterDispatch(list, dumpIdx);
    if (postDispatchAfterStock)
    {
        gUNetChain.OnPostDispatch(recording->context, recording->model, list,
                                  recording->hostRootState, recording->stock.Get(), recording->unetCap);
    }
}

void Log(const char* stage, const std::string& fields) noexcept
{
    if (const auto fn = gLog.load(std::memory_order_relaxed))
        fn(stage, fields);
}

// Layer masks of XEFG_WMMA_LAYER_OFF and dlssg_to_xefg_wmma_layers.txt (file overrides env), at Install time.
void InitWmmaLayerMasks() noexcept
{
    uint32_t envOffMask = 0u;
    std::vector<std::string> envUnknown;
    wchar_t offEnv[512]{};
    const DWORD offLen = GetEnvironmentVariableW(L"XEFG_WMMA_LAYER_OFF", offEnv, static_cast<DWORD>(std::size(offEnv)));
    if (offLen > 0 && offLen < std::size(offEnv))
    {
        std::string offAscii;
        offAscii.reserve(offLen);
        for (DWORD k = 0; k < offLen; ++k)
            offAscii.push_back(static_cast<char>(offEnv[k] & 0x7Fu));
        auto parsed = xefg_wmma_mask::ParseWmmaLayerOffDetailed(offAscii);
        envOffMask = parsed.offMask;
        envUnknown = std::move(parsed.unknown);
    }
    gWmmaLayerEnvOff.store(envOffMask, std::memory_order_release);
    gWmmaLayerOff.store(envOffMask, std::memory_order_release);
    if (envOffMask != 0u || !envUnknown.empty())
        Log("wmma_layer_mask", xefg_wmma_mask::FormatWmmaLayerOffJson(envOffMask, "env", envUnknown));
    // If dlssg_to_xefg_wmma_layers.txt exists next to the DLL, file overrides env.
    PollWmmaLayerMaskFile(/*force=*/true);
}

void MarkUnavailable(const std::string& why, const std::string& extra = {}) noexcept
{
    try
    {
        gReason = why;
        gState.store(State::Unavailable, std::memory_order_release);
        std::string fields = "\"state\":\"unavailable\",\"reason\":\"" + why + "\"";
        if (!extra.empty())
            fields += "," + extra;
        Log("wmma_route", fields);
    }
    catch (...)
    {
        gState.store(State::Unavailable, std::memory_order_release);
    }
}

// Shared AMD RDNA 2 / RDNA 3 / RDNA 4 classifier via VulkanPolicy::ClassifyAmdArch (parity with xvk_coopmat.cpp).
Arch DetectAmdArch(uint32_t vendorId, uint32_t deviceId, std::wstring_view description) noexcept
{
    switch (VulkanPolicy::ClassifyAmdArch(vendorId, deviceId, description))
    {
    case VulkanPolicy::AmdArch::Rdna4: return Arch::Rdna4;
    case VulkanPolicy::AmdArch::Rdna3: return Arch::Rdna3;
    case VulkanPolicy::AmdArch::Rdna2: return Arch::Rdna2;
    default:                           return Arch::Unknown;
    }
}

bool ImageOf(const void* address, std::array<wchar_t, MAX_PATH>& path, const wchar_t*& leaf, bool& system) noexcept
{
    HMODULE owner{};
    std::array<wchar_t, MAX_PATH> directory{};
    if (!address || !GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            static_cast<LPCWSTR>(address), &owner))
        return false;
    const DWORD length = GetModuleFileNameW(owner, path.data(), DWORD(path.size()));
    const UINT systemLength = GetSystemDirectoryW(directory.data(), UINT(directory.size()));
    if (!length || length >= path.size() || !systemLength || systemLength >= directory.size())
        return false;
    const wchar_t* slash = wcsrchr(path.data(), L'\\');
    if (!slash)
        return false;
    system = size_t(slash - path.data()) == systemLength && !_wcsnicmp(path.data(), directory.data(), systemLength);
    leaf = slash + 1;
    return true;
}

bool RuntimeDevice(ID3D12Device* device, std::string& owner) noexcept
{
    void** table = *reinterpret_cast<void***>(device);
    const std::array<const void*, 2> addresses{table, table ? table[0] : nullptr};
    for (const void* address : addresses)
    {
        std::array<wchar_t, MAX_PATH> path{};
        const wchar_t* leaf{};
        bool system{};
        if (!ImageOf(address, path, leaf, system))
        {
            owner = "not_an_image";
            return false;
        }
        if (!_wcsicmp(leaf, L"D3D12Core.dll") || (system && !_wcsicmp(leaf, L"d3d12.dll")) || single_overlay::native::TakesDebugLayer(leaf))
            continue;
        owner.clear();
        for (; *leaf && owner.size() < 64; ++leaf)
            owner += *leaf >= 0x20 && *leaf < 0x7F && *leaf != L'"' && *leaf != L'\\' ? char(*leaf) : '?';
        return false;
    }
    return true;
}

bool ResolveNative(ID3D12Device* device, ComPtr<ID3D12Device>& native, std::string& owner, const char*& how) noexcept
{
    how = "runtime";
    if (RuntimeDevice(device, owner))
    {
        native = device;
        return true;
    }
    std::string ignored;
    ComPtr<ID3D12Device> candidate;
    if (single_overlay::native::Unwrap(device, candidate) && candidate && RuntimeDevice(candidate.Get(), ignored))
    {
        how = "unwrap";
        native = std::move(candidate);
        return true;
    }
    ComPtr<ID3D12Fence> fence;
    candidate.Reset();
    if (SUCCEEDED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))) &&
        SUCCEEDED(fence->GetDevice(IID_PPV_ARGS(&candidate))) && candidate && RuntimeDevice(candidate.Get(), ignored))
    {
        how = "fence";
        native = std::move(candidate);
        return true;
    }
    return false;
}
} // namespace

void SetLog(LogFunction log) noexcept
{
    gLog.store(log, std::memory_order_relaxed);
}

// v17r122b: Executes the 3 heavy NVIDIA SM 6.10 LinAlg K32 steps (load 17 shaders, mandatory selftest, precreate 17 PSOs).
// Shared between eager Install (when CUDA is unavailable/forced off or WMMA is forced) and deferred EnsureNvidiaLinAlgReady.
// Called with gMutex held.
bool CompleteNvidiaLinAlgInitLocked(ID3D12Device* device, const adapter_identity::ProbeResult& probe,
                                    const std::filesystem::path& wmmaDir, const char* how, bool deferred)
{
    const std::string idFields =
        "\"vendor_hex\":\"0x10DE\",\"device_hex\":\"" + adapter_identity::Hex16(probe.deviceId) +
        "\",\"gpu\":\"" + gGpuName + "\"";
    const std::string deferredField = deferred ? ",\"deferred\":true" : "";
    const auto markFailed = [&](const std::string& failReason, const std::string& extra = {}) {
        for (auto& b : gOverrideBlobs)
            b.clear();
        gNativeWmmaActive.store(false, std::memory_order_release);
        gUseD3D12Dot4.store(false, std::memory_order_release);
        gPreferD3D12Dot4.store(false, std::memory_order_release);
        gActive.store(false, std::memory_order_release);
        gOverrideLayers.store(0u, std::memory_order_release);
        MarkUnavailable(failReason, extra);
    };

    const auto profDec = VulkanPolicy::SelectNvidiaLinAlgProfile(probe.deviceId, ReadNvidiaLinAlgProfileOverride());
    auto activeProfile = profDec.profile;
    const char* profileReason = profDec.reason;
    const auto loadSet = [&](const std::filesystem::path& dir) -> size_t {
        size_t count = 0;
        for (auto& b : gOverrideBlobs)
            b.clear();
        for (size_t i = 0; i < std::size(xefg_cuda::kLayers); ++i)
        {
            const auto& l = xefg_cuda::kLayers[i];
            auto blob = LoadDxbcFile(dir / (std::string(l.info.program) + ".dxil"));
            if (blob.empty())
                blob = LoadDxbcFile(dir / (std::string(l.info.kernel) + ".dxil"));
            if (!blob.empty())
            {
                gOverrideBlobs[i] = std::move(blob);
                ++count;
            }
        }
        return count;
    };

    auto nativeDir = wmmaDir / VulkanPolicy::NvidiaLinAlgProfileDir(activeProfile);
    size_t loaded = loadSet(nativeDir);
    if (loaded != std::size(xefg_cuda::kLayers) && activeProfile == VulkanPolicy::NvidiaLinAlgProfile::Rtx50)
    {
        // Graceful fallback to default Rtx30 set if linalg_k32_rtx50 payload is absent
        activeProfile = VulkanPolicy::NvidiaLinAlgProfile::Rtx30;
        profileReason = "rtx50_missing_fallback_rtx30";
        nativeDir = wmmaDir / L"linalg_k32";
        loaded = loadSet(nativeDir);
    }
    const std::string activeDirRel = std::string("wmma/") + VulkanPolicy::NvidiaLinAlgProfileDir(activeProfile);
    if (loaded != std::size(xefg_cuda::kLayers))
    {
        markFailed("nvidia_linalg_shaders_missing",
            idFields + ",\"dir\":\"" + activeDirRel + "\",\"profile\":\"" +
            VulkanPolicy::NvidiaLinAlgProfileName(activeProfile) + "\",\"loaded\":" + std::to_string(loaded) +
            ",\"required\":" + std::to_string(std::size(xefg_cuda::kLayers)) + deferredField);
        return false;
    }

#if defined(_WIN32)
    // Mandatory, whatever XEFG_WMMA_SELFTEST says: the shape, the overlapping A rows and the 8-column halves
    auto stBlob = LoadDxbcFile(nativeDir / L"xefg_linalg_selftest.dxil");
    if (stBlob.empty() && activeProfile == VulkanPolicy::NvidiaLinAlgProfile::Rtx50)
        stBlob = LoadDxbcFile(wmmaDir / L"linalg_k32" / L"xefg_linalg_selftest.dxil");
    if (stBlob.empty())
    {
        Log("d3d12_linalg_selftest",
            "\"status\":\"failed\",\"shape\":\"16x32x8\",\"mandatory\":true,\"reason\":\"selftest_shader_missing\"" + deferredField);
        markFailed("nvidia_linalg_selftest_missing", idFields + deferredField);
        return false;
    }
    bool stPassed = false;
    uint32_t stMatches = 0u;
    bool cachedK32Passed = false;
    if (xefg_wave_matrix::TryGetCachedLinAlgSelfTest(device, /*isK32=*/true, cachedK32Passed))
    {
        stPassed = cachedK32Passed;
        Log("d3d12_linalg_selftest",
            std::string("\"status\":\"") + (stPassed ? "verified" : "rejected") +
            "\",\"shape\":\"16x32x8\",\"mandatory\":true,\"cached\":true" + deferredField);
    }
    else
    {
        const auto stRes = RunLinAlgWmmaSelfTest(device, stBlob.data(), stBlob.size(), 2000u);
        stPassed = stRes.passed;
        stMatches = stRes.matches;
        xefg_wave_matrix::RecordExternalLinAlgSelfTest(device, /*isK32=*/true, stRes.passed);
        char stMs[32]{};
        std::snprintf(stMs, sizeof(stMs), "%.1f", stRes.elapsedMs);
        Log("d3d12_linalg_selftest",
            std::string("\"status\":\"") + (stRes.passed ? "verified" : "rejected") +
            "\",\"shape\":\"16x32x8\",\"mandatory\":true,\"matches\":" + std::to_string(stRes.matches) +
            ",\"elapsed_ms\":" + stMs +
            ",\"hr\":\"" + adapter_identity::Hex32(static_cast<uint32_t>(stRes.hr)) +
            "\",\"timed_out\":" + (stRes.timedOut ? "true" : "false") +
            ",\"device_removed\":" + (stRes.deviceRemoved ? "true" : "false") +
            ",\"stage\":\"" + stRes.failStage + "\"" + deferredField);
    }
    if (!stPassed)
    {
        markFailed("nvidia_linalg_selftest_failed", idFields + ",\"matches\":" + std::to_string(stMatches) + deferredField);
        return false;
    }

    const auto preRes = PrecreateNativeWmmaPsos(device, gOverrideBlobs);
    char preMs[32]{};
    std::snprintf(preMs, sizeof(preMs), "%.1f", preRes.elapsedMs);
    if (!preRes.allSucceeded)
    {
        const char* failedProg = (preRes.failedLayer >= 1 && preRes.failedLayer <= std::size(xefg_cuda::kLayers))
            ? xefg_cuda::kLayers[preRes.failedLayer - 1].info.program
            : "unknown";
        Log("d3d12_native_wmma_precreate",
            "\"backend\":\"sm610_linalg_k32\",\"status\":\"failed\",\"created\":" + std::to_string(preRes.createdCount) +
            ",\"failed_layer\":" + std::to_string(preRes.failedLayer) +
            ",\"program\":\"" + std::string(failedProg) +
            "\",\"stage\":\"" + preRes.failStage +
            "\",\"hr\":\"" + adapter_identity::Hex32(static_cast<uint32_t>(preRes.hr)) +
            "\",\"elapsed_ms\":" + preMs + deferredField);
        markFailed("nvidia_linalg_pso_failed", idFields + ",\"program\":\"" + std::string(failedProg) + "\"" + deferredField);
        return false;
    }
    Log("d3d12_native_wmma_precreate",
        "\"backend\":\"sm610_linalg_k32\",\"profile\":\"" +
        std::string(VulkanPolicy::NvidiaLinAlgProfileName(activeProfile)) +
        "\",\"status\":\"ok\",\"created\":" + std::to_string(preRes.createdCount) +
        ",\"elapsed_ms\":" + preMs + deferredField);
#else
    (void)device;
    markFailed("nvidia_linalg_not_windows", idFields + deferredField);
    return false;
#endif

    // Active: native overrides only (no dot4 sets, no U-Net chain, no Vulkan bridge, no RDNA 2 hybrid)
    gArch.store(Arch::Nvidia, std::memory_order_release);
    gIsRdna3Igpu.store(false, std::memory_order_release);
    gForceRdna3IgpuVkWmma.store(false, std::memory_order_release);
    gPreferD3D12Dot4.store(true, std::memory_order_release);
    gNativeWmmaActive.store(true, std::memory_order_release);
    gNativeWmmaBackend.store(static_cast<uint8_t>(VulkanPolicy::D3D12NativeWmmaBackend::Sm610LinAlgK32),
        std::memory_order_release);
    gUNetChain.Disable("nvidia_linalg");
    gDispatchDump.Initialize(device, ThisModulePath().parent_path(), "nvidia", Log, RetireUNetResource);
    gAmdExtLayout.store(static_cast<uint8_t>(AmdExtWmmaLayout::None), std::memory_order_release);
    gUseD3D12Dot4.store(true, std::memory_order_release);
    gDot4Split.store(false, std::memory_order_release);
    gDot4Wave64.store(false, std::memory_order_release);
    gRdna2Dot4OptIn.store(false, std::memory_order_release);
    gRdna2HybridW32Mask.store(0u, std::memory_order_release);
    gRdna2HybridW64Mask.store(0u, std::memory_order_release);
    gRdna2HybridActive.store(false, std::memory_order_release);
    gShapeRejectLoggedMask.store(0u, std::memory_order_relaxed);
    gMaskedStock.store(0u, std::memory_order_relaxed);
    gLayerMaskFilePresent.store(false, std::memory_order_release);
    gLayerMaskLastMtime.store(0u, std::memory_order_release);
    gLayerMaskLastPollTickMs.store(0u, std::memory_order_release);
    InitWmmaLayerMasks();
    for (auto& b : gHybridW64Blobs)
        b.clear();
    gHybridW64BlobsLoaded.store(false, std::memory_order_release);
    gOverrideLayers.store(static_cast<uint32_t>(loaded), std::memory_order_release);
    gReason.clear();
    gPsoHookAdmission.Open();
    if (!deferred)
        gActive.store(true, std::memory_order_release);
    gState.store(State::Active, std::memory_order_release);

    Log("wmma_route",
        "\"state\":\"active\",\"arch\":\"nvidia\"," + idFields +
        ",\"backend\":\"sm610_linalg_k32\",\"profile\":\"" +
        std::string(VulkanPolicy::NvidiaLinAlgProfileName(activeProfile)) +
        "\",\"profile_reason\":\"" + std::string(profileReason) +
        "\",\"source\":\"" + gProbeSource +
        "\",\"dxgi_spoofed\":" + (gDxgiSpoofed ? "true" : "false") +
        ",\"override_layers\":" + std::to_string(loaded) +
        ",\"device\":\"" + std::string(how ? how : "unknown") + "\"" + deferredField);
    return true;
}

// v17r81: the WMMA path on NVIDIA RTX. Same 17 layer overrides as the AMD LinAlg backend, built for the 16x32x8
// Wave32 shape (wmma\linalg_k32), behind the mandatory 16x32x8 GPU self-test and a pre-creation of all 17 PSOs.
// When deferNvidiaLinAlg is true (CUDA active), probe/caps run now while shader load, selftest, and PSO precreate
// are deferred until EnsureNvidiaLinAlgReady(). Called with gMutex held.
bool InstallNvidiaLinAlgK32Locked(ID3D12Device* device, const adapter_identity::ProbeResult& probe,
                                  const VulkanPolicy::LinAlgCaps& caps, const std::filesystem::path& wmmaDir,
                                  const char* how, bool deferNvidiaLinAlg)
{
    const std::string idFields =
        "\"vendor_hex\":\"0x10DE\",\"device_hex\":\"" + adapter_identity::Hex16(probe.deviceId) +
        "\",\"gpu\":\"" + gGpuName + "\"";

    const auto decision = VulkanPolicy::EvaluateNvidiaLinAlgK32(caps, IsEnvOff(L"XEFG_NVIDIA_LINALG"));
    if (!decision.use)
    {
        if (std::strcmp(decision.reason, "environment_off") == 0)
        {
            gReason = "nvidia_linalg_environment_off";
            gState.store(State::Disabled, std::memory_order_release);
            Log("wmma_route", "\"state\":\"disabled\",\"reason\":\"nvidia_linalg_environment_off\"," + idFields);
            return false;
        }
        MarkUnavailable(std::string("nvidia_linalg_") + decision.reason,
            idFields + ",\"sm610\":" + (caps.sm610 ? "true" : "false") +
            ",\"tier\":\"" + adapter_identity::Hex16(caps.linalgTier) +
            "\",\"s32_mul\":\"" + VulkanPolicy::LinAlgSupportStateName(caps.shape16x32x8.multiply) +
            "\",\"s32_emulated\":" + (caps.shape16x32x8.emulated ? "true" : "false"));
        return false;
    }

    if (deferNvidiaLinAlg)
    {
        gDeferredNvidiaProbe = probe;
        gDeferredNvidiaWmmaDir = wmmaDir;
        gDeferredNvidiaHow = how ? how : "unknown";
        gNvidiaDeferredMachine.Reset(VulkanPolicy::NvidiaLinAlgDeferredState::NotStarted);
        gNvidiaLinAlgDeferredPending.store(true, std::memory_order_release);

        gArch.store(Arch::Nvidia, std::memory_order_release);
        gIsRdna3Igpu.store(false, std::memory_order_release);
        gForceRdna3IgpuVkWmma.store(false, std::memory_order_release);
        gPreferD3D12Dot4.store(true, std::memory_order_release);
        gNativeWmmaActive.store(true, std::memory_order_release);
        gNativeWmmaBackend.store(static_cast<uint8_t>(VulkanPolicy::D3D12NativeWmmaBackend::Sm610LinAlgK32),
            std::memory_order_release);
        gUseD3D12Dot4.store(true, std::memory_order_release);
        gOverrideLayers.store(0u, std::memory_order_release);
        gReason.clear();
        gActive.store(false, std::memory_order_release);
        gState.store(State::Active, std::memory_order_release);

        Log("wmma_route",
            "\"state\":\"deferred\",\"reason\":\"cuda_active\",\"arch\":\"nvidia\"," + idFields +
            ",\"backend\":\"sm610_linalg_k32\",\"source\":\"" + gProbeSource +
            "\",\"dxgi_spoofed\":" + (gDxgiSpoofed ? "true" : "false") +
            ",\"device\":\"" + gDeferredNvidiaHow + "\"");
        return true;
    }

    const bool ok = CompleteNvidiaLinAlgInitLocked(device, probe, wmmaDir, how, /*deferred=*/false);
    gNvidiaDeferredMachine.Reset(ok
        ? VulkanPolicy::NvidiaLinAlgDeferredState::Ready
        : VulkanPolicy::NvidiaLinAlgDeferredState::Failed);
    gNvidiaLinAlgDeferredPending.store(false, std::memory_order_release);
    return ok;
}

bool Install(ID3D12Device* device, HMODULE providerModule, const std::filesystem::path& wmmaDir, std::string& reason, int32_t nativeWmmaUiMode, bool deferNvidiaLinAlg) noexcept
{
    std::lock_guard lock(gMutex);
    try
    {
        const auto current = gState.load(std::memory_order_acquire);
        if (current == State::Active)
            return true;
        if (current != State::NotAttempted)
        {
            reason = gReason;
            return false;
        }
        if (!device || !providerModule)
        {
            MarkUnavailable("no_device");
            reason = gReason;
            return false;
        }

        wchar_t env[16]{};
        const DWORD envLen = GetEnvironmentVariableW(L"XEFG_WMMA", env, 16);
        if (envLen && envLen < 16 && (env[0] == L'0' || _wcsicmp(env, L"off") == 0 || _wcsicmp(env, L"false") == 0))
        {
            gReason = "environment_off";
            gState.store(State::Disabled, std::memory_order_release);
            Log("wmma_route", "\"state\":\"disabled\",\"reason\":\"environment_off\"");
            reason = gReason;
            return false;
        }

        // v17r71: XEFG_RDNA3_PERLAYER is retained as a logged no-op now that rdna3_perlayer_guard is removed.
        (void)Rdna3PerLayerForceEnv();

        std::string owner;
        const char* how{};
        ComPtr<ID3D12Device> native;
        if (!ResolveNative(device, native, owner, how))
        {
            Log("wmma_device", "\"owner\":\"" + owner + "\",\"native\":\"unresolved\"");
            MarkUnavailable("wrapped_device", "\"owner\":\"" + owner + "\"");
            reason = gReason;
            return false;
        }
        device = native.Get();

        const LUID luid = device->GetAdapterLuid();
        const auto probe = adapter_identity::Probe(luid);

        gVendorId = probe.vendorId;
        gDeviceId = probe.deviceId;
        gDxgiVendorId = probe.dxgiVendorId;
        gDxgiDeviceId = probe.dxgiDeviceId;
        gDxgiSpoofed = probe.dxgiSpoofed;
        gGpuName = adapter_identity::WideToAsciiJson(probe.description);
        gProbeSource = probe.source;

        const std::string umdAscii = adapter_identity::WideToAsciiJson(probe.umdLeaf, 64);

        Log("wmma_adapter_probe",
            "\"luid\":\"" + adapter_identity::FormatLuid(luid) +
            "\",\"vendor_id\":" + std::to_string(probe.vendorId) +
            ",\"vendor_hex\":\"" + adapter_identity::Hex16(probe.vendorId) +
            "\",\"vendor_name\":\"" + adapter_identity::VendorName(probe.vendorId) +
            "\",\"device_id\":" + std::to_string(probe.deviceId) +
            ",\"device_hex\":\"" + adapter_identity::Hex16(probe.deviceId) +
            "\",\"gpu\":\"" + gGpuName +
            "\",\"source\":\"" + probe.source +
            "\",\"dxgi_vendor_id\":" + std::to_string(probe.dxgiVendorId) +
            ",\"dxgi_device_id\":" + std::to_string(probe.dxgiDeviceId) +
            ",\"dxgi_spoofed\":" + (probe.dxgiSpoofed ? "true" : "false") +
            ",\"umd\":\"" + umdAscii +
            "\",\"probes\":\"" + probe.probeTrail + "\"");

        if (probe.vendorId == 0)
        {
            MarkUnavailable("adapter_query", "\"probes\":\"" + probe.probeTrail + "\"");
            reason = gReason;
            return false;
        }

        D3D12_FEATURE_DATA_D3D12_OPTIONS9 options9{};
        if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS9, &options9, sizeof(options9))))
            gWaveMmaTier = options9.WaveMMATier;

        uint32_t highestShaderModel = 0;
        D3D12_FEATURE_DATA_SHADER_MODEL smData{};
        smData.HighestShaderModel = D3D_SHADER_MODEL_6_6;
        if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &smData, sizeof(smData))))
            highestShaderModel = static_cast<uint32_t>(smData.HighestShaderModel);
        const bool sm66Supported = VulkanPolicy::SupportsD3D12Dot4ShaderModel(highestShaderModel);

        D3D12_FEATURE_DATA_ARCHITECTURE archData{};
        const bool isUma = SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE, &archData, sizeof(archData))) &&
                           (archData.UMA != FALSE);

        const bool amdLinAlgUnlock = IsEnvOn(L"AMD_LINALG_UNLOCK");
        HRESULT linAlgSm610Hr = E_FAIL;
        const auto linAlgCaps = ProbeLinAlgCaps(device, probe.vendorId, amdLinAlgUnlock, &linAlgSm610Hr);
        {
            Log("d3d12_linalg_caps",
                "\"vendor_hex\":\"" + adapter_identity::Hex16(probe.vendorId) +
                "\",\"highest_sm\":\"" + adapter_identity::Hex16(linAlgCaps.highestShaderModel) +
                "\",\"sm610_probe_hr\":\"" + adapter_identity::Hex32(static_cast<uint32_t>(linAlgSm610Hr)) +
                "\",\"sm610\":" + (linAlgCaps.sm610 ? "true" : "false") +
                ",\"tier\":\"" + adapter_identity::Hex16(linAlgCaps.linalgTier) +
                "\",\"tier_hr\":\"" + adapter_identity::Hex32(static_cast<uint32_t>(linAlgCaps.linalgTierHr)) +
                "\",\"wave32\":" + (linAlgCaps.wave32 ? "true" : "false") +
                ",\"wave64\":" + (linAlgCaps.wave64 ? "true" : "false") +
                ",\"unlock_env\":" + (linAlgCaps.amdUnlockEnv ? "true" : "false") +
                ",\"unlock_mode\":" + (linAlgCaps.unlockMode ? "true" : "false") +
                ",\"s16_mul\":\"" + VulkanPolicy::LinAlgSupportStateName(linAlgCaps.shape16x16x16.multiply) +
                "\",\"s16_a\":\"" + VulkanPolicy::LinAlgSupportStateName(linAlgCaps.shape16x16x16.constructA) +
                "\",\"s16_b\":\"" + VulkanPolicy::LinAlgSupportStateName(linAlgCaps.shape16x16x16.constructB) +
                "\",\"s16_c\":\"" + VulkanPolicy::LinAlgSupportStateName(linAlgCaps.shape16x16x16.constructAcc) +
                "\",\"s16_emulated\":" + (linAlgCaps.shape16x16x16.emulated ? "true" : "false") +
                ",\"s16_flags\":\"" + adapter_identity::Hex32(linAlgCaps.shape16x16x16.multiplyFlags) +
                "\",\"s32_mul\":\"" + VulkanPolicy::LinAlgSupportStateName(linAlgCaps.shape16x32x8.multiply) +
                "\",\"s32_a\":\"" + VulkanPolicy::LinAlgSupportStateName(linAlgCaps.shape16x32x8.constructA) +
                "\",\"s32_b\":\"" + VulkanPolicy::LinAlgSupportStateName(linAlgCaps.shape16x32x8.constructB) +
                "\",\"s32_c\":\"" + VulkanPolicy::LinAlgSupportStateName(linAlgCaps.shape16x32x8.constructAcc) +
                "\",\"s32_emulated\":" + (linAlgCaps.shape16x32x8.emulated ? "true" : "false") +
                ",\"s32_flags\":\"" + adapter_identity::Hex32(linAlgCaps.shape16x32x8.multiplyFlags) +
                "\",\"w64_s16_mul\":\"" + VulkanPolicy::LinAlgSupportStateName(linAlgCaps.shape16x16x16W64.multiply) +
                "\",\"w64_s16_emulated\":" + (linAlgCaps.shape16x16x16W64.emulated ? "true" : "false") +
                ",\"w64_s16_flags\":\"" + adapter_identity::Hex32(linAlgCaps.shape16x16x16W64.multiplyFlags) + "\"");
        }

        const Arch arch = (probe.vendorId == 0x1002)
            ? DetectAmdArch(probe.vendorId, probe.deviceId, probe.description)
            : Arch::Unknown;

        // v17r81: NVIDIA RTX runs the WMMA path on SM 6.10 LinAlg 16x32x8 (Wave32) when the driver has it natively.
        if (probe.vendorId == 0x10DE)
        {
            const bool ok = InstallNvidiaLinAlgK32Locked(device, probe, linAlgCaps, wmmaDir, how, deferNvidiaLinAlg);
            reason = gReason;
            return ok;
        }

        if (probe.vendorId != 0x1002)
        {
            MarkUnavailable("not_amd",
                "\"vendor_hex\":\"" + adapter_identity::Hex16(probe.vendorId) +
                "\",\"device_hex\":\"" + adapter_identity::Hex16(probe.deviceId) +
                "\",\"gpu\":\"" + gGpuName +
                "\",\"source\":\"" + probe.source +
                "\",\"dxgi_spoofed\":" + (probe.dxgiSpoofed ? "true" : "false"));
            reason = gReason;
            return false;
        }

        if (arch == Arch::Unknown)
        {
            MarkUnavailable("architecture_unsupported",
                "\"vendor_hex\":\"0x1002\",\"device_hex\":\"" + adapter_identity::Hex16(probe.deviceId) +
                "\",\"gpu\":\"" + gGpuName +
                "\",\"wave_mma_tier\":" + std::to_string(gWaveMmaTier) +
                ",\"source\":\"" + probe.source +
                "\",\"umd\":\"" + umdAscii + "\"");
            reason = gReason;
            return false;
        }

        bool useD3D12Dot4 = false;
        bool dot4Split = false;
        bool dot4Wave64 = false;
        uint32_t loadedOverrides = 0;

        const VulkanPolicy::AmdArch policyArch =
            arch == Arch::Rdna4 ? VulkanPolicy::AmdArch::Rdna4
          : arch == Arch::Rdna3 ? VulkanPolicy::AmdArch::Rdna3
          : arch == Arch::Rdna2 ? VulkanPolicy::AmdArch::Rdna2
                                : VulkanPolicy::AmdArch::Unknown;
        // Probe native D3D12 hardware WMMA backends:
        //   RDNA 4: SM 6.10 LinAlg (Wave64) -> AMD D3D12 extension (RDNA 4) -> Vulkan bridge
        //   RDNA 3: AMD D3D12 extension (RDNA 3) -> Vulkan bridge
        // Mutually exclusive with Vulkan WMMA bridge and D3D12 dot4 overrides to prevent PSO hook conflicts.
        const bool nativeWmmaEnvOff = IsEnvOff(L"XEFG_D3D12_NATIVE_WMMA") || IsEnvOff(L"DLSSG_TO_XEFG_WMMA") ||
            (arch == Arch::Rdna3 && IsEnvOff(L"XEFG_D3D12_NATIVE_WMMA_RDNA3"));
        const bool forceLinAlg = IsEnvOn(L"XEFG_D3D12_NATIVE_WMMA_LINALG");
        const bool preferAmdExt = IsEnvOn(L"XEFG_D3D12_NATIVE_WMMA_AMD_EXT");
        const bool nativeWmmaEnvOn = IsEnvOn(L"XEFG_D3D12_NATIVE_WMMA") || IsEnvOn(L"DLSSG_TO_XEFG_WMMA");
        // v17r37: Auto (INI key absent) = ON on RDNA 4, opt-in on RDNA 3; env vars keep top precedence.
        const bool nativeEnabled = VulkanPolicy::ResolveD3D12NativeWmmaEnabled(
            policyArch, nativeWmmaUiMode, nativeWmmaEnvOn, nativeWmmaEnvOff, forceLinAlg, preferAmdExt);
        const auto nativeProbe = ProbeNativeD3D12Wmma(device, policyArch, wmmaDir, !nativeEnabled, forceLinAlg, preferAmdExt, nativeEnabled, amdLinAlgUnlock);
        Log("d3d12_native_wmma",
            "\"backend\":\"" + std::string(VulkanPolicy::D3D12NativeWmmaBackendName(nativeProbe.selectedBackend)) +
            "\",\"native_opt_in\":" + (nativeEnabled ? "true" : "false") +
            ",\"native_ui_mode\":" + std::to_string(nativeWmmaUiMode) +
            ",\"candidates\":" + std::to_string(nativeProbe.candidateBackends.count) +
            ",\"highest_sm\":\"" + adapter_identity::Hex16(nativeProbe.highestShaderModel) +
            "\",\"sm610_probe_hr\":\"" + adapter_identity::Hex32(static_cast<uint32_t>(nativeProbe.sm610ProbeHr)) +
            "\",\"sm610\":" + (nativeProbe.sm610Supported ? "true" : "false") +
            ",\"linalg_tier\":\"" + adapter_identity::Hex16(nativeProbe.linalgTier) +
            "\",\"linalg_tier_hr\":\"" + adapter_identity::Hex32(static_cast<uint32_t>(nativeProbe.linalgTierHr)) +
            "\",\"wave_mma_s8_w64_flags\":\"" + adapter_identity::Hex32(nativeProbe.waveMmaS8W64Flags) +
            "\",\"wave_mma_s8_w64_hr\":\"" + adapter_identity::Hex32(static_cast<uint32_t>(nativeProbe.waveMmaS8W64Hr)) + "\"" +
            ",\"wave_mma_s8_w64_native\":" + (nativeProbe.waveMmaS8W64Native ? "true" : "false") +
            ",\"wave_mma_s8_flags\":\"" + adapter_identity::Hex32(nativeProbe.waveMmaS8Flags) +
            "\",\"wave_mma_s8_native\":" + (nativeProbe.waveMmaS8Native ? "true" : "false") +
            ",\"wave32\":" + (nativeProbe.wave32Supported ? "true" : "false") +
            ",\"wave64\":" + (nativeProbe.wave64Supported ? "true" : "false") +
            ",\"amd_ext_dll\":" + (nativeProbe.amdExtDllLoaded ? "true" : "false") +
            ",\"amd_ext_entry\":" + (nativeProbe.amdExtEntryFound ? "true" : "false") +
            ",\"amd_ext_wmma\":" + (nativeProbe.amdExtWaveMatrixSupported ? "true" : "false") +
            ",\"amd_ext_probe_hr\":\"" + adapter_identity::Hex32(static_cast<uint32_t>(nativeProbe.amdExtProbeHr)) + "\"" +
            ",\"has_amd_ext_shaders\":" + (nativeProbe.hasAmdExtShaders ? "true" : "false") +
            ",\"has_amd_ext_rdna3_shaders\":" + (nativeProbe.hasAmdExtRdna3Shaders ? "true" : "false") +
            ",\"has_linalg_shaders\":" + (nativeProbe.hasLinAlgShaders ? "true" : "false"));

        bool nativeWmmaActive = false;
        auto activeNativeBackend = VulkanPolicy::D3D12NativeWmmaBackend::None;
        auto activeAmdExtLayout = AmdExtWmmaLayout::None;
        for (uint32_t candIdx = 0; candIdx < nativeProbe.candidateBackends.count; ++candIdx)
        {
            const auto candBackend = nativeProbe.candidateBackends.order[candIdx];
            const bool isRdna3AmdExt =
                (candBackend == VulkanPolicy::D3D12NativeWmmaBackend::AmdDriverExt && arch == Arch::Rdna3);
            const std::filesystem::path nativeDir =
                (candBackend == VulkanPolicy::D3D12NativeWmmaBackend::Sm610LinAlg)
                    ? (wmmaDir / L"linalg")
                    : (isRdna3AmdExt ? (wmmaDir / L"amd_ext_rdna3") : (wmmaDir / L"amd_ext"));

            loadedOverrides = 0;
            for (auto& b : gOverrideBlobs)
                b.clear();
            for (size_t i = 0; i < std::size(xefg_cuda::kLayers); ++i)
            {
                const auto& l = xefg_cuda::kLayers[i];
                auto blob = LoadDxbcFile(nativeDir / (std::string(l.info.program) + ".dxil"));
                if (blob.empty())
                    blob = LoadDxbcFile(nativeDir / (std::string(l.info.kernel) + ".dxil"));
                if (blob.empty())
                    blob = LoadDxbcFile(nativeDir / (std::string(l.info.program) + ".dxbc"));
                if (blob.empty())
                    blob = LoadDxbcFile(nativeDir / (std::string(l.info.kernel) + ".dxbc"));
                if (!blob.empty())
                {
                    gOverrideBlobs[i] = std::move(blob);
                    ++loadedOverrides;
                }
            }

            if (loadedOverrides != std::size(xefg_cuda::kLayers))
            {
                if (loadedOverrides > 0)
                {
                    Log("d3d12_native_wmma_partial",
                        "\"backend\":\"" + std::string(VulkanPolicy::D3D12NativeWmmaBackendName(candBackend)) +
                        "\",\"loaded\":" + std::to_string(loadedOverrides) +
                        ",\"required\":" + std::to_string(std::size(xefg_cuda::kLayers)) +
                        ",\"action\":\"rejected_incomplete_set\"");
                }
                for (auto& b : gOverrideBlobs)
                    b.clear();
                loadedOverrides = 0;
                continue;
            }

            bool backendReady = true;
            auto candidateLayout = AmdExtWmmaLayout::None;
            if (candBackend == VulkanPolicy::D3D12NativeWmmaBackend::AmdDriverExt)
            {
                // CRITICAL ORDER: Enable() MUST run BEFORE creating the self-test or layer PSOs so amdxc64.dll
                // lowers the magic atomic intrinsics during CreateComputePipelineState.
                HRESULT amdExtHr = E_FAIL;
                ComPtr<IUnknown> amdExtKeepAlive;
                backendReady = EnableAmdShaderIntrinsics(device, amdExtKeepAlive.GetAddressOf(), amdExtHr);
                if (backendReady && amdExtKeepAlive)
                    (void)device->SetPrivateDataInterface(kAmdExtIntrinsicsKeepAlive, amdExtKeepAlive.Get());
                Log("d3d12_amd_ext_init",
                    std::string("\"enabled\":") + (backendReady ? "true" : "false") +
                    ",\"arch\":\"" + (isRdna3AmdExt ? "rdna3" : "rdna4") +
                    "\",\"hr\":\"" + adapter_identity::Hex32(static_cast<uint32_t>(amdExtHr)) + "\"");

                if (backendReady)
                {
                    const AmdExtWmmaLayout expectedLayout = isRdna3AmdExt ? AmdExtWmmaLayout::Rdna3 : AmdExtWmmaLayout::Rdna4;
                    const bool skipSelfTest = IsEnvOff(L"DLSSG_TO_XEFG_WMMA_SELFTEST") || IsEnvOff(L"XEFG_WMMA_SELFTEST");
                    wchar_t layoutEnv[32]{};
                    DWORD layoutLen = GetEnvironmentVariableW(L"DLSSG_TO_XEFG_WMMA_LAYOUT", layoutEnv, 32);
                    if (!layoutLen || layoutLen >= 32)
                        layoutLen = GetEnvironmentVariableW(L"XEFG_WMMA_LAYOUT", layoutEnv, 32);
                    const bool forceExpectedLayout = layoutLen > 0 && layoutLen < 32 && (
                        (!isRdna3AmdExt && (_wcsicmp(layoutEnv, L"rdna4") == 0 || _wcsicmp(layoutEnv, L"4") == 0)) ||
                        (isRdna3AmdExt && (_wcsicmp(layoutEnv, L"rdna3") == 0 || _wcsicmp(layoutEnv, L"3") == 0)));
                    if (layoutLen > 0 && layoutLen < 32 && !forceExpectedLayout)
                    {
                        Log("d3d12_amd_ext_selftest",
                            "\"status\":\"layout_env_unsupported\",\"action\":\"running_selftest\"");
                    }

                    if (skipSelfTest || forceExpectedLayout)
                    {
                        candidateLayout = expectedLayout;
                        Log("d3d12_amd_ext_selftest",
                            std::string("\"status\":\"skipped_env\",\"assumed_layout\":\"") +
                            AmdExtWmmaLayoutName(expectedLayout) +
                            "\",\"forced\":" + (forceExpectedLayout ? "true" : "false"));
                    }
                    else
                    {
                        const wchar_t* stDxil = isRdna3AmdExt ? L"xefg_amd_ext_selftest_rdna3.dxil" : L"xefg_amd_ext_selftest.dxil";
                        const wchar_t* stDxbc = isRdna3AmdExt ? L"xefg_amd_ext_selftest_rdna3.dxbc" : L"xefg_amd_ext_selftest.dxbc";
                        auto stBlob = LoadDxbcFile(nativeDir / stDxil);
                        if (stBlob.empty())
                            stBlob = LoadDxbcFile(nativeDir / stDxbc);
                        if (stBlob.empty())
                        {
                            backendReady = false;
                            Log("d3d12_amd_ext_selftest",
                                std::string("\"status\":\"failed\",\"expected_layout\":\"") +
                                AmdExtWmmaLayoutName(expectedLayout) +
                                "\",\"reason\":\"selftest_shader_missing\",\"fallback\":\"vulkan_bridge\"");
                        }
                        else
                        {
#if defined(_WIN32)
                            const auto stRes = RunAmdExtWmmaSelfTest(device, stBlob.data(), stBlob.size(), 2000u);
                            char msBuf[32]{};
                            std::snprintf(msBuf, sizeof(msBuf), "%.1f", stRes.elapsedMs);
                            const bool verified = (stRes.detectedLayout == expectedLayout);
                            Log("d3d12_amd_ext_selftest",
                                std::string("\"status\":\"") + (verified ? "verified" : "rejected") +
                                "\",\"expected_layout\":\"" + AmdExtWmmaLayoutName(expectedLayout) +
                                "\",\"layout\":\"" + AmdExtWmmaLayoutName(stRes.detectedLayout) +
                                "\",\"rdna4_matches\":" + std::to_string(stRes.rdna4Matches) +
                                ",\"rdna3_matches\":" + std::to_string(stRes.rdna3Matches) +
                                ",\"best\":" + std::to_string(stRes.bestMatches) +
                                ",\"elapsed_ms\":" + msBuf +
                                ",\"hr\":\"" + adapter_identity::Hex32(static_cast<uint32_t>(stRes.hr)) +
                                "\",\"timed_out\":" + (stRes.timedOut ? "true" : "false") +
                                ",\"device_removed\":" + (stRes.deviceRemoved ? "true" : "false") +
                                ",\"stage\":\"" + stRes.failStage + "\"");
                            if (verified)
                                candidateLayout = expectedLayout;
                            else
                                backendReady = false;
#else
                            backendReady = false;
#endif
                        }
                    }
                }
            }
            else if (candBackend == VulkanPolicy::D3D12NativeWmmaBackend::Sm610LinAlg)
            {
                const bool mandatorySelfTest = nativeProbe.linAlgCaps.RequiresMandatorySelfTest();
                const bool envSkipSelfTest = IsEnvOff(L"DLSSG_TO_XEFG_WMMA_SELFTEST") || IsEnvOff(L"XEFG_WMMA_SELFTEST");
                if (envSkipSelfTest && !mandatorySelfTest)
                {
                    Log("d3d12_linalg_selftest", "\"status\":\"skipped_env\",\"mandatory\":false");
                }
                else
                {
                    auto stBlob = LoadDxbcFile(nativeDir / L"xefg_linalg_selftest.dxil");
                    if (stBlob.empty())
                        stBlob = LoadDxbcFile(nativeDir / L"xefg_linalg_selftest.dxbc");
                    if (stBlob.empty())
                    {
                        if (mandatorySelfTest)
                        {
                            backendReady = false;
                            Log("d3d12_linalg_selftest",
                                std::string("\"status\":\"failed\",\"mandatory\":true,\"unlock_mode\":") +
                                (nativeProbe.linAlgCaps.IsUnlockMode() ? "true" : "false") +
                                ",\"selftest_forced\":" + (envSkipSelfTest ? "true" : "false") +
                                ",\"reason\":\"selftest_shader_missing\",\"action\":\"cascade_next\"");
                        }
                        else
                        {
                            Log("d3d12_linalg_selftest",
                                "\"status\":\"skipped_missing\",\"mandatory\":false");
                        }
                    }
                    else
                    {
#if defined(_WIN32)
                        bool cachedK16Passed = false;
                        if (xefg_wave_matrix::TryGetCachedLinAlgSelfTest(device, /*isK32=*/false, cachedK16Passed))
                        {
                            Log("d3d12_linalg_selftest",
                                std::string("\"status\":\"") + (cachedK16Passed ? "verified" : "rejected") +
                                "\",\"mandatory\":" + (mandatorySelfTest ? "true" : "false") +
                                ",\"unlock_mode\":" + (nativeProbe.linAlgCaps.IsUnlockMode() ? "true" : "false") +
                                ",\"selftest_forced\":" + (envSkipSelfTest ? "true" : "false") +
                                ",\"cached\":true");
                            if (!cachedK16Passed)
                                backendReady = false;
                        }
                        else
                        {
                            const auto stRes = RunLinAlgWmmaSelfTest(device, stBlob.data(), stBlob.size(), 2000u);
                            xefg_wave_matrix::RecordExternalLinAlgSelfTest(device, /*isK32=*/false, stRes.passed);
                            char msBuf[32]{};
                            std::snprintf(msBuf, sizeof(msBuf), "%.1f", stRes.elapsedMs);
                            Log("d3d12_linalg_selftest",
                                std::string("\"status\":\"") + (stRes.passed ? "verified" : "rejected") +
                                "\",\"mandatory\":" + (mandatorySelfTest ? "true" : "false") +
                                ",\"unlock_mode\":" + (nativeProbe.linAlgCaps.IsUnlockMode() ? "true" : "false") +
                                ",\"selftest_forced\":" + (envSkipSelfTest ? "true" : "false") +
                                ",\"matches\":" + std::to_string(stRes.matches) +
                                ",\"elapsed_ms\":" + msBuf +
                                ",\"hr\":\"" + adapter_identity::Hex32(static_cast<uint32_t>(stRes.hr)) +
                                "\",\"timed_out\":" + (stRes.timedOut ? "true" : "false") +
                                ",\"device_removed\":" + (stRes.deviceRemoved ? "true" : "false") +
                                ",\"stage\":\"" + stRes.failStage + "\"");
                            if (!stRes.passed)
                                backendReady = false;
                        }
#else
                        backendReady = false;
#endif
                    }
                }
            }

            // Pre-create and validate all 17 PSOs in Install() so any layer failure rejects the whole
            // backend cleanly and cascades (w64 -> amd_ext -> Vulkan bridge) without mixing backends.
            if (backendReady)
            {
#if defined(_WIN32)
                // Keep the original set until every PF0 program passes validation.
                // Both variants share the backend, root signature and layout self-test.
                const bool amdExt = candBackend == VulkanPolicy::D3D12NativeWmmaBackend::AmdDriverExt;
                const bool wantPf0 = amdExt && IsEnvOff(L"XEFG_WMMA_PREFETCH");
                bool selectedPf0 = false;
                const char* pfReason = "default";
                const auto preRes = [&]() {
                    if (wantPf0)
                    {
                        const auto dir = wmmaDir / (isRdna3AmdExt ? L"amd_ext_rdna3_pf0" : L"amd_ext_pf0");
                        decltype(gOverrideBlobs) pf0{};
                        for (size_t i = 0; i < pf0.size(); ++i)
                        {
                            pf0[i] = LoadDxbcFile(dir / (std::string(xefg_cuda::kLayers[i].info.program) + ".dxil"));
                            if (pf0[i].empty())
                            {
                                pfReason = "pf0_missing_or_invalid";
                                return PrecreateNativeWmmaPsos(device, gOverrideBlobs);
                            }
                        }
                        const auto candidate = PrecreateNativeWmmaPsos(device, pf0);
                        if (candidate.allSucceeded)
                        {
                            gOverrideBlobs.swap(pf0);
                            selectedPf0 = true;
                            pfReason = "validated";
                            return candidate;
                        }
                        if (candidate.deviceRemoved)
                            return candidate;
                        pfReason = "pf0_pso_failed";
                    }
                    return PrecreateNativeWmmaPsos(device, gOverrideBlobs);
                }();
                if (amdExt && preRes.allSucceeded)
                {
                    const char* mode = selectedPf0 ? "pf0" : (wantPf0 ? "pf1_fallback" : "pf1");
                    Log("wmma_prefetch", std::string("\"mode\":\"") + mode +
                        "\",\"arch\":\"" + (isRdna3AmdExt ? "rdna3" : "rdna4") +
                        "\",\"reason\":\"" + pfReason + "\"");
                }
                char msBuf[32]{};
                std::snprintf(msBuf, sizeof(msBuf), "%.1f", preRes.elapsedMs);
                if (preRes.allSucceeded)
                {
                    Log("d3d12_native_wmma_precreate",
                        "\"backend\":\"" + std::string(VulkanPolicy::D3D12NativeWmmaBackendName(candBackend)) +
                        "\",\"status\":\"ok\",\"created\":" + std::to_string(preRes.createdCount) +
                        ",\"elapsed_ms\":" + msBuf);
                }
                else
                {
                    const char* failedProg = (preRes.failedLayer >= 1 && preRes.failedLayer <= std::size(xefg_cuda::kLayers))
                        ? xefg_cuda::kLayers[preRes.failedLayer - 1].info.program
                        : "unknown";
                    Log("d3d12_native_wmma_precreate",
                        "\"backend\":\"" + std::string(VulkanPolicy::D3D12NativeWmmaBackendName(candBackend)) +
                        "\",\"status\":\"failed\",\"created\":" + std::to_string(preRes.createdCount) +
                        ",\"failed_layer\":" + std::to_string(preRes.failedLayer) +
                        ",\"program\":\"" + std::string(failedProg) +
                        "\",\"stage\":\"" + preRes.failStage +
                        "\",\"hr\":\"" + adapter_identity::Hex32(static_cast<uint32_t>(preRes.hr)) +
                        "\",\"device_removed\":" + (preRes.deviceRemoved ? "true" : "false") +
                        ",\"elapsed_ms\":" + msBuf +
                        ",\"action\":\"cascade_next\"");
                    backendReady = false;
                }
#endif
            }

            if (backendReady)
            {
                useD3D12Dot4 = true;
                nativeWmmaActive = true;
                activeNativeBackend = candBackend;
                activeAmdExtLayout = candidateLayout;
                // v17r56b: lazily load dot4 blobs ONLY when dlssg_to_xefg_ab.txt is present for hot A/B.
                std::error_code abEc;
                const auto abCfgPath = ThisModulePath().parent_path() / L"dlssg_to_xefg_ab.txt"; // same place FrameGenerator reads it
                if (std::filesystem::exists(abCfgPath, abEc))
                {
                    size_t abLoaded = 0;
                    for (size_t i = 0; i < std::size(xefg_cuda::kLayers); ++i)
                    {
                        const auto& l = xefg_cuda::kLayers[i];
                        auto b = LoadDxbcFile(wmmaDir / (std::string(l.info.program) + ".dxbc"));
                        if (b.empty())
                            b = LoadDxbcFile(wmmaDir / (std::string(l.info.kernel) + ".dxbc"));
                        if (!b.empty())
                        {
                            gAbDot4Blobs[i] = std::move(b);
                            ++abLoaded;
                        }
                    }
                    gAbDot4BlobsLoaded.store(abLoaded == std::size(xefg_cuda::kLayers), std::memory_order_release);
                }
                break;
            }

            for (auto& b : gOverrideBlobs)
                b.clear();
            loadedOverrides = 0;
        }

        const bool rdna2EnvOff = IsEnvOff(L"XEFG_RDNA2_DOT4");
        const bool rdna2Dot4OptIn = IsEnvOn(L"XEFG_RDNA2_DOT4");
        bool rdna2HybridActive = false;
        uint32_t rdna2HybridW32 = 0u;
        uint32_t rdna2HybridW64 = 0u;
        if (arch == Arch::Rdna2)
        {
            wchar_t hybEnv[512]{};
            const DWORD hybLen = GetEnvironmentVariableW(L"XEFG_RDNA2_HYBRID", hybEnv, static_cast<DWORD>(std::size(hybEnv)));
            if (hybLen > 0 && hybLen < std::size(hybEnv))
            {
                std::string hybAscii;
                hybAscii.reserve(hybLen);
                for (DWORD k = 0; k < hybLen; ++k)
                    hybAscii.push_back(static_cast<char>(hybEnv[k] & 0x7Fu));
                std::string hybErr;
                if (xefg_ab::ParseHybridLayerList(hybAscii, rdna2HybridW32, rdna2HybridW64, hybErr))
                {
                    rdna2HybridActive = true;
                }
                else
                {
                    Log("wmma_route", "\"note\":\"rdna2_hybrid_env_invalid\",\"error\":\"" + hybErr + "\"");
                }
            }
        }
        const auto dot4Mode = nativeWmmaActive
            ? VulkanPolicy::Dot4OverrideMode::None
            : VulkanPolicy::SelectD3D12Dot4OverrideMode(
                policyArch, rdna2EnvOff,
                IsEnvOn(L"XEFG_WMMA_DOT4_SPLIT"),
                IsEnvOn(L"XEFG_WMMA_DOT4_WAVE64"),
                IsEnvOff(L"XEFG_WMMA_DOT4_WAVE64"));

        if (arch == Arch::Rdna2 && rdna2EnvOff)
        {
            gArch.store(arch, std::memory_order_release);
            gReason = "rdna2_dot4_env_off";
            gState.store(State::Disabled, std::memory_order_release);
            Log("wmma_route", "\"state\":\"disabled\",\"arch\":\"rdna2_gfx103\",\"reason\":\"rdna2_dot4_env_off\"");
            reason = gReason;
            return false;
        }

        if (dot4Mode != VulkanPolicy::Dot4OverrideMode::None && !sm66Supported)
        {
            if (arch == Arch::Rdna2)
            {
                gArch.store(arch, std::memory_order_release);
                MarkUnavailable("sm_6_6_unsupported",
                    "\"arch\":\"rdna2_gfx103\",\"sm66_check\":\"" + adapter_identity::Hex16(highestShaderModel) + "\"");
                reason = gReason;
                return false;
            }
            Log("wmma_route", "\"note\":\"d3d12_dot4_skipped_sm_6_6_unsupported\",\"sm66_check\":\"" +
                adapter_identity::Hex16(highestShaderModel) + "\"");
        }
        else if (dot4Mode != VulkanPolicy::Dot4OverrideMode::None)
        {
            dot4Split = (dot4Mode == VulkanPolicy::Dot4OverrideMode::Wave32Split);
            dot4Wave64 = (dot4Mode == VulkanPolicy::Dot4OverrideMode::Wave64);
            const std::filesystem::path shaderDir = dot4Split ? (wmmaDir / L"dot4_split")
                                                  : dot4Wave64 ? (wmmaDir / L"wave64")
                                                               : wmmaDir;
            for (size_t i = 0; i < std::size(xefg_cuda::kLayers); ++i)
            {
                const auto& l = xefg_cuda::kLayers[i];
                auto blob = LoadDxbcFile(shaderDir / (std::string(l.info.program) + ".dxbc"));
                if (blob.empty())
                    blob = LoadDxbcFile(shaderDir / (std::string(l.info.kernel) + ".dxbc"));
                if (!blob.empty())
                {
                    gOverrideBlobs[i] = std::move(blob);
                    ++loadedOverrides;
                }
            }
            if (loadedOverrides == 0 && (dot4Wave64 || dot4Split))
            {
                // Fallback to base Wave32 D3D12 dot4 shaders when wave64/dot4_split subfolder is absent on disk
                // (ensures RDNA 3 iGPU always falls back to D3D12 WMMA DP4a instead of the Vulkan bridge).
                dot4Wave64 = false;
                dot4Split = false;
                for (size_t i = 0; i < std::size(xefg_cuda::kLayers); ++i)
                {
                    const auto& l = xefg_cuda::kLayers[i];
                    auto blob = LoadDxbcFile(wmmaDir / (std::string(l.info.program) + ".dxbc"));
                    if (blob.empty())
                        blob = LoadDxbcFile(wmmaDir / (std::string(l.info.kernel) + ".dxbc"));
                    if (!blob.empty())
                    {
                        gOverrideBlobs[i] = std::move(blob);
                        ++loadedOverrides;
                    }
                }
            }
            if (loadedOverrides == 0)
            {
                if (arch == Arch::Rdna2)
                {
                    gArch.store(arch, std::memory_order_release);
                    MarkUnavailable(dot4Split ? "no_rdna2_dot4_split_shaders"
                                              : (dot4Wave64 ? "no_rdna2_dot4_wave64_shaders" : "no_rdna2_dot4_shaders"),
                        "\"arch\":\"rdna2_gfx103\",\"dot4_split\":" + std::string(dot4Split ? "true" : "false") + ",\"dot4_wave64\":" + std::string(dot4Wave64 ? "true" : "false"));
                    reason = gReason;
                    return false;
                }
                dot4Wave64 = false;
            }
            else
            {
                useD3D12Dot4 = true;
            }
        }

        const bool isRdna3Igpu = VulkanPolicy::IsRdna3Igpu(probe.vendorId, probe.deviceId, probe.description, isUma);
        const bool forceRdna3IgpuVkWmma = IsEnvOn(L"XEFG_RDNA3_IGPU_VK_WMMA");
        const bool policyPreferDot4 = VulkanPolicy::PreferD3D12Dot4OverVulkanBridge(policyArch, isRdna3Igpu, forceRdna3IgpuVkWmma);
        // Priority chain (mutually exclusive):
        // 1. Native D3D12 WMMA (SM 6.10 LinAlg w64 or AMD D3D12 ext) when shaders + GPU support are ready
        // 2. RDNA 2 (always) or RDNA 3 iGPU (default, skipping Vulkan bridge) -> D3D12 dot4 / DP4a
        // 3. Otherwise D3D12->Vulkan WMMA bridge (RDNA 4 / discrete RDNA 3)
        const bool preferD3D12Dot4 = nativeWmmaActive || (arch == Arch::Rdna2) || policyPreferDot4;

        gArch.store(arch, std::memory_order_release);
        gIsRdna3Igpu.store(isRdna3Igpu, std::memory_order_release);
        gForceRdna3IgpuVkWmma.store(forceRdna3IgpuVkWmma, std::memory_order_release);
        gPreferD3D12Dot4.store(preferD3D12Dot4, std::memory_order_release);
        gNativeWmmaActive.store(nativeWmmaActive, std::memory_order_release);
        gNativeWmmaBackend.store(static_cast<uint8_t>(activeNativeBackend), std::memory_order_release);
        {
            xefg_unet_chain::RuntimeCallbacks chainCb{};
            chainCb.log = &Log;
            chainCb.retireResource = &RetireUNetResource;
            chainCb.ranAt = &xefg_dp4a_port::ReportUNetSizes;
            chainCb.takeDeepLayers = &xefg_dp4a_port::TakeDeepLayers;
            chainCb.setRootSig = &ForwardChain<&ListVtableOrig::setRootSig>;
            chainCb.setPso = &ForwardChain<&ListVtableOrig::bind>;
            chainCb.setRootTable = &ForwardChain<&ListVtableOrig::setRootTable>;
            chainCb.setRootConsts = &ForwardChain<&ListVtableOrig::setConstants>;
            chainCb.setRootCbv = &ForwardChain<&ListVtableOrig::setRootCbv>;
            chainCb.setRootSrv = &ForwardChain<&ListVtableOrig::setRootSrv>;
            chainCb.setRootUav = &ForwardChain<&ListVtableOrig::setRootUav>;
            chainCb.dispatch = &ForwardChain<&ListVtableOrig::dispatch>;
            // By the card's own number. vkd3d-proton has no driver of AMD's to give the kernels to
            if (!WineCompat::IsWineOrProton())
                chainCb.aco.chip = xefg_aco::ChipOf(probe.vendorId, probe.deviceId);
            chainCb.aco.begin = &BeginAco;
            chainCb.aco.alone = []() noexcept { return AcoAlone(gAcoLatch); };
            chainCb.aco.settled = &EndAco;
            gAcoLatch.For(luid, probe.deviceId);
            InstallAcoCompose(luid, probe.deviceId);
            const bool isNativeAmdExt = nativeWmmaActive &&
                activeNativeBackend == VulkanPolicy::D3D12NativeWmmaBackend::AmdDriverExt;
            const auto chainGpuArch = arch == Arch::Rdna4 ? xefg_unet_chain::UNetArch::Rdna4
                                    : arch == Arch::Rdna3 ? xefg_unet_chain::UNetArch::Rdna3
                                                          : xefg_unet_chain::UNetArch::None;
            const auto chainLayout = activeAmdExtLayout == AmdExtWmmaLayout::Rdna4 ? xefg_unet_chain::UNetArch::Rdna4
                                   : activeAmdExtLayout == AmdExtWmmaLayout::Rdna3 ? xefg_unet_chain::UNetArch::Rdna3
                                                                                   : xefg_unet_chain::UNetArch::None;
            const auto chainEnv = IsEnvOff(L"XEFG_NATIVE_CHAIN") ? xefg_unet_chain::UNetChainEnvMode::ForceOff
                                : IsEnvOn(L"XEFG_NATIVE_CHAIN")  ? xefg_unet_chain::UNetChainEnvMode::ForceOn
                                                                 : xefg_unet_chain::UNetChainEnvMode::Default;
            (void)gUNetChain.Install(device, wmmaDir, chainGpuArch, isNativeAmdExt, chainLayout,
                                     chainEnv, IsEnvOn(L"XEFG_NATIVE_CHAIN_VERIFY"),
                                     IsEnvOff(L"XEFG_UNET_QUAD_UPS") ? 0 : IsEnvOn(L"XEFG_UNET_QUAD_UPS") ? 1 : -1,
                                     IsEnvOff(L"XEFG_UNET_EARLY_LOADS") ? 0 : IsEnvOn(L"XEFG_UNET_EARLY_LOADS") ? 1 : -1,
                                     AcoEnv(L"XEFG_UNET_SMALL_TILES"), chainCb);
        }
        const char* dumpArchTag = arch == Arch::Rdna4 ? "rdna4"
                                : arch == Arch::Rdna3 ? "rdna3"
                                : arch == Arch::Rdna2 ? "rdna2" : "unknown";
        gDispatchDump.Initialize(device, ThisModulePath().parent_path(), dumpArchTag, Log, RetireUNetResource);
        gAmdExtLayout.store(static_cast<uint8_t>(activeAmdExtLayout), std::memory_order_release);
        gUseD3D12Dot4.store(useD3D12Dot4, std::memory_order_release);
        gDot4Split.store(dot4Split, std::memory_order_release);
        gDot4Wave64.store(dot4Wave64, std::memory_order_release);
        gRdna2Dot4OptIn.store(arch == Arch::Rdna2 && rdna2Dot4OptIn, std::memory_order_release);
        gRdna2HybridW32Mask.store(rdna2HybridActive ? rdna2HybridW32 : 0u, std::memory_order_release);
        gRdna2HybridW64Mask.store(rdna2HybridActive ? rdna2HybridW64 : 0u, std::memory_order_release);
        gRdna2HybridActive.store(rdna2HybridActive, std::memory_order_release);
        gShapeRejectLoggedMask.store(0u, std::memory_order_relaxed);
        gMaskedStock.store(0u, std::memory_order_relaxed);
        gLayerMaskFilePresent.store(false, std::memory_order_release);
        gLayerMaskLastMtime.store(0u, std::memory_order_release);
        gLayerMaskLastPollTickMs.store(0u, std::memory_order_release);
        InitWmmaLayerMasks();

        // v17r58k: lazily load wave64 blobs on RDNA 2 ONLY when dlssg_to_xefg_ab.txt or XEFG_RDNA2_HYBRID is active.
        for (auto& b : gHybridW64Blobs)
            b.clear();
        gHybridW64BlobsLoaded.store(false, std::memory_order_release);
        if (arch == Arch::Rdna2 && useD3D12Dot4)
        {
            std::error_code abEc;
            const auto abCfgPath = ThisModulePath().parent_path() / L"dlssg_to_xefg_ab.txt";
            const bool needHybridW64 = rdna2HybridActive || std::filesystem::exists(abCfgPath, abEc);
            if (needHybridW64)
            {
                const auto w64Dir = wmmaDir / L"wave64";
                std::error_code dirEc;
                if (!std::filesystem::exists(w64Dir, dirEc))
                {
                    Log("wmma_route", "\"note\":\"hybrid_w64_dir_missing\",\"dir\":\"wmma/wave64\"");
                }
                else
                {
                    size_t w64Loaded = 0;
                    for (size_t i = 0; i < std::size(xefg_cuda::kLayers); ++i)
                    {
                        const auto& l = xefg_cuda::kLayers[i];
                        auto b = LoadDxbcFile(w64Dir / (std::string(l.info.program) + ".dxbc"));
                        if (b.empty())
                            b = LoadDxbcFile(w64Dir / (std::string(l.info.kernel) + ".dxbc"));
                        if (!b.empty())
                        {
                            gHybridW64Blobs[i] = std::move(b);
                            ++w64Loaded;
                        }
                    }
                    gHybridW64BlobsLoaded.store(w64Loaded > 0u, std::memory_order_release);
                    if (w64Loaded == 0u)
                        Log("wmma_route", "\"note\":\"hybrid_w64_dir_empty\",\"dir\":\"wmma/wave64\"");
                }
            }
        }
        gOverrideLayers.store(loadedOverrides, std::memory_order_release);
        gReason.clear();
        gPsoHookAdmission.Open();
        gActive.store(true, std::memory_order_release);
        gState.store(State::Active, std::memory_order_release);

        const char* archTag = arch == Arch::Rdna4 ? "rdna4_gfx12"
                            : arch == Arch::Rdna3 ? "rdna3_gfx11"
                                                  : "rdna2_gfx103";
        Log("wmma_route",
            std::string("\"state\":\"active\",\"arch\":\"") + archTag +
            "\",\"vendor_hex\":\"0x1002\",\"device_id\":" + std::to_string(gDeviceId) +
            ",\"device_hex\":\"" + adapter_identity::Hex16(gDeviceId) +
            "\",\"gpu\":\"" + gGpuName +
            "\",\"source\":\"" + gProbeSource +
            "\",\"dxgi_spoofed\":" + (gDxgiSpoofed ? "true" : "false") +
            ",\"is_igpu\":" + (isRdna3Igpu ? "true" : "false") +
            ",\"prefer_d3d12_dot4\":" + (preferD3D12Dot4 ? "true" : "false") +
            ",\"wave_mma_tier\":" + std::to_string(gWaveMmaTier) +
            ",\"d3d12_shared_tile_overrides\":" + (useD3D12Dot4 ? "true" : "false") +
            ",\"dot4_split\":" + (dot4Split ? "true" : "false") +
            ",\"dot4_wave64\":" + (dot4Wave64 ? "true" : "false") +
            (arch == Arch::Rdna2
                ? (std::string(",\"rdna2_dot4_opt_in\":") + (rdna2Dot4OptIn ? "true" : "false") +
                   ",\"default_route\":\"" + (rdna2Dot4OptIn ? "dot4 (XEFG_RDNA2_DOT4=1)" : "stock (rdna2_default; XEFG_RDNA2_DOT4=1 to enable dot4)") + "\"")
                : std::string{}) +
            ",\"sm66_check\":\"" + adapter_identity::Hex16(highestShaderModel) + "\"" +
            ",\"override_layers\":" + std::to_string(loadedOverrides) +
            ",\"device\":\"" + how + "\"");
        reason.clear();
        return true;
    }
    catch (...)
    {
        gReason = "exception";
        gState.store(State::Unavailable, std::memory_order_release);
        reason = gReason;
        return false;
    }
}

void Disable(const char* reason) noexcept
{
    gUNetChain.Disable(reason);
    std::lock_guard lock(gMutex);
    if (gState.load(std::memory_order_acquire) != State::NotAttempted)
        return;
    gPsoHookAdmission.Close();
    try { gReason = reason ? reason : "disabled"; } catch (...) {}
    gState.store(State::Disabled, std::memory_order_release);
}

void SetActiveResolution(uint32_t width, uint32_t height) noexcept
{
    const auto rc = xefg_wmma_variant::ClassifyResolution(width, height);
    gActiveResClass.store(static_cast<uint8_t>(rc), std::memory_order_release);
}

void SetAbPairState(bool active, uint8_t routeMode, bool chainEnabled,
                    void* passUser, AbPassBeginFn beginPass, AbPassEndFn endPass,
                    uint32_t hybridW32Mask, uint32_t hybridW64Mask) noexcept
{
    gAbPairRoute.store(routeMode, std::memory_order_release);
    gAbPairChain.store(chainEnabled, std::memory_order_release);
    gAbPairW32Mask.store(hybridW32Mask, std::memory_order_release);
    gAbPairW64Mask.store(hybridW64Mask, std::memory_order_release);
    gAbPassUser.store(passUser, std::memory_order_release);
    gAbBeginPass.store(beginPass, std::memory_order_release);
    gAbEndPass.store(endPass, std::memory_order_release);
    gAbPairActive.store(active, std::memory_order_release);
}

bool CheckAbSetReadiness(uint8_t routeMode, bool chainEnabled, bool& unavailableOut, bool requireFlowScale) noexcept
{
    unavailableOut = false;
    if (requireFlowScale)
    {
        if (gFallbackFlowUpFailed.load(std::memory_order_acquire))
        {
            unavailableOut = true;
            return false;
        }
        if (!gFallbackFlowUpReady.load(std::memory_order_acquire))
            return false;
    }
    const bool nativeOn = gNativeWmmaActive.load(std::memory_order_acquire) && !gNativeDegraded.load(std::memory_order_acquire);
    if (routeMode == 0u) // Stock
        return true;
    if (routeMode == 1u) // Dot4
    {
        if (nativeOn)
        {
            if (!gAbDot4BlobsLoaded.load(std::memory_order_acquire) || gAbDot4PsoFailed.load(std::memory_order_acquire))
            {
                unavailableOut = true;
                return false;
            }
            return true;
        }
        if (!UsesD3D12Dot4Override())
        {
            unavailableOut = true;
            return false;
        }
        return true;
    }
    if (routeMode == 2u) // Native
    {
        if (!nativeOn)
        {
            unavailableOut = true;
            return false;
        }
        if (chainEnabled)
            return gUNetChain.Ready();
        return true;
    }
    if (routeMode == static_cast<uint8_t>(xefg_ab::AbRoute::Hybrid)) // Hybrid (RDNA 2 only)
    {
        if (!IsRdna2() || !UsesD3D12Dot4Override())
        {
            unavailableOut = true;
            return false;
        }
        return true;
    }
    unavailableOut = true;
    return false;
}

bool IsNvidiaLinAlgDeferred() noexcept
{
    return gNvidiaLinAlgDeferredPending.load(std::memory_order_acquire);
}

bool EnsureNvidiaLinAlgReady(ID3D12Device* device, bool* ranNowOut) noexcept
{
    if (ranNowOut)
        *ranNowOut = false;
    if (!gNvidiaLinAlgDeferredPending.load(std::memory_order_acquire))
    {
        if (gArch.load(std::memory_order_acquire) == Arch::Nvidia)
            return gState.load(std::memory_order_acquire) == State::Active;
        return true;
    }

    std::lock_guard lock(gMutex);
    if (!gNvidiaLinAlgDeferredPending.load(std::memory_order_acquire))
    {
        if (gArch.load(std::memory_order_acquire) == Arch::Nvidia)
            return gState.load(std::memory_order_acquire) == State::Active;
        return true;
    }

    if (!device)
    {
        gNvidiaDeferredMachine.Reset(VulkanPolicy::NvidiaLinAlgDeferredState::Failed);
        gNvidiaLinAlgDeferredPending.store(false, std::memory_order_release);
        gNativeWmmaActive.store(false, std::memory_order_release);
        gUseD3D12Dot4.store(false, std::memory_order_release);
        gPreferD3D12Dot4.store(false, std::memory_order_release);
        gActive.store(false, std::memory_order_release);
        gOverrideLayers.store(0u, std::memory_order_release);
        MarkUnavailable("nvidia_linalg_no_device");
        return false;
    }

    std::string owner;
    const char* how = gDeferredNvidiaHow.c_str();
    ComPtr<ID3D12Device> native;
    if (ResolveNative(device, native, owner, how))
        device = native.Get();

    const auto outcome = gNvidiaDeferredMachine.Ensure([&]() noexcept {
        try
        {
            return CompleteNvidiaLinAlgInitLocked(
                device, gDeferredNvidiaProbe, gDeferredNvidiaWmmaDir, how, /*deferred=*/true);
        }
        catch (...)
        {
            gNativeWmmaActive.store(false, std::memory_order_release);
            gUseD3D12Dot4.store(false, std::memory_order_release);
            gPreferD3D12Dot4.store(false, std::memory_order_release);
            gActive.store(false, std::memory_order_release);
            gOverrideLayers.store(0u, std::memory_order_release);
            MarkUnavailable("nvidia_linalg_deferred_exception");
            return false;
        }
    });
    gNvidiaLinAlgDeferredPending.store(false, std::memory_order_release);
    if (ranNowOut)
        *ranNowOut = outcome.ranNow;
    return outcome.ready;
}

void SetEnabled(bool enabled) noexcept
{
    // v17r122b: a caller that skipped EnsureNvidiaLinAlgReady must not turn on a route that has no shaders yet
    if (enabled && gNvidiaLinAlgDeferredPending.load(std::memory_order_acquire))
    {
        static std::atomic<bool> sLogged{false};
        if (!sLogged.exchange(true, std::memory_order_relaxed))
            Log("wmma_route", "\"state\":\"blocked\",\"reason\":\"deferred_not_ready\"");
        enabled = false;
    }
    if (gState.load(std::memory_order_acquire) == State::Active && gActive.load(std::memory_order_relaxed) == enabled)
        return;
    std::lock_guard lock(gMutex);
    if (gState.load(std::memory_order_acquire) == State::Active)
        gActive.store(enabled, std::memory_order_release);
}

bool ValidateContextBeforeInit(uint32_t outputW, uint32_t outputH) noexcept
{
    gContextShapeSupported.store(true, std::memory_order_release);
    if (gState.load(std::memory_order_acquire) != State::Active)
        return true;
    const bool backendAmdExt = gNativeWmmaActive.load(std::memory_order_acquire) &&
        gNativeWmmaBackend.load(std::memory_order_acquire) ==
            static_cast<uint8_t>(VulkanPolicy::D3D12NativeWmmaBackend::AmdDriverExt);
    if (!backendAmdExt)
        return true;
    for (size_t i = 0; i < std::size(xefg_cuda::kLayers); ++i)
    {
        if (gOverrideBlobs[i].empty())
        {
            gContextShapeSupported.store(false, std::memory_order_release);
            Log("wmma_route",
                "\"state\":\"off\",\"reason\":\"shape_unsupported\",\"layer\":" + std::to_string(i + 1u) +
                ",\"detail\":\"missing_override_blob\"");
            return false;
        }
        // Partial tiles need StockBounds (root parameter 4). Shaders from an older install (DLL updated, wmma folder
        // not) have only 4 root parameters: setting parameter 4 would be invalid, and the odd layers would fall back
        // to stock shaders under the override RS (ghosting). Keep the route off for this context instead.
        const auto& ovBlob = gOverrideBlobs[i];
        if (VulkanPolicy::DxbcRootSignatureParamCount(ovBlob.data(), ovBlob.size()) < 5)
        {
            gContextShapeSupported.store(false, std::memory_order_release);
            Log("wmma_route",
                "\"state\":\"off\",\"reason\":\"shape_unsupported\",\"layer\":" + std::to_string(i + 1u) +
                ",\"detail\":\"shaders_without_stock_bounds\"");
            return false;
        }
        if (outputW > 0u && outputH > 0u &&
            !VulkanPolicy::WmmaLayerFitsGridLimit(
                outputW, outputH, xefg_cuda::kLayers[i].tileW, xefg_cuda::kLayers[i].tileH))
        {
            gContextShapeSupported.store(false, std::memory_order_release);
            Log("wmma_route",
                "\"state\":\"off\",\"reason\":\"shape_unsupported\",\"layer\":" + std::to_string(i + 1u) +
                ",\"detail\":\"grid_limit\"");
            return false;
        }
    }
    return true;
}

bool Enabled() noexcept
{
    return gState.load(std::memory_order_acquire) == State::Active &&
        gActive.load(std::memory_order_acquire) &&
        gContextShapeSupported.load(std::memory_order_acquire);
}

bool Supported() noexcept
{
    return gState.load(std::memory_order_acquire) == State::Active;
}

bool IsRdna4() noexcept
{
    return gArch.load(std::memory_order_acquire) == Arch::Rdna4;
}

bool IsRdna2() noexcept
{
    return gArch.load(std::memory_order_acquire) == Arch::Rdna2;
}

bool HasAmdMatrixCores() noexcept
{
    const auto arch = gArch.load(std::memory_order_acquire);
    return arch == Arch::Rdna3 || arch == Arch::Rdna4;
}

bool MatrixNetworksRun() noexcept
{
    return HasAmdMatrixCores() && NativeWmmaActive() && !NativeWmmaDegraded();
}

bool IsRdna3() noexcept
{
    return gArch.load(std::memory_order_acquire) == Arch::Rdna3;
}

bool IsRdna3Igpu() noexcept
{
    return gIsRdna3Igpu.load(std::memory_order_acquire);
}

bool PrefersD3D12Dot4() noexcept
{
    return gState.load(std::memory_order_acquire) == State::Active && gPreferD3D12Dot4.load(std::memory_order_acquire);
}

bool NativeWmmaActive() noexcept
{
    return gState.load(std::memory_order_acquire) == State::Active && gNativeWmmaActive.load(std::memory_order_acquire);
}

uint8_t NativeWmmaBackend() noexcept
{
    return gNativeWmmaBackend.load(std::memory_order_acquire);
}

bool NativeWmmaDegraded() noexcept
{
    return gNativeDegraded.load(std::memory_order_acquire);
}

uint64_t NativeWmmaPsoFailures() noexcept
{
    return gNativePsoFailures.load(std::memory_order_relaxed);
}

bool UsesD3D12Dot4Override() noexcept
{
    return gState.load(std::memory_order_acquire) == State::Active && gUseD3D12Dot4.load(std::memory_order_acquire);
}

bool Dot4SplitActive() noexcept
{
    return gDot4Split.load(std::memory_order_acquire);
}

bool Dot4Wave64Active() noexcept
{
    return gDot4Wave64.load(std::memory_order_acquire);
}

bool Rdna2DefaultStockActive() noexcept
{
    return IsRdna2() && UsesD3D12Dot4Override() &&
        !gRdna2Dot4OptIn.load(std::memory_order_acquire) &&
        !gRdna2HybridActive.load(std::memory_order_acquire);
}

bool Rdna2HybridActive() noexcept
{
    return IsRdna2() && UsesD3D12Dot4Override() && gRdna2HybridActive.load(std::memory_order_acquire);
}

uint64_t MaskedStockDispatches() noexcept
{
    return gMaskedStock.load(std::memory_order_relaxed);
}

bool UNetChainReady() noexcept
{
    return gState.load(std::memory_order_acquire) == State::Active && gUNetChain.Ready();
}

bool UNetChainActive() noexcept
{
    return gState.load(std::memory_order_acquire) == State::Active && gUNetChain.Active();
}

bool UNetChainFailed() noexcept
{
    return gUNetChain.Failed();
}

bool Rdna3PerLayerForceEnv() noexcept
{
    static const bool sForce = []() noexcept {
        wchar_t buf[16]{};
        const DWORD len = GetEnvironmentVariableW(L"XEFG_RDNA3_PERLAYER", buf, static_cast<DWORD>(std::size(buf)));
        if (len > 0)
            Log("rdna3_perlayer_guard", "\"state\":\"removed\",\"env\":\"XEFG_RDNA3_PERLAYER\",\"note\":\"noop_perlayer_always_enabled\"");
        return len > 0 && len < std::size(buf) &&
            (buf[0] == L'1' || _wcsicmp(buf, L"true") == 0 || _wcsicmp(buf, L"on") == 0);
    }();
    return sForce;
}

bool UNetChainVerified() noexcept
{
    return gUNetChain.VerifiedExact();
}

uint8_t UNetChainState() noexcept
{
    return static_cast<uint8_t>(gUNetChain.InstallState());
}

uint32_t UNetChainKernelsDone() noexcept
{
    return gUNetChain.KernelsDone();
}

uint32_t UNetChainKernelsTotal() noexcept
{
    return gUNetChain.KernelsTotal();
}

void SetAcoUNet(bool on, bool byHand) noexcept
{
    const bool was = gAcoWanted.exchange(on, std::memory_order_acq_rel);
    if (byHand && on && !was)
    {
        gAcoByHand.store(true, std::memory_order_release);
        gUNetChain.TryAcoAgain();
        xefg_aco::TheVulkan().byHand.store(true, std::memory_order_release);
        xefg_aco::TheVulkan().again.store(true, std::memory_order_release);
    }
    TellAco();
}

void SetAcoUNetMeasureSuspended(bool suspended) noexcept
{
    gAcoSuspended.store(suspended, std::memory_order_release);
    TellAco();
}

void NoteAcoUNetCleanShutdown(bool deviceLost) noexcept
{
    if (deviceLost)
        return;
    gAcoLatch.End();
    gAcoComposeLatch.End();
}

bool AcoVulkanWanted() noexcept
{
    static const int env = AcoEnv(L"XEFG_ACO_UNET");
    return env >= 0 ? env != 0 : gAcoWanted.load(std::memory_order_acquire);
}

bool AcoVulkanTest() noexcept
{
    return GetEnvironmentVariableW(L"XEFG_ACO_VULKAN_TEST", nullptr, 0) != 0;
}

void BeginAcoVulkan(const LUID& adapter, uint32_t deviceId, const char* whyNot) noexcept
{
    auto& side = xefg_aco::TheVulkan();
    gAcoVulkanLatch.For(adapter, deviceId);
    side.why.store(whyNot, std::memory_order_release);
    side.here.store(true, std::memory_order_release);
    TellAco();
}

bool AcoVulkanHere() noexcept
{
    const auto& side = xefg_aco::TheVulkan();
    const char* const why = side.why.load(std::memory_order_acquire);
    return side.here.load(std::memory_order_acquire) && !(why && (std::string_view(why) == "driver" || std::string_view(why) == "card"));
}

bool ArmAcoVulkan() noexcept
{
    return gAcoVulkanLatch.Begin(IsEnvOn(L"XEFG_ACO_UNET_FORCE") || xefg_aco::TheVulkan().byHand.exchange(false, std::memory_order_acq_rel));
}

void DisarmAcoVulkan() noexcept
{
    gAcoVulkanLatch.End();
}

void SetAcoCompose(bool on, bool byHand) noexcept
{
    const bool was = gAcoComposeWanted.exchange(on, std::memory_order_acq_rel);
    if (byHand && on && !was)
    {
        gAcoComposeByHand.store(true, std::memory_order_release);
        xefg_aco::TheCompose().Again();
    }
    TellAcoCompose();
}

void SetAcoComposeMeasureSuspended(bool suspended) noexcept
{
    gAcoComposeSuspended.store(suspended, std::memory_order_release);
    TellAcoCompose();
}

static std::string AcoPercent(float gain)
{
    char text[32];
    std::snprintf(text, sizeof(text), "%.1f %%", 100.0 * static_cast<double>(gain));
    return text;
}

std::string AcoComposeStatus()
{
    using xefg_aco::Refusal;
    using xefg_aco::Stage;
    const auto s = xefg_aco::TheCompose().Is();
    if (s.stage != Stage::Off && s.stage != Stage::Refused && gUNetChain.Aco().stage != Stage::On)
        return "off: it needs the network by ACO's kernels, and those don't run now";
    switch (s.stage)
    {
    case Stage::Off:       return "off";
    case Stage::Waiting:   return "waiting for the composition of Direct3D 12. It doesn't go with Cleaner UI, Sharper motion, the smaller network or an output of 16 bits";
    case Stage::Making:    return "getting ready";
    case Stage::Comparing: return "not used yet: comparing its picture, piece " + std::to_string((std::min)(s.done + 1, int(s.of))) + " of " + std::to_string(s.of);
    case Stage::Measuring: return "measuring both, for about 10 seconds. The frame rate is lower until then";
    case Stage::On:        return s.gain > 0.0f ? "on, takes " + AcoPercent(s.gain) + " less time than the two apart" : "on, not timed";
    case Stage::Slower:    return "off: the two apart are as fast on this card";
    case Stage::NoTimes:   return "off: this card gave no times";
    case Stage::Refused:   break;
    }
    switch (s.refusal)
    {
    case Refusal::Card:        return "off: no kernel for this card";
    case Refusal::Files:       return "off: aco_unet.bin is missing or damaged";
    case Refusal::Crashed:     return "off: the last game crashed with it. Untick and tick it to try again";
    case Refusal::Driver:      return "off: AMD's driver doesn't take the kernel";
    case Refusal::Memory:      return "off: not enough graphics memory";
    case Refusal::Clock:       return "off: the comparison didn't come back";
    case Refusal::Different:   return "off: it didn't give the same picture. Please send the log";
    case Refusal::Composition: return "off: XeFG's composition isn't the one that it goes with. Please send the log";
    case Refusal::None:        break;
    }
    return "off";
}

std::string AcoUNetStatus()
{
    using xefg_aco::Refusal;
    using xefg_aco::Stage;
    const auto& vulkan = xefg_aco::TheVulkan();
    const bool byVulkan = vulkan.here.load(std::memory_order_acquire);
    const auto s = byVulkan ? vulkan.Is() : gUNetChain.Aco();
    if (byVulkan && s.stage != Stage::Off)
    {
        if (const char* const why = vulkan.why.load(std::memory_order_acquire))
            return "off: " + std::string(VulkanPolicy::DescribeAcoOnVulkan(why));
        if (s.stage == Stage::Waiting)
            return "waiting for the first frames of the XMX model";
    }
    switch (s.stage)
    {
    case Stage::Off:       return "off";
    case Stage::Waiting:   return !HasAmdMatrixCores() ? "off: only for RX 7000 and RX 9000" : UNetChainReady() ? "waiting for the first frames" :
        NativeWmmaActive() ? "off: the U-Net's own chain doesn't run" : "off: this card doesn't run the networks by Direct3D 12's matrix cores";
    case Stage::Making:    return "getting ready, " + std::to_string(s.done) + " of " + std::to_string(s.of);
    case Stage::Comparing: return "not used yet: comparing its picture, step " + std::to_string((std::min)(s.done + 1, int(s.of))) + " of " + std::to_string(s.of);
    case Stage::Measuring: return "measuring both, for about 10 seconds";
    case Stage::On:        return (s.gain > 0.0f ? "on, same image, takes " + AcoPercent(s.gain) + " less time" : std::string("on, same image, not timed")) +
        (s.done ? ", " + std::to_string(s.done) + (s.done == 1u ? " layer" : " layers") + " row by row" : "");
    case Stage::Slower:    return "off: the ordinary kernels are as fast on this card";
    case Stage::NoTimes:   return "off: this card gave no times";
    case Stage::Refused:   break;
    }
    switch (s.refusal)
    {
    case Refusal::Card:      return "off: no kernels for this card";
    case Refusal::Files:     return "off: aco_unet.bin is missing or damaged";
    case Refusal::Crashed:   return "off: the last game crashed with it. Untick and tick it to try again";
    case Refusal::Driver:    return "off: AMD's driver doesn't take the kernels";
    case Refusal::Memory:    return "off: not enough graphics memory";
    case Refusal::Clock:     return "off: the comparison didn't come back";
    case Refusal::Different: return "off: it didn't give the same picture. Please send the log";
    case Refusal::Composition:
    case Refusal::None:      break;
    }
    return "off";
}

void SetRetireResourceCallback(RetireResourceFn fn) noexcept
{
    gRetireResourceFn.store(fn, std::memory_order_release);
}

void InvalidateShareFlows(xefgd_handle_t context) noexcept
{
    std::lock_guard lock(gShareFlowsMutex);
    if (!context || gShareFlowsCache.contextKey == reinterpret_cast<uintptr_t>(context))
        gShareFlowsCache.Invalidate();
}

void OnContextDestroyed(xefgd_handle_t context) noexcept
{
    InvalidateShareFlows(context);
    gUNetChain.OnContextDestroyed(context);
    gDispatchDump.OnContextReset();
    std::vector<PaddedSplatPair> toRelease;
    {
        std::lock_guard lock(gPaddedSplatMutex);
        PruneOrphanedPaddedSplatsLocked(toRelease);
        if (!toRelease.empty())
            RecomputePaddedSplatReadyMaskLocked();
    }
    DetachAndReleasePaddedSplatPairs(toRelease);
}

void OnCreateProviderComputePsoForDump(const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc, REFIID iid, void* stockPsoObj) noexcept
{
    if (!desc || !stockPsoObj || !desc->CS.pShaderBytecode || desc->CS.BytecodeLength == 0)
        return;
    try
    {
        ComPtr<ID3D12PipelineState> stockPso;
        if (iid == __uuidof(ID3D12PipelineState))
        {
            stockPso = static_cast<ID3D12PipelineState*>(stockPsoObj);
        }
        else
        {
            auto* unk = static_cast<IUnknown*>(stockPsoObj);
            if (FAILED(unk->QueryInterface(IID_PPV_ARGS(&stockPso))) || !stockPso)
                return;
        }
        if (gDispatchDump.IsEnabled())
            gDispatchDump.TagProviderPso(stockPso.Get(), desc);

        // v17r57c: intern static pass name for every XeFG compute PSO at creation time (off render thread).
        const char* preferredName = nullptr;
        const auto flowKind = FallbackFlowScale::ClassifyShader(desc->CS.pShaderBytecode, desc->CS.BytecodeLength);
        if (flowKind == FallbackFlowScale::ShaderKind::CoarseIn)
            preferredName = "CoarseIn";
        else if (flowKind == FallbackFlowScale::ShaderKind::RefineIn)
            preferredName = "RefineIn";
        else if (flowKind == FallbackFlowScale::ShaderKind::FlowUp)
            preferredName = "FlowUp";
        else if (MatchesKnownLayerSize(desc->CS.BytecodeLength))
        {
            sha256_util::Digest digest{};
            if (sha256_util::Compute(desc->CS.pShaderBytecode, desc->CS.BytecodeLength, digest))
            {
                const uint8_t layerIdx = xefg_cuda::LayerForSha256(sha256_util::LowerHex(digest));
                if (layerIdx > 0 && layerIdx <= std::size(xefg_cuda::kLayers))
                    preferredName = xefg_cuda::kLayers[layerIdx - 1].info.program;
            }
        }
        const uint64_t fnv = FallbackFlowScale::Fnv1a64(desc->CS.pShaderBytecode, desc->CS.BytecodeLength);
        uint16_t nameIdx = xefg_ab::PassNameTable::kInvalidIndex;
        {
            std::lock_guard lock(gPassNameMutex);
            nameIdx = gPassNameTable.Intern(fnv, static_cast<uint32_t>(desc->CS.BytecodeLength), preferredName);
        }
        if (nameIdx != xefg_ab::PassNameTable::kInvalidIndex)
            (void)stockPso->SetPrivateData(kPassNameIndex, sizeof(nameIdx), &nameIdx);
    }
    catch (...)
    {
    }
}

const char* LookupPassName(ID3D12PipelineState* pso) noexcept
{
    if (!pso)
        return nullptr;
    uint16_t nameIdx = xefg_ab::PassNameTable::kInvalidIndex;
    UINT nameSz = sizeof(nameIdx);
    if (SUCCEEDED(pso->GetPrivateData(kPassNameIndex, &nameSz, &nameIdx)) && nameSz == sizeof(nameIdx))
        return gPassNameTable.NameAt(nameIdx);
    return nullptr;
}

void TagPassName(ID3D12PipelineState* pso, uint64_t fnv, uint32_t byteSize, const char* preferredName) noexcept
{
    if (!pso)
        return;
    try
    {
        uint16_t nameIdx = xefg_ab::PassNameTable::kInvalidIndex;
        {
            std::lock_guard lock(gPassNameMutex);
            nameIdx = gPassNameTable.Intern(fnv, byteSize, preferredName);
        }
        if (nameIdx != xefg_ab::PassNameTable::kInvalidIndex)
            (void)pso->SetPrivateData(kPassNameIndex, sizeof(nameIdx), &nameIdx);
    }
    catch (...)
    {
    }
}

void ResetRsOverrideStats() noexcept
{
    gRsOverrideApplied.store(0, std::memory_order_relaxed);
    gRsOverrideSkippedRouteOff.store(0, std::memory_order_relaxed);
    gDot4TaggedLayers.store(0, std::memory_order_relaxed);
}

RsOverrideStats GetRsOverrideStats() noexcept
{
    return RsOverrideStats{
        gRsOverrideApplied.load(std::memory_order_relaxed),
        gRsOverrideSkippedRouteOff.load(std::memory_order_relaxed)
    };
}

uint64_t GetDot4TaggedLayerCount() noexcept
{
    return gDot4TaggedLayers.load(std::memory_order_relaxed);
}

bool TryCreateOverrideRootSignature(ID3D12Device* device, UINT nodeMask, const void* blob, SIZE_T blobBytes,
                                    REFIID iid, void** out, CreateRootSigFn origCreate,
                                    const void** usedBlob, SIZE_T* usedBytes) noexcept
{
    if (usedBlob)
        *usedBlob = blob;
    if (usedBytes)
        *usedBytes = blobBytes;
    ShutdownAdmission::Guard psoGuard(gPsoHookAdmission);
    const bool nativeActive = NativeWmmaActive();
    const bool backendAmdExt =
        NativeWmmaBackend() == static_cast<uint8_t>(VulkanPolicy::D3D12NativeWmmaBackend::AmdDriverExt);
    if (!psoGuard || !nativeActive || !backendAmdExt)
        return false;
    if (!device || !blob || !out || !origCreate || !MatchesKnownLayerSize(blobBytes))
        return false;
    try
    {
        sha256_util::Digest digest{};
        if (!sha256_util::Compute(blob, blobBytes, digest))
            return false;
        const uint8_t layerIdx = xefg_cuda::LayerForSha256(sha256_util::LowerHex(digest));
        if (!layerIdx || layerIdx > std::size(xefg_cuda::kLayers))
            return false;
        const bool routeEnabled = Enabled();
        if (!VulkanPolicy::ShouldOverrideRootSignature(nativeActive, backendAmdExt, routeEnabled, layerIdx))
        {
            if (!routeEnabled)
                gRsOverrideSkippedRouteOff.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        const auto& ovBlob = gOverrideBlobs[layerIdx - 1];
        if (ovBlob.empty())
            return false;
        const HRESULT hr = origCreate(device, nodeMask, ovBlob.data(), ovBlob.size(), iid, out);
        if (SUCCEEDED(hr) && *out)
        {
            if (usedBlob)
                *usedBlob = ovBlob.data();
            if (usedBytes)
                *usedBytes = ovBlob.size();
            gRsOverrideApplied.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        const uint64_t fails = gNativePsoFailures.fetch_add(1, std::memory_order_relaxed) + 1;
        const bool skipVkBridge = gIsRdna3Igpu.load(std::memory_order_acquire) && !gForceRdna3IgpuVkWmma.load(std::memory_order_acquire);
        gNativeDegraded.store(true, std::memory_order_release);
        gNativeWmmaActive.store(false, std::memory_order_release);
        gUseD3D12Dot4.store(false, std::memory_order_release);
        gPreferD3D12Dot4.store(skipVkBridge, std::memory_order_release);
        Log("d3d12_amd_ext_rs_fail",
            "\"layer\":" + std::to_string(layerIdx) +
            ",\"program\":\"" + std::string(xefg_cuda::kLayers[layerIdx - 1].info.program) +
            "\",\"hr\":\"" + adapter_identity::Hex32(static_cast<uint32_t>(hr)) +
            "\",\"failures\":" + std::to_string(fails) +
            ",\"state\":\"native_degraded\",\"fallback\":\"" + (skipVkBridge ? "stock_dp4a_skip_vk_bridge" : "vulkan_bridge") + "\"");
    }
    catch (...)
    {
    }
    return false;
}

void OnCreateComputePipelineState(ID3D12Device* device, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc,
                                  REFIID iid, void* stockPsoObj, CreateComputePsoFn origCreate) noexcept
{
    ShutdownAdmission::Guard psoGuard(gPsoHookAdmission);
    if (!psoGuard || !Enabled() || !UsesD3D12Dot4Override() || !device || !desc || !stockPsoObj || !origCreate)
        return;
    if (!desc->CS.pShaderBytecode || !MatchesKnownLayerSize(desc->CS.BytecodeLength))
        return;
    try
    {
        sha256_util::Digest digest{};
        if (!sha256_util::Compute(desc->CS.pShaderBytecode, desc->CS.BytecodeLength, digest))
            return;
        const uint8_t layerIdx = xefg_cuda::LayerForSha256(sha256_util::LowerHex(digest));
        if (!layerIdx || layerIdx > std::size(xefg_cuda::kLayers))
            return;
        const auto curArch = gArch.load(std::memory_order_acquire);
        const auto policyArch =
            curArch == Arch::Rdna4 ? VulkanPolicy::AmdArch::Rdna4
          : curArch == Arch::Rdna3 ? VulkanPolicy::AmdArch::Rdna3
          : curArch == Arch::Rdna2 ? VulkanPolicy::AmdArch::Rdna2
                                   : VulkanPolicy::AmdArch::Unknown;
        const auto resClass = static_cast<xefg_wmma_variant::ResClass>(gActiveResClass.load(std::memory_order_acquire));
        const auto selectedVariant = xefg_wmma_variant::SelectVariant(
            policyArch, xefg_cuda::kLayers[layerIdx - 1].info.program, resClass);
        (void)selectedVariant; // Production table is empty in v17r54 (Default); populated from layer_bench_<arch>.tsv in v17r55+.
        const auto& blob = gOverrideBlobs[layerIdx - 1];
        if (blob.empty())
            return;

        ComPtr<ID3D12PipelineState> stockPso;
        if (iid == __uuidof(ID3D12PipelineState))
        {
            stockPso = static_cast<ID3D12PipelineState*>(stockPsoObj);
        }
        else
        {
            auto* unk = static_cast<IUnknown*>(stockPsoObj);
            if (FAILED(unk->QueryInterface(IID_PPV_ARGS(&stockPso))) || !stockPso)
                return;
        }

        D3D12_COMPUTE_PIPELINE_STATE_DESC ovDesc = *desc;
        ovDesc.CS.pShaderBytecode = blob.data();
        ovDesc.CS.BytecodeLength = blob.size();
        ovDesc.CachedPSO = {};
        ComPtr<ID3D12PipelineState> ovPso;
        static const bool sForceNativeDegradedTest = IsEnvOn(L"XEFG_TEST_FORCE_NATIVE_DEGRADED");
        const HRESULT ovHr = (sForceNativeDegradedTest && gNativeWmmaActive.load(std::memory_order_acquire))
            ? E_FAIL
            : origCreate(device, &ovDesc, IID_PPV_ARGS(&ovPso));
        if (FAILED(ovHr) || !ovPso)
        {
            if (gNativeWmmaActive.load(std::memory_order_acquire))
            {
                const uint64_t fails = gNativePsoFailures.fetch_add(1, std::memory_order_relaxed) + 1;
                const bool skipVkBridge = gIsRdna3Igpu.load(std::memory_order_acquire) && !gForceRdna3IgpuVkWmma.load(std::memory_order_acquire);
                gNativeDegraded.store(true, std::memory_order_release);
                gNativeWmmaActive.store(false, std::memory_order_release);
                gUseD3D12Dot4.store(false, std::memory_order_release);
                gPreferD3D12Dot4.store(skipVkBridge, std::memory_order_release);
                Log("d3d12_native_wmma_pso_fail",
                    "\"layer\":" + std::to_string(layerIdx) +
                    ",\"program\":\"" + std::string(xefg_cuda::kLayers[layerIdx - 1].info.program) +
                    "\",\"hr\":\"" + adapter_identity::Hex32(static_cast<uint32_t>(ovHr)) +
                    "\",\"failures\":" + std::to_string(fails) +
                    ",\"state\":\"native_degraded\",\"fallback\":\"" + (skipVkBridge ? "stock_dp4a_skip_vk_bridge" : "vulkan_bridge") + "\"");
            }
            return;
        }

        if (SUCCEEDED(ovPso->SetPrivateData(kDot4Layer, sizeof(layerIdx), &layerIdx)) &&
            SUCCEEDED(stockPso->SetPrivateDataInterface(kDot4Override, ovPso.Get())))
            gDot4TaggedLayers.fetch_add(1u, std::memory_order_relaxed);

        // v17r56b: pre-create dot4Pso eagerly on the same RS when A/B dot4 blobs were loaded.
        // Failure only marks dot4 A/B unavailable — NEVER triggers gNativeDegraded.
        if (gAbDot4BlobsLoaded.load(std::memory_order_acquire) && !gAbDot4PsoFailed.load(std::memory_order_acquire))
        {
            const auto& d4Blob = gAbDot4Blobs[layerIdx - 1];
            if (!d4Blob.empty())
            {
                D3D12_COMPUTE_PIPELINE_STATE_DESC d4Desc = *desc;
                d4Desc.CS.pShaderBytecode = d4Blob.data();
                d4Desc.CS.BytecodeLength = d4Blob.size();
                d4Desc.CachedPSO = {};
                ComPtr<ID3D12PipelineState> d4Pso;
                if (SUCCEEDED(origCreate(device, &d4Desc, IID_PPV_ARGS(&d4Pso))) && d4Pso)
                    (void)stockPso->SetPrivateDataInterface(kAbDot4PsoOverride, d4Pso.Get());
                else
                    gAbDot4PsoFailed.store(true, std::memory_order_release);
            }
        }
        // v17r58k: secondary wave64 PSO on the same 3-param RS for RDNA 2 hybrid route.
        if (gHybridW64BlobsLoaded.load(std::memory_order_acquire))
        {
            const auto& w64Blob = gHybridW64Blobs[layerIdx - 1];
            if (!w64Blob.empty())
            {
                D3D12_COMPUTE_PIPELINE_STATE_DESC w64Desc = *desc;
                w64Desc.CS.pShaderBytecode = w64Blob.data();
                w64Desc.CS.BytecodeLength = w64Blob.size();
                w64Desc.CachedPSO = {};
                ComPtr<ID3D12PipelineState> w64Pso;
                if (SUCCEEDED(origCreate(device, &w64Desc, IID_PPV_ARGS(&w64Pso))) && w64Pso)
                    (void)stockPso->SetPrivateDataInterface(kHybridW64PsoOverride, w64Pso.Get());
            }
        }
    }
    catch (...)
    {
    }
}

void ResetFallbackFlowShaderSetLog() noexcept
{
    gFallbackFlowShaderSetLogged.store(false, std::memory_order_release);
}

void InitPaddedSplatPrograms(const std::filesystem::path& programsRoot) noexcept
{
    try
    {
        auto stdDxil = xess_payload::LoadPaddedSplatDxil(programsRoot, /*inverted=*/false);
        auto invDxil = xess_payload::LoadPaddedSplatDxil(programsRoot, /*inverted=*/true);
        std::lock_guard lock(gPaddedSplatMutex);
        gPaddedSplatStdDxil = std::move(stdDxil);
        gPaddedSplatInvDxil = std::move(invDxil);
    }
    catch (...)
    {
    }
}

bool PaddedSplatReady() noexcept
{
    const uint32_t ready = gPaddedSplatReadyMask.load(std::memory_order_acquire);
    const uint32_t failed = gPaddedSplatFailedMask.load(std::memory_order_acquire);
    return (ready & ~failed) != 0u;
}

bool PaddedSplatReadyFor(int32_t model) noexcept
{
    const uint32_t ready = gPaddedSplatReadyMask.load(std::memory_order_acquire);
    const uint32_t failed = gPaddedSplatFailedMask.load(std::memory_order_acquire);
    return xefg_splat_policy::PaddedSplatReadyForModel(ready & ~failed, model);
}

ID3D12PipelineState* PaddedSplatReplacementFor(ID3D12PipelineState* pso) noexcept
{
    if (!pso)
        return nullptr;
    ID3D12PipelineState* ov = nullptr;
    UINT ovSize = sizeof(ov);
    if (FAILED(pso->GetPrivateData(kSplatPaddedOverride, &ovSize, &ov)) || ovSize != sizeof(ov) || !ov)
        return nullptr;
    // stockPso retains its own strong ref via SetPrivateDataInterface; release the transient ref from GetPrivateData.
    ov->Release();
    return ov;
}

// P3 (upstream FakeMichau NetworkPort::Release(device)): release padded splat PSO pairs belonging
// to `device` so Vulkan/D3D12 pipeline objects cannot outlive the device even if stockPso stays alive.
void ReleasePaddedSplats(ID3D12Device* device) noexcept
{
    std::vector<PaddedSplatPair> toRelease;
    const uintptr_t targetDev = reinterpret_cast<uintptr_t>(device);
    {
        std::lock_guard lock(gPaddedSplatMutex);
        for (auto it = gPaddedSplats.begin(); it != gPaddedSplats.end(); )
        {
            ComPtr<ID3D12Device> owner;
            uintptr_t ownerDev = 0u;
            if (it->stock && SUCCEEDED(it->stock->GetDevice(IID_PPV_ARGS(&owner))) && owner)
                ownerDev = reinterpret_cast<uintptr_t>(owner.Get());
            if (xefg_splat_policy::ShouldReleasePaddedSplatEntry(
                    reinterpret_cast<uintptr_t>(it->device), ownerDev, targetDev))
            {
                toRelease.push_back(std::move(*it));
                it = gPaddedSplats.erase(it);
            }
            else
            {
                ++it;
            }
        }
        if (!toRelease.empty())
        {
            RecomputePaddedSplatReadyMaskLocked();
            if (xefg_splat_policy::ShouldResetPaddedSplatFailedMask(gPaddedSplats.size(), toRelease.size()))
                gPaddedSplatFailedMask.store(0u, std::memory_order_release);
        }
    }
    DetachAndReleasePaddedSplatPairs(toRelease);
}

bool FallbackFlowUpReady() noexcept
{
    return gFallbackFlowUpReady.load(std::memory_order_acquire) &&
        !gFallbackFlowUpFailed.load(std::memory_order_acquire);
}

bool FallbackFlowUpFailed() noexcept
{
    return gFallbackFlowUpFailed.load(std::memory_order_acquire);
}

bool ShareFlowsOff() noexcept
{
    std::lock_guard lock(gShareFlowsMutex);
    return gShareFlowsOff;
}

static void OnCreateSplatPipelineState(ID3D12Device* device, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc,
                                       REFIID iid, void* stockPsoObj, CreateComputePsoFn origCreate) noexcept
{
    if (!device || !desc || !stockPsoObj || !origCreate || !desc->CS.pShaderBytecode || desc->CS.BytecodeLength == 0)
        return;
    const size_t len = desc->CS.BytecodeLength;
    const bool isNativeSize = xefg_splat_policy::IsKnownSplatByteSize(len);
    // Avoid hashing large non-splat compute shaders; splat_motion_aware DXIL is ~4-10 KB.
    if (!isNativeSize && len > 16384u)
        return;
    try
    {
        sha256_util::Digest digest{};
        if (!sha256_util::Compute(desc->CS.pShaderBytecode, len, digest))
            return;
        const std::string hash = sha256_util::LowerHex(digest);
        auto kind = xefg_splat_policy::ClassifyNativeSplat(len, hash);
        bool fromReplacement = false;
        if (kind == xefg_splat_policy::SplatKind::None)
        {
            kind = xefg_splat_policy::ReplacedSplatKindForSha256(hash);
            fromReplacement = (kind != xefg_splat_policy::SplatKind::None);
        }
        if (xefg_splat_policy::IsModel18InvertedSplat(static_cast<const uint8_t*>(desc->CS.pShaderBytecode), len))
            kind = xefg_splat_policy::SplatKind::Native4004;
        if (kind == xefg_splat_policy::SplatKind::None && !isNativeSize)
            return;

        {
            const std::string key = std::to_string(len) + ":" + hash;
            std::lock_guard lock(gPaddedSplatMutex);
            if (gLoggedPsoSplats.insert(key).second)
            {
                Log("splat_shader",
                    "\"source\":\"create_pso\",\"bytes\":" + std::to_string(len) +
                    ",\"sha256\":\"" + hash +
                    "\",\"kind\":\"" + xefg_splat_policy::SplatKindName(kind) +
                    "\",\"from_replacement\":" + (fromReplacement ? "true" : "false"));
            }
        }

        const uint32_t kindBit = xefg_splat_policy::SplatKindBit(kind);
        if (kind == xefg_splat_policy::SplatKind::None || (gPaddedSplatFailedMask.load(std::memory_order_acquire) & kindBit) != 0u)
            return;

        const void* padBytes = nullptr;
        size_t padSize = 0;
        std::vector<unsigned char> dxilCopy;
        if (kind == xefg_splat_policy::SplatKind::Native4000)
        {
            padBytes = XeFGSplatPadded;
            padSize = sizeof(XeFGSplatPadded);
        }
        else if (kind == xefg_splat_policy::SplatKind::Native4004)
        {
            padBytes = XeFGSplatPaddedInverted;
            padSize = sizeof(XeFGSplatPaddedInverted);
        }
        else
        {
            std::lock_guard lock(gPaddedSplatMutex);
            dxilCopy = (kind == xefg_splat_policy::SplatKind::MotionAwareInverted)
                ? gPaddedSplatInvDxil : gPaddedSplatStdDxil;
            if (!dxilCopy.empty())
            {
                padBytes = dxilCopy.data();
                padSize = dxilCopy.size();
            }
        }
        if (!padBytes || padSize == 0)
            return;

        ComPtr<ID3D12PipelineState> stockPso;
        if (iid == __uuidof(ID3D12PipelineState))
            stockPso = static_cast<ID3D12PipelineState*>(stockPsoObj);
        else
        {
            auto* unk = static_cast<IUnknown*>(stockPsoObj);
            if (FAILED(unk->QueryInterface(IID_PPV_ARGS(&stockPso))) || !stockPso)
                return;
        }

        D3D12_COMPUTE_PIPELINE_STATE_DESC ovDesc = *desc;
        ovDesc.CS.pShaderBytecode = padBytes;
        ovDesc.CS.BytecodeLength = padSize;
        ovDesc.CachedPSO = {};
        ComPtr<ID3D12PipelineState> ovPso;
        const HRESULT ovHr = origCreate(device, &ovDesc, IID_PPV_ARGS(&ovPso));
        if (SUCCEEDED(ovHr) && ovPso)
        {
            if (SUCCEEDED(stockPso->SetPrivateDataInterface(kSplatPaddedOverride, ovPso.Get())))
            {
                std::vector<PaddedSplatPair> toRelease;
                {
                    std::lock_guard lock(gPaddedSplatMutex);
                    PruneOrphanedPaddedSplatsLocked(toRelease);
                    bool updated = false;
                    for (auto& existing : gPaddedSplats)
                    {
                        if (existing.stock.Get() == stockPso.Get())
                        {
                            existing.device = device;
                            existing.padded = ovPso;
                            existing.kindBit = kindBit;
                            updated = true;
                            break;
                        }
                    }
                    if (!updated)
                        gPaddedSplats.push_back({ device, stockPso, ovPso, kindBit });
                    RecomputePaddedSplatReadyMaskLocked();
                }
                DetachAndReleasePaddedSplatPairs(toRelease);
            }
        }
        else
        {
            gPaddedSplatFailedMask.fetch_or(kindBit, std::memory_order_release);
            Log("splat_padded", "\"state\":\"failed\",\"kind\":\"" +
                std::string(xefg_splat_policy::SplatKindName(kind)) +
                "\",\"hr\":\"" + adapter_identity::Hex32(static_cast<uint32_t>(ovHr)) + "\"");
        }
    }
    catch (...)
    {
    }
}

void OnCreateFallbackFlowPipelineState(ID3D12Device* device, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc,
                                       REFIID iid, void* stockPsoObj, CreateComputePsoFn origCreate) noexcept
{
    if (!device || !desc || !stockPsoObj || !origCreate || !desc->CS.pShaderBytecode)
        return;
    OnCreateSplatPipelineState(device, desc, iid, stockPsoObj, origCreate);
    if (!FallbackFlowScale::MatchesKnownShaderSize(desc->CS.BytecodeLength))
        return;
    const auto kind = FallbackFlowScale::ClassifyShader(desc->CS.pShaderBytecode, desc->CS.BytecodeLength);
    if (kind == FallbackFlowScale::ShaderKind::None)
        return;
    if ((kind == FallbackFlowScale::ShaderKind::CoarseIn || kind == FallbackFlowScale::ShaderKind::RefineIn) &&
        !gFallbackFlowShaderSetLogged.exchange(true, std::memory_order_acq_rel))
    {
        const bool amdSet = (desc->CS.BytecodeLength == 6468u || desc->CS.BytecodeLength == 16432u);
        Log("XeFG flow-net shader set:", amdSet ? "AMD (6468/16432)" : "generic (7004/18264)");
    }
    try
    {
        ComPtr<ID3D12PipelineState> stockPso;
        if (iid == __uuidof(ID3D12PipelineState))
        {
            stockPso = static_cast<ID3D12PipelineState*>(stockPsoObj);
        }
        else
        {
            auto* unk = static_cast<IUnknown*>(stockPsoObj);
            if (FAILED(unk->QueryInterface(IID_PPV_ARGS(&stockPso))) || !stockPso)
                return;
        }

        const uint8_t kindByte = static_cast<uint8_t>(kind);
        (void)stockPso->SetPrivateData(kFallbackFlowKind, sizeof(kindByte), &kindByte);

        if (kind == FallbackFlowScale::ShaderKind::FlowUp && !gFallbackFlowUpFailed.load(std::memory_order_acquire))
        {
            D3D12_COMPUTE_PIPELINE_STATE_DESC ovDesc = *desc;
            ovDesc.CS.pShaderBytecode = XeFGFlowUp;
            ovDesc.CS.BytecodeLength = sizeof(XeFGFlowUp);
            ovDesc.CachedPSO = {};
            ComPtr<ID3D12PipelineState> ovPso;
            const HRESULT ovHr = origCreate(device, &ovDesc, IID_PPV_ARGS(&ovPso));
            if (SUCCEEDED(ovHr) && ovPso)
            {
                if (SUCCEEDED(stockPso->SetPrivateDataInterface(kFallbackFlowUpOverride, ovPso.Get())))
                    gFallbackFlowUpReady.store(true, std::memory_order_release);
            }
            else
            {
                gFallbackFlowUpFailed.store(true, std::memory_order_release);
                Log("fallback_flow_scale", "\"state\":\"failed\",\"hr\":\"" + adapter_identity::Hex32(static_cast<uint32_t>(ovHr)) + "\"");
            }
        }
    }
    catch (...)
    {
    }
}

// Report each new failure at its first Execute, even when a short-lived context
// ends before FrameGenerator's periodic route report.
enum class MissedDispatch { Unseen, Untagged, MissingPso, RejectedShape, Degraded, ExecuteError, Count };
static const char* ReportMissedDispatch(MissedDispatch reason)
{
    static constexpr std::array names{"no_dispatch_on_recording_list", "no_tagged_layer_dispatch",
        "replacement_pso_missing", "dispatch_shape_rejected", "native_degraded", "xefg_execute_not_success"};
    static_assert(names.size() == static_cast<size_t>(MissedDispatch::Count));
    static std::array<std::atomic<bool>, names.size()> logged{};
    const auto i = static_cast<size_t>(reason);
    if (!logged[i].load(std::memory_order_relaxed) && !logged[i].exchange(true, std::memory_order_relaxed))
        Log("wmma_override_skipped", names[i]);
    return names[i];
}

// A distinct thunk per class also preserves forwarding if an overlay copies an
// already patched vtable. The original slot is immutable after publication.
template<size_t I>
static auto RecordingThunks()
{
    return std::array{
        reinterpret_cast<void*>(&HookReset<I>),
        reinterpret_cast<void*>(&HookClear<I>),
        reinterpret_cast<void*>(&HookDispatch<I>),
        reinterpret_cast<void*>(&HookBind<I>),
        reinterpret_cast<void*>(&HookBundle<I>),
        reinterpret_cast<void*>(&HookSetComputeRootSignature<I>),
        reinterpret_cast<void*>(&HookSetComputeRootDescriptorTable<I>),
        reinterpret_cast<void*>(&HookSetComputeRoot32BitConstant<I>),
        reinterpret_cast<void*>(&HookSetComputeRoot32BitConstants<I>),
        reinterpret_cast<void*>(&HookSetComputeRootConstantBufferView<I>),
        reinterpret_cast<void*>(&HookSetComputeRootShaderResourceView<I>),
        reinterpret_cast<void*>(&HookSetComputeRootUnorderedAccessView<I>),
        reinterpret_cast<void*>(&HookResourceBarrier<I>),
        reinterpret_cast<void*>(&HookSetDescriptorHeaps<I>),
        reinterpret_cast<void*>(&HookClearUnorderedAccessViewUint<I>),
    };
}

enum class HookStatus { Ready, NullList, NullTable, TableFull, UnreadableTable, NullSlot,
    RecursiveShadow, Count };

struct HookResult
{
    HookStatus status;
    void** table{};
    void** shadow{};
    void** installed{};
    int slot{-1};
    const ListVtableOrig* original{};
    bool firstInstall{};
    size_t entryIndex{};
    uint32_t interfaceVersion{};
    size_t methodCount{};
    DWORD memType{};
};

static constexpr const char* HookReason(HookStatus status)
{
    switch (status)
    {
    case HookStatus::Ready: return "ready";
    case HookStatus::NullList: return "null_list";
    case HookStatus::NullTable: return "null_table";
    case HookStatus::TableFull: return "recording_table_registry_full";
    case HookStatus::UnreadableTable: return "table_unreadable";
    case HookStatus::NullSlot: return "null_slot";
    case HookStatus::RecursiveShadow: return "recursive_shadow_table";
    default: return "unknown";
    }
}

static constexpr const char* MemoryTypeName(DWORD memType) noexcept
{
    switch (memType)
    {
    case MEM_IMAGE: return "MEM_IMAGE";
    case MEM_PRIVATE: return "MEM_PRIVATE";
    case MEM_MAPPED: return "MEM_MAPPED";
    default: return "unknown";
    }
}

static const char* ModuleNameForAddress(const void* address, char (&buf)[MAX_PATH]) noexcept
{
    HMODULE mod{};
    if (!address ||
        !GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(address), &mod))
        return "unknown";
    const DWORD length = GetModuleFileNameA(mod, buf, MAX_PATH);
    if (!length || length >= MAX_PATH)
        return "unknown";
    const auto slash = std::strrchr(buf, '\\');
    return slash ? slash + 1 : buf;
}

static bool QueryCommandListInterface(ID3D12GraphicsCommandList* list, REFIID iid) noexcept
{
    IUnknown* probe = nullptr;
    if (SUCCEEDED(list->QueryInterface(iid, reinterpret_cast<void**>(&probe))) && probe)
    {
        probe->Release();
        return true;
    }
    return false;
}

static uint32_t DetectCommandListInterfaceVersion(ID3D12GraphicsCommandList* list) noexcept
{
#ifdef __ID3D12GraphicsCommandList10_INTERFACE_DEFINED__
    if (QueryCommandListInterface(list, __uuidof(ID3D12GraphicsCommandList10)))
        return 10u;
#endif
#ifdef __ID3D12GraphicsCommandList9_INTERFACE_DEFINED__
    if (QueryCommandListInterface(list, __uuidof(ID3D12GraphicsCommandList9)))
        return 9u;
#endif
#ifdef __ID3D12GraphicsCommandList8_INTERFACE_DEFINED__
    if (QueryCommandListInterface(list, __uuidof(ID3D12GraphicsCommandList8)))
        return 8u;
#endif
#ifdef __ID3D12GraphicsCommandList7_INTERFACE_DEFINED__
    if (QueryCommandListInterface(list, __uuidof(ID3D12GraphicsCommandList7)))
        return 7u;
#endif
#ifdef __ID3D12GraphicsCommandList6_INTERFACE_DEFINED__
    if (QueryCommandListInterface(list, __uuidof(ID3D12GraphicsCommandList6)))
        return 6u;
#endif
#ifdef __ID3D12GraphicsCommandList5_INTERFACE_DEFINED__
    if (QueryCommandListInterface(list, __uuidof(ID3D12GraphicsCommandList5)))
        return 5u;
#endif
#ifdef __ID3D12GraphicsCommandList4_INTERFACE_DEFINED__
    if (QueryCommandListInterface(list, __uuidof(ID3D12GraphicsCommandList4)))
        return 4u;
#endif
#ifdef __ID3D12GraphicsCommandList3_INTERFACE_DEFINED__
    if (QueryCommandListInterface(list, __uuidof(ID3D12GraphicsCommandList3)))
        return 3u;
#endif
#ifdef __ID3D12GraphicsCommandList2_INTERFACE_DEFINED__
    if (QueryCommandListInterface(list, __uuidof(ID3D12GraphicsCommandList2)))
        return 2u;
#endif
#ifdef __ID3D12GraphicsCommandList1_INTERFACE_DEFINED__
    if (QueryCommandListInterface(list, __uuidof(ID3D12GraphicsCommandList1)))
        return 1u;
#endif
    return 0u;
}

static HookResult InstallRecordingHooks(ID3D12GraphicsCommandList* list)
{
    if (!list)
        return {HookStatus::NullList};
    void** table = *reinterpret_cast<void***>(list);
    if (!table)
        return {HookStatus::NullTable};
    if (gLists.IsShadowTable(table))
        return {HookStatus::RecursiveShadow, table};

    // ID3D12GraphicsCommandList slots: Reset(10), ClearState(11), Dispatch(14), SetPipelineState(25),
    // ResourceBarrier(26), ExecuteBundle(27), SetDescriptorHeaps(28), SetComputeRootSignature(29),
    // SetComputeRootDescriptorTable(31), SetComputeRoot32BitConstant(33), SetComputeRoot32BitConstants(35),
    // SetComputeRootConstantBufferView(37), SetComputeRootShaderResourceView(39), SetComputeRootUnorderedAccessView(41).
    constexpr size_t reset = 10, clear = 11, dispatch = 14, bind = 25, kBarrierSlot = 26, bundle = 27,
        kHeapsSlot = 28, setRootSig = 29, setRootTable = 31, setConstant = 33, setConstants = 35,
        kClearUavUintSlot = 49,
        setRootCbv = 37, setRootSrv = 39, setRootUav = 41;

    // Match both table address and key method pointers so a freed/reused heap vtable cannot serve stale originals.
    auto matchesEntry = [table](const ListRegistry::Entry& e) noexcept {
        return e.methodCount >= kMinCommandListVtableSlots &&
               reinterpret_cast<void*>(e.original.dispatch) == table[dispatch] &&
               reinterpret_cast<void*>(e.original.bind) == table[bind] &&
               reinterpret_cast<void*>(e.original.setConstants) == table[setConstants];
    };

    const auto capacity = gLists.entries.size();
    const auto known = gLists.FindReady(table, matchesEntry);
    if (known < capacity)
    {
        auto& e = gLists.entries[known];
        return {HookStatus::Ready, table, e.shadow.data(), nullptr, -1, &e.original, false,
                known, e.interfaceVersion, e.methodCount};
    }

    std::lock_guard lock(gInstallMutex);
    const auto found = gLists.FindReady(table, matchesEntry);
    if (found < capacity)
    {
        auto& e = gLists.entries[found];
        return {HookStatus::Ready, table, e.shadow.data(), nullptr, -1, &e.original, false,
                found, e.interfaceVersion, e.methodCount};
    }

    const auto index = gLists.Find(nullptr);
    if (index == capacity)
        return {HookStatus::TableFull, table, nullptr, gLists.entries[0].table.load(std::memory_order_acquire)};

    MEMORY_BASIC_INFORMATION mbi{};
    if (!VirtualQuery(table, &mbi, sizeof(mbi)) ||
        mbi.State != MEM_COMMIT ||
        (mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD)) != 0)
        return {HookStatus::UnreadableTable, table};

    const uint32_t ifaceVersion = DetectCommandListInterfaceVersion(list);
    const size_t methodCount = CommandListVtableMethodCount(ifaceVersion);
    // The copy reads methodCount pointers; each page they span must be committed and readable.
    for (auto at = reinterpret_cast<uintptr_t>(table), end = at + methodCount * sizeof(void*); at < end;)
    {
        MEMORY_BASIC_INFORMATION span{};
        if (!VirtualQuery(reinterpret_cast<const void*>(at), &span, sizeof(span)) ||
            span.State != MEM_COMMIT || (span.Protect & (PAGE_NOACCESS | PAGE_GUARD)) != 0)
            return {HookStatus::UnreadableTable, table};
        at = reinterpret_cast<uintptr_t>(span.BaseAddress) + span.RegionSize;
    }

    const size_t slots[] = {reset, clear, dispatch, bind, bundle, setRootSig, setRootTable,
        setConstant, setConstants, setRootCbv, setRootSrv, setRootUav, kBarrierSlot, kHeapsSlot,
        kClearUavUintSlot};
    void* originals[std::size(slots)]{};
    for (size_t i = 0; i < std::size(slots); ++i)
    {
        originals[i] = table[slots[i]];
        if (!originals[i])
            return {HookStatus::NullSlot, table, nullptr, nullptr, static_cast<int>(slots[i])};
    }

    auto& entry = gLists.entries[index];
    std::memcpy(entry.shadow.data(), table, methodCount * sizeof(void*));
    entry.original = {reinterpret_cast<ResetFn>(originals[0]), reinterpret_cast<BindFn>(originals[1]),
        reinterpret_cast<DispatchFn>(originals[2]), reinterpret_cast<BindFn>(originals[3]),
        reinterpret_cast<BundleFn>(originals[4]), reinterpret_cast<SetRootSigFn>(originals[5]),
        reinterpret_cast<SetRootTableFn>(originals[6]), reinterpret_cast<SetConstantFn>(originals[7]),
        reinterpret_cast<SetConstantsFn>(originals[8]), reinterpret_cast<SetRootViewFn>(originals[9]),
        reinterpret_cast<SetRootViewFn>(originals[10]), reinterpret_cast<SetRootViewFn>(originals[11]),
        reinterpret_cast<ResourceBarrierFn>(originals[12]), reinterpret_cast<SetDescriptorHeapsFn>(originals[13]),
        reinterpret_cast<ClearUavUintFn>(originals[14])};

    static const std::array allHooks{
        RecordingThunks<0>(), RecordingThunks<1>(), RecordingThunks<2>(), RecordingThunks<3>(),
        RecordingThunks<4>(), RecordingThunks<5>(), RecordingThunks<6>(), RecordingThunks<7>(),
    };
    static_assert(allHooks.size() == std::tuple_size_v<decltype(gLists.entries)>);
    static_assert(std::tuple_size_v<std::decay_t<decltype(allHooks[0])>> == std::size(slots));

    const auto& hooks = allHooks[index];
    for (size_t i = 0; i < std::size(slots); ++i)
        entry.shadow[slots[i]] = hooks[i];
    static const std::array allWork{
        WorkThunks<0>(), WorkThunks<1>(), WorkThunks<2>(), WorkThunks<3>(),
        WorkThunks<4>(), WorkThunks<5>(), WorkThunks<6>(), WorkThunks<7>(),
    };
    for (size_t k = 0; k < kWorkSlots.size(); ++k)
        if (const size_t slot = kWorkSlots[k]; slot && slot < methodCount && table[slot])
        {
            entry.original.work[k] = table[slot];
            entry.shadow[slot] = allWork[index][k];
        }

    entry.methodCount = methodCount;
    entry.interfaceVersion = ifaceVersion;
    entry.table.store(table, std::memory_order_release);
    entry.state.store(ListRegistry::State::Ready, std::memory_order_release);
    return {HookStatus::Ready, table, entry.shadow.data(), nullptr, -1, &entry.original, true,
            index, ifaceVersion, methodCount, mbi.Type};
}

static HookResult CheckRecordingHooks(ID3D12GraphicsCommandList* list)
{
    const auto result = InstallRecordingHooks(list);
    if (result.status == HookStatus::Ready)
    {
        if (result.firstInstall)
        {
            char dispBuf[MAX_PATH]{}, psoBuf[MAX_PATH]{}, constBuf[MAX_PATH]{};
            const char* dispMod = ModuleNameForAddress(reinterpret_cast<const void*>(result.original->dispatch), dispBuf);
            const char* psoMod = ModuleNameForAddress(reinterpret_cast<const void*>(result.original->bind), psoBuf);
            const char* constMod = ModuleNameForAddress(reinterpret_cast<const void*>(result.original->setConstants), constBuf);
            char details[512]{};
            std::snprintf(details, sizeof(details),
                          "state=ready class=%zu table=%p shadow=%p list_type=%d mem_type=%s iface=%s methods=%zu dispatch_mod=%s pso_mod=%s consts_mod=%s",
                          result.entryIndex + 1, static_cast<void*>(result.table), static_cast<void*>(result.shadow),
                          static_cast<int>(list->GetType()), MemoryTypeName(result.memType),
                          CommandListInterfaceName(result.interfaceVersion), result.methodCount,
                          dispMod, psoMod, constMod);
            Log("wmma_recording_hooks", details);
        }
        return result;
    }
    static std::array<std::atomic<bool>, static_cast<size_t>(HookStatus::Count)> logged{};
    auto& seen = logged[static_cast<size_t>(result.status)];
    if (seen.load(std::memory_order_relaxed) || seen.exchange(true, std::memory_order_relaxed))
        return result;
    char details[384]{};
    std::snprintf(details, sizeof(details), "reason=%s list_type=%d table=%p installed_table=%p slot=%d",
                  HookReason(result.status), result.table ? static_cast<int>(list->GetType()) : -1,
                  static_cast<void*>(result.table), static_cast<void*>(result.installed), result.slot);
    if (const auto fn = gLog.load(std::memory_order_relaxed))
        fn("wmma_recording_hooks", details);
    return result;
}

struct ActiveDot4State
{
    Recording recording{};
    HookResult hooks{};
    const ListVtableOrig* prevChainOriginal{};
    Recording* prevRecording{};
    std::optional<ScopedVptrSwap> vptrSwap;
    bool dumpThis{false};
    bool active{false};
};
thread_local ActiveDot4State gActiveDot4{};

struct ActiveFallbackFlowState
{
    Recording recording{};
    HookResult hooks{};
    Recording* prevRecording{};
    std::optional<ScopedVptrSwap> vptrSwap;
    uintptr_t ctxKey{0};
    uint32_t frameIndex{0};
    uint32_t frameCount{0};
    uint64_t shareGeneration{0};
    bool active{false};
};
thread_local ActiveFallbackFlowState gActiveFallbackFlow{};

// DP4A Performance's network port over this recording, for model 16 only the U-Net. Without the list's own functions it isn't begun and nothing is asked of it
static void BeginNetworkPort(Recording& recording, const ListVtableOrig* original, int32_t model, uint32_t dotWaveSize, uint8_t backend,
                             uint8_t linAlgShape, bool linAlgRtx50) noexcept
{
    if (!recording.list || !original)
        return;
    xefg_dp4a_port::CmdListOrig orig{};
    orig.bind = original->bind;
    orig.setRootSig = original->setRootSig;
    orig.setRootTable = original->setRootTable;
    orig.setConstant = original->setConstant;
    orig.setConstants = original->setConstants;
    orig.setRootCbv = original->setRootCbv;
    orig.setRootSrv = original->setRootSrv;
    orig.setRootUav = original->setRootUav;
    orig.dispatch = original->dispatch;
    orig.resourceBarrier = original->resourceBarrier;
    xefg_dp4a_port::RunConfig cfg{};
    cfg.backend = static_cast<xefg_network_port::NetworkPortBackend>(backend);
    cfg.linAlgShape = static_cast<xefg_network_port::LinAlgShape>(linAlgShape);
    cfg.linAlgRtx50 = linAlgRtx50;
    cfg.dotWaveSize = dotWaveSize;
    cfg.model = model;
    xefg_dp4a_port::Begin(recording.list, orig, cfg);
}

void BeginDot4(xefgd_handle_t context, ID3D12GraphicsCommandList* list, const xefgd_exec_params_t& params,
               float flowTime, uint32_t frameIndex, uint32_t frameCount, bool padSplat, bool opticalD3d12,
               uint32_t realPair, bool pairReset, bool runCleanerUi, bool runCleanerUiProbe,
               bool cleanerUiLayer, bool networkPort, uint32_t dotWaveSize, uint8_t portBackend,
               uint8_t linAlgShape, bool linAlgRtx50) noexcept
{
    static const bool sFlowScaleDisabled = IsEnvOn(L"XEFG_DISABLE_FALLBACK_FLOW_SCALE");
    auto& st = gActiveDot4;
    st.recording = Recording{};
    st.recording.countBarriers = gBarriersCounted.load(std::memory_order_acquire) < 2u;
    st.recording.collectBarriers = CollectsBarriers();
    st.hooks = CheckRecordingHooks(list);
    st.recording.list = st.hooks.status == HookStatus::Ready ? list : nullptr;
    st.recording.context = context;
    st.recording.model = XeFG::ContextModel(context);
    st.recording.flowScaleOnly = false;
    st.recording.padSplat = padSplat && PaddedSplatReadyFor(st.recording.model);
    st.recording.warpTimes = xefg_warp_times::Wants();
    st.recording.opticalD3d12 = opticalD3d12 && (st.recording.list != nullptr);
    if (st.recording.opticalD3d12)
    {
        ComPtr<ID3D12Device> dev;
        (void)list->GetDevice(IID_PPV_ARGS(&dev));
        xefg_optical_d3d12::BeginExecute(context, dev.Get(), list, nullptr, frameIndex, 0ull, "wmma_dot4", realPair, pairReset, runCleanerUi, runCleanerUiProbe, cleanerUiLayer);
    }
    if (!sFlowScaleDisabled && flowTime > 0.0f && flowTime < 1.0f &&
        gFallbackFlowUpReady.load(std::memory_order_acquire) &&
        !gFallbackFlowUpFailed.load(std::memory_order_acquire))
    {
        st.recording.flowTime = flowTime;
    }
    st.recording.abOverrideActive = gAbPairActive.load(std::memory_order_acquire);
    st.recording.abRoute = gAbPairRoute.load(std::memory_order_acquire);
    st.recording.abChainEnabled = gAbPairChain.load(std::memory_order_acquire);
    st.recording.abW32Mask = gAbPairW32Mask.load(std::memory_order_acquire);
    st.recording.abW64Mask = gAbPairW64Mask.load(std::memory_order_acquire);
    st.recording.abPassUser = gAbPassUser.load(std::memory_order_acquire);
    st.recording.abBeginPass = gAbBeginPass.load(std::memory_order_acquire);
    st.recording.abEndPass = gAbEndPass.load(std::memory_order_acquire);
    PollWmmaLayerMaskFile(/*force=*/false);
    // Not while layers are compared or left out one by one: it runs all of the U-Net's
    st.recording.dp4aDotPort = networkPort && !st.recording.abOverrideActive && gWmmaLayerOff.load(std::memory_order_acquire) == 0u;
    if (st.recording.dp4aDotPort)
        BeginNetworkPort(st.recording, st.hooks.original, st.recording.model, dotWaveSize, portBackend, linAlgShape, linAlgRtx50);
    st.prevChainOriginal = gChainOriginal;
    gChainOriginal = st.recording.list ? st.hooks.original : nullptr;
    if (st.recording.list)
        gUNetChain.TickBeforeExecute(list);
    st.dumpThis = st.recording.list &&
        gDispatchDump.BeginExecute(list, params.prev.backBuffer.size.x, params.prev.backBuffer.size.y,
                                   XeFG::ContextModel(context), frameIndex, frameCount);
    st.prevRecording = gRecording;
    gRecording = &st.recording;
    st.vptrSwap.emplace(st.recording.list, st.hooks.shadow);
    st.active = true;
}

void EndDot4(xefgd_result_t result, bool& usedDot4, const char*& skipReason) noexcept
{
    auto& st = gActiveDot4;
    if (!st.active)
        return;
    st.active = false;
    FlushBarriers(st.recording.list);
    if (st.recording.list && st.hooks.original &&
        xefg_aco::TheCompose().End(st.recording.list, AcoCalls(*st.hooks.original), "no_composition"))
        SetXefgStateAgain(st.recording.list, *st.hooks.original, st.recording);
    if (st.recording.opticalD3d12)
        xefg_optical_d3d12::EndExecute(st.recording.list, result == XEFGD_RESULT_SUCCESS, 0ull, 0ull);
    if (st.recording.dp4aDotPort)
        xefg_dp4a_port::End();
    st.vptrSwap.reset();
    gRecording = st.prevRecording;
    LogBarriers(st.recording, result);
    if (st.dumpThis)
        gDispatchDump.EndExecute(st.recording.list);
    gChainOriginal = st.prevChainOriginal;
    if (st.recording.list)
    {
        const bool allowChain = (gWmmaLayerOff.load(std::memory_order_acquire) == 0u) &&
            (!st.recording.abOverrideActive || (st.recording.abRoute == 2u && st.recording.abChainEnabled));
        gUNetChain.OnExecuteComplete(allowChain, st.recording.unetCap);
    }
    usedDot4 = st.recording.dispatched;
    if (!usedDot4)
    {
        if (!st.recording.list)
            skipReason = HookReason(st.hooks.status);
        else if (result != XEFGD_RESULT_SUCCESS)
            skipReason = ReportMissedDispatch(MissedDispatch::ExecuteError);
        else if (!st.recording.sawDispatch)
            skipReason = ReportMissedDispatch(MissedDispatch::Unseen);
        else if (st.recording.missingTarget)
            skipReason = ReportMissedDispatch(MissedDispatch::MissingPso);
        else if (st.recording.rejectedShape)
            skipReason = ReportMissedDispatch(MissedDispatch::RejectedShape);
        else if (gNativeDegraded.load(std::memory_order_acquire))
            skipReason = ReportMissedDispatch(MissedDispatch::Degraded);
        else
            skipReason = ReportMissedDispatch(MissedDispatch::Untagged);
    }
    st.recording = Recording{};
}

void BeginFallbackFlowScale(xefgd_handle_t context, ID3D12GraphicsCommandList* list, float flowTime,
                            uint32_t frameIndex, uint32_t frameCount,
                            bool shareFlows, uint64_t shareGeneration,
                            bool perBatch, bool padSplat,
                            bool dp4aDotPort, uint32_t dp4aDotWaveSize,
                            uint8_t dp4aPortBackend, uint8_t dp4aLinAlgShape,
                            bool dp4aLinAlgRtx50, bool opticalD3d12,
                            uint32_t realPair, bool pairReset, bool runCleanerUi, bool runCleanerUiProbe,
                            bool cleanerUiLayer, const char* route) noexcept
{
    static const bool sDisabled = IsEnvOn(L"XEFG_DISABLE_FALLBACK_FLOW_SCALE");
    auto& st = gActiveFallbackFlow;
    st.active = false;
    const bool wantFlowScale = !sDisabled && (flowTime > 0.0f && flowTime < 1.0f) &&
        gFallbackFlowUpReady.load(std::memory_order_acquire) &&
        !gFallbackFlowUpFailed.load(std::memory_order_acquire);
    const bool wantPadSplat = padSplat && PaddedSplatReadyFor(XeFG::ContextModel(context));
    const bool warpTimes = xefg_warp_times::Wants();
    if (!wantFlowScale && !wantPadSplat && !dp4aDotPort && !opticalD3d12 && !warpTimes)
    {
        return;
    }
    st.recording = Recording{};
    st.recording.context = context;
    st.recording.countBarriers = gBarriersCounted.load(std::memory_order_acquire) < 2u;
    st.recording.collectBarriers = CollectsBarriers();
    st.recording.flowTime = wantFlowScale ? flowTime : 0.0f;
    st.recording.padSplat = wantPadSplat;
    st.recording.dp4aDotPort = dp4aDotPort;
    st.recording.warpTimes = warpTimes;
    st.recording.flowScaleOnly = true;
    st.recording.perBatchShare = perBatch;
    st.hooks = CheckRecordingHooks(list);
    st.recording.list = st.hooks.status == HookStatus::Ready ? list : nullptr;
    st.recording.opticalD3d12 = opticalD3d12 && (st.recording.list != nullptr);
    if (st.recording.opticalD3d12)
    {
        ComPtr<ID3D12Device> dev;
        (void)list->GetDevice(IID_PPV_ARGS(&dev));
        xefg_optical_d3d12::BeginExecute(context, dev.Get(), list, nullptr, frameIndex, 0ull, route, realPair, pairReset, runCleanerUi, runCleanerUiProbe, cleanerUiLayer);
    }
    if (st.recording.dp4aDotPort)
        BeginNetworkPort(st.recording, st.hooks.original, XeFG::ContextModel(context), dp4aDotWaveSize, dp4aPortBackend, dp4aLinAlgShape, dp4aLinAlgRtx50);
    st.ctxKey = reinterpret_cast<uintptr_t>(context);
    st.frameIndex = frameIndex;
    st.frameCount = frameCount;
    st.shareGeneration = shareGeneration;

    if (st.recording.list && wantFlowScale)
    {
        std::lock_guard lock(gShareFlowsMutex);
        if (perBatch)
        {
            FallbackFlowScale::InitVulkanShareBatch(st.recording.batchShare, frameCount, shareFlows, gShareFlowsOff);
            st.recording.flowTime = (st.recording.batchShare.dispatch.mode != FallbackFlowScale::ShareMode::Off)
                ? st.recording.batchShare.flowTime : 0.0f;
        }
        else
        {
            FallbackFlowScale::PrepareShareBatchFrame(gShareFlowsCache, st.recording.shareState,
                shareFlows, gShareFlowsOff, st.ctxKey, shareGeneration, frameIndex, frameCount);
            if (st.recording.shareState.mode == FallbackFlowScale::ShareMode::Skip)
                st.recording.skippedFlowDispatches.reserve(st.recording.shareState.expectedSpan);
        }
    }

    st.prevRecording = gRecording;
    gRecording = &st.recording;
    st.vptrSwap.emplace(st.recording.list, st.hooks.shadow);
    st.active = true;
}

void BeginOverCuda(xefgd_handle_t context, ID3D12GraphicsCommandList* list, uint32_t frameIndex, uint32_t frameCount,
                   uint32_t realPair, bool pairReset, bool runCleanerUi, bool runCleanerUiProbe, bool cleanerUiLayer) noexcept
{
    BeginFallbackFlowScale(context, list, /*flowTime=*/0.0f, frameIndex, frameCount, /*shareFlows=*/false, 0ull, /*perBatch=*/false,
                           /*padSplat=*/false, /*dp4aDotPort=*/false, 32u, 1u, 0u, false, /*opticalD3d12=*/true,
                           realPair, pairReset, runCleanerUi, runCleanerUiProbe, cleanerUiLayer, "cuda");
    auto& recording = gActiveFallbackFlow.recording;
    if (recording.list)
        xefg_cuda::HandOverPassTiming(recording.abPassUser, recording.abBeginPass, recording.abEndPass);
}

void EndFallbackFlowScale(xefgd_result_t result) noexcept
{
    auto& st = gActiveFallbackFlow;
    if (!st.active)
        return;
    st.active = false;
    FlushBarriers(st.recording.list);
    if (st.recording.opticalD3d12)
        xefg_optical_d3d12::EndExecute(st.recording.list, result == XEFGD_RESULT_SUCCESS, 0ull, 0ull);
    if (st.recording.dp4aDotPort)
        xefg_dp4a_port::End();
    st.vptrSwap.reset();
    gRecording = st.prevRecording;
    LogBarriers(st.recording, result);

    if (st.recording.perBatchShare)
    {
        std::lock_guard lock(gShareFlowsMutex);
        if (st.recording.batchShare.unshared)
        {
            gShareFlowsOff = true;
            if (const auto fn = gLog.load(std::memory_order_relaxed))
                fn("share_flows", "\"state\":\"off\",\"reason\":\"span_mismatch\"");
        }
        else if (result == XEFGD_RESULT_SUCCESS && st.recording.batchShare.recordedSpan > 0u)
        {
            if (!gShareFlowsLogged.exchange(true, std::memory_order_relaxed))
            {
                if (const auto fn = gLog.load(std::memory_order_relaxed))
                    fn("share_flows", "\"state\":\"active\",\"api\":\"d3d12_host\",\"model\":18,\"span\":" + std::to_string(st.recording.batchShare.recordedSpan));
            }
        }
    }
    else if (st.recording.shareState.mode != FallbackFlowScale::ShareMode::Off)
    {
        std::lock_guard lock(gShareFlowsMutex);
        const auto outcome = FallbackFlowScale::FinishShareBatchFrame(
            gShareFlowsCache, st.recording.shareState, result == XEFGD_RESULT_SUCCESS,
            st.recording.retimed, st.recording.flowScaled, st.ctxKey, st.shareGeneration,
            st.frameIndex, st.frameCount, gShareFlowsOff);
        if (outcome == FallbackFlowScale::ShareCacheOutcome::Recorded)
        {
            if (!gShareFlowsLogged.exchange(true, std::memory_order_relaxed))
            {
                if (const auto fn = gLog.load(std::memory_order_relaxed))
                    fn("share_flows", "\"state\":\"active\",\"model\":18,\"span\":" + std::to_string(st.recording.shareState.recordedSpan));
            }
        }
        else if (outcome == FallbackFlowScale::ShareCacheOutcome::DisabledOnUnshare)
        {
            if (const auto fn = gLog.load(std::memory_order_relaxed))
                fn("share_flows", "\"state\":\"off\",\"reason\":\"span_mismatch\"");
        }
    }
    st.recording = Recording{};
}

xefgd_result_t ExecuteDot4(xefgd_handle_t context, ID3D12GraphicsCommandList* list,
                           const xefgd_exec_params_t& params, float interpolationTime, bool& usedDot4, const char*& skipReason, float flowTime,
                           uint32_t frameIndex, uint32_t frameCount)
{
    BeginDot4(context, list, params, flowTime, frameIndex, frameCount);
    const xefgd_result_t result = XeFG::Execute(context, list, params, interpolationTime);
    EndDot4(result, usedDot4, skipReason);
    return result;
}

xefgd_result_t ExecuteFallbackFlowScale(xefgd_handle_t context, ID3D12GraphicsCommandList* list,
                                        const xefgd_exec_params_t& params, float interpolationTime, float flowTime,
                                        uint32_t frameIndex, uint32_t frameCount,
                                        bool shareFlows, uint64_t shareGeneration)
{
    BeginFallbackFlowScale(context, list, flowTime, frameIndex, frameCount, shareFlows, shareGeneration);
    const xefgd_result_t result = XeFG::Execute(context, list, params, interpolationTime);
    EndFallbackFlowScale(result);
    return result;
}

Status Snapshot() noexcept
{
    Status s;
    std::lock_guard lock(gMutex);
    s.state = gState.load(std::memory_order_acquire);
    s.arch = gArch.load(std::memory_order_acquire);
    s.vendorId = gVendorId;
    s.deviceId = gDeviceId;
    s.dxgiVendorId = gDxgiVendorId;
    s.dxgiDeviceId = gDxgiDeviceId;
    s.dxgiSpoofed = gDxgiSpoofed;
    s.isRdna3Igpu = gIsRdna3Igpu.load(std::memory_order_acquire);
    s.preferD3D12Dot4 = gPreferD3D12Dot4.load(std::memory_order_acquire);
    s.rdna2Dot4OptIn = gRdna2Dot4OptIn.load(std::memory_order_acquire);
    s.nativeWmmaActive = gNativeWmmaActive.load(std::memory_order_acquire);
    s.nvidiaLinAlgDeferred = gNvidiaLinAlgDeferredPending.load(std::memory_order_acquire);
    s.nativeWmmaBackend = gNativeWmmaBackend.load(std::memory_order_acquire);
    s.amdExtLayout = gAmdExtLayout.load(std::memory_order_acquire);
    s.nativeDegraded = gNativeDegraded.load(std::memory_order_acquire);
    s.nativePsoFailures = gNativePsoFailures.load(std::memory_order_relaxed);
    s.unetChainReady = gUNetChain.Ready();
    s.unetChainActive = gUNetChain.Active();
    s.unetChainVerified = gUNetChain.VerifiedExact();
    s.unetChainOptInAvailable = gUNetChain.OptInAvailable();
    s.unetChainState = static_cast<uint8_t>(gUNetChain.InstallState());
    s.unetChainKernelsDone = gUNetChain.KernelsDone();
    s.unetChainKernelsTotal = gUNetChain.KernelsTotal();
    s.waveMmaTier = gWaveMmaTier;
    s.layers = static_cast<uint32_t>(std::size(xefg_cuda::kLayers));
    s.overrideLayers = gOverrideLayers.load(std::memory_order_relaxed);
    s.launches = gLaunches.load(std::memory_order_relaxed);
    s.fallbacks = gFallbacks.load(std::memory_order_relaxed);
    s.binds = gBinds.load(std::memory_order_relaxed);
    try
    {
        s.gpuName = gGpuName;
        s.probeSource = gProbeSource;
        s.reason = gReason;
    }
    catch (...)
    {
    }
    return s;
}
} // namespace xefg_wmma

xefg_splat_policy::SplatPadOverride xefg_splat_policy::ReadSplatPadOverride() noexcept
{
    static const SplatPadOverride sOverride = []() noexcept {
        char buf[16]{};
        DWORD len = GetEnvironmentVariableA("XEFG_SPLAT_PAD", buf, static_cast<DWORD>(sizeof(buf)));
        if (len == 0 || len >= sizeof(buf))
            len = GetEnvironmentVariableA("DLSSG_TO_XEFG_PADDED_SPLAT", buf, static_cast<DWORD>(sizeof(buf)));
        return len > 0 && len < sizeof(buf) ? ParseSplatPadOverride(std::string_view(buf, len)) : SplatPadOverride::Auto;
    }();
    return sOverride;
}
