#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Runtime D3D12 Fusion U-Net Wave Matrix chain executor (v17r48).
// Enabled by default on RDNA 4 and opt-in (XEFG_NATIVE_CHAIN=1) on RDNA 3, gated on
// native amd_driver_ext with matching layout and 256/256 WaveMatrix self-test.
// Replaces the 12 per-layer U-Net dispatches with one-time GPU weight repacking + private
// halo-padded RWByteAddressBuffer intermediates, with per-layer fallback on any mismatch or error,
// XEFG_NATIVE_CHAIN=0 kill switch, and XEFG_NATIVE_CHAIN_VERIFY=1 in-game byte-exact verification.

#include "MfgUNetChainPolicy.h"
#include "../AdapterIdentity.h"
#include "../../XeFG.h"

#include <d3d12.h>
#include <wrl/client.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace xefg_unet_chain
{

using Microsoft::WRL::ComPtr;

struct RuntimeCallbacks
{
    void (*log)(const char* stage, const std::string& fields) noexcept = nullptr;
    void (*retireResource)(ComPtr<ID3D12Resource>&& res) noexcept = nullptr;
    // Direct unhooked command-list vtable dispatchers so our internal chain commands never recurse into hooks.
    void (STDMETHODCALLTYPE* setRootSig)(ID3D12GraphicsCommandList*, ID3D12RootSignature*) = nullptr;
    void (STDMETHODCALLTYPE* setPso)(ID3D12GraphicsCommandList*, ID3D12PipelineState*) = nullptr;
    void (STDMETHODCALLTYPE* setRootTable)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_DESCRIPTOR_HANDLE) = nullptr;
    void (STDMETHODCALLTYPE* setRootConsts)(ID3D12GraphicsCommandList*, UINT, UINT, const void*, UINT) = nullptr;
    void (STDMETHODCALLTYPE* setRootCbv)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_VIRTUAL_ADDRESS) = nullptr;
    void (STDMETHODCALLTYPE* setRootSrv)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_VIRTUAL_ADDRESS) = nullptr;
    void (STDMETHODCALLTYPE* setRootUav)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_VIRTUAL_ADDRESS) = nullptr;
    void (STDMETHODCALLTYPE* dispatch)(ID3D12GraphicsCommandList*, UINT, UINT, UINT) = nullptr;
};

// Tracks all compute root parameters set by XeFG since the last SetComputeRootSignature so that
// after the U-Net chain switches root signatures (repack / chain / verify), every previously bound
// XeFG root parameter (table, 32-bit constants, root CBV/SRV/UAV) is restored verbatim per D3D12 spec.
struct ComputeRootState
{
    static constexpr uint32_t kMaxParams = 16u;
    static constexpr uint32_t kMaxConstWords = 32u;

    enum class Kind : uint8_t { Empty = 0, Table, Constants, Cbv, Srv, Uav };

    struct Param
    {
        Kind kind = Kind::Empty;
        D3D12_GPU_DESCRIPTOR_HANDLE table{0};
        D3D12_GPU_VIRTUAL_ADDRESS gpuVa{0};
        std::array<uint32_t, kMaxConstWords> words{};
        uint32_t validMask = 0u;
    };

    ID3D12RootSignature* rootSig = nullptr;
    std::array<Param, kMaxParams> params{};

    void ClearAll() noexcept
    {
        rootSig = nullptr;
        ClearParams();
    }

    void ClearParams() noexcept
    {
        for (auto& p : params)
        {
            p.kind = Kind::Empty;
            p.table.ptr = 0;
            p.gpuVa = 0;
            p.validMask = 0u;
        }
    }

    void OnSetRootSignature(ID3D12RootSignature* rs) noexcept
    {
        rootSig = rs;
        ClearParams();
    }

    void OnSetTable(UINT idx, D3D12_GPU_DESCRIPTOR_HANDLE h) noexcept
    {
        if (idx >= kMaxParams) return;
        params[idx].kind = Kind::Table;
        params[idx].table = h;
    }

    void OnSetConstant(UINT idx, UINT val, UINT offset) noexcept
    {
        if (idx >= kMaxParams || offset >= kMaxConstWords) return;
        auto& p = params[idx];
        if (p.kind != Kind::Constants)
        {
            p.kind = Kind::Constants;
            p.validMask = 0u;
        }
        p.words[offset] = val;
        p.validMask |= (1u << offset);
    }

    void OnSetConstants(UINT idx, UINT count, const void* src, UINT offset) noexcept
    {
        if (idx >= kMaxParams || !src || count == 0u) return;
        auto& p = params[idx];
        if (p.kind != Kind::Constants)
        {
            p.kind = Kind::Constants;
            p.validMask = 0u;
        }
        const auto* w = static_cast<const uint32_t*>(src);
        for (UINT i = 0; i < count; ++i)
        {
            const UINT pos = offset + i;
            if (pos < kMaxConstWords)
            {
                p.words[pos] = w[i];
                p.validMask |= (1u << pos);
            }
        }
    }

    void OnSetCbv(UINT idx, D3D12_GPU_VIRTUAL_ADDRESS va) noexcept
    {
        if (idx >= kMaxParams) return;
        params[idx].kind = Kind::Cbv;
        params[idx].gpuVa = va;
    }

    void OnSetSrv(UINT idx, D3D12_GPU_VIRTUAL_ADDRESS va) noexcept
    {
        if (idx >= kMaxParams) return;
        params[idx].kind = Kind::Srv;
        params[idx].gpuVa = va;
    }

    void OnSetUav(UINT idx, D3D12_GPU_VIRTUAL_ADDRESS va) noexcept
    {
        if (idx >= kMaxParams) return;
        params[idx].kind = Kind::Uav;
        params[idx].gpuVa = va;
    }

    void Replay(ID3D12GraphicsCommandList* list, const RuntimeCallbacks& cb) const noexcept
    {
        if (!rootSig || !cb.setRootSig)
            return;
        cb.setRootSig(list, rootSig);
        for (UINT i = 0; i < kMaxParams; ++i)
        {
            const auto& p = params[i];
            switch (p.kind)
            {
            case Kind::Table:
                if (cb.setRootTable)
                    cb.setRootTable(list, i, p.table);
                break;
            case Kind::Constants:
                if (cb.setRootConsts && p.validMask != 0u)
                {
                    UINT pos = 0;
                    while (pos < kMaxConstWords)
                    {
                        while (pos < kMaxConstWords && ((p.validMask & (1u << pos)) == 0u))
                            ++pos;
                        if (pos >= kMaxConstWords)
                            break;
                        const UINT start = pos;
                        while (pos < kMaxConstWords && ((p.validMask & (1u << pos)) != 0u))
                            ++pos;
                        cb.setRootConsts(list, i, pos - start, &p.words[start], start);
                    }
                }
                break;
            case Kind::Cbv:
                if (cb.setRootCbv)
                    cb.setRootCbv(list, i, p.gpuVa);
                break;
            case Kind::Srv:
                if (cb.setRootSrv)
                    cb.setRootSrv(list, i, p.gpuVa);
                break;
            case Kind::Uav:
                if (cb.setRootUav)
                    cb.setRootUav(list, i, p.gpuVa);
                break;
            case Kind::Empty:
            default:
                break;
            }
        }
    }
};

struct ManifestEntry
{
    std::string file;
    uint32_t mt = 2;
    uint32_t nt = 1;
    uint32_t waves = 4;
    uint32_t batch = 1;
    bool fused = false;
};

struct Kernel
{
    ComPtr<ID3D12RootSignature> rs;
    ComPtr<ID3D12PipelineState> pso;
};

struct PrivateTensor
{
    ComPtr<ID3D12Resource> buf;
    uint32_t w = 0;
    uint32_t h = 0;
    uint32_t ch = 0;
    uint32_t padded = 0;
    uint32_t rows = 0;
};

struct VerifyState
{
    UNetVerifyOutcome outcome = UNetVerifyOutcome::NotRequested;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t waitFrames = 0;
    ComPtr<ID3D12Resource> snapBuf;
    ComPtr<ID3D12Resource> resBuf;
    ComPtr<ID3D12Resource> rbBuf;
    ComPtr<ID3D12Resource> zeroUpBuf;
    const uint32_t* rbMapped = nullptr;
};

struct ContextChain
{
    uint32_t baseW = 0;
    uint32_t baseH = 0;
    int sizeClass = -1;
    uint32_t outW[kUNetSteps]{};
    uint32_t outH[kUNetSteps]{};
    bool repacked = false;
    bool resAllocated = false;
    uint32_t repackCount = 0;
    uint64_t weightTables[kUNetSteps]{};
    ComPtr<ID3D12Resource> repackedW[kUNetSteps];
    ComPtr<ID3D12Resource> repackedP[kUNetSteps];
    PrivateTensor privT[kUNetSteps - 1];
    PrivateTensor privUp[kUNetSteps];
    ComPtr<ID3D12Resource> magicBuf;
    VerifyState verify;
};

struct FrameCapture
{
    uint32_t step = 0;
    bool skipping = false;
    bool capturing = false;
    uint64_t inTexTablePtr = 0;
    uint8_t layerIdx[kUNetSteps]{};
    uint32_t constW[kUNetSteps]{};
    uint32_t constH[kUNetSteps]{};
    uint64_t param0Table[kUNetSteps]{};
    uint64_t param1Table[kUNetSteps]{};

    void Reset() noexcept
    {
        step = 0;
        skipping = false;
        capturing = false;
        inTexTablePtr = 0;
    }
};

class Runtime
{
public:
    bool Install(ID3D12Device* device, const std::filesystem::path& wmmaDir,
                 UNetArch gpuArch, bool isNativeAmdExt, UNetArch amdExtLayout,
                 UNetChainEnvMode envMode, bool envVerify,
                 const RuntimeCallbacks& cbs) noexcept
    {
        std::lock_guard lock(mutex_);
        ResetUnlocked();
        cb_ = cbs;
        verifyRequested_ = envVerify;

        const bool archSupported = (gpuArch == UNetArch::Rdna4 || gpuArch == UNetArch::Rdna3);
        const bool layoutMatches = archSupported && (amdExtLayout == gpuArch);
        if (!device || !isNativeAmdExt || !layoutMatches)
            return false;

        const bool isRdna3 = (amdExtLayout == UNetArch::Rdna3);
        const char* archTag = isRdna3 ? "rdna3" : "rdna4";
        const char* backendTag = isRdna3 ? "amd_ext_rdna3" : "amd_ext";
        const char* matchKey = isRdna3 ? "rdna3_matches" : "rdna4_matches";
        const wchar_t* backendSubdir = isRdna3 ? L"amd_ext_rdna3" : L"amd_ext";
        const wchar_t* selfTestFile = isRdna3 ? L"WaveMatrixSelfTest_rdna3.dxil" : L"WaveMatrixSelfTest_rdna4.dxil";

        if (envMode == UNetChainEnvMode::ForceOff)
        {
            LogMsg(std::string("\"state\":\"disabled\",\"arch\":\"") + archTag +
                   "\",\"reason\":\"env_XEFG_NATIVE_CHAIN_0\"");
            return false;
        }

        const auto chainRoot = wmmaDir / L"unet_chain";
        const auto backendDir = chainRoot / backendSubdir;
        std::error_code ec;
        if (!std::filesystem::is_directory(backendDir, ec))
        {
            LogMsg(std::string("\"state\":\"unavailable\",\"arch\":\"") + archTag +
                   "\",\"reason\":\"missing_unet_chain_dir\"");
            return false;
        }

        // 1. Run WaveMatrix self-test for the active layout (must score 256/256 before enabling chain).
        selfTestMatches_ = RunWaveMatrixSelfTest(device, chainRoot / selfTestFile);
        if (selfTestMatches_ != 256)
        {
            LogMsg(std::string("\"state\":\"unavailable\",\"arch\":\"") + archTag +
                   "\",\"reason\":\"selftest_failed\",\"" + matchKey + "\":" +
                   std::to_string(selfTestMatches_));
            return false;
        }

        // RDNA 3 is opt-in (XEFG_NATIVE_CHAIN=1) until in-game verification & vs_per_layer confirm gain.
        if (!ShouldEnableUNetChain(gpuArch, isNativeAmdExt, amdExtLayout, selfTestMatches_, envMode, /*shadersReady=*/true))
        {
            if (isRdna3 && envMode == UNetChainEnvMode::Default)
            {
                optInAvailable_.store(true, std::memory_order_release);
                LogMsg("\"state\":\"opt_in_available\",\"arch\":\"rdna3\",\"rdna3_matches\":256,\"hint\":\"XEFG_NATIVE_CHAIN=1\"");
            }
            return false;
        }

        // 2. Load manifest & pre-create embedded-RS PSOs for shared helpers + all unique backend U-Net kernels.
        if (!LoadManifest(backendDir / L"unet_chain.tsv"))
        {
            LogMsg(std::string("\"state\":\"unavailable\",\"arch\":\"") + archTag +
                   "\",\"reason\":\"manifest_load_failed\"");
            return false;
        }

        if (!CreateEmbeddedKernel(device, chainRoot / L"PortRepackUNet.dxil", kRepackW_) ||
            !CreateEmbeddedKernel(device, chainRoot / L"PortRepackUNetParams.dxil", kRepackP_) ||
            !CreateEmbeddedKernel(device, chainRoot / L"PortUNetUp.dxil", kUp_) ||
            !CreateEmbeddedKernel(device, chainRoot / L"PortUNetUpTex.dxil", kUpTex_))
        {
            LogMsg(std::string("\"state\":\"unavailable\",\"arch\":\"") + archTag +
                   "\",\"reason\":\"helper_pso_failed\"");
            ResetUnlocked();
            return false;
        }

        if (verifyRequested_)
        {
            if (!CreateEmbeddedKernel(device, chainRoot / L"PortVerifySnapUNet.dxil", kVerifySnap_) ||
                !CreateEmbeddedKernel(device, chainRoot / L"PortVerifyCmpUNet.dxil", kVerifyCmp_))
            {
                LogMsg("\"state\":\"verify_unavailable\",\"reason\":\"verify_pso_failed\"");
                verifyRequested_ = false;
            }
        }

        for (int sc = 0; sc < 3; ++sc)
        {
            for (uint32_t i = 0; i < kUNetSteps; ++i)
            {
                const std::string& fn = manifest_[sc][i].file;
                if (kernels_.find(fn) == kernels_.end())
                {
                    Kernel k;
                    if (!CreateEmbeddedKernel(device, backendDir / fn, k))
                    {
                        LogMsg(std::string("\"state\":\"unavailable\",\"arch\":\"") + archTag +
                               "\",\"reason\":\"kernel_pso_failed\",\"file\":\"" + fn + "\"");
                        ResetUnlocked();
                        return false;
                    }
                    kernels_.emplace(fn, std::move(k));
                }
            }
        }

        device_ = device;
        descInc_ = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        shadersReady_ = (descInc_ > 0u);
        activeArch_ = amdExtLayout;
        const bool enabled = ShouldEnableUNetChain(gpuArch, isNativeAmdExt, amdExtLayout, selfTestMatches_, envMode, shadersReady_);
        ready_.store(enabled, std::memory_order_release);
        if (enabled)
        {
            LogMsg(std::string("\"state\":\"ready\",\"arch\":\"") + archTag +
                   "\",\"backend\":\"" + backendTag + "\",\"" + matchKey + "\":256,\"kernels\":" +
                   std::to_string(kernels_.size()) + ",\"verify\":" + (verifyRequested_ ? "true" : "false"));
        }
        return enabled;
    }

    void Disable(const char* reason) noexcept
    {
        std::lock_guard lock(mutex_);
        if (ready_.exchange(false, std::memory_order_acq_rel))
        {
            active_.store(false, std::memory_order_release);
            LogMsg(std::string("\"state\":\"disabled\",\"reason\":\"") + (reason ? reason : "disabled") + "\"");
        }
        for (auto& kv : contexts_)
            RetireContextUnlocked(kv.second);
        contexts_.clear();
    }

    void OnContextDestroyed(xefgd_handle_t context) noexcept
    {
        if (!context)
            return;
        std::lock_guard lock(mutex_);
        auto it = contexts_.find(context);
        if (it != contexts_.end())
        {
            RetireContextUnlocked(it->second);
            contexts_.erase(it);
        }
        if (contexts_.empty())
            active_.store(false, std::memory_order_release);
    }

    void SetCommandListDispatchers(
        void (STDMETHODCALLTYPE* setRootSig)(ID3D12GraphicsCommandList*, ID3D12RootSignature*),
        void (STDMETHODCALLTYPE* setPso)(ID3D12GraphicsCommandList*, ID3D12PipelineState*),
        void (STDMETHODCALLTYPE* setRootTable)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_DESCRIPTOR_HANDLE),
        void (STDMETHODCALLTYPE* setRootConsts)(ID3D12GraphicsCommandList*, UINT, UINT, const void*, UINT),
        void (STDMETHODCALLTYPE* setRootCbv)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_VIRTUAL_ADDRESS),
        void (STDMETHODCALLTYPE* setRootSrv)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_VIRTUAL_ADDRESS),
        void (STDMETHODCALLTYPE* setRootUav)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_VIRTUAL_ADDRESS),
        void (STDMETHODCALLTYPE* dispatch)(ID3D12GraphicsCommandList*, UINT, UINT, UINT)) noexcept
    {
        std::lock_guard lock(mutex_);
        cb_.setRootSig = setRootSig;
        cb_.setPso = setPso;
        cb_.setRootTable = setRootTable;
        cb_.setRootConsts = setRootConsts;
        cb_.setRootCbv = setRootCbv;
        cb_.setRootSrv = setRootSrv;
        cb_.setRootUav = setRootUav;
        cb_.dispatch = dispatch;
    }

    bool Ready() const noexcept
    {
        return ready_.load(std::memory_order_acquire) && !failed_.load(std::memory_order_acquire);
    }

    bool Active() const noexcept
    {
        return Ready() && active_.load(std::memory_order_acquire);
    }

    bool VerifiedExact() const noexcept
    {
        return verifiedExact_.load(std::memory_order_acquire);
    }

    bool OptInAvailable() const noexcept
    {
        return optInAvailable_.load(std::memory_order_acquire);
    }

    int SelfTestMatches() const noexcept { return selfTestMatches_; }

    // Called BEFORE HookDispatch decides whether to execute the stock/per-layer Dispatch.
    // Returns true if the caller should SKIP the per-layer Dispatch (chain consumed this step).
    bool OnPreDispatch(xefgd_handle_t context, ID3D12GraphicsCommandList* list,
                       uint8_t layerIdx, uint32_t constW, uint32_t constH,
                       uint64_t param0TablePtr, uint64_t param1TablePtr,
                       const ComputeRootState& hostRootState, ID3D12PipelineState* stockPso,
                       FrameCapture& cap) noexcept
    {
        // Without the host root signature RestoreHostState cannot rebind it after the chain's own
        // root signatures, so XeFG's next dispatch would run with a mismatched signature: stay per-layer.
        if (!Ready() || !context || !list || !param0TablePtr || !param1TablePtr || !hostRootState.rootSig)
            return false;

        std::lock_guard lock(mutex_);
        if (!Ready())
            return false;

        ContextChain& ctx = contexts_[context];

        // Poll any in-flight verification readback (zero GPU stall).
        if (ctx.verify.outcome == UNetVerifyOutcome::Pending)
            PollVerifyUnlocked(ctx);

        if (failed_.load(std::memory_order_acquire))
            return false;

        const bool canExecuteChain = ctx.repacked && ctx.resAllocated &&
            (!verifyRequested_ || ctx.verify.outcome == UNetVerifyOutcome::Exact);

        // Step 0 check: decide whether this 12-dispatch U-Net invocation skips into chain mode or captures/warms up.
        if (cap.step == 0u)
        {
            if (layerIdx != kUNetDefs[0].layerIdx)
                return false;

            if (canExecuteChain && constW == ctx.baseW && constH == ctx.baseH &&
                param1TablePtr == ctx.weightTables[0])
            {
                cap.skipping = true;
                cap.capturing = false;
                cap.inTexTablePtr = param0TablePtr;
                cap.step = 1u;
                return true; // Skip step 0 per-layer dispatch; chain will run at step 11.
            }

            // Capture this full 12-step pass while letting per-layer native amd_ext render cleanly.
            cap.skipping = false;
            cap.capturing = true;
            cap.layerIdx[0] = layerIdx;
            cap.constW[0] = constW;
            cap.constH[0] = constH;
            cap.param0Table[0] = param0TablePtr;
            cap.param1Table[0] = param1TablePtr;
            cap.step = 1u;
            return false;
        }

        // Steady-state skipping path (steps 1..11)
        if (cap.skipping)
        {
            const uint32_t s = cap.step;
            if (s >= kUNetSteps || layerIdx != kUNetDefs[s].layerIdx || param1TablePtr != ctx.weightTables[s])
            {
                // Unexpected mid-chain divergence: fall back to per-layer cleanly.
                cap.Reset();
                failed_.store(true, std::memory_order_release);
                active_.store(false, std::memory_order_release);
                LogMsg("\"state\":\"fallback\",\"reason\":\"mid_chain_shape_mismatch\",\"step\":" + std::to_string(s));
                return false;
            }

            if (s + 1u < kUNetSteps)
            {
                cap.step = s + 1u;
                return true; // Skip steps 1..10
            }

            // Step 11 (final U-Net step): execute the entire 12-step Wave Matrix chain now!
            const D3D12_GPU_DESCRIPTOR_HANDLE inTexH{ cap.inTexTablePtr };
            const D3D12_GPU_DESCRIPTOR_HANDLE skipTexH{ param0TablePtr + uint64_t(descInc_) };
            const D3D12_GPU_DESCRIPTOR_HANDLE outTexH{ param0TablePtr + uint64_t(descInc_) * 2ull };

            RecordUNetChainUnlocked(list, ctx, inTexH, skipTexH, outTexH);
            RestoreHostState(list, hostRootState, stockPso);

            if (!active_.exchange(true, std::memory_order_acq_rel))
            {
                const char* archLabel = (activeArch_ == UNetArch::Rdna3) ? "RDNA 3" : "RDNA 4";
                LogMsg(std::string("\"state\":\"active\",\"route\":\"D3D12 amd_ext + U-Net chain (") +
                       archLabel + ")\",\"res\":\"" +
                       std::to_string(ctx.baseW) + "x" + std::to_string(ctx.baseH) + "\"");
            }
            cap.Reset();
            return true;
        }

        // Capturing path (steps 1..11): let per-layer run, record metadata; OnPostDispatch finalizes at step 11.
        if (cap.capturing)
        {
            const uint32_t s = cap.step;
            if (s < kUNetSteps && layerIdx == kUNetDefs[s].layerIdx)
            {
                cap.layerIdx[s] = layerIdx;
                cap.constW[s] = constW;
                cap.constH[s] = constH;
                cap.param0Table[s] = param0TablePtr;
                cap.param1Table[s] = param1TablePtr;
                cap.step = s + 1u;
            }
            else
            {
                cap.Reset();
            }
        }
        return false;
    }

    // Called AFTER per-layer Dispatch executes on a capturing frame; finalizes weight repack & optional verify at step 11.
    void OnPostDispatch(xefgd_handle_t context, ID3D12GraphicsCommandList* list,
                        const ComputeRootState& hostRootState, ID3D12PipelineState* stockPso,
                        FrameCapture& cap) noexcept
    {
        if (!cap.capturing || cap.step != kUNetSteps || !Ready() || !context || !list || !hostRootState.rootSig)
            return;

        std::lock_guard lock(mutex_);
        if (!Ready())
        {
            cap.Reset();
            return;
        }

        uint32_t outW[kUNetSteps]{};
        uint32_t outH[kUNetSteps]{};
        if (!ValidateUNetChain(cap.layerIdx, cap.constW, cap.constH, outW, outH))
        {
            cap.Reset();
            return;
        }

        ContextChain& ctx = contexts_[context];
        const uint32_t newW = cap.constW[0];
        const uint32_t newH = cap.constH[0];
        const int newSc = UNetSizeClass(newW, newH);

        // Allocate or reallocate resolution-dependent halo-padded intermediates.
        if (!ctx.resAllocated || ctx.baseW != newW || ctx.baseH != newH || ctx.sizeClass != newSc)
        {
            if (!AllocateResolutionBuffersUnlocked(ctx, newW, newH, newSc, outW, outH))
            {
                failed_.store(true, std::memory_order_release);
                active_.store(false, std::memory_order_release);
                LogMsg("\"state\":\"fallback\",\"reason\":\"tensor_alloc_failed\"");
                cap.Reset();
                return;
            }
        }

        // One-time GPU weight & scale/bias repacking per context (or if XeFG recreated weight tables).
        bool weightsChanged = !ctx.repacked;
        for (uint32_t i = 0; i < kUNetSteps && !weightsChanged; ++i)
        {
            if (ctx.weightTables[i] != cap.param1Table[i])
                weightsChanged = true;
        }

        if (weightsChanged)
        {
            ++ctx.repackCount;
            if (IsWeightRepackExcessive(ctx.repackCount))
            {
                failed_.store(true, std::memory_order_release);
                active_.store(false, std::memory_order_release);
                RetireContextUnlocked(ctx);
                LogMsg("\"state\":\"fallback\",\"reason\":\"weight_tables_unstable\",\"repacks\":" +
                       std::to_string(ctx.repackCount));
                RestoreHostState(list, hostRootState, stockPso);
                cap.Reset();
                return;
            }
            if (!AllocateAndRepackWeightsUnlocked(list, ctx, cap.param1Table))
            {
                failed_.store(true, std::memory_order_release);
                active_.store(false, std::memory_order_release);
                LogMsg("\"state\":\"fallback\",\"reason\":\"weight_repack_failed\"");
                RestoreHostState(list, hostRootState, stockPso);
                cap.Reset();
                return;
            }
        }

        // Optional in-game XEFG_NATIVE_CHAIN_VERIFY=1: snapshot per-layer OutTex, run chain, compare byte-for-byte.
        if (verifyRequested_ && ctx.verify.outcome == UNetVerifyOutcome::NotRequested)
        {
            const D3D12_GPU_DESCRIPTOR_HANDLE inTexH{ cap.param0Table[0] };
            const D3D12_GPU_DESCRIPTOR_HANDLE skipTexH{ cap.param0Table[11] + uint64_t(descInc_) };
            const D3D12_GPU_DESCRIPTOR_HANDLE outTexH{ cap.param0Table[11] + uint64_t(descInc_) * 2ull };
            StartInGameVerifyUnlocked(list, ctx, inTexH, skipTexH, outTexH);
        }

        RestoreHostState(list, hostRootState, stockPso);
        cap.Reset();
    }

private:
    void LogMsg(const std::string& fields) const noexcept
    {
        if (cb_.log)
            cb_.log("unet_chain", fields);
    }

    void Retire(ComPtr<ID3D12Resource>& res) const noexcept
    {
        if (!res)
            return;
        if (cb_.retireResource)
            cb_.retireResource(std::move(res));
        else
            res.Reset();
    }

    static void NameResource(ID3D12Resource* res, const char* purpose, uint32_t index) noexcept
    {
        if (!res)
            return;
        wchar_t buf[96]{};
        std::string s = std::string(purpose) + " #" + std::to_string(index);
        size_t n = 0;
        for (char c : s)
        {
            if (n + 1 >= std::size(buf))
                break;
            buf[n++] = static_cast<wchar_t>(static_cast<unsigned char>(c));
        }
        buf[n] = L'\0';
        (void)res->SetName(buf);
    }

    bool CreateBuffer(uint64_t bytes, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_FLAGS flags,
                      D3D12_RESOURCE_STATES state, const char* purpose, uint32_t idx,
                      ComPtr<ID3D12Resource>& out) const noexcept
    {
        if (!device_ || bytes == 0)
            return false;
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = heap;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = bytes;
        rd.Height = 1;
        rd.DepthOrArraySize = 1;
        rd.MipLevels = 1;
        rd.Format = DXGI_FORMAT_UNKNOWN;
        rd.SampleDesc.Count = 1;
        rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        rd.Flags = flags;
        if (FAILED(device_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_PPV_ARGS(&out))) || !out)
            return false;
        NameResource(out.Get(), purpose, idx);
        return true;
    }

    static void UavBarrier(ID3D12GraphicsCommandList* list) noexcept
    {
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        list->ResourceBarrier(1, &b);
    }

    static void Transition(ID3D12GraphicsCommandList* list, ID3D12Resource* res,
                           D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) noexcept
    {
        if (before == after || !res)
            return;
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = res;
        b.Transition.StateBefore = before;
        b.Transition.StateAfter = after;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        list->ResourceBarrier(1, &b);
    }

    void RestoreHostState(ID3D12GraphicsCommandList* list, const ComputeRootState& hostRootState,
                          ID3D12PipelineState* pso) const noexcept
    {
        hostRootState.Replay(list, cb_);
        if (pso && cb_.setPso)
            cb_.setPso(list, pso);
    }

    static bool LoadFileBytes(const std::filesystem::path& path, std::vector<uint8_t>& out) noexcept
    {
        try
        {
            std::error_code ec;
            const auto sz = std::filesystem::file_size(path, ec);
            if (ec || sz < 32 || sz > 8 * 1024 * 1024)
                return false;
            std::ifstream in(path, std::ios::binary);
            if (!in)
                return false;
            out.resize(static_cast<size_t>(sz));
            return static_cast<bool>(in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(sz)));
        }
        catch (...)
        {
            return false;
        }
    }

    static bool CreateEmbeddedKernel(ID3D12Device* dev, const std::filesystem::path& dxilPath, Kernel& out) noexcept
    {
        std::vector<uint8_t> bytes;
        if (!LoadFileBytes(dxilPath, bytes))
            return false;
        if (FAILED(dev->CreateRootSignature(0, bytes.data(), bytes.size(), IID_PPV_ARGS(&out.rs))) || !out.rs)
            return false;
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
        pd.pRootSignature = out.rs.Get();
        pd.CS = { bytes.data(), bytes.size() };
        return SUCCEEDED(dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&out.pso))) && out.pso != nullptr;
    }

    bool LoadManifest(const std::filesystem::path& tsvPath) noexcept
    {
        try
        {
            std::ifstream in(tsvPath);
            if (!in)
                return false;
            std::string line;
            if (!std::getline(in, line))
                return false;
            int count = 0;
            while (std::getline(in, line))
            {
                if (line.empty())
                    continue;
                std::stringstream ss(line);
                std::string tok[10];
                for (int i = 0; i < 10; ++i)
                {
                    if (!std::getline(ss, tok[i], '\t'))
                        return false;
                }
                const int sc = std::stoi(tok[0]);
                const int step = std::stoi(tok[1]);
                if (sc < 0 || sc >= 3 || step < 0 || step >= int(kUNetSteps))
                    return false;
                manifest_[sc][step] = {
                    tok[2],
                    static_cast<uint32_t>(std::stoul(tok[3])),
                    static_cast<uint32_t>(std::stoul(tok[4])),
                    static_cast<uint32_t>(std::stoul(tok[5])),
                    static_cast<uint32_t>(std::stoul(tok[6])),
                    std::stoi(tok[7]) != 0
                };
                ++count;
            }
            return count == 36;
        }
        catch (...)
        {
            return false;
        }
    }

    int RunWaveMatrixSelfTest(ID3D12Device* dev, const std::filesystem::path& dxilPath) noexcept
    {
        Kernel k;
        if (!CreateEmbeddedKernel(dev, dxilPath, k))
            return -1;

        D3D12_COMMAND_QUEUE_DESC qd{};
        qd.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        ComPtr<ID3D12CommandQueue> queue;
        ComPtr<ID3D12CommandAllocator> alloc;
        ComPtr<ID3D12GraphicsCommandList> list;
        ComPtr<ID3D12Fence> fence;
        if (FAILED(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue))) ||
            FAILED(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&alloc))) ||
            FAILED(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, alloc.Get(), k.pso.Get(), IID_PPV_ARGS(&list))) ||
            FAILED(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))))
            return -1;

        int8_t a[256]{}, b[256]{};
        int32_t c[256]{}, expected[256]{};
        uint32_t s = 0x13579BDFu;
        auto next = [&]() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; };
        for (int i = 0; i < 256; ++i)
        {
            a[i] = static_cast<int8_t>(next() >> 24);
            b[i] = static_cast<int8_t>(next() >> 24);
            c[i] = static_cast<int32_t>((next() >> 16) % 10001u) - 5000;
        }
        for (int i = 0; i < 16; ++i)
        {
            for (int j = 0; j < 16; ++j)
            {
                int32_t sum = c[i * 16 + j];
                for (int kk = 0; kk < 16; ++kk)
                    sum += int32_t(a[i * 16 + kk]) * int32_t(b[j * 16 + kk]);
                expected[i * 16 + j] = sum;
            }
        }

        device_ = dev;
        ComPtr<ID3D12Resource> inBuf, outBuf, magicBuf, rbBuf;
        const bool ok =
            CreateBuffer(1536, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, "xefg_unet_selftest_in", 0, inBuf) &&
            CreateBuffer(1024, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "xefg_unet_selftest_out", 0, outBuf) &&
            CreateBuffer(4096, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, "xefg_unet_selftest_magic", 0, magicBuf) &&
            CreateBuffer(1024, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, "xefg_unet_selftest_rb", 0, rbBuf);
        if (!ok)
            return -1;

        void* ptr = nullptr;
        if (FAILED(inBuf->Map(0, nullptr, &ptr)) || !ptr)
            return -1;
        std::memcpy(ptr, a, 256);
        std::memcpy(static_cast<uint8_t*>(ptr) + 256, b, 256);
        std::memcpy(static_cast<uint8_t*>(ptr) + 512, c, 1024);
        inBuf->Unmap(0, nullptr);

        list->SetComputeRootSignature(k.rs.Get());
        list->SetComputeRootShaderResourceView(0, inBuf->GetGPUVirtualAddress());
        list->SetComputeRootUnorderedAccessView(1, outBuf->GetGPUVirtualAddress());
        list->SetComputeRootUnorderedAccessView(2, magicBuf->GetGPUVirtualAddress());
        list->Dispatch(1, 1, 1);
        Transition(list.Get(), outBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        list->CopyResource(rbBuf.Get(), outBuf.Get());
        if (FAILED(list->Close()))
            return -1;

        HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!ev)
            return -1;
        ID3D12CommandList* lists[] = { list.Get() };
        queue->ExecuteCommandLists(1, lists);
        if (FAILED(queue->Signal(fence.Get(), 1)) || FAILED(fence->SetEventOnCompletion(1, ev)))
        {
            CloseHandle(ev);
            return -1;
        }
        const DWORD waitRes = WaitForSingleObject(ev, 5000);
        CloseHandle(ev);
        if (waitRes != WAIT_OBJECT_0)
            return -1;

        if (FAILED(rbBuf->Map(0, nullptr, &ptr)) || !ptr)
            return -1;
        const auto* got = static_cast<const int32_t*>(ptr);
        int matches = 0;
        for (int i = 0; i < 256; ++i)
            matches += (got[i] == expected[i]) ? 1 : 0;
        rbBuf->Unmap(0, nullptr);
        return matches;
    }

    bool AllocateResolutionBuffersUnlocked(ContextChain& ctx, uint32_t baseW, uint32_t baseH, int sc,
                                           const uint32_t outW[kUNetSteps], const uint32_t outH[kUNetSteps]) noexcept
    {
        // Retire previous resolution buffers safely via DeferredDestroy.
        for (auto& t : ctx.privT)
            Retire(t.buf);
        for (auto& u : ctx.privUp)
            Retire(u.buf);
        ctx.resAllocated = false;

        if (!ctx.magicBuf && !CreateBuffer(4096, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                           D3D12_RESOURCE_STATE_COMMON, "xefg_unet_magic", 0, ctx.magicBuf))
            return false;

        auto allocTensor = [&](uint32_t w, uint32_t h, uint32_t ch, const char* name, uint32_t idx, PrivateTensor& t) -> bool {
            t = {};
            t.w = w;
            t.h = h;
            t.ch = ch;
            t.padded = ((w + 15u) / 16u) * 16u + 18u;
            t.rows = h + 4u;
            const uint64_t bytes = uint64_t(ch / 16u) * uint64_t(t.rows) * uint64_t(t.padded) * 16ull + 65536ull;
            return CreateBuffer(bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                D3D12_RESOURCE_STATE_COMMON, name, idx, t.buf);
        };

        for (uint32_t i = 0; i < kUNetSteps; ++i)
        {
            const auto& d = kUNetDefs[i];
            if (i + 1u < kUNetSteps && !allocTensor(outW[i], outH[i], d.cout, "xefg_unet_priv_t", i, ctx.privT[i]))
                return false;
            if (d.kind == UNetKind::Up && !manifest_[sc][i].fused &&
                !allocTensor(outW[i], outH[i], d.cin, "xefg_unet_priv_up", i, ctx.privUp[i]))
                return false;
        }

        ctx.baseW = baseW;
        ctx.baseH = baseH;
        ctx.sizeClass = sc;
        std::memcpy(ctx.outW, outW, sizeof(ctx.outW));
        std::memcpy(ctx.outH, outH, sizeof(ctx.outH));
        ctx.resAllocated = true;
        return true;
    }

    bool AllocateAndRepackWeightsUnlocked(ID3D12GraphicsCommandList* list, ContextChain& ctx,
                                          const uint64_t param1Table[kUNetSteps]) noexcept
    {
        for (uint32_t i = 0; i < kUNetSteps; ++i)
        {
            Retire(ctx.repackedW[i]);
            Retire(ctx.repackedP[i]);
            const auto& d = kUNetDefs[i];
            const uint64_t wBytes = uint64_t(d.cout) * 9ull * uint64_t(d.cin);
            const uint64_t pBytes = uint64_t(d.cout) * 8ull;
            if (!CreateBuffer(wBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                              D3D12_RESOURCE_STATE_COMMON, "xefg_unet_repack_w", i, ctx.repackedW[i]) ||
                !CreateBuffer(pBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                              D3D12_RESOURCE_STATE_COMMON, "xefg_unet_repack_p", i, ctx.repackedP[i]))
                return false;
        }

        for (uint32_t i = 0; i < kUNetSteps; ++i)
        {
            const auto& d = kUNetDefs[i];
            const uint32_t dwords = uint32_t(d.cout) * 9u * uint32_t(d.cin) / 4u;
            const D3D12_GPU_DESCRIPTOR_HANDLE wSrv{ param1Table[i] };
            const D3D12_GPU_DESCRIPTOR_HANDLE sSrv{ param1Table[i] + uint64_t(descInc_) };
            const D3D12_GPU_DESCRIPTOR_HANDLE bSrv{ param1Table[i] + uint64_t(descInc_) * 2ull };

            cb_.setRootSig(list, kRepackW_.rs.Get());
            cb_.setPso(list, kRepackW_.pso.Get());
            const uint32_t kw[4] = { dwords, d.cout, d.cin, 0u };
            cb_.setRootConsts(list, 0, 4, kw, 0);
            cb_.setRootTable(list, 1, wSrv);
            cb_.setRootTable(list, 2, wSrv);
            cb_.setRootUav(list, 3, ctx.repackedW[i]->GetGPUVirtualAddress());
            cb_.dispatch(list, (dwords + 63u) / 64u, 1, 1);

            cb_.setRootSig(list, kRepackP_.rs.Get());
            cb_.setPso(list, kRepackP_.pso.Get());
            const uint32_t kp[4] = { 2u * d.cout, d.cout, 0u, 0u };
            cb_.setRootConsts(list, 0, 4, kp, 0);
            cb_.setRootTable(list, 1, sSrv);
            cb_.setRootTable(list, 2, bSrv);
            cb_.setRootUav(list, 3, ctx.repackedP[i]->GetGPUVirtualAddress());
            cb_.dispatch(list, (2u * d.cout + 63u) / 64u, 1, 1);

            Transition(list, ctx.repackedW[i].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            Transition(list, ctx.repackedP[i].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            ctx.weightTables[i] = param1Table[i];
        }

        ctx.repacked = true;
        return true;
    }

    void RecordUNetChainUnlocked(ID3D12GraphicsCommandList* list, const ContextChain& ctx,
                                 D3D12_GPU_DESCRIPTOR_HANDLE inTexH,
                                 D3D12_GPU_DESCRIPTOR_HANDLE skipTexH,
                                 D3D12_GPU_DESCRIPTOR_HANDLE outTexH) const noexcept
    {
        const int sc = ctx.sizeClass;
        for (uint32_t i = 0; i < kUNetSteps; ++i)
        {
            const auto& d = kUNetDefs[i];
            const auto& v = manifest_[sc][i];
            const PrivateTensor* in = (i > 0u) ? &ctx.privT[i - 1u] : nullptr;
            const PrivateTensor* skip = (d.kind == UNetKind::Up && d.skip >= 0) ? &ctx.privT[d.skip] : nullptr;

            if (d.kind == UNetKind::Up && !v.fused)
            {
                const PrivateTensor& up = ctx.privUp[i];
                const Kernel& ku = skip ? kUp_ : kUpTex_;
                cb_.setRootSig(list, ku.rs.Get());
                cb_.setPso(list, ku.pso.Get());
                const uint32_t cUp[12] = {
                    up.w, up.h, up.padded, up.rows,
                    in->padded, in->rows,
                    skip ? skip->padded : 0u, skip ? skip->rows : 0u,
                    0u, 0u, 0u, 0u
                };
                cb_.setRootConsts(list, 0, 12, cUp, 0);
                cb_.setRootUav(list, 1, in->buf->GetGPUVirtualAddress());
                cb_.setRootUav(list, 2, (skip ? skip : in)->buf->GetGPUVirtualAddress());
                cb_.setRootUav(list, 3, up.buf->GetGPUVirtualAddress());
                if (!skip)
                    cb_.setRootTable(list, 4, skipTexH);
                cb_.dispatch(list, (up.w * up.h + 63u) / 64u, uint32_t(d.cin) / 16u, 1u);
                UavBarrier(list);
                in = &up;
            }

            const bool pool = (d.kind == UNetKind::Pool);
            const bool vertical = pool || v.fused;
            const uint32_t convW = pool ? 2u * ctx.outW[i] : ctx.outW[i];
            const uint32_t convH = pool ? 2u * ctx.outH[i] : ctx.outH[i];
            const uint32_t tilesX = (convW + 15u) / 16u;
            const uint32_t unitsX = vertical ? tilesX : (tilesX + v.mt - 1u) / v.mt;
            const uint32_t unitsY = pool ? ctx.outH[i] : (vertical ? (convH + v.mt - 1u) / v.mt : convH);
            const PrivateTensor* out = (i + 1u < kUNetSteps) ? &ctx.privT[i] : nullptr;
            const uint32_t kc[12] = {
                convW, convH, out ? out->padded : 0u, unitsX,
                in ? in->rows : 0u, in ? in->padded : 0u,
                ctx.outW[i], ctx.outH[i], out ? out->rows : 0u, unitsY,
                skip ? skip->padded : 0u, skip ? skip->rows : 0u
            };
            const Kernel& k = kernels_.at(v.file);
            cb_.setRootSig(list, k.rs.Get());
            cb_.setPso(list, k.pso.Get());
            cb_.setRootConsts(list, 0, 12, kc, 0);
            cb_.setRootUav(list, 1, (in ? in->buf : ctx.magicBuf)->GetGPUVirtualAddress());
            cb_.setRootSrv(list, 2, ctx.repackedW[i]->GetGPUVirtualAddress());
            cb_.setRootSrv(list, 3, ctx.repackedP[i]->GetGPUVirtualAddress());
            cb_.setRootSrv(list, 4, ctx.repackedP[i]->GetGPUVirtualAddress() + uint64_t(d.cout) * 4ull);
            cb_.setRootUav(list, 5, (out ? out->buf : ctx.magicBuf)->GetGPUVirtualAddress());

            UINT slot = 6;
            if (i == 0u)
                cb_.setRootTable(list, slot++, inTexH);
            else if (v.fused && !skip)
                cb_.setRootTable(list, slot++, skipTexH);
            else if (v.fused)
                cb_.setRootUav(list, slot++, skip->buf->GetGPUVirtualAddress());
            if (!out)
                cb_.setRootTable(list, slot++, outTexH);
            cb_.setRootUav(list, slot++, ctx.magicBuf->GetGPUVirtualAddress());

            cb_.dispatch(list, (unitsX * unitsY + v.waves - 1u) / v.waves, uint32_t(d.cout) / 16u / v.nt, 1u);
            UavBarrier(list);
        }
    }

    // Subgraph invariant (confirmed against upstream dlssg-to-xefg NetworkPort.cpp & Model 16 U-Net topology):
    // steps 0..10 intermediate textures are consumed exclusively within steps 1..11; post-U-Net refinement reads
    // only step 11's OutTex (3ed03daf). Therefore byte-exact parity on OutTex proves the U-Net subgraph itself,
    // while in-game visual / A-B testing confirms end-to-end final frame output.
    void StartInGameVerifyUnlocked(ID3D12GraphicsCommandList* list, ContextChain& ctx,
                                   D3D12_GPU_DESCRIPTOR_HANDLE inTexH,
                                   D3D12_GPU_DESCRIPTOR_HANDLE skipTexH,
                                   D3D12_GPU_DESCRIPTOR_HANDLE outTexH) noexcept
    {
        if (!kVerifySnap_.pso || !kVerifyCmp_.pso)
        {
            ctx.verify.outcome = UNetVerifyOutcome::Error;
            return;
        }
        const uint32_t W = ctx.baseW;
        const uint32_t H = ctx.baseH;
        const uint64_t snapBytes = uint64_t(W) * uint64_t(H) * 16ull;

        RetireVerifyUnlocked(ctx.verify);
        if (!CreateBuffer(snapBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                          D3D12_RESOURCE_STATE_COMMON, "xefg_unet_verify_snap", 0, ctx.verify.snapBuf) ||
            !CreateBuffer(64, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                          D3D12_RESOURCE_STATE_COPY_DEST, "xefg_unet_verify_res", 0, ctx.verify.resBuf) ||
            !CreateBuffer(64, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
                          D3D12_RESOURCE_STATE_COPY_DEST, "xefg_unet_verify_rb", 0, ctx.verify.rbBuf) ||
            !CreateBuffer(64, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
                          D3D12_RESOURCE_STATE_GENERIC_READ, "xefg_unet_verify_zero", 0, ctx.verify.zeroUpBuf))
        {
            RetireVerifyUnlocked(ctx.verify);
            ctx.verify.outcome = UNetVerifyOutcome::Error;
            failed_.store(true, std::memory_order_release);
            LogMsg("\"state\":\"verify_error\",\"reason\":\"alloc_failed\"");
            return;
        }

        void* zp = nullptr;
        if (SUCCEEDED(ctx.verify.zeroUpBuf->Map(0, nullptr, &zp)) && zp)
        {
            std::memset(zp, 0, 64);
            ctx.verify.zeroUpBuf->Unmap(0, nullptr);
        }
        void* rbp = nullptr;
        if (FAILED(ctx.verify.rbBuf->Map(0, nullptr, &rbp)) || !rbp)
        {
            RetireVerifyUnlocked(ctx.verify);
            ctx.verify.outcome = UNetVerifyOutcome::Error;
            failed_.store(true, std::memory_order_release);
            return;
        }
        std::memset(rbp, 0, 64);
        ctx.verify.rbMapped = static_cast<const uint32_t*>(rbp);
        ctx.verify.width = W;
        ctx.verify.height = H;
        ctx.verify.waitFrames = 0;

        // 1. Snapshot per-layer reference OutTex -> snapBuf
        UavBarrier(list);
        const uint32_t vc[4] = { W, H, 0u, 0u };
        cb_.setRootSig(list, kVerifySnap_.rs.Get());
        cb_.setPso(list, kVerifySnap_.pso.Get());
        cb_.setRootConsts(list, 0, 4, vc, 0);
        cb_.setRootTable(list, 1, outTexH);
        cb_.setRootUav(list, 2, ctx.verify.snapBuf->GetGPUVirtualAddress());
        cb_.dispatch(list, (W + 7u) / 8u, (H + 7u) / 8u, 1u);
        UavBarrier(list);

        // 2. Execute 12-step U-Net chain on same InTex -> OutTex
        RecordUNetChainUnlocked(list, ctx, inTexH, skipTexH, outTexH);

        // 3. Zero resBuf and run byte-for-byte comparison OutTex vs snapBuf
        list->CopyResource(ctx.verify.resBuf.Get(), ctx.verify.zeroUpBuf.Get());
        Transition(list, ctx.verify.resBuf.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        cb_.setRootSig(list, kVerifyCmp_.rs.Get());
        cb_.setPso(list, kVerifyCmp_.pso.Get());
        cb_.setRootConsts(list, 0, 4, vc, 0);
        cb_.setRootTable(list, 1, outTexH);
        cb_.setRootUav(list, 2, ctx.verify.snapBuf->GetGPUVirtualAddress());
        cb_.setRootUav(list, 3, ctx.verify.resBuf->GetGPUVirtualAddress());
        cb_.dispatch(list, (W + 7u) / 8u, (H + 7u) / 8u, 1u);
        UavBarrier(list);
        Transition(list, ctx.verify.resBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        list->CopyResource(ctx.verify.rbBuf.Get(), ctx.verify.resBuf.Get());

        ctx.verify.outcome = UNetVerifyOutcome::Pending;
        LogMsg("\"state\":\"verify_dispatched\",\"res\":\"" + std::to_string(W) + "x" + std::to_string(H) + "\"");
    }

    void PollVerifyUnlocked(ContextChain& ctx) noexcept
    {
        auto& v = ctx.verify;
        if (v.outcome != UNetVerifyOutcome::Pending || !v.rbMapped)
            return;

        ++v.waitFrames;
        const uint32_t expectedPixels = v.width * v.height;
        const uint32_t donePixels = v.rbMapped[14];
        if (donePixels != expectedPixels)
        {
            if (v.waitFrames >= 120u)
            {
                v.outcome = UNetVerifyOutcome::Error;
                failed_.store(true, std::memory_order_release);
                active_.store(false, std::memory_order_release);
                LogMsg("\"state\":\"verify_timeout\",\"done_pixels\":" + std::to_string(donePixels) +
                       ",\"expected_pixels\":" + std::to_string(expectedPixels));
                RetireVerifyUnlocked(v);
            }
            return;
        }

        const uint32_t mismatchPixels = v.rbMapped[0];
        const uint32_t mismatchBytes = v.rbMapped[1];
        if (mismatchBytes == 0u)
        {
            v.outcome = UNetVerifyOutcome::Exact;
            verifiedExact_.store(true, std::memory_order_release);
            LogMsg("\"state\":\"verify_exact\",\"result\":\"EXACT\",\"res\":\"" +
                   std::to_string(v.width) + "x" + std::to_string(v.height) +
                   "\",\"bytes\":" + std::to_string(uint64_t(expectedPixels) * 16ull));
            RetireVerifyUnlocked(v);
        }
        else
        {
            v.outcome = UNetVerifyOutcome::Mismatch;
            failed_.store(true, std::memory_order_release);
            active_.store(false, std::memory_order_release);
            LogMsg("\"state\":\"verify_mismatch\",\"result\":\"MISMATCH\",\"res\":\"" +
                   std::to_string(v.width) + "x" + std::to_string(v.height) +
                   "\",\"mismatch_pixels\":" + std::to_string(mismatchPixels) +
                   ",\"mismatch_bytes\":" + std::to_string(mismatchBytes) +
                   ",\"first_x\":" + std::to_string(v.rbMapped[3]) +
                   ",\"first_y\":" + std::to_string(v.rbMapped[4]) +
                   ",\"ref0\":\"" + adapter_identity::Hex32(v.rbMapped[5]) +
                   "\",\"cand0\":\"" + adapter_identity::Hex32(v.rbMapped[9]) + "\"");
            RetireVerifyUnlocked(v);
            RetireContextUnlocked(ctx);
        }
    }

    void RetireVerifyUnlocked(VerifyState& v) const noexcept
    {
        if (v.rbBuf && v.rbMapped)
        {
            v.rbBuf->Unmap(0, nullptr);
            v.rbMapped = nullptr;
        }
        Retire(v.snapBuf);
        Retire(v.resBuf);
        Retire(v.rbBuf);
        Retire(v.zeroUpBuf);
    }

    void RetireContextUnlocked(ContextChain& ctx) const noexcept
    {
        RetireVerifyUnlocked(ctx.verify);
        for (auto& w : ctx.repackedW)
            Retire(w);
        for (auto& p : ctx.repackedP)
            Retire(p);
        for (auto& t : ctx.privT)
            Retire(t.buf);
        for (auto& u : ctx.privUp)
            Retire(u.buf);
        Retire(ctx.magicBuf);
        ctx.repacked = false;
        ctx.resAllocated = false;
    }

    void ResetUnlocked() noexcept
    {
        for (auto& kv : contexts_)
            RetireContextUnlocked(kv.second);
        contexts_.clear();
        kernels_.clear();
        kRepackW_ = {};
        kRepackP_ = {};
        kUp_ = {};
        kUpTex_ = {};
        kVerifySnap_ = {};
        kVerifyCmp_ = {};
        device_ = nullptr;
        descInc_ = 0;
        selfTestMatches_ = -1;
        shadersReady_ = false;
        ready_.store(false, std::memory_order_release);
        active_.store(false, std::memory_order_release);
        failed_.store(false, std::memory_order_release);
        verifiedExact_.store(false, std::memory_order_release);
        optInAvailable_.store(false, std::memory_order_release);
        activeArch_ = UNetArch::None;
    }

    mutable std::mutex mutex_;
    RuntimeCallbacks cb_{};
    ID3D12Device* device_ = nullptr;
    UINT descInc_ = 0;
    int selfTestMatches_ = -1;
    bool shadersReady_ = false;
    bool verifyRequested_ = false;
    std::atomic<bool> ready_{false};
    std::atomic<bool> active_{false};
    std::atomic<bool> failed_{false};
    std::atomic<bool> verifiedExact_{false};
    std::atomic<bool> optInAvailable_{false};
    UNetArch activeArch_{UNetArch::None};
    ManifestEntry manifest_[3][kUNetSteps]{};
    Kernel kRepackW_{};
    Kernel kRepackP_{};
    Kernel kUp_{};
    Kernel kUpTex_{};
    Kernel kVerifySnap_{};
    Kernel kVerifyCmp_{};
    std::map<std::string, Kernel> kernels_;
    std::unordered_map<xefgd_handle_t, ContextChain> contexts_;
};

} // namespace xefg_unet_chain
