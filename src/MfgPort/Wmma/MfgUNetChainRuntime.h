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
#include "../Aco/AcoUNetRuntime.h"
#include "../AdapterIdentity.h"
#include "../DeepReusePolicy.h"
#include "../NetworkPortPolicy.h"
#include "../../DriverOptimize.h"
#include "../../XeFG.h"

#include <d3d12.h>
#include <wrl/client.h>

#include <array>
#include <atomic>
#include <bit>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace xefg_unet_chain
{

using Microsoft::WRL::ComPtr;

struct RuntimeCallbacks
{
    void (*log)(const char* stage, const std::string& fields) noexcept = nullptr;
    void (*retireResource)(ComPtr<ID3D12Resource>&& res) noexcept = nullptr;
    xefg_deep_reuse::Layers (*takeDeepLayers)(uint32_t width, uint32_t height) noexcept = nullptr;
    void (*ranAt)(uint32_t fullWidth, uint32_t fullHeight, uint32_t width, uint32_t height) noexcept = nullptr; // the picture's sizes
    // Direct unhooked command-list vtable dispatchers so our internal chain commands never recurse into hooks.
    void (STDMETHODCALLTYPE* setRootSig)(ID3D12GraphicsCommandList*, ID3D12RootSignature*) = nullptr;
    void (STDMETHODCALLTYPE* setPso)(ID3D12GraphicsCommandList*, ID3D12PipelineState*) = nullptr;
    void (STDMETHODCALLTYPE* setRootTable)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_DESCRIPTOR_HANDLE) = nullptr;
    void (STDMETHODCALLTYPE* setRootConsts)(ID3D12GraphicsCommandList*, UINT, UINT, const void*, UINT) = nullptr;
    void (STDMETHODCALLTYPE* setRootCbv)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_VIRTUAL_ADDRESS) = nullptr;
    void (STDMETHODCALLTYPE* setRootSrv)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_VIRTUAL_ADDRESS) = nullptr;
    void (STDMETHODCALLTYPE* setRootUav)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_VIRTUAL_ADDRESS) = nullptr;
    void (STDMETHODCALLTYPE* dispatch)(ID3D12GraphicsCommandList*, UINT, UINT, UINT) = nullptr;
    xefg_aco::Hooks aco{}; // the card's kernels from ACO, and how AMD's driver takes them
};

// Tracks all compute root parameters set by XeFG since the last SetComputeRootSignature so that
// after the U-Net chain switches root signatures (repack / chain / verify), every previously bound
// XeFG root parameter (table, 32-bit constants, root CBV/SRV/UAV) is restored verbatim per D3D12 spec.
struct ComputeRootState
{
    static constexpr uint32_t kMaxParams = 16u;
    static constexpr uint32_t kMaxConstWords = 64u;

    enum class Kind : uint8_t { Empty = 0, Table, Constants, Cbv, Srv, Uav };

    struct Param
    {
        Kind kind = Kind::Empty;
        D3D12_GPU_DESCRIPTOR_HANDLE table{0};
        D3D12_GPU_VIRTUAL_ADDRESS gpuVa{0};
        std::array<uint32_t, kMaxConstWords> words{};
        uint64_t validMask = 0ull;
    };

    ID3D12RootSignature* rootSig = nullptr;
    ID3D12DescriptorHeap* heap = nullptr; // the one that the tables are in
    std::array<Param, kMaxParams> params{};

    void ClearAll() noexcept
    {
        rootSig = nullptr;
        heap = nullptr;
        ClearParams();
    }

    void ClearParams() noexcept
    {
        for (auto& p : params)
        {
            p.kind = Kind::Empty;
            p.table.ptr = 0;
            p.gpuVa = 0;
            p.validMask = 0ull;
        }
    }

    void OnSetRootSignature(ID3D12RootSignature* rs) noexcept
    {
        rootSig = rs;
        ClearParams();
    }

    // A table is a place in the heap that is set. With another one the tables from before are gone, and mustn't be set again
    void OnSetHeap(ID3D12DescriptorHeap* h) noexcept
    {
        if (h == heap) return;
        heap = h;
        for (auto& p : params)
            if (p.kind == Kind::Table)
            {
                p.kind = Kind::Empty;
                p.table.ptr = 0;
            }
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
            p.validMask = 0ull;
        }
        p.words[offset] = val;
        p.validMask |= (1ull << offset);
    }

    void OnSetConstants(UINT idx, UINT count, const void* src, UINT offset) noexcept
    {
        if (idx >= kMaxParams || !src || count == 0u) return;
        auto& p = params[idx];
        if (p.kind != Kind::Constants)
        {
            p.kind = Kind::Constants;
            p.validMask = 0ull;
        }
        const auto* w = static_cast<const uint32_t*>(src);
        for (UINT i = 0; i < count; ++i)
        {
            const UINT pos = offset + i;
            if (pos < kMaxConstWords)
            {
                p.words[pos] = w[i];
                p.validMask |= (1ull << pos);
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
                if (cb.setRootConsts && p.validMask != 0ull)
                {
                    UINT pos = 0;
                    while (pos < kMaxConstWords)
                    {
                        while (pos < kMaxConstWords && ((p.validMask & (1ull << pos)) == 0ull))
                            ++pos;
                        if (pos >= kMaxConstWords)
                            break;
                        const UINT start = pos;
                        while (pos < kMaxConstWords && ((p.validMask & (1ull << pos)) != 0ull))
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
using Manifest = std::array<std::array<ManifestEntry, kUNetSteps>, 3>; // [size class][step]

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

// What the chain works on at one size
struct ChainTensors
{
    bool allocated = false;
    uint32_t baseW = 0; // XeFG's
    uint32_t baseH = 0;
    uint32_t pictureW = 0;
    uint32_t pictureH = 0;
    int32_t scale = 0; // xefg_network_port::ScaledUNetSize
    uint32_t inW = 0;  // the size it runs at, XeFG's when scale is 0
    uint32_t inH = 0;
    int sizeClass = -1;
    uint32_t outW[kUNetSteps]{};
    uint32_t outH[kUNetSteps]{};
    PrivateTensor privT[kUNetSteps - 1];
    PrivateTensor privUp[kUNetSteps];
    PrivateTensor reduced[3]; // with a scale: step 0's input, step 11's skip and its output
    xefg_aco::Size aco; // how far ACO's kernels are at this size
};

struct ContextChain
{
    ChainTensors whole;
    ChainTensors part; // at a part of the size, once that was asked for. whole stays then, for the way back
    ChainTensors side; // the side frames' (xefg_dp4a_port::SetUNetSideHalf)
    ChainTensors& At(int32_t scale, bool isSide) noexcept { return !scale ? whole : isSide ? side : part; }
    bool repacked = false;
    bool weightTableMovedLogged = false;
    UNetWeightKey packedKey{};
    uint64_t weightTables[kUNetSteps]{};
    ComPtr<ID3D12Resource> repackedW[kUNetSteps];
    ComPtr<ID3D12Resource> repackedP[kUNetSteps];
    ComPtr<ID3D12Resource> magicBuf;
    PrivateTensor deep[xefg_deep_reuse::kPlaces]; // step 6's output of each place between two real frames (DeepReusePolicy.h), once that was asked for
    VerifyState verify;
};

struct FrameCapture
{
    uint32_t step = 0;
    bool skipping = false;
    bool capturing = false;
    int32_t scale = 0; // that step 0 found
    bool side = false;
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
        scale = 0;
        side = false;
        inTexTablePtr = 0;
    }
};

enum class CompileItemKind : uint8_t
{
    SelfTest = 0,
    HelperRepackW,
    HelperRepackP,
    HelperUp,
    HelperUpTex,
    ScaleDown, // these three are for a U-Net at a part of its size: without them it runs whole
    ScaleFirst,
    ScaleUp,
    VerifySnap,
    VerifyCmp,
    ChainKernel,
    SmallKernel, // of RDNA 3's second set (TileTrials.h): without one of them the first set stays
};

struct CompileItem
{
    CompileItemKind kind{CompileItemKind::ChainKernel};
    std::filesystem::path dxilPath;
    std::string kernelKey;
    std::filesystem::path standIn; // the first set's kernel for the same layer, when dxilPath is the second set's
};

struct RuntimeLifetimeGate
{
    std::mutex mutex;
    std::atomic<bool> alive{true};
};

class Runtime
{
public:
    Runtime() : gate_(std::make_shared<RuntimeLifetimeGate>()) {}

    ~Runtime()
    {
        if (gate_)
        {
            std::lock_guard gateLock(gate_->mutex);
            gate_->alive.store(false, std::memory_order_release);
        }
        std::lock_guard lock(mutex_);
        ResetUnlocked();
    }

    bool Install(ID3D12Device* device, const std::filesystem::path& wmmaDir,
                 UNetArch gpuArch, bool isNativeAmdExt, UNetArch amdExtLayout,
                 UNetChainEnvMode envMode, bool envVerify, int envQuadUps, int envEarlyLoads, int envSmallTiles,
                 const RuntimeCallbacks& cbs,
                 uint32_t preferredWidth = 0, uint32_t preferredHeight = 0) noexcept
    {
        CompileJob job{};
        bool shouldEnqueue = false;
        {
            std::lock_guard lock(mutex_);
            ResetUnlocked();
            cb_ = cbs;
            verifyRequested_ = envVerify;
            envMode_ = envMode;

            const bool archSupported = (gpuArch == UNetArch::Rdna4 || gpuArch == UNetArch::Rdna3);
            const bool layoutMatches = archSupported && (amdExtLayout == gpuArch);
            if (!device || !isNativeAmdExt || !layoutMatches)
                return false;

            activeArch_ = amdExtLayout;
            const bool isRdna3 = (amdExtLayout == UNetArch::Rdna3);
            const char* archTag = ArchTag();
            const wchar_t* backendSubdir = isRdna3 ? L"amd_ext_rdna3" : L"amd_ext";
            const wchar_t* selfTestFile = isRdna3 ? L"WaveMatrixSelfTest_rdna3.dxil" : L"WaveMatrixSelfTest_rdna4.dxil";

            if (envMode == UNetChainEnvMode::ForceOff)
            {
                installState_.store(ChainInstallState::Unavailable, std::memory_order_release);
                LogMsg(std::string("\"state\":\"disabled\",\"arch\":\"") + archTag +
                       "\",\"reason\":\"env_XEFG_NATIVE_CHAIN_0\"");
                return false;
            }

            const auto chainRoot = wmmaDir / L"unet_chain";
            const auto backendDir = chainRoot / backendSubdir;
            std::error_code ec;
            if (!std::filesystem::is_directory(backendDir, ec))
            {
                installState_.store(ChainInstallState::Unavailable, std::memory_order_release);
                LogMsg(std::string("\"state\":\"unavailable\",\"arch\":\"") + archTag +
                       "\",\"reason\":\"missing_unet_chain_dir\"");
                return false;
            }

            descInc_ = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            if (descInc_ == 0u)
            {
                installState_.store(ChainInstallState::Unavailable, std::memory_order_release);
                return false;
            }

            // v17r54: RDNA 3 builds the full chain by default (XEFG_NATIVE_CHAIN=0 turns it off above).
            optInProbeOnly_ = false;
            const auto earlyDir = chainRoot / L"amd_ext_early", smallDir = chainRoot / L"amd_ext_rdna3_small";
            Manifest early{};
            tiles_.Reset(SmallTilesMode(amdExtLayout, envSmallTiles));
            smallLeft_ = 0u;
            if (tiles_.Is() != TileTrials::Mode::Off && !LoadManifest(smallDir / L"unet_chain.tsv", small_))
                tiles_.Reset(TileTrials::Mode::Off);
            earlyLoads_ = false;
            if (!optInProbeOnly_)
            {
                if (!LoadManifest(backendDir / L"unet_chain.tsv", manifest_))
                {
                    installState_.store(ChainInstallState::Unavailable, std::memory_order_release);
                    LogMsg(std::string("\"state\":\"unavailable\",\"arch\":\"") + archTag +
                           "\",\"reason\":\"manifest_load_failed\"");
                    return false;
                }
                earlyLoads_ = UseEarlyLoads(amdExtLayout, envEarlyLoads) && LoadManifest(earlyDir / L"unet_chain.tsv", early) &&
                              SameTiles(early, manifest_);
            }

            device_ = device;
            snapFile_ = chainRoot / L"PortVerifySnapUNet.dxil";
            aco_.Install(cbs.aco, chainRoot / L"aco" / L"aco_unet.bin", cbs.log);
            if (!PrepareSelfTestBuffersUnlocked(device))
            {
                installState_.store(ChainInstallState::Unavailable, std::memory_order_release);
                LogMsg(std::string("\"state\":\"unavailable\",\"arch\":\"") + archTag +
                       "\",\"reason\":\"selftest_buffer_failed\"");
                ResetUnlocked();
                return false;
            }

            job.gen = installGen_.load(std::memory_order_acquire);
            job.device = device;
            job.gate = gate_;
            job.runtime = this;

            // Priority order: self-test first, then helpers (+ verify if requested), then preferred size class, then remaining classes.
            job.items.push_back({ CompileItemKind::SelfTest, chainRoot / selfTestFile, {} });
            if (!optInProbeOnly_)
            {
                job.items.push_back({ CompileItemKind::HelperRepackW, chainRoot / L"PortRepackUNet.dxil", {} });
                job.items.push_back({ CompileItemKind::HelperRepackP, chainRoot / L"PortRepackUNetParams.dxil", {} });
                const auto quadUp = chainRoot / L"PortUNetUpQuad.dxil", quadUpTex = chainRoot / L"PortUNetUpTexQuad.dxil";
                quadUps_ = UseQuadUps(gpuArch, envQuadUps) && std::filesystem::exists(quadUp, ec) && std::filesystem::exists(quadUpTex, ec);
                job.items.push_back({ CompileItemKind::HelperUp, quadUps_ ? quadUp : chainRoot / L"PortUNetUp.dxil", {} });
                job.items.push_back({ CompileItemKind::HelperUpTex, quadUps_ ? quadUpTex : chainRoot / L"PortUNetUpTex.dxil", {} });
                const auto down = chainRoot / L"PortUNetDown.dxil", up = chainRoot / L"PortUNetUpscale.dxil", first = backendDir / L"unet_first.dxil";
                if (std::filesystem::exists(down, ec) && std::filesystem::exists(up, ec) && std::filesystem::exists(first, ec))
                {
                    job.items.push_back({ CompileItemKind::ScaleDown, down, {} });
                    if (const auto own = earlyDir / L"unet_first.dxil"; earlyLoads_ && std::filesystem::exists(own, ec))
                        job.items.push_back({ CompileItemKind::ScaleFirst, own, "unet_first", first });
                    else
                        job.items.push_back({ CompileItemKind::ScaleFirst, first, "unet_first" });
                    job.items.push_back({ CompileItemKind::ScaleUp, up, {} });
                }
                if (verifyRequested_)
                {
                    job.items.push_back({ CompileItemKind::VerifySnap, chainRoot / L"PortVerifySnapUNet.dxil", {} });
                    job.items.push_back({ CompileItemKind::VerifyCmp, chainRoot / L"PortVerifyCmpUNet.dxil", {} });
                }

                const int preferredSc = (preferredWidth > 0u && preferredHeight > 0u)
                    ? UNetSizeClass(preferredWidth / 2u, preferredHeight / 2u)
                    : 1;
                std::array<int, 3> scOrder{ preferredSc, (preferredSc + 1) % 3, (preferredSc + 2) % 3 };
                std::set<std::string> seen;
                for (int sc : scOrder)
                {
                    for (uint32_t i = 0; i < kUNetSteps; ++i)
                    {
                        const std::string& fn = (earlyLoads_ ? early : manifest_)[sc][i].file;
                        if (fn.empty() || !seen.insert(fn).second)
                            continue;
                        if (earlyLoads_)
                            job.items.push_back({ CompileItemKind::ChainKernel, earlyDir / fn, fn, backendDir / manifest_[sc][i].file });
                        else
                            job.items.push_back({ CompileItemKind::ChainKernel, backendDir / fn, fn });
                    }
                }
                if (earlyLoads_)
                    manifest_ = std::move(early);
            }

            const uint32_t total = static_cast<uint32_t>(job.items.size());
            // Behind all of the others, which don't wait for them
            if (tiles_.Is() != TileTrials::Mode::Off)
            {
                std::set<std::string> seen;
                for (auto& sizeClass : small_)
                    for (auto& step : sizeClass)
                    {
                        const std::string fn = step.file;
                        step.file = "small/" + fn;
                        if (seen.insert(fn).second)
                            job.items.push_back({ CompileItemKind::SmallKernel, smallDir / fn, step.file });
                    }
                smallLeft_ = static_cast<uint32_t>(seen.size());
            }
            kernelsDone_.store(0u, std::memory_order_release);
            kernelsTotal_.store(total, std::memory_order_release);
            logged50_ = false;
            logged100_ = false;
            selfTestRecorded_ = false;
            selfTestWaitFrames_ = 0u;
            selfTestOutcome_ = SelfTestOutcome::Pending;
            installState_.store(ChainInstallState::Compiling, std::memory_order_release);
            if (!optInProbeOnly_)
            {
                LogMsg(std::string("\"state\":\"compiling\",\"arch\":\"") + archTag +
                       "\",\"done\":0,\"total\":" + std::to_string(total) + ",\"quad_ups\":" + (quadUps_ ? "1" : "0") +
                       ",\"early_loads\":" + (earlyLoads_ ? "1" : "0") + ",\"small_tiles\":" + std::to_string(smallLeft_));
            }
            shouldEnqueue = true;
        }

        if (shouldEnqueue)
            CompileWorker::Get().Enqueue(std::move(job));
        return shouldEnqueue;
    }

    void TickBeforeExecute(ID3D12GraphicsCommandList* list) noexcept
    {
        const auto quickState = installState_.load(std::memory_order_acquire);
        if (quickState != ChainInstallState::Compiling && quickState != ChainInstallState::SelfTestPending)
            return;

        std::lock_guard lock(mutex_);
        const auto curState = installState_.load(std::memory_order_acquire);
        if (curState != ChainInstallState::Compiling && curState != ChainInstallState::SelfTestPending)
            return;

        if (ShouldRecordSelfTest(curState, kSelfTest_.pso != nullptr && kSelfTest_.rs != nullptr,
                                 selfTestRecorded_, selfTestOutcome_))
        {
            if (!list || !selfTestIn_ || !selfTestOut_ || !selfTestMagic_ || !selfTestRb_)
                return;

            if (cb_.setRootSig) cb_.setRootSig(list, kSelfTest_.rs.Get());
            else list->SetComputeRootSignature(kSelfTest_.rs.Get());
            if (cb_.setPso) cb_.setPso(list, kSelfTest_.pso.Get());
            else list->SetPipelineState(kSelfTest_.pso.Get());
            if (cb_.setRootSrv) cb_.setRootSrv(list, 0, selfTestIn_->GetGPUVirtualAddress());
            else list->SetComputeRootShaderResourceView(0, selfTestIn_->GetGPUVirtualAddress());
            if (cb_.setRootUav)
            {
                cb_.setRootUav(list, 1, selfTestOut_->GetGPUVirtualAddress());
                cb_.setRootUav(list, 2, selfTestMagic_->GetGPUVirtualAddress());
            }
            else
            {
                list->SetComputeRootUnorderedAccessView(1, selfTestOut_->GetGPUVirtualAddress());
                list->SetComputeRootUnorderedAccessView(2, selfTestMagic_->GetGPUVirtualAddress());
            }
            if (cb_.dispatch) cb_.dispatch(list, 1, 1, 1);
            else list->Dispatch(1, 1, 1);

            Transition(list, selfTestOut_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            list->CopyResource(selfTestRb_.Get(), selfTestOut_.Get());
            selfTestRecorded_ = true;
            selfTestWaitFrames_ = 0u;
            return;
        }

        if (selfTestRecorded_ && selfTestOutcome_ == SelfTestOutcome::Pending && selfTestRbMapped_)
        {
            const auto outcome = EvaluateSelfTestReadback(selfTestRbMapped_, selfTestExpected_, 256);
            if (outcome == SelfTestOutcome::Pending)
            {
                ++selfTestWaitFrames_;
                if (selfTestWaitFrames_ > kSelfTestTimeoutFrames)
                {
                    installGen_.fetch_add(1u, std::memory_order_acq_rel);
                    const auto next = NextChainInstallState(curState, kernelsDone_.load(std::memory_order_acquire),
                        kernelsTotal_.load(std::memory_order_acquire), outcome, envMode_, activeArch_,
                        /*selfTestTimedOut=*/true, /*compileFailed=*/false);
                    installState_.store(next, std::memory_order_release);
                    ready_.store(false, std::memory_order_release);
                    LogMsg(std::string("\"state\":\"unavailable\",\"arch\":\"") + ArchTag() +
                           "\",\"reason\":\"selftest_timeout\",\"frames\":" + std::to_string(selfTestWaitFrames_));
                    RetireSelfTestBuffersUnlocked();
                }
                return;
            }

            if (outcome == SelfTestOutcome::Pass)
            {
                selfTestOutcome_ = SelfTestOutcome::Pass;
                selfTestMatches_ = 256;
                RetireSelfTestBuffersUnlocked();
                if (optInProbeOnly_)
                {
                    optInAvailable_.store(true, std::memory_order_release);
                    installState_.store(ChainInstallState::Unavailable, std::memory_order_release);
                    LogMsg("\"state\":\"opt_in_available\",\"arch\":\"rdna3\",\"rdna3_matches\":256,\"hint\":\"XEFG_NATIVE_CHAIN=1\"");
                    if (cb_.log)
                        cb_.log("U-Net chain", "available on RDNA 3 (opt-in: XEFG_NATIVE_CHAIN=1)");
                }
                else
                {
                    LogMsg(std::string("\"state\":\"selftest_pass\",\"arch\":\"") + ArchTag() +
                           "\",\"" + MatchKey() + "\":256");
                    AdvanceInstallStateUnlocked();
                }
                return;
            }

            int matches = 0;
            for (int i = 0; i < 256; ++i)
                matches += (selfTestRbMapped_[i] == selfTestExpected_[i]) ? 1 : 0;
            selfTestOutcome_ = SelfTestOutcome::Fail;
            selfTestMatches_ = matches;
            installGen_.fetch_add(1u, std::memory_order_acq_rel);
            installState_.store(ChainInstallState::Unavailable, std::memory_order_release);
            ready_.store(false, std::memory_order_release);
            LogMsg(std::string("\"state\":\"unavailable\",\"arch\":\"") + ArchTag() +
                   "\",\"reason\":\"selftest_failed\",\"" + MatchKey() + "\":" + std::to_string(matches));
            RetireSelfTestBuffersUnlocked();
        }
    }

    void Disable(const char* reason) noexcept
    {
        std::lock_guard lock(mutex_);
        installGen_.fetch_add(1u, std::memory_order_acq_rel);
        const auto prev = installState_.exchange(ChainInstallState::Unavailable, std::memory_order_acq_rel);
        const bool wasReady = ready_.exchange(false, std::memory_order_acq_rel);
        active_.store(false, std::memory_order_release);
        if (wasReady || prev == ChainInstallState::Compiling || prev == ChainInstallState::SelfTestPending)
        {
            LogMsg(std::string("\"state\":\"disabled\",\"reason\":\"") + (reason ? reason : "disabled") + "\"");
        }
        RetireSelfTestBuffersUnlocked();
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

    bool Ready() const noexcept
    {
        return installState_.load(std::memory_order_acquire) == ChainInstallState::Ready &&
               ready_.load(std::memory_order_acquire) && !failed_.load(std::memory_order_acquire);
    }

    ChainInstallState InstallState() const noexcept
    {
        return installState_.load(std::memory_order_acquire);
    }

    uint32_t KernelsDone() const noexcept
    {
        return kernelsDone_.load(std::memory_order_acquire);
    }

    uint32_t KernelsTotal() const noexcept
    {
        return kernelsTotal_.load(std::memory_order_acquire);
    }

    uint64_t CurrentInstallGen() const noexcept
    {
        return installGen_.load(std::memory_order_acquire);
    }

    bool Active() const noexcept
    {
        return Ready() && active_.load(std::memory_order_acquire);
    }

    bool Failed() const noexcept
    {
        return failed_.load(std::memory_order_acquire);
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

    // ACO's kernels in place of the ordinary ones (AcoUNetRuntime.h), from the next picture on
    void WantAco(xefg_aco::Mode mode) noexcept { aco_.Want(mode); }
    void TryAcoAgain() noexcept { aco_.Again(); }
    xefg_aco::Status Aco() const noexcept { return Active() ? aco_.Is() : xefg_aco::Status{ aco_.Wanted() == xefg_aco::Mode::Off ? xefg_aco::Stage::Off : xefg_aco::Stage::Waiting }; }

    // Called BEFORE HookDispatch decides whether to execute the stock/per-layer Dispatch.
    // Returns true if the caller should SKIP the per-layer Dispatch (chain consumed this step).
    bool OnPreDispatch(xefgd_handle_t context, int32_t model, ID3D12GraphicsCommandList* list,
                       uint8_t layerIdx, uint32_t constW, uint32_t constH,
                       uint64_t param0TablePtr, uint64_t param1TablePtr,
                       const ComputeRootState& hostRootState, ID3D12PipelineState* stockPso,
                       int32_t wantedScale, bool side, FrameCapture& cap) noexcept
    {
        // Without the host root signature RestoreHostState cannot rebind it after the chain's own
        // root signatures, so XeFG's next dispatch would run with a mismatched signature: stay per-layer.
        if (!Ready() || !context || !list)
            return false;
        if (!hostRootState.rootSig)
        {
            if (cap.capturing || layerIdx == kUNetDefs[0].layerIdx)
            {
                std::lock_guard lock(mutex_);
                if (diag_.ShouldLogReject(UNetDiagReject::NoRootSig))
                {
                    LogMsg("\"state\":\"diag\",\"reason\":\"no_root_sig\",\"step\":" + std::to_string(cap.step) +
                           ",\"layer\":" + std::to_string(layerIdx));
                }
            }
            return false;
        }
        if (!param0TablePtr || !param1TablePtr)
        {
            if (cap.capturing || layerIdx == kUNetDefs[0].layerIdx)
            {
                std::lock_guard lock(mutex_);
                if (diag_.ShouldLogReject(UNetDiagReject::NoTables))
                {
                    LogMsg("\"state\":\"diag\",\"reason\":\"no_tables\",\"step\":" + std::to_string(cap.step) +
                           ",\"layer\":" + std::to_string(layerIdx) +
                           ",\"p0\":" + std::to_string(param0TablePtr ? 1 : 0) +
                           ",\"p1\":" + std::to_string(param1TablePtr ? 1 : 0));
                }
            }
            return false;
        }

        std::lock_guard lock(mutex_);
        if (!Ready())
            return false;

        ContextChain& ctx = contexts_[context];

        // Poll any in-flight verification readback (zero GPU stall).
        if (ctx.verify.outcome == UNetVerifyOutcome::Pending)
            PollVerifyUnlocked(ctx);

        if (failed_.load(std::memory_order_acquire))
            return false;

        const UNetWeightKey curKey{ reinterpret_cast<uintptr_t>(context), model };
        const bool keyMatches = !ShouldRepackUNetWeights(ctx.repacked, ctx.packedKey, curKey);
        const bool canExecuteChain = ctx.repacked && keyMatches &&
            (!verifyRequested_ || ctx.verify.outcome == UNetVerifyOutcome::Exact);

        // Step 0 check: decide whether this 12-dispatch U-Net invocation skips into chain mode or captures/warms up.
        if (cap.step == 0u)
        {
            if (layerIdx != kUNetDefs[0].layerIdx)
                return false;

            if (verifyRequested_ && keyMatches && param1TablePtr != ctx.weightTables[0] && !ctx.weightTableMovedLogged)
            {
                ctx.weightTableMovedLogged = true;
                LogMsg("\"state\":\"weight_table_moved\",\"step\":0");
            }

            // The in-game check compares with XeFG's own layers, which only the whole one can equal
            cap.scale = !verifyRequested_ && kScaleDown_.pso && kScaleFirst_.pso && kScaleUp_.pso &&
                        xefg_network_port::ScaledUNetSize(constW, wantedScale) != constW ? wantedScale : 0;
            cap.side = side;
            const ChainTensors& at = ctx.At(cap.scale, cap.side);
            if (canExecuteChain && at.allocated && at.scale == cap.scale && constW == at.baseW && constH == at.baseH)
            {
                cap.skipping = true;
                cap.capturing = false;
                cap.inTexTablePtr = param0TablePtr;
                cap.step = 1u;
                return true; // Skip step 0 per-layer dispatch; chain will run at step 11.
            }
            if (ctx.repacked && diag_.ShouldLogReject(UNetDiagReject::SkipMismatch))
            {
                LogMsg(std::string("\"state\":\"diag\",\"reason\":\"skip_mismatch\",\"res_allocated\":") +
                       (at.allocated ? "true" : "false") +
                       ",\"verify_ok\":" + ((!verifyRequested_ || ctx.verify.outcome == UNetVerifyOutcome::Exact) ? "true" : "false") +
                       ",\"got\":\"" + std::to_string(constW) + "x" + std::to_string(constH) +
                       "\",\"base\":\"" + std::to_string(at.baseW) + "x" + std::to_string(at.baseH) +
                       "\",\"weight_table_same\":" + (param1TablePtr == ctx.weightTables[0] ? "true" : "false"));
            }

            // Capture this full 12-step pass while letting per-layer native amd_ext render cleanly.
            diag_.NoteCaptureStart();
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
            if (s >= kUNetSteps || layerIdx != kUNetDefs[s].layerIdx)
            {
                // Unexpected mid-chain divergence: fall back to per-layer cleanly.
                cap.Reset();
                failed_.store(true, std::memory_order_release);
                active_.store(false, std::memory_order_release);
                LogMsg("\"state\":\"fallback\",\"reason\":\"mid_chain_shape_mismatch\",\"step\":" + std::to_string(s));
                return false;
            }
            if (verifyRequested_ && param1TablePtr != ctx.weightTables[s] && !ctx.weightTableMovedLogged)
            {
                ctx.weightTableMovedLogged = true;
                LogMsg("\"state\":\"weight_table_moved\",\"step\":" + std::to_string(s));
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

            ChainTensors& at = ctx.At(cap.scale, cap.side);
            xefg_deep_reuse::Layers deep = cb_.takeDeepLayers && !verifyRequested_ ? cb_.takeDeepLayers(at.inW, at.inH) : xefg_deep_reuse::Layers{};
            if (deep.place != 0u)
            {
                const PrivateTensor& like = at.privT[xefg_deep_reuse::kLast];
                PrivateTensor& t = ctx.deep[deep.place - 1u];
                if (!t.buf || t.w != like.w || t.h != like.h)
                {
                    Retire(t.buf);
                    deep.taken = false; // there's nothing in a new one
                    if (!AllocateTensorUnlocked(like.w, like.h, like.ch, "xefg_unet_deep", deep.place - 1u, t))
                        deep.place = 0u;
                }
            }
            const xefg_aco::Turn aco = TakeAcoTurnUnlocked(at, deep);
            const uint32_t tilesTimed = TakeTilesUnlocked(list, at, deep, aco);
            RecordUNetChainUnlocked(list, ctx, at, deep, inTexH, skipTexH, outTexH, aco, &at.aco);
            smallNow_ = false;
            if (tileTimes_)
                tileTimes_->End(list, tilesTimed);
            RestoreHostState(list, hostRootState, stockPso);
            if (cb_.ranAt)
                cb_.ranAt(at.pictureW, at.pictureH, at.outW[kUNetSteps - 1u], at.outH[kUNetSteps - 1u]);

            if (!active_.exchange(true, std::memory_order_acq_rel))
            {
                const char* archLabel = (activeArch_ == UNetArch::Rdna3) ? "RDNA 3" : "RDNA 4";
                LogMsg(std::string("\"state\":\"active\",\"route\":\"D3D12 amd_ext + U-Net chain (") +
                       archLabel + ")\",\"res\":\"" +
                       std::to_string(at.baseW) + "x" + std::to_string(at.baseH) + "\"");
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
                if (s < kUNetSteps && diag_.ShouldLogReject(UNetDiagReject::CaptureBreak))
                {
                    LogMsg("\"state\":\"diag\",\"reason\":\"capture_break\",\"step\":" + std::to_string(s) +
                           ",\"got\":" + std::to_string(layerIdx) +
                           ",\"want\":" + std::to_string(kUNetDefs[s].layerIdx));
                }
                cap.Reset();
            }
        }
        return false;
    }

    // Called AFTER per-layer Dispatch executes on a capturing frame; finalizes weight repack & optional verify at step 11.
    void OnPostDispatch(xefgd_handle_t context, int32_t model, ID3D12GraphicsCommandList* list,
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

        diag_.NoteCaptureCompleted();
        uint32_t outW[kUNetSteps]{};
        uint32_t outH[kUNetSteps]{};
        const auto val = ValidateUNetChainDetailed(cap.layerIdx, cap.constW, cap.constH, outW, outH);
        if (!val.ok)
        {
            if (diag_.ShouldLogReject(UNetDiagReject::ValidateFailed))
            {
                LogMsg(std::string("\"state\":\"diag\",\"reason\":\"validate_failed\",\"detail\":\"") +
                       UNetValidateReasonName(val.reason) + "\",\"step\":" + std::to_string(val.step) +
                       ",\"got_layer\":" + std::to_string(val.gotLayer) +
                       ",\"want_layer\":" + std::to_string(val.wantLayer) +
                       ",\"got\":\"" + std::to_string(val.gotW) + "x" + std::to_string(val.gotH) +
                       "\",\"want\":\"" + std::to_string(val.wantW) + "x" + std::to_string(val.wantH) + "\"");
            }
            cap.Reset();
            return;
        }
        diag_.NoteValidatePassed();

        ContextChain& ctx = contexts_[context];
        const uint32_t newW = cap.constW[0];
        const uint32_t newH = cap.constH[0];

        // Allocate or reallocate resolution-dependent halo-padded intermediates.
        ChainTensors& at = ctx.At(cap.scale, cap.side);
        if (!at.allocated || at.scale != cap.scale || at.baseW != newW || at.baseH != newH ||
            at.pictureW != outW[kUNetSteps - 1u] || at.pictureH != outH[kUNetSteps - 1u])
        {
            if (!AllocateResolutionBuffersUnlocked(ctx, at, newW, newH, cap.scale, outW, outH))
            {
                failed_.store(true, std::memory_order_release);
                active_.store(false, std::memory_order_release);
                LogMsg("\"state\":\"fallback\",\"reason\":\"tensor_alloc_failed\"");
                cap.Reset();
                return;
            }
        }

        // Repack weights only when (context, model) changes.
        const UNetWeightKey curKey{ reinterpret_cast<uintptr_t>(context), model };
        if (ShouldRepackUNetWeights(ctx.repacked, ctx.packedKey, curKey))
        {
            if (!AllocateAndRepackWeightsUnlocked(list, ctx, cap.param1Table, curKey))
            {
                failed_.store(true, std::memory_order_release);
                active_.store(false, std::memory_order_release);
                LogMsg("\"state\":\"fallback\",\"reason\":\"weight_repack_failed\"");
                RestoreHostState(list, hostRootState, stockPso);
                cap.Reset();
                return;
            }
        }
        else if (verifyRequested_ && !ctx.weightTableMovedLogged)
        {
            for (uint32_t i = 0; i < kUNetSteps; ++i)
            {
                if (ctx.weightTables[i] != cap.param1Table[i])
                {
                    ctx.weightTableMovedLogged = true;
                    LogMsg("\"state\":\"weight_table_moved\",\"step\":" + std::to_string(i));
                    break;
                }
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

    // Called once at the end of ExecuteDot4 to detect truncated captures and emit a periodic
    // diagnostic summary every 300 executes until the chain transitions to active.
    void OnExecuteComplete(bool chainAllowed, const FrameCapture& cap) noexcept
    {
        if (!chainAllowed || !Ready())
            return;
        std::lock_guard lock(mutex_);
        const bool isActive = Active();
        if (!isActive && cap.capturing && cap.step > 0u)
        {
            if (diag_.ShouldLogReject(UNetDiagReject::PostNotReached))
            {
                LogMsg("\"state\":\"diag\",\"reason\":\"post_not_reached\",\"step\":" + std::to_string(cap.step) +
                       ",\"want_steps\":" + std::to_string(kUNetSteps));
            }
        }
        if (diag_.NoteExecute(isActive))
        {
            LogMsg("\"state\":\"diag_summary\",\"execs\":" + std::to_string(diag_.executesSeen) +
                   ",\"starts\":" + std::to_string(diag_.captureStarts) +
                   ",\"completed12\":" + std::to_string(diag_.captureCompleted) +
                   ",\"validated\":" + std::to_string(diag_.validatePassed) +
                   ",\"last_step\":" + std::to_string(cap.step));
        }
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
        if (FAILED(dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&out.pso))) || !out.pso)
            return false;
        xefg_pipelines_created.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }

    static bool SameTiles(const Manifest& a, const Manifest& b) noexcept
    {
        for (size_t sc = 0; sc < a.size(); ++sc)
        {
            for (uint32_t i = 0; i < kUNetSteps; ++i)
            {
                const auto &x = a[sc][i], &y = b[sc][i];
                if (x.mt != y.mt || x.nt != y.nt || x.waves != y.waves || x.fused != y.fused)
                    return false;
            }
        }
        return true;
    }

    static bool LoadManifest(const std::filesystem::path& tsvPath, Manifest& manifest) noexcept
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
                manifest[sc][step] = {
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

    struct CompileJob
    {
        uint64_t gen{0};
        ComPtr<ID3D12Device> device;
        std::shared_ptr<RuntimeLifetimeGate> gate;
        Runtime* runtime{nullptr};
        std::vector<CompileItem> items;
    };

    struct CompileWorker
    {
        std::mutex mutex;
        std::condition_variable cv;
        std::deque<CompileJob> queue;

        static CompileWorker& Get()
        {
            // Intentionally never destroyed to avoid static-destructor order hazards at DLL_PROCESS_DETACH.
            static CompileWorker* instance = new CompileWorker();
            return *instance;
        }

        void Enqueue(CompileJob&& job)
        {
            {
                std::lock_guard lock(mutex);
                queue.push_back(std::move(job));
            }
            cv.notify_one();
        }

    private:
        CompileWorker()
        {
            std::thread([this] { Run(); }).detach();
        }

        void Run() noexcept
        {
            for (;;)
            {
                CompileJob job{};
                {
                    std::unique_lock lock(mutex);
                    cv.wait(lock, [this] { return !queue.empty(); });
                    job = std::move(queue.front());
                    queue.pop_front();
                }

                for (const auto& item : job.items)
                {
                    if (!job.gate || !job.runtime)
                        break;
                    {
                        // Under the gate: ~Runtime clears alive under the same mutex, so job.runtime is still valid here
                        std::lock_guard gateCheck(job.gate->mutex);
                        if (!job.gate->alive.load(std::memory_order_acquire) ||
                            !IsChainGenerationCurrent(job.gen, job.runtime->CurrentInstallGen()))
                            break;
                    }

                    Kernel k{};
                    bool ok = CreateEmbeddedKernel(job.device.Get(), item.dxilPath, k);
                    const bool stoodIn = !ok && !item.standIn.empty();
                    if (stoodIn)
                        ok = CreateEmbeddedKernel(job.device.Get(), item.standIn, k);

                    std::lock_guard gateLock(job.gate->mutex);
                    if (!job.gate->alive.load(std::memory_order_acquire))
                        break;
                    if (!job.runtime->OnWorkerKernelCompiled(job.gen, item, ok, std::move(k), stoodIn))
                        break;
                }
            }
        }
    };

    const char* ArchTag() const noexcept { return activeArch_ == UNetArch::Rdna3 ? "rdna3" : "rdna4"; }
    const char* BackendTag() const noexcept { return activeArch_ == UNetArch::Rdna3 ? "amd_ext_rdna3" : earlyLoads_ ? "amd_ext_early" : "amd_ext"; }
    const char* MatchKey() const noexcept { return activeArch_ == UNetArch::Rdna3 ? "rdna3_matches" : "rdna4_matches"; }

    bool OnWorkerKernelCompiled(uint64_t jobGen, const CompileItem& item, bool ok, Kernel&& k, bool stoodIn = false) noexcept
    {
        std::lock_guard lock(mutex_);
        if (!IsChainGenerationCurrent(jobGen, installGen_.load(std::memory_order_acquire)))
            return false;
        if (item.kind == CompileItemKind::SmallKernel)
        {
            if (tiles_.Is() == TileTrials::Mode::Off)
                return true; // one of the others is missing
            if (ok)
                kernels_[item.kernelKey] = std::move(k);
            else
                tiles_.Reset(TileTrials::Mode::Off);
            if (!ok || --smallLeft_ == 0u)
                LogMsg(std::string("\"state\":\"small_tiles\",\"kernels\":\"") + (ok ? "ready" : "refused") + "\",\"file\":\"" + item.kernelKey + "\"");
            return true;
        }
        if (stoodIn && ok)
            LogMsg("\"state\":\"early_loads_stand_in\",\"file\":\"" + item.kernelKey + "\"");

        if (!ok)
        {
            if (item.kind == CompileItemKind::VerifySnap || item.kind == CompileItemKind::VerifyCmp)
            {
                if (verifyRequested_)
                {
                    LogMsg("\"state\":\"verify_unavailable\",\"reason\":\"verify_pso_failed\"");
                    verifyRequested_ = false;
                }
            }
            else if (item.kind == CompileItemKind::ScaleDown || item.kind == CompileItemKind::ScaleFirst || item.kind == CompileItemKind::ScaleUp)
            {
                LogMsg("\"state\":\"scale_unavailable\",\"reason\":\"scale_pso_failed\""); // the U-Net runs whole
            }
            else
            {
                installGen_.fetch_add(1u, std::memory_order_acq_rel);
                installState_.store(ChainInstallState::Unavailable, std::memory_order_release);
                ready_.store(false, std::memory_order_release);
                if (item.kind == CompileItemKind::SelfTest)
                {
                    LogMsg(std::string("\"state\":\"unavailable\",\"arch\":\"") + ArchTag() +
                           "\",\"reason\":\"selftest_pso_failed\"");
                }
                else if (item.kind == CompileItemKind::ChainKernel)
                {
                    LogMsg(std::string("\"state\":\"unavailable\",\"arch\":\"") + ArchTag() +
                           "\",\"reason\":\"kernel_pso_failed\",\"file\":\"" + item.kernelKey + "\"");
                }
                else
                {
                    LogMsg(std::string("\"state\":\"unavailable\",\"arch\":\"") + ArchTag() +
                           "\",\"reason\":\"helper_pso_failed\"");
                }
                RetireSelfTestBuffersUnlocked();
                return false;
            }
        }
        else
        {
            switch (item.kind)
            {
            case CompileItemKind::SelfTest:      kSelfTest_ = std::move(k); break;
            case CompileItemKind::HelperRepackW: kRepackW_ = std::move(k); break;
            case CompileItemKind::HelperRepackP: kRepackP_ = std::move(k); break;
            case CompileItemKind::HelperUp:      kUp_ = std::move(k); break;
            case CompileItemKind::HelperUpTex:   kUpTex_ = std::move(k); break;
            case CompileItemKind::ScaleDown:     kScaleDown_ = std::move(k); break;
            case CompileItemKind::ScaleFirst:    kScaleFirst_ = std::move(k); break;
            case CompileItemKind::ScaleUp:       kScaleUp_ = std::move(k); break;
            case CompileItemKind::VerifySnap:    kVerifySnap_ = std::move(k); break;
            case CompileItemKind::VerifyCmp:     kVerifyCmp_ = std::move(k); break;
            case CompileItemKind::ChainKernel:   kernels_[item.kernelKey] = std::move(k); break;
            case CompileItemKind::SmallKernel:   break; // above
            }
        }

        const uint32_t done = kernelsDone_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
        const uint32_t total = kernelsTotal_.load(std::memory_order_acquire);
        if (!optInProbeOnly_ && total > 0u)
        {
            if (!logged50_ && done >= (total / 2u) && done < total)
            {
                logged50_ = true;
                LogMsg(std::string("\"state\":\"compiling\",\"arch\":\"") + ArchTag() +
                       "\",\"done\":" + std::to_string(done) + ",\"total\":" + std::to_string(total));
            }
            if (!logged100_ && done >= total)
            {
                logged100_ = true;
                LogMsg(std::string("\"state\":\"compiling\",\"arch\":\"") + ArchTag() +
                       "\",\"done\":" + std::to_string(done) + ",\"total\":" + std::to_string(total));
            }
        }

        AdvanceInstallStateUnlocked();
        return true;
    }

    void AdvanceInstallStateUnlocked() noexcept
    {
        const auto prev = installState_.load(std::memory_order_acquire);
        const auto next = NextChainInstallState(
            prev,
            kernelsDone_.load(std::memory_order_acquire),
            kernelsTotal_.load(std::memory_order_acquire),
            selfTestOutcome_,
            envMode_,
            activeArch_);
        if (next == prev)
            return;

        installState_.store(next, std::memory_order_release);
        if (next == ChainInstallState::Ready)
        {
            shadersReady_ = (descInc_ > 0u);
            const bool enabled = ShouldEnableUNetChain(
                activeArch_, /*isNativeAmdDriverExt=*/true, activeArch_, selfTestMatches_, envMode_, shadersReady_);
            ready_.store(enabled, std::memory_order_release);
            if (enabled)
            {
                LogMsg(std::string("\"state\":\"ready\",\"arch\":\"") + ArchTag() +
                       "\",\"backend\":\"" + BackendTag() + "\",\"" + MatchKey() + "\":256,\"kernels\":" +
                       std::to_string(kernels_.size()) + ",\"verify\":" + (verifyRequested_ ? "true" : "false"));
                if (cb_.log)
                {
                    const char* chainArch = (activeArch_ == UNetArch::Rdna3) ? "RDNA 3" : "RDNA 4";
                    cb_.log("XMX Port:", std::string("D3D12 amd_ext + U-Net chain (") + chainArch + ") ready (WaveMatrix 256/256)");
                }
            }
        }
    }

    bool PrepareSelfTestBuffersUnlocked(ID3D12Device* dev) noexcept
    {
        device_ = dev;
        int8_t a[256]{}, b[256]{};
        int32_t c[256]{};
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
                selfTestExpected_[i * 16 + j] = sum;
            }
        }

        const bool ok =
            CreateBuffer(1536, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, "xefg_unet_selftest_in", 0, selfTestIn_) &&
            CreateBuffer(1024, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "xefg_unet_selftest_out", 0, selfTestOut_) &&
            CreateBuffer(4096, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, "xefg_unet_selftest_magic", 0, selfTestMagic_) &&
            CreateBuffer(1024, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, "xefg_unet_selftest_rb", 0, selfTestRb_);
        if (!ok)
        {
            RetireSelfTestBuffersUnlocked();
            return false;
        }

        void* ptr = nullptr;
        if (FAILED(selfTestIn_->Map(0, nullptr, &ptr)) || !ptr)
        {
            RetireSelfTestBuffersUnlocked();
            return false;
        }
        std::memcpy(ptr, a, 256);
        std::memcpy(static_cast<uint8_t*>(ptr) + 256, b, 256);
        std::memcpy(static_cast<uint8_t*>(ptr) + 512, c, 1024);
        selfTestIn_->Unmap(0, nullptr);

        void* rbPtr = nullptr;
        if (FAILED(selfTestRb_->Map(0, nullptr, &rbPtr)) || !rbPtr)
        {
            RetireSelfTestBuffersUnlocked();
            return false;
        }
        selfTestRbMapped_ = static_cast<int32_t*>(rbPtr);
        const int32_t sentinel = static_cast<int32_t>(kSelfTestSentinel);
        for (int i = 0; i < 256; ++i)
            selfTestRbMapped_[i] = sentinel;
        return true;
    }

    void RetireSelfTestBuffersUnlocked() noexcept
    {
        if (selfTestRb_ && selfTestRbMapped_)
        {
            selfTestRb_->Unmap(0, nullptr);
            selfTestRbMapped_ = nullptr;
        }
        Retire(selfTestIn_);
        Retire(selfTestOut_);
        Retire(selfTestMagic_);
        Retire(selfTestRb_);
    }

    void RetireTensorsUnlocked(ChainTensors& at) noexcept
    {
        aco_.Drop(at.aco);
        Retire(at.aco.scratch);
        Retire(at.aco.back);
        for (auto& t : at.privT)
            Retire(t.buf);
        for (auto& u : at.privUp)
            Retire(u.buf);
        for (auto& r : at.reduced)
            Retire(r.buf);
        at.allocated = false;
    }

    bool AllocateTensorUnlocked(uint32_t w, uint32_t h, uint32_t ch, const char* name, uint32_t idx, PrivateTensor& t) const noexcept
    {
        t = {};
        t.w = w;
        t.h = h;
        t.ch = ch;
        t.padded = ((w + 15u) / 16u) * 16u + 18u;
        t.rows = h + 4u;
        const uint64_t bytes = uint64_t(ch / 16u) * uint64_t(t.rows) * uint64_t(t.padded) * 16ull + 65536ull;
        return CreateBuffer(bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                            D3D12_RESOURCE_STATE_COMMON, name, idx, t.buf);
    }

    // baseW x baseH and wholeW, wholeH: XeFG's sizes
    bool AllocateResolutionBuffersUnlocked(ContextChain& ctx, ChainTensors& at, uint32_t baseW, uint32_t baseH, int32_t scale,
                                           const uint32_t wholeW[kUNetSteps], const uint32_t wholeH[kUNetSteps]) noexcept
    {
        // Retire previous resolution buffers safely via DeferredDestroy.
        RetireTensorsUnlocked(at);

        at.baseW = baseW;
        at.baseH = baseH;
        at.pictureW = wholeW[kUNetSteps - 1u];
        at.pictureH = wholeH[kUNetSteps - 1u];
        at.scale = scale;
        at.inW = xefg_network_port::ScaledUNetSize(baseW, scale);
        at.inH = xefg_network_port::ScaledUNetSize(baseH, scale);
        at.sizeClass = UNetSizeClass(at.inW, at.inH);
        if (!ComputeUNetDims(at.inW, at.inH, xefg_network_port::ScaledUNetPicture(at.pictureW, baseW, at.inW),
                             xefg_network_port::ScaledUNetPicture(at.pictureH, baseH, at.inH), at.outW, at.outH))
            return false;
        const uint32_t *const outW = at.outW, *const outH = at.outH;

        if (!ctx.magicBuf && !CreateBuffer(4096, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                           D3D12_RESOURCE_STATE_COMMON, "xefg_unet_magic", 0, ctx.magicBuf))
            return false;

        const auto allocTensor = [this](uint32_t w, uint32_t h, uint32_t ch, const char* name, uint32_t idx, PrivateTensor& t) { return AllocateTensorUnlocked(w, h, ch, name, idx, t); };

        for (uint32_t i = 0; i < kUNetSteps; ++i)
        {
            const auto& d = kUNetDefs[i];
            if (i + 1u < kUNetSteps && !allocTensor(outW[i], outH[i], d.cout, "xefg_unet_priv_t", i, at.privT[i]))
                return false;
            // RDNA 3's second set may have the up pass in front of a step that the first one fuses it into
            const uint32_t like = scale && i == kUNetSteps - 1u ? kUNetSteps - 3u : i;
            const bool alone = !manifest_[at.sizeClass][like].fused || (tiles_.Is() != TileTrials::Mode::Off && !small_[at.sizeClass][like].fused);
            if (d.kind == UNetKind::Up && alone &&
                !allocTensor(outW[i], outH[i], d.cin, "xefg_unet_priv_up", i, at.privUp[i]))
                return false;
        }
        for (uint32_t i = 0; scale && i < 3u; ++i)
        {
            const bool made = i == 2u;
            if (!allocTensor(made ? outW[kUNetSteps - 1u] : at.inW, made ? outH[kUNetSteps - 1u] : at.inH, 16u, "xefg_unet_reduced", i, at.reduced[i]))
                return false;
        }

        at.allocated = true;
        return true;
    }

    bool AllocateAndRepackWeightsUnlocked(ID3D12GraphicsCommandList* list, ContextChain& ctx,
                                          const uint64_t param1Table[kUNetSteps], UNetWeightKey key) noexcept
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

        ctx.packedKey = key;
        ctx.weightTableMovedLogged = false;
        ctx.repacked = true;
        return true;
    }

    // How step i's kernel is built. At a part of the size step 11 writes a tensor, as step 9 does, and runs its kernel
    const ManifestEntry& TilesOf(const ChainTensors& at, uint32_t i) const noexcept
    {
        return (smallNow_ ? small_ : manifest_)[at.sizeClass][at.scale && i == kUNetSteps - 1u ? kUNetSteps - 3u : i];
    }

    // Which of RDNA 3's two sets this picture runs on. The place of its time, or none
    uint32_t TakeTilesUnlocked(ID3D12GraphicsCommandList* list, const ChainTensors& at, const xefg_deep_reuse::Layers& deep, const xefg_aco::Turn& aco) noexcept
    {
        constexpr uint32_t none = xefg_dp4a_perf::KernelTimes::kNone;
        smallNow_ = false;
        if (tiles_.Is() == TileTrials::Mode::Off || smallLeft_ != 0u || verifyRequested_)
            return none;
        if (tiles_.Is() == TileTrials::Mode::Timed && !tileTimes_)
        {
            // Only for its clock. The lists go to the game's
            D3D12_COMMAND_QUEUE_DESC desc{};
            ComPtr<ID3D12CommandQueue> queue;
            tileTimes_.reset(new (std::nothrow) xefg_dp4a_perf::KernelTimes);
            if (!tileTimes_ || FAILED(device_->CreateCommandQueue(&desc, IID_PPV_ARGS(queue.GetAddressOf()))) || !tileTimes_->Start(device_, queue.Get()))
            {
                LogMsg("\"state\":\"small_tiles\",\"kernels\":\"not_timed\"");
                tiles_.Reset(TileTrials::Mode::Off);
                return none;
            }
        }
        if (tileTimes_)
            for (const auto& time : tileTimes_->Read())
                if (tiles_.Took(time.tag, time.seconds))
                {
                    const auto is = tiles_.Settled();
                    char text[160];
                    std::snprintf(text, sizeof(text), "\"state\":\"small_tiles\",\"size\":\"%ux%u\",\"runs\":\"%s\",\"times\":%s,\"less_time\":%.4f", is.width, is.height,
                                  is.inSmall ? "small" : "usual", is.times ? "true" : "false", is.gain);
                    LogMsg(text);
                }
        // While ACO's kernels are compared and timed the ones that they stand against stay what they are
        const auto turn = tiles_.Next(at.inW, at.inH, !deep.taken && !aco.fast && aco.tag == 0u && aco.compare >= kUNetSteps);
        smallNow_ = turn.inSmall;
        return turn.tag != 0u ? tileTimes_->Begin(list, turn.tag) : none;
    }

    static xefg_aco::Tensor AcoTensor(const PrivateTensor& t, ID3D12Resource* memory) noexcept
    {
        return { { memory->GetGPUVirtualAddress(), memory->GetDesc().Width }, t.w, t.h, t.ch, t.padded, t.rows };
    }

    // What this picture does with ACO's kernels. Nothing while they are off
    xefg_aco::Turn TakeAcoTurnUnlocked(ChainTensors& at, const xefg_deep_reuse::Layers& deep) noexcept
    {
        if (verifyRequested_ || !aco_.Willing())
            return {};
        // At a part of the size step 0 reads a tensor and step 11 writes one, for which there are none
        const bool scaled = at.scale != 0;
        uint64_t most = scaled ? 0ull : uint64_t(at.pictureW) * uint64_t(at.pictureH) * 32ull;
        for (const auto& t : at.privT)
            most = (std::max)(most, t.buf->GetDesc().Width);
        const auto turn = aco_.Take(device_, at.aco, at.inW, scaled ? 1u : 0u, scaled ? kUNetSteps - 2u : kUNetSteps - 1u, most, deep.taken,
                                    xefg_deep_reuse::kFirst, xefg_deep_reuse::kLast, kVerifySnap_.pso != nullptr);
        if (turn.wantsSnap && !CreateEmbeddedKernel(device_, snapFile_, kVerifySnap_))
            aco_.Refuse(xefg_aco::Refusal::Files, ",\"file\":\"PortVerifySnapUNet.dxil\"");
        return turn;
    }

    void RecordAcoStep(ID3D12GraphicsCommandList* list, const xefg_aco::Pass& pass, uint32_t step, D3D12_GPU_DESCRIPTOR_HANDLE read,
                       D3D12_GPU_DESCRIPTOR_HANDLE written) const noexcept
    {
        cb_.setRootSig(list, aco_.Root());
        cb_.setPso(list, aco_.Pipeline(pass.kernel));
        cb_.setRootConsts(list, 0, pass.used, pass.words, 0);
        if (step == 0u || step == kUNetSteps - 1u)
            cb_.setRootTable(list, 1, read);
        if (step == kUNetSteps - 1u)
            cb_.setRootTable(list, 4, written);
        cb_.dispatch(list, pass.x, pass.y, pass.z);
        UavBarrier(list);
    }

    void RecordSnap(ID3D12GraphicsCommandList* list, const ChainTensors& at, D3D12_GPU_DESCRIPTOR_HANDLE texture, D3D12_GPU_VIRTUAL_ADDRESS to) const noexcept
    {
        const uint32_t size[4] = { at.pictureW, at.pictureH, 0u, 0u };
        cb_.setRootSig(list, kVerifySnap_.rs.Get());
        cb_.setPso(list, kVerifySnap_.pso.Get());
        cb_.setRootConsts(list, 0, 4, size, 0);
        cb_.setRootTable(list, 1, texture);
        cb_.setRootUav(list, 2, to);
        cb_.dispatch(list, (at.pictureW + 7u) / 8u, (at.pictureH + 7u) / 8u, 1u);
        UavBarrier(list);
    }

    // A piece of what the ordinary kernel and ACO's wrote -> memory that the CPU reads. Both have to be UAVs, and stay it
    void RecordAcoPiece(ID3D12GraphicsCommandList* list, xefg_aco::Size& s, uint32_t step, const xefg_aco::Shape& shape, ID3D12Resource* ordinary, uint64_t ordinaryAt,
                        ID3D12Resource* aco, uint64_t acoAt) noexcept
    {
        const auto w = aco_.Send(s, step, shape);
        for (ID3D12Resource* const from : { ordinary, aco == ordinary ? nullptr : aco })
            Transition(list, from, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        const uint32_t place = aco_.BeginTime(list, s, 0u);
        list->CopyBufferRegion(s.back.Get(), 0u, ordinary, ordinaryAt + w.offset, w.bytes);
        list->CopyBufferRegion(s.back.Get(), xefg_aco::Check::kPiece, aco, acoAt + w.offset, w.bytes);
        aco_.EndTime(list, place);
        for (ID3D12Resource* const from : { ordinary, aco == ordinary ? nullptr : aco })
            Transition(list, from, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }

    // aco, size: which of the steps run on ACO's kernels, and which one's output is compared. By default none
    void RecordUNetChainUnlocked(ID3D12GraphicsCommandList* list, const ContextChain& ctx, const ChainTensors& at,
                                 xefg_deep_reuse::Layers deep,
                                 D3D12_GPU_DESCRIPTOR_HANDLE inTexH,
                                 D3D12_GPU_DESCRIPTOR_HANDLE skipTexH,
                                 D3D12_GPU_DESCRIPTOR_HANDLE outTexH, const xefg_aco::Turn& aco = {}, xefg_aco::Size* size = nullptr) noexcept
    {
        const bool scaled = at.scale != 0;
        const auto tensorOf = [&](uint32_t i) noexcept -> const PrivateTensor& { return i == xefg_deep_reuse::kLast && deep.place != 0u ? ctx.deep[deep.place - 1u] : at.privT[i]; };
        if (scaled)
        {
            // XeFG's input -> what step 0 and step 11's skip read
            const PrivateTensor& in = at.reduced[0];
            cb_.setRootSig(list, kScaleDown_.rs.Get());
            cb_.setPso(list, kScaleDown_.pso.Get());
            const uint32_t kd[12] = { at.baseW, at.baseH, at.inW, at.inH, in.padded, in.rows };
            cb_.setRootConsts(list, 0, 12, kd, 0);
            cb_.setRootUav(list, 1, in.buf->GetGPUVirtualAddress());
            cb_.setRootUav(list, 2, at.reduced[1].buf->GetGPUVirtualAddress());
            cb_.setRootUav(list, 3, ctx.magicBuf->GetGPUVirtualAddress()); // not used
            cb_.setRootTable(list, 4, inTexH);
            cb_.dispatch(list, (in.padded + 7u) / 8u, (in.rows + 7u) / 8u, 1u);
            UavBarrier(list);
        }

        const bool all = aco.tag != 0u && aco.timed == xefg_aco::kSteps; // all steps are timed, not one of them
        const uint32_t timed = all ? aco_.BeginTime(list, *size, aco.tag) : 0u;
        ManifestEntry first{};
        first.mt = UNetFirstTiles::mt;
        first.nt = UNetFirstTiles::nt;
        first.waves = UNetFirstTiles::waves;
        for (uint32_t i = 0; i < kUNetSteps; ++i)
        {
            if (deep.taken && i >= xefg_deep_reuse::kFirst && i <= xefg_deep_reuse::kLast)
                continue;
            const auto& d = kUNetDefs[i];
            const auto& v = scaled && i == 0u ? first : TilesOf(at, i);
            const PrivateTensor* in = i > 0u ? &tensorOf(i - 1u) : scaled ? &at.reduced[0] : nullptr;
            const PrivateTensor* skip = d.kind != UNetKind::Up ? nullptr : d.skip >= 0 ? &at.privT[d.skip] : scaled ? &at.reduced[1] : nullptr;
            const PrivateTensor* out = i + 1u < kUNetSteps ? &tensorOf(i) : scaled ? &at.reduced[2] : nullptr;

            const bool look = aco.compare == i;
            const auto recordAco = [&, in](ID3D12Resource* to) noexcept
            {
                const xefg_aco::Memory w{ ctx.repackedW[i]->GetGPUVirtualAddress(), ctx.repackedW[i]->GetDesc().Width },
                    p{ ctx.repackedP[i]->GetGPUVirtualAddress(), ctx.repackedP[i]->GetDesc().Width };
                const xefg_aco::Tensor from = in ? AcoTensor(*in, in->buf.Get()) : xefg_aco::Tensor{}, other = skip ? AcoTensor(*skip, skip->buf.Get()) : xefg_aco::Tensor{};
                const auto pass = out ? xefg_aco::StepPass(aco_.Card(), i, at.inW, at.inH, in ? &from : nullptr, skip ? &other : nullptr, AcoTensor(*out, to), w, p, (aco.swept >> i & 1u) != 0u)
                                      : xefg_aco::LastPass(aco_.Card(), at.inW, at.outW[i], at.outH[i], from, w, p);
                if (!pass.Valid() || !aco_.Pipeline(pass.kernel))
                {
                    aco_.Refuse(xefg_aco::Refusal::Memory, ",\"step\":" + std::to_string(i));
                    return false;
                }
                RecordAcoStep(list, pass, i, i == 0u ? inTexH : skipTexH, outTexH);
                return true;
            };
            // Step 11 may be left to the composition (AcoCompose.h)
            if (!out && aco.fast && !look && !all && xefg_aco::TheCompose().Expected(list))
            {
                xefg_aco::Tail tail;
                tail.list = list;
                tail.width = at.outW[i], tail.height = at.outH[i];
                tail.in = AcoTensor(*in, in->buf.Get());
                tail.weights = { ctx.repackedW[i]->GetGPUVirtualAddress(), ctx.repackedW[i]->GetDesc().Width };
                tail.params = { ctx.repackedP[i]->GetGPUVirtualAddress(), ctx.repackedP[i]->GetDesc().Width };
                tail.pass = xefg_aco::LastPass(aco_.Card(), at.inW, tail.width, tail.height, tail.in, tail.weights, tail.params);
                tail.root = aco_.Root(), tail.pipeline = aco_.Pipeline(tail.pass.kernel);
                tail.skip = skipTexH, tail.made = outTexH;
                if (tail.pass.Valid() && tail.pipeline && aco_.Offer(device_, *size, tail))
                    break;
            }
            const bool alone = aco.tag != 0u && aco.timed == i;
            const uint32_t began = alone ? aco_.BeginTime(list, *size, aco.tag, i) : 0u;
            const bool fast = aco.fast && i >= aco.first && i <= aco.last && (out || !look) && !(look && aco.proving) && recordAco(out ? out->buf.Get() : nullptr);
            if (alone)
                aco_.EndTime(list, began);
            if (fast && !look)
                continue;

            if (d.kind == UNetKind::Up && !v.fused)
            {
                const PrivateTensor& up = at.privUp[i];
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
                cb_.dispatch(list, UpPassGroups(up.w, up.h, quadUps_), uint32_t(d.cin) / 16u, 1u);
                UavBarrier(list);
                in = &up;
            }

            const bool pool = (d.kind == UNetKind::Pool);
            const bool vertical = pool || v.fused;
            const uint32_t convW = pool ? 2u * at.outW[i] : at.outW[i];
            const uint32_t convH = pool ? 2u * at.outH[i] : at.outH[i];
            const uint32_t tilesX = (convW + 15u) / 16u;
            const uint32_t unitsX = vertical ? tilesX : (tilesX + v.mt - 1u) / v.mt;
            const uint32_t unitsY = pool ? at.outH[i] : (vertical ? (convH + v.mt - 1u) / v.mt : convH);
            const uint32_t kc[12] = {
                convW, convH, out ? out->padded : 0u, unitsX,
                in ? in->rows : 0u, in ? in->padded : 0u,
                at.outW[i], at.outH[i], out ? out->rows : 0u, unitsY,
                skip ? skip->padded : 0u, skip ? skip->rows : 0u
            };
            const Kernel& k = scaled && i == 0u ? kScaleFirst_ : kernels_.at(v.file);
            const auto recordOrdinary = [&](ID3D12Resource* to, D3D12_GPU_VIRTUAL_ADDRESS scales, D3D12_GPU_VIRTUAL_ADDRESS biases) noexcept
            {
                cb_.setRootSig(list, k.rs.Get());
                cb_.setPso(list, k.pso.Get());
                cb_.setRootConsts(list, 0, 12, kc, 0);
                cb_.setRootUav(list, 1, (in ? in->buf : ctx.magicBuf)->GetGPUVirtualAddress());
                cb_.setRootSrv(list, 2, ctx.repackedW[i]->GetGPUVirtualAddress());
                cb_.setRootSrv(list, 3, scales);
                cb_.setRootSrv(list, 4, biases);
                cb_.setRootUav(list, 5, to->GetGPUVirtualAddress());

                UINT slot = 6;
                if (i == 0u && !scaled)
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
            };
            ID3D12Resource* const target = (out ? out->buf : ctx.magicBuf).Get();
            const D3D12_GPU_VIRTUAL_ADDRESS scales = ctx.repackedP[i]->GetGPUVirtualAddress(), biases = scales + uint64_t(d.cout) * 4ull;
            if (look && !out)
            {
                // XeFG's texture: ACO's picture over an empty one, then the ordinary one, which stays
                const uint64_t bytes = uint64_t(at.pictureW) * uint64_t(at.pictureH) * 16ull;
                ID3D12Resource* const scratch = size->scratch.Get();
                recordOrdinary(target, aco_.PoisonScales(), aco_.PoisonBiases());
                const bool made = recordAco(nullptr);
                RecordSnap(list, at, outTexH, scratch->GetGPUVirtualAddress() + bytes);
                recordOrdinary(target, scales, biases);
                RecordSnap(list, at, outTexH, scratch->GetGPUVirtualAddress());
                if (made)
                    RecordAcoPiece(list, *size, i, xefg_aco::ShapeOfPicture(at.pictureW, at.pictureH), scratch, 0u, scratch, bytes);
                continue;
            }
            if (!fast)
                recordOrdinary(target, scales, biases);
            if (look)
            {
                // The other one's into a buffer that has the same around the picture. ACO's over nothing
                ID3D12Resource* const scratch = size->scratch.Get();
                Transition(list, target, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
                list->CopyBufferRegion(scratch, 0u, target, 0u, target->GetDesc().Width);
                Transition(list, target, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                Transition(list, scratch, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                bool made = fast;
                if (fast)
                    recordOrdinary(scratch, scales, biases);
                else
                {
                    recordOrdinary(scratch, aco_.PoisonScales(), aco_.PoisonBiases());
                    made = recordAco(scratch);
                }
                if (made)
                    RecordAcoPiece(list, *size, i, xefg_aco::ShapeOf(AcoTensor(*out, target)), fast ? scratch : target, 0u, fast ? target : scratch, 0u);
            }
        }
        if (all)
            aco_.EndTime(list, timed);

        if (scaled)
        {
            // Step 11's output -> XeFG's texture
            const PrivateTensor& made = at.reduced[2];
            const auto params = ctx.repackedP[kUNetSteps - 1u]->GetGPUVirtualAddress();
            cb_.setRootSig(list, kScaleUp_.rs.Get());
            cb_.setPso(list, kScaleUp_.pso.Get());
            const uint32_t ku[12] = {
                at.pictureW, at.pictureH, made.w, made.h, made.padded, made.rows,
                std::bit_cast<uint32_t>(float(at.inW) / float(at.baseW)), std::bit_cast<uint32_t>(float(at.inH) / float(at.baseH))
            };
            cb_.setRootConsts(list, 0, 12, ku, 0);
            cb_.setRootUav(list, 1, made.buf->GetGPUVirtualAddress());
            cb_.setRootSrv(list, 2, ctx.repackedW[kUNetSteps - 1u]->GetGPUVirtualAddress()); // these four aren't used
            cb_.setRootSrv(list, 3, params);
            cb_.setRootSrv(list, 4, params);
            cb_.setRootUav(list, 5, ctx.magicBuf->GetGPUVirtualAddress());
            cb_.setRootTable(list, 6, outTexH);
            cb_.dispatch(list, (at.pictureW + 7u) / 8u, (at.pictureH + 7u) / 8u, 1u);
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
        const uint32_t W = ctx.whole.pictureW;
        const uint32_t H = ctx.whole.pictureH;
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
        RecordUNetChainUnlocked(list, ctx, ctx.whole, {}, inTexH, skipTexH, outTexH);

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

    void RetireContextUnlocked(ContextChain& ctx) noexcept
    {
        RetireVerifyUnlocked(ctx.verify);
        for (auto& w : ctx.repackedW)
            Retire(w);
        for (auto& p : ctx.repackedP)
            Retire(p);
        RetireTensorsUnlocked(ctx.whole);
        RetireTensorsUnlocked(ctx.part);
        RetireTensorsUnlocked(ctx.side);
        Retire(ctx.magicBuf);
        for (auto& t : ctx.deep)
            Retire(t.buf);
        ctx.repacked = false;
    }

    void ResetUnlocked() noexcept
    {
        installGen_.fetch_add(1u, std::memory_order_acq_rel);
        RetireSelfTestBuffersUnlocked();
        for (auto& kv : contexts_)
            RetireContextUnlocked(kv.second);
        contexts_.clear();
        aco_.Reset();
        tiles_.Reset(TileTrials::Mode::Off);
        tileTimes_.reset();
        smallLeft_ = 0u;
        xefg_aco::TheCompose().Reset();
        kernels_.clear();
        kSelfTest_ = {};
        kRepackW_ = {};
        kRepackP_ = {};
        kUp_ = {};
        kUpTex_ = {};
        kScaleDown_ = {};
        kScaleFirst_ = {};
        kScaleUp_ = {};
        kVerifySnap_ = {};
        kVerifyCmp_ = {};
        device_ = nullptr;
        descInc_ = 0;
        selfTestMatches_ = -1;
        selfTestRecorded_ = false;
        selfTestWaitFrames_ = 0u;
        selfTestOutcome_ = SelfTestOutcome::Pending;
        optInProbeOnly_ = false;
        logged50_ = false;
        logged100_ = false;
        shadersReady_ = false;
        installState_.store(ChainInstallState::Idle, std::memory_order_release);
        kernelsDone_.store(0u, std::memory_order_release);
        kernelsTotal_.store(0u, std::memory_order_release);
        ready_.store(false, std::memory_order_release);
        active_.store(false, std::memory_order_release);
        failed_.store(false, std::memory_order_release);
        verifiedExact_.store(false, std::memory_order_release);
        optInAvailable_.store(false, std::memory_order_release);
        activeArch_ = UNetArch::None;
        envMode_ = UNetChainEnvMode::Default;
    }

    mutable std::mutex mutex_;
    std::shared_ptr<RuntimeLifetimeGate> gate_;
    RuntimeCallbacks cb_{};
    ID3D12Device* device_ = nullptr;
    UINT descInc_ = 0;
    int selfTestMatches_ = -1;
    bool selfTestRecorded_ = false;
    uint32_t selfTestWaitFrames_ = 0u;
    SelfTestOutcome selfTestOutcome_{SelfTestOutcome::Pending};
    bool optInProbeOnly_ = false;
    bool logged50_ = false;
    bool logged100_ = false;
    bool shadersReady_ = false;
    bool verifyRequested_ = false;
    std::atomic<uint64_t> installGen_{1u};
    std::atomic<ChainInstallState> installState_{ChainInstallState::Idle};
    std::atomic<uint32_t> kernelsDone_{0u};
    std::atomic<uint32_t> kernelsTotal_{0u};
    std::atomic<bool> ready_{false};
    std::atomic<bool> active_{false};
    std::atomic<bool> failed_{false};
    std::atomic<bool> verifiedExact_{false};
    std::atomic<bool> optInAvailable_{false};
    UNetArch activeArch_{UNetArch::None};
    UNetChainEnvMode envMode_{UNetChainEnvMode::Default};
    Manifest manifest_{};
    int32_t selfTestExpected_[256]{};
    ComPtr<ID3D12Resource> selfTestIn_;
    ComPtr<ID3D12Resource> selfTestOut_;
    ComPtr<ID3D12Resource> selfTestMagic_;
    ComPtr<ID3D12Resource> selfTestRb_;
    int32_t* selfTestRbMapped_ = nullptr;
    Kernel kSelfTest_{};
    Kernel kRepackW_{};
    Kernel kRepackP_{};
    bool quadUps_ = false;
    bool earlyLoads_ = false; // manifest_ is the second set's
    TileTrials tiles_;        // RDNA 3's second set, which has tiles of its own
    Manifest small_{};
    uint32_t smallLeft_ = 0u; // of its kernels, those that aren't there yet
    bool smallNow_ = false;   // the picture that is being recorded runs on it
    std::unique_ptr<xefg_dp4a_perf::KernelTimes> tileTimes_;
    Kernel kUp_{}; // the QUAD ones of these two with quadUps_
    Kernel kUpTex_{};
    Kernel kScaleDown_{};
    Kernel kScaleFirst_{};
    Kernel kScaleUp_{};
    Kernel kVerifySnap_{};
    Kernel kVerifyCmp_{};
    std::map<std::string, Kernel> kernels_;
    std::unordered_map<xefgd_handle_t, ContextChain> contexts_;
    UNetChainDiagTracker diag_{};
    xefg_aco::Route aco_;
    std::filesystem::path snapFile_;
};

} // namespace xefg_unet_chain
