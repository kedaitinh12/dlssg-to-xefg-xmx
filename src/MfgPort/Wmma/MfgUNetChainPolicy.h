#pragma once
// Pure cross-platform policy & validation helpers for the Model 16 Fusion U-Net chain port
// (12 dispatches across 11 unique shaders, matching upstream PortUNetConv.hlsl / PortUNetUp.hlsl).
// Zero Win32/D3D12 dependencies so both the verification harness and Linux CI unit tests share the exact table.

#include "TileTrials.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace xefg_unet_chain
{

enum class UNetKind : uint8_t
{
    Pool = 0,
    Conv = 1,
    Up = 2,
};

struct UNetLayerDef
{
    uint8_t layerIdx;    // 1-based index into xefg_cuda::kLayers (1..11)
    const char* program; // Intel program id matching wmma\<program>.dxbc
    uint16_t cin;
    uint16_t cout;
    UNetKind kind;
    int8_t skip;         // step index (0..2) whose output is added as skip, or -1 for XeFG input texture
    int16_t lo;          // requantization lower clamp bound (0 or -128)
    uint8_t family;      // 0 = PoolConv, 1 = UpSkip Decoder (matches xefg_wmma_layers.hlsl)
    uint8_t tileW;       // dot4 reference tileW (8 for Pool, 16 otherwise)
    uint8_t tileH;       // dot4 reference tileH
    uint8_t gridZ;       // dot4 reference gridZ
};

inline constexpr uint32_t kUNetSteps = 12;

// Exact 12-dispatch Fusion U-Net chain order (steps 0..11)
inline constexpr UNetLayerDef kUNetDefs[kUNetSteps] = {
    {  1, "aa016078",  16,  16, UNetKind::Pool,  0,    0, 0,  8, 16, 1 },
    {  2, "198d6bf8",  16,  32, UNetKind::Pool,  0,    0, 0,  8,  8, 1 },
    {  3, "dcd8becf",  32,  64, UNetKind::Pool,  0,    0, 0,  8, 16, 2 },
    {  4, "efbe3788",  64, 128, UNetKind::Pool,  0,    0, 0,  8,  8, 4 },
    {  5, "50f0c205", 128,  64, UNetKind::Conv,  0,    0, 0, 16,  4, 4 },
    { 10, "748b0baf",  64,  64, UNetKind::Up,    2,    0, 1, 16,  8, 1 },
    {  6, "a3c3caa1",  64,  32, UNetKind::Conv,  0, -128, 0, 16,  8, 1 },
    { 11, "cb391582",  32,  32, UNetKind::Up,    1,    0, 1, 16, 16, 1 },
    {  8, "06e97933",  32,  16, UNetKind::Conv,  0, -128, 0, 16, 16, 1 },
    {  9, "3ed03daf",  16,  16, UNetKind::Up,    0,    0, 1, 16, 16, 1 },
    {  7, "9481d452",  16,  16, UNetKind::Conv,  0, -128, 0, 16, 16, 1 },
    {  9, "3ed03daf",  16,  16, UNetKind::Up,   -1,    0, 1, 16, 16, 1 },
};

// Step 0 on the port's tensor instead of XeFG's input texture (unet_first.dxil), for a U-Net at a part of its size: the tiles it is
// built with, at every size class. Step 11 has the shape of step 9 and runs its kernel then, with its own weights
struct UNetFirstTiles
{
    static constexpr uint32_t mt = 2u, nt = 1u, waves = 2u;
};

// Resolution class (0 = 1080p, 1 = 1440p, 2 = 4K) by half-res U-Net input pixels.
inline constexpr int UNetSizeClass(uint32_t width, uint32_t height) noexcept
{
    const uint64_t pixels = uint64_t(width) * uint64_t(height);
    return pixels <= 700000ull ? 0 : pixels <= 1500000ull ? 1 : 2;
}

// Computes the exact output (W, H) of each of the 12 U-Net steps from the padded encoder input
// (baseW, baseH) and the true half-res decoder output (targetW, targetH) (v17r58l).
// Encoder Pool steps halve (baseW, baseH) rounding up; decoder Up steps use ceilDiv(target, 2^(skip+1))
// and must fit inside both the skip tensor and 2x the preceding low-res tensor.
inline bool ComputeUNetDims(uint32_t baseW, uint32_t baseH,
                            uint32_t targetW, uint32_t targetH,
                            uint32_t outW[kUNetSteps], uint32_t outH[kUNetSteps]) noexcept
{
    if (baseW == 0 || baseH == 0 || baseW > 8192 || baseH > 8192)
        return false;
    if (targetW == 0 || targetH == 0 || targetW > baseW || targetH > baseH)
        return false;
    uint32_t w = baseW;
    uint32_t h = baseH;
    for (uint32_t i = 0; i < kUNetSteps; ++i)
    {
        const auto& d = kUNetDefs[i];
        if (d.kind == UNetKind::Pool)
        {
            w = (w + 1u) / 2u;
            h = (h + 1u) / 2u;
        }
        else if (d.kind == UNetKind::Up)
        {
            const uint32_t div = 1u << static_cast<uint32_t>(d.skip + 1);
            const uint32_t wantW = (targetW + div - 1u) / div;
            const uint32_t wantH = (targetH + div - 1u) / div;
            const uint32_t skipW = (d.skip < 0) ? baseW : outW[d.skip];
            const uint32_t skipH = (d.skip < 0) ? baseH : outH[d.skip];
            const uint32_t needLoW = (wantW + 1u) / 2u;
            const uint32_t needLoH = (wantH + 1u) / 2u;
            if (wantW > skipW || wantH > skipH || i == 0u ||
                needLoW > outW[i - 1u] || needLoH > outH[i - 1u])
                return false;
            w = wantW;
            h = wantH;
        }
        outW[i] = w;
        outH[i] = h;
    }
    return true;
}

// Overload for unpadded/exact cases where targetW == baseW and targetH == baseH.
inline bool ComputeUNetDims(uint32_t baseW, uint32_t baseH,
                            uint32_t outW[kUNetSteps], uint32_t outH[kUNetSteps]) noexcept
{
    return ComputeUNetDims(baseW, baseH, baseW, baseH, outW, outH);
}

enum class UNetValidateReason : uint8_t
{
    Ok = 0,
    BadSize = 1,
    BadBaseExtent = 2,
    LayerMismatch = 3,
    ShapeMismatch = 4,
};

inline constexpr const char* UNetValidateReasonName(UNetValidateReason r) noexcept
{
    switch (r)
    {
    case UNetValidateReason::Ok: return "ok";
    case UNetValidateReason::BadSize: return "bad_size";
    case UNetValidateReason::BadBaseExtent: return "bad_base_extent";
    case UNetValidateReason::LayerMismatch: return "layer_mismatch";
    case UNetValidateReason::ShapeMismatch: return "shape_mismatch";
    default: return "unknown";
    }
}

struct UNetValidateResult
{
    bool ok{false};
    UNetValidateReason reason{UNetValidateReason::Ok};
    uint32_t step{0};
    uint8_t gotLayer{0};
    uint8_t wantLayer{0};
    uint32_t gotW{0};
    uint32_t gotH{0};
    uint32_t wantW{0};
    uint32_t wantH{0};
};

// Validates a captured 12-dispatch U-Net chain and returns exact failure details on mismatch.
inline UNetValidateResult ValidateUNetChainDetailed(std::span<const uint8_t> layerIndices,
                                                    std::span<const uint32_t> constW,
                                                    std::span<const uint32_t> constH,
                                                    uint32_t outW[kUNetSteps],
                                                    uint32_t outH[kUNetSteps]) noexcept
{
    if (layerIndices.size() != kUNetSteps || constW.size() != kUNetSteps || constH.size() != kUNetSteps)
        return {false, UNetValidateReason::BadSize};
    const uint32_t baseW = constW[0];
    const uint32_t baseH = constH[0];
    if (baseW == 0 || baseH == 0 || baseW > 8192 || baseH > 8192)
        return {false, UNetValidateReason::BadBaseExtent, 0u, layerIndices[0], kUNetDefs[0].layerIdx, baseW, baseH, 0u, 0u};

    // v17r58l: Encoder runs on padded (baseW, baseH) (W aligned to 256, H to 32), while decoder
    // runs on true half-res (targetW, targetH) = constW/H[11], with level L = skip + 1.
    const uint32_t targetW = constW[kUNetSteps - 1u];
    const uint32_t targetH = constH[kUNetSteps - 1u];
    if (targetW == 0 || targetH == 0 || targetW > baseW || targetH > baseH)
        return {false, UNetValidateReason::ShapeMismatch, kUNetSteps - 1u, layerIndices[kUNetSteps - 1u], kUNetDefs[kUNetSteps - 1u].layerIdx, targetW, targetH, baseW, baseH};

    uint32_t w = baseW;
    uint32_t h = baseH;
    for (uint32_t i = 0; i < kUNetSteps; ++i)
    {
        const auto& d = kUNetDefs[i];
        if (layerIndices[i] != d.layerIdx)
            return {false, UNetValidateReason::LayerMismatch, i, layerIndices[i], d.layerIdx, constW[i], constH[i], w, h};
        if (d.kind == UNetKind::Pool)
        {
            if (constW[i] != w || constH[i] != h)
                return {false, UNetValidateReason::ShapeMismatch, i, layerIndices[i], d.layerIdx, constW[i], constH[i], w, h};
            w = (w + 1u) / 2u;
            h = (h + 1u) / 2u;
        }
        else if (d.kind == UNetKind::Up)
        {
            const uint32_t div = 1u << static_cast<uint32_t>(d.skip + 1);
            const uint32_t wantW = (targetW + div - 1u) / div;
            const uint32_t wantH = (targetH + div - 1u) / div;
            const uint32_t skipW = (d.skip < 0) ? baseW : outW[d.skip];
            const uint32_t skipH = (d.skip < 0) ? baseH : outH[d.skip];
            const uint32_t needLoW = (wantW + 1u) / 2u;
            const uint32_t needLoH = (wantH + 1u) / 2u;
            if (constW[i] != wantW || constH[i] != wantH ||
                wantW > skipW || wantH > skipH || i == 0u ||
                needLoW > outW[i - 1u] || needLoH > outH[i - 1u])
            {
                return {false, UNetValidateReason::ShapeMismatch, i, layerIndices[i], d.layerIdx, constW[i], constH[i], wantW, wantH};
            }
            w = wantW;
            h = wantH;
        }
        else
        {
            if (constW[i] != w || constH[i] != h)
                return {false, UNetValidateReason::ShapeMismatch, i, layerIndices[i], d.layerIdx, constW[i], constH[i], w, h};
        }
        outW[i] = w;
        outH[i] = h;
    }
    return {true, UNetValidateReason::Ok};
}

// Validates a captured 12-dispatch U-Net chain (exact layer order and per-level dimensions).
inline bool ValidateUNetChain(std::span<const uint8_t> layerIndices,
                              std::span<const uint32_t> constW,
                              std::span<const uint32_t> constH,
                              uint32_t outW[kUNetSteps],
                              uint32_t outH[kUNetSteps]) noexcept
{
    return ValidateUNetChainDetailed(layerIndices, constW, constH, outW, outH).ok;
}

enum class UNetDiagReject : uint8_t
{
    NoRootSig = 0,
    NoTables = 1,
    CaptureBreak = 2,
    ValidateFailed = 3,
    PostNotReached = 4,
    SkipMismatch = 5,  // a repacked chain exists but step 0 does not match it (size, weight table, resources, verify)
    Count = 6,
};

inline constexpr const char* UNetDiagRejectName(UNetDiagReject r) noexcept
{
    switch (r)
    {
    case UNetDiagReject::NoRootSig: return "no_root_sig";
    case UNetDiagReject::NoTables: return "no_tables";
    case UNetDiagReject::CaptureBreak: return "capture_break";
    case UNetDiagReject::ValidateFailed: return "validate_failed";
    case UNetDiagReject::PostNotReached: return "post_not_reached";
    case UNetDiagReject::SkipMismatch: return "skip_mismatch";
    default: return "unknown";
    }
}

// Pure policy tracker for U-Net chain activation diagnostics (v17r58h):
// deduplicates each reject reason to a single log line and schedules a periodic summary
// every 300 executes until the chain transitions to active.
struct UNetChainDiagTracker
{
    static constexpr uint64_t kSummaryInterval = 300u;

    std::array<bool, static_cast<size_t>(UNetDiagReject::Count)> logged{};
    uint64_t executesSeen{0};
    uint64_t captureStarts{0};
    uint64_t captureCompleted{0};
    uint64_t validatePassed{0};

    bool ShouldLogReject(UNetDiagReject reason) noexcept
    {
        const auto idx = static_cast<size_t>(reason);
        if (idx >= logged.size() || logged[idx])
            return false;
        logged[idx] = true;
        return true;
    }

    void NoteCaptureStart() noexcept { ++captureStarts; }
    void NoteCaptureCompleted() noexcept { ++captureCompleted; }
    void NoteValidatePassed() noexcept { ++validatePassed; }

    bool NoteExecute(bool chainActive) noexcept
    {
        if (chainActive)
            return false;
        ++executesSeen;
        return (executesSeen % kSummaryInterval) == 0u;
    }

    void Reset() noexcept
    {
        logged.fill(false);
        executesSeen = 0;
        captureStarts = 0;
        captureCompleted = 0;
        validatePassed = 0;
    }
};

// v17r58j: Preserve an active U-Net capture across per-layer shape/PSO fallback to stock
// (OnPreDispatch already recorded the step, stock executes the exact layer, and OnPostDispatch
// runs after stock dispatch so step 11 can still finalize the 12-step chain).
inline constexpr bool ShouldPreserveUNetCaptureOnStockFallback(bool allowChain, bool capturing) noexcept
{
    return allowChain && capturing;
}

// v17r58j: Lock-free bitmask helper for one-shot per-layer shape_reject diagnostics (1-based layerIdx).
inline constexpr uint32_t ShapeRejectLayerBit(uint32_t layerIdx) noexcept
{
    return (layerIdx >= 1u && layerIdx <= 32u) ? (1u << (layerIdx - 1u)) : 0u;
}


enum class UNetVerifyOutcome : uint8_t
{
    NotRequested = 0,
    Pending = 1,
    Exact = 2,
    Mismatch = 3,
    Error = 4,
};

enum class UNetArch : uint8_t
{
    None = 0,
    Rdna3 = 1,
    Rdna4 = 2,
};

enum class UNetChainEnvMode : uint8_t
{
    Default = 0,  // XEFG_NATIVE_CHAIN unset
    ForceOn = 1,  // XEFG_NATIVE_CHAIN=1
    ForceOff = 2, // XEFG_NATIVE_CHAIN=0
};

// Runtime gate for the D3D12 native U-Net Wave Matrix chain (v17r54; updated v17r64, v17r71).
// - XEFG_NATIVE_CHAIN=0: always disabled.
// - Unset / XEFG_NATIVE_CHAIN=1: enabled by default on both RDNA 4 and RDNA 3 (verified on RX 9070 XT
//   v17r63: chain 2.049 ms clean, per-layer 2.059 ms clean, stock 3.153 ms; and RX 7800 XT v17r63:
//   Run 4 per-layer forced ~150 FPS clean [>=146 FPS gate], A/B median real stock 5.113 ms / per-layer
//   4.016 ms / chain 4.011 ms, synthetic verify 17/17 EXACT). Both RDNA 4 and RDNA 3 share chain primary
//   + per-layer amd_ext fallback with no guard, still requiring native amd_driver_ext, matching amd_ext
//   layout, 256/256 self-test for that layout, and ready shader pack.
// - RDNA 3 iGPUs run D3D12 dot4 (isNativeAmdDriverExt == false) and are excluded.
inline constexpr bool ShouldEnableUNetChain(UNetArch gpuArch,
                                            bool isNativeAmdDriverExt,
                                            UNetArch amdExtLayout,
                                            int selfTestMatches,
                                            UNetChainEnvMode envMode,
                                            bool shadersReady) noexcept
{
    if (envMode == UNetChainEnvMode::ForceOff)
        return false;
    if (!isNativeAmdDriverExt || !shadersReady || selfTestMatches != 256)
        return false;
    if (gpuArch == UNetArch::None || amdExtLayout != gpuArch)
        return false;
    if (gpuArch == UNetArch::Rdna4 || gpuArch == UNetArch::Rdna3)
        return true;
    return false;
}

// PortUNetUp.hlsl's QUAD passes make four output pixels per thread, with the same bytes. Upstream measured them a third
// faster on RDNA 4 (RX 9070 XT) and 40 % slower on RDNA 2, nobody has on RDNA 3. env: XEFG_UNET_QUAD_UPS, -1 when it isn't set
inline constexpr bool UseQuadUps(UNetArch gpuArch, int env) noexcept
{
    return env >= 0 ? env != 0 : gpuArch == UNetArch::Rdna4;
}

// FakeMichau's second set of RDNA 4's kernels (build 33, amd_ext_early), whose waves wait less for memory. The same bytes, tiles
// and dispatches as the first set's. With model 18 a tester of his measured 2.5 to 2.8 % less GPU time on an RX 9070 XT, model 16
// hasn't been measured. env: XEFG_UNET_EARLY_LOADS, -1 when it isn't set
inline constexpr bool UseEarlyLoads(UNetArch layout, int env) noexcept
{
    return layout == UNetArch::Rdna4 && env != 0;
}

// RDNA 3's second set (amd_ext_rdna3_small), against the first one in the game. env: XEFG_UNET_SMALL_TILES, 0 without it, 2 whatever the clock says, -1 when it isn't set
inline constexpr TileTrials::Mode SmallTilesMode(UNetArch layout, int env) noexcept
{
    return layout != UNetArch::Rdna3 || env == 0 ? TileTrials::Mode::Off : env == 2 ? TileTrials::Mode::Always : TileTrials::Mode::Timed;
}

// Groups along x of an up pass (64 threads each), for an output of w x h
inline constexpr uint32_t UpPassGroups(uint32_t w, uint32_t h, bool quad) noexcept
{
    const uint32_t threads = quad ? ((w + 1u) / 2u) * ((h + 1u) / 2u) : w * h;
    return (threads + 63u) / 64u;
}

// Guard against unstable/rotating XeFG descriptor tables: if weights have to be repacked
// more than 3 times for the same context, disable the chain and fall back to per-layer.
inline constexpr uint32_t kMaxRepacksPerContext = 3u;

inline constexpr bool IsWeightRepackExcessive(uint32_t repackCount) noexcept
{
    return repackCount > kMaxRepacksPerContext;
}

// Key repacked U-Net weights by (context, model). XeFG allocates parameter descriptor tables
// from a rotating ring per frame in 1.3.4.95+, so table GPU pointers move while weights stay static.
struct UNetWeightKey
{
    uintptr_t context = 0;
    int32_t model = 0;

    constexpr bool operator==(const UNetWeightKey& o) const noexcept
    {
        return context == o.context && model == o.model;
    }
    constexpr bool operator!=(const UNetWeightKey& o) const noexcept
    {
        return !(*this == o);
    }
};

inline constexpr bool ShouldRepackUNetWeights(bool repacked, UNetWeightKey cachedKey, UNetWeightKey currentKey) noexcept
{
    return !repacked || cachedKey != currentKey;
}

// v17r50: Non-blocking U-Net chain installation & self-test state machine.
enum class ChainInstallState : uint8_t
{
    Idle = 0,
    Compiling = 1,
    SelfTestPending = 2,
    Ready = 3,
    Unavailable = 4,
};

enum class SelfTestOutcome : uint8_t
{
    Pending = 0,
    Pass = 1,
    Fail = 2,
};

// Readback sentinel value (0xDEADBEEF = -559038737). Outside the reachable self-test output
// range (|sum| <= 5000 + 16 * 128 * 128 = 267144), so it can never collide with a valid result.
inline constexpr uint32_t kSelfTestSentinel = 0xDEADBEEFu;
inline constexpr uint32_t kSelfTestTimeoutFrames = 120u;

inline constexpr const char* ChainInstallStateName(ChainInstallState state) noexcept
{
    switch (state)
    {
    case ChainInstallState::Idle: return "idle";
    case ChainInstallState::Compiling: return "compiling";
    case ChainInstallState::SelfTestPending: return "selftest_pending";
    case ChainInstallState::Ready: return "ready";
    case ChainInstallState::Unavailable: return "unavailable";
    default: return "unknown";
    }
}

inline constexpr bool IsChainGenerationCurrent(uint64_t jobGen, uint64_t currentGen) noexcept
{
    return jobGen != 0u && jobGen == currentGen;
}

inline constexpr bool ShouldRecordSelfTest(ChainInstallState state,
                                           bool selfTestPsoReady,
                                           bool selfTestRecorded,
                                           SelfTestOutcome selfTestOutcome) noexcept
{
    return (state == ChainInstallState::Compiling || state == ChainInstallState::SelfTestPending) &&
           selfTestPsoReady && !selfTestRecorded && selfTestOutcome == SelfTestOutcome::Pending;
}

inline SelfTestOutcome EvaluateSelfTestReadback(const int32_t* got,
                                                const int32_t* expected,
                                                size_t count = 256) noexcept
{
    if (!got || !expected || count == 0)
        return SelfTestOutcome::Fail;
    const int32_t sentinel = static_cast<int32_t>(kSelfTestSentinel);
    for (size_t i = 0; i < count; ++i)
    {
        if (got[i] == sentinel)
            return SelfTestOutcome::Pending;
    }
    for (size_t i = 0; i < count; ++i)
    {
        if (got[i] != expected[i])
            return SelfTestOutcome::Fail;
    }
    return SelfTestOutcome::Pass;
}

inline constexpr ChainInstallState NextChainInstallState(ChainInstallState state,
                                                         uint32_t kernelsDone,
                                                         uint32_t kernelsTotal,
                                                         SelfTestOutcome selfTestOutcome,
                                                         UNetChainEnvMode envMode,
                                                         UNetArch arch,
                                                         bool selfTestTimedOut = false,
                                                         bool compileFailed = false) noexcept
{
    if (envMode == UNetChainEnvMode::ForceOff || arch == UNetArch::None)
        return ChainInstallState::Unavailable;

    if (state == ChainInstallState::Idle || state == ChainInstallState::Unavailable || state == ChainInstallState::Ready)
        return state;

    if (compileFailed || selfTestTimedOut || selfTestOutcome == SelfTestOutcome::Fail)
        return ChainInstallState::Unavailable;

    // v17r54: RDNA 3 is on by default like RDNA 4, so no arch is probe-only any more.
    const bool optInProbeOnly = false;
    const bool kernelsComplete = (kernelsTotal > 0u && kernelsDone >= kernelsTotal);

    if (state == ChainInstallState::Compiling)
    {
        if (!kernelsComplete)
            return ChainInstallState::Compiling;
        if (selfTestOutcome == SelfTestOutcome::Pass)
            return optInProbeOnly ? ChainInstallState::Unavailable : ChainInstallState::Ready;
        return ChainInstallState::SelfTestPending;
    }

    if (state == ChainInstallState::SelfTestPending)
    {
        if (selfTestOutcome == SelfTestOutcome::Pass)
            return optInProbeOnly ? ChainInstallState::Unavailable : ChainInstallState::Ready;
        return ChainInstallState::SelfTestPending;
    }

    return ChainInstallState::Unavailable;
}


// v17r71: RDNA 3 per-layer amd_ext guard removed (previously added in v17r62).
// Verified on RX 7800 XT (RDNA 3, 1440p HDR10, Hell is Us, FG x3, build v17r63):
//   - Run 4 (per-layer forced, chain off): ~150 FPS clean (>= 146 FPS gate).
//   - A/B median real frame: stock 5.113 ms, per-layer 4.016 ms (-21.5%), chain 4.011 ms (-21.6%).
//   - Offline synthetic verify: 17/17 layers EXACT (0 diff bytes).
// RDNA 3 now matches RDNA 4: U-Net chain primary + per-layer amd_ext fallback with no stock/Vulkan guard.
// XEFG_RDNA3_PERLAYER is retained as a logged no-op for script compatibility.
enum class Rdna3PerLayerGuardAction : uint8_t
{
    AllowPerLayer = 0,
    WarmupChainOnStock = 1,
    FallbackVulkanBridge = 2,
    FallbackStockDxil = 3,
};

inline constexpr Rdna3PerLayerGuardAction ResolveRdna3PerLayerGuard(
    UNetArch gpuArch,
    bool isNativeAmdDriverExt,
    ChainInstallState chainState,
    bool chainActive,
    bool chainFailed,
    bool vulkanBridgeAvailable,
    bool forcePerLayerEnv) noexcept
{
    (void)gpuArch;
    (void)isNativeAmdDriverExt;
    (void)chainState;
    (void)chainActive;
    (void)chainFailed;
    (void)vulkanBridgeAvailable;
    (void)forcePerLayerEnv;
    return Rdna3PerLayerGuardAction::AllowPerLayer;
}

inline constexpr bool ShouldGuardPerLayerToStock(Rdna3PerLayerGuardAction action) noexcept
{
    return action == Rdna3PerLayerGuardAction::WarmupChainOnStock ||
           action == Rdna3PerLayerGuardAction::FallbackStockDxil;
}

inline constexpr const char* Rdna3PerLayerGuardFallbackName(Rdna3PerLayerGuardAction action) noexcept
{
    switch (action)
    {
    case Rdna3PerLayerGuardAction::FallbackVulkanBridge: return "vulkan_bridge";
    case Rdna3PerLayerGuardAction::FallbackStockDxil:
    case Rdna3PerLayerGuardAction::WarmupChainOnStock: return "stock";
    default: return "none";
    }
}

} // namespace xefg_unet_chain
