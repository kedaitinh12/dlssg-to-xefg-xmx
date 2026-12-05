#pragma once
// Pure cross-platform policy & validation helpers for the Model 16 Fusion U-Net chain port
// (12 dispatches across 11 unique shaders, matching upstream PortUNetConv.hlsl / PortUNetUp.hlsl).
// Zero Win32/D3D12 dependencies so both the verification harness and Linux CI unit tests share the exact table.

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

// Resolution class (0 = 1080p, 1 = 1440p, 2 = 4K) by half-res U-Net input pixels.
inline constexpr int UNetSizeClass(uint32_t width, uint32_t height) noexcept
{
    const uint64_t pixels = uint64_t(width) * uint64_t(height);
    return pixels <= 700000ull ? 0 : pixels <= 1500000ull ? 1 : 2;
}

// Computes the exact output (W, H) of each of the 12 U-Net steps from the half-res input (baseW, baseH).
inline bool ComputeUNetDims(uint32_t baseW, uint32_t baseH,
                            uint32_t outW[kUNetSteps], uint32_t outH[kUNetSteps]) noexcept
{
    if (baseW == 0 || baseH == 0 || baseW > 8192 || baseH > 8192)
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
            w = d.skip < 0 ? baseW : outW[d.skip];
            h = d.skip < 0 ? baseH : outH[d.skip];
        }
        outW[i] = w;
        outH[i] = h;
    }
    return true;
}

// Validates a captured 12-dispatch U-Net chain (exact layer order and per-level dimensions).
inline bool ValidateUNetChain(std::span<const uint8_t> layerIndices,
                              std::span<const uint32_t> constW,
                              std::span<const uint32_t> constH,
                              uint32_t outW[kUNetSteps],
                              uint32_t outH[kUNetSteps]) noexcept
{
    if (layerIndices.size() != kUNetSteps || constW.size() != kUNetSteps || constH.size() != kUNetSteps)
        return false;
    const uint32_t baseW = constW[0];
    const uint32_t baseH = constH[0];
    if (baseW == 0 || baseH == 0 || baseW > 8192 || baseH > 8192)
        return false;

    uint32_t w = baseW;
    uint32_t h = baseH;
    for (uint32_t i = 0; i < kUNetSteps; ++i)
    {
        const auto& d = kUNetDefs[i];
        if (layerIndices[i] != d.layerIdx)
            return false;
        if (d.kind == UNetKind::Pool)
        {
            if (constW[i] != w || constH[i] != h)
                return false;
            w = (w + 1u) / 2u;
            h = (h + 1u) / 2u;
        }
        else if (d.kind == UNetKind::Up)
        {
            w = d.skip < 0 ? baseW : outW[d.skip];
            h = d.skip < 0 ? baseH : outH[d.skip];
            if (constW[i] != w || constH[i] != h)
                return false;
        }
        else
        {
            if (constW[i] != w || constH[i] != h)
                return false;
        }
        outW[i] = w;
        outH[i] = h;
    }
    return true;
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

// Runtime gate for the D3D12 native U-Net Wave Matrix chain (v17r48).
// - XEFG_NATIVE_CHAIN=0: always disabled.
// - Unset: enabled by default on RDNA 4, opt-in (disabled by default) on RDNA 3.
// - XEFG_NATIVE_CHAIN=1: enables RDNA 3 (and RDNA 4), still requiring native amd_driver_ext,
//   matching amd_ext layout, 256/256 self-test for that layout, and ready shader pack.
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
    if (gpuArch == UNetArch::Rdna4)
        return true;
    if (gpuArch == UNetArch::Rdna3)
        return envMode == UNetChainEnvMode::ForceOn;
    return false;
}

// Guard against unstable/rotating XeFG descriptor tables: if weights have to be repacked
// more than 3 times for the same context, disable the chain and fall back to per-layer.
inline constexpr uint32_t kMaxRepacksPerContext = 3u;

inline constexpr bool IsWeightRepackExcessive(uint32_t repackCount) noexcept
{
    return repackCount > kMaxRepacksPerContext;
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

    const bool optInProbeOnly = (arch == UNetArch::Rdna3 && envMode == UNetChainEnvMode::Default);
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

} // namespace xefg_unet_chain
