#pragma once

// Fallback (Dp4aModel) native D3D12 flow-scaling policy & pure helpers.
// Ported from dlssg-to-xefg (GPL-3.0) NetworkPort flow-upsample scaling:
// XeFG's default-model flow networks only place fast, detailed motion well at its own 2x-4x
// interpolation times. For 5x/6x (frameCount > 3) or custom DLSSG.InterpolationTime on native
// D3D12 Fallback, both flow networks run at t = 0.5 and the 3892-byte flow upsample pass
// (XeFGFlowUp.hlsl) linearly scales the resulting flows by 2*t and 2*(1 - t).

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace FallbackFlowScale
{
enum class ShaderKind : uint8_t
{
    None = 0,
    CoarseIn = 1,
    RefineIn = 2,
    FlowUp = 3,
};

struct KnownShader
{
    size_t size;
    uint64_t fnv1a64;
    ShaderKind kind;
};

// Default-model (Dp4aModel) flow-net entry shaders (1.3.1 & 1.3.4) and final 3892-byte flow upsample.
inline constexpr std::array<KnownShader, 5> kKnownShaders = {{
    {6468u, 0x021b07c6f988f1b3ull, ShaderKind::CoarseIn},
    {7004u, 0xba22b3367bf2b905ull, ShaderKind::CoarseIn},
    {16432u, 0x060fddff6d47a1b9ull, ShaderKind::RefineIn},
    {18264u, 0x39a241b9b28c52e6ull, ShaderKind::RefineIn},
    {3892u, 0x0b7ec63a601e6fc4ull, ShaderKind::FlowUp},
}};

inline constexpr uint32_t kXeFgOwnMaxGeneratedFrames = 3u; // 2x (1), 3x (2), 4x (3) stay XeFG native
inline constexpr uint32_t kMinMultiGenFrames = 2u;         // 3x (2 generated frames) and above
inline constexpr size_t kNetRootConstantsDwords = 12u;
inline constexpr size_t kNetTimeConstantWord = 11u;
inline constexpr size_t kFlowUpRootConstantsDwords = 13u;
inline constexpr size_t kFlowUpScalePrevWord = 1u;
inline constexpr size_t kFlowUpScaleNextWord = 5u;
inline constexpr size_t kMaxTrackedRootSlots = 8u;
inline constexpr size_t kMaxTrackedRootDwords = 16u;

inline uint64_t Fnv1a64(const void* data, size_t size) noexcept
{
    uint64_t hash = 0xCBF29CE484222325ull;
    if (!data || size == 0)
        return hash;
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < size; ++i)
        hash = (hash ^ bytes[i]) * 0x100000001B3ull;
    return hash;
}

inline bool MatchesKnownShaderSize(size_t size) noexcept
{
    for (const auto& s : kKnownShaders)
    {
        if (s.size == size)
            return true;
    }
    return false;
}

inline ShaderKind ClassifyShader(const void* data, size_t size) noexcept
{
    if (!data || !MatchesKnownShaderSize(size))
        return ShaderKind::None;
    const uint64_t hash = Fnv1a64(data, size);
    for (const auto& s : kKnownShaders)
    {
        if (s.size == size && s.fnv1a64 == hash)
            return s.kind;
    }
    return ShaderKind::None;
}

// Returns the target interpolation time t in (0, 1) when flows should be scaled from t = 0.5,
// or 0.0f when XeFG's own flow networks should receive the frame time unchanged.
// When forceMultiGen is false (default), only 5x/6x (frameCount > 3) or custom interpolationTime activate.
// When forceMultiGen is true (v17r57a FlowTime 0.5 / ShareFlows), 3x+ (frameCount >= 2) also activate;
// 2x (frameCount == 1) always preserves existing behavior (0.0f unless custom interpolationTime is set).
inline float ComputeFlowTime(float interpolationTime, uint32_t frameIndex, uint32_t frameCount,
                             bool forceMultiGen = false) noexcept
{
    if (interpolationTime > 0.0f && interpolationTime < 1.0f)
        return interpolationTime;
    const uint32_t minCount = forceMultiGen ? kMinMultiGenFrames : (kXeFgOwnMaxGeneratedFrames + 1u);
    if (frameCount >= minCount && frameIndex >= 1u && frameIndex <= frameCount)
        return static_cast<float>(frameIndex) * (1.0f / static_cast<float>(frameCount + 1u));
    return 0.0f;
}

// Quantized time word that XeFG's default-model flow nets receive in root constant word 11.
inline uint32_t NetTime(float time) noexcept
{
    return static_cast<uint32_t>(std::clamp(static_cast<int>(time * 127.0f), 0, 127));
}

inline void ComputeFlowScales(float time, float& toPrevious, float& toNext) noexcept
{
    toPrevious = 2.0f * time;
    toNext = 2.0f * (1.0f - time);
}

struct RootConstantsSlot
{
    uint32_t index{};
    uint32_t count{};
    std::array<uint32_t, kMaxTrackedRootDwords> words{};
};

inline void RecordRootConstants(std::array<RootConstantsSlot, kMaxTrackedRootSlots>& slots, uint32_t& slotCount,
                                uint32_t rootParamIndex, uint32_t num32BitValues, const void* srcData,
                                uint32_t destOffset) noexcept
{
    if (!srcData || num32BitValues == 0)
        return;
    if (destOffset >= kMaxTrackedRootDwords || num32BitValues > kMaxTrackedRootDwords - destOffset)
        return;

    RootConstantsSlot* slot = nullptr;
    for (uint32_t i = 0; i < slotCount; ++i)
    {
        if (slots[i].index == rootParamIndex)
        {
            slot = &slots[i];
            break;
        }
    }
    if (!slot)
    {
        if (slotCount >= kMaxTrackedRootSlots)
            return;
        slot = &slots[slotCount++];
        slot->index = rootParamIndex;
        slot->count = 0;
        slot->words.fill(0);
    }

    if (destOffset == 0)
    {
        slot->words.fill(0);
        slot->count = num32BitValues;
    }
    else
    {
        const uint32_t end = destOffset + num32BitValues;
        if (end > slot->count)
            slot->count = end;
    }
    std::memcpy(slot->words.data() + destOffset, srcData, static_cast<size_t>(num32BitValues) * sizeof(uint32_t));
}

// Patches word 11 of a CoarseIn/RefineIn 12-dword root constant block from NetTime(time) to NetTime(0.5f).
inline bool TryPatchNetConstants(uint32_t* words, size_t count, float time, uint32_t& retimed) noexcept
{
    if (!words || count != kNetRootConstantsDwords || !(time > 0.0f && time < 1.0f))
        return false;
    if (words[kNetTimeConstantWord] != NetTime(time))
        return false;
    words[kNetTimeConstantWord] = NetTime(0.5f);
    ++retimed;
    return true;
}

// Patches words 1 and 5 of FlowUp's 13-dword root constant block with 2*t and 2*(1 - t),
// strictly when both flow networks (CoarseIn + RefineIn) were retimed to 0.5 in this Execute call.
inline bool TryPatchFlowUpConstants(uint32_t* words, size_t count, float time, uint32_t retimed) noexcept
{
    if (!words || count != kFlowUpRootConstantsDwords || retimed != 2u || !(time > 0.0f && time < 1.0f))
        return false;
    float toPrevious = 1.0f;
    float toNext = 1.0f;
    ComputeFlowScales(time, toPrevious, toNext);
    std::memcpy(&words[kFlowUpScalePrevWord], &toPrevious, sizeof(float));
    std::memcpy(&words[kFlowUpScaleNextWord], &toNext, sizeof(float));
    return true;
}

// Validates the 3-byte `mov r15d, eax` opcode at offset 40 of XeFG's residency priority check site.
inline constexpr size_t kResidencySiteOffset = 40u;
inline constexpr std::array<uint8_t, 3> kResidencyExpectedOpcode = {0x44u, 0x8Bu, 0xF8u};
inline constexpr std::array<uint8_t, 3> kResidencyNopOpcode = {0x0Fu, 0x1Fu, 0x00u};

inline bool ValidateResidencySiteOpcode(const uint8_t* site, size_t availableBytes) noexcept
{
    if (!site || availableBytes < kResidencyExpectedOpcode.size())
        return false;
    return std::memcmp(site, kResidencyExpectedOpcode.data(), kResidencyExpectedOpcode.size()) == 0;
}

// v17r58t: ShareFlows state machine for Model 18 (Dp4aModel) on DX12.
// Frame 1 of a 3x+ batch runs both flow nets at t = 0.5 and records the dispatch span from
// CoarseIn up to right before FlowUp. Frames 2..N skip that span and scale the cached flows
// in FlowUp, falling back to an exact replay ("Unshare") if any dispatch shape mismatches.
enum class ShareMode : uint8_t
{
    Off = 0,
    Record = 1,
    Skip = 2,
};

enum class ShareDispatchAction : uint8_t
{
    PassThrough = 0,
    CaptureSkip = 1,
    EndSkipFlowUp = 2,
    UnshareAndPassThrough = 3,
};

struct ShareFlowsCache
{
    uintptr_t contextKey{0};
    uint64_t shareGeneration{0};
    uint32_t frameCount{0};
    uint32_t lastFrameIndex{0};
    uint32_t span{0};
    bool valid{false};

    void Invalidate() noexcept
    {
        contextKey = 0;
        shareGeneration = 0;
        frameCount = 0;
        lastFrameIndex = 0;
        span = 0;
        valid = false;
    }

    bool MatchesBatch(uintptr_t ctx, uint64_t gen, uint32_t count) const noexcept
    {
        return valid && span > 0u && contextKey == ctx && shareGeneration == gen && frameCount == count;
    }

    void RecordFirstFrame(uintptr_t ctx, uint64_t gen, uint32_t count, uint32_t recordedSpan) noexcept
    {
        if (ctx == 0 || count < kMinMultiGenFrames || recordedSpan == 0u)
        {
            Invalidate();
            return;
        }
        contextKey = ctx;
        shareGeneration = gen;
        frameCount = count;
        lastFrameIndex = 1u;
        span = recordedSpan;
        valid = true;
    }

    bool CanSkipCurrentFrame(uintptr_t ctx, uint64_t gen, uint32_t frameIndex, uint32_t count) const noexcept
    {
        return MatchesBatch(ctx, gen, count) && frameIndex >= 2u && frameIndex <= count && frameIndex == lastFrameIndex + 1u;
    }

    void AdvanceFrame(uint32_t frameIndex) noexcept
    {
        lastFrameIndex = frameIndex;
    }
};

struct ShareDispatchState
{
    ShareMode mode{ShareMode::Off};
    uint32_t expectedSpan{0};
    uint32_t recordedSpan{0};
    uint32_t skippedCount{0};
    bool activeSpan{false};
    bool completed{false};
    bool unshared{false};
};

inline ShareDispatchAction StepShareDispatch(ShareDispatchState& state, ShaderKind kind) noexcept
{
    if (state.mode == ShareMode::Off || state.unshared || state.completed)
        return ShareDispatchAction::PassThrough;

    if (state.mode == ShareMode::Record)
    {
        if (!state.activeSpan)
        {
            if (kind == ShaderKind::CoarseIn)
            {
                state.activeSpan = true;
                state.recordedSpan = 1u;
            }
        }
        else
        {
            if (kind == ShaderKind::FlowUp)
            {
                state.activeSpan = false;
                state.completed = true;
            }
            else
            {
                ++state.recordedSpan;
            }
        }
        return ShareDispatchAction::PassThrough;
    }

    // ShareMode::Skip
    if (!state.activeSpan)
    {
        if (kind == ShaderKind::CoarseIn)
        {
            state.activeSpan = true;
            state.skippedCount = 1u;
            return ShareDispatchAction::CaptureSkip;
        }
        if (kind == ShaderKind::FlowUp)
        {
            state.unshared = true;
            return ShareDispatchAction::UnshareAndPassThrough;
        }
        return ShareDispatchAction::PassThrough;
    }

    if (kind == ShaderKind::FlowUp)
    {
        state.activeSpan = false;
        if (state.skippedCount == state.expectedSpan)
        {
            state.completed = true;
            return ShareDispatchAction::EndSkipFlowUp;
        }
        state.unshared = true;
        return ShareDispatchAction::UnshareAndPassThrough;
    }

    if (state.skippedCount >= state.expectedSpan)
    {
        state.activeSpan = false;
        state.unshared = true;
        return ShareDispatchAction::UnshareAndPassThrough;
    }

    ++state.skippedCount;
    return ShareDispatchAction::CaptureSkip;
}

enum class ShareCacheOutcome : uint8_t
{
    None = 0,
    Recorded = 1,
    Advanced = 2,
    Invalidated = 3,
    DisabledOnUnshare = 4,
};

inline void PrepareShareBatchFrame(ShareFlowsCache& cache, ShareDispatchState& state,
                                   bool shareFlowsEnabled, bool shareOff,
                                   uintptr_t ctxKey, uint64_t shareGeneration,
                                   uint32_t frameIndex, uint32_t frameCount) noexcept
{
    state = {};
    if (!shareFlowsEnabled || shareOff || ctxKey == 0 ||
        frameCount < kMinMultiGenFrames || frameIndex < 1u || frameIndex > frameCount)
        return;
    if (frameIndex == 1u)
    {
        cache.Invalidate();
        state.mode = ShareMode::Record;
    }
    else if (cache.CanSkipCurrentFrame(ctxKey, shareGeneration, frameIndex, frameCount))
    {
        state.mode = ShareMode::Skip;
        state.expectedSpan = cache.span;
    }
}

inline ShareCacheOutcome FinishShareBatchFrame(ShareFlowsCache& cache, const ShareDispatchState& state,
                                               bool execSucceeded, uint32_t retimed, bool flowScaled,
                                               uintptr_t ctxKey, uint64_t shareGeneration,
                                               uint32_t frameIndex, uint32_t frameCount,
                                               bool& shareOff) noexcept
{
    if (state.mode == ShareMode::Record)
    {
        if (execSucceeded && retimed == 2u && flowScaled && state.completed && state.recordedSpan > 0u)
        {
            cache.RecordFirstFrame(ctxKey, shareGeneration, frameCount, state.recordedSpan);
            return ShareCacheOutcome::Recorded;
        }
        cache.Invalidate();
        return ShareCacheOutcome::Invalidated;
    }
    if (state.mode == ShareMode::Skip)
    {
        if (state.unshared)
        {
            cache.Invalidate();
            shareOff = true;
            return ShareCacheOutcome::DisabledOnUnshare;
        }
        if (execSucceeded && flowScaled && state.completed)
        {
            cache.AdvanceFrame(frameIndex);
            return ShareCacheOutcome::Advanced;
        }
        cache.Invalidate();
        return ShareCacheOutcome::Invalidated;
    }
    return ShareCacheOutcome::None;
}

struct VulkanShareBatchState
{
    ShareDispatchState dispatch{};
    uint32_t frameCount{0};
    uint32_t subFrame{0};
    uint32_t recordedSpan{0};
    uint32_t retimed{0};
    float flowTime{0.0f};
    bool flowScaled{false};
    bool unshared{false};
};

inline void InitVulkanShareBatch(VulkanShareBatchState& batch, uint32_t frameCount,
                                 bool shareFlowsEnabled, bool shareOff) noexcept
{
    batch = {};
    batch.frameCount = frameCount;
    if (!shareFlowsEnabled || shareOff || frameCount < kMinMultiGenFrames)
        return;
    batch.subFrame = 1u;
    batch.flowTime = ComputeFlowTime(0.0f, 1u, frameCount, /*forceMultiGen=*/true);
    batch.dispatch.mode = ShareMode::Record;
}

inline bool AdvanceVulkanShareSubFrame(VulkanShareBatchState& batch) noexcept
{
    if (batch.dispatch.mode == ShareMode::Off || batch.unshared)
        return false;
    if (batch.dispatch.mode == ShareMode::Record)
    {
        if (batch.retimed != 2u || !batch.flowScaled || !batch.dispatch.completed || batch.dispatch.recordedSpan == 0u)
        {
            batch.dispatch.mode = ShareMode::Off;
            return false;
        }
        batch.recordedSpan = batch.dispatch.recordedSpan;
    }
    else if (batch.dispatch.mode == ShareMode::Skip)
    {
        if (!batch.flowScaled || !batch.dispatch.completed || batch.dispatch.unshared)
        {
            batch.dispatch.mode = ShareMode::Off;
            return false;
        }
    }
    if (batch.subFrame >= batch.frameCount)
    {
        batch.dispatch.mode = ShareMode::Off;
        return true;
    }
    ++batch.subFrame;
    batch.flowTime = ComputeFlowTime(0.0f, batch.subFrame, batch.frameCount, /*forceMultiGen=*/true);
    batch.retimed = 0u;
    batch.flowScaled = false;
    batch.dispatch = {};
    batch.dispatch.mode = ShareMode::Skip;
    batch.dispatch.expectedSpan = batch.recordedSpan;
    return true;
}
} // namespace FallbackFlowScale
