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
} // namespace FallbackFlowScale
