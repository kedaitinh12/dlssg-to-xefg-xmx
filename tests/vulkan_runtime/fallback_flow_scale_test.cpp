#include "FineFlow.h"
#include "MfgPort/FallbackFlowScalePolicy.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace
{
int gPassed = 0;
int gFailed = 0;

void Check(bool cond, const char* expr, int line)
{
    if (cond)
    {
        ++gPassed;
        return;
    }
    ++gFailed;
    std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
}

#define CHECK(x) Check((x), #x, __LINE__)

bool Near(float a, float b, float eps = 1e-6f)
{
    return std::fabs(a - b) <= eps;
}
} // namespace

int main()
{
    using namespace FallbackFlowScale;

    // 1. FNV-1a 64-bit known vector check ("foobar" = 0x85944171f73967e8)
    CHECK(Fnv1a64("foobar", 6) == 0x85944171f73967e8ull);
    CHECK(Fnv1a64(nullptr, 0) == 0xCBF29CE484222325ull);

    // 2. Shader size filter & unknown payload rejection
    CHECK(MatchesKnownShaderSize(3892));
    CHECK(MatchesKnownShaderSize(6468));
    CHECK(MatchesKnownShaderSize(7004));
    CHECK(MatchesKnownShaderSize(16432));
    CHECK(MatchesKnownShaderSize(18264));
    CHECK(!MatchesKnownShaderSize(0));
    CHECK(!MatchesKnownShaderSize(4096));
    std::vector<uint8_t> dummy(3892, 0xAA);
    CHECK(ClassifyShader(dummy.data(), dummy.size()) == ShaderKind::None);
    CHECK(ClassifyShader(nullptr, 3892) == ShaderKind::None);

    // 3. ComputeFlowTime: 2x-4x stay untouched (0.0f); 5x/6x and custom times activate
    CHECK(ComputeFlowTime(0.0f, 1, 1) == 0.0f); // 2x
    CHECK(ComputeFlowTime(0.0f, 1, 2) == 0.0f); // 3x
    CHECK(ComputeFlowTime(0.0f, 2, 2) == 0.0f); // 3x
    CHECK(ComputeFlowTime(0.0f, 1, 3) == 0.0f); // 4x
    CHECK(ComputeFlowTime(0.0f, 3, 3) == 0.0f); // 4x
    CHECK(Near(ComputeFlowTime(0.0f, 1, 4), 0.2f));  // 5x frame 1/5
    CHECK(Near(ComputeFlowTime(0.0f, 4, 4), 0.8f));  // 5x frame 4/5
    CHECK(Near(ComputeFlowTime(0.0f, 1, 5), 1.0f / 6.0f)); // 6x frame 1/6
    CHECK(Near(ComputeFlowTime(0.0f, 5, 5), 5.0f / 6.0f)); // 6x frame 5/6
    CHECK(Near(ComputeFlowTime(0.37f, 1, 1), 0.37f)); // custom DLSSG.InterpolationTime on 2x
    CHECK(ComputeFlowTime(0.0f, 0, 4) == 0.0f); // out-of-range frameIndex
    CHECK(ComputeFlowTime(0.0f, 5, 4) == 0.0f); // out-of-range frameIndex
    CHECK(ComputeFlowTime(1.0f, 1, 1) == 0.0f); // >= 1.0 ignored

    // 3b. ComputeFlowTime with forceMultiGen=true (v17r57a FlowTime 0.5 for Model 16):
    //     2x preserves exact old behavior; 3x-6x compute frameIndex / (frameCount + 1) for all valid indices.
    CHECK(ComputeFlowTime(0.0f, 1, 1, true) == 0.0f);          // 2x unchanged
    CHECK(Near(ComputeFlowTime(0.37f, 1, 1, true), 0.37f));    // 2x custom interpolationTime unchanged
    CHECK(ComputeFlowTime(1.0f, 1, 1, true) == 0.0f);          // >= 1.0 ignored on 2x
    CHECK(ComputeFlowTime(0.0f, 0, 0, true) == 0.0f);          // 0 frames
    for (uint32_t count = 1u; count <= 5u; ++count)
    {
        // Out-of-range indices always return 0.0f
        CHECK(ComputeFlowTime(0.0f, 0u, count, false) == 0.0f);
        CHECK(ComputeFlowTime(0.0f, 0u, count, true) == 0.0f);
        CHECK(ComputeFlowTime(0.0f, count + 1u, count, false) == 0.0f);
        CHECK(ComputeFlowTime(0.0f, count + 1u, count, true) == 0.0f);
        for (uint32_t idx = 1u; idx <= count; ++idx)
        {
            const float expected = static_cast<float>(idx) * (1.0f / static_cast<float>(count + 1u));
            // Default (forceMultiGen=false): 2x-4x -> 0.0f, 5x-6x -> expected
            const float gotDefault = ComputeFlowTime(0.0f, idx, count, false);
            CHECK(count <= 3u ? (gotDefault == 0.0f) : Near(gotDefault, expected));
            // forceMultiGen=true: 2x -> 0.0f (unchanged), 3x-6x -> expected
            const float gotForce = ComputeFlowTime(0.0f, idx, count, true);
            CHECK(count == 1u ? (gotForce == 0.0f) : Near(gotForce, expected));
            // Custom interpolationTime in (0,1) always takes precedence
            CHECK(Near(ComputeFlowTime(0.42f, idx, count, true), 0.42f));
        }
    }
    // Verify 3x/4x NetTime & FlowUp patching including 4x middle frame (t = 0.5 -> scale 1.0/1.0)
    for (const float t : {1.0f / 3.0f, 2.0f / 3.0f, 0.25f, 0.5f, 0.75f})
    {
        uint32_t r = 0u;
        uint32_t wCoarse[12]{}; wCoarse[11] = NetTime(t);
        uint32_t wRefine[12]{}; wRefine[11] = NetTime(t);
        CHECK(TryPatchNetConstants(wCoarse, 12u, t, r));
        CHECK(TryPatchNetConstants(wRefine, 12u, t, r));
        CHECK(r == 2u);
        CHECK(wCoarse[11] == NetTime(0.5f) && wRefine[11] == NetTime(0.5f));
        uint32_t wFlow[13]{};
        CHECK(TryPatchFlowUpConstants(wFlow, 13u, t, r));
        float sp = 0.0f, sn = 0.0f;
        std::memcpy(&sp, &wFlow[1], sizeof(float));
        std::memcpy(&sn, &wFlow[5], sizeof(float));
        CHECK(Near(sp, 2.0f * t) && Near(sn, 2.0f * (1.0f - t)));
    }

    // 4. NetTime quantization & flow scales
    CHECK(NetTime(0.5f) == 63u);
    CHECK(NetTime(0.0f) == 0u);
    CHECK(NetTime(1.0f) == 127u);
    CHECK(NetTime(0.2f) == 25u);
    {
        float prev = 0.0f, next = 0.0f;
        ComputeFlowScales(0.2f, prev, next);
        CHECK(Near(prev, 0.4f));
        CHECK(Near(next, 1.6f));
    }

    // 5. Root constant tracking + Retime patching (CoarseIn + RefineIn -> FlowUp)
    std::array<RootConstantsSlot, kMaxTrackedRootSlots> slots{};
    uint32_t slotCount = 0;
    uint32_t netWords[12]{};
    netWords[11] = NetTime(0.2f);
    RecordRootConstants(slots, slotCount, 0u, 12u, netWords, 0u);
    CHECK(slotCount == 1u);
    CHECK(slots[0].count == 12u);

    uint32_t retimed = 0;
    CHECK(TryPatchNetConstants(slots[0].words.data(), slots[0].count, 0.2f, retimed));
    CHECK(retimed == 1u);
    CHECK(slots[0].words[11] == NetTime(0.5f));
    // Re-running on already-patched block must not double-increment retimed
    CHECK(!TryPatchNetConstants(slots[0].words.data(), slots[0].count, 0.2f, retimed));
    CHECK(retimed == 1u);

    // Patch second flow net (RefineIn)
    uint32_t refineWords[12]{};
    refineWords[11] = NetTime(0.2f);
    RecordRootConstants(slots, slotCount, 0u, 12u, refineWords, 0u);
    CHECK(slotCount == 1u); // updates existing root param 0
    CHECK(TryPatchNetConstants(slots[0].words.data(), slots[0].count, 0.2f, retimed));
    CHECK(retimed == 2u);

    // FlowUp with retimed != 2 must refuse
    uint32_t flowWords[13]{};
    flowWords[1] = 100u; // XeFG denormal size
    flowWords[5] = 200u;
    CHECK(!TryPatchFlowUpConstants(flowWords, 13u, 0.2f, 1u));
    CHECK(flowWords[1] == 100u && flowWords[5] == 200u);

    // FlowUp with retimed == 2 patches words 1 and 5 to 2*t and 2*(1-t)
    RecordRootConstants(slots, slotCount, 2u, 13u, flowWords, 0u);
    CHECK(slotCount == 2u);
    CHECK(TryPatchFlowUpConstants(slots[1].words.data(), slots[1].count, 0.2f, retimed));
    float patchedPrev = 0.0f, patchedNext = 0.0f;
    std::memcpy(&patchedPrev, &slots[1].words[1], sizeof(float));
    std::memcpy(&patchedNext, &slots[1].words[5], sizeof(float));
    CHECK(Near(patchedPrev, 0.4f));
    CHECK(Near(patchedNext, 1.6f));

    // Overwriting a 13-dword slot at destOffset=0 with a 12-dword block must reset count to 12
    RecordRootConstants(slots, slotCount, 2u, 12u, netWords, 0u);
    CHECK(slots[1].count == 12u);

    // Out-of-bounds offset/count ignored safely
    RecordRootConstants(slots, slotCount, 3u, 20u, flowWords, 0u);
    CHECK(slotCount == 2u);
    RecordRootConstants(slots, slotCount, 3u, 4u, flowWords, 14u);
    CHECK(slotCount == 2u);

    // 6. Residency site opcode validation
    const uint8_t goodOp[3] = {0x44u, 0x8Bu, 0xF8u};
    const uint8_t badOp[3] = {0x90u, 0x90u, 0x90u};
    CHECK(ValidateResidencySiteOpcode(goodOp, 3));
    CHECK(!ValidateResidencySiteOpcode(goodOp, 2));
    CHECK(!ValidateResidencySiteOpcode(badOp, 3));
    CHECK(!ValidateResidencySiteOpcode(nullptr, 3));

    // 7. ShareFlowsCache lifecycle & invalidation
    {
        ShareFlowsCache cache{};
        const uintptr_t ctx1 = 0x1000u;
        const uintptr_t ctx2 = 0x2000u;
        CHECK(!cache.CanSkipCurrentFrame(ctx1, 1u, 2u, 2u));

        // 2x (frameCount < 2) must not cache
        cache.RecordFirstFrame(ctx1, 1u, 1u, 12u);
        CHECK(!cache.valid);

        // Zero span or null ctx must not cache
        cache.RecordFirstFrame(0u, 1u, 2u, 12u);
        CHECK(!cache.valid);
        cache.RecordFirstFrame(ctx1, 1u, 2u, 0u);
        CHECK(!cache.valid);

        // Valid 4x (frameCount == 3) batch: frame 1 records, frames 2 & 3 skip sequentially
        cache.RecordFirstFrame(ctx1, 7u, 3u, 14u);
        CHECK(cache.valid && cache.span == 14u);
        CHECK(!cache.CanSkipCurrentFrame(ctx1, 7u, 1u, 3u)); // frame 1 never skips
        CHECK(!cache.CanSkipCurrentFrame(ctx1, 7u, 3u, 3u)); // out-of-order jump 1 -> 3 rejected
        CHECK(!cache.CanSkipCurrentFrame(ctx2, 7u, 2u, 3u)); // wrong context
        CHECK(!cache.CanSkipCurrentFrame(ctx1, 8u, 2u, 3u)); // wrong generation (reset/resize)
        CHECK(!cache.CanSkipCurrentFrame(ctx1, 7u, 2u, 2u)); // wrong frameCount
        CHECK(cache.CanSkipCurrentFrame(ctx1, 7u, 2u, 3u));
        cache.AdvanceFrame(2u);
        CHECK(cache.CanSkipCurrentFrame(ctx1, 7u, 3u, 3u));
        cache.AdvanceFrame(3u);
        CHECK(!cache.CanSkipCurrentFrame(ctx1, 7u, 4u, 3u));

        cache.Invalidate();
        CHECK(!cache.valid);
        CHECK(!cache.CanSkipCurrentFrame(ctx1, 7u, 2u, 3u));
    }

    // 8. StepShareDispatch: Record, Skip, and Unshare fallbacks
    {
        // Record mode: pre-flow -> CoarseIn -> 3 intermediates -> RefineIn -> 2 intermediates -> FlowUp -> post-flow
        ShareDispatchState rec{};
        rec.mode = ShareMode::Record;
        CHECK(StepShareDispatch(rec, ShaderKind::None) == ShareDispatchAction::PassThrough);
        CHECK(!rec.activeSpan && rec.recordedSpan == 0u);
        CHECK(StepShareDispatch(rec, ShaderKind::CoarseIn) == ShareDispatchAction::PassThrough);
        CHECK(rec.activeSpan && rec.recordedSpan == 1u);
        for (int i = 0; i < 3; ++i)
            CHECK(StepShareDispatch(rec, ShaderKind::None) == ShareDispatchAction::PassThrough);
        CHECK(StepShareDispatch(rec, ShaderKind::RefineIn) == ShareDispatchAction::PassThrough);
        for (int i = 0; i < 2; ++i)
            CHECK(StepShareDispatch(rec, ShaderKind::None) == ShareDispatchAction::PassThrough);
        CHECK(rec.recordedSpan == 7u);
        CHECK(StepShareDispatch(rec, ShaderKind::FlowUp) == ShareDispatchAction::PassThrough);
        CHECK(!rec.activeSpan && rec.completed && rec.recordedSpan == 7u);
        CHECK(StepShareDispatch(rec, ShaderKind::None) == ShareDispatchAction::PassThrough);

        // Skip mode (exact match for span == 7)
        ShareDispatchState skip{};
        skip.mode = ShareMode::Skip;
        skip.expectedSpan = 7u;
        CHECK(StepShareDispatch(skip, ShaderKind::None) == ShareDispatchAction::PassThrough); // pre-flow
        CHECK(StepShareDispatch(skip, ShaderKind::CoarseIn) == ShareDispatchAction::CaptureSkip);
        for (int i = 0; i < 6; ++i)
            CHECK(StepShareDispatch(skip, i == 3 ? ShaderKind::RefineIn : ShaderKind::None) == ShareDispatchAction::CaptureSkip);
        CHECK(skip.skippedCount == 7u);
        CHECK(StepShareDispatch(skip, ShaderKind::FlowUp) == ShareDispatchAction::EndSkipFlowUp);
        CHECK(skip.completed && !skip.unshared);
        CHECK(StepShareDispatch(skip, ShaderKind::None) == ShareDispatchAction::PassThrough); // post-flow

        // Skip mode: early FlowUp (span mismatch 5 != 7) -> UnshareAndPassThrough
        ShareDispatchState early{};
        early.mode = ShareMode::Skip;
        early.expectedSpan = 7u;
        CHECK(StepShareDispatch(early, ShaderKind::CoarseIn) == ShareDispatchAction::CaptureSkip);
        for (int i = 0; i < 4; ++i)
            CHECK(StepShareDispatch(early, ShaderKind::None) == ShareDispatchAction::CaptureSkip);
        CHECK(StepShareDispatch(early, ShaderKind::FlowUp) == ShareDispatchAction::UnshareAndPassThrough);
        CHECK(early.unshared && !early.completed);

        // Skip mode: exceeded expectedSpan without FlowUp -> UnshareAndPassThrough
        ShareDispatchState over{};
        over.mode = ShareMode::Skip;
        over.expectedSpan = 3u;
        CHECK(StepShareDispatch(over, ShaderKind::CoarseIn) == ShareDispatchAction::CaptureSkip);
        CHECK(StepShareDispatch(over, ShaderKind::None) == ShareDispatchAction::CaptureSkip);
        CHECK(StepShareDispatch(over, ShaderKind::RefineIn) == ShareDispatchAction::CaptureSkip);
        CHECK(StepShareDispatch(over, ShaderKind::None) == ShareDispatchAction::UnshareAndPassThrough);
        CHECK(over.unshared && !over.completed);

        // Skip mode: FlowUp before CoarseIn -> UnshareAndPassThrough
        ShareDispatchState noCoarse{};
        noCoarse.mode = ShareMode::Skip;
        noCoarse.expectedSpan = 3u;
        CHECK(StepShareDispatch(noCoarse, ShaderKind::FlowUp) == ShareDispatchAction::UnshareAndPassThrough);
        CHECK(noCoarse.unshared);
    }

    // v17r58v: Shared PrepareShareBatchFrame / FinishShareBatchFrame + VulkanShareBatchState
    {
        ShareFlowsCache cache{};
        ShareDispatchState st{};
        bool shareOff = false;

        // Frame 1 failure invalidates cache
        PrepareShareBatchFrame(cache, st, true, shareOff, 0x100u, 1u, 1u, 3u);
        CHECK(st.mode == ShareMode::Record);
        st.recordedSpan = 5u;
        st.completed = true;
        CHECK(FinishShareBatchFrame(cache, st, /*execSucceeded=*/false, 2u, true, 0x100u, 1u, 1u, 3u, shareOff) == ShareCacheOutcome::Invalidated);
        CHECK(!cache.valid && !shareOff);

        // Normal frame 1 -> Record, frame 2 -> Skip -> Advanced
        PrepareShareBatchFrame(cache, st, true, shareOff, 0x100u, 1u, 1u, 3u);
        CHECK(st.mode == ShareMode::Record);
        st.recordedSpan = 6u;
        st.completed = true;
        CHECK(FinishShareBatchFrame(cache, st, true, 2u, true, 0x100u, 1u, 1u, 3u, shareOff) == ShareCacheOutcome::Recorded);
        CHECK(cache.valid && cache.span == 6u);

        // Generation change -> no skip
        PrepareShareBatchFrame(cache, st, true, shareOff, 0x100u, 2u, 2u, 3u);
        CHECK(st.mode == ShareMode::Off);

        // frameIndex jump (3 when lastFrameIndex == 1) -> no skip
        PrepareShareBatchFrame(cache, st, true, shareOff, 0x100u, 1u, 3u, 3u);
        CHECK(st.mode == ShareMode::Off);

        // Normal frame 2 skip
        PrepareShareBatchFrame(cache, st, true, shareOff, 0x100u, 1u, 2u, 3u);
        CHECK(st.mode == ShareMode::Skip && st.expectedSpan == 6u);
        st.completed = true;
        CHECK(FinishShareBatchFrame(cache, st, true, 2u, true, 0x100u, 1u, 2u, 3u, shareOff) == ShareCacheOutcome::Advanced);
        CHECK(cache.lastFrameIndex == 2u && !shareOff);

        // Span mismatch on frame 3 -> DisabledOnUnshare sets shareOff = true
        PrepareShareBatchFrame(cache, st, true, shareOff, 0x100u, 1u, 3u, 3u);
        CHECK(st.mode == ShareMode::Skip);
        st.unshared = true;
        CHECK(FinishShareBatchFrame(cache, st, true, 0u, false, 0x100u, 1u, 3u, 3u, shareOff) == ShareCacheOutcome::DisabledOnUnshare);
        CHECK(shareOff && !cache.valid);

        // Once shareOff is set, even frame 1 stays Off
        PrepareShareBatchFrame(cache, st, true, shareOff, 0x100u, 1u, 1u, 3u);
        CHECK(st.mode == ShareMode::Off);

        // Vulkan single-Execute multi-subframe batch (4x: frameCount == 3)
        VulkanShareBatchState vkBatch{};
        InitVulkanShareBatch(vkBatch, 1u, true, false);
        CHECK(vkBatch.dispatch.mode == ShareMode::Off);
        InitVulkanShareBatch(vkBatch, 3u, true, true);
        CHECK(vkBatch.dispatch.mode == ShareMode::Off);

        InitVulkanShareBatch(vkBatch, 3u, true, false);
        CHECK(vkBatch.dispatch.mode == ShareMode::Record && vkBatch.subFrame == 1u);
        CHECK(vkBatch.flowTime > 0.24f && vkBatch.flowTime < 0.26f);
        vkBatch.retimed = 2u;
        vkBatch.flowScaled = true;
        vkBatch.dispatch.completed = true;
        vkBatch.dispatch.recordedSpan = 8u;
        CHECK(AdvanceVulkanShareSubFrame(vkBatch));
        CHECK(vkBatch.dispatch.mode == ShareMode::Skip && vkBatch.subFrame == 2u && vkBatch.dispatch.expectedSpan == 8u);
        CHECK(vkBatch.flowTime > 0.49f && vkBatch.flowTime < 0.51f);
        vkBatch.flowScaled = true;
        vkBatch.dispatch.completed = true;
        CHECK(AdvanceVulkanShareSubFrame(vkBatch));
        CHECK(vkBatch.dispatch.mode == ShareMode::Skip && vkBatch.subFrame == 3u && vkBatch.dispatch.expectedSpan == 8u);
        CHECK(vkBatch.flowTime > 0.74f && vkBatch.flowTime < 0.76f);
        vkBatch.flowScaled = true;
        vkBatch.dispatch.completed = true;
        CHECK(AdvanceVulkanShareSubFrame(vkBatch));
        CHECK(vkBatch.dispatch.mode == ShareMode::Off);
    }

    // Finer optical flow: a pair of the game's frames keeps what its first generated frame got
    {
        FineFlow::OfPair pair;
        CHECK(pair.For(1u, true, 18) == 0u);
        CHECK(pair.For(0u, true, 18) == 1u && pair.For(1u, false, 18) == 1u && pair.For(2u, false, 18) == 1u);
        CHECK(pair.For(0u, false, 18) == 0u && pair.For(1u, true, 18) == 0u);
        CHECK(FineFlow::gPairs.load() == 1u);
        FineFlow::gSuspended = true;
        CHECK(pair.For(0u, true, 18) == 0u && FineFlow::gPairs.load() == 1u);
        FineFlow::gSuspended = false;
        CHECK(pair.For(1u, true, 18) == 0u && pair.For(0u, true, 18) == 1u);
        CHECK(pair.For(0u, true, 16) == 0u && FineFlow::gModel.load() == 16 && FineFlow::gPairs.load() == 2u);
    }

    std::printf("fallback_flow_scale_test: %d passed, %d failed\n", gPassed, gFailed);
    return gFailed == 0 ? 0 : 1;
}
