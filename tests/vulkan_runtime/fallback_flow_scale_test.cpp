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

    std::printf("fallback_flow_scale_test: %d passed, %d failed\n", gPassed, gFailed);
    return gFailed == 0 ? 0 : 1;
}
