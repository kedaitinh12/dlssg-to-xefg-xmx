#pragma once
// Ported from upstream dlssg-to-xefg (src/D3D12OnVk.cpp:1248, GPL-3.0-or-later).
// Fuses single-use packed 4x8-bit OpSDot/OpUDot + same-type OpIAdd pairs into
// OpSDotAccSat/OpUDotAccSat so AMD's shader compiler keeps an accumulating v_dot4
// per step instead of reassociating long add chains and spilling VGPRs.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace xvk {

struct DotFuseDecision
{
    bool on = false;
    const char* reason = "not_amd";
};

inline DotFuseDecision ResolveDotFuse(uint32_t vendorId, bool accSatSignedAccel, const wchar_t* env) noexcept
{
    if (env && env[0] == L'0' && env[1] == L'\0')
        return { false, "env_off" };
    if (vendorId != 0x1002u)
        return { false, "not_amd" };
    if (!accSatSignedAccel)
        return { false, "not_accelerated" };
    return { true, "amd_accelerated" };
}

inline size_t FuseDotAccumulate(std::vector<uint32_t>& spirv) noexcept
{
    try {
        constexpr uint32_t OpName = 5, OpMemberName = 6, OpTypeInt = 21, OpDecorate = 71, OpMemberDecorate = 72,
            OpIAdd = 128, OpSDot = 4450, OpUDot = 4451, OpSDotAccSat = 4453, OpUDotAccSat = 4454;
        constexpr size_t Header = 5;

        if (spirv.size() <= Header)
            return 0;

        // Uses of every id, counted conservatively: any word after an instruction's opcode that equals it. And the
        // integer type of every id that has one: its instruction's first operand is an integer type.
        const uint32_t bound = spirv[3];
        if (bound == 0)
            return 0;

        std::vector<uint32_t> uses(bound), types(bound);
        std::vector<bool> intTypes(bound);
        std::vector<size_t> dots(bound, 0); // where each OpSDot/OpUDot result is defined
        for (size_t i = Header; i < spirv.size();) {
            const uint32_t op = spirv[i] & 0xFFFFu;
            const uint32_t words = spirv[i] >> 16;
            if (words == 0 || i + words > spirv.size())
                return 0;

            for (uint32_t w = 1; w < words; w++) {
                if (spirv[i + w] < bound)
                    uses[spirv[i + w]]++;
            }

            if (op == OpTypeInt && words >= 2 && spirv[i + 1] < bound)
                intTypes[spirv[i + 1]] = true;
            else if (words >= 3 && spirv[i + 1] < bound && intTypes[spirv[i + 1]] && spirv[i + 2] < bound &&
                     op != OpName && op != OpMemberName && op != OpDecorate && op != OpMemberDecorate)
                types[spirv[i + 2]] = spirv[i + 1];

            // result type, result, vector 1, vector 2, packed vector format
            if ((op == OpSDot || op == OpUDot) && words == 6 && spirv[i + 2] < bound) {
                dots[spirv[i + 2]] = i;
                uses[spirv[i + 2]]--;
            }

            i += words;
        }

        // An add of a dot product that only it uses, all of one type, becomes an accumulating dot product.
        std::vector<std::pair<size_t, uint32_t>> fusion(spirv.size()); // per add: the dot's index and the accumulator
        std::vector<bool> fused(spirv.size());
        size_t fusedCount = 0;
        for (size_t i = Header; i < spirv.size();) {
            const uint32_t words = spirv[i] >> 16;
            if (words == 0 || i + words > spirv.size())
                return 0;

            // result type, result, operand 1, operand 2
            if (spirv[i] == ((5u << 16) | OpIAdd)) {
                for (int k = 0; k < 2; k++) {
                    const uint32_t dot = spirv[i + 3 + k];
                    const uint32_t acc = spirv[i + 4 - k];
                    const size_t d = dot < bound ? dots[dot] : 0;
                    if (d && uses[dot] == 1 && spirv[d + 1] == spirv[i + 1] && acc < bound && types[acc] == spirv[i + 1]) {
                        fusion[i] = { d, acc };
                        fused[d] = true;
                        ++fusedCount;
                        break;
                    }
                }
            }

            i += words;
        }

        if (fusedCount == 0)
            return 0;

        std::vector<uint32_t> out(spirv.begin(), spirv.begin() + Header);
        out.reserve(spirv.size() - 4u * fusedCount);
        for (size_t i = Header; i < spirv.size();) {
            const uint32_t words = spirv[i] >> 16;
            if (words == 0 || i + words > spirv.size())
                return 0;

            if (fused[i]) {
                i += words;
                continue;
            }

            if (auto [d, acc] = fusion[i]; d) {
                const uint32_t accSat = (spirv[d] & 0xFFFFu) == OpSDot ? OpSDotAccSat : OpUDotAccSat;
                out.insert(out.end(), { (7u << 16) | accSat, spirv[i + 1], spirv[i + 2], spirv[d + 3], spirv[d + 4], acc,
                                        spirv[d + 5] });
                i += words;
                continue;
            }

            out.insert(out.end(), spirv.begin() + static_cast<std::ptrdiff_t>(i),
                       spirv.begin() + static_cast<std::ptrdiff_t>(i + words));
            i += words;
        }

        // Post-check: each fused pair removes a 6-word dot and expands a 5-word OpIAdd to 7 words (-4 words),
        // and the ID bound must remain unchanged. On mismatch, keep the original SPIR-V intact.
        if (out.size() != spirv.size() - 4u * fusedCount || out[3] != bound)
            return 0;

        spirv = std::move(out);
        return fusedCount;
    } catch (...) {
        return 0;
    }
}

} // namespace xvk
