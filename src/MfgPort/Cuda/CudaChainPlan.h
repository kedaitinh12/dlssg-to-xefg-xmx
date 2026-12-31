// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// The host's side of xefg_cuda_chain.cu, without an OS or a GPU: which kernel a step of the U-Net runs on which card,
// where its tensors and weights lie in the chain's two buffers, and the launches that make the picture. The layout and
// the launch arguments are those of src/shaders/PortCudaLayout.h of dlssg-to-xefg by FakeMichau (GPL-3.0, commit
// ba2f839c). tests/cuda_chain runs these launches on the kernels themselves, compiled for the CPU.
#include "../DeepReusePolicy.h"
#include "../NetworkPortPolicy.h"
#include "../Wmma/MfgUNetChainPolicy.h"
#include "xefg_cuda_params.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <string_view>

namespace xefg_cuda_chain
{
using xefg_unet_chain::kUNetDefs;
using xefg_unet_chain::kUNetSteps;
using xefg_unet_chain::UNetKind;

// ---- Kernels -----------------------------------------------------------------------------------------------------
enum class Family : uint8_t { Blackwell, Ampere, Turing };
// By what the kernels the driver picked are built for, which the self-test says: Ada's (89) take Ampere's picks
constexpr Family FamilyOf(uint32_t sm) { return sm < 80 ? Family::Turing : sm < 100 ? Family::Ampere : Family::Blackwell; }

struct Variant
{
    Family family;
    const char* kernel;
    uint16_t cin, cout;
    uint8_t pool, nd, xt;
};
inline constexpr Variant kVariants[] = {
#define VARIANT(name, CIN, COUT, POOL, ND, XT) {Family::XEFG_CHAIN_FAMILY, #name, CIN, COUT, POOL, ND, XT},
#define XEFG_CHAIN_FAMILY Blackwell
#define XEFG_CHAIN_BLACKWELL
#include "xefg_cuda_chain_variants.inc"
#undef XEFG_CHAIN_BLACKWELL
#undef XEFG_CHAIN_FAMILY
#define XEFG_CHAIN_FAMILY Ampere
#define XEFG_CHAIN_AMPERE
#include "xefg_cuda_chain_variants.inc"
#undef XEFG_CHAIN_AMPERE
#undef XEFG_CHAIN_FAMILY
#define XEFG_CHAIN_FAMILY Turing
#define XEFG_CHAIN_TURING
#include "xefg_cuda_chain_variants.inc"
#undef XEFG_CHAIN_TURING
#undef XEFG_CHAIN_FAMILY
#undef VARIANT
};
// Its place in kVariants, -1: none
constexpr int Find(Family family, std::string_view kernel)
{
    for (int i = 0; i < int(std::size(kVariants)); ++i)
        if (kVariants[i].family == family && kernel == kVariants[i].kernel) return i;
    return -1;
}

struct Pick
{
    Family family;
    uint8_t step, sizeClass;
    uint8_t warps;             // of a block
    uint8_t units;             // a warp makes one after another
    int variant;               // in kVariants
};
inline constexpr Pick kPicks[] = {
#define PICK(family, step, sizeClass, kernel, warps, units) \
    {Family::family, step, sizeClass, warps, units, Find(Family::family, #kernel)},
#include "xefg_cuda_chain_picks.inc"
#undef PICK
};
constexpr Pick PickOf(Family family, uint32_t step, int sizeClass)
{
    for (const Pick& p : kPicks)
        if (p.family == family && p.step == step && p.sizeClass == sizeClass) return p;
    return {family, 0, 0, 0, 0, -1};
}
constexpr bool PicksFit()
{
    for (int family = 0; family < 3; ++family)
        for (uint32_t step = 0; step < kUNetSteps; ++step)
            for (int sizeClass = 0; sizeClass < 3; ++sizeClass)
            {
                const Pick p = PickOf(Family(family), step, sizeClass);
                if (p.variant < 0 || !p.warps || !p.units) return false;
                const Variant& v = kVariants[p.variant];
                const auto& d = kUNetDefs[step];
                if (v.cin != d.cin || v.cout != d.cout || bool(v.pool) != (d.kind == UNetKind::Pool)) return false;
            }
    return true;
}
static_assert(PicksFit(), "every step of every family and size has a pick, whose kernel is built and has the step's shape");

// ---- Layout ------------------------------------------------------------------------------------------------------
// Where channel ch of a C-channel tensor a conv or an up kernel wrote is stored within its pixel: a lane of the conv
// kernels holds channels g, g + 8, 16 + g, 24 + g of a 32-channel block (g, g + 8 of a 16-channel tensor), which it
// stores as one dword (word)
constexpr uint32_t StoragePos(uint32_t channels, uint32_t ch)
{
    if (channels == 16) return 2 * (ch % 8) + ch / 8;
    const uint32_t c = ch % 32;
    return ch - c + 4 * (c % 8) + c / 8;
}

// The kernels of a card: m8n8k16 below compute capability 8.0, m16n8k32 from there. kb: bytes of K a step, oct: output
// channels of an A tile, ocb: of a block, tpb: tiles of a block, spr: K steps of a kernel row
struct Geometry
{
    uint32_t kb, oct, ocb, tpb, spr, ks, fragBytes, stepBytes;
};
constexpr Geometry GeometryOf(uint32_t cin, uint32_t cout, uint32_t sm)
{
    Geometry g{};
    g.kb = sm >= 80 ? 32 : 16;
    g.oct = sm >= 80 ? 16 : 8;
    g.fragBytes = sm >= 80 ? 16 : 4;
    g.ocb = cout == 16 ? 16 : 32;
    g.tpb = g.ocb / g.oct;
    g.spr = (3 * cin + g.kb - 1) / g.kb;
    g.ks = 3 * g.spr;
    g.stepBytes = g.tpb * 32 * g.fragBytes;
    return g;
}
constexpr uint64_t Aligned(uint64_t bytes) { return (bytes + 255) & ~uint64_t(255); }

// A tensor: rows x padded pixels of channels bytes in the chain's buffer, the image at (1, 1), zeros around it
struct Tensor
{
    uint64_t offset = 0;
    uint32_t w = 0, h = 0, channels = 0;
    uint32_t padded = 0, rows = 0;
};
// A conv unit reads its columns past the image's last row too: up to 8 tiles of 8 pixels and a halo of 128 channels
inline constexpr uint64_t kTail = 131072;

// The twelve steps' weights and (scale, bias) pairs in the chain's weight buffer
struct Weights
{
    uint64_t weights[kUNetSteps]{}, params[kUNetSteps]{};
    uint64_t bytes = 0;
};
constexpr Weights WeightsOf(uint32_t sm)
{
    Weights w{};
    for (uint32_t i = 0; i < kUNetSteps; ++i)
    {
        const Geometry g = GeometryOf(kUNetDefs[i].cin, kUNetDefs[i].cout, sm);
        w.weights[i] = w.bytes;
        // One more step, which the kernels may point at
        w.bytes = Aligned(w.bytes + (uint64_t(kUNetDefs[i].cout / g.ocb) * g.ks + 1) * g.stepBytes);
        w.params[i] = w.bytes;
        w.bytes = Aligned(w.bytes + kUNetDefs[i].cout * 8ull);
    }
    return w;
}

struct Plan
{
    uint32_t w = 0, h = 0;             // the U-Net's input
    uint32_t lastW = 0, lastH = 0;     // its picture
    uint32_t storeW = 0, storeH = 0;   // the positions XeFG's last Dispatch covers, which are written, too
    int sizeClass = 0;
    Tensor copy;                       // of the input texture, with a halo of what is around the image there
    Tensor out[kUNetSteps], up[kUNetSteps];
    uint64_t bytes = 0;
    // PartPlanOf's: what it is a part of, 0 in a plan of the whole size
    uint32_t wholeW = 0, wholeH = 0;
    uint32_t pictureW = 0, pictureH = 0;
    Tensor skip;                       // the smaller input again, for the last up step
};
// From a validated chain's sizes (ValidateUNetChainDetailed) and its last Dispatch's footprint
inline Plan PlanOf(uint32_t w, uint32_t h, const uint32_t (&outW)[kUNetSteps], const uint32_t (&outH)[kUNetSteps],
    uint32_t storeW, uint32_t storeH) noexcept
{
    Plan p;
    p.w = w; p.h = h;
    p.lastW = outW[kUNetSteps - 1]; p.lastH = outH[kUNetSteps - 1];
    p.storeW = storeW > p.lastW ? storeW : p.lastW;
    p.storeH = storeH > p.lastH ? storeH : p.lastH;
    p.sizeClass = xefg_unet_chain::UNetSizeClass(w, h);
    const auto tensor = [&p](uint32_t width, uint32_t height, uint32_t channels, uint32_t roomW, uint32_t roomH)
    {
        Tensor t{p.bytes, width, height, channels, (roomW + 15) / 16 * 16 + 18, roomH + 4};
        p.bytes = Aligned(p.bytes + uint64_t(t.padded) * t.rows * channels + kTail);
        return t;
    };
    p.copy = tensor(w, h, 16, w, h);
    for (uint32_t i = 0; i < kUNetSteps; ++i)
    {
        const bool last = i + 1 == kUNetSteps;
        const uint32_t roomW = last ? p.storeW : outW[i], roomH = last ? p.storeH : outH[i];
        if (kUNetDefs[i].kind == UNetKind::Up) p.up[i] = tensor(outW[i], outH[i], kUNetDefs[i].cin, roomW, roomH);
        p.out[i] = tensor(roomW, roomH, kUNetDefs[i].cout, roomW, roomH);
    }
    return p;
}

// The same U-Net on a picture of 3/4 or 1/2 of the size (xefg_network_port::ScaledUNetSize). False: it has no such size
inline bool PartPlanOf(const Plan& whole, int32_t scale, Plan& part) noexcept
{
    const uint32_t w = xefg_network_port::ScaledUNetSize(whole.w, scale), h = xefg_network_port::ScaledUNetSize(whole.h, scale);
    uint32_t outW[kUNetSteps], outH[kUNetSteps];
    if (!xefg_unet_chain::ComputeUNetDims(w, h, xefg_network_port::ScaledUNetPicture(whole.lastW, whole.w, w),
            xefg_network_port::ScaledUNetPicture(whole.lastH, whole.h, h), outW, outH))
        return false;
    part = PlanOf(w, h, outW, outH, 0, 0);
    part.wholeW = whole.w; part.wholeH = whole.h;
    part.pictureW = whole.lastW; part.pictureH = whole.lastH;
    part.skip = part.copy;
    part.skip.offset = part.bytes;
    part.bytes = Aligned(part.bytes + uint64_t(part.skip.padded) * part.skip.rows * 16 + kTail);
    return true;
}

// ---- Launches ----------------------------------------------------------------------------------------------------
struct Launch
{
    const char* kernel = nullptr;
    uint32_t warps = 0;                // of a block: the kernel is made with 32 times as many threads
    uint32_t gridX = 0, gridY = 1;
    uint32_t count = 0;                // of args
    uint64_t args[8]{};
};
constexpr uint64_t Pair(uint32_t low, uint32_t high) { return uint64_t(low) | uint64_t(high) << 32; }
// A grid whose threads make a thing each
constexpr uint32_t Grid(uint32_t things, uint32_t warps) { return (things + warps * 32 - 1) / (warps * 32); }

// ---- The first layer of the two flow nets ----
// The kernels a layer at a time leave these two to XeFG's own programs. SHA-256 of the DXIL XeFG creates them from, two
// builds of each; 28 and 4 slices of 8 and 16 channels, a slice a group of the Dispatch's z.
struct FirstLayer
{
    const char* sha256;
    const char* kernel;
    uint8_t net;                       // 0 coarse, 1 refinement
    uint32_t groupsZ, gridZ;
};
inline constexpr uint32_t kFlowNets = 2, kFirstWarps = 4;
inline constexpr FirstLayer kFirstLayers[] = {
    {"2f338a641e65601e8a1b528ee001ba455db64f7e370972bcb8051657c2565e4c", "chain_down112", 0, 28, 7},
    {"397171dd727f55ab174c574f4c3a87f197c6910ca2087cef66ae7f2e5e698c73", "chain_down112", 0, 28, 7},
    {"338f19578972fb48fdba84ef5f4759f8033cee115827d1a3bb71caae84492259", "chain_down32", 1, 4, 2},
    {"66904dae2011c224a06a90f7b3b643769b27de1fb4beaa145e9c72921b87a47d", "chain_down32", 1, 4, 2},
};
inline constexpr uint32_t kFirstConstants = (1u << 2) | (1u << 3) | (1u << 4) | (1u << 5) | (1u << 6) | (1u << 7) | (1u << 9) | (1u << 10);
struct FirstLaunch
{
    XefgCudaParams params{};           // the handles are for the caller to fill in
    uint32_t gridX = 0, gridY = 0;
    // Same picture size: the constants that aren't are the quantization's, which the check says nothing about
    bool SameSize(const FirstLaunch& o) const
    {
        return params.limitW == o.params.limitW && params.limitH == o.params.limitH &&
            std::equal(params.constants + 2, params.constants + 8, o.params.constants + 2);
    }
};
inline FirstLaunch FirstLaunchOf(uint32_t groupsX, uint32_t groupsY, const uint32_t (&constants)[12])
{
    FirstLaunch l;
    l.params.limitW = groupsX * 8;     // a group makes 8 x 8 positions, the kernel's 16 x 8
    l.params.limitH = groupsY * 8;
    std::copy(std::begin(constants), std::end(constants), l.params.constants);
    l.gridX = (l.params.limitW + 15) / 16;
    l.gridY = groupsY;
    return l;
}
// What its check counts when every texel was compared
inline uint32_t FirstTexels(const FirstLayer& layer, const FirstLaunch& l)
{
    return std::min(l.params.limitW, l.params.constants[4]) * std::min(l.params.limitH, l.params.constants[5]) * layer.groupsZ;
}

inline constexpr const char* kUp = "chain_up";
inline constexpr const char* kUpTexture = "chain_up_texture";
inline constexpr const char* kIn = "chain_in";
inline constexpr const char* kOut = "chain_out";
inline constexpr const char* kInPart = "chain_in_part";
inline constexpr const char* kOutPart = "chain_out_part";
inline constexpr const char* kCheck = "chain_check";
inline constexpr const char* kCheckStart = "chain_check_start";
inline constexpr const char* kRepackW = "chain_repack_w";
inline constexpr const char* kRepackP = "chain_repack_p";
inline constexpr const char* kSelfTestFill = "chain_selftest_fill";
inline constexpr const char* kSelfTest = "chain_selftest";
inline constexpr uint32_t kHelperWarps = 4;
inline constexpr uint32_t kCheckWords = 4;

constexpr Launch InLaunch(const Plan& p, uint64_t tensors, uint64_t inputTexture)
{
    if (p.wholeW)
        return {kInPart, kHelperWarps, Grid(p.w + 3, kHelperWarps), p.h + 4, 6,
            {inputTexture, tensors + p.copy.offset, tensors + p.skip.offset, Pair(p.w, p.wholeW), Pair(p.h, p.wholeH), p.copy.padded}};
    return {kIn, kHelperWarps, Grid(p.w + 3, kHelperWarps), p.h + 4, 4,
        {inputTexture, tensors + p.copy.offset, Pair(p.w, p.h), p.copy.padded}};
}
// The input of up step i; skipTexture: the last one's skip, the U-Net's input texture as that step's own Dispatch binds it. At a part
// of the size it is a tensor as the others' are
constexpr Launch UpLaunch(const Plan& p, uint32_t i, uint64_t tensors, uint64_t skipTexture)
{
    const Tensor& low = p.out[i - 1];
    const Tensor& up = p.up[i];
    const bool texture = kUNetDefs[i].skip < 0 && !p.wholeW;
    const Tensor& skip = kUNetDefs[i].skip < 0 ? p.skip : p.out[kUNetDefs[i].skip];
    const uint32_t skipPadded = texture ? 0 : skip.padded;
    return {texture ? kUpTexture : kUp, kHelperWarps, Grid((up.w + 1) / 2 * (up.channels / 4), kHelperWarps), (up.h + 1) / 2, 6,
        {tensors + low.offset, texture ? skipTexture : tensors + skip.offset, tensors + up.offset,
            Pair(up.w, up.h), Pair(low.padded, up.padded), Pair(up.channels, skipPadded)}};
}
constexpr Launch ConvLaunch(const Plan& p, uint32_t i, Family family, const Weights& at, uint64_t tensors, uint64_t weights)
{
    const Pick pick = PickOf(family, i, p.sizeClass);
    const Variant& v = kVariants[pick.variant];
    const Tensor& in = kUNetDefs[i].kind == UNetKind::Up ? p.up[i] : i ? p.out[i - 1] : p.copy;
    const Tensor& out = p.out[i];
    const uint32_t perUnit = (v.pool ? 4u : 8u) * v.xt;   // output pixels of a unit's row
    const uint32_t unitsX = (out.w + perUnit - 1) / perUnit, unitsY = out.h;
    const uint32_t perBlock = uint32_t(pick.warps) * pick.units;
    const uint32_t blocks = v.cout / (v.cout == 16 ? 16u : 32u);
    return {v.kernel, pick.warps, uint32_t((uint64_t(unitsX) * unitsY + perBlock - 1) / perBlock),
        (blocks + v.nd - 1) / v.nd, 8,
        {tensors + in.offset, weights + at.weights[i], weights + at.params[i], tensors + out.offset, Pair(out.w, out.h),
            Pair(in.padded, out.padded), Pair(unitsX, unitsY), Pair(uint32_t(int32_t(kUNetDefs[i].lo)), pick.units)}};
}
constexpr Launch OutLaunch(const Plan& p, uint64_t tensors, uint64_t outputTexture)
{
    const Tensor& last = p.out[kUNetSteps - 1];
    if (p.wholeW)
        return {kOutPart, kHelperWarps, Grid(p.pictureW, kHelperWarps), p.pictureH, 7,
            {tensors + last.offset, outputTexture, Pair(p.pictureW, p.pictureH), Pair(p.lastW, p.lastH), Pair(p.w, p.wholeW), Pair(p.h, p.wholeH), last.padded}};
    return {kOut, kHelperWarps, Grid(p.storeW, kHelperWarps), p.storeH, 4,
        {tensors + last.offset, outputTexture, Pair(p.storeW, p.storeH), last.padded}};
}
constexpr Launch CheckLaunch(const Plan& p, uint64_t tensors, uint64_t outputTexture, uint64_t answer)
{
    const Tensor& last = p.out[kUNetSteps - 1];
    return {kCheck, kHelperWarps, Grid(p.storeW, kHelperWarps), p.storeH, 6,
        {tensors + last.offset, outputTexture, answer, Pair(p.storeW, p.storeH), last.padded, Pair(p.lastW, p.lastH)}};
}
constexpr Launch CheckStartLaunch(uint64_t answer) { return {kCheckStart, 1, 1, 1, 1, {answer}}; }

// Step i's weights, scales and biases as XeFG's descriptors name them, into the chain's
constexpr Launch RepackWeightsLaunch(uint32_t i, uint32_t sm, const Weights& at, uint64_t weights, uint64_t texture)
{
    const auto& d = kUNetDefs[i];
    const Geometry g = GeometryOf(d.cin, d.cout, sm);
    return {kRepackW, kHelperWarps, Grid(d.cout / g.ocb * g.ks * g.stepBytes / 4, kHelperWarps), 1, 4,
        {texture, weights + at.weights[i], Pair(d.cin, d.cout), i ? 1u : 0u}};
}
constexpr Launch RepackParamsLaunch(uint32_t i, const Weights& at, uint64_t weights, uint64_t scale, uint64_t bias)
{
    return {kRepackP, 1, Grid(kUNetDefs[i].cout, 1), 1, 4, {scale, bias, weights + at.params[i], kUNetDefs[i].cout}};
}

// The chain up to the last conv's output, in order, each launch reading what the one before it wrote. run: bool(const
// Launch&), false ends it. deep: DeepReusePolicy.h's, and where in the GPU's memory the tensor of its place is
template <class Run>
bool RunChain(const Plan& p, uint32_t sm, const Weights& at, uint64_t tensors, uint64_t weights, uint64_t inputTexture,
    uint64_t skipTexture, Run&& run, xefg_deep_reuse::Layers deep = {}, uint64_t deepTensor = 0)
{
    if (deep.place)
    {
        Plan with = p;
        with.out[xefg_deep_reuse::kLast].offset = deepTensor - tensors;
        return RunChain(with, sm, at, tensors, weights, inputTexture, skipTexture, run, {0, deep.taken});
    }
    if (!run(InLaunch(p, tensors, inputTexture))) return false;
    for (uint32_t i = 0; i < kUNetSteps; ++i)
    {
        if (deep.taken && i >= xefg_deep_reuse::kFirst && i <= xefg_deep_reuse::kLast) continue;
        if (kUNetDefs[i].kind == UNetKind::Up && !run(UpLaunch(p, i, tensors, skipTexture))) return false;
        if (!run(ConvLaunch(p, i, FamilyOf(sm), at, tensors, weights))) return false;
    }
    return true;
}

// ---- The self-test -----------------------------------------------------------------------------------------------
// chain_selftest_fill, chain_selftest: 32 lanes x 64 bytes of fragments, 130 words of answer
inline constexpr uint32_t kSelfTestDataBytes = 32 * 64, kSelfTestWords = 130;
constexpr uint32_t TestWord(uint32_t lane, uint32_t i)
{
    return (lane * 0x9E3779B9u + i * 0x85EBCA6Bu + 0x7F4A7C15u) * 0xC2B2AE35u;
}
constexpr bool SelfTestAnswered(const uint32_t* answer) { return answer[128] >> 16 == 0xC0DA && answer[129] != 0; }

// Whether the answer is the product of the fragments chain_selftest_fill wrote, with the multiply's registers where
// NVIDIA documents them for mma.sync (m16n8k32, or m8n8k16 for the kernels of 7.5): groupID = lane >> 2,
// threadID_in_group = lane % 4, elements from a register's low byte up. sm: what the kernels were built for
inline bool SelfTestPasses(const uint32_t* answer, uint32_t& sm) noexcept
{
    if (!SelfTestAnswered(answer) || (answer[129] != 32 && answer[129] != 16)) return false;
    sm = answer[128] & 0xFFFF;
    const bool wide = answer[129] == 32;
    if (wide != (sm >= 80)) return false;
    int8_t a[16][32]{}, b[32][8]{};
    const auto byteOf = [](uint32_t lane, uint32_t first, uint32_t i)
    {
        return int8_t(TestWord(lane, first + i / 4) >> (8 * (i % 4)));
    };
    for (uint32_t lane = 0; lane < 32; lane++)
    {
        const uint32_t g = lane >> 2, t = lane & 3;
        if (wide)
        {
            for (uint32_t i = 0; i < 16; i++)
                a[(i < 4 || (i >= 8 && i < 12)) ? g : g + 8][t * 4 + (i & 3) + (i >= 8 ? 16 : 0)] = byteOf(lane, 0, i);
            for (uint32_t i = 0; i < 8; i++)
                b[t * 4 + (i & 3) + (i >= 4 ? 16 : 0)][g] = byteOf(lane, 4, i);
        }
        else
            for (uint32_t i = 0; i < 4; i++)
            {
                a[g][t * 4 + i] = byteOf(lane, 0, i);
                b[t * 4 + i][g] = byteOf(lane, 4, i);
            }
    }
    for (uint32_t lane = 0; lane < 32; lane++)
        for (uint32_t i = 0; i < 4; i++)
        {
            uint32_t expected = 0;
            if (i < (wide ? 4u : 2u))
            {
                const uint32_t row = (lane >> 2) + (wide && i >= 2 ? 8 : 0), column = (lane & 3) * 2 + (i & 1);
                expected = TestWord(lane, 8 + i);
                for (uint32_t k = 0; k < (wide ? 32u : 16u); k++)
                    expected += uint32_t(int32_t(a[row][k]) * int32_t(b[k][column]));
            }
            if (answer[lane * 4 + i] != expected) return false;
        }
    return true;
}
}
