// SPDX-License-Identifier: GPL-3.0-or-later
// The U-Net of model 16 on the CPU, three ways, which have to agree in every byte: written out plainly here, on the
// kernels that run a layer at a time (xefg_cuda_layers.cu, what the route does without the chain) and on the chain's
// (xefg_cuda_chain.cu), launched as CudaChainPlan.h plans them. The kernels are the ones a card gets, run by cuda_emu.h.
// Not a card: whether a driver takes them and what they cost isn't known from this.
#include "cuda_emu.h"
#undef threadIdx
#undef blockIdx
#undef blockDim
#include "emu_kernels.h"
#include "../../src/MfgPort/Cuda/cuda_layers.h"
#include "../../src/MfgPort/Cuda/CudaChain.h"

#include <cstdio>
#include <random>
#include <memory>
#include <set>
#include <string>
#include <vector>

using namespace xefg_cuda_chain;
using cuda_emu::Texture;

namespace
{
int failed = 0;
void Check(bool ok, const std::string& what)
{
    std::printf("%-78s %s\n", what.c_str(), ok ? "passed" : "FAILED");
    failed += !ok;
}

// What a U-Net of random weights is made of, in the buffers XeFG has them in
struct Net
{
    Texture weights[kUNetSteps], scale[kUNetSteps], bias[kUNetSteps];
};
Net RandomNet(uint32_t seed)
{
    std::mt19937 random(seed);
    Net net;
    for (uint32_t i = 0; i < kUNetSteps; ++i)
    {
        const auto& d = kUNetDefs[i];
        net.weights[i] = Texture(int(d.cout / 16 * (d.cin / 16) * 144), 1, 1);
        for (auto& w : net.weights[i].data) w = random();
        net.scale[i] = Texture(d.cout / 4, 1, 1);
        net.bias[i] = Texture(d.cout / 4, 1, 1);
        // Sums are of 9 * cin products of about 40 * 74 each: a scale that spreads them over a byte and past it
        const float usual = 60.0f / (std::sqrt(9.0f * d.cin) * 40.0f * 74.0f);
        std::uniform_real_distribution<float> spread(0.3f, 3.0f), offset(-20.0f, 60.0f);
        for (uint32_t c = 0; c < d.cout; ++c)
        {
            float s = usual * spread(random), b = offset(random);
            // A few channels at the ends of what a float can do: always clamped, and what the conversion does with it
            if (c == 3) s = 1e30f;
            if (c == 5) b = -1e30f;
            // And some where the rounding tells a fused multiply and add from two: a third of a sum that three divides
            // is a hair past a whole number, which only the fused one still has when the bias takes most of it away
            if (c % 8 == 7) { s = 1.0f / 3.0f; b = std::floor(offset(random) * 100.0f); }
            std::memcpy(&net.scale[i].data[c], &s, 4);
            std::memcpy(&net.bias[i].data[c], &b, 4);
        }
    }
    return net;
}
Texture RandomInput(int w, int h, uint32_t seed)
{
    std::mt19937 random(seed);
    Texture t(w, h, 1);
    for (auto& v : t.data) v = random() & 0x7F7F7F7Fu;
    return t;
}
int ByteAt(Texture& t, int x, int y, int channel)
{
    const uint32_t* texel = t.At(x, y, channel / 16);
    return texel ? int(int8_t(texel[channel % 16 / 4] >> (8 * (channel % 4)))) : 0;
}
void SetByte(Texture& t, int x, int y, int channel, int v)
{
    if (uint32_t* texel = t.At(x, y, channel / 16))
    {
        uint32_t& word = texel[channel % 16 / 4];
        const int shift = 8 * (channel % 4);
        word = (word & ~(0xFFu << shift)) | uint32_t(v & 0xFF) << shift;
    }
}

struct Size { uint32_t w, h, lastW, lastH; int outputW, outputH; };
// The intermediate textures, and the last one, bigger than the image in some cases
std::vector<Texture> Textures(const Size& s, const uint32_t (&outW)[kUNetSteps], const uint32_t (&outH)[kUNetSteps])
{
    std::vector<Texture> t;
    for (uint32_t i = 0; i < kUNetSteps; ++i)
        t.push_back(i + 1 == kUNetSteps ? Texture(s.outputW, s.outputH, 1) : Texture(int(outW[i]), int(outH[i]), kUNetDefs[i].cout / 16));
    return t;
}

// ---- Written out: every layer from its meaning, on the same textures --------------------------------------------
void Plain(Net& net, Texture& input, std::vector<Texture>& t, const uint32_t (&outW)[kUNetSteps], const uint32_t (&outH)[kUNetSteps],
    uint32_t storeW, uint32_t storeH, bool innerStay = false)
{
    for (uint32_t i = 0; i < kUNetSteps; ++i)
    {
        if (innerStay && i >= xefg_deep_reuse::kFirst && i <= xefg_deep_reuse::kLast) continue;
        const auto& d = kUNetDefs[i];
        const bool last = i + 1 == kUNetSteps;
        const int w = int(last ? storeW : outW[i]), h = int(last ? storeH : outH[i]);
        Texture& low = i ? t[i - 1] : input;
        const auto read = [&](int x, int y, int c) -> int
        {
            if (i == 0) return int(int8_t(uint8_t(ByteAt(low, x, y, c) + 0x80)));
            if (d.kind != UNetKind::Up) return ByteAt(low, x, y, c);
            if (x < 0 || y < 0 || x >= int(outW[i]) || y >= int(outH[i])) return 0;
            Texture& skip = d.skip < 0 ? input : t[d.skip];
            const int nx = x / 2, ny = y / 2, fx = x % 2 ? nx + 1 : nx - 1, fy = y % 2 ? ny + 1 : ny - 1;
            const int sum = 9 * ByteAt(low, nx, ny, c) + 3 * ByteAt(low, fx, ny, c) + 3 * ByteAt(low, nx, fy, c) + ByteAt(low, fx, fy, c);
            return std::min(std::max(ByteAt(skip, x, y, c) + sum / 16, 0), 127);
        };
        // The input of the convolution once, with its border, then the sums
        const bool pool = d.kind == UNetKind::Pool;
        const int convW = pool ? 2 * w : w, convH = pool ? 2 * h : h;
        std::vector<int8_t> in(size_t(convW + 2) * (convH + 2) * d.cin);
        for (int y = -1; y <= convH; ++y)
            for (int x = -1; x <= convW; ++x)
                for (int c = 0; c < d.cin; ++c) in[(size_t(y + 1) * (convW + 2) + x + 1) * d.cin + c] = int8_t(read(x, y, c));
        std::vector<int8_t> weights(size_t(d.cout) * 9 * d.cin);
        for (int oc = 0; oc < d.cout; ++oc)
            for (int tap = 0; tap < 9; ++tap)
                for (int ic = 0; ic < d.cin; ++ic)
                {
                    const int element = (oc / 16 * (d.cin / 16) + ic / 16) * 144 + tap * 16 + ic % 16 / 4 * 4 + oc % 16 / 4;
                    weights[(size_t(oc) * 9 + tap) * d.cin + ic] = int8_t(net.weights[i].data[size_t(element) * 4 + oc % 4] >> (8 * (ic % 4)));
                }
        const auto sumAt = [&](int x, int y, int oc)
        {
            int sum = 0;
            for (int tap = 0; tap < 9; ++tap)
            {
                const int8_t* a = &in[(size_t(y + tap / 3) * (convW + 2) + x + tap % 3) * d.cin];
                const int8_t* b = &weights[(size_t(oc) * 9 + tap) * d.cin];
                for (int ic = 0; ic < d.cin; ++ic) sum += a[ic] * b[ic];
            }
            return sum;
        };
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                for (int oc = 0; oc < d.cout; ++oc)
                {
                    const int sum = pool ? std::max(std::max(sumAt(2 * x, 2 * y, oc), sumAt(2 * x + 1, 2 * y, oc)),
                        std::max(sumAt(2 * x, 2 * y + 1, oc), sumAt(2 * x + 1, 2 * y + 1, oc))) : sumAt(x, y, oc);
                    float s, b;
                    std::memcpy(&s, &net.scale[i].data[oc], 4);
                    std::memcpy(&b, &net.bias[i].data[oc], 4);
                    const float f = std::fma(float(sum), s, b);
                    const int q = f >= 127.0f ? 127 : f <= float(d.lo) ? d.lo : int(f);
                    SetByte(t[i], x, y, oc, q);
                }
    }
}

// ---- The present kernels, a launch for each of XeFG's Dispatches --------------------------------------------------
// The groups of step i's Dispatch: enough for its output positions
void GroupsOf(uint32_t i, const uint32_t (&outW)[kUNetSteps], const uint32_t (&outH)[kUNetSteps], uint32_t& x, uint32_t& y)
{
    const auto& layer = xefg_cuda::kLayers[kUNetDefs[i].layerIdx - 1];
    x = (outW[i] + layer.intelW - 1) / layer.intelW;
    y = (outH[i] + layer.intelH - 1) / layer.intelH;
}
void Layers(const EmuKernels& kernels, Net& net, Texture& input, std::vector<Texture>& t, const uint32_t (&outW)[kUNetSteps],
    const uint32_t (&outH)[kUNetSteps])
{
    for (uint32_t i = 0; i < kUNetSteps; ++i)
    {
        const auto& d = kUNetDefs[i];
        const auto& layer = xefg_cuda::kLayers[d.layerIdx - 1];
        const uint32_t constants[12] = {outW[i], outH[i]};
        uint32_t x, y, gridX, gridY;
        GroupsOf(i, outW, outH, x, y);
        XefgCudaParams p{};
        xefg_cuda::FillLaunch(layer, x, y, constants, p, gridX, gridY);
        p.input = (i ? t[i - 1] : input).Handle();
        p.skip = d.kind != UNetKind::Up ? 0 : d.skip < 0 ? input.Handle() : t[d.skip].Handle();
        p.weights = net.weights[i].Handle();
        p.scale = net.scale[i].Handle();
        p.bias = net.bias[i].Handle();
        p.output = t[i].Handle();
        const auto& kernel = kernels.at(xefg_cuda::kKernels[layer.kernel]);
        cuda_emu::Run(128, {gridX, gridY, layer.gridZ}, [&] { kernel.thread(reinterpret_cast<const uint64_t*>(&p)); });
    }
}

// ---- The chain ----------------------------------------------------------------------------------------------------
std::set<std::string> launched;
bool Launched(const EmuKernels& kernels, const Launch& launch)
{
    const auto kernel = kernels.find(launch.kernel);
    if (kernel == kernels.end() || kernel->second.arguments != launch.count)
    {
        std::printf("%s: %s\n", launch.kernel, kernel == kernels.end() ? "no such kernel" : "another number of arguments");
        return false;
    }
    launched.insert(launch.kernel);
    cuda_emu::Run(launch.warps * 32, {launch.gridX, launch.gridY, 1}, [&] { kernel->second.thread(launch.args); });
    return true;
}
// An allocation that starts at an address a D3D12 buffer could have, with nothing behind its end (AddressSanitizer
// sees what a kernel reads or writes past it)
struct Block
{
    explicit Block(uint64_t bytes) : memory(new uint8_t[bytes + 256]()) , start(reinterpret_cast<uint64_t>(memory.get()))
    {
        // The end is what matters: the slack goes in front
        offset = (256 - start % 256) % 256;
        size = bytes;
    }
    uint64_t Address() const { return start + offset; }
    uint32_t* Words() const { return reinterpret_cast<uint32_t*>(memory.get() + offset); }
    std::unique_ptr<uint8_t[]> memory;
    uint64_t start, offset = 0, size = 0;
};

uint64_t Different(const Texture& a, const Texture& b)
{
    uint64_t n = 0;
    for (size_t i = 0; i < a.data.size(); ++i) n += a.data[i] != b.data[i];
    return n + (a.data.size() != b.data.size());
}

void SelfTest(const EmuKernels& kernels, uint32_t sm)
{
    Block data(kSelfTestDataBytes), answer(kSelfTestWords * 4);
    const bool ran = Launched(kernels, {kSelfTestFill, 1, 1, 1, 1, {data.Address()}}) &&
        Launched(kernels, {kSelfTest, 1, 1, 1, 2, {data.Address(), answer.Address()}});
    uint32_t built = 0;
    Check(ran && SelfTestPasses(answer.Words(), built) && built == sm, "sm_" + std::to_string(sm) + ": the self-test knows the right answer");
    answer.Words()[77] ^= 1;
    uint32_t other = 0;
    Check(!SelfTestPasses(answer.Words(), other), "sm_" + std::to_string(sm) + ": and a wrong one");
}

void Picture(const EmuKernels& kernels, uint32_t sm, const Size& s, uint32_t seed, bool allSizeClasses)
{
    const std::string name = "sm_" + std::to_string(sm) + ", " + std::to_string(s.w) + "x" + std::to_string(s.h) + " to " +
        std::to_string(s.lastW) + "x" + std::to_string(s.lastH) + " in " + std::to_string(s.outputW) + "x" + std::to_string(s.outputH);
    uint32_t outW[kUNetSteps], outH[kUNetSteps];
    if (!xefg_unet_chain::ComputeUNetDims(s.w, s.h, s.lastW, s.lastH, outW, outH)) { Check(false, name + ": a size the U-Net can have"); return; }
    uint32_t groupsX, groupsY;
    GroupsOf(kUNetSteps - 1, outW, outH, groupsX, groupsY);
    const auto& lastLayer = xefg_cuda::kLayers[kUNetDefs[kUNetSteps - 1].layerIdx - 1];

    Net net = RandomNet(seed);
    Texture input = RandomInput(int(s.w), int(s.h), seed + 1);
    auto plain = Textures(s, outW, outH), layers = Textures(s, outW, outH);
    Plan plan = PlanOf(s.w, s.h, outW, outH, groupsX * lastLayer.intelW, groupsY * lastLayer.intelH);
    Plain(net, input, plain, outW, outH, plan.storeW, plan.storeH);
    Layers(kernels, net, input, layers, outW, outH);
    uint64_t wrong = 0;
    for (uint32_t i = 0; i < kUNetSteps; ++i) wrong += Different(plain[i], layers[i]);
    Check(wrong == 0, name + ": the kernels a layer are the U-Net written out");
    // Bytes of every size in every layer, or being equal would say little
    bool varied = true;
    for (uint32_t i = 0; i < kUNetSteps; ++i)
    {
        std::set<int> values;
        uint64_t clamped = 0;
        for (size_t b = 0; b < plain[i].data.size() * 4; ++b)
        {
            const int v = reinterpret_cast<const int8_t*>(plain[i].data.data())[b];
            values.insert(v);
            clamped += v == 127 || v == kUNetDefs[i].lo;
        }
        varied = varied && values.size() >= 64 && clamped < plain[i].data.size() * 4 * 9 / 10;
    }
    Check(varied, name + ": every layer's output has 64 values or more");

    const Weights at = WeightsOf(sm);
    Block weights(at.bytes);
    bool ran = true;
    for (uint32_t i = 0; i < kUNetSteps; ++i)
        ran = ran && Launched(kernels, RepackWeightsLaunch(i, sm, at, weights.Address(), net.weights[i].Handle())) &&
            Launched(kernels, RepackParamsLaunch(i, at, weights.Address(), net.scale[i].Handle(), net.bias[i].Handle()));
    for (int sizeClass = 0; sizeClass < (allSizeClasses ? 3 : 1); ++sizeClass)
    {
        plan.sizeClass = sizeClass;
        Block tensors(plan.bytes), answer(kCheckWords * 4);
        const auto run = [&](const Launch& launch) { return Launched(kernels, launch); };
        ran = ran && RunChain(plan, sm, at, tensors.Address(), weights.Address(), input.Handle(), input.Handle(), run);
        // Against the layers' picture as the route does it, then the picture itself
        ran = ran && run(CheckStartLaunch(answer.Address())) && run(CheckLaunch(plan, tensors.Address(), layers.back().Handle(), answer.Address()));
        const uint32_t* a = answer.Words();
        const std::string which = name + ", size class " + std::to_string(sizeClass);
        Check(ran && a[0] == plan.storeW * plan.storeH && a[1] == 0, which + ": the check finds no difference");
        Texture chain(s.outputW, s.outputH, 1);
        ran = ran && run(OutLaunch(plan, tensors.Address(), chain.Handle()));
        const uint64_t different = Different(chain, layers.back());
        Check(ran && different == 0, which + ": the chain's picture is the layers', byte for byte");
        if (different) std::printf("  %llu of %zu dwords differ\n", static_cast<unsigned long long>(different), chain.data.size());

        // One byte of one texel, which the check has to find
        const int x = int(plan.lastW) - 1, y = int(plan.lastH) / 2;
        layers.back().At(x, y, 0)[2] ^= 0x100;
        ran = ran && run(CheckStartLaunch(answer.Address())) && run(CheckLaunch(plan, tensors.Address(), layers.back().Handle(), answer.Address()));
        layers.back().At(x, y, 0)[2] ^= 0x100;
        Check(ran && a[0] == plan.storeW * plan.storeH && a[1] == 1 && a[2] == uint32_t(y << 16 | x), which + ": the check finds one byte");
    }

    // DeepReuse: the inner layers' output in memory of its own, and then another picture that goes by it
    {
        Block tensors(plan.bytes), deep(Aligned(uint64_t(plan.out[xefg_deep_reuse::kLast].padded) * plan.out[xefg_deep_reuse::kLast].rows * plan.out[xefg_deep_reuse::kLast].channels + kTail));
        int launches = 0;
        const auto counted = [&](const Launch& launch) { ++launches; return Launched(kernels, launch); };
        Texture chain(s.outputW, s.outputH, 1);
        ran = RunChain(plan, sm, at, tensors.Address(), weights.Address(), input.Handle(), input.Handle(), counted, {1, false}, deep.Address()) &&
            Launched(kernels, OutLaunch(plan, tensors.Address(), chain.Handle()));
        const int all = launches;
        Check(ran && Different(chain, layers.back()) == 0, name + ": with the inner layers' output kept, byte for byte");
        launches = 0;
        Texture next = RandomInput(int(s.w), int(s.h), seed + 77);
        Plain(net, next, plain, outW, outH, plan.storeW, plan.storeH, true);
        ran = RunChain(plan, sm, at, tensors.Address(), weights.Address(), next.Handle(), next.Handle(), counted, {1, true}, deep.Address()) &&
            Launched(kernels, OutLaunch(plan, tensors.Address(), chain.Handle()));
        Check(ran && launches == all - 6 && Different(chain, plain.back()) == 0 && Different(chain, layers.back()) != 0, name + ": the next picture with it, in " + std::to_string(launches) + " launches instead of " + std::to_string(all));
    }

    // What a U-Net at a part of its size runs, at the whole size: the same picture, but nothing past it
    const auto run = [&](const Launch& launch) { return Launched(kernels, launch); };
    Plan same;
    Check(PartPlanOf(plan, 0, same) && same.wholeW == plan.w && same.w == plan.w && same.lastW == plan.lastW, name + ": a part that is all of it");
    {
        Block tensors(same.bytes);
        Texture chain(s.outputW, s.outputH, 1);
        ran = RunChain(same, sm, at, tensors.Address(), weights.Address(), input.Handle(), 0, run) && run(OutLaunch(same, tensors.Address(), chain.Handle()));
        uint64_t different = 0, outside = 0;
        for (int y = 0; y < chain.h; ++y)
            for (int x = 0; x < chain.w; ++x)
                for (int c = 0; c < 4; ++c)
                {
                    const bool inside = x < int(s.lastW) && y < int(s.lastH);
                    different += inside && chain.At(x, y, 0)[c] != layers.back().At(x, y, 0)[c];
                    outside += !inside && chain.At(x, y, 0)[c] != 0;
                }
        Check(ran && different == 0 && outside == 0, name + ": through the resampling kernels at the whole size, byte for byte");
    }
    // And at 3/4 and 1/2, against the same written out: the averages of the input, the U-Net at that size, and what lies between its texels.
    // A tie between two bytes may go either way in floats, so the U-Net is written out for the input that the kernel made
    for (const int32_t scale : {1, 2})
    {
        Plan part;
        const std::string which = name + (scale == 1 ? ", at 3/4" : ", at 1/2");
        if (!PartPlanOf(plan, scale, part)) { Check(false, which + ": a size the U-Net can have"); continue; }
        uint32_t partW[kUNetSteps], partH[kUNetSteps];
        xefg_unet_chain::ComputeUNetDims(part.w, part.h, part.lastW, part.lastH, partW, partH);
        const auto byteOf = [](const Texture& t, int x, int y, int c) { return int(t.data[(size_t(y) * t.w + x) * 4 + c / 4] >> (8 * (c % 4)) & 255); };
        Block tensors(part.bytes);
        Texture chain(s.outputW, s.outputH, 1), small(int(part.w), int(part.h), 1);
        ran = RunChain(part, sm, at, tensors.Address(), weights.Address(), input.Handle(), 0, run) && run(OutLaunch(part, tensors.Address(), chain.Handle()));
        uint64_t wrongAverages = 0;
        for (int y = 0; y < small.h; ++y)
            for (int x = 0; x < small.w; ++x)
                for (int c = 0; c < 16; ++c)
                {
                    // In texels of part.w * part.h parts each, so that every weight is a whole number
                    const int64_t left = int64_t(x) * plan.w, right = left + plan.w, top = int64_t(y) * plan.h, bottom = top + plan.h;
                    int64_t sum = 0;
                    for (int64_t v = top / part.h; v * part.h < bottom; ++v)
                        for (int64_t u = left / part.w; u * part.w < right; ++u)
                            sum += (std::min(right, (u + 1) * part.w) - std::max(left, u * part.w)) * (std::min(bottom, (v + 1) * part.h) - std::max(top, v * part.h)) *
                                byteOf(input, int(u), int(v), c);
                    const int64_t all = int64_t(plan.w) * plan.h;
                    const uint32_t* const made = tensors.Words() + (part.copy.offset + (uint64_t(y + 1) * part.copy.padded + x + 1) * 16) / 4;
                    small.At(x, y, 0)[c / 4] = made[c / 4] - 0x80808080u;
                    const int64_t twice = 2 * all * byteOf(small, x, y, c) - 2 * sum;   // how far it is from the average
                    wrongAverages += twice > all || twice < -all;
                }
        Check(ran && part.w < plan.w && wrongAverages == 0, which + ": the input's averages");
        const Size of{part.w, part.h, part.lastW, part.lastH, part.lastW, part.lastH};
        auto written = Textures(of, partW, partH);
        Plain(net, small, written, partW, partH, part.lastW, part.lastH);
        double most = 0;
        for (int y = 0; y < int(plan.lastH); ++y)
            for (int x = 0; x < int(plan.lastW); ++x)
                for (int c = 0; c < 16; ++c)
                {
                    const double fx = (x + 0.5) * part.w / plan.w - 0.5, fy = (y + 0.5) * part.h / plan.h - 0.5;
                    const int x0 = int(std::floor(fx)), y0 = int(std::floor(fy));
                    const double tx = fx - x0, ty = fy - y0;
                    double sum = 0;
                    for (int i = 0; i < 4; ++i)
                        sum += (i & 1 ? tx : 1 - tx) * (i & 2 ? ty : 1 - ty) * byteOf(written.back(), std::clamp(x0 + (i & 1), 0, int(part.lastW) - 1), std::clamp(y0 + i / 2, 0, int(part.lastH) - 1), c);
                    most = std::max(most, std::abs(byteOf(chain, x, y, c) - sum));
                }
        Check(ran && most < 0.501, which + ": the U-Net at that size, enlarged, " + std::to_string(most) + " off at most");
    }
}
}

// ---- The flow nets' convolutions -------------------------------------------------------------------------------------
// Written out from what XeFG's programs do: slices of 8 channels (words x, y) or 16, a border row on top of every
// texture, and for a stride of 2 the two offsets in constants 6 and 7
struct FlowNet
{
    const char* kernel;
    int cin, cout, stride, accBits;
    bool eight;
    Texture input, weights, bias, negative, output;
    uint32_t constants[12]{};
    int groupsX = 0, groupsY = 0, slices = 0;
};
FlowNet RandomFlow(const char* kernel, int cin, int cout, int stride, int accBits, bool eight, int outW, int outH, uint32_t seed)
{
    std::mt19937 random(seed);
    FlowNet n{kernel, cin, cout, stride, accBits, eight, {}, {}, {}, {}, {}, {}};
    const int per = eight ? 8 : 16, inW = stride * outW - int(seed % 2) * (stride - 1), inH = stride * outH - int(seed / 2 % 2) * (stride - 1);
    n.groupsX = (outW + 7) / 8;
    n.groupsY = (outH + 7) / 8;
    n.slices = cout / per;
    n.input = Texture(inW, inH + 1, cin / per);
    n.output = Texture(outW + 5, outH + 2, n.slices);
    for (size_t i = 0; i < n.input.data.size(); ++i) n.input.data[i] = eight && i % 4 > 1 ? 0 : uint32_t(random());
    n.weights = Texture(cout / 16 * (cin / 16) * 144, 1, 1);
    for (auto& v : n.weights.data) v = random();
    n.bias = n.negative = Texture(cout / 4, 1, 1);
    for (auto& v : n.bias.data) v = uint32_t(int32_t(random() % 60001) - 30000);
    for (auto& v : n.negative.data) v = uint32_t(-int32_t(random() % 900));
    // What XeFG pads an even input with isn't what it pads an odd one with
    const uint32_t constants[12] = {uint32_t(inW), uint32_t(inH), uint32_t(inW), uint32_t(inH), uint32_t(outW), uint32_t(outH),
        stride == 2 && inW % 2 == 0 ? ~0u : 0, stride == 2 && inH % 2 == 0 ? ~0u : 0, 0, 700, 17 | 18 << 8, 0};
    std::copy(std::begin(constants), std::end(constants), n.constants);
    return n;
}
Texture PlainFlow(FlowNet& n)
{
    Texture out(n.output.w, n.output.h, n.output.layers);
    const int per = n.eight ? 8 : 16, inputs = n.cin / 16, lim = 1 << n.accBits;
    const uint32_t* k = n.constants;
    for (int y = 0; y < std::min(int(k[5]), n.groupsY * 8); ++y)
        for (int x = 0; x < std::min(int(k[4]), n.groupsX * 8); ++x)
            for (int c = 0; c < n.cout; ++c)
            {
                int sum = int(n.bias.data[c]);
                for (int ic = 0; ic < n.cin; ++ic)
                    for (int tap = 0; tap < 9; ++tap)
                    {
                        const int px = n.stride * x + tap % 3 - 1 - int(k[6]), py = n.stride * y + tap / 3 - 1 - int(k[7]);
                        if (px < 0 || py < 0 || px >= int(k[2]) || py >= int(k[3])) continue;
                        const int v = int8_t(n.input.At(px, py + 1, ic / per)[ic % per / 4] >> (8 * (ic % 4)));
                        const int element = (c / per * inputs + ic / 16) * 36 * (per / 4) + c % per / 4 * 36 + tap * 4 + ic % 16 / 4;
                        sum += v * int8_t(n.weights.data[size_t(element) * 4 + c % 4] >> (8 * (ic % 4)));
                    }
                sum = std::min(std::max(sum, -lim), lim - 1);
                const uint32_t shift = sum >= 0 ? k[10] & 31 : k[10] >> 8 & 31;
                const int v = int(uint32_t(sum) * (sum >= 0 ? k[9] : n.negative.data[c]) + (1u << (shift - 1))) >> shift;
                uint32_t* texel = out.At(x, y + 1, c / per);
                texel[c % per / 4] |= uint32_t(std::min(std::max(v, -128), 127) & 255) << (8 * (c % 4));
                if (n.eight) { texel[2] = texel[0]; texel[3] = texel[0]; }   // what a texture of two components drops
            }
    return out;
}
FirstLaunch FlowLaunch(FlowNet& n)
{
    FirstLaunch l = FirstLaunchOf(uint32_t(n.groupsX), uint32_t(n.groupsY), n.constants);
    l.params.input = n.input.Handle();
    l.params.weights = n.weights.Handle();
    l.params.scale = n.bias.Handle();
    l.params.bias = n.negative.Handle();
    l.params.output = n.output.Handle();
    return l;
}
void RunFlow(const EmuKernels& kernels, const FlowNet& n, const FirstLaunch& l)
{
    cuda_emu::Run(128, {l.gridX, l.gridY, uint32_t(n.cout / 32)}, [&] { kernels.at(n.kernel).thread(reinterpret_cast<const uint64_t*>(&l.params)); });
}
void Flows(const EmuKernels& kernels, uint32_t sm)
{
    FlowNet nets[] = {
        RandomFlow("chain_down112", 112, 224, 2, 16, true, 19, 11, 1), RandomFlow("chain_down112", 112, 224, 2, 16, true, 16, 8, 2),
        RandomFlow("chain_down32", 32, 64, 2, 17, false, 33, 18, 3), RandomFlow("chain_down32", 32, 64, 2, 17, false, 21, 9, 4),
        RandomFlow("L_fc1b8a04", 224, 224, 1, 16, true, 17, 9, 5), RandomFlow("L_flow16_acc17", 64, 64, 1, 17, false, 18, 10, 6),
    };
    for (FlowNet& n : nets)
    {
        Texture right = PlainFlow(n);
        FirstLaunch l = FlowLaunch(n);
        RunFlow(kernels, n, l);
        const std::string what = "sm_" + std::to_string(sm) + ": " + n.kernel + " to " + std::to_string(n.constants[4]) + "x" + std::to_string(n.constants[5]);
        Check(Different(n.output, right) == 0, what + " is the convolution written out");
        if (n.stride == 1) continue;
        // Its check of a right layer, and of one with a wrong bit
        uint32_t answer[4]{}, again[4]{};
        l.params.skip = reinterpret_cast<uint64_t>(answer);
        RunFlow(kernels, n, l);
        n.output.At(int(n.constants[4]) - 1, int(n.constants[5]), n.slices - 1)[1] ^= 1u << 30;
        l.params.skip = reinterpret_cast<uint64_t>(again);
        RunFlow(kernels, n, l);
        const uint32_t texels = n.constants[4] * n.constants[5] * uint32_t(n.slices);
        Check(answer[0] == texels && answer[1] == 0 && again[0] == texels && again[1] == 1, what + ": its check finds one wrong bit in " + std::to_string(texels) + " texels");
    }
}

// ---- When it runs: CudaChain.h with a graphics card that launches at once, but whose copies arrive an Execute later --
struct Card
{
    struct Buffer
    {
        std::shared_ptr<Block> memory;
        explicit operator bool() const { return memory != nullptr; }
    };
    explicit Card(const EmuKernels& k) : kernels(k) {}
    bool Create(uint64_t bytes, bool, Buffer& out)
    {
        if (bytes > most) return false;
        out.memory = std::shared_ptr<Block>(new Block(bytes), [this](Block* b) { --alive; delete b; });
        ++alive;
        return true;
    }
    uint64_t Address(const Buffer& b) { return b.memory->Address(); }
    const uint32_t* Words(const Buffer& b) { return b.memory->Words(); }
    void Copy(Buffer& to, Buffer& from, uint64_t bytes) { copies.push_back({to, from, bytes}); }
    void Barrier() { open = false; }
    void* Kernel(const char* name, uint32_t threads)
    {
        ++madeNow;
        const auto k = kernels.find(name);
        if (k == kernels.end() || name == missing) { why = "it isn't there"; return nullptr; }
        made.push_back(std::make_unique<Made>(Made{name, threads, &k->second}));
        return made.back().get();
    }
    bool Launch(void* kernel, uint32_t x, uint32_t y, uint32_t z, const void* args, uint32_t bytes)
    {
        const Made& m = *static_cast<Made*>(kernel);
        // Each launch reads what the one before it wrote
        unordered = unordered || open || bytes != m.kernel->arguments * 8;
        open = true;
        if (m.name == refused) return false;
        ++launches;
        if (m.name == broken) return true;   // does nothing
        cuda_emu::Run(m.threads, {x, y, z}, [&] { m.kernel->thread(static_cast<const uint64_t*>(args)); });
        return true;
    }
    void Retire(Buffer&& b) { b.memory.reset(); }
    void Log(const std::string& fields) { log += fields + "\n"; }
    const std::string& Why() const { return why; }
    void NextExecute()
    {
        for (auto& c : copies) std::memcpy(c.to.memory->Words(), c.from.memory->Words(), c.bytes);
        copies.clear();
        mostMade = std::max(mostMade, madeNow);
        madeNow = 0;
    }
    struct Made { std::string name; uint32_t threads; const EmuKernel* kernel; };
    struct Pending { Buffer to, from; uint64_t bytes; };
    const EmuKernels& kernels;
    std::vector<std::unique_ptr<Made>> made;
    std::vector<Pending> copies;
    std::string missing, refused, broken, why, log;
    uint64_t most = ~0ull;
    int alive = 0;
    uint32_t launches = 0, madeNow = 0, mostMade = 0;
    bool open = false, unordered = false;
};

// XeFG's side: a context of one size, whose Executes the layers' own kernels or the chain do
struct Game
{
    Game(const EmuKernels& k, const Size& s, uint32_t seed) : size(s), kernels(k), net(RandomNet(seed)), input(RandomInput(int(s.w), int(s.h), seed + 1))
    {
        xefg_unet_chain::ComputeUNetDims(s.w, s.h, s.lastW, s.lastH, outW, outH);
        right = Textures(s, outW, outH);
        Layers(kernels, net, input, right, outW, outH);
        textures = Textures(s, outW, outH);
    }
    // skipStep, twice: XeFG leaves a step out, or does one again. True: the picture is right
    bool Execute(Chain<Card>& chain, Card& card, uintptr_t context, bool asked = true, int skipStep = -1, int stopAt = -1, int32_t scale = 0, bool side = false,
        xefg_deep_reuse::Layers (*deep)(uint32_t, uint32_t) noexcept = nullptr)
    {
        for (auto& v : textures.back().data) v = 0xDEADBEEF;
        Pass pass;
        chain.Begin(pass, context, asked, scale);
        pass.side = side;
        pass.deep = deep;
        for (size_t i = 0; i < nets.size(); ++i)
        {
            FlowNet& n = nets[i];
            const FirstLayer& layer = kFirstLayers[i * 2];
            for (auto& v : n.output.data) v = 0;
            const FirstLaunch launch = FlowLaunch(n);
            card.Barrier();   // XeFG's own, between two Dispatches
            if (chain.BeforeFirst(pass, layer, launch)) ++firsts[i];
            else
            {
                n.output = rightFlow[i];
                chain.AfterFirst(pass, layer, launch);
            }
            flowsRight = flowsRight && Different(n.output, rightFlow[i]) == 0;
        }
        card.Barrier();
        for (uint32_t i = 0; i < kUNetSteps; ++i)
        {
            if (int(i) == skipStep) continue;
            if (int(i) == stopAt) break;
            const auto& d = kUNetDefs[i];
            Step step{d.layerIdx, 0, 0, 0, 0};
            GroupsOf(i, outW, outH, step.groupsX, step.groupsY);
            const bool pool = d.kind == UNetKind::Pool;
            step.w = pool ? (i ? outW[i - 1] : size.w) : outW[i];
            step.h = pool ? (i ? outH[i - 1] : size.h) : outH[i];
            const auto resolve = [&](Bound what, uint64_t& handle)
            {
                handle = what == Bound::Input ? (i ? textures[i - 1] : input).Handle() :
                    what == Bound::Skip ? (d.skip < 0 ? input : textures[d.skip]).Handle() :
                    what == Bound::Output ? textures[i].Handle() :
                    what == Bound::Weights ? net.weights[i].Handle() : what == Bound::Scale ? net.scale[i].Handle() : net.bias[i].Handle();
                return true;
            };
            if (chain.Before(pass, step, resolve)) continue;
            textures[i] = right[i];   // what the layer's own kernel makes
            chain.After(pass, resolve);
        }
        chain.End(pass);
        card.NextExecute();
        return Different(textures.back(), right.back()) == 0;
    }
    Size size;
    const EmuKernels& kernels;
    Net net;
    Texture input;
    uint32_t outW[kUNetSteps], outH[kUNetSteps];
    std::vector<Texture> right, textures;
    // The two flow nets' first layers, when there are any
    void AddFlows(int w, int h, uint32_t seed)
    {
        nets = {RandomFlow("chain_down112", 112, 224, 2, 16, true, w, h, seed), RandomFlow("chain_down32", 32, 64, 2, 17, false, w + 5, h + 1, seed + 1)};
        rightFlow = {PlainFlow(nets[0]), PlainFlow(nets[1])};
    }
    std::vector<FlowNet> nets;
    std::vector<Texture> rightFlow;
    int firsts[kFlowNets]{};
    bool flowsRight = true;
};
bool Starts(const std::string& text, const char* with) { return text.rfind(with, 0) == 0; }

void Runtime(const EmuKernels& kernels)
{
    const Size one{64, 32, 60, 32, 60, 32}, two{32, 32, 32, 30, 32, 30};
    Game a(kernels, one, 11), b(kernels, two, 12);
    {
        Card card(kernels);
        Chain<Card> chain(card);
        int executes = 0;
        bool right = true;
        for (; executes < 80 && !Starts(chain.Status(), "on"); ++executes) right = a.Execute(chain, card, 1) && right;
        Check(chain.Status() == "on (sm_120)" && right && chain.Pictures() == 1, "it starts: " + std::to_string(executes) + " Executes, the last of them already on the chain, every picture right");
        Check(card.mostMade <= 2, "at most " + std::to_string(card.mostMade) + " kernels are made in one Execute");
        const uint32_t before = card.launches;
        for (int i = 0; i < 3; ++i) right = a.Execute(chain, card, 1) && right;
        Check(right && chain.Pictures() == 4 && card.launches == before + 3 * 18, "then every picture is the chain's, in 18 launches, and right");
        Check(!card.unordered, "a barrier is between every two launches");
        // A second context, and another size in the first one
        for (int i = 0; i < 12; ++i) right = b.Execute(chain, card, 2) && a.Execute(chain, card, 1) && right;
        Check(right && chain.Pictures() > 3 + 12, "another context has weights and a check of its own: " + std::to_string(chain.Pictures()) + " pictures");
        uint64_t pictures = chain.Pictures();
        Game c(kernels, two, 11);
        for (int i = 0; i < 12; ++i) right = c.Execute(chain, card, 1) && right;
        Check(right && chain.Pictures() > pictures, "another size is checked again before the chain has it");
        chain.Forget();
        Check(card.alive == 0, "with XeFG's contexts its memory goes");
        for (int i = 0; i < 12; ++i) right = a.Execute(chain, card, 1) && right;
        pictures = chain.Pictures();
        right = a.Execute(chain, card, 1, false) && right;
        Check(right && chain.Pictures() == pictures && card.alive == 0, "switched off, the layers do it again and its memory goes");
        // An Execute that isn't the one it was checked for
        for (int i = 0; i < 12; ++i) right = a.Execute(chain, card, 1) && right;
        Check(right && Starts(chain.Status(), "on"), "and on again");
        a.Execute(chain, card, 1, true, -1, 7);
        Check(chain.Status() == "off: an Execute ended inside the U-Net" && a.Execute(chain, card, 1) && card.alive == 0, "an Execute that ends in the middle turns it off");
    }
    {
        // The flow nets' first layers beside it
        Card card(kernels);
        Chain<Card> chain(card);
        Game d(kernels, two, 13), e(kernels, two, 13);   // one context, so the same U-Net
        d.AddFlows(16, 8, 21);
        e.AddFlows(24, 8, 23);
        bool right = true;
        int executes = 0;
        for (; executes < 80 && !(d.firsts[0] && d.firsts[1] && Starts(chain.Status(), "on")); ++executes) right = d.Execute(chain, card, 1) && right;
        Check(right && d.flowsRight && executes < 80, "the flow nets' first layers start after their check: " + std::to_string(executes) + " Executes");
        const int before = d.firsts[0] + d.firsts[1];
        for (int i = 0; i < 3; ++i) right = d.Execute(chain, card, 1) && right;
        Check(right && d.flowsRight && d.firsts[0] + d.firsts[1] == before + 6 && !card.unordered, "then their kernels make them, and right");
        for (int i = 0; i < 12; ++i) right = e.Execute(chain, card, 1) && right;
        Check(right && e.flowsRight && e.firsts[0] > 0 && e.firsts[0] < 12, "another size is checked again first");
        e.Execute(chain, card, 1, false);
        Check(card.alive == 0, "switched off, their memory goes too");
        // XeFG's program makes something else in one of them
        Card other(kernels);
        Chain<Card> second(other);
        d.firsts[0] = d.firsts[1] = 0;
        d.rightFlow[1].At(3, 4, 2)[1] ^= 1;
        for (int i = 0; i < 60; ++i) right = d.Execute(second, other, 1) && right;
        Check(right && d.flowsRight && d.firsts[0] > 0 && d.firsts[1] == 0 && Starts(second.Status(), "on") &&
            other.log.find("\"kernel\":\"chain_down32\",\"reason\":\"its layer isn't XeFG's, 1 of ") != std::string::npos,
            "one that isn't XeFG's stays with XeFG, the rest goes on");
    }
    {
        // The U-Net at a part of its size: only once the whole one is checked, and back
        const auto at = [&](Chain<Card>& chain) { uint32_t s[4]{}; return chain.Sizes(s[0], s[1], s[2], s[3]) ? std::to_string(s[2]) + "x" + std::to_string(s[3]) + " of " + std::to_string(s[0]) + "x" + std::to_string(s[1]) : ""; };
        Card card(kernels);
        Chain<Card> chain(card);
        bool right = true;
        int executes = 0;
        for (; executes < 80 && !Starts(chain.Status(), "on"); ++executes) right = a.Execute(chain, card, 1, true, -1, -1, 2) && right;
        for (int i = 0; i < 40 && at(chain) != "30x16 of 60x32"; ++i) a.Execute(chain, card, 1, true, -1, -1, 2);
        Check(right && at(chain) == "30x16 of 60x32" && card.mostMade <= 2 && !card.unordered, "at 1/2 the whole one is checked first, then it runs at " + at(chain));
        const uint32_t before = card.launches;
        const Texture first = a.textures.back();
        a.Execute(chain, card, 1, true, -1, -1, 2);
        bool same = Different(first, a.textures.back()) == 0;
        Check(same && card.launches == before + 18, "in 18 launches as well");
        right = a.Execute(chain, card, 1);
        Check(right && at(chain) == "60x32 of 60x32", "switched back, the next picture is the whole one's");
        a.Execute(chain, card, 1, true, -1, -1, 1);
        Check(at(chain) == "46x24 of 60x32" || at(chain) == "45x24 of 60x32", "3/4 without a check of its own: " + at(chain));
        // The side frames of a pair at 1/2, those in its middle at 3/4: each has its tensors, so nothing is made anew from one frame to the next
        a.Execute(chain, card, 1, true, -1, -1, 1);
        const Texture middle = a.textures.back();
        a.Execute(chain, card, 1, true, -1, -1, 2, true);
        const int alive = card.alive;
        for (int pair = 0; pair < 3; ++pair)
        {
            a.Execute(chain, card, 1, true, -1, -1, 2, true);
            same = same && at(chain) == "30x16 of 60x32" && Different(first, a.textures.back()) == 0;
            a.Execute(chain, card, 1, true, -1, -1, 1);
            same = same && at(chain) != "30x16 of 60x32" && Different(middle, a.textures.back()) == 0;
            a.Execute(chain, card, 1, true, -1, -1, 2, true);
            same = same && Different(first, a.textures.back()) == 0;
        }
        Check(same && card.alive == alive && !card.unordered, "side frames at 1/2 beside one at 3/4: each as when all of them are, in the same memory");
        // The inner layers of an earlier picture, here the same one. A place's first time makes them, whatever was asked, and so does another size
        const auto kept = +[](uint32_t, uint32_t) noexcept { return xefg_deep_reuse::Layers{2, true}; };
        const auto step = [&](int32_t scale) { const uint32_t from = card.launches; a.Execute(chain, card, 1, true, -1, -1, scale, false, kept); return card.launches - from; };
        uint32_t took[5] = {step(0), step(0), step(1), step(1), step(0)};
        right = a.Execute(chain, card, 1, true, -1, -1, 0, false, kept);
        Check(right && took[0] == 18 && took[1] == 12 && took[2] == 18 && took[3] == 12 && took[4] == 18 && card.alive == alive + 1 && !card.unordered,
            "the inner layers of an earlier picture: 12 launches, and all of them where there is none");
        chain.Forget();
        Check(card.alive == 0, "its memory goes with the rest");
        Card other(kernels);
        other.missing = "chain_in_part";
        Chain<Card> second(other);
        for (int i = 0; i < 60; ++i) right = a.Execute(second, other, 1, true, -1, -1, 2) && right;
        Check(right && Starts(second.Status(), "on") && at(second) == "60x32 of 60x32" && other.log.find("\"state\":\"whole\"") != std::string::npos,
            "without one of its kernels the U-Net stays whole");
    }
    const struct { const char* what; const char* expected; std::function<void(Card&)> set; int skipStep; } cases[] = {
        {"a self-test that does nothing", "off: the self-test never answered", [](Card& c) { c.broken = "chain_selftest"; }, -1},
        {"a self-test with other numbers", "off: the self-test's answer is wrong", [](Card& c) { c.broken = "chain_selftest_fill"; }, -1},
        {"a kernel that does nothing", "off: its picture isn't the layers'", [](Card& c) { c.broken = "chain_up_texture"; }, -1},
        {"a kernel that isn't there", "off: conv_u64c64_d1x2: it isn't there", [](Card& c) { c.missing = "conv_u64c64_d1x2"; }, -1},
        {"a launch the driver refuses", "off: the driver refused a launch", [](Card& c) { c.refused = "chain_repack_p"; }, -1},
        {"no memory", "off: no memory for the chain", [](Card& c) { c.most = 200000; }, -1},
        {"an XeFG with other layers", "starting", [](Card&) {}, 6},
    };
    for (const auto& c : cases)
    {
        Card card(kernels);
        Chain<Card> chain(card);
        c.set(card);
        bool right = true;
        // The one that never answers is given up late, so its Executes hold nothing else
        const int executes = std::string(c.expected).find("never") != std::string::npos ? 1000 : 50;
        for (int i = 0; i < executes && !Starts(chain.Status(), "off"); ++i)
        {
            const bool same = a.Execute(chain, card, 1, true, c.skipStep);
            right = right && (c.skipStep >= 0 || same);
        }
        Check(Starts(chain.Status(), c.expected) && right && chain.Pictures() == 0 && (Starts(chain.Status(), "off") ? card.alive == 0 : true),
            std::string(c.what) + ": " + chain.Status());
    }
}

// chain_test [75 | 86 | 120 | runtime]: the kernels of one architecture, when the chain runs, or all of it
int main(int argc, char** argv)
{
    const struct { const EmuKernels& kernels; uint32_t sm; } cards[] = {{Kernels75(), 75}, {Kernels86(), 86}, {Kernels120(), 120}};
    for (const auto& card : cards)
    {
        if (argc > 1 && argv[1] != std::to_string(card.sm)) continue;
        SelfTest(card.kernels, card.sm);
        Flows(card.kernels, card.sm);
        launched.clear();
        // XeFG's own sizes are padded to 256 x 32: an image that fills that, one that doesn't, and odd ones
        Picture(card.kernels, card.sm, {64, 32, 64, 32, 64, 32}, 1, true);
        Picture(card.kernels, card.sm, {96, 64, 85, 47, 85, 47}, 2, false);
        Picture(card.kernels, card.sm, {51, 35, 49, 33, 96, 80}, 3, false);
        // Every kernel the picks of the family name has run
        std::set<std::string> named;
        for (const Pick& pick : kPicks)
            if (pick.family == FamilyOf(card.sm)) named.insert(kVariants[pick.variant].kernel);
        uint32_t run = 0;
        for (const auto& name : named) run += launched.count(name);
        Check(run == named.size(), "sm_" + std::to_string(card.sm) + ": all " + std::to_string(named.size()) + " conv kernels its picks name have run");
    }
    if (argc < 2 || argv[1] == std::string("runtime")) Runtime(Kernels120());
    std::printf("== %d failed, %llu matrix multiplies\n", failed, static_cast<unsigned long long>(cuda_emu::machine.multiplies));
    return failed != 0;
}
