// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// When the U-Net of model 16 runs as one chain (xefg_cuda_chain.cu) instead of a kernel a layer, without an OS or a
// GPU: cuda_route.cpp gives it XeFG's Dispatches as it records them, and a Gpu that makes buffers and launches kernels.
//
// Nothing of it runs before it has shown what it does on this card:
//  1. The self-test: a kernel with a known answer. A wrong one, or none, turns the chain off for the session.
//  2. The kernels of the card's family and the picture's size are made, one an Execute, so that no frame waits for all.
//  3. An Execute is watched while the layers run as they do without the chain. If its twelve U-Net Dispatches are the
//     ones the chain is made for, the weights are repacked and the chain runs beside them, up to a buffer of its own,
//     which is compared with the texture the layers made. A texel that differs turns the chain off for the session.
//  4. From then on the first eleven Dispatches of an Execute are left out and the twelfth is the chain.
// Another size, or another XeFG context, goes through 3 again. Every reason to stay off is in the log.
//
// With the U-Net at a part of its size (Begin's scale) 3 is still about the whole one, since nothing of XeFG's is there to compare the
// smaller one with. Its kernels are made after that, one an Execute, while the whole one runs.
//
// The first layer of the two flow nets (kFirstLayers), which no kernel did so far, is done the same way beside it: its
// kernel first compares what it makes with what XeFG's own program made, then takes its place.
#include "CudaChainPlan.h"

#include <algorithm>
#include <iterator>
#include <map>
#include <string>
#include <utility>

namespace xefg_cuda_chain
{
// A Dispatch of one of the U-Net's layers
struct Step
{
    uint8_t layer = 0;                 // its place in the layer table, from 1
    uint32_t groupsX = 0, groupsY = 0;
    uint32_t w = 0, h = 0;             // XeFG's root constants 0 and 1, 0: not set
    bool operator==(const Step&) const = default;
};
// What XeFG's descriptors for it name
enum class Bound : uint8_t { Input, Skip, Output, Weights, Scale, Bias };

// One Execute's way through the U-Net, on the thread that records it
struct Pass
{
    enum class Mode : uint8_t { None, Watching, Replacing };
    bool wanted = false;               // for all of the Execute
    bool asked = false;                // this Execute may still use the chain
    uint32_t judged = 0;               // the flow nets whose check was looked at
    Mode mode = Mode::None;
    uint32_t next = 0;                 // step
    uintptr_t context = 0;
    uint64_t input = 0;
    int32_t sizeScale = 0;             // xefg_network_port::ScaledUNetSize. May be set anew until a U-Net's first step is Before
    bool side = false;                 // with sizeScale: a side frame, which has tensors of its own (xefg_dp4a_port::SetUNetSideHalf)
    bool part = false;                 // this Execute's U-Net runs at it
    xefg_deep_reuse::Layers (*deep)(uint32_t w, uint32_t h) noexcept = nullptr; // asked for each U-Net that is replaced, xefg_dp4a_port::TakeDeepLayers
    Step steps[kUNetSteps];
    uint64_t weights[kUNetSteps]{}, scale[kUNetSteps]{}, bias[kUNetSteps]{};
};

// Gpu: Buffer (movable, false when empty); bool Create(uint64_t bytes, bool readback, Buffer&); uint64_t Address(const
// Buffer&); const uint32_t* Words(const Buffer&) of a readback one; void Copy(Buffer& readback, Buffer& from, uint64_t
// bytes); void Barrier(); void* Kernel(const char* name, uint32_t threads); bool Launch(void* kernel, uint32_t gridX,
// uint32_t gridY, uint32_t gridZ, const void* args, uint32_t bytes); void Retire(Buffer&&), once the GPU is through with it;
// void Log(const std::string& fields); const std::string& Why() a kernel couldn't be made
template <class Gpu>
class Chain
{
public:
    explicit Chain(Gpu& gpu) : gpu_(gpu) {}

    void Begin(Pass& pass, uintptr_t context, bool asked, int32_t scale = 0)
    {
        pass = {};
        pass.context = context;
        pass.sizeScale = scale;
        pass.wanted = pass.asked = asked && context && stage_ != Stage::Off;
        if (!asked && (!contexts_.empty() || !firsts_.empty())) Forget();
    }

    // Before a U-Net layer's Dispatch. True: leave it out, the chain has it. resolve: bool(Bound, uint64_t& handle)
    template <class Resolve>
    bool Before(Pass& pass, const Step& step, Resolve&& resolve)
    {
        if (!pass.asked || stage_ == Stage::Off) return false;
        if (pass.mode == Pass::Mode::None)
        {
            if (step.layer != kUNetDefs[0].layerIdx) return false;
            if (!Prepared(step)) { pass.asked = false; return false; }
            Context& c = contexts_[pass.context];
            if (c.state == Context::State::Checking) Judge(c);
            if (stage_ == Stage::Off) return false;
            const bool same = c.state != Context::State::New && step == c.steps[0];
            if (same && c.state == Context::State::Checking) { pass.asked = false; return false; }
            if (same && resolve(Bound::Input, pass.input))
            {
                pass.part = pass.sizeScale && PartReady(c, c.parts[pass.side], pass.sizeScale);
                pass.mode = Pass::Mode::Replacing;
                pass.next = 1;
                return true;
            }
            pass.mode = Pass::Mode::Watching;
        }
        return pass.mode == Pass::Mode::Watching ? Watch(pass, step, resolve) : Replace(pass, step, resolve);
    }

    // After a U-Net layer's Dispatch that wasn't left out: the twelfth of a watched Execute has the chain checked
    template <class Resolve>
    void After(Pass& pass, Resolve&& resolve)
    {
        if (pass.mode != Pass::Mode::Watching || pass.next != kUNetSteps) return;
        pass.mode = Pass::Mode::None;
        pass.asked = false;
        uint64_t skip = 0, output = 0;
        if (!resolve(Bound::Skip, skip) || !resolve(Bound::Output, output)) { Note(kNoteObject, "a descriptor of the last step can't be reached"); return; }
        uint32_t outW[kUNetSteps], outH[kUNetSteps];
        uint8_t layers[kUNetSteps];
        uint32_t w[kUNetSteps], h[kUNetSteps];
        for (uint32_t i = 0; i < kUNetSteps; ++i) { layers[i] = pass.steps[i].layer; w[i] = pass.steps[i].w; h[i] = pass.steps[i].h; }
        const auto valid = xefg_unet_chain::ValidateUNetChainDetailed(layers, w, h, outW, outH);
        if (!valid.ok)
        {
            Note(kNoteShape, std::string(xefg_unet_chain::UNetValidateReasonName(valid.reason)) + " at step " + std::to_string(valid.step) + ": " +
                std::to_string(valid.gotW) + "x" + std::to_string(valid.gotH) + ", expected " + std::to_string(valid.wantW) + "x" + std::to_string(valid.wantH));
            return;
        }
        Context& c = contexts_[pass.context];
        const Step& last = pass.steps[kUNetSteps - 1];
        const Plan plan = PlanOf(w[0], h[0], outW, outH, last.groupsX * kLastGroupW, last.groupsY * kLastGroupH);
        if (!Room(c, plan)) { Off("no memory for the chain, " + std::to_string((plan.bytes + WeightsOf(sm_).bytes) >> 20) + " MB"); return; }
        std::copy(std::begin(pass.steps), std::end(pass.steps), std::begin(c.steps));

        const Weights at = WeightsOf(sm_);
        const uint64_t tensors = gpu_.Address(c.tensors), weights = gpu_.Address(c.weights), answer = gpu_.Address(c.answer.on);
        const auto run = [this](const Launch& launch) { return Run(launch); };
        gpu_.Barrier();
        bool ok = true;
        for (uint32_t i = 0; ok && !c.packed && i < kUNetSteps; ++i)
            ok = Run(RepackWeightsLaunch(i, sm_, at, weights, pass.weights[i])) &&
                Run(RepackParamsLaunch(i, at, weights, pass.scale[i], pass.bias[i]));
        c.packed = ok;
        ok = ok && RunChain(c.plan, sm_, at, tensors, weights, pass.input, skip, run) &&
            Run(CheckStartLaunch(answer)) && Run(CheckLaunch(c.plan, tensors, output, answer));
        if (!ok) { Off("the driver refused a launch"); return; }
        c.answer.Asked();
        c.state = Context::State::Checking;
        gpu_.Log("\"state\":\"checking\",\"size\":\"" + SizeOf(c.plan) + "\",\"size_class\":" + std::to_string(c.plan.sizeClass) + ",\"mb\":" +
            std::to_string((c.plan.bytes + at.bytes) >> 20));
    }

    // Before the Dispatch of a flow net's first layer. True: leave it out, its kernel has it
    bool BeforeFirst(Pass& pass, const FirstLayer& layer, const FirstLaunch& launch)
    {
        First* first = FirstOf(pass, layer);
        if (!first || first->state == First::State::New) return false;
        if (first->state == First::State::Checking && !(pass.judged >> layer.net & 1u))
        {
            pass.judged |= 1u << layer.net;
            Judge(*first, layer);
        }
        if (first->state != First::State::Ready || !launch.SameSize(first->checked)) return false;
        if (gpu_.Launch(KernelOf(layer.kernel, kFirstWarps), launch.gridX, launch.gridY, layer.gridZ, &launch.params, sizeof(launch.params))) return true;
        FirstOff(layer, "the driver refused a launch");
        return false;
    }
    // After one that wasn't left out
    void AfterFirst(Pass& pass, const FirstLayer& layer, const FirstLaunch& launch)
    {
        First* first = FirstOf(pass, layer);
        if (!first || first->state == First::State::Checking || (first->state == First::State::Ready && launch.SameSize(first->checked))) return;
        bool made = false;
        if (!Make(kCheckStart, 1, made) || made || !Make(layer.kernel, kFirstWarps, made) || made) return;
        if (!first->answer.Make(gpu_, kCheckWords)) { FirstOff(layer, "no memory for its check"); return; }
        first->state = First::State::Checking;
        first->checked = launch;
        FirstLaunch check = launch;
        check.params.skip = gpu_.Address(first->answer.on);
        gpu_.Barrier();
        if (!Run(CheckStartLaunch(check.params.skip)) ||
            !gpu_.Launch(KernelOf(layer.kernel, kFirstWarps), check.gridX, check.gridY, layer.gridZ, &check.params, sizeof(check.params)))
        { FirstOff(layer, "the driver refused a launch"); return; }
        gpu_.Barrier();
        first->answer.Asked();
    }

    void End(Pass& pass)
    {
        // The Dispatches left out so far weren't made up for
        if (pass.mode == Pass::Mode::Replacing && pass.next < kUNetSteps) Off("an Execute ended inside the U-Net");
        pass = {};
    }

    // XeFG's contexts are gone, or the chain isn't wanted any more: its memory goes, what is known of the card stays
    void Forget()
    {
        for (auto& [context, c] : contexts_)
        {
            gpu_.Retire(std::move(c.tensors));
            RetireParts(c);
            for (auto& deep : c.deep) gpu_.Retire(std::move(deep.tensor));
            gpu_.Retire(std::move(c.weights));
            c.answer.Retire(gpu_);
        }
        contexts_.clear();
        for (auto& [of, first] : firsts_) first.answer.Retire(gpu_);
        firsts_.clear();
    }

    // For the menu
    std::string Status() const
    {
        if (stage_ == Stage::Off) return "off: " + why_;
        if (stage_ != Stage::Tested) return "starting";
        bool checking = false;
        for (const auto& [context, c] : contexts_)
        {
            if (c.state == Context::State::Ready) return "on (sm_" + std::to_string(sm_) + ")";
            checking = checking || c.state == Context::State::Checking;
        }
        return checking ? "checking" : "starting";
    }
    uint64_t Pictures() const { return pictures_; }
    // The last one's: XeFG's picture and the one the U-Net made. False: none yet
    bool Sizes(uint32_t& wholeW, uint32_t& wholeH, uint32_t& w, uint32_t& h) const
    {
        wholeW = sizes_[0]; wholeH = sizes_[1]; w = sizes_[2]; h = sizes_[3];
        return w != 0;
    }

private:
    enum class Stage : uint8_t { New, Testing, Tested, Off };
    // A group of the last step's program (3ed03daf) makes that many positions
    static constexpr uint32_t kLastGroupW = 16, kLastGroupH = 32;
    // Executes between a launch and the copy of its answer, so that neither hangs on how the two are ordered in one
    // command list, and until an answer that never comes is given up
    static constexpr uint32_t kApart = 3, kGiveUp = 900;
    static constexpr uint32_t kNoteObject = 1, kNoteShape = 2, kNoteOrder = 4;

    struct Answer
    {
        typename Gpu::Buffer on, back;
        uint32_t age = 0, seen = 0;
        bool asked = false, copied = false;

        bool Make(Gpu& gpu, uint32_t words)
        {
            Retire(gpu);
            return gpu.Create(words * 4ull, false, on) && gpu.Create(words * 4ull, true, back);
        }
        void Asked() { asked = true; copied = false; age = seen = 0; }
        void Retire(Gpu& gpu)
        {
            gpu.Retire(std::move(on));
            gpu.Retire(std::move(back));
            on = {};
            back = {};
            asked = copied = false;
            age = seen = 0;
        }
        // Once an Execute: the answer when it is there and has been for one Execute, so that all of it is
        template <class There>
        const uint32_t* Poll(Gpu& gpu, uint32_t words, const There& there)
        {
            ++age;
            if (!copied)
            {
                if (age >= kApart) { gpu.Copy(back, on, words * 4ull); copied = true; }
                return nullptr;
            }
            const uint32_t* w = gpu.Words(back);
            return w && there(w) && ++seen >= 2 ? w : nullptr;
        }
        bool Lost() const { return age > kGiveUp; }
    };
    struct Context
    {
        enum class State : uint8_t { New, Checking, Ready };
        State state = State::New;
        Plan plan;
        Step steps[kUNetSteps];        // the Dispatches it was checked for
        typename Gpu::Buffer tensors, weights;
        bool packed = false;
        Answer answer;
        // At a part of the size, once that was asked for: tensors stay, for the way back. The second is the side frames'
        struct Part
        {
            Plan plan;
            int32_t scale = 0;
            typename Gpu::Buffer tensors;
        } parts[2];
        // Of each place between two of the game's pictures, once DeepReuse was asked for
        struct Deep
        {
            uint32_t w = 0, h = 0;
            typename Gpu::Buffer tensor;
        } deep[xefg_deep_reuse::kPlaces];
    };

    struct First                       // a flow net's first layer, in one of XeFG's contexts
    {
        enum class State : uint8_t { New, Checking, Ready };
        State state = State::New;
        FirstLaunch checked;
        Answer answer;
    };
    First* FirstOf(const Pass& pass, const FirstLayer& layer)
    {
        return pass.wanted && stage_ == Stage::Tested && !firstOff_[layer.net] ? &firsts_[{pass.context, layer.net}] : nullptr;
    }
    void FirstOff(const FirstLayer& layer, const std::string& why)
    {
        firstOff_[layer.net] = true;
        gpu_.Log("\"state\":\"off\",\"kernel\":\"" + std::string(layer.kernel) + "\",\"reason\":\"" + why + "\"");
        for (auto& [of, first] : firsts_)
            if (of.second == layer.net) first.answer.Retire(gpu_);
    }
    void Judge(First& first, const FirstLayer& layer)
    {
        const uint32_t texels = FirstTexels(layer, first.checked);
        const uint32_t* answer = first.answer.Poll(gpu_, kCheckWords, [texels](const uint32_t* w) { return w[0] == texels; });
        if (!answer) { if (first.answer.Lost()) FirstOff(layer, "its check never answered"); return; }
        if (answer[1]) { FirstOff(layer, "its layer isn't XeFG's, " + std::to_string(answer[1]) + " of " + std::to_string(texels) + " texels"); return; }
        first.state = First::State::Ready;
        first.answer.Retire(gpu_);
        gpu_.Log("\"state\":\"active\",\"kernel\":\"" + std::string(layer.kernel) + "\",\"texels_compared\":" + std::to_string(texels));
    }

    static std::string SizeOf(const Plan& p)
    {
        return std::to_string(p.w) + "x" + std::to_string(p.h) + " to " + std::to_string(p.lastW) + "x" + std::to_string(p.lastH);
    }
    void Off(const std::string& why)
    {
        if (stage_ == Stage::Off) return;
        stage_ = Stage::Off;
        why_ = why;
        gpu_.Log("\"state\":\"off\",\"reason\":\"" + why + "\"");
        test_.Retire(gpu_);
        gpu_.Retire(std::move(testData_));
        Forget();
    }
    // Something that keeps this Execute with the layers' own kernels, once each
    void Note(uint32_t what, const std::string& text)
    {
        if (noted_ & what) return;
        noted_ |= what;
        gpu_.Log("\"state\":\"waiting\",\"reason\":\"" + text + "\"");
    }

    void* KernelOf(const char* name, uint32_t warps)
    {
        const auto found = kernels_.find({name, warps});
        return found == kernels_.end() ? nullptr : found->second;
    }
    // Makes one that isn't there. False: it can't be made
    bool Make(const char* name, uint32_t warps, bool& made)
    {
        if (KernelOf(name, warps)) return true;
        void* kernel = gpu_.Kernel(name, warps * 32);
        if (!kernel) { Off(std::string(name) + ": " + gpu_.Why()); return false; }
        kernels_[{name, warps}] = kernel;
        made = true;
        return true;
    }
    // Nothing after it in the list starts before it has written
    bool Run(const Launch& launch)
    {
        void* kernel = KernelOf(launch.kernel, launch.warps);
        if (!kernel || !gpu_.Launch(kernel, launch.gridX, launch.gridY, 1, launch.args, launch.count * 8)) return false;
        gpu_.Barrier();
        return true;
    }

    // Steps 1 and 2 at the top. True: the kernels for a picture of this size are there
    bool Prepared(const Step& step)
    {
        bool made = false;
        if (stage_ == Stage::New)
        {
            if (!Make(kSelfTestFill, 1, made) || !Make(kSelfTest, 1, made)) return false;
            if (!gpu_.Create(kSelfTestDataBytes, false, testData_) || !test_.Make(gpu_, kSelfTestWords)) { Off("no memory for the self-test"); return false; }
            const uint64_t data = gpu_.Address(testData_);
            gpu_.Barrier();
            if (!Run({kSelfTestFill, 1, 1, 1, 1, {data}}) || !Run({kSelfTest, 1, 1, 1, 2, {data, gpu_.Address(test_.on)}})) { Off("the driver refused the self-test"); return false; }
            test_.Asked();
            stage_ = Stage::Testing;
            return false;
        }
        if (stage_ == Stage::Testing)
        {
            const uint32_t* answer = test_.Poll(gpu_, kSelfTestWords, [](const uint32_t* w) { return SelfTestAnswered(w); });
            if (!answer) { if (test_.Lost()) Off("the self-test never answered"); return false; }
            if (!SelfTestPasses(answer, sm_)) { Off("the self-test's answer is wrong (sm_" + std::to_string(answer[128] & 0xFFFF) + ")"); return false; }
            stage_ = Stage::Tested;
            test_.Retire(gpu_);
            gpu_.Retire(std::move(testData_));
            gpu_.Log("\"state\":\"tested\",\"kernels\":\"sm_" + std::to_string(sm_) + "\"");
        }
        static constexpr std::pair<const char*, uint32_t> kHelpers[] = {{kIn, kHelperWarps}, {kUp, kHelperWarps}, {kUpTexture, kHelperWarps},
            {kOut, kHelperWarps}, {kCheck, kHelperWarps}, {kCheckStart, 1}, {kRepackW, kHelperWarps}, {kRepackP, 1}};
        for (const auto& [name, warps] : kHelpers)
            if (!Make(name, warps, made) || made) return false;
        const int sizeClass = xefg_unet_chain::UNetSizeClass(step.w, step.h);
        for (uint32_t i = 0; i < kUNetSteps; ++i)
        {
            const Pick pick = PickOf(FamilyOf(sm_), i, sizeClass);
            if (!Make(kVariants[pick.variant].kernel, pick.warps, made) || made) return false;
        }
        return true;
    }

    void RetireParts(Context& c)
    {
        for (auto& part : c.parts)
        {
            gpu_.Retire(std::move(part.tensors));
            part = {};
        }
    }

    // Whether the U-Net can run at a part of the size in this Execute. Makes what is missing, one kernel an Execute; what can't be had
    // leaves it whole for the session
    bool PartReady(Context& c, typename Context::Part& part, int32_t scale)
    {
        if (partOff_) return false;
        const auto off = [this](const std::string& why)
        {
            partOff_ = true;
            gpu_.Log("\"state\":\"whole\",\"reason\":\"" + why + "\"");
            for (auto& [context, other] : contexts_) RetireParts(other);
            return false;
        };
        if (part.scale != scale)
        {
            gpu_.Retire(std::move(part.tensors));
            part = {};
            if (!PartPlanOf(c.plan, scale, part.plan)) return off("this size has no part of it");
        }
        std::pair<const char*, uint32_t> needed[2 + kUNetSteps] = {{kInPart, kHelperWarps}, {kOutPart, kHelperWarps}};
        for (uint32_t i = 0; i < kUNetSteps; ++i)
        {
            const Pick pick = PickOf(FamilyOf(sm_), i, part.plan.sizeClass);
            needed[2 + i] = {kVariants[pick.variant].kernel, pick.warps};
        }
        for (const auto& [name, warps] : needed)
        {
            if (KernelOf(name, warps)) continue;
            void* const kernel = gpu_.Kernel(name, warps * 32);
            if (!kernel) return off(std::string(name) + ": " + gpu_.Why());
            kernels_[{name, warps}] = kernel;
            return false;
        }
        if (!part.tensors)
        {
            if (!gpu_.Create(part.plan.bytes, false, part.tensors)) return off("no memory for it, " + std::to_string(part.plan.bytes >> 20) + " MB");
            part.scale = scale;
            gpu_.Log("\"state\":\"part\",\"size\":\"" + SizeOf(part.plan) + "\",\"of\":\"" + SizeOf(c.plan) + "\",\"mb\":" + std::to_string(part.plan.bytes >> 20));
        }
        return true;
    }

    // Where the U-Net's inner layers go, or lie from an earlier picture. Without memory for it they run as ever
    uint64_t DeepTensor(Context& c, const Plan& plan, xefg_deep_reuse::Layers& deep)
    {
        if (!deep.place) return 0;
        auto& d = c.deep[deep.place - 1];
        const Tensor& like = plan.out[xefg_deep_reuse::kLast];
        if (!d.tensor || d.w != like.w || d.h != like.h)
        {
            gpu_.Retire(std::move(d.tensor));
            d = {};
            deep.taken = false; // there's nothing in a new one
            if (!gpu_.Create(Aligned(uint64_t(like.padded) * like.rows * like.channels + kTail), false, d.tensor)) { deep = {}; return 0; }
            d.w = like.w; d.h = like.h;
        }
        return gpu_.Address(d.tensor);
    }

    // Tensors for the plan and, the first time, the weights
    bool Room(Context& c, const Plan& plan)
    {
        RetireParts(c);
        // The halos have to be 0, so another layout starts in new memory
        gpu_.Retire(std::move(c.tensors));
        c.tensors = {};
        c.plan = plan;
        c.state = Context::State::New;
        if (!gpu_.Create(plan.bytes, false, c.tensors)) return false;
        if (!c.packed)
        {
            gpu_.Retire(std::move(c.weights));
            c.weights = {};
            if (!gpu_.Create(WeightsOf(sm_).bytes, false, c.weights)) return false;
        }
        return c.answer.Make(gpu_, kCheckWords);
    }

    void Judge(Context& c)
    {
        const uint32_t texels = c.plan.storeW * c.plan.storeH;
        const uint32_t* answer = c.answer.Poll(gpu_, kCheckWords, [texels](const uint32_t* w) { return w[0] == texels; });
        if (!answer) { if (c.answer.Lost()) Off("the check never answered"); return; }
        if (answer[1])
        {
            Off("its picture isn't the layers', " + std::to_string(answer[1]) + " of " + std::to_string(texels) + " texels, the first at " +
                std::to_string(answer[2] & 0xFFFF) + "," + std::to_string(answer[2] >> 16) + ", " + SizeOf(c.plan));
            return;
        }
        c.state = Context::State::Ready;
        c.answer.Retire(gpu_);
        gpu_.Log("\"state\":\"active\",\"size\":\"" + SizeOf(c.plan) + "\",\"texels_compared\":" + std::to_string(texels));
    }

    template <class Resolve>
    bool Watch(Pass& pass, const Step& step, Resolve&& resolve)
    {
        const uint32_t i = pass.next;
        const char* why = nullptr;
        if (i >= kUNetSteps || step.layer != kUNetDefs[i].layerIdx) why = "is another layer";
        else if (!step.w || !step.h) why = "has no size";
        else if (!resolve(Bound::Weights, pass.weights[i]) || !resolve(Bound::Scale, pass.scale[i]) || !resolve(Bound::Bias, pass.bias[i]) ||
            (i == 0 && !resolve(Bound::Input, pass.input)))
            why = "has a descriptor that can't be reached";
        if (why)
        {
            Note(kNoteOrder, "step " + std::to_string(i) + " " + why);
            pass.mode = Pass::Mode::None;
            pass.asked = false;
            return false;
        }
        pass.steps[i] = step;
        ++pass.next;
        return false;
    }

    template <class Resolve>
    bool Replace(Pass& pass, const Step& step, Resolve&& resolve)
    {
        const uint32_t i = pass.next;
        const auto found = contexts_.find(pass.context);
        if (found == contexts_.end() || i >= kUNetSteps || !(step == found->second.steps[i]))
        {
            // The steps before it are missing in this one picture
            pass = {};
            Off("step " + std::to_string(i) + " isn't what it was");
            return false;
        }
        ++pass.next;
        if (pass.next < kUNetSteps) return true;
        Context& c = found->second;
        uint64_t skip = 0, output = 0;
        const Plan& plan = pass.part ? c.parts[pass.side].plan : c.plan;
        const uint64_t tensors = gpu_.Address(pass.part ? c.parts[pass.side].tensors : c.tensors);
        xefg_deep_reuse::Layers deep = pass.deep ? pass.deep(plan.w, plan.h) : xefg_deep_reuse::Layers{};
        const uint64_t deepTensor = DeepTensor(c, plan, deep);
        gpu_.Barrier();
        const bool ok = resolve(Bound::Skip, skip) && resolve(Bound::Output, output) &&
            RunChain(plan, sm_, WeightsOf(sm_), tensors, gpu_.Address(c.weights), pass.input, skip, [this](const Launch& launch) { return Run(launch); },
                deep, deepTensor) &&
            Run(OutLaunch(plan, tensors, output));
        const uint32_t sizes[4] = {c.plan.lastW, c.plan.lastH, plan.lastW, plan.lastH};
        pass = {};
        if (!ok) { Off("a launch or a descriptor failed"); return false; }
        ++pictures_;
        std::copy(std::begin(sizes), std::end(sizes), std::begin(sizes_));
        return true;
    }

    Gpu& gpu_;
    Stage stage_ = Stage::New;
    std::string why_;
    uint32_t sm_ = 0;
    uint32_t noted_ = 0;
    uint64_t pictures_ = 0;
    uint32_t sizes_[4]{};
    bool partOff_ = false;
    std::map<std::pair<std::string, uint32_t>, void*> kernels_;
    std::map<uintptr_t, Context> contexts_;
    std::map<std::pair<uintptr_t, uint8_t>, First> firsts_;
    bool firstOff_[kFlowNets]{};
    typename Gpu::Buffer testData_;
    Answer test_;
};
}
