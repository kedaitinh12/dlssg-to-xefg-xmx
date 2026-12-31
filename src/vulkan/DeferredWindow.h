#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace xvk {

// Bounded, reusable deferred-recording window for W1c OpticalCompose.
// Pure C++ (no Vulkan/Windows dependencies) so it can be unit-tested and fuzzed on Linux.
//
// Invariants:
// - Step 0 in an Open window is always the candidate warp dispatch passed to Open().
// - Capacity is kMaxSteps (128): Open() occupies slot 0; up to 127 subsequent Push() calls succeed.
// - Flush() and Commit() transition state_ to Closed *before* invoking the sink, and emit from a
//   separate pre-reserved scratch buffer so re-entrant sink callbacks cannot corrupt in-flight iteration.
// - No heap allocation per frame after the first Open() (both buffers reserve kMaxSteps once).
template <class DispatchT, class BarrierT>
class DeferredWindow
{
public:
    static constexpr size_t kMaxSteps = 128;

    enum class State : uint8_t { Closed, Open };
    enum class StepKind : uint8_t { Dispatch, Barrier };

    struct Step
    {
        StepKind kind = StepKind::Dispatch;
        DispatchT dispatch{};
        BarrierT barrier{};
    };

    // Cleaner UI's passes and compositions, which only go with the motion map. The mask needs no more than the map does and runs next to it,
    // and so do the pass that finds the interface by the game's picture without it, whose counts are copied for the CPU once it's done, and the
    // ones that copy the frames for a picture without interface to be made of.
    // Each of the other passes needs the one before, and runs next to a dispatch of the window. The compositions take the place of
    // Replacement::compose: each has tiles of its own, so they run next to each other.
    struct HudPasses
    {
        bool hasMask = false;
        DispatchT mask{};
        bool hasBare = false;
        DispatchT bare{};
        uint32_t frameCount = 0;
        std::array<DispatchT, 2> frames{};
        uint32_t passCount = 0;
        std::array<DispatchT, 7> passes{};
        uint32_t composeCount = 0;
        std::array<DispatchT, 6> compositions{};
        BarrierT between{}; // before each pass after the first, before the compositions, and before `shown`
        bool hasShown = false;
        DispatchT shown{}; // colors over what is taken for interface (InterfaceShown.h)
    };

    struct Replacement
    {
        bool hasMap = false;
        const HudPasses* hud = nullptr;
        BarrierT preMapBarrier{};
        DispatchT motionMap{};
        bool hasFlowMap = false; // next to it: neither needs the other
        DispatchT flowMap{};
        BarrierT postMapBarrier{};
        DispatchT warp{};
        DispatchT compose{};
    };

    DeferredWindow() = default;

    State state() const noexcept { return state_; }
    bool IsOpen() const noexcept { return state_ == State::Open; }
    size_t Size() const noexcept { return steps_.size(); }
    bool Empty() const noexcept { return steps_.empty(); }

    const DispatchT& WarpDispatch() const noexcept { return steps_[0].dispatch; }

    bool Open(DispatchT warp)
    {
        if (state_ != State::Closed) return false;
        // At the first window, not in the constructor: a step is ~7 KB and most lists never open one
        steps_.reserve(kMaxSteps);
        emitBuf_.reserve(kMaxSteps);
        steps_.clear();
        Step s{};
        s.kind = StepKind::Dispatch;
        s.dispatch = std::move(warp);
        steps_.push_back(std::move(s));
        state_ = State::Open;
        return true;
    }

    bool Push(DispatchT dispatch)
    {
        if (state_ != State::Open || steps_.size() >= kMaxSteps) return false;
        Step s{};
        s.kind = StepKind::Dispatch;
        s.dispatch = std::move(dispatch);
        steps_.push_back(std::move(s));
        return true;
    }

    bool Push(BarrierT barrier)
    {
        if (state_ != State::Open || steps_.size() >= kMaxSteps) return false;
        Step s{};
        s.kind = StepKind::Barrier;
        s.barrier = std::move(barrier);
        steps_.push_back(std::move(s));
        return true;
    }

    template <class Sink>
    void Flush(Sink& sink)
    {
        if (state_ != State::Open) return;
        state_ = State::Closed;
        emitBuf_.clear();
        emitBuf_.swap(steps_);
        for (size_t i = 0; i < emitBuf_.size(); ++i) {
            if (emitBuf_[i].kind == StepKind::Dispatch)
                sink.EmitDispatch(emitBuf_[i].dispatch);
            else
                sink.EmitBarrier(emitBuf_[i].barrier);
        }
        emitBuf_.clear();
    }

    template <class Sink>
    void Commit(Sink& sink, const Replacement& rep)
    {
        if (state_ != State::Open) return;
        state_ = State::Closed;
        emitBuf_.clear();
        emitBuf_.swap(steps_);
        const HudPasses* const hud = rep.hasMap ? rep.hud : nullptr;
        if (rep.hasMap) {
            sink.EmitBarrier(rep.preMapBarrier);
            if (hud) sink.EmitHudStart();
            sink.EmitDispatch(rep.motionMap);
            if (rep.hasFlowMap) sink.EmitDispatch(rep.flowMap);
            if (hud && hud->hasMask) sink.EmitDispatch(hud->mask);
            if (hud && hud->hasBare) sink.EmitDispatch(hud->bare);
            for (uint32_t i = 0; hud && i < hud->frameCount; ++i) sink.EmitDispatch(hud->frames[i]);
            sink.EmitBarrier(rep.postMapBarrier);
            if (hud && hud->hasBare) sink.EmitHudCounts();
        }
        uint32_t passes = 0;
        bool waited = true; // a barrier of the window's since the last pass: the next one waits for what is waited for anyway
        const auto pass = [&] {
            if (passes) sink.EmitBarrier(hud->between);
            sink.EmitDispatch(hud->passes[passes++]);
            waited = false;
        };
        const auto left = [&] { return hud && passes < hud->passCount; };
        if (left()) pass();
        sink.EmitDispatch(rep.warp);
        for (size_t i = 1; i < emitBuf_.size(); ++i) {
            if (emitBuf_[i].kind == StepKind::Dispatch) {
                if (waited && left()) pass();
                sink.EmitDispatch(emitBuf_[i].dispatch);
            } else {
                sink.EmitBarrier(emitBuf_[i].barrier);
                waited = true;
            }
        }
        while (left()) pass();
        if (hud) {
            sink.EmitBarrier(hud->between);
            for (uint32_t i = 0; i < hud->composeCount; ++i) sink.EmitDispatch(hud->compositions[i]);
            if (hud->hasShown) {
                sink.EmitBarrier(hud->between);
                sink.EmitDispatch(hud->shown);
            }
        } else {
            sink.EmitDispatch(rep.compose);
        }
        emitBuf_.clear();
    }

    void Discard() noexcept
    {
        steps_.clear();
        state_ = State::Closed;
    }

private:
    State state_ = State::Closed;
    std::vector<Step> steps_;
    std::vector<Step> emitBuf_;
};

} // namespace xvk
