#pragma once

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

    struct Replacement
    {
        bool hasMap = false;
        BarrierT preMapBarrier{};
        DispatchT motionMap{};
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
        if (rep.hasMap) {
            sink.EmitBarrier(rep.preMapBarrier);
            sink.EmitDispatch(rep.motionMap);
            sink.EmitBarrier(rep.postMapBarrier);
        }
        sink.EmitDispatch(rep.warp);
        for (size_t i = 1; i < emitBuf_.size(); ++i) {
            if (emitBuf_[i].kind == StepKind::Dispatch)
                sink.EmitDispatch(emitBuf_[i].dispatch);
            else
                sink.EmitBarrier(emitBuf_[i].barrier);
        }
        sink.EmitDispatch(rep.compose);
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
