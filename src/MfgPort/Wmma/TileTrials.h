#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// RDNA 3 has two sets of kernels for model 16's U-Net chain, which write the same bytes: one in the tiles that were picked on RDNA 4, and one in small tiles
// (amd_ext_rdna3_small, see tools/GenerateXeFgUNetChain.ps1). Which is quicker isn't known beforehand, so the two take turns in the game (KernelTrialPolicy.h), for each
// size of the U-Net by itself: with smaller side frames there are two of them in turns. No Windows types, for tests/vulkan_runtime/policy_test.cpp.

#include "../KernelTrialPolicy.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace xefg_unet_chain
{

class TileTrials
{
public:
    enum class Mode : uint8_t
    {
        Off,
        Timed,
        Always, // small tiles whatever the clock says, for a comparison
    };
    struct Turn
    {
        bool inSmall = false; // not "small": Windows has a macro of that name
        uint32_t tag = 0u; // for KernelTimes, 0: it isn't timed
    };
    static constexpr uint32_t kSizes = 4u;

    void Reset(Mode mode) noexcept { *this = {}, mode_ = mode; }
    Mode Is() const noexcept { return mode_; }

    // timed: false for a picture that has other work than the others of its size, as with the inner layers left out. It runs on what has won so far
    Turn Next(uint32_t width, uint32_t height, bool timed) noexcept
    {
        if (mode_ != Mode::Timed)
            return { mode_ == Mode::Always, 0u };
        const uint64_t size = uint64_t{ width } << 32u | height;
        uint32_t at = 0u;
        while (at < used_ && sizes_[at].size != size)
            ++at;
        if (at == used_)
        {
            if (used_ == kSizes) // a game that changes its size all the time begins anew
                used_ = 0u, at = 0u;
            sizes_[used_++].size = size;
            sizes_[at].trial.For(++trials_);
        }
        auto& trial = sizes_[at].trial;
        if (!timed)
            return { trial.Is() == State::Fast, 0u };
        const auto turn = trial.Next();
        // The card gives no times: the set that has been there longer
        if (trial.Is() == State::NoTimes)
            return {};
        if (turn.tag == 0u)
            return { turn.fast, 0u };
        for (Waiting& w : waiting_)
            if (w.tag == 0u)
            {
                if (++last_ == 0u)
                    last_ = 1u;
                w = { last_, turn.tag, at };
                return { turn.fast, last_ };
            }
        trial.Took(turn.tag, 0.0);
        return { turn.fast, 0u };
    }

    // KernelTimes' time of a turn, 0: there is none. True: this one settled it, and Settled says what
    bool Took(uint32_t tag, double seconds) noexcept
    {
        for (Waiting& w : waiting_)
            if (w.tag == tag && tag != 0u)
            {
                auto& s = sizes_[w.at];
                const bool was = s.trial.Is() == State::Running;
                s.trial.Took(w.turn, seconds);
                w = {};
                settled_ = &s - sizes_.data();
                return was && s.trial.Is() != State::Running;
            }
        return false;
    }
    struct Result
    {
        uint32_t width = 0u, height = 0u;
        bool inSmall = false, times = false;
        double gain = 0.0; // 0.1: small tiles take a tenth less
    };
    Result Settled() const noexcept
    {
        const auto& s = sizes_[static_cast<size_t>(settled_)];
        return { static_cast<uint32_t>(s.size >> 32u), static_cast<uint32_t>(s.size), s.trial.Is() == State::Fast, s.trial.Is() != State::NoTimes, s.trial.Gain() };
    }

private:
    using State = xefg_dp4a_perf::KernelTrial::State;
    struct Size
    {
        uint64_t size = 0u;
        xefg_dp4a_perf::KernelTrial trial;
    };
    struct Waiting
    {
        uint32_t tag = 0u, turn = 0u, at = 0u;
    };
    Mode mode_ = Mode::Off;
    std::array<Size, kSizes> sizes_{};
    std::array<Waiting, 64> waiting_{}; // more than KernelTimes' places
    uint32_t used_ = 0u, last_ = 0u;
    uint64_t trials_ = 0u;
    std::ptrdiff_t settled_ = 0;
};

} // namespace xefg_unet_chain
