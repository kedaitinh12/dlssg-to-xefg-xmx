#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// "Finer optical flow": XeFG's networks look for the motion between two pictures at half of their size instead of a quarter. That is a setting
// of XeFG's own Execute, xefgd_exec_params_t::networkScales: 0 is the quarter, every other value the half (tools/XeFgGraphProbe --scales, with
// libxess_fg.dll 1.3.1). Only model 18 goes by it: model 16 makes the same picture with either (tests/end_to_end). No Windows types here: the
// tests use it too.

#include <atomic>
#include <cstdint>

namespace FineFlow
{

inline constexpr int32_t kModel = 18;
inline std::atomic<int32_t> gModel{ 0 };      // the one that ran last, 0 for none yet
inline std::atomic<bool> gSuspended{ false }; // by the in-game measurement, which takes turns with and without
inline std::atomic<uint64_t> gPairs{ 0u };    // of the game's frames that were made with it

inline uint32_t Scales(bool wanted, int32_t model) noexcept
{
	gModel.store(model, std::memory_order_relaxed);
	if (!wanted || model != kModel || gSuspended.load(std::memory_order_relaxed))
		return 0u;
	gPairs.fetch_add(1u, std::memory_order_relaxed);
	return 1u;
}

// The later frames of a pair are made from what its first one has left, so they get the same whatever the menu says by then
class OfPair
{
public:
	uint32_t For(uint32_t firstFrameIndex, bool wanted, int32_t model) noexcept
	{
		if (firstFrameIndex == 0u)
			scales = Scales(wanted, model);
		return scales;
	}

private:
	uint32_t scales = 0u;
};

} // namespace FineFlow
