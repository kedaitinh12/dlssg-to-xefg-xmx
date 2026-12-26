// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <atomic>
#include <cstdint>

// The shadow of a car that the camera follows stands still on the screen while the road goes through under it, and the motion vectors there are the
// road's. So one of the two moved frames has the shadow's edge already where the other one hasn't, and a generated frame has it twice. Sharper motion's
// passes (DeltaSharpQuads) look at how bright it is there in the two unmoved frames, which have the shadow where it belongs, by a word that is 0 for no.
// The idea to look at the unmoved ones is Vodka's; nothing here is from its patch.
namespace StillShadows
{
	inline std::atomic_bool gOn{ false };        // StillShadows of the ini and the menu
	inline std::atomic_bool gSuspended{ false }; // the A/B measurement's side without it

	// For a pass's constants
	inline uint32_t Word() noexcept
	{
		return gOn.load(std::memory_order_relaxed) && !gSuspended.load(std::memory_order_relaxed) ? 1u : 0u;
	}
}
