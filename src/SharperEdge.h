// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <atomic>
#include <cstdint>

// Near the picture's edge XeFG drops a motion vector for more and more pixels, by a pattern of 32 x 32 thresholds: where the scene goes fast that
// breaks it into specks and softens it. With this only a vector that points past the edge is dropped, as in FakeMichau's dlssg-to-xefg ("Sharper edge",
// commit 879481c, GPL-3.0, see NOTICE.md). Here the pattern has its lowest step everywhere then, so the passes stay as they are: DirectX 12's go by a word
// that is 0 for no, Vulkan's get another texture. The passes of the mod's that read the motion map, not XeFG's own.
namespace SharperEdge
{
	inline constexpr float kLeast = 1.0f / 255.0f; // as in DeltaMotionMap.hlsli
	inline std::atomic_bool gOn{ true };           // SharperEdge of the ini and the menu

	// For a pass's constants
	inline uint32_t Word() noexcept
	{
		return gOn.load(std::memory_order_relaxed) ? 1u : 0u;
	}
}
