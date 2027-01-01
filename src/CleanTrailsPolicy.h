// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "MvEdgeFixPolicy.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

// What the shaders of CleanTrails take, on Direct3D 12 (CleanTrails.cpp) and on Vulkan (vulkan/shaders/xefg_clean_trails.comp)
namespace CleanTrailsPolicy
{
	struct Side
	{
		uint32_t vectorBase[2], vectorSize[2], depthBase[2];
		float vectorScale[2]; // of a vector, in pixels of the picture
	};
	struct Constants
	{
		uint32_t size[2];
		Side now, before;
		float nearness[2]; // x + y * depth is 1 / distance, in some unit
		float time;
		uint32_t tile, parts; // parts: kWhole, kVectorsThen
	};
	static_assert(sizeof(Constants) == 23u * 4u);
	constexpr uint32_t kWhole = 1u;       // there are pictures without interface
	constexpr uint32_t kVectorsThen = 2u; // the earlier frame's motion vectors are there, too
	constexpr uint32_t kColored = 4u;     // to look at: what is mended is red behind something that moves and blue at the picture's edges, and yellow where the game's vectors are wrong
	constexpr uint32_t kHalf = 8u;        // and only the right half is mended

	// What GhostBusterShow stands for: 0: nothing, 1: in color, 2: half of the picture
	constexpr uint32_t ShownParts(int32_t show) noexcept { return show == 1 ? kColored : show == 2 ? kHalf : 0u; }

	// Eight pixels at 540 lines, more with more of them: a trail is as much longer
	constexpr uint32_t TileOf(uint32_t height) noexcept
	{
		return 8u * std::clamp((height + 270u) / 540u, 1u, 8u);
	}

	// What the passes tell each other: two sets of four words for each tile
	constexpr uint64_t WordsBytes(uint32_t width, uint32_t height) noexcept
	{
		const uint32_t tile = TileOf(height);
		return uint64_t{ (width + tile - 1u) / tile } * ((height + tile - 1u) / tile) * 2u * 16u;
	}

	// And four behind them: how often the game's vectors were held against the pictures, and didn't fit
	constexpr uint64_t BufferBytes(uint32_t width, uint32_t height) noexcept { return WordsBytes(width, height) + 16u; }

	// scale: of a vector, in pixels of the motion vectors
	inline Side SideOf(const uint32_t (&vectorBase)[2], const uint32_t (&vectorSize)[2], const uint32_t (&depthBase)[2], const float (&scale)[2], uint32_t width, uint32_t height) noexcept
	{
		return { { vectorBase[0], vectorBase[1] }, { vectorSize[0], vectorSize[1] }, { depthBase[0], depthBase[1] },
			{ scale[0] * static_cast<float>(width) / static_cast<float>(vectorSize[0]), scale[1] * static_cast<float>(height) / static_cast<float>(vectorSize[1]) } };
	}

	inline Constants Make(uint32_t width, uint32_t height, const Side& now, const Side& before, bool inverted, float nearPlane, float farPlane, uint32_t parts, float time) noexcept
	{
		const auto planes = MvEdgeFixPolicy::ResolvePlanesForMeters(nearPlane, farPlane);
		const float end = planes.farPlane > 1e6f || planes.farPlane <= planes.nearPlane ? 0.0f : planes.nearPlane / (planes.farPlane - planes.nearPlane); // of the farthest
		return { { width, height }, now, before, { inverted ? end : 1.0f + end, inverted ? 1.0f : -1.0f }, time, TileOf(height), parts };
	}

	// Where the scene ends, with 1 for where it begins, by a projection of either hand (row major). 0: it has no end, or the projection isn't of such a depth
	inline float FarOf(const float (&projection)[16], bool inverted) noexcept
	{
		// 1 / distance = (depth * [11] - [10]) / [14]
		const float slope = projection[11] / projection[14], start = -projection[10] / projection[14];
		if (!std::isfinite(slope) || !std::isfinite(start) || slope == 0.0f)
			return 0.0f;
		const float sign = start + 0.5f * slope < 0.0f ? -1.0f : 1.0f; // what is seen is before the camera
		if ((slope * sign > 0.0f) != inverted)
			return 0.0f;
		const float end = start * sign / std::abs(slope) - (inverted ? 0.0f : 1.0f);
		return end > 1e-7f && end < 1.0f ? 1.0f + 1.0f / end : 0.0f;
	}
} // namespace CleanTrailsPolicy
