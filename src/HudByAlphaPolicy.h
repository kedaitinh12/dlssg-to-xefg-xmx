// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>

// The alpha that the shown picture has where there's no interface, by how many pixels have each of its 256: the one that most of the frame has, if
// some of the rest has more. After FrameGenerator::ReadAlpha of dlssg-to-xefg by FakeMichau (commit 6ecb166, GPL-3.0)
class HudAlphaBase
{
public:
	// counts: what the GPU counted since ever, which it may be writing. What came since the last look is the difference. True if it's another one now
	bool Look(const volatile uint32_t* counts) noexcept
	{
		uint32_t added[256], total = 0u, most = 0u, above = 0u;
		for (uint32_t i = 0u; i < 256u; ++i)
		{
			const uint32_t count = counts[i];
			added[i] = count - seen_[i];
			seen_[i] = count;
			total += added[i];
			if (added[i] > added[most])
				most = i;
		}
		if (!total) // the GPU hasn't counted a frame since
			return false;
		for (uint32_t i = most + 1u; i < 256u; ++i)
			above += added[i];
		share_ = static_cast<float>(above) / static_cast<float>(total);
		// The scene's brightness, or the same everywhere: it tells nothing. Twice in a row, as the counts may be half written
		const int32_t found = uint64_t{ added[most] } * 10u >= uint64_t{ total } * 3u && uint64_t{ above } * 2000u >= total ? static_cast<int32_t>(most) : -1;
		agreed_ = found == found_ ? agreed_ + 1u : 1u;
		found_ = found;
		if (agreed_ < 2u || found == base_)
			return false;
		base_ = found;
		return true;
	}

	int32_t Base() const noexcept { return base_; } // -1: it doesn't tell the interface, or not yet
	float Share() const noexcept { return share_; } // of the frame that has more

private:
	uint32_t seen_[256]{};
	int32_t base_ = -1, found_ = -1;
	uint32_t agreed_ = 0u;
	float share_ = 0.0f;
};
