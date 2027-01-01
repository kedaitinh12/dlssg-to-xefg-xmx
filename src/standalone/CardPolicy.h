#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Which graphics card makes the frames (FramesOn in the ini), for a computer that has more than one.

#include <cstddef>
#include <cstdint>

namespace xemfg_standalone
{

enum class FramesOn : uint32_t
{
	Game = 0,    // where the game draws
	Display = 1, // where the display is connected, so that no frame has to come back
	Other = 2,   // another one than the game's
};

struct CardHere
{
	uint64_t luid = 0u;
	uint64_t memory = 0u;  // of its own
	bool software = false; // Windows' own renderer
};

inline constexpr size_t kGamesCard = static_cast<size_t>(-1);

// Its place in cards, or kGamesCard. display: the card that the display is connected to, 0 when that isn't known. Of several others it is the display's, or the one
// with the most memory. Windows' software renderer is never taken: a game that runs without a graphics card has none for the frames either
inline size_t ChooseCard(const CardHere* cards, size_t count, uint64_t game, uint64_t display, FramesOn wanted) noexcept
{
	size_t best = kGamesCard;
	for (size_t i = 0u; i < count && wanted != FramesOn::Game; ++i)
	{
		const CardHere& c = cards[i];
		if (c.software || c.luid == game)
			continue;
		if (display != 0u && c.luid == display)
			return i;
		if (wanted == FramesOn::Other && (best == kGamesCard || c.memory > cards[best].memory))
			best = i;
	}
	return best;
}

} // namespace xemfg_standalone
