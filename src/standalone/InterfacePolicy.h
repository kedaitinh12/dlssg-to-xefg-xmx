#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Where a game's interface begins, for an API in which nothing says so (front/D3d9Front.cpp): among the draws onto the finished picture, it is the
// first that is blended over it and doesn't look at the depth, behind the last one that isn't such a draw. A game may lay something over the whole
// picture that way first, a tint or a glow. So the picture from before the draw and the finished one are compared, in a grid of cells: an
// interface covers a part, and stays where it is. Where that isn't so, the draw behind it is tried.

#include <algorithm>
#include <bitset>
#include <cstdint>

namespace xemfg_standalone
{

class InterfaceRule
{
public:
	static constexpr uint32_t kAcross = 64u, kDown = 36u;
	using Cells = std::bitset<kAcross * kDown>; // where the two pictures differ

	// Before a draw onto the picture. over: it is blended and doesn't look at the depth. True: keep a copy of the picture as it is now
	bool Draw(bool over) noexcept
	{
		if (gaveUp)
			return false;
		if (!over)
		{
			run = 0u;
			kept = false;
			return false;
		}
		const bool here = run++ == skip && copies < kMostCopies;
		if (here)
		{
			++copies;
			kept = true;
		}
		return here;
	}

	// The picture is finished. True: the last copy is from before its interface, as far as this knows
	bool Shown() noexcept
	{
		const bool had = kept;
		run = copies = 0u;
		kept = false;
		return had;
	}

	// How the copy and the finished picture differed, a few pictures later
	void Compared(const Cells& differ) noexcept
	{
		const auto many = static_cast<uint32_t>(differ.count());
		const auto both = static_cast<uint32_t>((differ & last).count()), either = static_cast<uint32_t>((differ | last).count());
		const bool stays = either < 8u || 2u * both >= either;
		last = differ;
		if (many * 4u <= kAcross * kDown && stays)
		{
			bad = 0u;
			good = (std::min)(good + 1u, kSure);
			return;
		}
		good = 0u;
		// A pause menu covers everything for a while, which says nothing about where the interface begins once that is known
		if (++bad < (known ? kLong : kSure))
			return;
		bad = 0u;
		known = false;
		last.reset();
		gaveUp = ++skip > kMostSkips;
	}

	// The copies can go to the generator
	bool Sure() noexcept
	{
		known |= good == kSure;
		return good == kSure;
	}
	bool GaveUp() const noexcept { return gaveUp; }
	uint32_t Skipped() const noexcept { return skip; }

private:
	static constexpr uint32_t kSure = 8u, kLong = 600u, kMostSkips = 8u, kMostCopies = 4u;
	Cells last;
	uint32_t run = 0u, skip = 0u, copies = 0u, good = 0u, bad = 0u;
	bool kept = false, known = false, gaveUp = false;
};

} // namespace xemfg_standalone
