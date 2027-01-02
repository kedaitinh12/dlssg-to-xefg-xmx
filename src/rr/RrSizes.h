// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cstdint>

// How large a game's pictures are for DLSS Ray Reconstruction. It says so once, when it makes the feature, and again with each picture, and the two don't
// always agree: Crimson Desert says 2258x1270 and then draws 2272x1280, and with dynamic resolution a picture can be larger than any before it. What counts
// is the picture's own word, as long as the game's textures have room for it. What is made here grows with it. Without Windows, for the tests.
namespace rr
{

struct Size
{
	uint32_t width = 0u, height = 0u;
	bool operator==(const Size& o) const noexcept { return width == o.width && height == o.height; }
};

// What a game says when it makes the feature
struct Said
{
	Size drawn, out;
	bool turned = false; // the other way round than they belong
};

// Some games give the screen's size as the one that they draw in, and the other way round: what DLSS's settings are asked with and answer with lies in the
// same parameters, and goes on to the feature as it is. The screen's is never the smaller one
inline Said SizesOf(uint32_t width, uint32_t height, uint32_t outWidth, uint32_t outHeight) noexcept
{
	Said s;
	s.drawn = { (std::min)(width, outWidth), (std::min)(height, outHeight) };
	s.out = { (std::max)(width, outWidth), (std::max)(height, outHeight) };
	s.turned = s.drawn.width != width || s.drawn.height != height;
	return s;
}
inline bool CanBe(const Said& s) noexcept { return s.drawn.width >= 8u && s.drawn.height >= 8u && s.out.width <= 16384u && s.out.height <= 16384u; }

// A game that rounds up what it draws to whole blocks has a few points more than the screen when it draws in the screen's size
inline constexpr uint32_t kRounded = 32u;

// What of a picture is taken. false: it is larger than the output, and nothing here makes a picture smaller
inline bool Take(Size drawn, Size out, Size& taken) noexcept
{
	if (drawn.width >= out.width + kRounded || drawn.height >= out.height + kRounded)
		return false;
	taken = { (std::min)(drawn.width, out.width), (std::min)(drawn.height, out.height) };
	return true;
}

// The pictures that there is room for
struct Room
{
	Size has;
	uint32_t grown = 0u; // how often

	bool Takes(Size s) const noexcept { return s.width <= has.width && s.height <= has.height; }
	// For a picture that doesn't fit. A game that only says it wrong needs no more than this one. One that goes on has a dynamic resolution, and gets some
	// more each time, so that it isn't at it with every picture
	Size Grow(Size s, Size out) noexcept
	{
		const auto more = [&](uint32_t now, uint32_t needs, uint32_t most) {
			if (needs <= now)
				return now;
			return grown ? (std::max)(needs, (std::min)(needs + needs / 4u, most)) : needs;
		};
		has = { more(has.width, s.width, out.width), more(has.height, s.height, out.height) };
		++grown;
		return has;
	}
};

} // namespace rr
