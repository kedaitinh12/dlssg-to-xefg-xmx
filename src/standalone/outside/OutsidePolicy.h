#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// What the standalone decides from outside the game (Outside.h). No Windows types: tests/standalone/pacer_test.cpp runs it.

#include <algorithm>
#include <cstdint>

namespace xemfg_standalone
{

struct Box
{
	int32_t left = 0, top = 0, right = 0, bottom = 0;
	int32_t Width() const noexcept { return right - left; }
	int32_t Height() const noexcept { return bottom - top; }
	bool operator==(const Box&) const = default;
};

// Windows gives the picture of a whole window, with its title bar and edges. What the game draws in it, in pixels of that picture: `frame` is the
// window as it is seen (DWMWA_EXTENDED_FRAME_BOUNDS), `client` the game's part of it, both in pixels of the screen. Empty when there is nothing
inline Box GamesPart(int32_t width, int32_t height, const Box& frame, const Box& client) noexcept
{
	if (width <= 0 || height <= 0 || frame.Width() <= 0 || frame.Height() <= 0 || client.Width() <= 0 || client.Height() <= 0)
		return {};
	// The same size, but for a window that doesn't know of the screen's scaling: that one's picture has the size that the game sees
	const auto x = [&](int32_t at) { return static_cast<int32_t>((static_cast<int64_t>(at - frame.left) * width + frame.Width() / 2) / frame.Width()); };
	const auto y = [&](int32_t at) { return static_cast<int32_t>((static_cast<int64_t>(at - frame.top) * height + frame.Height() / 2) / frame.Height()); };
	Box b;
	b.left = std::clamp(x((std::max)(client.left, frame.left)), 0, width);
	b.top = std::clamp(y((std::max)(client.top, frame.top)), 0, height);
	b.right = std::clamp(x((std::max)(client.right, frame.left)), b.left, width);
	b.bottom = std::clamp(y((std::max)(client.bottom, frame.top)), b.top, height);
	return b.Width() > 0 && b.Height() > 0 ? b : Box{};
}

// A key of the ini with what is held with it: the virtual key code, plus 256 for Shift, 512 for Ctrl and 1024 for Alt
struct HotKey
{
	uint32_t key = 0u;
	bool shift = false, control = false, alt = false;
};

constexpr HotKey ReadHotKey(uint32_t value) noexcept
{
	return { value & 0xFFu, (value & 0x100u) != 0u, (value & 0x200u) != 0u, (value & 0x400u) != 0u };
}

} // namespace xemfg_standalone
