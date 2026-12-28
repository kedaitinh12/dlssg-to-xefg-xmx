#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// What can be set of the light on the screen (Ssgi.h), and what the player picks of it, in one number, so that a menu can hand it to another thread
// at once. Without Direct3D

#include <algorithm>
#include <cstdint>

namespace xemfg_ssgi
{

struct Settings
{
	float light = 1.0f;      // how much of the light that comes from other surfaces is added. 1: as much as would
	float shade = 0.6f;      // how much of the shade
	float radius = 0.35f;    // how far is looked, in heights of the picture
	float thickness = 0.05f; // of what is seen, as a share of its distance
	uint32_t quality = 1u;   // 0 to 2
	uint32_t show = 0u;      // 1: only the shade, 2: only the light
};

struct Choice
{
	bool on = false;
	int light = 100;   // 0 to 200 hundredths of what would come
	int shade = 60;    // 0 to 100
	int reach = 35;    // 5 to 100 hundredths of the picture's height
	int quality = 1;   // 0 to 2
	int show = 0;      // 1: only the shade, 2: only the light

	constexpr Choice Clamped() const noexcept
	{
		return { on, std::clamp(light, 0, 200), std::clamp(shade, 0, 100), std::clamp(reach, 5, 100), std::clamp(quality, 0, 2), std::clamp(show, 0, 2) };
	}
	constexpr uint32_t Pack() const noexcept
	{
		const Choice c = Clamped();
		return (c.on ? 1u : 0u) | static_cast<uint32_t>(c.light) << 1u | static_cast<uint32_t>(c.shade) << 9u | static_cast<uint32_t>(c.reach) << 16u |
			static_cast<uint32_t>(c.quality) << 23u | static_cast<uint32_t>(c.show) << 25u;
	}
	static constexpr Choice Unpack(uint32_t v) noexcept
	{
		const auto part = [v](uint32_t from, uint32_t bits) { return static_cast<int>(v >> from & ((1u << bits) - 1u)); };
		return { (v & 1u) != 0u, part(1u, 8u), part(9u, 7u), part(16u, 7u), part(23u, 2u), part(25u, 2u) };
	}
	Settings AsSettings() const noexcept
	{
		Settings s;
		s.light = static_cast<float>(light) / 100.0f;
		s.shade = static_cast<float>(shade) / 100.0f;
		s.radius = static_cast<float>(reach) / 100.0f;
		s.quality = static_cast<uint32_t>(quality);
		s.show = static_cast<uint32_t>(show);
		return s;
	}
	constexpr bool operator==(const Choice&) const noexcept = default;
};
static_assert(Choice::Unpack(Choice{ true, 200, 100, 100, 2, 2 }.Pack()) == Choice{ true, 200, 100, 100, 2, 2 } && Choice::Unpack(Choice{}.Pack()) == Choice{});

} // namespace xemfg_ssgi
