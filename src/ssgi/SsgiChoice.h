#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// What can be set of the light on the screen (Ssgi.h), and what the player picks of it, in one number, so that a menu can hand it to another thread
// at once. Without Direct3D

#include <algorithm>
#include <cmath>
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
	uint32_t show = 0u;      // 1: only the shade, 2: only the light, 3: only what is mirrored, 4: which way everything faces
	float mirrors = 0.0f;    // how much of what level ground mirrors. 1: as much as water does
	float blur = 0.15f;      // 0: a mirror, 1: blurred by a tenth of the way to either side
	float relief = 0.0f;     // how much relief is guessed from the picture's brightness, 0 to 1
	bool own = false;        // the game's own normals and roughness go before that, where Inputs has them
	float fadeFrom = 0.0f;   // from this distance on, in near planes, there is less of all of it, and at twice of it nothing. 0: it is the same everywhere
	float most = 0.0f;       // a surface gets at most so many times its own color. 0: whatever comes
	bool bright = false;     // no shade on what is bright: a lamp, or what the sun shines on
};

struct Choice
{
	bool on = false;       // light and shade between surfaces
	int light = 100;       // 0 to 200 hundredths of what would come
	int shade = 60;        // 0 to 100
	int reach = 35;        // 5 to 100 hundredths of the picture's height
	int quality = 1;       // 0 to 2, of the mirrors as well
	int show = 0;          // 1: only the shade, 2: only the light, 3: only what is mirrored, 4: which way everything faces
	bool mirrors = false;  // on level ground
	int strength = 100;    // 0 to 200 hundredths of what water mirrors
	int blur = 15;         // 0 to 100
	int relief = 0;        // 0 to 100: joints and grain, guessed from the picture
	bool own = false;      // the game's own, where it is found: the standalone, Unreal Engine
	int away = 0;          // 0 to 100: less of it in the distance. The more the nearer it ends
	int most = 0;          // 0 to 10 times a surface's own color. 0: whatever comes
	bool bright = false;   // no shade on what is bright

	constexpr bool Any() const noexcept { return on || mirrors; }
	constexpr Choice Clamped() const noexcept
	{
		return { on, std::clamp(light, 0, 200), std::clamp(shade, 0, 100), std::clamp(reach, 5, 100), std::clamp(quality, 0, 2), std::clamp(show, 0, 4),
			mirrors, std::clamp(strength, 0, 200), std::clamp(blur, 0, 100), std::clamp(relief, 0, 100), own,
			std::clamp(away, 0, 100), std::clamp(most, 0, 10), bright };
	}
	constexpr uint64_t Pack() const noexcept
	{
		const Choice c = Clamped();
		uint64_t v = 0u;
		uint32_t at = 0u;
		const auto put = [&](int value, uint32_t bits) { v |= static_cast<uint64_t>(value) << at; at += bits; };
		put(c.on, 1u), put(c.light, 8u), put(c.shade, 7u), put(c.reach, 7u), put(c.quality, 2u), put(c.show, 3u), put(c.mirrors, 1u), put(c.strength, 8u), put(c.blur, 7u);
		put(c.relief, 7u), put(c.own, 1u), put(c.away, 7u), put(c.most, 4u), put(c.bright, 1u); // that is all 64
		return v;
	}
	static constexpr Choice Unpack(uint64_t v) noexcept
	{
		const auto take = [&](uint32_t bits) { const int value = static_cast<int>(v & ((1u << bits) - 1u)); v >>= bits; return value; };
		Choice c;
		c.on = take(1u) != 0;
		c.light = take(8u);
		c.shade = take(7u);
		c.reach = take(7u);
		c.quality = take(2u);
		c.show = take(3u);
		c.mirrors = take(1u) != 0;
		c.strength = take(8u);
		c.blur = take(7u);
		c.relief = take(7u);
		c.own = take(1u) != 0;
		c.away = take(7u);
		c.most = take(4u);
		c.bright = take(1u) != 0;
		return c;
	}
	Settings AsSettings() const noexcept
	{
		Settings s;
		s.light = on ? static_cast<float>(light) / 100.0f : 0.0f;
		s.shade = on ? static_cast<float>(shade) / 100.0f : 0.0f;
		s.radius = static_cast<float>(reach) / 100.0f;
		s.quality = static_cast<uint32_t>(quality);
		s.show = (show == 3 ? mirrors : show == 4 || on) ? static_cast<uint32_t>(show) : 0u;
		s.mirrors = mirrors ? static_cast<float>(strength) / 100.0f : 0.0f;
		s.blur = static_cast<float>(blur) / 100.0f;
		s.relief = static_cast<float>(relief) / 100.0f;
		s.own = own;
		// A game says nothing of its units. The near plane mostly is at 5 to 20 cm: from about a kilometer at 1 to a meter at 100
		s.fadeFrom = away > 0 ? std::pow(10.0f, 4.0f - 0.03f * static_cast<float>(away)) : 0.0f;
		s.most = static_cast<float>(most);
		s.bright = bright;
		return s;
	}
	constexpr bool operator==(const Choice&) const noexcept = default;
};
static_assert(Choice::Unpack(Choice{ true, 200, 100, 100, 2, 4, true, 200, 100, 100, true, 100, 10, true }.Pack()) ==
	Choice{ true, 200, 100, 100, 2, 4, true, 200, 100, 100, true, 100, 10, true } &&
	Choice::Unpack(Choice{}.Pack()) == Choice{});

} // namespace xemfg_ssgi
