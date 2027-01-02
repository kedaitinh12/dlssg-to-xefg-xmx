// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <algorithm>
#include <string_view>

// What a game gives DLSS Ray Reconstruction beside the light isn't always what its name says, and no check of the textures tells: the picture is noisy, or
// the reflections lag behind. Which of it AMD's denoiser gets can be chosen for that. The three choices and what is known of Cyberpunk 2077 are after d4r
// (tools/d4r_fsr_rr_backend.inl, Copyright 2026 countervolts and the d4r contributors, GPL-3.0-only).
namespace rr
{

// As OptiScaler.ini has them, 0 is "Auto" for each
struct Switches
{
	int diffuse = 0;     // 1: as direct light, without its rays' lengths. 2: with estimated ones where the game gives none
	int reflections = 0; // 1: without their rays' lengths
	int particles = 0;   // the picture before particles. 1: the game's is used, 2: it isn't
};

struct Guides // what the game gives, and then what is used of it
{
	bool specularHit = false, diffuseHit = false, beforeParticles = false;
};

struct Chosen : Guides
{
	bool estimated = false;       // the diffuse light's rays: as far as the camera is away
	bool fromReflections = false; // or as far as the reflections' go
	bool operator==(const Chosen& o) const noexcept
	{
		return specularHit == o.specularHit && diffuseHit == o.diffuseHit && beforeParticles == o.beforeParticles && estimated == o.estimated && fromReflections == o.fromReflections;
	}
};

// Cyberpunk 2077's picture before particles is about a thousand times darker than the finished one, which sends nearly all of the light round the denoiser as
// particles, and the lengths of its reflections' rays are all 0. Lower case
inline bool GuidesMislead(std::wstring_view exe) noexcept { return exe == L"cyberpunk2077.exe"; }

inline Chosen Choose(const Switches& s, const Guides& given, bool mislead) noexcept
{
	Chosen c;
	c.specularHit = given.specularHit && s.reflections != 1 && !(s.reflections == 0 && mislead);
	c.diffuseHit = given.diffuseHit && s.diffuse != 1;
	c.beforeParticles = given.beforeParticles && s.particles != 2 && !(s.particles == 0 && mislead);
	c.estimated = s.diffuse == 2 && !c.diffuseHit;
	c.fromReflections = c.estimated && c.specularHit;
	return c;
}

} // namespace rr
