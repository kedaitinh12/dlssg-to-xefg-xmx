#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The light on the screen (Ssgi.h) in a Direct3D 12 game with OptiScaler: right before the game's picture goes to its upscaler. Whatever upscaler a
// game calls, DLSS, XeSS or FSR, OptiScaler takes the call through its own NVSDK_NGX_D3D12_EvaluateFeature, so that one is followed, on every
// graphics card. Ray Reconstruction's calls are left alone: a game with those has its light from rays already.

#include "SsgiChoice.h"

#include <atomic>
#include <cstdint>
#include <string>

namespace xemfg_ssgi::route
{

inline std::atomic<uint64_t> choice{ Choice{}.Pack() }; // at once
// How the game leaves its textures. 0: by whether it is an Unreal game, 1: to be read by a shader, 2: as Unreal does
inline std::atomic<int> states{ 0 };

using LogFn = void (*)(bool warning, const std::string& text);

// Once, before the game has made its upscaler. inOptiScaler: any function of OptiScaler's. False: it can't be followed, see Read
bool Start(const void* inOptiScaler, LogFn log) noexcept;

// The camera's vertical field of view in radians, from a call that has it. DLSS's own calls don't
void TellFov(float radians) noexcept;

struct State
{
	bool followed = false;
	std::string why;          // why there is no light, empty while there is
	uint32_t width = 0u, height = 0u;
	uint64_t pictures = 0u;   // that got light
	bool unreal = false;
};
State Read();

} // namespace xemfg_ssgi::route
