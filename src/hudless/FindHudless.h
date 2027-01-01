// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <d3d12.h>

#include <cstdint>
#include <string>

// The game's picture without its interface, for games that give none, found in what the game itself draws: a copy of the picture that is shown from
// before the first thing is drawn over it, or of one of the same size that the game finished just before. It's copied on the game's own command lists, and
// compared with the shown one until it is known to be the right one (FindHudlessPolicy.h). From then on it goes the way that a game's own does.
// Off by default. Games on Direct3D 11 that OptiScaler shows with Direct3D 12 too (FindHudlessD3D11.cpp). Native Vulkan: src/vulkan/FindHudlessVk.h.
//
// After the capture of DLSSNR-AMD 0.1.2 (nr_asi_hudcap.cpp, MIT, Copyright (c) 2026 mochizuki0323) and the one of the standalone edition
// (third_party/scene_feed/scene_feed/live_d3d12.cpp and layer_probe.h), see NOTICE.md
namespace find_hudless
{
	// As early as the game's device is known. Does nothing while the option is off
	void Watch(ID3D12Device* device) noexcept;

	// A real frame is shown, and the game gives no picture without interface for it. The one that was found, which is in COPY_DEST and stays as it is until
	// the frame after the next, or none
	ID3D12Resource* Find(ID3D12Device* device, ID3D12Resource* shown) noexcept;
	// Next, on the list that generates the frames to this one: what was found is compared with shown, in state, which it stays in. The list has other
	// descriptor heaps afterwards, if it says so
	bool Judge(ID3D12GraphicsCommandList* list, ID3D12Resource* shown, D3D12_RESOURCE_STATES state) noexcept;
	// What the list does from here on is for the generated frames, and none of the game's. The lists that this dll begins itself don't count either
	void Skip(ID3D12GraphicsCommandList* list) noexcept;
	// The game gives one itself, or nobody would use one
	void NotNeeded(bool given) noexcept;

	// For the menu
	std::string Says();

	// ---- Between the parts --------------------------------------------------------------------------------------------------------------------

	enum class State : int { Waiting, Given, Looking, Found, Covered, NotFound, NotHere, NextStart };
	void Say(State state, uint32_t source = 0u) noexcept;
	void Tell(bool found, uint32_t source); // to the log
	// What is drawn on Direct3D 11, for a game that OptiScaler shows with Direct3D 12
	namespace d3d11
	{
		struct Kept { ID3D12Resource* picture = nullptr; uint32_t copy = 0u; }; // in COMMON
		bool Watch() noexcept; // once, if the game has loaded Direct3D 11. False: nothing is followed there
		// The frame that was shown last. source: FindHudlessPolicy.h's
		Kept Find(ID3D12Device* device, uint32_t width, uint32_t height, DXGI_FORMAT format, uint32_t source) noexcept;
	}
}
