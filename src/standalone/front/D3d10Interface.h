#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// FindInterface in a Direct3D 10 game: the picture as it was before the game drew its interface over it, as front/D3d9Front.cpp and front/OpenGlFront.cpp
// have it. Direct3D 11 and 12 games have theirs from the scene feed.

#include <d3d10_1.h>
#include <dxgi.h>

#include <cstdint>

namespace xemfg_standalone
{

class Interface10
{
public:
	static bool Takes(DXGI_FORMAT format) noexcept; // a picture of this format can be compared
	static bool Open(ID3D10Device* device, IDXGISwapChain* chain) noexcept;
	// At the end of a picture: what it was before its interface, when that is known
	static ID3D10Texture2D* Shown(IDXGISwapChain* chain) noexcept;
	static void Drop() noexcept;
};

} // namespace xemfg_standalone
