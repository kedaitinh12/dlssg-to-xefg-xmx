// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <dxgi1_4.h>

#include <cstdint>

// Between FindHudless.cpp, FindHudlessD3D11.cpp and src/vulkan/FindHudlessVk.cpp
namespace find_hudless
{
	bool Wanted() noexcept;
	bool Ours(const void* code) noexcept; // of this dll
	inline constexpr uint32_t kNoSource = ~0u;
	uint32_t SourceNow() noexcept; // FindHudlessPolicy.h's, where the picture is looked for now
	// What the game draws is followed for so long after a frame of it was asked for. A frame that takes longer comes without its picture, and the HUD is another
	// one's for a moment: that was so with one second on a slow machine
	inline constexpr uint32_t kFollowsMs = 5000u;

	// A shown picture's, as it is compared and copied. UNKNOWN: not one of those
	constexpr DXGI_FORMAT PictureFormat(DXGI_FORMAT f) noexcept
	{
		switch (f)
		{
		case DXGI_FORMAT_R8G8B8A8_TYPELESS:
		case DXGI_FORMAT_R8G8B8A8_UNORM:
		case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: return DXGI_FORMAT_R8G8B8A8_UNORM;
		case DXGI_FORMAT_B8G8R8A8_TYPELESS:
		case DXGI_FORMAT_B8G8R8A8_UNORM:
		case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: return DXGI_FORMAT_B8G8R8A8_UNORM;
		case DXGI_FORMAT_R10G10B10A2_TYPELESS:
		case DXGI_FORMAT_R10G10B10A2_UNORM: return DXGI_FORMAT_R10G10B10A2_UNORM;
		case DXGI_FORMAT_R16G16B16A16_TYPELESS:
		case DXGI_FORMAT_R16G16B16A16_FLOAT: return DXGI_FORMAT_R16G16B16A16_FLOAT;
		default: return DXGI_FORMAT_UNKNOWN;
		}
	}
}
