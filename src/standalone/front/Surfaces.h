#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Which way an Unreal game's surfaces face, with their relief, and how rough they are: it draws both beside its picture, into its G-buffer, and uses the
// memory for something else soon after. So they are copied when it has drawn them, for the light before super resolution (../../ssgi/Ssgi.h), which finds
// out whether they are what they are taken for. Direct3D 11 and 12.
//
// The second of four targets or more has the normals, in 10 bits a channel. The third has metallic, specular and roughness, in 8.

#include <d3d12.h>
#include <wrl/client.h>

#include <atomic>
#include <cstdint>

namespace xemfg_standalone::surfaces
{

// Before the game draws. which: 0: not at all, 1: in an Unreal game, 2: in any that draws them like that
void Start(int which) noexcept;

struct Drawn
{
	Microsoft::WRL::ComPtr<ID3D12Resource> normals, material; // empty: not there
	D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON; // both, and they have to be left in it
};
// For a picture of this size, what was drawn since the last call. From the first call on they are copied, and for a second after each. device: where
// it is read. The graphics card has to be through with it, or read it in turn with the game's drawing, before the call after the next one
Drawn Take(ID3D12Device* device, uint32_t width, uint32_t height) noexcept;
// Take, once it is on. For Upscaler.cpp, which tests build without all that finds them
inline std::atomic<decltype(&Take)> take{ nullptr };

} // namespace xemfg_standalone::surfaces
