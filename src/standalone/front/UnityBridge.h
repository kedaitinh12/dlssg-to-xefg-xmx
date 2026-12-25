#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// UnityUpscalerBridge (github.com/cdozdil/UnityUpscalerBridge) finds the temporal anti-aliasing of a Unity game, HDRP, URP or built-in, and calls DLSS
// in its place, with the depth, the motion vectors and the camera's offset. It looks for that DLSS in OptiScaler and in NVIDIA's driver. With
// SuperResolution set, it finds the standalone here instead: these calls are answered with the upscalers of Upscaler.h, on every graphics card,
// and what is in them is what the generator goes by. Nothing of the bridge is in here, the player puts its .asi beside the standalone's.
// 64-bit Direct3D 11 and 12 games.

#include <Windows.h>
#include <wrl/client.h>

#include <cstdint>
#include <string>

namespace xemfg_standalone
{

// The game's picture before its interface was drawn over it, if the bridge copies that (Hudless=true in its ini). At the game's Present it is
// the one of the picture that is shown there
struct Hudless
{
	Microsoft::WRL::ComPtr<IUnknown> texture; // ID3D11Texture2D or ID3D12Resource
	uint32_t state = 0u;                      // D3D12_RESOURCE_STATES
	bool bottomUp = false;
};

#ifdef XEMFG_SCENE_FEED
void StartUnityBridge() noexcept; // before the bridge looks for its DLSS
bool UnityBridgeThere() noexcept; // it is in the game, so super resolution is by its calls and not the scene feed's
bool UnityBridgeSays(std::string& text) noexcept; // for the menu
Hudless TakeHudless() noexcept; // of the calls since the last Present
#else
inline void StartUnityBridge() noexcept {}
#endif

} // namespace xemfg_standalone
