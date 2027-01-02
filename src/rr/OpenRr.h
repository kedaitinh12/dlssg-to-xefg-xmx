#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Ray reconstruction for Radeon by OpenRR (experimental, off by default): NVIDIA's own network, run by the player's OpenNrRrRuntime.dll with kernels for
// the RX 9000 and, as an experiment of its own, the RX 7000. An OptiScaler with plugin API 3 lists it among its ray reconstruction upscalers, beside
// FSR Ray Regeneration. DX12 games, and Vulkan games where the early loader had the mod in the game before its device (OpenRrVk.cpp).
//
// Nothing of it is in the package. OpenNrRrRuntime.dll goes into the folder rr beside this mod's dll, with its folder opennr-rr; it reads the network from
// the nvngx_dlssd.dll of the game.

#include "../NGX.h"

#include <atomic>
#include <cstdint>
#include <string>

struct ID3D12GraphicsCommandList;

namespace open_rr
{

inline constexpr char kName[] = "OpenRR (dlssg-to-xefg)"; // in OptiScaler's list. OpenRR's own plugin has "OpenRR"

struct Options
{
	std::atomic<int> offered{ -1 }; // to OptiScaler: 0: it isn't, 1: it is, -1: OptiScaler hasn't started the plugin yet
	std::atomic<int> mode{ 0 }; // 0: OpenRR's New, 1: Fast, 2: Legacy. At once
	std::atomic<bool> marked{ false }; // the game's mask of what changes fast goes to the network. At once
	std::atomic<int> skin{ 0 }; // the game's guide for light under the skin: 0: as it is, as for DLSS, 1: nothing under 0, 2: from 0 to 1. At once
	std::atomic<bool> even{ false }; // light that wanders slowly is evened out before the network sees it (EvenLight.h). At once
};
inline Options options;

struct Status
{
	std::string doing; // what the runtime says: that it makes its kernels, or why it can't
	std::string why;   // it can't do this game's pictures
	std::string vulkan; // why it can't be on the game's Vulkan device, known before the game asks for ray reconstruction
	float ms = 0.0f;   // on the graphics card, of a picture
	uint32_t width = 0u, height = 0u, outWidth = 0u, outHeight = 0u;
	uint64_t done = 0u; // pictures that the network made
	bool ready = false;
};
Status GetStatus();
void TryAgain() noexcept; // the player picked it, so it may although it ended a game (ChoiceTrial.h)

// NVSDK_NGX_D3D12_* and NVSDK_NGX_VULKAN_* for OptiScaler's RegisterProvider, nullptr for those that it can do without
void* GetProc(void*, const char* name) noexcept;
void* VulkanProc(const char* name) noexcept;

} // namespace open_rr
