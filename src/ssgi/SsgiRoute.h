#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The light on the screen (Ssgi.h) in a Direct3D 12 game with OptiScaler: right before the game's picture goes to its upscaler. Whatever upscaler a
// game calls, DLSS, XeSS or FSR, OptiScaler takes the call through its own NVSDK_NGX_D3D12_EvaluateFeature, so that one is followed, on every
// graphics card. Ray Reconstruction's calls are left alone: a game with those has its light from rays already. A game on native Vulkan goes the same way
// through NVSDK_NGX_VULKAN_EvaluateFeature, with the passes on the mod's own Direct3D 12 there.

#include "SsgiChoice.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

struct ID3D12Device;
struct ID3D12GraphicsCommandList;
struct ID3D12Resource;

namespace xemfg_ssgi::route
{

inline std::atomic<uint64_t> choice{ Choice{}.Pack() }; // at once
// How the game leaves its textures. 0: by whether it is an Unreal game, 1: to be read by a shader, 2: as Unreal does
inline std::atomic<int> states{ 0 };

using LogFn = void (*)(bool warning, const std::string& text);

// What the passes need of a game's Vulkan device (VulkanRuntime.cpp)
struct VulkanGuest
{
	ID3D12Device* device = nullptr;             // the mod's own
	ID3D12GraphicsCommandList* list = nullptr;  // which goes into the game's command buffer
	ID3D12Resource *color = nullptr, *depth = nullptr, *motion = nullptr; // copies of the game's three, each of its size, to be read
};
constexpr size_t kVulkanResource = 56u; // bytes of an NVSDK_NGX_Resource_VK
struct Vulkan
{
	// images: NVSDK_NGX_Resource_VK of the picture, the depth and the motion vectors. They are read as an upscaler reads them, and nothing of them changes.
	// general: they are in the layout for everything, in place of the one for being read. kept: the copies, whose they are. work gives the picture that the
	// upscaler is to get, which is put into out as a game's. False, and why: there is none
	bool (*record)(void* commandBuffer, const void* const (&images)[3], bool general, std::shared_ptr<void>& kept, const std::function<ID3D12Resource*(const VulkanGuest&)>& work,
		unsigned char (&out)[kVulkanResource], std::string& why);
	void (*done)(void* commandBuffer, const unsigned char (&out)[kVulkanResource], bool general); // after the upscaler
	bool (*programs)(const char* const* names, size_t count, std::vector<std::vector<uint32_t>>& spirv); // from the mod's folder
};

// Once, before the game has made its upscaler. inOptiScaler: any function of OptiScaler's. False: it can't be followed, see Read
bool Start(const void* inOptiScaler, LogFn log, const Vulkan* vulkan = nullptr) noexcept;

// The camera's vertical field of view in radians, from a call that has it. DLSS's own calls don't
void TellFov(float radians) noexcept;

struct State
{
	bool followed = false;
	std::string why;          // why there is no light, empty while there is
	uint32_t width = 0u, height = 0u;
	uint64_t pictures = 0u;   // that got light
	bool unreal = false;
	bool vulkan = false;
};
State Read();

} // namespace xemfg_ssgi::route
