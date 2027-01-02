#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// OpenRR (OpenRr.h) in Vulkan games: its kernels run on the game's own device and go into the game's own command buffer. Vulkan gives a device its
// features, extensions and queues when it is made and never after, so the game's request is added to then (VulkanHost.cpp).

// As xvk.h has it: whichever is first decides for both
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#ifndef VK_USE_PLATFORM_WIN32_KHR
#define VK_USE_PLATFORM_WIN32_KHR
#endif
#include <vulkan/vulkan.h>

#include <cstdint>

namespace open_rr
{

// Whether the player has turned it on. Also before OptiScaler has started the mod as a plugin, which can be after the game made its device
bool WantsVulkan() noexcept;

struct VulkanGame
{
	VkInstance instance = VK_NULL_HANDLE;
	uint32_t version = 0u; // that the instance was made for. 0: not known
	PFN_vkGetInstanceProcAddr function = nullptr;
	bool (*canBeHooked)(const void* code) noexcept = nullptr; // whether there is room for it in a function of Vulkan's. Null: in all of them
};
// In the place of next: with what OpenRR needs, and as the game asked where that can't be. Whatever the reason, the game gets its device
VkResult CreateVulkanDevice(PFN_vkCreateDevice next, const VulkanGame& game, VkPhysicalDevice physical, const VkDeviceCreateInfo* info, const VkAllocationCallbacks* allocator,
	VkDevice* device) noexcept;

} // namespace open_rr
