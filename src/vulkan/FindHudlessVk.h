// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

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

// src/hudless/FindHudless.h for games on Vulkan: the picture without the interface, found in what the game draws. A render pass can't be left to copy something,
// so what is shown is copied before a pass that draws on over it: where the scene's last pass draws the interface too, there is nothing to find but the
// pictures that were finished before.
//
// After the Vulkan part of nr_asi_hudcap.cpp of DLSSNR-AMD 0.1.2 (MIT, Copyright (c) 2026 mochizuki0323), see NOTICE.md
namespace find_hudless::vk
{
	struct Device
	{
		VkDevice device = VK_NULL_HANDLE;
		VkPhysicalDevice physical = VK_NULL_HANDLE;
		VkInstance instance = VK_NULL_HANDLE;
		PFN_vkGetInstanceProcAddr instanceFunction = nullptr;
		PFN_vkGetDeviceProcAddr function = nullptr; // the driver's, or the one of what is before it
	};
	// When the game's device is made. Does nothing while the option is off, and for a second device. mayHook: whether code at an address may be changed
	void Start(const Device& device, bool (*mayHook)(void* code)) noexcept;

	struct Picture
	{
		VkImage image = VK_NULL_HANDLE; // in the general layout, all written. Stays as it is until the frame after the next
		VkImageView view = VK_NULL_HANDLE;
	};
	// A real frame is shown, in the general layout, and the game gives no picture without interface for it. False: there is none that is known to be right. On the
	// command buffer that generates the frames to it
	bool Find(VkDevice device, VkCommandBuffer command, VkImage shown, VkFormat format, uint32_t width, uint32_t height, Picture& found) noexcept;
	// What is recorded from here on is for the generated frames, and none of the game's. What this dll begins itself doesn't count either
	void Skip(VkCommandBuffer command) noexcept;
	// The game gives one itself, or nobody would use one
	void NotNeeded(bool given) noexcept;
}
