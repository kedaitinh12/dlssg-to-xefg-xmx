// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// The feed's Vulkan side isn't here: what its shared code asks about it
#include "scene_feed/live_policy.h"
#include <Windows.h>
#include <cstddef>
#include <cstdint>
using VkSwapchainKHR = struct VkSwapchainKHR_T*;
struct VkSwapchainCreateInfoKHR // what is read of it
{
	uint32_t minImageCount;
	int imageFormat;
	struct { uint32_t width, height; } imageExtent;
};
namespace scene_feed::vulkan_front
{
struct Request
{
	const VkSwapchainCreateInfoKHR* info = nullptr;
	HWND window = nullptr;
	bool nativeOnWindow = false;
	live_policy::Seat seat = live_policy::Seat::eNone;
	bool hdr10 = true;
};
inline bool DeviceReady() noexcept { return false; }
inline bool Active() noexcept { return false; }
inline bool Create(const Request&, VkSwapchainKHR*, const char*& why) noexcept { why = "not_built"; return false; }
inline bool GiveBack(HWND, VkSwapchainKHR) noexcept { return false; }
inline void Describe(char* text, size_t count) noexcept { if (text && count) text[0] = 0; }
}
