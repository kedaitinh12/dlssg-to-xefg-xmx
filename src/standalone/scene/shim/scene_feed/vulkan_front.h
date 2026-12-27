// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// The feed's own Vulkan front makes a presentation chain in the place of the game's. The standalone leaves the game its chain (front/VulkanFront.cpp),
// so what the shared code asks of that front is answered in front/VulkanScene.cpp: which device is followed, and what a present brings
#include "scene_feed/live_policy.h"
#include <Windows.h>
#include <cstddef>
#include <cstdint>
#if __has_include(<vulkan/vulkan.h>)
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#ifndef VK_USE_PLATFORM_WIN32_KHR
#define VK_USE_PLATFORM_WIN32_KHR
#endif
#include <vulkan/vulkan.h>
#else
using VkSwapchainKHR = struct VkSwapchainKHR_T*;
struct VkSwapchainCreateInfoKHR // what is read of it
{
	uint32_t minImageCount;
	int imageFormat;
	struct { uint32_t width, height; } imageExtent;
};
#endif
namespace xess_vulkan { struct DlssInputs; }
namespace scene_feed::live { struct SceneCapture; }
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
inline bool Create(const Request&, VkSwapchainKHR*, const char*& why) noexcept { why = "not_built"; return false; }
inline bool GiveBack(HWND, VkSwapchainKHR) noexcept { return false; }

#if __has_include(<vulkan/vulkan.h>)
bool DeviceReady() noexcept; // the game draws with Vulkan
bool Active() noexcept;      // and it is the one that is followed
bool Capture(live::SceneCapture& out) noexcept; // what the present that is under way brought
void Describe(char* text, size_t count) noexcept;
// For the observer, the ring and the wrappers around the game's calls (vulkan_calls.h)
bool TakesInputs() noexcept;
bool RecordInputs(VkCommandBuffer command, const xess_vulkan::DlssInputs& inputs, uint32_t runtime) noexcept;
bool WatchesSubmits() noexcept;
void Submitting(VkQueue queue, const VkCommandBuffer* commands, uint32_t count, const VkSemaphore* signals, uint32_t signalCount) noexcept;
void Executing(VkCommandBuffer primary, const VkCommandBuffer* secondaries, uint32_t count) noexcept;
void CommandBegun(VkCommandBuffer command) noexcept;
#else
inline bool DeviceReady() noexcept { return false; }
inline bool Active() noexcept { return false; }
inline bool Capture(live::SceneCapture&) noexcept { return false; }
inline void Describe(char* text, size_t count) noexcept { if (text && count) text[0] = 0; }
#endif
}
