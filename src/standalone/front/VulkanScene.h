#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The depth and the motion vectors of a Vulkan game, which a Direct3D 8 to 11 game on DXVK is, too (Scene.h). The scene feed's observer and input
// ring (third_party/scene_feed, vulkan_observer.h and vulkan_input_ring.h) find and copy them in the game's own commands. The feed works in
// Direct3D 12, so there is a device of that beside the game's, which opens the host's textures: the picture is in them already.
//
// VulkanFront.cpp calls these. Only with SceneData=1, and where the build has Vulkan's headers.

#include "Front.h"

#include <vulkan/vulkan.h>

#include <vector>

namespace xemfg_standalone
{

// What the game's device gets on top for it. The game's own structures are as they were once this is gone
class VulkanSceneEdit
{
public:
	VulkanSceneEdit() = default;
	~VulkanSceneEdit();
	VulkanSceneEdit(const VulkanSceneEdit&) = delete;
	VulkanSceneEdit& operator=(const VulkanSceneEdit&) = delete;
	// info: what the device would be made with. False: it stays as it is
	bool Add(VkPhysicalDevice physical, PFN_vkGetPhysicalDeviceFeatures ask, const std::vector<VkExtensionProperties>& there, VkDeviceCreateInfo& info);

private:
	std::vector<const char*> names;
	VkPhysicalDeviceFeatures features{};
	VkBool32* raised = nullptr;
};

void InstallVulkanScene(HMODULE vulkan) noexcept; // the calls that draw, where the game has them from the dll itself
// What the game gets for a function that it asks for
PFN_vkVoidFunction VulkanSceneCall(const char* name, PFN_vkVoidFunction there) noexcept;

void VulkanSceneMade(VkInstance instance, VkPhysicalDevice physical, VkDevice device, const LUID& adapter, const VkDeviceCreateInfo& info, PFN_vkGetInstanceProcAddr ofInstance,
	PFN_vkGetDeviceProcAddr ofDevice) noexcept;
void VulkanSceneGone(VkDevice device) noexcept; // before the game's device goes
bool VulkanSceneFollows(VkDevice device) noexcept;
void VulkanSceneImages(VkDevice device, const std::vector<VkImage>& images, uint32_t width, uint32_t height, VkFormat format) noexcept; // of its swap chain. format: a copy's

bool VulkanSceneOpen(VkDevice device, const Shared& host) noexcept; // the host's textures and its fence, new ones
// In each present. drawn: the queue that shows the picture can compute. True: VulkanSceneConvert() has something to do
bool VulkanScenePresent(VkDevice device, const VkPresentInfoKHR& present, VkImage image, uint32_t width, uint32_t height, bool drawn) noexcept;
void VulkanSceneIdle(VkDevice device) noexcept; // or this: the host wants no pictures
void VulkanSceneConvert(VkCommandBuffer list) noexcept;
// Behind that. number: the picture that is on its way into the slot, 0: none is
void VulkanSceneFollow(HWND window, uint32_t width, uint32_t height, uint32_t format, Block& block, uint32_t slot, uint64_t number) noexcept;
void VulkanSceneShown(bool ok) noexcept;

} // namespace xemfg_standalone
