// SPDX-License-Identifier: GPL-3.0-or-later
//
// Vulkan: the picture is the swap chain's image at vkQueuePresentKHR. The host's textures are Direct3D 12 ones, which Vulkan opens as they
// are (VK_KHR_external_memory_win32), so the picture is copied once and stays on the GPU: a command buffer on the game's present queue waits
// for what the present would have waited for, and the present waits for the command buffer. A thread waits for its fence and tells the host.
//
// The game's device needs an extension or two for that and its swap chain images have to be copyable, so all of this has to be here before
// the game makes them. Its functions reach the game linked, through vkGetInstanceProcAddr or through vkGetDeviceProcAddr: all three give out
// the ones below.

#include "Bridge11.h"
#include "Hooks.h"
#include "Scene.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include <vector>

#if __has_include(<vulkan/vulkan.h>)

#define VK_NO_PROTOTYPES
#define VK_USE_PLATFORM_WIN32_KHR
#include <vulkan/vulkan.h>

#include "VulkanScene.h"

namespace xemfg_standalone
{
namespace
{
// The loader's own, behind the hooks
PFN_vkGetInstanceProcAddr gGetInstanceProcAddr = nullptr;
PFN_vkGetDeviceProcAddr gGetDeviceProcAddr = nullptr;
PFN_vkCreateInstance gCreateInstance = nullptr;
PFN_vkDestroyInstance gDestroyInstance = nullptr;
PFN_vkCreateDevice gCreateDevice = nullptr;
PFN_vkDestroyDevice gDestroyDevice = nullptr; // this one and the queues': only from here. vkGetDeviceProcAddr gives the exports for them, which are hooked
PFN_vkCreateWin32SurfaceKHR gCreateSurface = nullptr;
PFN_vkCreateSwapchainKHR gCreateSwapchain = nullptr;
PFN_vkDestroySwapchainKHR gDestroySwapchain = nullptr;
PFN_vkGetDeviceQueue gGetDeviceQueue = nullptr;
PFN_vkGetDeviceQueue2 gGetDeviceQueue2 = nullptr;
PFN_vkQueuePresentKHR gQueuePresent = nullptr;
// Extensions: the loader doesn't export them, so there is nothing to hook. Ours go to the game where it asks for theirs, and these are for a device that isn't known
std::atomic<PFN_vkWaitForPresentKHR> gWaitForPresent = nullptr;
#ifdef VK_KHR_present_wait2
std::atomic<PFN_vkWaitForPresent2KHR> gWaitForPresent2 = nullptr;
#endif
// Not hooked
PFN_vkEnumerateInstanceExtensionProperties gInstanceExtensions = nullptr;
PFN_vkEnumerateDeviceExtensionProperties gDeviceExtensions = nullptr;
PFN_vkEnumeratePhysicalDevices gPhysicalDevices = nullptr;
PFN_vkGetPhysicalDeviceQueueFamilyProperties gQueueFamilies = nullptr;
PFN_vkGetPhysicalDeviceMemoryProperties gMemoryProperties = nullptr;
PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR gSurfaceCapabilities = nullptr;
PFN_vkGetPhysicalDeviceFeatures gFeatures = nullptr;

#define XEMFG_VK_DEVICE(X) \
	X(CreateSwapchainKHR) X(DestroySwapchainKHR) X(GetSwapchainImagesKHR) X(QueuePresentKHR) X(QueueSubmit) \
	X(CreateImage) X(DestroyImage) X(GetImageMemoryRequirements) X(GetMemoryWin32HandlePropertiesKHR) X(AllocateMemory) X(FreeMemory) X(BindImageMemory) \
	X(CreateCommandPool) X(DestroyCommandPool) X(AllocateCommandBuffers) X(BeginCommandBuffer) X(EndCommandBuffer) X(CmdPipelineBarrier) X(CmdCopyImage) \
	X(CreateFence) X(DestroyFence) X(ResetFences) X(WaitForFences) X(CreateSemaphore) X(DestroySemaphore)

struct Device
{
	VkDevice handle = VK_NULL_HANDLE;
	VkPhysicalDevice physical = VK_NULL_HANDLE;
	bool usable = false;    // it has what the copies need
	bool exclusive = false; // VK_EXT_full_screen_exclusive
	LUID luid{};
#define X(name) PFN_vk##name name = nullptr;
	XEMFG_VK_DEVICE(X)
#undef X
	// Only if the game has the extension
	PFN_vkWaitForPresentKHR WaitForPresentKHR = nullptr;
#ifdef VK_KHR_present_wait2
	PFN_vkWaitForPresent2KHR WaitForPresent2KHR = nullptr;
#endif
};
struct Queue
{
	Device* device = nullptr;
	uint32_t family = 0u;
	bool copies = false, computes = false;
};
struct Chain
{
	Device* device = nullptr;
	HWND window = nullptr;
	VkExtent2D size{};
	VkFormat copyFormat = VK_FORMAT_UNDEFINED; // of the slots, of the same size and order as the chain's
	DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
	DXGI_COLOR_SPACE_TYPE colorSpace = DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
	std::vector<VkImage> images;
	uint64_t newest = 0u, before = 0u; // the numbers that the game gave its last two pictures (VK_KHR_present_id)
	DWORD thread = 0u;                 // that showed them
	bool waited = false;               // the game has waited for one
	uint32_t waits = kWaitsNot;        // what was last said of it
};
struct Instance
{
	bool properties2 = false, surface2 = false; // extensions that others need
	uint32_t version = VK_API_VERSION_1_0;
};

std::mutex gMutex; // the maps and the copier. Never held over a call that shows a picture
std::unordered_map<VkInstance, Instance> gInstances;
std::unordered_map<VkDevice, Device*> gDevices;
std::unordered_map<VkQueue, Queue> gQueues;
std::unordered_map<VkSwapchainKHR, Chain*> gChains;
std::unordered_map<VkSurfaceKHR, HWND> gWindows;

bool Has(const std::vector<VkExtensionProperties>& all, const char* name) noexcept
{
	for (const auto& e : all)
		if (std::strcmp(e.extensionName, name) == 0)
			return true;
	return false;
}

// The game's list with some more of what there is. False: name isn't there
struct Names
{
	Names(const char* const* first, uint32_t count) : list(first, first + count) {}
	bool Add(const std::vector<VkExtensionProperties>& there, const char* name)
	{
		for (const char* n : list)
			if (std::strcmp(n, name) == 0)
				return true;
		if (!Has(there, name))
			return false;
		list.push_back(name);
		return true;
	}
	std::vector<const char*> list;
};

const VkBaseInStructure* InChain(const void* next, VkStructureType type) noexcept
{
	for (auto* s = static_cast<const VkBaseInStructure*>(next); s; s = s->pNext)
		if (s->sType == type)
			return s;
	return nullptr;
}

// The slots' formats. An sRGB one is copied as it is: what the display gets are the same bytes
bool Formats(VkFormat f, VkFormat& copy, DXGI_FORMAT& dxgi) noexcept
{
	switch (f)
	{
	case VK_FORMAT_B8G8R8A8_UNORM:
	case VK_FORMAT_B8G8R8A8_SRGB:
		copy = VK_FORMAT_B8G8R8A8_UNORM;
		dxgi = DXGI_FORMAT_B8G8R8A8_UNORM;
		return true;
	case VK_FORMAT_R8G8B8A8_UNORM:
	case VK_FORMAT_R8G8B8A8_SRGB:
	case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
	case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
		copy = VK_FORMAT_R8G8B8A8_UNORM;
		dxgi = DXGI_FORMAT_R8G8B8A8_UNORM;
		return true;
	case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
		copy = f;
		dxgi = DXGI_FORMAT_R10G10B10A2_UNORM;
		return true;
	case VK_FORMAT_R16G16B16A16_SFLOAT:
		copy = f;
		dxgi = DXGI_FORMAT_R16G16B16A16_FLOAT;
		return true;
	default:
		return false;
	}
}

DXGI_COLOR_SPACE_TYPE ColorSpace(VkColorSpaceKHR c) noexcept
{
	switch (c)
	{
	case VK_COLOR_SPACE_HDR10_ST2084_EXT:
		return DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
	case VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT:
		return DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709;
	default:
		return DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
	}
}

class Copier
{
public:
	uint64_t Taken() const noexcept { return bridge.Taken(); }
	void Drawn(uint64_t number, uint32_t ms) const noexcept { bridge.Drawn(number, ms); }
	const Device* On() const noexcept { return device; }

	bool Open(Device* d, uint32_t queueFamily, const Chain& chain, const Shared& s) noexcept
	{
		Drop();
		if (!((d->luid.LowPart || d->luid.HighPart) && bridge.Start(&d->luid)) && !bridge.Start(nullptr))
			return false;
		if (!bridge.Open(s))
			return false;
		device = d;
		family = queueFamily;
		size = chain.size;
		const char* where = "";
		VkResult r = VK_SUCCESS;
		for (uint32_t i = 0; r == VK_SUCCESS && i < kSlots; ++i)
			r = Import(chain, s.slot[i], s.slotBytes[i], images[i], memories[i], where);
		if (r == VK_SUCCESS)
		{
			where = "the command buffers";
			VkCommandPoolCreateInfo p{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
			p.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT | VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
			p.queueFamilyIndex = family;
			r = d->CreateCommandPool(d->handle, &p, nullptr, &pool);
		}
		if (r == VK_SUCCESS)
		{
			VkCommandBufferAllocateInfo a{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
			a.commandPool = pool;
			a.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
			a.commandBufferCount = kTurns;
			r = d->AllocateCommandBuffers(d->handle, &a, lists);
		}
		const VkFenceCreateInfo f{ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
		for (uint32_t i = 0; r == VK_SUCCESS && i < kTurns; ++i)
			r = d->CreateFence(d->handle, &f, nullptr, &fences[i]);
		const VkSemaphoreCreateInfo sem{ VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
		copied.resize(chain.images.size());
		for (size_t i = 0; r == VK_SUCCESS && i < copied.size(); ++i)
			r = d->CreateSemaphore(d->handle, &sem, nullptr, &copied[i]);
		if (r == VK_SUCCESS && !thread)
			thread = CreateThread(nullptr, 0, [](void* self) -> DWORD { static_cast<Copier*>(self)->Work(); }, this, 0, nullptr);
		if (r == VK_SUCCESS && thread)
			return true;
		FrontLog("Vulkan: %s: %d", where, static_cast<int>(r));
		Drop();
		return false;
	}

	// On the queue the picture is shown on. present: is changed to wait for the copy. converts: VulkanScenePresent() said so
	bool Copy(VkQueue queue, const Chain& chain, uint32_t image, uint32_t slot, uint64_t number, VkPresentInfoKHR& present, bool converts) noexcept
	{
		if (image >= chain.images.size() || image >= copied.size() || chain.size.width != size.width || chain.size.height != size.height)
			return false;
		const uint32_t i = turn % kTurns;
		{
			std::scoped_lock lock(jobMutex);
			if (jobs.size() >= kTurns)
				return false; // the GPU is that far behind: leave this picture out
		}
		Device& d = *device;
		const VkCommandBuffer list = lists[i];
		VkCommandBufferBeginInfo begin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
		begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
		if (d.ResetFences(d.handle, 1u, &fences[i]) != VK_SUCCESS || d.BeginCommandBuffer(list, &begin) != VK_SUCCESS)
			return false;
		if (converts)
			VulkanSceneConvert(list);
		VkImageMemoryBarrier b[2]{};
		for (auto& x : b)
		{
			x.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
			x.srcQueueFamilyIndex = x.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			x.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
		}
		b[0].image = chain.images[image];
		b[0].oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
		b[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
		b[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
		b[1].image = images[slot]; // what was in it doesn't matter
		b[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
		b[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
		b[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
		d.CmdPipelineBarrier(list, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0u, 0u, nullptr, 0u, nullptr, 2u, b);
		VkImageCopy c{};
		c.srcSubresource = c.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u };
		c.extent = { size.width, size.height, 1u };
		d.CmdCopyImage(list, b[0].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, b[1].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &c);
		b[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
		b[0].newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
		b[0].dstAccessMask = 0u;
		b[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
		b[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
		b[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
		b[1].dstAccessMask = 0u;
		b[1].srcQueueFamilyIndex = family; // over to Direct3D 12
		b[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
		d.CmdPipelineBarrier(list, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0u, 0u, nullptr, 0u, nullptr, 2u, b);
		if (d.EndCommandBuffer(list) != VK_SUCCESS)
			return false;

		stages.assign(present.waitSemaphoreCount, VK_PIPELINE_STAGE_TRANSFER_BIT | (converts ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : 0u));
		VkSubmitInfo submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
		submit.waitSemaphoreCount = present.waitSemaphoreCount;
		submit.pWaitSemaphores = present.pWaitSemaphores;
		submit.pWaitDstStageMask = stages.data();
		submit.commandBufferCount = 1u;
		submit.pCommandBuffers = &list;
		submit.signalSemaphoreCount = 1u;
		submit.pSignalSemaphores = &copied[image]; // free again: its last present is over when the game has the image back
		if (d.QueueSubmit(queue, 1u, &submit, fences[i]) != VK_SUCCESS)
			return false;
		++turn;
		present.waitSemaphoreCount = 1u;
		present.pWaitSemaphores = &copied[image];
		{
			std::scoped_lock lock(jobMutex);
			jobs.push_back({ fences[i], number });
		}
		jobChanged.notify_all();
		return true;
	}

	// Everything but the semaphores, which a present may still wait for: they go with the device
	void Drop() noexcept
	{
		if (thread)
		{
			std::unique_lock lock(jobMutex);
			jobChanged.wait_for(lock, std::chrono::seconds(5), [&] { return jobs.empty(); });
		}
		if (device)
		{
			Device& d = *device;
			for (auto& f : fences)
				d.DestroyFence(d.handle, f, nullptr);
			d.DestroyCommandPool(d.handle, pool, nullptr);
			for (uint32_t i = 0; i < kSlots; ++i)
			{
				d.DestroyImage(d.handle, images[i], nullptr);
				d.FreeMemory(d.handle, memories[i], nullptr);
			}
			for (const VkSemaphore s : copied)
				if (s != VK_NULL_HANDLE)
					old.push_back(s);
		}
		for (auto& f : fences)
			f = VK_NULL_HANDLE;
		for (uint32_t i = 0; i < kSlots; ++i)
		{
			images[i] = VK_NULL_HANDLE;
			memories[i] = VK_NULL_HANDLE;
		}
		copied.clear();
		pool = VK_NULL_HANDLE;
		device = nullptr;
		bridge.Close();
	}

	// The game waits for its device before it destroys it
	void Leave(Device* d) noexcept
	{
		if (device == d)
			Drop();
		for (const VkSemaphore s : old)
			d->DestroySemaphore(d->handle, s, nullptr);
		old.clear();
	}

private:
	static constexpr uint32_t kTurns = kSlots + 1u;

	struct Job
	{
		VkFence fence;
		uint64_t number;
	};

	VkResult Import(const Chain& chain, HANDLE handle, uint64_t bytes, VkImage& image, VkDeviceMemory& memory, const char*& where) noexcept
	{
		constexpr auto kType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT;
		Device& d = *device;
		VkExternalMemoryImageCreateInfo external{ VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO };
		external.handleTypes = kType;
		VkImageCreateInfo i{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, &external };
		i.imageType = VK_IMAGE_TYPE_2D;
		i.format = chain.copyFormat;
		i.extent = { chain.size.width, chain.size.height, 1u };
		i.mipLevels = i.arrayLayers = 1u;
		i.samples = VK_SAMPLE_COUNT_1_BIT;
		i.tiling = VK_IMAGE_TILING_OPTIMAL;
		// What the texture allows in Direct3D 12 as well: a driver may lay it out by that
		i.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
		i.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
		where = "an image over the host's texture";
		VkResult r = d.CreateImage(d.handle, &i, nullptr, &image);
		if (r != VK_SUCCESS)
			return r;
		VkMemoryRequirements needs{};
		d.GetImageMemoryRequirements(d.handle, image, &needs);
		VkMemoryWin32HandlePropertiesKHR can{ VK_STRUCTURE_TYPE_MEMORY_WIN32_HANDLE_PROPERTIES_KHR };
		where = "the memory of the host's texture";
		r = d.GetMemoryWin32HandlePropertiesKHR(d.handle, kType, handle, &can);
		if (r != VK_SUCCESS)
			return r;
		VkPhysicalDeviceMemoryProperties all{};
		gMemoryProperties(d.physical, &all);
		const uint32_t bits = needs.memoryTypeBits & can.memoryTypeBits;
		uint32_t type = UINT32_MAX;
		for (uint32_t t = 0; t < all.memoryTypeCount; ++t)
			if ((bits & (1u << t)) != 0u && (type == UINT32_MAX || (all.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0u))
			{
				type = t;
				if ((all.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0u)
					break;
			}
		if (type == UINT32_MAX)
			return VK_ERROR_FEATURE_NOT_PRESENT;
		VkMemoryDedicatedAllocateInfo dedicated{ VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO };
		dedicated.image = image;
		VkImportMemoryWin32HandleInfoKHR from{ VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR, &dedicated };
		from.handleType = kType;
		from.handle = handle;
		VkMemoryAllocateInfo a{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &from };
		a.allocationSize = needs.size > bytes ? needs.size : bytes;
		a.memoryTypeIndex = type;
		r = d.AllocateMemory(d.handle, &a, nullptr, &memory);
		if (r == VK_SUCCESS)
			r = d.BindImageMemory(d.handle, image, memory, 0u);
		return r;
	}

	[[noreturn]] void Work() noexcept
	{
		SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
		for (;;)
		{
			Job job{};
			{
				std::unique_lock lock(jobMutex);
				jobChanged.wait(lock, [&] { return !jobs.empty(); });
				job = jobs.front(); // stays in the queue until it is done: Drop() waits for an empty one
			}
			if (device->WaitForFences(device->handle, 1u, &job.fence, VK_TRUE, 1'000'000'000ull) == VK_SUCCESS)
				bridge.Give(job.number);
			{
				std::scoped_lock lock(jobMutex);
				jobs.pop_front();
			}
			jobChanged.notify_all();
		}
	}

	Device* device = nullptr;
	uint32_t family = 0u, turn = 0u;
	VkExtent2D size{};
	Bridge11 bridge;
	VkImage images[kSlots]{};
	VkDeviceMemory memories[kSlots]{};
	VkCommandPool pool = VK_NULL_HANDLE;
	VkCommandBuffer lists[kTurns]{};
	VkFence fences[kTurns]{};
	std::vector<VkSemaphore> copied; // one for each image of the swap chain
	std::vector<VkSemaphore> old;
	std::vector<VkPipelineStageFlags> stages;

	std::mutex jobMutex;
	std::condition_variable jobChanged;
	std::deque<Job> jobs;
	HANDLE thread = nullptr;
};

Copier& gCopier = *new Copier; // its thread runs until the process ends

PFN_vkVoidFunction Ours(const char* name, bool instanceToo) noexcept;
PFN_vkVoidFunction OursToWait(const char* name, PFN_vkVoidFunction there) noexcept;

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL MyGetInstanceProcAddr(VkInstance instance, const char* name)
{
	const PFN_vkVoidFunction there = gGetInstanceProcAddr(instance, name);
	const PFN_vkVoidFunction ours = there && name ? Ours(name, true) : nullptr;
	const PFN_vkVoidFunction waits = there && name && !ours ? OursToWait(name, there) : nullptr;
	return ours ? ours : waits ? waits : VulkanSceneCall(name, there);
}
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL MyGetDeviceProcAddr(VkDevice device, const char* name)
{
	const PFN_vkVoidFunction there = gGetDeviceProcAddr(device, name);
	const PFN_vkVoidFunction ours = there && name ? Ours(name, false) : nullptr;
	const PFN_vkVoidFunction waits = there && name && !ours ? OursToWait(name, there) : nullptr;
	return ours ? ours : waits ? waits : VulkanSceneCall(name, there);
}

VKAPI_ATTR VkResult VKAPI_CALL MyCreateInstance(const VkInstanceCreateInfo* info, const VkAllocationCallbacks* allocator, VkInstance* instance)
{
	if (!info || !instance || !Front::Get().Active())
		return gCreateInstance(info, allocator, instance);
	uint32_t count = 0u;
	std::vector<VkExtensionProperties> there;
	if (gInstanceExtensions(nullptr, &count, nullptr) == VK_SUCCESS)
	{
		there.resize(count);
		if (gInstanceExtensions(nullptr, &count, there.data()) < VK_SUCCESS)
			there.clear();
	}
	Instance made{};
	if (info->pApplicationInfo && info->pApplicationInfo->apiVersion)
		made.version = info->pApplicationInfo->apiVersion;
	Names names(info->ppEnabledExtensionNames, info->enabledExtensionCount);
	made.properties2 = names.Add(there, VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);
	made.properties2 = names.Add(there, VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME) && made.properties2;
	made.surface2 = names.Add(there, VK_KHR_SURFACE_EXTENSION_NAME) && names.Add(there, VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME);
	VkInstanceCreateInfo mine = *info;
	mine.enabledExtensionCount = static_cast<uint32_t>(names.list.size());
	mine.ppEnabledExtensionNames = names.list.data();
	VkResult r = gCreateInstance(&mine, allocator, instance);
	if (r != VK_SUCCESS)
	{
		made.properties2 = made.surface2 = false;
		r = gCreateInstance(info, allocator, instance);
	}
	if (r == VK_SUCCESS)
	{
		std::scoped_lock lock(gMutex);
		gInstances[*instance] = made;
	}
	return r;
}
VKAPI_ATTR void VKAPI_CALL MyDestroyInstance(VkInstance instance, const VkAllocationCallbacks* allocator)
{
	{
		std::scoped_lock lock(gMutex);
		gInstances.erase(instance);
	}
	gDestroyInstance(instance, allocator);
}

VkInstance InstanceOf(VkPhysicalDevice physical, Instance& of) noexcept
{
	std::scoped_lock lock(gMutex);
	for (const auto& [handle, instance] : gInstances)
	{
		uint32_t count = 0u;
		if (gPhysicalDevices(handle, &count, nullptr) != VK_SUCCESS)
			continue;
		std::vector<VkPhysicalDevice> all(count);
		if (gPhysicalDevices(handle, &count, all.data()) < VK_SUCCESS)
			continue;
		for (const VkPhysicalDevice p : all)
			if (p == physical)
			{
				of = instance;
				return handle;
			}
	}
	return VK_NULL_HANDLE;
}

VKAPI_ATTR VkResult VKAPI_CALL MyCreateDevice(VkPhysicalDevice physical, const VkDeviceCreateInfo* info, const VkAllocationCallbacks* allocator, VkDevice* device)
{
	Instance of{};
	const VkInstance instance = info && device && Front::Get().Active() ? InstanceOf(physical, of) : VK_NULL_HANDLE;
	if (!instance)
		return gCreateDevice(physical, info, allocator, device);
	uint32_t count = 0u;
	std::vector<VkExtensionProperties> there;
	if (gDeviceExtensions(physical, nullptr, &count, nullptr) == VK_SUCCESS)
	{
		there.resize(count);
		if (gDeviceExtensions(physical, nullptr, &count, there.data()) < VK_SUCCESS)
			there.clear();
	}
	// A driver of Vulkan 1.1 may leave out what is a part of that version
	const bool core = of.version >= VK_API_VERSION_1_1;
	Names names(info->ppEnabledExtensionNames, info->enabledExtensionCount);
	bool usable = core || of.properties2;
	for (const char* n : { VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME, VK_KHR_GET_MEMORY_REQUIREMENTS_2_EXTENSION_NAME, VK_KHR_DEDICATED_ALLOCATION_EXTENSION_NAME })
		usable = (names.Add(there, n) || core) && usable;
	usable = names.Add(there, VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME) && usable;
	const bool shows = Names(info->ppEnabledExtensionNames, info->enabledExtensionCount).Add({}, VK_KHR_SWAPCHAIN_EXTENSION_NAME);
	const bool exclusive = shows && of.surface2 && usable && names.Add(there, VK_EXT_FULL_SCREEN_EXCLUSIVE_EXTENSION_NAME);
	VkDeviceCreateInfo mine = *info;
	mine.enabledExtensionCount = static_cast<uint32_t>(names.list.size());
	mine.ppEnabledExtensionNames = names.list.data();
	VkResult r = VK_ERROR_EXTENSION_NOT_PRESENT;
	bool followed = false;
	{
		VulkanSceneEdit edit;
		VkDeviceCreateInfo more = mine;
		if (usable && shows && edit.Add(physical, gFeatures, there, more))
			r = gCreateDevice(physical, &more, allocator, device);
		followed = r == VK_SUCCESS;
	}
	if (!followed && usable && shows)
		r = gCreateDevice(physical, &mine, allocator, device);
	const bool ours = r == VK_SUCCESS;
	if (!ours)
		r = gCreateDevice(physical, info, allocator, device);
	if (r != VK_SUCCESS)
		return r;

	auto* d = new Device;
	d->handle = *device;
	d->physical = physical;
	d->usable = ours;
	d->exclusive = ours && exclusive;
	bool all = true;
#define X(name) \
	d->name = reinterpret_cast<PFN_vk##name>(gGetDeviceProcAddr(*device, "vk" #name)); \
	all = all && d->name;
	XEMFG_VK_DEVICE(X)
#undef X
	d->usable = d->usable && all;
	d->WaitForPresentKHR = reinterpret_cast<PFN_vkWaitForPresentKHR>(gGetDeviceProcAddr(*device, "vkWaitForPresentKHR"));
#ifdef VK_KHR_present_wait2
	d->WaitForPresent2KHR = reinterpret_cast<PFN_vkWaitForPresent2KHR>(gGetDeviceProcAddr(*device, "vkWaitForPresent2KHR"));
#endif
	auto properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(gGetInstanceProcAddr(instance, core ? "vkGetPhysicalDeviceProperties2" : "vkGetPhysicalDeviceProperties2KHR"));
	if (properties2)
	{
		VkPhysicalDeviceIDProperties id{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES };
		VkPhysicalDeviceProperties2 p{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id };
		properties2(physical, &p);
		if (id.deviceLUIDValid)
			std::memcpy(&d->luid, id.deviceLUID, sizeof(d->luid));
	}
	if (shows)
	{
		FrontLog("Vulkan: the game's device %s", d->usable ? "is ready for copies" : ours ? "lacks a function" : "can't have VK_KHR_external_memory_win32: no frames in this game");
		if (followed && d->usable)
			VulkanSceneMade(instance, physical, *device, d->luid, *info, gGetInstanceProcAddr, gGetDeviceProcAddr);
	}
	std::scoped_lock lock(gMutex);
	gDevices[*device] = d;
	return r;
}

VKAPI_ATTR void VKAPI_CALL MyDestroyDevice(VkDevice device, const VkAllocationCallbacks* allocator)
{
	Device* d = nullptr;
	{
		std::scoped_lock lock(gMutex);
		if (const auto it = gDevices.find(device); it != gDevices.end())
		{
			d = it->second;
			gCopier.Leave(d);
			VulkanSceneGone(device); // behind the copies: Direct3D 12 waits for the last ones
			gDevices.erase(it);
			std::erase_if(gQueues, [d](const auto& q) { return q.second.device == d; });
			for (auto c = gChains.begin(); c != gChains.end();)
				if (c->second->device == d)
				{
					delete c->second;
					c = gChains.erase(c);
				}
				else
					++c;
		}
	}
	gDestroyDevice(device, allocator);
	delete d;
}

VKAPI_ATTR VkResult VKAPI_CALL MyCreateSurface(VkInstance instance, const VkWin32SurfaceCreateInfoKHR* info, const VkAllocationCallbacks* allocator, VkSurfaceKHR* surface)
{
	const VkResult r = gCreateSurface(instance, info, allocator, surface);
	if (r == VK_SUCCESS)
	{
		std::scoped_lock lock(gMutex);
		gWindows[*surface] = info->hwnd;
	}
	return r;
}

Device* Find(VkDevice device) noexcept
{
	std::scoped_lock lock(gMutex);
	const auto it = gDevices.find(device);
	return it != gDevices.end() ? it->second : nullptr;
}

VKAPI_ATTR VkResult VKAPI_CALL MyCreateSwapchain(VkDevice device, const VkSwapchainCreateInfoKHR* info, const VkAllocationCallbacks* allocator, VkSwapchainKHR* chain)
{
	Device* const d = Find(device);
	const PFN_vkCreateSwapchainKHR next = d ? d->CreateSwapchainKHR : gCreateSwapchain;
	VkFormat copy = VK_FORMAT_UNDEFINED;
	DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
	VkSurfaceCapabilitiesKHR can{};
	if (!d || !d->usable || !info || !Front::Get().Active() || !Formats(info->imageFormat, copy, format) || info->imageArrayLayers != 1u ||
		(info->flags & VK_SWAPCHAIN_CREATE_PROTECTED_BIT_KHR) || gSurfaceCapabilities(d->physical, info->surface, &can) != VK_SUCCESS ||
		(can.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) == 0u)
		return next(device, info, allocator, chain);

	VkSwapchainCreateInfoKHR mine = *info;
	mine.imageUsage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
	// A driver gives the whole display to a window that covers it, and then nothing is composed over it
	VkSurfaceFullScreenExclusiveInfoEXT never{ VK_STRUCTURE_TYPE_SURFACE_FULL_SCREEN_EXCLUSIVE_INFO_EXT };
	never.fullScreenExclusive = VK_FULL_SCREEN_EXCLUSIVE_DISALLOWED_EXT;
	if (d->exclusive && Front::Get().Borderless() && !InChain(info->pNext, never.sType))
	{
		never.pNext = const_cast<void*>(info->pNext);
		mine.pNext = &never;
	}
	VkResult r = next(device, &mine, allocator, chain);
	if (r != VK_SUCCESS)
		return next(device, info, allocator, chain);

	auto* c = new Chain;
	c->device = d;
	c->size = info->imageExtent;
	c->copyFormat = copy;
	c->format = format;
	c->colorSpace = ColorSpace(info->imageColorSpace);
	uint32_t count = 0u;
	r = d->GetSwapchainImagesKHR(device, *chain, &count, nullptr);
	c->images.resize(count);
	if (r == VK_SUCCESS)
		r = d->GetSwapchainImagesKHR(device, *chain, &count, c->images.data());
	if (r == VK_SUCCESS)
		VulkanSceneImages(device, c->images, c->size.width, c->size.height, copy);
	std::scoped_lock lock(gMutex);
	const auto w = gWindows.find(info->surface);
	c->window = w != gWindows.end() ? w->second : nullptr;
	if (r != VK_SUCCESS || !c->window)
		delete c;
	else
		gChains[*chain] = c;
	return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL MyDestroySwapchain(VkDevice device, VkSwapchainKHR chain, const VkAllocationCallbacks* allocator)
{
	Device* const d = Find(device);
	bool shown = false;
	{
		std::scoped_lock lock(gMutex);
		if (const auto it = gChains.find(chain); it != gChains.end())
		{
			shown = Front::Get().IsMine(it->second);
			if (shown)
			{
				Front::Get().Leave();
				gCopier.Drop(); // waits for the copies out of its images
			}
			delete it->second;
			gChains.erase(it);
		}
	}
	if (shown && VulkanSceneFollows(device))
		LeaveScene();
	(d ? d->DestroySwapchainKHR : gDestroySwapchain)(device, chain, allocator);
}

void NoteQueue(Device* d, uint32_t family, VkQueue queue) noexcept
{
	if (!d || !queue)
		return;
	uint32_t count = 0u;
	gQueueFamilies(d->physical, &count, nullptr);
	std::vector<VkQueueFamilyProperties> all(count);
	gQueueFamilies(d->physical, &count, all.data());
	const VkQueueFlags can = family < count ? all[family].queueFlags : 0u;
	std::scoped_lock lock(gMutex);
	gQueues[queue] = { d, family, (can & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT)) != 0u, (can & VK_QUEUE_COMPUTE_BIT) != 0u };
}
VKAPI_ATTR void VKAPI_CALL MyGetDeviceQueue(VkDevice device, uint32_t family, uint32_t index, VkQueue* queue)
{
	Device* const d = Find(device);
	gGetDeviceQueue(device, family, index, queue);
	NoteQueue(d, family, *queue);
}
VKAPI_ATTR void VKAPI_CALL MyGetDeviceQueue2(VkDevice device, const VkDeviceQueueInfo2* info, VkQueue* queue)
{
	Device* const d = Find(device);
	gGetDeviceQueue2(device, info, queue);
	NoteQueue(d, info->queueFamilyIndex, *queue);
}

// Changes what the present waits for when the picture was copied. True: the scene feed had a look at it
bool OnPresent(VkQueue queue, const Queue& q, VkPresentInfoKHR& present) noexcept
{
	Front& front = Front::Get();
	Picture p{};
	const Chain* chain = nullptr;
	bool followed = false, copied = false;
	{
		std::scoped_lock lock(gMutex);
		uint32_t image = 0u;
		for (uint32_t i = 0; i < present.swapchainCount && !chain; ++i)
		{
			const auto it = gChains.find(present.pSwapchains[i]);
			if (it == gChains.end())
				continue;
			const Chain* const c = it->second;
			DWORD owner = 0;
			GetWindowThreadProcessId(c->window, &owner);
			if (c->size.width < 320u || c->size.height < 200u || owner != GetCurrentProcessId() || !front.Mine(c, Api::Vulkan, c->window, c->size.width, c->size.height))
				continue;
			chain = c;
			image = present.pImageIndices[i];
		}
		if (!chain)
			return false;
		p.api = Api::Vulkan;
		p.window = chain->window;
		p.width = chain->size.width;
		p.height = chain->size.height;
		p.format = static_cast<uint32_t>(chain->format);
		p.colorSpace = static_cast<uint32_t>(chain->colorSpace);
		p.adapter = q.device->luid;
		const Step step = front.Next(p, gCopier.Taken(), [](uint64_t number, uint32_t ms) { gCopier.Drawn(number, ms); });
		if (step == Step::Open)
		{
			const bool open = gCopier.Open(q.device, q.family, *chain, front.Handles());
			if (open)
				VulkanSceneOpen(q.device->handle, front.Handles());
			front.Opened(open);
		}
		followed = VulkanSceneFollows(q.device->handle);
		if (followed && !front.Taking())
		{
			followed = false;
			VulkanSceneIdle(q.device->handle);
		}
		const bool converts = followed && VulkanScenePresent(q.device->handle, present, image < chain->images.size() ? chain->images[image] : VK_NULL_HANDLE, p.width, p.height, q.computes);
		copied = step == Step::Copy && gCopier.On() == q.device && gCopier.Copy(queue, *chain, image, front.Slot(), front.Number(), present, converts);
		if (!followed)
		{
			if (copied)
				front.Handed();
			return false;
		}
	}
	// Without the lock, as in DxgiFront.cpp: the feed asks the game's engine
	VulkanSceneFollow(p.window, p.width, p.height, p.format, front.Shares(), front.Slot(), copied ? front.Number() : 0u);
	std::scoped_lock lock(gMutex);
	if (copied && front.IsMine(chain))
		front.Handed();
	return true;
}

// The numbers that the game gives its pictures, to wait for them by
void NoteNumbers(const VkPresentInfoKHR& present) noexcept
{
	const uint64_t* numbers = nullptr;
	if (const auto* const ids = reinterpret_cast<const VkPresentIdKHR*>(InChain(present.pNext, VK_STRUCTURE_TYPE_PRESENT_ID_KHR)); ids && ids->swapchainCount == present.swapchainCount)
		numbers = ids->pPresentIds;
#ifdef VK_KHR_present_id2
	if (const auto* const ids = reinterpret_cast<const VkPresentId2KHR*>(InChain(present.pNext, VK_STRUCTURE_TYPE_PRESENT_ID_2_KHR)); ids && ids->swapchainCount == present.swapchainCount)
		numbers = ids->pPresentIds;
#endif
	if (!numbers)
		return;
	std::scoped_lock lock(gMutex);
	for (uint32_t i = 0; i < present.swapchainCount; ++i)
		if (const auto it = numbers[i] != 0u ? gChains.find(present.pSwapchains[i]) : gChains.end(); it != gChains.end())
		{
			Chain& c = *it->second;
			c.before = c.newest;
			c.newest = numbers[i];
			c.thread = GetCurrentThreadId();
		}
}

// Which picture a game that waits for `number` is to wait for. Vulkan has no number of pictures on their way that could be one higher: the game waits until the
// display has taken a certain one. Where that is the last one that it showed, there is room for a single picture, and while it is held back (OneMore) it is made
// to wait for the one before that instead. Nothing is left of this afterwards. Another thread that waits isn't the game's beat: DXVK has one for its own
// bookkeeping, and the pictures that its game may have on their way are counted elsewhere
uint64_t WaitsFor(VkSwapchainKHR chain, uint64_t number) noexcept
{
	std::scoped_lock lock(gMutex);
	const auto it = gChains.find(chain);
	if (it == gChains.end() || !Front::Get().IsMine(it->second))
		return number;
	Chain& c = *it->second;
	if (!c.waited)
	{
		c.waited = true;
		FrontLog("Vulkan: the game waits until its pictures are shown%s", c.thread != GetCurrentThreadId() ? ", on another thread" : number == c.newest ? ", each before the next one" : "");
	}
	if (number == 0u || number != c.newest || c.thread != GetCurrentThreadId())
		return number;
	const bool more = c.before != 0u && Front::Get().WantsOneMore();
	if (const uint32_t now = more ? kWaitsOneMore : kWaitsItsOwn; c.waits != now)
	{
		if (const bool says = Front::Get().SaysWaits(); more && says)
			FrontLog("the game waits for its pictures and is held back: it may have one more on its way, 2 instead of 1");
		else if (c.waits == kWaitsOneMore && says)
			FrontLog("the game isn't held back any more: it has its own number of pictures on their way again, 1");
		c.waits = now;
		Front::Get().Waits(now);
	}
	return more ? c.before : number;
}

VKAPI_ATTR VkResult VKAPI_CALL MyWaitForPresent(VkDevice device, VkSwapchainKHR chain, uint64_t number, uint64_t timeout)
{
	Device* const d = Find(device);
	const PFN_vkWaitForPresentKHR next = d && d->WaitForPresentKHR ? d->WaitForPresentKHR : gWaitForPresent.load(std::memory_order_acquire);
	return next(device, chain, WaitsFor(chain, number), timeout);
}
#ifdef VK_KHR_present_wait2
VKAPI_ATTR VkResult VKAPI_CALL MyWaitForPresent2(VkDevice device, VkSwapchainKHR chain, const VkPresentWait2InfoKHR* info)
{
	Device* const d = Find(device);
	const PFN_vkWaitForPresent2KHR next = d && d->WaitForPresent2KHR ? d->WaitForPresent2KHR : gWaitForPresent2.load(std::memory_order_acquire);
	if (!info)
		return next(device, chain, info);
	VkPresentWait2InfoKHR mine = *info;
	mine.presentId = WaitsFor(chain, info->presentId);
	return next(device, chain, &mine);
}
#endif
// For what the game asked for and has. there: what it would have got
PFN_vkVoidFunction OursToWait(const char* name, PFN_vkVoidFunction there) noexcept
{
	if (std::strcmp(name, "vkWaitForPresentKHR") == 0)
	{
		gWaitForPresent.store(reinterpret_cast<PFN_vkWaitForPresentKHR>(there), std::memory_order_release);
		return reinterpret_cast<PFN_vkVoidFunction>(&MyWaitForPresent);
	}
#ifdef VK_KHR_present_wait2
	if (std::strcmp(name, "vkWaitForPresent2KHR") == 0)
	{
		gWaitForPresent2.store(reinterpret_cast<PFN_vkWaitForPresent2KHR>(there), std::memory_order_release);
		return reinterpret_cast<PFN_vkVoidFunction>(&MyWaitForPresent2);
	}
#endif
	return nullptr;
}

VKAPI_ATTR VkResult VKAPI_CALL MyQueuePresent(VkQueue queue, const VkPresentInfoKHR* info)
{
	Queue q{};
	{
		std::scoped_lock lock(gMutex);
		if (const auto it = gQueues.find(queue); it != gQueues.end())
			q = it->second;
	}
	const PFN_vkQueuePresentKHR next = q.device ? q.device->QueuePresentKHR : gQueuePresent;
	if (Inside::Now() || !q.device || !q.device->usable || !q.copies || !info || !Front::Get().Active())
		return next(queue, info);
	Inside inside; // a driver can show it through DXGI
	VkPresentInfoKHR mine = *info;
	const bool followed = OnPresent(queue, q, mine);
	const VkResult r = next(queue, &mine);
	if (r >= VK_SUCCESS)
		NoteNumbers(*info);
	if (followed)
		VulkanSceneShown(r >= VK_SUCCESS);
	return r;
}

PFN_vkVoidFunction Ours(const char* name, bool instanceToo) noexcept
{
	static const struct
	{
		const char* name;
		PFN_vkVoidFunction function;
		bool instance;
	} kAll[] = {
		{ "vkGetInstanceProcAddr", reinterpret_cast<PFN_vkVoidFunction>(&MyGetInstanceProcAddr), true },
		{ "vkCreateInstance", reinterpret_cast<PFN_vkVoidFunction>(&MyCreateInstance), true },
		{ "vkDestroyInstance", reinterpret_cast<PFN_vkVoidFunction>(&MyDestroyInstance), true },
		{ "vkCreateDevice", reinterpret_cast<PFN_vkVoidFunction>(&MyCreateDevice), true },
		{ "vkCreateWin32SurfaceKHR", reinterpret_cast<PFN_vkVoidFunction>(&MyCreateSurface), true },
		{ "vkGetDeviceProcAddr", reinterpret_cast<PFN_vkVoidFunction>(&MyGetDeviceProcAddr), false },
		{ "vkDestroyDevice", reinterpret_cast<PFN_vkVoidFunction>(&MyDestroyDevice), false },
		{ "vkCreateSwapchainKHR", reinterpret_cast<PFN_vkVoidFunction>(&MyCreateSwapchain), false },
		{ "vkDestroySwapchainKHR", reinterpret_cast<PFN_vkVoidFunction>(&MyDestroySwapchain), false },
		{ "vkGetDeviceQueue", reinterpret_cast<PFN_vkVoidFunction>(&MyGetDeviceQueue), false },
		{ "vkGetDeviceQueue2", reinterpret_cast<PFN_vkVoidFunction>(&MyGetDeviceQueue2), false },
		{ "vkQueuePresentKHR", reinterpret_cast<PFN_vkVoidFunction>(&MyQueuePresent), false },
	};
	for (const auto& f : kAll)
		if ((instanceToo || !f.instance) && std::strcmp(name, f.name) == 0)
			return f.function;
	return nullptr;
}
} // namespace

void InstallVulkanFront() noexcept
{
	const HMODULE dll = SystemDll(L"vulkan-1.dll");
	if (!dll)
		return; // no driver with Vulkan
	const auto get = [dll](auto& function, const char* name) noexcept {
		function = Export<std::remove_reference_t<decltype(function)>>(dll, name);
		return function != nullptr;
	};
	const auto hook = [dll](const char* name, auto mine, auto& original) noexcept {
		return HookFunction(reinterpret_cast<void*>(GetProcAddress(dll, name)), mine, original, name);
	};
	if (!get(gInstanceExtensions, "vkEnumerateInstanceExtensionProperties") || !get(gDeviceExtensions, "vkEnumerateDeviceExtensionProperties") ||
		!get(gPhysicalDevices, "vkEnumeratePhysicalDevices") || !get(gQueueFamilies, "vkGetPhysicalDeviceQueueFamilyProperties") ||
		!get(gMemoryProperties, "vkGetPhysicalDeviceMemoryProperties") || !get(gFeatures, "vkGetPhysicalDeviceFeatures") || !get(gSurfaceCapabilities, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR"))
		return;
	// The ones that make things last: what the game gets from them has to be known from the start
	const bool ok = hook("vkQueuePresentKHR", &MyQueuePresent, gQueuePresent) && hook("vkGetDeviceQueue", &MyGetDeviceQueue, gGetDeviceQueue) &&
		hook("vkDestroySwapchainKHR", &MyDestroySwapchain, gDestroySwapchain) && hook("vkCreateSwapchainKHR", &MyCreateSwapchain, gCreateSwapchain) &&
		hook("vkDestroyDevice", &MyDestroyDevice, gDestroyDevice) && hook("vkCreateWin32SurfaceKHR", &MyCreateSurface, gCreateSurface) &&
		hook("vkDestroyInstance", &MyDestroyInstance, gDestroyInstance) && hook("vkGetDeviceProcAddr", &MyGetDeviceProcAddr, gGetDeviceProcAddr) &&
		(!GetProcAddress(dll, "vkGetDeviceQueue2") || hook("vkGetDeviceQueue2", &MyGetDeviceQueue2, gGetDeviceQueue2)) &&
		hook("vkGetInstanceProcAddr", &MyGetInstanceProcAddr, gGetInstanceProcAddr) && hook("vkCreateDevice", &MyCreateDevice, gCreateDevice) &&
		hook("vkCreateInstance", &MyCreateInstance, gCreateInstance);
	if (ok)
		InstallVulkanScene(dll);
	FrontLog("Vulkan: %s", ok ? "ready" : "not all hooks are in");
}

} // namespace xemfg_standalone

#else

namespace xemfg_standalone
{
void InstallVulkanFront() noexcept { FrontLog("Vulkan: this build was made without the Vulkan headers"); }
} // namespace xemfg_standalone

#endif
