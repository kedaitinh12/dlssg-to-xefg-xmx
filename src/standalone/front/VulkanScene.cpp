// SPDX-License-Identifier: GPL-3.0-or-later
#include "SceneParts.h" // Direct3D's headers first

#if __has_include(<vulkan/vulkan.h>)

#define VK_NO_PROTOTYPES
#define VK_USE_PLATFORM_WIN32_KHR
#include "VulkanScene.h"

#include "Hooks.h"
#include "Scene.h"

#include "scene_feed/live_types.h"
#include "scene_feed/vulkan_calls.h"
#include "scene_feed/vulkan_captures.h"
#include "scene_feed/vulkan_front_device.h"
#include "scene_feed/vulkan_input_ring.h"

#include <dxgi1_6.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>

using Microsoft::WRL::ComPtr;

namespace xemfg_standalone
{
namespace
{
namespace feed = scene_feed::vulkan_front;

// One device: the first that has what it takes. The game's threads that record get to the ring without a lock, and it stays until the device goes
struct Followed
{
	std::unique_ptr<feed::DeviceState> device;
	ComPtr<ID3D12Device> d3d12;
	ComPtr<ID3D12CommandQueue> queue;
	ComPtr<ID3D12Fence> released;        // behind the feed's work with a present's copies. Also what the feed knows the game's chain by
	uint64_t releasedValue = 0u;
	ComPtr<ID3D12Resource> slots[kSlots];
	ComPtr<ID3D12Fence> ready;           // the host's: a picture is in its slot, and what the game drew for it is done
	bool failed = false, took = false, converts = false;
	scene_feed::live::SceneCapture capture; // of the present that is under way
	uint64_t presents = 0u, askedAt = 0u; // askedAt: when the ini was read last
};
Followed& gFollowed = *new Followed; // for the thread that presents, but for `device` and `released`
std::atomic<VkDevice> gDevice{ VK_NULL_HANDLE };
std::atomic<feed::InputRing*> gRing{ nullptr };
std::atomic<bool> gWatching{ false }, gOpen{ false };

feed::InputRing* Ring() noexcept { return gRing.load(std::memory_order_acquire); }

bool Beside(Followed& f) noexcept
{
	const auto factoryOf = Export<HRESULT(WINAPI*)(UINT, REFIID, void**)>(SystemDll(L"dxgi.dll"), "CreateDXGIFactory2");
	const CreateDeviceFn create = PlainCreateDevice();
	ComPtr<IDXGIFactory4> factory;
	ComPtr<IDXGIAdapter1> adapter;
	HRESULT hr = factoryOf && create ? factoryOf(0u, IID_PPV_ARGS(&factory)) : E_NOINTERFACE;
	if (SUCCEEDED(hr)) hr = factory->EnumAdapterByLuid(f.device->luid, IID_PPV_ARGS(&adapter));
	if (SUCCEEDED(hr)) hr = create(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&f.d3d12));
	D3D12_COMMAND_QUEUE_DESC q{};
	q.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
	q.Priority = D3D12_COMMAND_QUEUE_PRIORITY_HIGH;
	if (SUCCEEDED(hr)) hr = f.d3d12->CreateCommandQueue(&q, IID_PPV_ARGS(&f.queue));
	if (SUCCEEDED(hr)) hr = f.d3d12->CreateFence(0u, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&f.released));
	if (FAILED(hr))
	{
		FrontLog("scene: no Direct3D 12 beside the game's Vulkan (0x%08lx)", static_cast<unsigned long>(hr));
		return false;
	}
	f.queue->SetName(L"XeMFG standalone, scene");
	f.device->rings.push_back(std::make_shared<feed::InputRing>(*f.device, f.d3d12.Get(), f.released.Get()));
	gRing.store(f.device->rings.back().get(), std::memory_order_release);
	return true;
}
} // namespace

// ---- The game's device --------------------------------------------------------------------------------------------------------------

VulkanSceneEdit::~VulkanSceneEdit()
{
	if (raised)
		*raised = VK_FALSE;
}

bool VulkanSceneEdit::Add(VkPhysicalDevice physical, PFN_vkGetPhysicalDeviceFeatures ask, const std::vector<VkExtensionProperties>& there, VkDeviceCreateInfo& info)
{
	if (!SceneFeedOn() || gDevice.load(std::memory_order_acquire) || !ask)
		return false;
	VkPhysicalDeviceFeatures can{};
	ask(physical, &can);
	const auto is = [](const char* name) { return std::strcmp(name, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) == 0; };
	names.assign(info.ppEnabledExtensionNames, info.ppEnabledExtensionNames + info.enabledExtensionCount);
	const bool has = std::any_of(names.begin(), names.end(), is);
	if (!can.shaderStorageImageExtendedFormats || (!has && std::none_of(there.begin(), there.end(), [&](const VkExtensionProperties& e) { return is(e.extensionName); })))
	{
		FrontLog("scene: this Vulkan device can't convert the game's depth");
		return false;
	}
	if (!has)
		names.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
	info.enabledExtensionCount = static_cast<uint32_t>(names.size());
	info.ppEnabledExtensionNames = names.data();
	// A device may be told of its features only once: where the game does
	for (auto* s = static_cast<const VkBaseInStructure*>(info.pNext); s; s = s->pNext)
		if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2)
		{
			VkBool32& formats = const_cast<VkPhysicalDeviceFeatures2*>(reinterpret_cast<const VkPhysicalDeviceFeatures2*>(s))->features.shaderStorageImageExtendedFormats;
			if (!formats)
				raised = &formats;
			formats = VK_TRUE;
			return true;
		}
	if (info.pEnabledFeatures)
		features = *info.pEnabledFeatures;
	features.shaderStorageImageExtendedFormats = VK_TRUE;
	info.pEnabledFeatures = &features;
	return true;
}

void VulkanSceneMade(VkInstance instance, VkPhysicalDevice physical, VkDevice device, const LUID& adapter, const VkDeviceCreateInfo& info, PFN_vkGetInstanceProcAddr ofInstance,
	PFN_vkGetDeviceProcAddr ofDevice) noexcept
{
	if (gDevice.load(std::memory_order_acquire) || (adapter.LowPart == 0u && adapter.HighPart == 0))
		return;
	auto d = std::make_unique<feed::DeviceState>();
	d->handle = device;
	d->instance = instance;
	d->physical = physical;
	d->gipa = ofInstance;
	d->luid = adapter;
	bool all = true;
#define X(name) \
	d->name = reinterpret_cast<PFN_vk##name>(ofDevice(device, "vk" #name)); \
	all = all && d->name;
	X(CreateImage) X(DestroyImage) X(GetImageMemoryRequirements) X(AllocateMemory) X(FreeMemory) X(BindImageMemory) X(GetMemoryWin32HandlePropertiesKHR)
	MFG_VK_INPUT_FUNCTIONS(X)
	MFG_VK_OBSERVER_FUNCTIONS(X)
#undef X
	const auto memory = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(ofInstance(instance, "vkGetPhysicalDeviceMemoryProperties"));
	if (!all || !memory)
	{
		FrontLog("scene: this Vulkan device lacks a function");
		return;
	}
	memory(physical, &d->memory);
	for (uint32_t i = 0u; i < info.queueCreateInfoCount; ++i)
		if (std::find(d->families.begin(), d->families.end(), info.pQueueCreateInfos[i].queueFamilyIndex) == d->families.end())
			d->families.push_back(info.pQueueCreateInfos[i].queueFamilyIndex);
	d->inputs = d->observes = true;
	gFollowed = {};
	gFollowed.device = std::move(d);
	gDevice.store(device, std::memory_order_release);
	scene_feed::vulkan_observer::Open(device);
	WatchVulkanScene();
	FrontLog("scene: what this Vulkan device draws is looked at");
}

bool VulkanSceneFollows(VkDevice device) noexcept { return device && gDevice.load(std::memory_order_acquire) == device; }

void VulkanSceneGone(VkDevice device) noexcept
{
	if (!VulkanSceneFollows(device))
		return;
	LeaveScene();
	gOpen = gWatching = false;
	scene_feed::vulkan_observer::Close(device);
	gRing.store(nullptr, std::memory_order_release);
	gDevice.store(VK_NULL_HANDLE, std::memory_order_release);
	WaitFor(gFollowed.released.Get(), gFollowed.releasedValue, 2000u);
	gFollowed = {}; // the ring frees what it has on the game's device, which is idle
}

void VulkanSceneImages(VkDevice device, const std::vector<VkImage>& images, uint32_t width, uint32_t height, VkFormat format) noexcept
{
	if (VulkanSceneFollows(device))
		scene_feed::vulkan_observer::BackImages(images.data(), static_cast<uint32_t>(images.size()), width, height, format);
}

// ---- The game's calls ----------------------------------------------------------------------------------------------------------------

void InstallVulkanScene(HMODULE vulkan) noexcept
{
	if (!SceneFeedOn())
		return;
	auto& entries = scene_feed::vulkan_calls::Entries();
	scene_feed::vulkan_calls::Fill(entries);
	uint32_t hooked = 0u, missing = 0u;
	std::vector<void*> targets;
	for (auto& e : entries)
	{
		void* const target = reinterpret_cast<void*>(GetProcAddress(vulkan, e.name));
		void* original = nullptr;
		if (!target)
			continue; // an extension's, which only the resolvers hand out
		if (MH_CreateHook(target, e.hook, &original) != MH_OK || MH_QueueEnableHook(target) != MH_OK)
		{
			++missing;
			continue;
		}
		e.real->store(original, std::memory_order_release);
		e.exported = true;
		++hooked;
	}
	const MH_STATUS s = MH_ApplyQueued(); // all at once: each time stops the game's threads
	FrontLog("scene: Vulkan's drawing calls: %u%s%s", hooked, missing ? ", not all of them" : "", s == MH_OK ? "" : ", but they couldn't be hooked");
}

PFN_vkVoidFunction VulkanSceneCall(const char* name, PFN_vkVoidFunction there) noexcept { return SceneFeedOn() ? scene_feed::vulkan_calls::Wrap(name, there) : there; }

// ---- With each present ---------------------------------------------------------------------------------------------------------------

bool VulkanSceneOpen(VkDevice device, const Shared& host) noexcept
{
	Followed& f = gFollowed;
	if (!VulkanSceneFollows(device) || f.failed)
		return false;
	gOpen = false;
	if (!f.queue && !Beside(f))
	{
		f.failed = true;
		return false;
	}
	// The host's last textures: nothing of them is wanted any more, and the feed may still read them
	if (!WaitFor(f.released.Get(), f.releasedValue, 2000u))
		return false;
	HRESULT hr = S_OK;
	for (uint32_t i = 0u; SUCCEEDED(hr) && i < kSlots; ++i)
		hr = f.d3d12->OpenSharedHandle(host.slot[i], IID_PPV_ARGS(f.slots[i].ReleaseAndGetAddressOf()));
	if (SUCCEEDED(hr)) hr = f.d3d12->OpenSharedHandle(host.readyFence, IID_PPV_ARGS(f.ready.ReleaseAndGetAddressOf()));
	if (FAILED(hr))
		FrontLog("scene: the host's textures beside the game's Vulkan: 0x%08lx", static_cast<unsigned long>(hr));
	gOpen = SUCCEEDED(hr);
	return gOpen;
}

bool VulkanScenePresent(VkDevice device, const VkPresentInfoKHR& present, VkImage image, uint32_t width, uint32_t height, bool drawn) noexcept
{
	Followed& f = gFollowed;
	feed::InputRing* const ring = Ring();
	f.took = f.converts = false;
	f.capture = {};
	if (!VulkanSceneFollows(device) || !ring || !gOpen)
		return false;
	if (const uint64_t now = GetTickCount64(); f.presents++ == 0u || now - f.askedAt > 1000u) // the menu writes it to the ini
	{
		f.askedAt = now;
		scene_feed::vulkan_observer::Look(WantedInterface());
	}
	feed::InputRing::Taken taken;
	const bool there = ring->Take(present.pWaitSemaphores, present.pWaitSemaphores ? present.waitSemaphoreCount : 0u, taken, image);
	scene_feed::vulkan_observer::Present(width, height, there && taken.runtime != 0u, image);
	f.took = true;
	if (there && (taken.runtime != 0u || drawn))
	{
		f.converts = taken.runtime == 0u; // what the game handed its upscaler was converted there
		f.capture = f.converts ? feed::Observed12(taken) : feed::Scene12(taken);
	}
	feed::WithPicture(f.capture, taken);
	return f.converts;
}

void VulkanSceneIdle(VkDevice device) noexcept
{
	if (!VulkanSceneFollows(device))
		return;
	scene_feed::vulkan_observer::Present(0u, 0u, true); // as if an upscaler's call had brought everything: nothing is counted or copied
	scene_feed::vulkan_observer::Look(false);
	gFollowed.askedAt = 0u;
	LeaveScene();
}

void VulkanSceneConvert(VkCommandBuffer list) noexcept
{
	feed::InputRing* const ring = Ring();
	if (gFollowed.converts && (!ring || !ring->Convert(list)))
		gFollowed.capture = {};
	gFollowed.converts = false;
}

void VulkanSceneFollow(HWND window, uint32_t width, uint32_t height, uint32_t format, Block& block, uint32_t slot, uint64_t number) noexcept
{
	Followed& f = gFollowed;
	feed::InputRing* const ring = Ring();
	if (!f.took || !ring)
		return;
	f.took = false;
	if (number != 0u)
	{
		f.queue->Wait(f.ready.Get(), number);
		ScenePlace p{ reinterpret_cast<IDXGISwapChain*>(f.released.Get()), window, width, height, format, nullptr, f.d3d12.Get(), f.queue.Get() };
		p.picture = f.slots[slot].Get();
		FollowScene(p, block, slot, number);
		f.queue->Signal(f.released.Get(), ++f.releasedValue);
	}
	else
		SceneMissed();
	f.capture = {};
	ring->Release(f.releasedValue);
}

void VulkanSceneShown(bool ok) noexcept
{
	if (gOpen)
		SceneShown(reinterpret_cast<IDXGISwapChain*>(gFollowed.released.Get()), ok ? S_OK : E_FAIL);
}

} // namespace xemfg_standalone

// ---- What the feed asks its Vulkan front ---------------------------------------------------------------------------------------------

bool scene_feed::vulkan_calls::Inside() noexcept { return xemfg_standalone::Inside::Now(); }

namespace scene_feed::vulkan_front
{
using xemfg_standalone::Ring;

bool DeviceReady() noexcept { return xemfg_standalone::gDevice.load(std::memory_order_acquire) != VK_NULL_HANDLE; }
bool Active() noexcept { return xemfg_standalone::gOpen; }
bool Capture(live::SceneCapture& out) noexcept
{
	out = xemfg_standalone::gFollowed.capture;
	return out.depth != nullptr;
}
bool TakesInputs() noexcept
{
	const InputRing* const ring = Ring();
	return Active() && ring && ring->Recording();
}
bool RecordInputs(VkCommandBuffer command, const xess_vulkan::DlssInputs& inputs, uint32_t runtime) noexcept
{
	InputRing* const ring = Ring();
	if (!ring || !ring->Record(command, inputs, runtime))
		return false;
	xemfg_standalone::gWatching = true;
	return true;
}
bool RecordFound(VkCommandBuffer command, const InputRing::Found& found) noexcept
{
	InputRing* const ring = Ring();
	if (!Active() || !ring || !ring->RecordFound(command, found))
		return false;
	xemfg_standalone::gWatching = true;
	return true;
}
void DropShown(VkImage image) noexcept
{
	if (InputRing* const ring = Ring())
		ring->DropShown(image);
}
bool WatchesSubmits() noexcept { return xemfg_standalone::gWatching.load(std::memory_order_acquire); }
void CommandBegun(VkCommandBuffer command) noexcept
{
	if (InputRing* const ring = WatchesSubmits() ? Ring() : nullptr)
		ring->Begun(command);
}
void Submitting(VkQueue, const VkCommandBuffer* commands, uint32_t count, const VkSemaphore* signals, uint32_t signalCount) noexcept
{
	if (InputRing* const ring = Ring())
		ring->Submitting(commands, count, signals, signalCount);
}
void Executing(VkCommandBuffer primary, const VkCommandBuffer* secondaries, uint32_t count) noexcept
{
	if (InputRing* const ring = Ring())
		ring->Executing(primary, secondaries, count);
}
void Describe(char* text, size_t count) noexcept
{
	if (!text || !count)
		return;
	char observer[400]{}, inputs[240] = "no ring";
	vulkan_observer::Describe(observer, sizeof(observer));
	if (InputRing* const ring = Ring())
		ring->Describe(inputs, sizeof(inputs));
	std::snprintf(text, count, "vulkan presents=%llu %s %s", static_cast<unsigned long long>(xemfg_standalone::gFollowed.presents), observer, inputs);
}
} // namespace scene_feed::vulkan_front

#endif
