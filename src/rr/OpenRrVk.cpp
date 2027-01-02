// SPDX-License-Identifier: GPL-3.0-or-later
//
// How the runtime is asked is from its own header (third_party/openrr/opennr_rr_api.h, ABI 5). What a game gives is in the layouts that NVIDIA's guide for
// DLSS wants from it: all to be read by shaders, and the output in the general one.
#include "OpenRrVk.h"
#include "OpenRrShared.h"
#include "RrHost.h"
#include "VkRecordings.h"

#include "../Log.h"
#include "../StackRoom.h"
#include "../Util.h"
#include "../loader/EarlyLoaderCore.h"

#include <MinHook.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <format>
#include <iterator>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace open_rr
{
using shared::runtime;

namespace
{
// NVSDK_NGX_Resource_VK of an image view
struct Given
{
	VkImageView view;
	VkImage image;
	VkImageSubresourceRange range;
	VkFormat format;
	uint32_t width, height;
	uint32_t kind; // 0: an image view
	bool written;  // it can be written to
};
static_assert(offsetof(Given, image) == 8u && offsetof(Given, range) == 16u && offsetof(Given, format) == 36u && offsetof(Given, kind) == 48u && sizeof(Given) == 56u);

// A device of the game's
struct Device
{
	VkDevice device = VK_NULL_HANDLE;
	VkPhysicalDevice physical = VK_NULL_HANDLE;
	OnrRrVkDevice given{}; // as the runtime has it
	std::string why;       // it can't be used for this. Empty: it can
	LUID card{};
	PFN_vkCreateEvent createEvent = nullptr;
	PFN_vkDestroyEvent destroyEvent = nullptr;
	PFN_vkGetEventStatus statusOf = nullptr;
	PFN_vkResetEvent resetEvent = nullptr;
	PFN_vkCmdSetEvent setEvent = nullptr;
	rr::Recordings<VkEvent> recordings;
};

struct Feature final : NGXHandle, shared::Pictures
{
	std::shared_ptr<Device> on;

	~Feature()
	{
		if (context)
			runtime.First().Destroy(context);
	}
};

// Never taken down, as in OpenRr.cpp, whose mutex is for this as well
struct All
{
	std::mutex knowing;          // for this one alone. The runtime makes and ends devices of its own, also while the other mutex is held
	std::vector<VkDevice> known; // those below
	std::vector<std::shared_ptr<Device>> devices; // the newest last
	std::vector<std::shared_ptr<Feature>> features;
};
All& all = *new All;
bool Forget(VkDevice device) // true: it was known
{
	const std::lock_guard lock(all.knowing);
	return std::erase(all.known, device) != 0u;
}

// What was recorded is over, as far as its events say
bool Ran(const Device& d, VkEvent event) { return d.statusOf(d.device, event) != VK_EVENT_RESET; } // also when the device is lost
void TellOver(const void* list) { runtime.commandOver(const_cast<void*>(list)); }

// One that the game has let go, when it is time to end it
struct Last
{
	std::shared_ptr<Feature> feature;
	~Last()
	{
		if (runtime.commandOver)
		{
			const std::lock_guard lock(shared::Mutex());
			Device& d = *feature->on;
			d.recordings.Rest([&d](VkEvent event) { return Ran(d, event); }, &TellOver);
		}
		feature.reset(); // not under the mutex, it can wait for a thread of the runtime's
	}
};

std::shared_ptr<Device> Of(VkDevice device)
{
	for (const auto& d : all.devices)
		if (d->device == device)
			return d;
	return nullptr;
}

// ---- When the game makes its device ---------------------------------------------------------------------------------------------------------

// "1 of 1, 2 of 2", and whether there is one left that computes
bool QueuesLeft(const VulkanGame& game, VkPhysicalDevice physical, const VkDeviceCreateInfo& info, std::string& all_)
{
	const auto properties = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(game.function(game.instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
	if (!properties)
		return true;
	uint32_t n = 0u;
	properties(physical, &n, nullptr);
	std::vector<VkQueueFamilyProperties> has(n);
	properties(physical, &n, has.data());
	std::vector<rr::QueueFamily> families(n);
	for (uint32_t i = 0u; i < n; ++i)
		families[i] = { (has[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0u, has[i].queueCount, 0u };
	for (uint32_t i = 0u; i < info.queueCreateInfoCount; ++i)
		if (info.pQueueCreateInfos[i].queueFamilyIndex < n)
			families[info.pQueueCreateInfos[i].queueFamilyIndex].taken += info.pQueueCreateInfos[i].queueCount;
	for (const auto& f : families)
		if (f.computes)
			all_ += std::format("{}{} of {}", all_.empty() ? "" : ", ", f.taken, f.has);
	return rr::HasQueueLeft(families);
}

// The game's request with what the runtime adds to it
class Setup
{
public:
	~Setup() { End(VK_NULL_HANDLE, nullptr, nullptr); }
	bool Make(VkPhysicalDevice physical, const VkDeviceCreateInfo* info) { return runtime.vulkan.PrepareVkDevice(physical, info, &with, &made_) == ONR_RR_OK && made_; }
	// It has to hear in each case: until then it can have changed what the game's request points to
	bool End(VkDevice device, uint32_t* family, uint32_t* index) noexcept
	{
		void* const setup = std::exchange(made_, nullptr);
		return setup && runtime.vulkan.FinishVkDevice(setup, device, family, index) == ONR_RR_OK;
	}
	VkDeviceCreateInfo with{};

private:
	void* made_ = nullptr;
};

void GoesAway(VkDevice device) noexcept;

// Every way by which a game can have got vkDestroyDevice: the loader's, and OptiScaler's own in front of it
template <int I> struct DestroyHook
{
	static inline PFN_vkDestroyDevice was = nullptr;
	static inline void* at = nullptr;
	static VKAPI_ATTR void VKAPI_CALL Call(VkDevice device, const VkAllocationCallbacks* allocator)
	{
		GoesAway(device);
		was(device, allocator);
	}
	static bool Put(void* code)
	{
		if (MH_CreateHook(code, reinterpret_cast<void*>(&Call), reinterpret_cast<void**>(&was)) != MH_OK)
			return false;
		if (MH_EnableHook(code) != MH_OK)
			return MH_RemoveHook(code), false;
		at = code;
		return true;
	}
};
bool FollowTheEnd(const VulkanGame& game, PFN_vkGetDeviceProcAddr function, VkDevice device)
{
	const HMODULE loader = GetModuleHandleW(L"vulkan-1.dll");
	void* const codes[] = { loader ? reinterpret_cast<void*>(GetProcAddress(loader, "vkDestroyDevice")) : nullptr,
		reinterpret_cast<void*>(game.function(game.instance, "vkDestroyDevice")), reinterpret_cast<void*>(function(device, "vkDestroyDevice")) };
	bool any = false;
	for (void* const code : codes)
	{
		if (!code)
			continue;
		const auto own = [code](auto hook) { using H = decltype(hook); return code == H::at || code == reinterpret_cast<void*>(&H::Call); };
		if (own(DestroyHook<0>{}) || own(DestroyHook<1>{}) || own(DestroyHook<2>{}))
			any = true;
		// The functions of Vulkan's loader that only pass a call on are too short for it. This one isn't one of them, but it can begin with a jump to where it
		// is, which is as long as the one that is put there
		else if (*static_cast<const uint8_t*>(code) != 0xE9u && game.canBeHooked && !game.canBeHooked(code))
			continue;
		else if (!DestroyHook<0>::at)
			any = DestroyHook<0>::Put(code) || any;
		else if (!DestroyHook<1>::at)
			any = DestroyHook<1>::Put(code) || any;
		else if (!DestroyHook<2>::at)
			any = DestroyHook<2>::Put(code) || any;
	}
	if (any)
		PinThisModule();
	return any;
}

void Know(const VulkanGame& game, VkPhysicalDevice physical, VkDevice device, uint32_t family, uint32_t index, std::string why)
{
	auto d = std::make_shared<Device>();
	d->device = device;
	d->physical = physical;
	d->given = { sizeof(OnrRrVkDevice), game.version ? game.version : VK_API_VERSION_1_3, game.instance, physical, device, family, index };
	if (why.empty())
	{
		const auto function = reinterpret_cast<PFN_vkGetDeviceProcAddr>(game.function(game.instance, "vkGetDeviceProcAddr"));
		const auto properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(game.function(game.instance, "vkGetPhysicalDeviceProperties2"));
		const auto find = [&]<class F>(F& to, const char* name) { to = function ? reinterpret_cast<F>(function(device, name)) : nullptr; return to != nullptr; };
		if (!properties || !find(d->createEvent, "vkCreateEvent") || !find(d->destroyEvent, "vkDestroyEvent") || !find(d->statusOf, "vkGetEventStatus") ||
			!find(d->resetEvent, "vkResetEvent") || !find(d->setEvent, "vkCmdSetEvent"))
			why = "a function of Vulkan's is missing";
		else if (!FollowTheEnd(game, function, device))
			why = "vkDestroyDevice can't be followed, and OpenRR has to end before the game's device does";
		else
		{
			VkPhysicalDeviceIDProperties id{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES };
			VkPhysicalDeviceProperties2 p{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id };
			properties(physical, &p);
			static_assert(sizeof(d->card) >= VK_LUID_SIZE);
			if (id.deviceLUIDValid)
				std::memcpy(&d->card, id.deviceLUID, VK_LUID_SIZE);
			Log::Info("OpenRR: the game's Vulkan device on {} has what it needs, and queue {} of family {} for itself", p.properties.deviceName, index, family);
		}
	}
	if (!why.empty())
		Log::Warn("OpenRR: not on the game's Vulkan device: {}", why);
	d->why = std::move(why);

	const std::lock_guard lock(shared::Mutex());
	std::erase_if(all.devices, [device](const auto& other) { return other->device == device; });
	shared::Now().vulkan = d->why; // the game may not even offer ray reconstruction then
	all.devices.push_back(std::move(d));
	const std::lock_guard knowing(all.knowing);
	if (std::find(all.known.begin(), all.known.end(), device) == all.known.end())
		all.known.push_back(device);
}

void GoesAway(VkDevice device) noexcept
{
	try
	{
		if (!Forget(device))
			return;
		std::shared_ptr<Device> gone;
		std::vector<std::shared_ptr<Feature>> features;
		{
			const std::lock_guard lock(shared::Mutex());
			gone = Of(device);
			if (!gone)
				return;
			std::erase(all.devices, gone);
			std::erase_if(all.features, [&](const auto& f) { return f->on == gone ? features.push_back(f), true : false; });
			if (!features.empty())
				shared::Now() = {};
		}
		if (!gone->why.empty()) // nothing was made on it
			return;
		// The graphics card is at nothing any more: Vulkan wants that from a game before it ends its device
		features.clear();
		shared::EndAllOf(device);
		for (const VkEvent event : gone->recordings.Clear())
			gone->destroyEvent(device, event, nullptr);
		if (runtime.deviceEnds)
			runtime.deviceEnds(device); // it lets go of the rest
		Log::Info("OpenRR: ended with the game's Vulkan device");
	}
	catch (...)
	{
	}
}

// ---- The game's pictures --------------------------------------------------------------------------------------------------------------------

bool IsDepth(VkFormat f) noexcept { return f >= VK_FORMAT_D16_UNORM && f <= VK_FORMAT_D32_SFLOAT_S8_UINT && f != VK_FORMAT_S8_UINT; }

struct Textures final : shared::Textures
{
	const NGXParameter& p;
	std::array<OnrRrVkImage, 24> images{};
	size_t used = 0u;

	explicit Textures(const NGXParameter& parameters) : p(parameters) {}
	static const Given* Of(const NGXParameter& p, const char* name) noexcept
	{
		void* v = nullptr;
		if (p.Get(name, &v) != NGX_SUCCESS || !v)
			return nullptr;
		const auto* const g = static_cast<const Given*>(v);
		return g->kind == 0u && g->image && g->width && g->height ? g : nullptr;
	}
	shared::Seen Look(const char* name, bool output) override
	{
		shared::Seen seen;
		const Given* const g = Of(p, name);
		if (!g || used == images.size())
			return seen;
		const VkImageAspectFlags aspect = g->range.aspectMask;
		const bool one = aspect == VK_IMAGE_ASPECT_COLOR_BIT || aspect == VK_IMAGE_ASPECT_DEPTH_BIT;
		// What NGX asks of a game's views. Where that isn't so the runtime copies the picture
		const VkImageUsageFlags needs = output ? VkImageUsageFlags{ VK_IMAGE_USAGE_STORAGE_BIT } : VkImageUsageFlags{ VK_IMAGE_USAGE_SAMPLED_BIT };
		const VkImageUsageFlags usage = one && (!output || g->written) ? needs : 0u;
		OnrRrVkImage& image = images[used++];
		image = { reinterpret_cast<uint64_t>(g->image), reinterpret_cast<uint64_t>(g->view), static_cast<uint32_t>(g->format), g->width, g->height, g->range.baseMipLevel, g->range.baseArrayLayer, usage };
		seen.resource = &image;
		seen.width = g->width;
		seen.height = g->height;
		seen.state = output ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		const VkFormat f = g->format;
		seen.whole = f == VK_FORMAT_R8_UINT || f == VK_FORMAT_R8_SINT || f == VK_FORMAT_R16_UINT || f == VK_FORMAT_R16_SINT || f == VK_FORMAT_R32_UINT || f == VK_FORMAT_R32_SINT;
		seen.depth = IsDepth(f);
		return seen;
	}
};

// For the log, as rr::Given has it. The formats are Vulkan's
std::string WhatIsGiven(const NGXParameter& p, const Feature& f)
{
	return "on Vulkan " + rr::Given(p, f.flags, f.hardwareDepth, f.packedRoughness, [&p](const char* name, int told) {
		rr::GivenTexture t;
		if (const Given* const g = Textures::Of(p, name))
			t = { true, IsDepth(g->format) || told > 0, g->width, g->height, static_cast<uint32_t>(g->format) };
		return t;
	});
}

// The end of what the runtime has recorded, for Recordings
void Mark(Device& d, VkCommandBuffer list)
{
	VkEvent event = d.recordings.Take();
	if (event)
		d.resetEvent(d.device, event);
	else
	{
		const VkEventCreateInfo info{ VK_STRUCTURE_TYPE_EVENT_CREATE_INFO };
		if (d.createEvent(d.device, &info, nullptr, &event) != VK_SUCCESS)
			event = VK_NULL_HANDLE;
	}
	if (event)
		d.setEvent(list, event, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
	d.recordings.Add(list, event);
}

NGXResult Evaluate(Feature& f, VkCommandBuffer list, const NGXParameter& p)
{
	Device& d = *f.on;
	OnrRrFrame frame{};
	Textures textures(p);
	if (!f.Take(p, textures, frame))
		return NGX_FAIL;
	if (runtime.commandOver)
		d.recordings.Next(list, [&d](VkEvent event) { return Ran(d, event); }, &TellOver);
	const int32_t r = runtime.vulkan.RecordVk(f.context, &frame, list);
	if (r == ONR_RR_OK && runtime.commandOver)
		Mark(d, list);
	return f.Took(r, frame);
}

// ---- NGX ------------------------------------------------------------------------------------------------------------------------------------

constexpr uint32_t kRayReconstruction = 13u;

// What of the game's devices this is, where it can be used
std::shared_ptr<Device> Usable(VkDevice device)
{
	const auto d = Of(device);
	std::string why = !d ? "the game made its Vulkan device without the mod: dlssg_to_xefg_loader.asi has to be in OptiScaler's folder plugins, with LoadAsiPlugins=true, and VulkanHooks on" : d->why;
	if (why.empty())
		return shared::Told(&d->card) ? d : nullptr;
	if (shared::Now().why != why)
		Log::Warn("OpenRR: {}", why);
	shared::Now().why = std::move(why);
	return nullptr;
}

NGXResult Init(unsigned long long, const wchar_t*, VkInstance, VkPhysicalDevice, VkDevice device, PFN_vkGetInstanceProcAddr, PFN_vkGetDeviceProcAddr, uint32_t, const void*)
{
	if (!device)
		return NGX_FAIL_INVALID_PARAMETER;
	try
	{
		const std::lock_guard lock(shared::Mutex());
		return Usable(device) ? NGX_SUCCESS : NGX_FAIL_FEATURE_NOT_SUPPORTED;
	}
	catch (...)
	{
		return NGX_FAIL;
	}
}
NGXResult CreateHere(VkDevice device, VkCommandBuffer list, uint32_t feature, NGXParameter* parameters, NGXHandle** handle)
{
	if (feature != kRayReconstruction)
		return NGX_FAIL_FEATURE_NOT_SUPPORTED;
	if (!device || !list || !parameters || !handle)
		return NGX_FAIL_INVALID_PARAMETER;
	*handle = nullptr;
	try
	{
		const std::lock_guard lock(shared::Mutex());
		auto made = std::make_shared<Feature>();
		bool turned = false;
		if (!made->Begin(*parameters, turned))
			return NGX_FAIL_INVALID_PARAMETER;
		made->on = Usable(device);
		if (!made->on)
			return NGX_FAIL_FEATURE_NOT_SUPPORTED;
		rr::Trying trying(rr::kTriedOpenRr);
		if (!made->Make(nullptr, &made->on->given, turned))
			return NGX_FAIL;
		made->Id = AllocateSharedNGXHandleId();
		made->Api = NGXHandleApi::Vulkan;
		*handle = made.get();
		all.features.push_back(std::move(made));
		trying.made = true;
		return NGX_SUCCESS;
	}
	catch (...)
	{
		return NGX_FAIL;
	}
}
NGXResult CreateFeature1(VkDevice device, VkCommandBuffer list, uint32_t feature, NGXParameter* parameters, NGXHandle** handle)
{
	return stack_room::Do("ray reconstruction's start", [&] { return CreateHere(device, list, feature, parameters, handle); });
}
NGXResult EvaluateFeature(VkCommandBuffer list, const NGXHandle* handle, const NGXParameter* parameters, void*)
{
	if (!list || !parameters || !handle)
		return NGX_FAIL_INVALID_PARAMETER;
	try
	{
		const std::lock_guard lock(shared::Mutex());
		const auto it = std::find_if(all.features.begin(), all.features.end(), [&](const auto& f) { return f.get() == handle; });
		if (it == all.features.end())
			return NGX_FAIL_FEATURE_NOT_FOUND;
		Feature& f = **it;
		if (!std::exchange(f.told, true))
			Log::Info("OpenRR: the game gives {}", WhatIsGiven(*parameters, f));
		const NGXResult r = Evaluate(f, list, *parameters);
		if (r == NGX_SUCCESS)
			rr::Trial().Ran(rr::kTriedOpenRr);
		return r;
	}
	catch (...)
	{
		return NGX_FAIL;
	}
}
NGXResult ReleaseFeature(NGXHandle* handle)
{
	try
	{
		const std::lock_guard lock(shared::Mutex());
		const auto it = std::find_if(all.features.begin(), all.features.end(), [&](const auto& f) { return f.get() == handle; });
		if (it == all.features.end())
			return NGX_SUCCESS;
		auto last = std::make_shared<Last>();
		last->feature = std::move(*it);
		all.features.erase(it);
		const VkDevice device = last->feature->on->device;
		shared::LetGo(std::move(last), device);
		shared::Now() = {};
		rr::Trial().End();
		return NGX_SUCCESS;
	}
	catch (...)
	{
		return NGX_FAIL;
	}
}
// device: null for all of them
NGXResult Shutdown1(VkDevice device)
{
	std::vector<NGXHandle*> left;
	{
		const std::lock_guard lock(shared::Mutex());
		for (const auto& f : all.features)
			if (!device || f->on->device == device)
				left.push_back(f.get());
	}
	for (NGXHandle* const handle : left)
		(void)ReleaseFeature(handle);
	return NGX_SUCCESS;
}
NGXResult Shutdown() { return Shutdown1(VK_NULL_HANDLE); }
} // namespace

bool WantsVulkan() noexcept
{
	if (const int now = options.offered.load(std::memory_order_relaxed); now >= 0)
		return now != 0;
	// OptiScaler hasn't started the plugin yet, but its settings are there. They are under the name of the mod's folder, or of its early loader
	static const bool early = []() noexcept {
		try
		{
			const auto self = ThisModulePath();
			const auto file = EarlyLoader::ResolveOptiScalerIniFromMainDll(self);
			bool on = false;
			for (const std::string& name : { Log::PathToUtf8(self.parent_path().parent_path().filename()), std::string("dlssg_to_xefg_loader") })
				if (EarlyLoader::ParseIniSection(file, "Plugin." + name).TryGetBool("OpenRr", on))
					break;
			if (on)
				Log::Info("OpenRR: on in OptiScaler.ini, so a Vulkan device of the game's gets what it needs");
			return on;
		}
		catch (...)
		{
			return false;
		}
	}();
	return early;
}

VkResult CreateVulkanDevice(PFN_vkCreateDevice next, const VulkanGame& game, VkPhysicalDevice physical, const VkDeviceCreateInfo* info, const VkAllocationCallbacks* allocator,
	VkDevice* device) noexcept
{
	if (!game.instance || !game.function || !physical || !info || !device)
		return next(physical, info, allocator, device);
	VkResult result = VK_ERROR_INITIALIZATION_FAILED;
	bool made = false;
	uint32_t family = 0u, index = 0u;
	std::string why;
	try
	{
		Setup setup;
		if (rr::EndedLast(rr::kTriedOpenRr))
			why = rr::kEndedLast;
		else if (!runtime.Load(why))
			;
		else if (!runtime.vulkan.PrepareVkDevice)
			why = "this OpenNrRrRuntime.dll has nothing for Vulkan games";
		else if (game.version && game.version < VK_API_VERSION_1_3)
			why = std::format("the game asks for Vulkan {}.{}, and OpenRR needs 1.3", VK_API_VERSION_MAJOR(game.version), VK_API_VERSION_MINOR(game.version));
		else if (!setup.Make(physical, info))
		{
			why = runtime.Error(); // before anything else is asked of it
			if (std::string queues; !QueuesLeft(game, physical, *info, queues))
				why = "the graphics card's driver has no queue left for OpenRR, the game takes all that can compute (" + queues + ")";
		}
		else
		{
			const rr::Trying trying(rr::kTriedOpenRr); // a driver can end the game here as well
			result = next(physical, &setup.with, allocator, device);
			made = result == VK_SUCCESS && *device;
			if (!setup.End(made ? *device : VK_NULL_HANDLE, &family, &index) && made)
				why = "OpenRR can't use the device that was made for it: " + runtime.Error();
			else if (!made)
				why = std::format("the driver refused a device with what OpenRR needs ({})", static_cast<int>(result));
		}
	}
	catch (...)
	{
		if (why.empty())
			why = "out of memory";
	}
	if (!made)
		result = next(physical, info, allocator, device);
	if (result == VK_SUCCESS && *device)
		try
		{
			Know(game, physical, *device, family, index, std::move(why));
		}
		catch (...)
		{
		}
	return result;
}

void* VulkanProc(const char* name) noexcept
{
	struct { const char* name; void* is; } const kAll[] = {
		{ "NVSDK_NGX_VULKAN_Init_Ext2", reinterpret_cast<void*>(&Init) },
		{ "NVSDK_NGX_VULKAN_CreateFeature1", reinterpret_cast<void*>(&CreateFeature1) },
		{ "NVSDK_NGX_VULKAN_EvaluateFeature", reinterpret_cast<void*>(&EvaluateFeature) },
		{ "NVSDK_NGX_VULKAN_ReleaseFeature", reinterpret_cast<void*>(&ReleaseFeature) },
		{ "NVSDK_NGX_VULKAN_Shutdown", reinterpret_cast<void*>(&Shutdown) },
		{ "NVSDK_NGX_VULKAN_Shutdown1", reinterpret_cast<void*>(&Shutdown1) },
	};
	for (const auto& f : kAll)
		if (name && std::strcmp(f.name, name) == 0)
			return f.is;
	return nullptr;
}
} // namespace open_rr
