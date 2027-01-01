#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Vulkan for end_to_end.cpp, on a software renderer if there is one

#include "gpu.h"

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <tlhelp32.h>

#include <algorithm>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <string>

#define END_TO_END_VK(X)                                                                                                                              \
	X(vkGetDeviceQueue) X(vkCreateCommandPool) X(vkAllocateCommandBuffers) X(vkBeginCommandBuffer) X(vkEndCommandBuffer) X(vkCreateFence)                \
	X(vkResetFences) X(vkWaitForFences) X(vkQueueSubmit) X(vkCreateImage) X(vkGetImageMemoryRequirements) X(vkBindImageMemory) X(vkCreateImageView)     \
	X(vkCreateBuffer) X(vkGetBufferMemoryRequirements) X(vkBindBufferMemory) X(vkDestroyBuffer) X(vkAllocateMemory) X(vkFreeMemory) X(vkMapMemory)      \
	X(vkCmdPipelineBarrier) X(vkCmdCopyBufferToImage) X(vkCmdCopyImageToBuffer)

// A software renderer that doesn't get done is making a shader (its own code, or LLVM's in it) or is in one (code that no module has). Which threads
// use the processor during a second, and where each of them is at five moments of it
inline void SayWhatRuns()
{
	const auto used = [](HANDLE thread) {
		FILETIME made{}, ended{}, kernel{}, user{};
		GetThreadTimes(thread, &made, &ended, &kernel, &user);
		return (static_cast<uint64_t>(user.dwHighDateTime) << 32 | user.dwLowDateTime) / 10000u; // ms
	};
	struct Thread { HANDLE handle; DWORD id; uint64_t before; };
	std::vector<Thread> threads;
	const HANDLE all = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0u);
	THREADENTRY32 e{ sizeof(e) };
	for (BOOL more = Thread32First(all, &e); more; more = Thread32Next(all, &e))
		if (e.th32OwnerProcessID == GetCurrentProcessId() && e.th32ThreadID != GetCurrentThreadId())
			if (const HANDLE h = OpenThread(THREAD_GET_CONTEXT | THREAD_SUSPEND_RESUME | THREAD_QUERY_INFORMATION, FALSE, e.th32ThreadID)) threads.push_back({ h, e.th32ThreadID, used(h) });
	CloseHandle(all);
	Sleep(1000u);
	for (const Thread& t : threads)
	{
		const uint64_t ms = used(t.handle) - t.before;
		if (ms >= 100u)
		{
			std::printf("thread %lu used %llu ms of a second, %llu s in all:", t.id, static_cast<unsigned long long>(ms), static_cast<unsigned long long>(used(t.handle) / 1000u));
			for (int i = 0; i < 5; ++i, Sleep(20u))
			{
				alignas(16) CONTEXT c{};
				c.ContextFlags = CONTEXT_CONTROL;
				SuspendThread(t.handle);
				const BOOL known = GetThreadContext(t.handle, &c);
				ResumeThread(t.handle);
				HMODULE module = nullptr;
				char name[MAX_PATH] = "code of no module";
				if (known && GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, reinterpret_cast<const char*>(c.Rip), &module))
					GetModuleFileNameA(module, name, MAX_PATH);
				const char* last = std::strrchr(name, '\\');
				std::printf(" %s+%llx", last ? last + 1 : name, static_cast<unsigned long long>(c.Rip - reinterpret_cast<uint64_t>(module)));
			}
			std::printf("\n");
		}
		CloseHandle(t.handle);
	}
	std::fflush(stdout);
}

class Vulkan final : public Gpu
{
public:
	explicit Vulkan(bool listening, std::string engineName = {}) : listen(listening), engine(std::move(engineName)) {}

	// The mod's hooks have to be there before the game makes its device
	HMODULE Start(const char* dll, const std::function<bool(HMODULE)>& init) override
	{
		const HMODULE loader = LoadLibraryA("vulkan-1.dll");
		if (!loader) Stop("vulkan-1.dll", static_cast<long>(GetLastError()));
		const HMODULE mod = Load(dll);
		const auto start = Export<NGXResult (*)(unsigned long long, const wchar_t*, void*, void*, void*, void*, void*, const void*, uint32_t)>(mod, "NVSDK_NGX_VULKAN_Init");
		create = Export<decltype(create)>(mod, "NVSDK_NGX_VULKAN_CreateFeature1");
		evaluate = Export<decltype(evaluate)>(mod, "NVSDK_NGX_VULKAN_EvaluateFeature");
		release = Export<decltype(release)>(mod, "NVSDK_NGX_VULKAN_ReleaseFeature");
		if (!init(mod)) return nullptr;

		const auto gipa = Export<PFN_vkGetInstanceProcAddr>(loader, "vkGetInstanceProcAddr");
		const auto createInstance = Export<PFN_vkCreateInstance>(loader, "vkCreateInstance");
		VkApplicationInfo app{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
		app.apiVersion = VK_API_VERSION_1_3;
		app.pEngineName = engine.empty() ? nullptr : engine.c_str();
		VkInstanceCreateInfo ii{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
		ii.pApplicationInfo = &app;
		VkDebugUtilsMessengerCreateInfoEXT mi{ VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT };
		mi.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
		mi.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT;
		mi.pfnUserCallback = &Complaint;
		mi.pUserData = this;
		const char* const layer = "VK_LAYER_KHRONOS_validation";
		const char* const extensions[] = { VK_EXT_DEBUG_UTILS_EXTENSION_NAME, VK_EXT_LAYER_SETTINGS_EXTENSION_NAME };
		const VkBool32 yes = VK_TRUE, no = VK_FALSE;
		const VkLayerSettingEXT said[] = {
			{ layer, "validate_sync", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1u, &yes }, // whether what is written has been waited for
			{ layer, "enable_message_limit", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1u, &no }, // ten of a kind otherwise
		};
		const VkLayerSettingsCreateInfoEXT settings{ VK_STRUCTURE_TYPE_LAYER_SETTINGS_CREATE_INFO_EXT, nullptr, 2u, said };
		if (listen)
		{
			ii.pNext = &settings;
			ii.enabledLayerCount = 1u;
			ii.ppEnabledLayerNames = &layer;
			ii.enabledExtensionCount = 2u;
			ii.ppEnabledExtensionNames = extensions;
		}
		Check(createInstance(&ii, nullptr, &instance), "vkCreateInstance");
		if (listen)
		{
			const auto messenger = Of<PFN_vkCreateDebugUtilsMessengerEXT>(gipa, "vkCreateDebugUtilsMessengerEXT");
			VkDebugUtilsMessengerEXT m{};
			Check(messenger(instance, &mi, nullptr, &m), "vkCreateDebugUtilsMessengerEXT");
		}

		uint32_t n = 0u;
		const auto gpus = Of<PFN_vkEnumeratePhysicalDevices>(gipa, "vkEnumeratePhysicalDevices");
		gpus(instance, &n, nullptr);
		std::vector<VkPhysicalDevice> all(n);
		gpus(instance, &n, all.data());
		if (all.empty()) Stop("no Vulkan device", 0);
		const auto properties = Of<PFN_vkGetPhysicalDeviceProperties>(gipa, "vkGetPhysicalDeviceProperties");
		VkPhysicalDeviceProperties p{};
		for (const VkPhysicalDevice g : all)
		{
			properties(g, &p);
			physical = g;
			if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) break;
		}
		std::printf("Vulkan %u.%u.%u on %s\n", VK_API_VERSION_MAJOR(p.apiVersion), VK_API_VERSION_MINOR(p.apiVersion), VK_API_VERSION_PATCH(p.apiVersion), p.deviceName);
		Of<PFN_vkGetPhysicalDeviceMemoryProperties>(gipa, "vkGetPhysicalDeviceMemoryProperties")(physical, &memory);

		const float first = 1.0f;
		VkDeviceQueueCreateInfo qi{ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO }; // family 0, which can do everything on what this is meant for
		qi.queueCount = 1u;
		qi.pQueuePriorities = &first;
		VkDeviceCreateInfo di{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
		di.queueCreateInfoCount = 1u;
		di.pQueueCreateInfos = &qi;
		Check(Of<PFN_vkCreateDevice>(gipa, "vkCreateDevice")(physical, &di, nullptr, &device), "vkCreateDevice");
		const auto gdpa = Of<PFN_vkGetDeviceProcAddr>(gipa, "vkGetDeviceProcAddr");
#define X(name)                                                                  \
	name = reinterpret_cast<PFN_##name>(gdpa(device, #name));                    \
	if (!name) Stop(#name, 0);
		END_TO_END_VK(X)
#undef X
		vkGetDeviceQueue(device, 0u, 0u, &queue);
		VkCommandPoolCreateInfo pi{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, 0u };
		Check(vkCreateCommandPool(device, &pi, nullptr, &pool), "vkCreateCommandPool");
		const VkFenceCreateInfo fi{ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
		Check(vkCreateFence(device, &fi, nullptr, &fence), "vkCreateFence");

		const NGXResult r = start(0u, L".", instance, physical, device, reinterpret_cast<void*>(gipa), reinterpret_cast<void*>(gdpa), nullptr, 0x15u);
		if (r != NGX_SUCCESS) Stop("NVSDK_NGX_VULKAN_Init", static_cast<long>(r));
		return mod;
	}

	uint32_t Texture(uint32_t w, uint32_t h, Kind kind, bool eight) override
	{
		Tex& t = textures.emplace_back();
		t.format = kind == Kind::Motion ? VK_FORMAT_R16G16_SFLOAT : kind == Kind::Depth ? VK_FORMAT_D32_SFLOAT :
			eight ? VK_FORMAT_R8G8B8A8_UNORM : VK_FORMAT_A2B10G10R10_UNORM_PACK32;
		t.range = { static_cast<VkImageAspectFlags>(kind == Kind::Depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), 0u, 1u, 0u, 1u };
		t.width = w;
		t.height = h;
		t.readWrite = kind == Kind::Output;
		VkImageCreateInfo ii{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
		ii.imageType = VK_IMAGE_TYPE_2D;
		ii.format = t.format;
		ii.extent = { w, h, 1u };
		ii.mipLevels = ii.arrayLayers = 1u;
		ii.samples = VK_SAMPLE_COUNT_1_BIT;
		ii.tiling = VK_IMAGE_TILING_OPTIMAL;
		ii.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
			(kind == Kind::Output ? VK_IMAGE_USAGE_STORAGE_BIT : kind == Kind::Depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
		Check(vkCreateImage(device, &ii, nullptr, &t.image), "vkCreateImage");
		VkMemoryRequirements need{};
		vkGetImageMemoryRequirements(device, t.image, &need);
		Check(vkBindImageMemory(device, t.image, Allocate(need, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), 0u), "vkBindImageMemory");
		VkImageViewCreateInfo vi{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
		vi.image = t.image;
		vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
		vi.format = t.format;
		vi.subresourceRange = t.range;
		Check(vkCreateImageView(device, &vi, nullptr, &t.view), "vkCreateImageView");

		// DLSS-G has them all in the general layout
		Begin();
		VkImageMemoryBarrier b{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
		b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
		b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
		b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		b.image = t.image;
		b.subresourceRange = t.range;
		vkCmdPipelineBarrier(list, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0u, 0u, nullptr, 0u, nullptr, 1u, &b);
		Run();
		return static_cast<uint32_t>(textures.size() - 1u);
	}

	void Begin() override
	{
		if (used == lists.size())
		{
			lists.emplace_back();
			const VkCommandBufferAllocateInfo ai{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1u };
			Check(vkAllocateCommandBuffers(device, &ai, &lists.back()), "vkAllocateCommandBuffers");
		}
		list = lists[used++];
		VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
		bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
		Check(vkBeginCommandBuffer(list, &bi), "vkBeginCommandBuffer");
	}

	void Upload(uint32_t texture, const void* data) override
	{
		const Tex& t = textures[texture];
		Room from = Make(uint64_t(t.width) * t.height * 4u, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
		std::memcpy(from.at, data, size_t(t.width) * t.height * 4u);
		kept.push_back(from);
		Everything();
		const VkBufferImageCopy c = Whole(t);
		vkCmdCopyBufferToImage(list, from.buffer, t.image, VK_IMAGE_LAYOUT_GENERAL, 1u, &c);
		Everything();
	}

	void Run() override
	{
		Check(vkEndCommandBuffer(list), "vkEndCommandBuffer");
		VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
		si.commandBufferCount = 1u;
		si.pCommandBuffers = &list;
		Check(vkQueueSubmit(queue, 1u, &si, VK_NULL_HANDLE), "vkQueueSubmit");
	}

	void Wait() override
	{
		Check(vkQueueSubmit(queue, 0u, nullptr, fence), "vkQueueSubmit");
		const VkResult done = vkWaitForFences(device, 1u, &fence, VK_TRUE, 300ull * 1000ull * 1000ull * 1000ull);
		if (done == VK_TIMEOUT) SayWhatRuns();
		Check(done, "the queue doesn't get done");
		Check(vkResetFences(device, 1u, &fence), "vkResetFences");
		used = 0u;
		for (const Room& r : kept) Free(r);
		kept.clear();
	}

	void Give(NGXParameter& parameters, const char* name, uint32_t texture) override { parameters.Set(name, static_cast<void*>(&textures[texture])); }
	uint32_t Word() override
	{
		const Room r = Make(sizeof(uint32_t), VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
		std::memset(r.at, 0, sizeof(uint32_t));
		words.push_back({ r.buffer, sizeof(uint32_t), {}, 1u, true });
		wordsAt.push_back(static_cast<const volatile uint32_t*>(r.at));
		return static_cast<uint32_t>(words.size() - 1u);
	}
	void GiveWord(NGXParameter& parameters, const char* name, uint32_t word) override { parameters.Set(name, static_cast<void*>(&words[word])); }
	void TakeWord(uint32_t) override { Everything(); }
	uint32_t ReadWord(uint32_t word) override { return *wordsAt[word]; }
	NGXResult Create(NGXParameter& parameters) override
	{
		Begin();
		const NGXResult r = create(device, list, NGX_FEATURE_FRAME_GENERATION, &parameters, &feature);
		Run();
		Wait();
		return r == NGX_SUCCESS && !feature ? NGX_FAIL : r;
	}
	NGXResult Evaluate(NGXParameter& parameters) override { return evaluate(list, feature, &parameters, nullptr); }
	void Release() override { release(feature); }

	std::vector<uint32_t> Read(uint32_t texture) override
	{
		const Tex& t = textures[texture];
		const Room to = Make(uint64_t(t.width) * t.height * 4u, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
		Begin();
		Everything();
		const VkBufferImageCopy c = Whole(t);
		vkCmdCopyImageToBuffer(list, t.image, VK_IMAGE_LAYOUT_GENERAL, to.buffer, 1u, &c);
		Everything();
		Run();
		Wait();
		std::vector<uint32_t> out(size_t(t.width) * t.height);
		std::memcpy(out.data(), to.at, out.size() * 4u);
		Free(to);
		return out;
	}

	// For a test of an upscaler's calls (tests/ssgi/ssgi_vulkan_test.cpp): the open list, a texture as NGX has it, and its layout for being read alone or back
	void* List() const { return list; }
	void* Given(uint32_t texture) { return &textures[texture]; }
	void Turn(uint32_t texture, bool toRead)
	{
		const Tex& t = textures[texture];
		Turn(t.image, t.range, toRead ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, toRead ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL);
	}
	// What an upscaler would get, which is in that layout: four halves or 32 bits a pixel
	void Keep(const void* resource, bool general)
	{
		Tex t;
		std::memcpy(static_cast<void*>(&t), resource, sizeof(t));
		const VkImageLayout is = general ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		const uint32_t each = t.format == VK_FORMAT_R16G16B16A16_SFLOAT ? 8u : 4u;
		if (got.at) Free(got);
		got = Make(uint64_t(t.width) * t.height * each, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
		gotBytes = size_t(t.width) * t.height * each;
		if (!general) Turn(t.image, t.range, is, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
		Everything();
		const VkBufferImageCopy c = Whole(t);
		vkCmdCopyImageToBuffer(list, t.image, general ? is : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, got.buffer, 1u, &c);
		Everything();
		if (!general) Turn(t.image, t.range, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, is);
	}
	std::vector<uint8_t> Kept() const // after Wait
	{
		const auto* const from = static_cast<const uint8_t*>(got.at);
		return from ? std::vector<uint8_t>(from, from + gotBytes) : std::vector<uint8_t>();
	}

	uint64_t Complaints() override
	{
		const std::lock_guard one(speaking);
		uint64_t all = 0u;
		for (const auto& [text, n] : complaints)
		{
			std::printf("  validation, %u times: %s\n", n, text.c_str());
			all += n;
		}
		complaints.clear();
		return all;
	}

private:
	// NVSDK_NGX_Resource_VK of an image view
	struct Tex
	{
		VkImageView view = VK_NULL_HANDLE;
		VkImage image = VK_NULL_HANDLE;
		VkImageSubresourceRange range{};
		VkFormat format = VK_FORMAT_UNDEFINED;
		uint32_t width = 0u, height = 0u;
		uint32_t type = 0u;
		bool readWrite = false;
	};
	static_assert(sizeof(Tex) == 56);
	// The same of a buffer
	struct Buf
	{
		VkBuffer buffer = VK_NULL_HANDLE;
		uint32_t bytes = 0u, rest[9]{};
		uint32_t type = 1u;
		bool readWrite = true;
	};
	static_assert(sizeof(Buf) == 56 && offsetof(Buf, type) == 48);
	std::deque<Buf> words;
	std::vector<const volatile uint32_t*> wordsAt;
	struct Room
	{
		VkBuffer buffer = VK_NULL_HANDLE;
		VkDeviceMemory memory = VK_NULL_HANDLE;
		void* at = nullptr;
	};

	static void Check(VkResult r, const char* what) { if (r != VK_SUCCESS) Stop(what, r); }
	template <class F> F Of(PFN_vkGetInstanceProcAddr gipa, const char* name)
	{
		const auto f = reinterpret_cast<F>(gipa(instance, name));
		if (!f) Stop(name, 0);
		return f;
	}
	static VKAPI_ATTR VkBool32 VKAPI_CALL Complaint(VkDebugUtilsMessageSeverityFlagBitsEXT, VkDebugUtilsMessageTypeFlagsEXT, const VkDebugUtilsMessengerCallbackDataEXT* data, void* user)
	{
		auto& self = *static_cast<Vulkan*>(user);
		const std::lock_guard one(self.speaking);
		const std::string name = data->pMessageIdName ? data->pMessageIdName : "?";
		std::string text = data->pMessage ? data->pMessage : "";
		// XeFG's network has the textures of signed bytes that it reads as unsigned ones, since it was made SPIR-V. What it gets goes by the view, which is
		// a signed one as it has to be
		if (name == "VUID-vkCmdDispatch-format-07753" && text.find("requires UINT component type") != text.npos && text.find("_SINT") != text.npos) return VK_FALSE;
		text = name + ": " + text.substr(0u, (std::min)(text.find("\nThe Vulkan spec states"), size_t(900)));
		for (size_t at = 0u; (at = text.find("0x", at)) != text.npos;) // another one each time
			text.erase(at, (std::min)(text.find_first_not_of("0123456789abcdefABCDEF", at + 2u), text.size()) - at);
		if (self.complaints.size() < 40u || self.complaints.contains(text)) ++self.complaints[text];
		else ++self.complaints["and others"];
		return VK_FALSE;
	}

	VkDeviceMemory Allocate(const VkMemoryRequirements& need, VkMemoryPropertyFlags flags)
	{
		VkMemoryAllocateInfo ai{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, need.size, 0u };
		while (ai.memoryTypeIndex < memory.memoryTypeCount &&
		       (!(need.memoryTypeBits >> ai.memoryTypeIndex & 1u) || (memory.memoryTypes[ai.memoryTypeIndex].propertyFlags & flags) != flags))
			++ai.memoryTypeIndex;
		VkDeviceMemory m = VK_NULL_HANDLE;
		Check(ai.memoryTypeIndex < memory.memoryTypeCount ? vkAllocateMemory(device, &ai, nullptr, &m) : VK_ERROR_OUT_OF_DEVICE_MEMORY, "vkAllocateMemory");
		return m;
	}
	Room Make(uint64_t bytes, VkBufferUsageFlags usage)
	{
		Room r;
		VkBufferCreateInfo bi{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
		bi.size = bytes;
		bi.usage = usage;
		Check(vkCreateBuffer(device, &bi, nullptr, &r.buffer), "vkCreateBuffer");
		VkMemoryRequirements need{};
		vkGetBufferMemoryRequirements(device, r.buffer, &need);
		r.memory = Allocate(need, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
		Check(vkBindBufferMemory(device, r.buffer, r.memory, 0u), "vkBindBufferMemory");
		Check(vkMapMemory(device, r.memory, 0u, VK_WHOLE_SIZE, 0u, &r.at), "vkMapMemory");
		return r;
	}
	void Free(const Room& r)
	{
		vkDestroyBuffer(device, r.buffer, nullptr);
		vkFreeMemory(device, r.memory, nullptr);
	}
	static VkBufferImageCopy Whole(const Tex& t)
	{
		VkBufferImageCopy c{};
		c.imageSubresource = { t.range.aspectMask, 0u, 0u, 1u };
		c.imageExtent = { t.width, t.height, 1u };
		return c;
	}
	void Turn(VkImage image, const VkImageSubresourceRange& range, VkImageLayout from, VkImageLayout to)
	{
		VkImageMemoryBarrier b{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
		b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
		b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
		b.oldLayout = from;
		b.newLayout = to;
		b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		b.image = image;
		b.subresourceRange = range;
		vkCmdPipelineBarrier(list, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0u, 0u, nullptr, 0u, nullptr, 1u, &b);
	}
	// All that was before is done and can be read, by the CPU as well
	void Everything()
	{
		VkMemoryBarrier b{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
		b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
		b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
		vkCmdPipelineBarrier(list, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0u, 1u, &b, 0u, nullptr, 0u, nullptr);
	}

	bool listen;
	std::string engine;
	VkInstance instance = VK_NULL_HANDLE;
	VkPhysicalDevice physical = VK_NULL_HANDLE;
	VkPhysicalDeviceMemoryProperties memory{};
	VkDevice device = VK_NULL_HANDLE;
	VkQueue queue = VK_NULL_HANDLE;
	VkCommandPool pool = VK_NULL_HANDLE;
	VkFence fence = VK_NULL_HANDLE;
	std::vector<VkCommandBuffer> lists;
	size_t used = 0u;
	VkCommandBuffer list = VK_NULL_HANDLE;
	std::vector<Room> kept; // until the queue is empty
	Room got;               // Keep's
	size_t gotBytes = 0u;
	std::deque<Tex> textures; // the mod gets their addresses
	std::mutex speaking; // the mod's threads make pipelines
	std::map<std::string, uint32_t> complaints;
#define X(name) PFN_##name name = nullptr;
	END_TO_END_VK(X)
#undef X

	NGXResult (*create)(void*, void*, uint32_t, NGXParameter*, NGXHandle**) = nullptr;
	NGXResult (*evaluate)(void*, const NGXHandle*, NGXParameter*, void*) = nullptr;
	NGXResult (*release)(NGXHandle*) = nullptr;
	NGXHandle* feature = nullptr;
};
#undef END_TO_END_VK
