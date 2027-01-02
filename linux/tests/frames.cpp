// SPDX-License-Identifier: GPL-3.0-or-later
//
// Generated frames of the Linux library, without a game: a scene that is known at every moment goes in the way NativeScaler gives it (its plugin_sdk/DLSSG.md), and what comes
// out is compared with the scene at that moment. Runs on any Vulkan driver, Mesa's software renderer too, and needs libxess_fg.dll where the library looks for it.
//
//   frames LIBRARY [-size WxH] [-frames N] [-pairs N] [-warm SECONDS] [-bits 8|10] [-hudless] [-inverted] [-save FILE] [-against FILE] [-atmost MEAN] [-same] [-quiet]
//     -frames   generated ones between two of the game's, 1 to 5
//     -warm     pairs that don't count, for so long: the library's own kernels are made on a thread, and XeFG's shaders run until they are there
//     -save     what was generated, as raw texels. -against compares with such a file, and with -same every texel has to be it
//     -atmost   how far the frames may be from the scene, on average, in parts of 1023

#include "../src/NGX.h"

#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace
{

[[noreturn]] void Fail(const std::string& what)
{
	std::printf("FAIL %s\n", what.c_str());
	std::fflush(stdout);
	std::_Exit(1);
}
void Ok(VkResult r, const char* what)
{
	if (r != VK_SUCCESS)
		Fail(std::string(what) + " " + std::to_string(r));
}

PFN_vkGetInstanceProcAddr getInstanceProcAddr;
PFN_vkGetDeviceProcAddr getDeviceProcAddr;
VkInstance instance;
VkPhysicalDevice card;
VkDevice device;
VkQueue queue;
VkPhysicalDeviceMemoryProperties memories;
#define VK_FUNCTIONS(X) X(vkCreateImage) X(vkGetImageMemoryRequirements) X(vkAllocateMemory) X(vkBindImageMemory) X(vkCreateImageView) X(vkCreateBuffer) X(vkGetBufferMemoryRequirements) \
	X(vkBindBufferMemory) X(vkMapMemory) X(vkCreateCommandPool) X(vkAllocateCommandBuffers) X(vkBeginCommandBuffer) X(vkEndCommandBuffer) X(vkQueueSubmit) X(vkQueueWaitIdle) \
	X(vkCmdPipelineBarrier) X(vkCmdCopyBufferToImage) X(vkCmdCopyImageToBuffer) X(vkGetDeviceQueue)
#define DECLARE(name) PFN_##name name;
VK_FUNCTIONS(DECLARE)

// ---- NVSDK_NGX_Parameter

struct Parameters final : NGXParameter
{
	struct Value
	{
		double number = 0.0;
		unsigned long long whole = 0u;
		void* pointer = nullptr;
	};
	std::map<std::string, Value> values;
	void Number(const char* name, double v, unsigned long long w) { values[name] = { v, w, nullptr }; }
	void Set(const char* n, unsigned long long v) override { Number(n, double(v), v); }
	void Set(const char* n, float v) override { Number(n, v, static_cast<unsigned long long>(v)); }
	void Set(const char* n, double v) override { Number(n, v, static_cast<unsigned long long>(v)); }
	void Set(const char* n, unsigned int v) override { Number(n, v, v); }
	void Set(const char* n, int v) override { Number(n, v, static_cast<unsigned long long>(v)); }
	void Set(const char* n, ID3D11Resource* v) override { values[n].pointer = v; }
	void Set(const char* n, ID3D12Resource* v) override { values[n].pointer = v; }
	void Set(const char* n, void* v) override { values[n].pointer = v; }
	template <class T> NGXResult Find(const char* n, T* to, const std::function<T(const Value&)>& as) const
	{
		const auto at = values.find(n);
		if (at == values.end())
			return NGX_FAIL;
		*to = as(at->second);
		return NGX_SUCCESS;
	}
	NGXResult Get(const char* n, unsigned long long* v) const override { return Find<unsigned long long>(n, v, [](const Value& x) { return x.whole; }); }
	NGXResult Get(const char* n, float* v) const override { return Find<float>(n, v, [](const Value& x) { return float(x.number); }); }
	NGXResult Get(const char* n, double* v) const override { return Find<double>(n, v, [](const Value& x) { return x.number; }); }
	NGXResult Get(const char* n, unsigned int* v) const override { return Find<unsigned int>(n, v, [](const Value& x) { return static_cast<unsigned int>(x.whole); }); }
	NGXResult Get(const char* n, int* v) const override { return Find<int>(n, v, [](const Value& x) { return static_cast<int>(x.whole); }); }
	NGXResult Get(const char*, ID3D11Resource**) const override { return NGX_FAIL; }
	NGXResult Get(const char*, ID3D12Resource**) const override { return NGX_FAIL; }
	NGXResult Get(const char* n, void** v) const override { return Find<void*>(n, v, [](const Value& x) { return x.pointer; }); }
	void Reset() override { values.clear(); }
};

// ---- Images

uint32_t W = 640u, H = 360u;
bool tenBit = false;

uint32_t MemoryType(uint32_t bits, VkMemoryPropertyFlags wanted)
{
	for (uint32_t i = 0u; i < memories.memoryTypeCount; ++i)
		if (bits >> i & 1u && (memories.memoryTypes[i].propertyFlags & wanted) == wanted)
			return i;
	Fail("no memory of the kind that is needed");
}
struct Picture
{
	VkImage image = VK_NULL_HANDLE;
	NGXResourceVK resource{};
	VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
};
Picture MakePicture(VkFormat format, bool written)
{
	Picture p;
	VkImageCreateInfo i{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
	i.imageType = VK_IMAGE_TYPE_2D;
	i.format = format;
	i.extent = { W, H, 1u };
	i.mipLevels = i.arrayLayers = 1u;
	i.samples = VK_SAMPLE_COUNT_1_BIT;
	i.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | (written ? VK_IMAGE_USAGE_STORAGE_BIT : 0u);
	Ok(vkCreateImage(device, &i, nullptr, &p.image), "vkCreateImage");
	VkMemoryRequirements r{};
	vkGetImageMemoryRequirements(device, p.image, &r);
	VkMemoryAllocateInfo a{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, r.size, MemoryType(r.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) };
	VkDeviceMemory memory;
	Ok(vkAllocateMemory(device, &a, nullptr, &memory), "vkAllocateMemory");
	Ok(vkBindImageMemory(device, p.image, memory, 0u), "vkBindImageMemory");
	const VkImageSubresourceRange all{ VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
	VkImageViewCreateInfo v{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
	v.image = p.image;
	v.viewType = VK_IMAGE_VIEW_TYPE_2D;
	v.format = format;
	v.subresourceRange = all;
	auto& info = p.resource.Resource.ImageViewInfo;
	Ok(vkCreateImageView(device, &v, nullptr, &info.ImageView), "vkCreateImageView");
	info.Image = p.image, info.SubresourceRange = all, info.Format = format, info.Width = W, info.Height = H;
	p.resource.Type = NGX_RESOURCE_VK_TYPE_IMAGE_VIEW;
	p.resource.ReadWrite = written;
	return p;
}
struct Mapped
{
	VkBuffer buffer = VK_NULL_HANDLE;
	uint32_t* texels = nullptr; // 4 bytes each
	void Make()
	{
		VkBufferCreateInfo i{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
		i.size = VkDeviceSize(W) * H * 8u;
		i.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
		Ok(vkCreateBuffer(device, &i, nullptr, &buffer), "vkCreateBuffer");
		VkMemoryRequirements r{};
		vkGetBufferMemoryRequirements(device, buffer, &r);
		VkMemoryAllocateInfo a{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, r.size,
			MemoryType(r.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) };
		VkDeviceMemory memory;
		Ok(vkAllocateMemory(device, &a, nullptr, &memory), "vkAllocateMemory");
		Ok(vkBindBufferMemory(device, buffer, memory, 0u), "vkBindBufferMemory");
		Ok(vkMapMemory(device, memory, 0u, VK_WHOLE_SIZE, 0u, reinterpret_cast<void**>(&texels)), "vkMapMemory");
	}
};
void Turn(VkCommandBuffer list, Picture& p, VkImageLayout to)
{
	VkImageMemoryBarrier b{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
	b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
	b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
	b.oldLayout = p.layout, b.newLayout = to;
	b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.image = p.image;
	b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
	vkCmdPipelineBarrier(list, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0u, 0u, nullptr, 0u, nullptr, 1u, &b);
	p.layout = to;
}
VkBufferImageCopy Whole()
{
	VkBufferImageCopy c{};
	c.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u };
	c.imageExtent = { W, H, 1u };
	return c;
}

// ---- The scene: a wall with a pattern that the camera goes past, a ball in front of it that goes the other way, and with -hudless an interface that stays

constexpr float kWallX = 9.0f, kWallY = 2.0f, kBallX = -14.0f, kBallY = 5.0f; // pixels from one of the game's pictures to the next
struct Color { float r, g, b; };
bool inBall(float x, float y, float t)
{
	const float dx = x - (0.62f * float(W) + kBallX * t), dy = y - (0.45f * float(H) + kBallY * t), r = 0.13f * float(H);
	return dx * dx + dy * dy < r * r;
}
bool inInterface(uint32_t x, uint32_t y) { return y >= H - 40u && y < H - 16u && x >= 24u && x < 24u + W / 3u && (x / 4u + y / 6u) % 3u != 0u; }
Color Scene(float x, float y, float t)
{
	if (inBall(x, y, t))
	{
		const float u = x - kBallX * t, v = y - kBallY * t;
		const float s = 0.5f + 0.5f * std::sin(0.35f * u) * std::sin(0.31f * v);
		return { 0.85f * s + 0.1f, 0.25f + 0.2f * s, 0.15f };
	}
	const float u = x - kWallX * t, v = y - kWallY * t;
	const float a = 0.5f + 0.25f * std::sin(0.071f * u + 0.3f) + 0.25f * std::sin(0.093f * v), b = 0.5f + 0.5f * std::sin(0.21f * u) * std::cos(0.17f * v),
		c = (static_cast<int>(std::floor(u / 24.0f)) + static_cast<int>(std::floor(v / 24.0f))) & 1 ? 0.12f : 0.0f;
	return { 0.75f * a + c, 0.2f + 0.55f * b + c, 0.35f + 0.4f * a * b + c };
}
uint32_t Packed(Color c, bool ten)
{
	const auto at = [](float v, float most) { return static_cast<uint32_t>(std::lround(std::clamp(v, 0.0f, 1.0f) * most)); };
	return ten ? at(c.r, 1023.0f) | at(c.g, 1023.0f) << 10u | at(c.b, 1023.0f) << 20u | 3u << 30u : at(c.r, 255.0f) | at(c.g, 255.0f) << 8u | at(c.b, 255.0f) << 16u | 0xff000000u;
}
Color Unpacked(uint32_t v, bool ten)
{
	return ten ? Color{ float(v & 1023u), float(v >> 10u & 1023u), float(v >> 20u & 1023u) }
			   : Color{ float(v & 255u) * 1023.0f / 255.0f, float(v >> 8u & 255u) * 1023.0f / 255.0f, float(v >> 16u & 255u) * 1023.0f / 255.0f };
}
// Box filtered by 2x2 samples, so that no edge is there or not by rounding
Color Sampled(uint32_t x, uint32_t y, float t)
{
	Color sum{};
	for (int i = 0; i < 4; ++i)
	{
		const Color c = Scene(float(x) + 0.25f + 0.5f * float(i & 1), float(y) + 0.25f + 0.5f * float(i >> 1), t);
		sum.r += c.r * 0.25f, sum.g += c.g * 0.25f, sum.b += c.b * 0.25f;
	}
	return sum;
}

uint32_t Half(float v)
{
	uint32_t bits;
	std::memcpy(&bits, &v, 4u);
	const uint32_t sign = bits >> 16u & 0x8000u;
	const int e = static_cast<int>(bits >> 23u & 255u) - 112;
	return e <= 0 ? sign : sign | static_cast<uint32_t>(e) << 10u | (bits >> 13u & 1023u);
}

} // namespace

int main(int argc, char** argv)
{
	if (argc < 2)
		Fail("usage: frames LIBRARY [-size WxH] [-frames N] [-pairs N] [-warm SECONDS] [-bits 8|10] [-hudless] [-inverted] [-save FILE] [-against FILE] [-atmost MEAN] [-same] [-quiet]");
	uint32_t count = 1u, pairs = 4u;
	double warm = 0.0;
	bool hudless = false, inverted = false, same = false, quiet = false;
	double atMost = 1e9;
	std::string save, against;
	for (int i = 2; i < argc; ++i)
	{
		const std::string a = argv[i];
		const auto next = [&] { return ++i < argc ? argv[i] : (Fail(a + " needs a value"), ""); };
		if (a == "-size") { if (std::sscanf(next(), "%ux%u", &W, &H) != 2) Fail("-size WxH"); }
		else if (a == "-frames") count = static_cast<uint32_t>(std::atoi(next()));
		else if (a == "-pairs") pairs = static_cast<uint32_t>(std::atoi(next()));
		else if (a == "-warm") warm = std::atof(next());
		else if (a == "-bits") tenBit = std::atoi(next()) == 10;
		else if (a == "-hudless") hudless = true;
		else if (a == "-inverted") inverted = true;
		else if (a == "-save") save = next();
		else if (a == "-against") against = next();
		else if (a == "-atmost") atMost = std::atof(next());
		else if (a == "-same") same = true;
		else if (a == "-quiet") quiet = true;
		else Fail("unknown: " + a);
	}

	void* const loader = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
	if (!loader)
		Fail("there is no libvulkan.so.1");
	getInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(loader, "vkGetInstanceProcAddr"));
	const VkApplicationInfo app{ VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "frames", 1u, nullptr, 0u, VK_API_VERSION_1_3 };
	VkInstanceCreateInfo ii{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
	ii.pApplicationInfo = &app;
	Ok(reinterpret_cast<PFN_vkCreateInstance>(getInstanceProcAddr(nullptr, "vkCreateInstance"))(&ii, nullptr, &instance), "vkCreateInstance");
#define INSTANCE(name) const auto name = reinterpret_cast<PFN_##name>(getInstanceProcAddr(instance, #name))
	INSTANCE(vkEnumeratePhysicalDevices);
	INSTANCE(vkGetPhysicalDeviceMemoryProperties);
	INSTANCE(vkGetPhysicalDeviceQueueFamilyProperties);
	INSTANCE(vkGetPhysicalDeviceFeatures2);
	INSTANCE(vkGetPhysicalDeviceProperties);
	INSTANCE(vkEnumerateDeviceExtensionProperties);
	INSTANCE(vkCreateDevice);
	uint32_t n = 1u;
	if (const VkResult r = vkEnumeratePhysicalDevices(instance, &n, &card); (r != VK_SUCCESS && r != VK_INCOMPLETE) || n == 0u)
		Fail("no Vulkan device");
	VkPhysicalDeviceProperties what{};
	vkGetPhysicalDeviceProperties(card, &what);
	vkGetPhysicalDeviceMemoryProperties(card, &memories);
	n = 16u;
	VkQueueFamilyProperties families[16];
	vkGetPhysicalDeviceQueueFamilyProperties(card, &n, families);
	uint32_t family = 0u;
	while (family < n && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT))
		++family;
	// All that the card has of what package/vulkan_requirements.ini asks for
	uint32_t extensionCount = 0u;
	vkEnumerateDeviceExtensionProperties(card, nullptr, &extensionCount, nullptr);
	std::vector<VkExtensionProperties> extensions(extensionCount);
	vkEnumerateDeviceExtensionProperties(card, nullptr, &extensionCount, extensions.data());
	const auto has = [&](const char* name) { return std::any_of(extensions.begin(), extensions.end(), [&](const auto& e) { return std::strcmp(e.extensionName, name) == 0; }); };
	std::vector<const char*> wanted;
	VkPhysicalDeviceVulkan11Features f11{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES };
	VkPhysicalDeviceVulkan12Features f12{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f11 };
	VkPhysicalDeviceVulkan13Features f13{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &f12 };
	VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrices{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, &f13 };
	VkPhysicalDeviceFeatures2 f2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f13 };
	if (has("VK_KHR_cooperative_matrix"))
		wanted.push_back("VK_KHR_cooperative_matrix"), f2.pNext = &matrices;
	vkGetPhysicalDeviceFeatures2(card, &f2);
	const float priority = 1.0f;
	const VkDeviceQueueCreateInfo q{ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0u, family, 1u, &priority };
	VkDeviceCreateInfo di{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2 };
	di.queueCreateInfoCount = 1u;
	di.pQueueCreateInfos = &q;
	di.enabledExtensionCount = static_cast<uint32_t>(wanted.size());
	di.ppEnabledExtensionNames = wanted.data();
	Ok(vkCreateDevice(card, &di, nullptr, &device), "vkCreateDevice");
	getDeviceProcAddr = reinterpret_cast<PFN_vkGetDeviceProcAddr>(getInstanceProcAddr(instance, "vkGetDeviceProcAddr"));
#define LOAD(name) name = reinterpret_cast<PFN_##name>(getDeviceProcAddr(device, #name));
	VK_FUNCTIONS(LOAD)
	vkGetDeviceQueue(device, family, 0u, &queue);
	VkCommandPoolCreateInfo pi{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, family };
	VkCommandPool pool;
	Ok(vkCreateCommandPool(device, &pi, nullptr, &pool), "vkCreateCommandPool");
	VkCommandBufferAllocateInfo ai{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1u };
	VkCommandBuffer list;
	Ok(vkAllocateCommandBuffers(device, &ai, &list), "vkAllocateCommandBuffers");
	const auto record = [&](auto&& what) {
		const VkCommandBufferBeginInfo b{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
		Ok(vkBeginCommandBuffer(list, &b), "vkBeginCommandBuffer");
		what();
		Ok(vkEndCommandBuffer(list), "vkEndCommandBuffer");
		VkSubmitInfo s{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
		s.commandBufferCount = 1u;
		s.pCommandBuffers = &list;
		Ok(vkQueueSubmit(queue, 1u, &s, VK_NULL_HANDLE), "vkQueueSubmit");
		Ok(vkQueueWaitIdle(queue), "vkQueueWaitIdle");
	};

	// ---- The library

	void* const library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
	if (!library)
		Fail(dlerror());
	const auto function = [&]<class T>(T& to, const char* name) {
		if (to = reinterpret_cast<T>(dlsym(library, name)); !to)
			Fail(std::string(name) + " is missing");
	};
	NGXResult (*init)(unsigned long long, const wchar_t*, VkInstance, VkPhysicalDevice, VkDevice, PFN_vkGetInstanceProcAddr, PFN_vkGetDeviceProcAddr, uint32_t, const NGXParameter*);
	NGXResult (*populate)(NGXParameter*);
	NGXResult (*create)(VkDevice, VkCommandBuffer, uint32_t, const NGXParameter*, NGXHandle**);
	NGXResult (*evaluate)(VkCommandBuffer, const NGXHandle*, const NGXParameter*, void*);
	NGXResult (*release)(NGXHandle*);
	NGXResult (*shutdown)(VkDevice);
	function(init, "NVSDK_NGX_VULKAN_Init_Ext2");
	function(populate, "NVSDK_NGX_VULKAN_PopulateParameters_Impl");
	function(create, "NVSDK_NGX_VULKAN_CreateFeature1");
	function(evaluate, "NVSDK_NGX_VULKAN_EvaluateFeature");
	function(release, "NVSDK_NGX_VULKAN_ReleaseFeature");
	function(shutdown, "NVSDK_NGX_VULKAN_Shutdown1");
	const auto good = [](NGXResult r, const char* what) {
		if (r != NGX_SUCCESS)
		{
			char text[80];
			std::snprintf(text, sizeof(text), "%s says %08x", what, r);
			Fail(text);
		}
	};
	Parameters p;
	good(populate(&p), "PopulateParameters");
	if (p.values["FrameGeneration.Available"].whole != 1u)
		Fail("frame generation isn't available: is libxess_fg.dll there?");
	good(init(0u, L"", instance, card, device, getInstanceProcAddr, getDeviceProcAddr, 0x15u, &p), "Init");

	const VkFormat colors = tenBit ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : VK_FORMAT_R8G8B8A8_UNORM;
	Picture back = MakePicture(colors, false), bare = MakePicture(colors, false), depth = MakePicture(VK_FORMAT_R32_SFLOAT, false), motion = MakePicture(VK_FORMAT_R16G16_SFLOAT, false);
	std::vector<Picture> outputs;
	for (uint32_t i = 0u; i < count; ++i)
		outputs.push_back(MakePicture(colors, true));
	Mapped up[4], down;
	for (Mapped& m : up)
		m.Make();
	down.Make();

	p.Set("Width", W);
	p.Set("Height", H);
	p.Set("DLSSG.BackbufferFormat", static_cast<unsigned int>(colors));
	NGXHandle* handle = nullptr;
	record([&] { good(create(device, list, NGX_FEATURE_FRAME_GENERATION, &p, &handle), "CreateFeature"); });

	p.Set("DLSSG.Backbuffer", static_cast<void*>(&back.resource));
	p.Set("DLSSG.Depth", static_cast<void*>(&depth.resource));
	p.Set("DLSSG.MVecs", static_cast<void*>(&motion.resource));
	if (hudless)
		p.Set("DLSSG.HUDLess", static_cast<void*>(&bare.resource));
	p.Set("OptiScaler.DLSSG.InputLayout", static_cast<unsigned int>(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL));
	p.Set("DLSSG.MultiFrameCount", count);
	p.Set("DLSSG.MvecScaleX", 1.0f);
	p.Set("DLSSG.MvecScaleY", 1.0f);
	p.Set("DLSSG.DepthInverted", inverted ? 1u : 0u);
	p.Set("DLSSG.CameraMotionIncluded", 1u);
	p.Set("DLSSG.EnableInterp", 1u);
	p.Set("DLSSG.CameraFwdZ", 1.0f);

	std::vector<uint32_t> made;
	double worst = 0.0;
	const auto show = [&](uint32_t pair, bool counts)
	{
		const float t = float(pair);
		for (uint32_t y = 0u; y < H; ++y)
			for (uint32_t x = 0u; x < W; ++x)
			{
				const uint32_t at = y * W + x;
				const uint32_t scene = Packed(Sampled(x, y, t), tenBit);
				up[0].texels[at] = inInterface(x, y) && hudless ? Packed({ 0.95f, 0.95f, 0.9f }, tenBit) : scene;
				up[1].texels[at] = scene;
				const bool ball = inBall(float(x) + 0.5f, float(y) + 0.5f, t);
				const float z = inverted ? ball ? 0.5f : 0.1f : ball ? 0.5f : 0.9f;
				std::memcpy(up[2].texels + at, &z, 4u);
				up[3].texels[at] = ball ? Half(-kBallX) | Half(-kBallY) << 16u : Half(-kWallX) | Half(-kWallY) << 16u;
			}
		record([&] {
			Picture* const to[]{ &back, &bare, &depth, &motion };
			const VkBufferImageCopy c = Whole();
			for (uint32_t i = 0u; i < 4u; ++i)
			{
				Turn(list, *to[i], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
				vkCmdCopyBufferToImage(list, up[i].buffer, to[i]->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &c);
				Turn(list, *to[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
			}
		});
		p.Set("DLSSG.Reset", pair == 0u ? 1u : 0u);
		p.Set("DLSSG.BackbufferFrameID", static_cast<unsigned long long>(pair + 1u));
		for (uint32_t i = 0u; i < count; ++i)
		{
			p.Set("DLSSG.MultiFrameIndex", i + 1u);
			p.Set("DLSSG.OutputInterpolated", static_cast<void*>(&outputs[i].resource));
			const auto began = std::chrono::steady_clock::now();
			record([&] {
				Turn(list, outputs[i], VK_IMAGE_LAYOUT_GENERAL);
				good(evaluate(list, handle, &p, nullptr), "EvaluateFeature");
				Turn(list, outputs[i], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
				const VkBufferImageCopy c = Whole();
				vkCmdCopyImageToBuffer(list, outputs[i].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, down.buffer, 1u, &c);
			});
			if (pair == 0u || !counts)
				continue;
			const float moment = float(pair - 1u) + float(i + 1u) / float(count + 1u);
			double sum = 0.0, nearest = 0.0;
			for (uint32_t y = 0u; y < H; ++y)
				for (uint32_t x = 0u; x < W; ++x)
				{
					const uint32_t v = down.texels[y * W + x];
					const Color c = Unpacked(v, tenBit), is = inInterface(x, y) && hudless ? Color{ 0.95f, 0.95f, 0.9f } : Sampled(x, y, moment), was = Unpacked(up[0].texels[y * W + x], tenBit);
					sum += std::fabs(c.r - is.r * 1023.0f) + std::fabs(c.g - is.g * 1023.0f) + std::fabs(c.b - is.b * 1023.0f);
					nearest += std::fabs(c.r - was.r) + std::fabs(c.g - was.g) + std::fabs(c.b - was.b);
				}
			sum /= 3.0 * W * H, nearest /= 3.0 * W * H;
			worst = (std::max)(worst, sum);
			if (!quiet)
				std::printf("pair %u, frame %u of %u: %.2f of 1023 from the scene, %.2f from the game's newer picture, %.0f ms\n", pair, i + 1u, count, sum, nearest,
					std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count());
			if (nearest < 0.01)
				Fail("it's the game's picture once more, and not a generated one");
			made.insert(made.end(), down.texels, down.texels + size_t(W) * H);
		}
	};
	const auto start = std::chrono::steady_clock::now();
	while (std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() < warm)
		for (uint32_t pair = 0u; pair < 2u; ++pair)
			show(pair, false);
	for (uint32_t pair = 0u; pair <= pairs; ++pair)
		show(pair, true);
	good(release(handle), "ReleaseFeature");
	good(shutdown(device), "Shutdown");

	if (!save.empty() && !std::ofstream(save, std::ios::binary).write(reinterpret_cast<const char*>(made.data()), static_cast<std::streamsize>(made.size() * 4u)))
		Fail("writing " + save);
	if (!against.empty())
	{
		std::vector<uint32_t> other(made.size());
		std::ifstream in(against, std::ios::binary);
		if (!in.read(reinterpret_cast<char*>(other.data()), static_cast<std::streamsize>(other.size() * 4u)))
			Fail("reading " + against);
		double sum = 0.0, most = 0.0;
		size_t others = 0u;
		for (size_t i = 0u; i < made.size(); ++i)
			if (made[i] != other[i])
			{
				const Color a = Unpacked(made[i], tenBit), b = Unpacked(other[i], tenBit);
				const double off = (std::max)({ std::fabs(a.r - b.r), std::fabs(a.g - b.g), std::fabs(a.b - b.b) });
				sum += off, most = (std::max)(most, off), ++others;
			}
		std::printf("against %s: %zu of %zu texels differ, by %.3f of 1023 on average and %.0f at most\n", against.c_str(), others, made.size(), sum / double(made.size()), most);
		if (same && others != 0u)
			Fail("they have to be the same");
	}
	std::printf("%s on %s, %ux%u %uX, %u bits%s%s: at most %.2f of 1023 from the scene\n", worst <= atMost ? "PASS" : "FAIL", what.deviceName, W, H, count + 1u, tenBit ? 10u : 8u,
		hudless ? ", without interface too" : "", inverted ? ", depth inverted" : "", worst);
	std::fflush(stdout);
	std::_Exit(worst <= atMost ? 0 : 1);
}
