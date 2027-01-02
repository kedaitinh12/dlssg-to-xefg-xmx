// SPDX-License-Identifier: GPL-3.0-or-later
//
// HUD alpha blending of the Vulkan route (src/vulkan/shaders/xefg_hud_tier.comp, HUD_MODE 6) on a Vulkan device, llvmpipe in CI, against the same
// in HudTierPolicy.h, which policy_test.cpp looks at.
//
//   hud_alpha_gpu_test <hud_alpha_composite_rgba8.spv> <hud_alpha_composite_rgb10a2.spv> [<hud_grain_look_rgba8.spv> <hud_grain_look_rgb10a2.spv>
//     <hud_grained_rgba8.spv> <hud_grained_rgb10a2.spv>]
//
// With the last four also what they make of a film grain (src/HudGrain.h, HUD_MODE 7 and 8), which the game adds after its picture without interface:
// that it's found, the same as by HudGrain.h, that the generated scene isn't dotted with the old one's pixels, and that Cleaner UI can use that picture.

#include "HudGrain.h"
#include "HudTierPolicy.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <vector>

namespace
{
constexpr int W = 157, H = 93;
using Picture = std::vector<uint32_t>;

void Must(VkResult r, const char* what)
{
	if (r == VK_SUCCESS) return;
	std::printf("FAIL: %s, %d\n", what, static_cast<int>(r));
	std::exit(1);
}

struct Gpu
{
	VkPhysicalDevice physical = VK_NULL_HANDLE;
	VkDevice device = VK_NULL_HANDLE;
	VkQueue queue = VK_NULL_HANDLE;
	uint32_t family = 0u;
	VkCommandPool pool = VK_NULL_HANDLE;
	VkCommandBuffer list = VK_NULL_HANDLE;

	Gpu()
	{
		const VkApplicationInfo app{ VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "hud_alpha_gpu_test", 1, nullptr, 0, VK_API_VERSION_1_3 };
		VkInstanceCreateInfo info{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
		info.pApplicationInfo = &app;
		VkInstance instance = VK_NULL_HANDLE;
		Must(vkCreateInstance(&info, nullptr, &instance), "vkCreateInstance");
		uint32_t n = 1u;
		const VkResult found = vkEnumeratePhysicalDevices(instance, &n, &physical);
		if ((found != VK_SUCCESS && found != VK_INCOMPLETE) || n == 0u) Must(VK_ERROR_INITIALIZATION_FAILED, "a Vulkan device");
		VkPhysicalDeviceProperties properties{};
		vkGetPhysicalDeviceProperties(physical, &properties);
		std::printf("on %s\n", properties.deviceName);

		vkGetPhysicalDeviceQueueFamilyProperties(physical, &n, nullptr);
		std::vector<VkQueueFamilyProperties> families(n);
		vkGetPhysicalDeviceQueueFamilyProperties(physical, &n, families.data());
		while (family < n && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++family;
		const float priority = 1.0f;
		VkDeviceQueueCreateInfo q{ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
		q.queueFamilyIndex = family;
		q.queueCount = 1u;
		q.pQueuePriorities = &priority;
		VkPhysicalDeviceFeatures features{};
		features.shaderStorageImageExtendedFormats = VK_TRUE; // rgb10_a2
		VkDeviceCreateInfo d{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
		d.queueCreateInfoCount = 1u;
		d.pQueueCreateInfos = &q;
		d.pEnabledFeatures = &features;
		Must(vkCreateDevice(physical, &d, nullptr, &device), "vkCreateDevice");
		vkGetDeviceQueue(device, family, 0u, &queue);
		const VkCommandPoolCreateInfo p{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, family };
		Must(vkCreateCommandPool(device, &p, nullptr, &pool), "vkCreateCommandPool");
		const VkCommandBufferAllocateInfo a{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1u };
		Must(vkAllocateCommandBuffers(device, &a, &list), "vkAllocateCommandBuffers");
	}

	VkDeviceMemory Memory(const VkMemoryRequirements& needs, VkMemoryPropertyFlags flags)
	{
		VkPhysicalDeviceMemoryProperties has{};
		vkGetPhysicalDeviceMemoryProperties(physical, &has);
		uint32_t type = 0u;
		while (type < has.memoryTypeCount && (!(needs.memoryTypeBits & (1u << type)) || (has.memoryTypes[type].propertyFlags & flags) != flags)) ++type;
		const VkMemoryAllocateInfo info{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, needs.size, type };
		VkDeviceMemory memory = VK_NULL_HANDLE;
		Must(vkAllocateMemory(device, &info, nullptr, &memory), "vkAllocateMemory");
		return memory;
	}

	template <class T> void Run(T&& record)
	{
		const VkCommandBufferBeginInfo begin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr };
		Must(vkBeginCommandBuffer(list, &begin), "vkBeginCommandBuffer");
		record();
		Must(vkEndCommandBuffer(list), "vkEndCommandBuffer");
		VkSubmitInfo submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
		submit.commandBufferCount = 1u;
		submit.pCommandBuffers = &list;
		Must(vkQueueSubmit(queue, 1u, &submit, VK_NULL_HANDLE), "vkQueueSubmit");
		Must(vkQueueWaitIdle(queue), "vkQueueWaitIdle");
	}

	void Barrier(VkAccessFlags before = VK_ACCESS_MEMORY_WRITE_BIT, VkAccessFlags after = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT)
	{
		const VkMemoryBarrier all{ VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, before, after };
		vkCmdPipelineBarrier(list, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &all, 0, nullptr, 0, nullptr);
	}
};

struct Buffer
{
	VkBuffer buffer = VK_NULL_HANDLE;
	uint32_t* data = nullptr;

	Buffer(Gpu& gpu, VkDeviceSize bytes, VkBufferUsageFlags usage)
	{
		VkBufferCreateInfo info{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
		info.size = bytes;
		info.usage = usage;
		Must(vkCreateBuffer(gpu.device, &info, nullptr, &buffer), "vkCreateBuffer");
		VkMemoryRequirements needs{};
		vkGetBufferMemoryRequirements(gpu.device, buffer, &needs);
		const VkDeviceMemory memory = gpu.Memory(needs, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
		Must(vkBindBufferMemory(gpu.device, buffer, memory, 0), "vkBindBufferMemory");
		void* at = nullptr;
		Must(vkMapMemory(gpu.device, memory, 0, VK_WHOLE_SIZE, 0, &at), "vkMapMemory");
		data = static_cast<uint32_t*>(at);
	}
};

struct Image
{
	VkImage image = VK_NULL_HANDLE;
	VkImageView view = VK_NULL_HANDLE;

	Image(Gpu& gpu, VkFormat format)
	{
		VkImageCreateInfo info{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
		info.imageType = VK_IMAGE_TYPE_2D;
		info.format = format;
		info.extent = { W, H, 1 };
		info.mipLevels = info.arrayLayers = 1u;
		info.samples = VK_SAMPLE_COUNT_1_BIT;
		info.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
		Must(vkCreateImage(gpu.device, &info, nullptr, &image), "vkCreateImage");
		VkMemoryRequirements needs{};
		vkGetImageMemoryRequirements(gpu.device, image, &needs);
		Must(vkBindImageMemory(gpu.device, image, gpu.Memory(needs, 0), 0), "vkBindImageMemory");
		VkImageViewCreateInfo v{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
		v.image = image;
		v.viewType = VK_IMAGE_VIEW_TYPE_2D;
		v.format = format;
		v.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
		Must(vkCreateImageView(gpu.device, &v, nullptr, &view), "vkCreateImageView");
	}
};

const VkBufferImageCopy kWhole{ 0, 0, 0, { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, { 0, 0, 0 }, { W, H, 1 } };

struct Shader
{
	VkDescriptorSet set = VK_NULL_HANDLE;
	VkPipelineLayout layout = VK_NULL_HANDLE;
	VkPipeline pipeline = VK_NULL_HANDLE;

	Shader(Gpu& gpu, const char* path, const std::array<const Image*, 5>& images, const Buffer& counter)
	{
		std::ifstream file(path, std::ios::binary);
		const std::vector<char> code{ std::istreambuf_iterator<char>(file), {} };
		if (code.size() < 20u || code.size() % 4u) Must(VK_ERROR_INITIALIZATION_FAILED, path);
		std::vector<uint32_t> words(code.size() / 4u);
		std::memcpy(words.data(), code.data(), code.size());

		VkDescriptorSetLayoutBinding bindings[6]{};
		for (uint32_t i = 0; i < 6u; ++i)
			bindings[i] = { i, i == 3u ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
		const VkDescriptorSetLayoutCreateInfo s{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 6, bindings };
		VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
		Must(vkCreateDescriptorSetLayout(gpu.device, &s, nullptr, &setLayout), "vkCreateDescriptorSetLayout");
		const VkPushConstantRange push{ VK_SHADER_STAGE_COMPUTE_BIT, 0, 16 };
		const VkPipelineLayoutCreateInfo l{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &setLayout, 1, &push };
		Must(vkCreatePipelineLayout(gpu.device, &l, nullptr, &layout), "vkCreatePipelineLayout");
		const VkShaderModuleCreateInfo m{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, code.size(), words.data() };
		VkShaderModule module = VK_NULL_HANDLE;
		Must(vkCreateShaderModule(gpu.device, &m, nullptr, &module), "vkCreateShaderModule");
		VkComputePipelineCreateInfo p{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
		p.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, module, "main", nullptr };
		p.layout = layout;
		Must(vkCreateComputePipelines(gpu.device, VK_NULL_HANDLE, 1, &p, nullptr, &pipeline), "vkCreateComputePipelines");

		const VkDescriptorPoolSize sizes[2] = { { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 5 }, { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1 } };
		const VkDescriptorPoolCreateInfo dp{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 2, sizes };
		VkDescriptorPool pool = VK_NULL_HANDLE;
		Must(vkCreateDescriptorPool(gpu.device, &dp, nullptr, &pool), "vkCreateDescriptorPool");
		const VkDescriptorSetAllocateInfo a{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, pool, 1, &setLayout };
		Must(vkAllocateDescriptorSets(gpu.device, &a, &set), "vkAllocateDescriptorSets");
		const VkDescriptorBufferInfo b{ counter.buffer, 0, 16 };
		VkDescriptorImageInfo views[5]{};
		VkWriteDescriptorSet writes[6]{};
		for (uint32_t i = 0; i < 5u; ++i)
		{
			views[i] = { VK_NULL_HANDLE, images[i]->view, VK_IMAGE_LAYOUT_GENERAL };
			writes[i] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, i < 3u ? i : i + 1u, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &views[i], nullptr, nullptr };
		}
		writes[5] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b, nullptr };
		vkUpdateDescriptorSets(gpu.device, 6, writes, 0, nullptr);
	}
};

// One channel of a pixel, 0 to 1
float Channel(uint32_t v, int c, bool ten) { return ten ? float((v >> (10 * c)) & 1023u) / 1023.0f : float((v >> (8 * c)) & 255u) / 255.0f; }
uint32_t Pack(const float (&c)[3], uint32_t alpha, bool ten)
{
	const float top = ten ? 1023.0f : 255.0f;
	uint32_t v = alpha << (ten ? 30 : 24);
	for (int i = 0; i < 3; ++i) v |= static_cast<uint32_t>(std::lround(std::clamp(c[i], 0.0f, 1.0f) * top)) << (i * (ten ? 10 : 8));
	return v;
}

// A scene that moves, with an interface of every kind over it. [with the interface, without][the later frame, the one before], and the one in between
struct Frames
{
	Picture real, hudless, realBefore, hudlessBefore, generated;

	explicit Frames(bool ten)
	{
		std::mt19937 random(ten ? 10u : 8u);
		const auto noise = [&] { return static_cast<float>(random() % 1000u) / 1000.0f; };
		const auto scene = [&](int x, int y, float t, float (&c)[3]) {
			for (int i = 0; i < 3; ++i)
				c[i] = 0.5f + 0.4f * std::sin((static_cast<float>(x) - 9.0f * t) * (0.11f + 0.05f * static_cast<float>(i)) + static_cast<float>(y) * 0.07f);
		};
		const auto over = [&](int x, int y, bool later, const float (&s)[3], float (&c)[3]) {
			const int kind = x / 20 + (y / 31) * 8;
			const bool text = ((x / 2 + y / 3) & 1) != 0;
			for (int i = 0; i < 3; ++i)
				switch (kind % 12)
				{
				case 1: c[i] = 0.2f + 0.3f * static_cast<float>(i); break;         // opaque
				case 2: c[i] = 0.4f * s[i] + 0.35f; break;                          // translucent
				case 3: c[i] = s[i] * 0.7f; break;                                  // a vignette
				case 4: c[i] = s[i] + 0.15f; break;                                 // a glow
				case 5: c[i] = text ? 0.95f : s[i]; break;                          // letters
				case 6: c[i] = later ? 0.9f : 0.1f; break;                          // it blinks
				case 7: c[i] = (later ? 0.5f : 0.6f) * s[i] + (later ? 0.4f : 0.3f); break; // it fades in
				case 8: c[i] = s[i] + 3.0f / 255.0f; break;                         // hardly there
				case 9: c[i] = noise(); break;
				case 10: c[i] = s[i] + (noise() - 0.5f) * 0.02f; break;
				default: c[i] = s[i]; break;
				}
		};
		const uint32_t most = ten ? 3u : 255u;
		for (int y = 0; y < H; ++y)
			for (int x = 0; x < W; ++x)
			{
				float now[3], before[3], between[3], with[3];
				scene(x, y, 1.0f, now);
				scene(x, y, 0.0f, before);
				scene(x, y, 0.5f, between);
				over(x, y, true, now, with);
				real.push_back(Pack(with, random() % (most + 1u), ten));
				hudless.push_back(Pack(now, most, ten));
				over(x, y, false, before, with);
				realBefore.push_back(Pack(with, most, ten));
				hudlessBefore.push_back(Pack(before, most, ten));
				generated.push_back(Pack(between, most, ten));
			}
	}
};

int failures = 0;

void Look(Gpu& gpu, const char* path, bool ten)
{
	const VkFormat format = ten ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : VK_FORMAT_R8G8B8A8_UNORM;
	const Image real(gpu, format), hudless(gpu, format), out(gpu, format), realBefore(gpu, format), hudlessBefore(gpu, format);
	const std::array<const Image*, 5> images{ &real, &hudless, &out, &realBefore, &hudlessBefore };
	Buffer upload(gpu, VkDeviceSize(W) * H * 4 * 5, VK_BUFFER_USAGE_TRANSFER_SRC_BIT), back(gpu, VkDeviceSize(W) * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
	Buffer counter(gpu, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
	const Shader shader(gpu, path, images, counter);
	const Frames f(ten);
	const std::array<const Picture*, 5> pictures{ &f.real, &f.hudless, &f.generated, &f.realBefore, &f.hudlessBefore };
	for (size_t i = 0; i < 5u; ++i) std::memcpy(upload.data + i * W * H, pictures[i]->data(), size_t(W) * H * 4u);

	const auto at = [](const Picture& p, int x, int y) { return p[size_t(std::clamp(y, 0, H - 1)) * W + size_t(std::clamp(x, 0, W - 1))]; };
	const auto sums = [&](int x, int y) {
		HudTier::HudAlphaTexel t{};
		for (int c = 0; c < 3; ++c)
		{
			t.real[c] = Channel(at(f.real, x, y), c, ten);
			t.hudless[c] = Channel(at(f.hudless, x, y), c, ten);
			t.realBefore[c] = Channel(at(f.realBefore, x, y), c, ten);
			t.hudlessBefore[c] = Channel(at(f.hudlessBefore, x, y), c, ten);
		}
		return HudTier::SumHudAlpha(t);
	};

	for (const uint32_t flags : { 0u, 1u, 2u, 8u })
	{
		std::memset(counter.data, 0, 16);
		gpu.Run([&] {
			for (size_t i = 0; i < 5u; ++i)
			{
				VkImageMemoryBarrier b{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
				b.dstAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
				b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
				b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
				b.image = images[i]->image;
				b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
				vkCmdPipelineBarrier(gpu.list, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
				VkBufferImageCopy copy = kWhole;
				copy.bufferOffset = VkDeviceSize(i) * W * H * 4;
				vkCmdCopyBufferToImage(gpu.list, upload.buffer, images[i]->image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
			}
			gpu.Barrier();
			vkCmdBindPipeline(gpu.list, VK_PIPELINE_BIND_POINT_COMPUTE, shader.pipeline);
			vkCmdBindDescriptorSets(gpu.list, VK_PIPELINE_BIND_POINT_COMPUTE, shader.layout, 0, 1, &shader.set, 0, nullptr);
			const struct { uint32_t w, h; float tolerance; uint32_t flags; } constants{ W, H, 0.02f, flags };
			vkCmdPushConstants(gpu.list, shader.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(constants), &constants);
			vkCmdDispatch(gpu.list, (W + 7) / 8, (H + 7) / 8, 1);
			gpu.Barrier();
			vkCmdCopyImageToBuffer(gpu.list, out.image, VK_IMAGE_LAYOUT_GENERAL, back.buffer, 1, &kWhole);
			gpu.Barrier(VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
		});

		uint32_t counted = 0u, most = 0u, wrong = 0u, blended = 0u;
		for (int y = 0; y < H; ++y)
			for (int x = 0; x < W; ++x)
			{
				HudTier::HudAlphaSums s[9];
				for (int i = 0; i < 9; ++i) s[i] = sums(x + i % 3 - 1, y + i / 3 - 1);
				const float sure = s[4].sure, through = HudTier::HudThrough(s);
				uint32_t want = at(f.generated, x, y);
				float c[3];
				if (flags & 8u)
				{
					c[0] = c[1] = c[2] = sure > 0.0f ? sure * (1.0f - through) : 0.0f;
					want = Pack(c, ten ? 3u : 255u, ten);
				}
				else if (sure > 0.0f && (flags & 2u))
					want = Pack({ 1.0f, 0.0f, 1.0f }, ten ? 3u : 255u, ten);
				else if (sure > 0.0f)
				{
					for (int i = 0; i < 3; ++i)
						c[i] = HudTier::BlendHudAlpha(Channel(at(f.real, x, y), i, ten), Channel(at(f.hudless, x, y), i, ten),
							Channel(at(f.generated, x, y), i, ten), through, sure);
					want = Pack(c, at(f.real, x, y) >> (ten ? 30 : 24), ten);
				}
				blended += sure > 0.0f;
				counted += sure > 0.0f && x % 4 == 0 && y % 4 == 0;
				const uint32_t got = back.data[size_t(y) * W + x];
				uint32_t apart = (got >> (ten ? 30 : 24)) == (want >> (ten ? 30 : 24)) ? 0u : 999u;
				for (int i = 0; i < 3; ++i)
				{
					const int bits = ten ? 10 : 8, mask = (1 << bits) - 1;
					apart = std::max(apart, static_cast<uint32_t>(std::abs(int((got >> (i * bits)) & mask) - int((want >> (i * bits)) & mask))));
				}
				most = std::max(most, apart);
				wrong += apart > 1u || (sure <= 0.0f && got != want);
			}
		const uint32_t expected = flags & 1u ? counted : 0u;
		const bool ok = wrong == 0u && counter.data[0] == expected;
		std::printf("%s bits, flags %u: %u of %d pixels have interface, at most %u apart, %u wrong, counted %u of %u: %s\n", ten ? "10" : "8", flags,
			blended, W * H, most, wrong, counter.data[0], expected, ok ? "ok" : "FAIL");
		failures += !ok;
	}
}

// ---- A film grain ------------------------------------------------------------------------------------------------------------------------------

enum class Grain { Even, Bell, Colored }; // every dot up to so many steps, most of them small and a few large, and that for each color by itself

// A scene that moves, with a grain that is another one in each frame, under an opaque panel with letters, one that is hardly there and a translucent one
struct GrainFrames
{
	Picture real, hudless, realBefore, hudlessBefore, generated, want; // want: the scene in between under the same interface, without a grain
	std::vector<int> kind;                                            // 0 the scene, 1 the opaque panel, 2 the faint one, 3 the translucent one

	GrainFrames(bool ten, Grain grain, float steps)
	{
		std::mt19937 random(static_cast<uint32_t>(steps) * 7u + static_cast<uint32_t>(grain) + (ten ? 100u : 0u));
		const auto any = [&] { return static_cast<float>(random() % 20001u) / 10000.0f - 1.0f; };
		const auto dot = [&] { return grain == Grain::Even ? any() * steps : (any() + any() + any()) * steps / 3.0f; }; // the bell has steps / 3 as its deviation
		const auto scene = [&](int x, int y, float t, float (&c)[3]) {
			for (int i = 0; i < 3; ++i)
				c[i] = 0.5f + 0.3f * std::sin((static_cast<float>(x) - 9.0f * t) * (0.21f + 0.05f * static_cast<float>(i)) + static_cast<float>(y) * 0.13f);
		};
		const auto over = [&](int x, int y, const float (&s)[3], float (&c)[3]) {
			int k = 0;
			if (y >= 8 && y < 24 && x >= 8 && x < 56) k = 1;
			else if (y >= 40 && y < 56 && x >= 8 && x < 40) k = 2;
			else if (y >= 72 && y < 88 && x >= 100 && x < 148) k = 3;
			const bool text = y / 3 % 2 && x / 3 % 3;
			for (int i = 0; i < 3; ++i)
				c[i] = k == 1 ? (text ? 0.98f : 0.02f) : k == 2 ? s[i] + (0.95f - s[i]) * 0.03f : k == 3 ? 0.4f * s[i] + 0.06f : s[i];
			return k;
		};
		const uint32_t most = ten ? 3u : 255u;
		for (int y = 0; y < H; ++y)
			for (int x = 0; x < W; ++x)
			{
				const auto add = [&](float t, Picture& with, Picture& bare) {
					float s[3], c[3];
					scene(x, y, t, s);
					bare.push_back(Pack(s, most, ten));
					const float all = dot() / 255.0f;
					for (float& v : s) v += grain == Grain::Colored ? dot() / 255.0f : all;
					const int k = over(x, y, s, c);
					with.push_back(Pack(c, most, ten));
					return k;
				};
				kind.push_back(add(1.0f, real, hudless));
				(void)add(0.0f, realBefore, hudlessBefore);
				float s[3], c[3];
				scene(x, y, 0.5f, s);
				generated.push_back(Pack(s, most, ten));
				(void)over(x, y, s, c);
				want.push_back(Pack(c, most, ten));
			}
	}
};

void LookForGrain(Gpu& gpu, const char* path, const char* lookPath, const char* grainedPath, bool ten, Grain grain, float steps)
{
	using namespace HudTier;
	static constexpr const char* kNames[] = { "even", "bell", "colored" };
	const VkFormat format = ten ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : VK_FORMAT_R8G8B8A8_UNORM;
	const Image real(gpu, format), hudless(gpu, format), out(gpu, format), realBefore(gpu, format), hudlessBefore(gpu, format);
	const std::array<const Image*, 5> images{ &real, &hudless, &out, &realBefore, &hudlessBefore };
	Buffer upload(gpu, VkDeviceSize(W) * H * 4 * 5, VK_BUFFER_USAGE_TRANSFER_SRC_BIT), back(gpu, VkDeviceSize(W) * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
	Buffer counter(gpu, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
	const Shader shader(gpu, path, images, counter), look(gpu, lookPath, images, counter), grained(gpu, grainedPath, images, counter);
	const GrainFrames f(ten, grain, steps);
	const std::array<const Picture*, 5> pictures{ &f.real, &f.hudless, &f.generated, &f.realBefore, &f.hudlessBefore };
	for (size_t i = 0; i < 5u; ++i) std::memcpy(upload.data + i * W * H, pictures[i]->data(), size_t(W) * H * 4u);
	const auto at = [](const Picture& p, int x, int y) { return p[size_t(std::clamp(y, 0, H - 1)) * W + size_t(std::clamp(x, 0, W - 1))]; };
	const auto texel = [&](const Picture& p, int x, int y, float (&c)[3]) { for (int i = 0; i < 3; ++i) c[i] = Channel(at(p, x, y), i, ten); };

	const auto run = [&](const Shader& s, uint32_t tx, uint32_t ty, float tolerance, uint32_t flags) {
		std::memset(counter.data, 0, 16);
		gpu.Run([&] {
			for (size_t i = 0; i < 5u; ++i)
			{
				VkImageMemoryBarrier b{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
				b.dstAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
				b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
				b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
				b.image = images[i]->image;
				b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
				vkCmdPipelineBarrier(gpu.list, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
				VkBufferImageCopy copy = kWhole;
				copy.bufferOffset = VkDeviceSize(i) * W * H * 4;
				vkCmdCopyBufferToImage(gpu.list, upload.buffer, images[i]->image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
			}
			gpu.Barrier();
			vkCmdBindPipeline(gpu.list, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipeline);
			vkCmdBindDescriptorSets(gpu.list, VK_PIPELINE_BIND_POINT_COMPUTE, s.layout, 0, 1, &s.set, 0, nullptr);
			const struct { uint32_t w, h; float tolerance; uint32_t flags; } constants{ W, H, tolerance, flags };
			vkCmdPushConstants(gpu.list, s.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(constants), &constants);
			vkCmdDispatch(gpu.list, tx, ty, 1);
			gpu.Barrier();
			vkCmdCopyImageToBuffer(gpu.list, out.image, VK_IMAGE_LAYOUT_GENERAL, back.buffer, 1, &kWhole);
			gpu.Barrier(VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
		});
	};

	// Whether there is one
	constexpr int kCell = static_cast<int>(HudGrainWatch::kCell);
	uint32_t tiles = 0u, amount = 0u;
	for (int ty = 0; ty < (H + kCell - 1) / kCell; ++ty)
		for (int tx = 0; tx < (W + kCell - 1) / kCell; ++tx)
		{
			HudGrainTile tile;
			for (int y = ty * kCell + 12; y < (std::min)(ty * kCell + 20, H); ++y)
				for (int x = tx * kCell + 12; x < (std::min)(tx * kCell + 20, W); ++x)
				{
					float r[3], b[3];
					texel(f.real, x, y, r);
					texel(f.hudless, x, y, b);
					tile.Add(r, b);
				}
			if (!tile.IsGrain()) continue;
			++tiles;
			amount += tile.Mean();
		}
	run(look, (W + kCell - 1) / kCell, (H + kCell - 1) / kCell, kGrainMost, 0u);
	const uint32_t got[4] = { counter.data[0], counter.data[1], counter.data[2], counter.data[3] };
	HudGrainWatch watch;
	watch.Look(got[2], got[3], W, H);
	const bool first = watch.On();
	watch.Look(got[2], got[3], W, H);
	// Every pixel of a grain of 2 steps is too small for Tier 2 to see
	const bool there = steps > 4.0f;
	bool ok = got[0] == 0u && got[1] == 0u && got[2] == tiles && std::abs(int(got[3]) - int(amount)) <= int(tiles) && !first && watch.On() == there;
	std::printf("%s bits, %s grain of %.0f steps: in %u of %u tiles (%u), strength %u (%u), %s up to %d steps: %s\n", ten ? "10" : "8", kNames[static_cast<int>(grain)],
		steps, got[2], HudGrainWatch::Tiles(W, H), tiles, got[3], amount, watch.On() ? "goes along" : "none, or", watch.Steps(), ok ? "ok" : "FAIL");
	failures += !ok;

	const auto apart = [&](int x, int y) {
		float r[3], b[3], most = 0.0f;
		texel(f.real, x, y, r);
		texel(f.hudless, x, y, b);
		for (int i = 0; i < 3; ++i) most = (std::max)(most, std::abs(r[i] - b[i]));
		return most;
	};

	// The picture without interface with the real frame's grain on it, for Cleaner UI: that takes every pixel for interface that is more than a step apart
	// (DeltaHudApart.hlsli), which the whole scene is before. It can't have two steps either
	run(look, (W + kCell - 1) / kCell, (H + kCell - 1) / kCell, kGrainMost, kHudFlagFine);
	HudGrainWatch fine;
	for (int i = 0; i < 2; ++i) fine.Look(counter.data[2], counter.data[3], W, H);
	run(grained, (W + 7) / 8, (H + 7) / 8, fine.Limit(), 0u);
	uint32_t wrong = 0u, sceneApart[2]{}, scene = 0u, panelApart[2]{};
	for (int y = 0; y < H; ++y)
		for (int x = 0; x < W; ++x)
		{
			float around[9], r[3], b[3], g[3];
			for (int i = 0; i < 9; ++i) around[i] = apart(std::clamp(x + i % 3 - 1, 0, W - 1), std::clamp(y + i / 3 - 1, 0, H - 1));
			const uint32_t is = back.data[size_t(y) * W + x];
			wrong += is != at(HudStays(around, fine.Limit()) ? f.hudless : f.real, x, y);
			texel(f.real, x, y, r);
			texel(f.hudless, x, y, b);
			for (int i = 0; i < 3; ++i) g[i] = Channel(is, i, ten);
			const auto differ = [&](const float (&c)[3]) { return std::abs(c[0] - r[0]) > 0.004f || std::abs(c[1] - r[1]) > 0.004f || std::abs(c[2] - r[2]) > 0.004f; };
			const int k = f.kind[size_t(y) * W + x];
			if (k == 0) ++scene, sceneApart[0] += differ(b), sceneApart[1] += differ(g);
			if (k == 1) panelApart[0] += differ(b), panelApart[1] += differ(g);
		}
	ok = fine.On() && wrong == 0u && sceneApart[0] > scene / 20u && sceneApart[1] < scene / 50u && panelApart[1] > panelApart[0] * 98u / 100u;
	std::printf("  the picture without interface with the grain on it (up to %d steps): %u wrong. Taken for interface: %u of the scene's %u pixels (%u before), %u of the opaque panel's (%u before): %s\n",
		fine.Steps(), wrong, sceneApart[1], scene, sceneApart[0], panelApart[1], panelApart[0], ok ? "ok" : "FAIL");
	failures += !ok;

	if (!there || !watch.On()) return;

	const float limit = watch.Limit();
	// What Tier 2 makes of it without regard to the grain: the real frame's pixel wherever one around it differs
	const auto differs = [&](int x, int y) {
		float r[3], b[3];
		texel(f.real, x, y, r);
		texel(f.hudless, x, y, b);
		return IsYCoCgHudDiff(r[0], r[1], r[2], b[0], b[1], b[2], 0.02f);
	};
	Picture old = f.generated;
	for (int y = 0; y < H; ++y)
		for (int x = 0; x < W; ++x)
			for (int i = 0; i < 9; ++i)
				if (differs(std::clamp(x + i % 3 - 1, 0, W - 1), std::clamp(y + i / 3 - 1, 0, H - 1))) { old[size_t(y) * W + x] = at(f.real, x, y); break; }
	// How far a picture is from the one that it should be, in steps, for the scene and for each of the panels
	const auto away = [&](const Picture& p, double (&of)[4]) {
		double n[4]{};
		for (double& v : of) v = 0.0;
		for (size_t i = 0; i < p.size(); ++i)
		{
			for (int c = 0; c < 3; ++c) of[f.kind[i]] += std::abs(Channel(p[i], c, ten) - Channel(f.want[i], c, ten)) * 255.0 / 3.0;
			n[f.kind[i]] += 1.0;
		}
		for (int k = 0; k < 4; ++k) of[k] /= n[k];
	};
	double before[4], none[4];
	away(old, before);
	away(f.generated, none);

	for (const bool both : { false, true })
	{
		const uint32_t flags = 1u | kHudFlagGrain | (both ? 0u : kHudFlagOneFrame);
		run(shader, (W + 7) / 8, (H + 7) / 8, limit, flags);
		uint32_t counted = 0u, most = 0u, wrong = 0u, stayed = 0u;
		for (int y = 0; y < H; ++y)
			for (int x = 0; x < W; ++x)
			{
				float around[9];
				for (int i = 0; i < 9; ++i) around[i] = apart(std::clamp(x + i % 3 - 1, 0, W - 1), std::clamp(y + i / 3 - 1, 0, H - 1));
				const bool stays = HudStays(around, limit);
				float through = 1.0f;
				if (stays)
				{
					through = 0.0f;
					if (both)
					{
						HudAlphaSums s[9];
						for (int i = 0; i < 9; ++i)
						{
							HudAlphaTexel t{};
							const int px = x + i % 3 - 1, py = y + i / 3 - 1;
							texel(f.real, px, py, t.real);
							texel(f.hudless, px, py, t.hudless);
							texel(f.realBefore, px, py, t.realBefore);
							texel(f.hudlessBefore, px, py, t.hudlessBefore);
							s[i] = SumHudAlpha(t);
							if (around[i] <= limit) s[i] = {};
						}
						through = HudThrough(s, limit);
					}
				}
				float c[3];
				for (int i = 0; i < 3; ++i)
					c[i] = BlendHudAlpha(Channel(at(f.real, x, y), i, ten), Channel(at(f.hudless, x, y), i, ten), Channel(at(f.generated, x, y), i, ten), through, 1.0f);
				const uint32_t want = Pack(c, at(f.real, x, y) >> (ten ? 30 : 24), ten), is = back.data[size_t(y) * W + x];
				uint32_t d = 0u;
				for (int i = 0; i < 3; ++i)
				{
					const int bits = ten ? 10 : 8, mask = (1 << bits) - 1;
					d = (std::max)(d, static_cast<uint32_t>(std::abs(int((is >> (i * bits)) & mask) - int((want >> (i * bits)) & mask))));
				}
				most = (std::max)(most, d);
				wrong += d > 1u;
				stayed += stays;
				counted += stays && x % 4 == 0 && y % 4 == 0;
			}
		const Picture made(back.data, back.data + size_t(W) * H);
		double now[4];
		away(made, now);
		const double strength = double(got[3]) / got[2] / kGrainUnit * 255.0;
		// The scene is the generated one with the real frame's grain on it. An opaque panel is as it was, a faint one moves with the scene behind it
		const bool fine = wrong == 0u && counter.data[0] == counted && now[0] < before[0] * 0.35 && now[0] < strength * 1.3 + 0.5 &&
			now[1] < 2.0 && now[2] < before[2] * 0.5 && (!both || now[3] < before[3] * 0.75);
		std::printf("  %s: %u pixels stay, at most %u apart, %u wrong, counted %u of %u. From what it should be: the scene %.2f steps (%.2f without regard to the grain, %.2f with "
			"nothing done), the opaque panel %.2f (%.2f), the faint one %.2f (%.2f), the translucent one %.2f (%.2f): %s\n", both ? "both frames" : "one frame  ", stayed, most, wrong,
			counter.data[0], counted, now[0], before[0], none[0], now[1], before[1], now[2], before[2], now[3], before[3], fine ? "ok" : "FAIL");
		failures += !fine;
	}
}
} // namespace

int main(int argc, char** argv)
{
	if (argc != 3 && argc != 7)
	{
		std::printf("hud_alpha_gpu_test <hud_alpha_composite_rgba8.spv> <hud_alpha_composite_rgb10a2.spv> [<hud_grain_look_rgba8.spv> <hud_grain_look_rgb10a2.spv> <hud_grained_rgba8.spv> <hud_grained_rgb10a2.spv>]\n");
		return 2;
	}
	Gpu gpu;
	Look(gpu, argv[1], false);
	Look(gpu, argv[2], true);
	for (const bool ten : { false, true })
		for (const Grain grain : { Grain::Even, Grain::Bell, Grain::Colored })
			for (const float steps : { 2.0f, 6.0f, 12.0f })
				if (argc == 7)
					LookForGrain(gpu, argv[ten ? 2 : 1], argv[ten ? 4 : 3], argv[ten ? 6 : 5], ten, grain, steps);
	std::printf("hud_alpha_gpu_test: %d failed\n", failures);
	return failures != 0;
}
