// SPDX-License-Identifier: GPL-3.0-or-later
//
// The fusion U-Net's kernels with fewer products (PortUNetProducts.comp, UNetProducts.h) on a Vulkan device, lavapipe in CI: the templates of the
// package, filled with made up weights as the mod fills them with XeFG's, against the 3x3 convolutions written out. Every byte has to be the same.
//
//   unet_products_gpu_test <the package's xefg_mfg_programs\vulkan\dp4a>

#include "MfgPort/UNetProducts.h"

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
#include <map>
#include <random>
#include <string>
#include <vector>

namespace
{
struct Image
{
	uint32_t w = 0u, h = 0u;
	std::vector<uint32_t> texels; // 4 words each
};

struct Run // what a kernel's bindings are
{
	std::map<uint32_t, std::vector<uint32_t>*> buffers;
	std::map<uint32_t, Image*> images; // 7 is written, the others are read
};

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
	VkPhysicalDeviceMemoryProperties memory{};

	struct Buffer { VkBuffer buffer; VkDeviceMemory memory; void* data; VkDeviceSize bytes; };
	struct Texture { VkImage image; VkDeviceMemory memory; VkImageView view; Buffer staging; };

	Gpu()
	{
		const VkApplicationInfo app{ VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "unet_products_gpu_test", 1, nullptr, 0, VK_API_VERSION_1_3 };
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
		vkGetPhysicalDeviceMemoryProperties(physical, &memory);

		vkGetPhysicalDeviceQueueFamilyProperties(physical, &n, nullptr);
		std::vector<VkQueueFamilyProperties> families(n);
		vkGetPhysicalDeviceQueueFamilyProperties(physical, &n, families.data());
		while (family < n && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++family;
		const float priority = 1.0f;
		VkDeviceQueueCreateInfo q{ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
		q.queueFamilyIndex = family;
		q.queueCount = 1u;
		q.pQueuePriorities = &priority;
		VkPhysicalDeviceVulkan13Features v13{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
		v13.shaderIntegerDotProduct = VK_TRUE;
		v13.maintenance4 = VK_TRUE;
		VkPhysicalDeviceFeatures2 features{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v13 };
		features.features.shaderInt16 = VK_TRUE;
		VkDeviceCreateInfo d{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &features };
		d.queueCreateInfoCount = 1u;
		d.pQueueCreateInfos = &q;
		Must(vkCreateDevice(physical, &d, nullptr, &device), "vkCreateDevice");
		vkGetDeviceQueue(device, family, 0u, &queue);
		const VkCommandPoolCreateInfo p{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, family };
		Must(vkCreateCommandPool(device, &p, nullptr, &pool), "vkCreateCommandPool");
		const VkCommandBufferAllocateInfo a{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1u };
		Must(vkAllocateCommandBuffers(device, &a, &list), "vkAllocateCommandBuffers");
	}

	VkDeviceMemory Allocate(const VkMemoryRequirements& need, VkMemoryPropertyFlags flags)
	{
		for (uint32_t i = 0; i < memory.memoryTypeCount; ++i)
			if ((need.memoryTypeBits >> i & 1u) && (memory.memoryTypes[i].propertyFlags & flags) == flags)
			{
				const VkMemoryAllocateInfo a{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, need.size, i };
				VkDeviceMemory m = VK_NULL_HANDLE;
				Must(vkAllocateMemory(device, &a, nullptr, &m), "vkAllocateMemory");
				return m;
			}
		Must(VK_ERROR_OUT_OF_DEVICE_MEMORY, "a memory type");
		return VK_NULL_HANDLE;
	}

	Buffer Make(VkDeviceSize bytes)
	{
		Buffer b{};
		b.bytes = bytes;
		VkBufferCreateInfo info{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
		info.size = bytes;
		info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
		Must(vkCreateBuffer(device, &info, nullptr, &b.buffer), "vkCreateBuffer");
		VkMemoryRequirements need{};
		vkGetBufferMemoryRequirements(device, b.buffer, &need);
		b.memory = Allocate(need, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
		Must(vkBindBufferMemory(device, b.buffer, b.memory, 0), "vkBindBufferMemory");
		Must(vkMapMemory(device, b.memory, 0, VK_WHOLE_SIZE, 0, &b.data), "vkMapMemory");
		return b;
	}

	Texture Make(const Image& from)
	{
		Texture t{};
		t.staging = Make(from.texels.size() * 4u);
		std::memcpy(t.staging.data, from.texels.data(), from.texels.size() * 4u);
		VkImageCreateInfo info{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
		info.imageType = VK_IMAGE_TYPE_2D;
		info.format = VK_FORMAT_R32G32B32A32_UINT;
		info.extent = { from.w, from.h, 1u };
		info.mipLevels = info.arrayLayers = 1u;
		info.samples = VK_SAMPLE_COUNT_1_BIT;
		info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
		Must(vkCreateImage(device, &info, nullptr, &t.image), "vkCreateImage");
		VkMemoryRequirements need{};
		vkGetImageMemoryRequirements(device, t.image, &need);
		t.memory = Allocate(need, 0);
		Must(vkBindImageMemory(device, t.image, t.memory, 0), "vkBindImageMemory");
		VkImageViewCreateInfo view{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
		view.image = t.image;
		view.viewType = VK_IMAGE_VIEW_TYPE_2D;
		view.format = info.format;
		view.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
		Must(vkCreateImageView(device, &view, nullptr, &t.view), "vkCreateImageView");
		return t;
	}

	void Free(Buffer& b)
	{
		vkDestroyBuffer(device, b.buffer, nullptr);
		vkFreeMemory(device, b.memory, nullptr);
	}

	void Barrier()
	{
		const VkMemoryBarrier all{ VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT };
		vkCmdPipelineBarrier(list, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &all, 0, nullptr, 0, nullptr);
	}

	// Everything is made for this one dispatch: there are few of them
	void Dispatch(const std::vector<uint32_t>& code, const uint32_t (&push)[12], Run& run, uint32_t x, uint32_t y)
	{
		std::vector<VkDescriptorSetLayoutBinding> slots;
		for (const auto& [binding, words] : run.buffers) slots.push_back({ binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr });
		for (const auto& [binding, image] : run.images)
			slots.push_back({ binding, binding == 7u ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr });
		VkDescriptorSetLayoutCreateInfo si{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
		si.bindingCount = static_cast<uint32_t>(slots.size());
		si.pBindings = slots.data();
		VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
		Must(vkCreateDescriptorSetLayout(device, &si, nullptr, &setLayout), "vkCreateDescriptorSetLayout");
		const VkPushConstantRange range{ VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push) };
		VkPipelineLayoutCreateInfo li{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
		li.setLayoutCount = 1u;
		li.pSetLayouts = &setLayout;
		li.pushConstantRangeCount = 1u;
		li.pPushConstantRanges = &range;
		VkPipelineLayout layout = VK_NULL_HANDLE;
		Must(vkCreatePipelineLayout(device, &li, nullptr, &layout), "vkCreatePipelineLayout");
		VkShaderModuleCreateInfo mi{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
		mi.codeSize = code.size() * 4u;
		mi.pCode = code.data();
		VkShaderModule module = VK_NULL_HANDLE;
		Must(vkCreateShaderModule(device, &mi, nullptr, &module), "vkCreateShaderModule");
		VkComputePipelineCreateInfo pi{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
		pi.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, module, "main", nullptr };
		pi.layout = layout;
		VkPipeline pipeline = VK_NULL_HANDLE;
		Must(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1u, &pi, nullptr, &pipeline), "vkCreateComputePipelines");

		const VkDescriptorPoolSize sizes[3] = { { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8u }, { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2u }, { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2u } };
		VkDescriptorPoolCreateInfo di{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
		di.maxSets = 1u;
		di.poolSizeCount = 3u;
		di.pPoolSizes = sizes;
		VkDescriptorPool descriptors = VK_NULL_HANDLE;
		Must(vkCreateDescriptorPool(device, &di, nullptr, &descriptors), "vkCreateDescriptorPool");
		VkDescriptorSetAllocateInfo ai{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, descriptors, 1u, &setLayout };
		VkDescriptorSet set = VK_NULL_HANDLE;
		Must(vkAllocateDescriptorSets(device, &ai, &set), "vkAllocateDescriptorSets");

		std::map<uint32_t, Buffer> buffers;
		std::map<uint32_t, Texture> textures;
		for (const auto& [binding, words] : run.buffers)
		{
			Buffer b = Make(words->size() * 4u);
			std::memcpy(b.data, words->data(), words->size() * 4u);
			buffers[binding] = b;
			const VkDescriptorBufferInfo bi{ b.buffer, 0, VK_WHOLE_SIZE };
			const VkWriteDescriptorSet w{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, binding, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi, nullptr };
			vkUpdateDescriptorSets(device, 1u, &w, 0u, nullptr);
		}
		for (const auto& [binding, image] : run.images)
		{
			textures[binding] = Make(*image);
			const VkDescriptorImageInfo ii{ VK_NULL_HANDLE, textures[binding].view, VK_IMAGE_LAYOUT_GENERAL };
			const VkWriteDescriptorSet w{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, binding, 0, 1,
				binding == 7u ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ii, nullptr, nullptr };
			vkUpdateDescriptorSets(device, 1u, &w, 0u, nullptr);
		}

		const VkCommandBufferBeginInfo begin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr };
		Must(vkBeginCommandBuffer(list, &begin), "vkBeginCommandBuffer");
		const auto copyOf = [&](const Image& image) {
			VkBufferImageCopy c{};
			c.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
			c.imageExtent = { image.w, image.h, 1u };
			return c;
		};
		for (const auto& [binding, image] : run.images)
		{
			const VkImageMemoryBarrier general{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_MEMORY_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
				VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, textures[binding].image, { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } };
			vkCmdPipelineBarrier(list, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &general);
			const VkBufferImageCopy c = copyOf(*image);
			vkCmdCopyBufferToImage(list, textures[binding].staging.buffer, textures[binding].image, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
		}
		Barrier();
		vkCmdBindPipeline(list, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
		vkCmdBindDescriptorSets(list, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
		vkCmdPushConstants(list, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), push);
		vkCmdDispatch(list, x, y, 1u);
		Barrier();
		if (run.images.contains(7u))
		{
			const VkBufferImageCopy c = copyOf(*run.images[7u]);
			vkCmdCopyImageToBuffer(list, textures[7u].image, VK_IMAGE_LAYOUT_GENERAL, textures[7u].staging.buffer, 1, &c);
			Barrier();
		}
		Must(vkEndCommandBuffer(list), "vkEndCommandBuffer");
		VkSubmitInfo submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
		submit.commandBufferCount = 1u;
		submit.pCommandBuffers = &list;
		Must(vkQueueSubmit(queue, 1u, &submit, VK_NULL_HANDLE), "vkQueueSubmit");
		Must(vkQueueWaitIdle(queue), "vkQueueWaitIdle");

		for (auto& [binding, b] : buffers)
		{
			std::memcpy(run.buffers[binding]->data(), b.data, b.bytes);
			Free(b);
		}
		for (auto& [binding, t] : textures)
		{
			std::memcpy(run.images[binding]->texels.data(), t.staging.data, t.staging.bytes);
			vkDestroyImageView(device, t.view, nullptr);
			vkDestroyImage(device, t.image, nullptr);
			vkFreeMemory(device, t.memory, nullptr);
			Free(t.staging);
		}
		vkDestroyDescriptorPool(device, descriptors, nullptr);
		vkDestroyPipeline(device, pipeline, nullptr);
		vkDestroyShaderModule(device, module, nullptr);
		vkDestroyPipelineLayout(device, layout, nullptr);
		vkDestroyDescriptorSetLayout(device, setLayout, nullptr);
		Must(vkResetCommandBuffer(list, 0), "vkResetCommandBuffer");
	}
};

// ---- The convolutions, written out

enum class Kind { Pool, Conv, Up };
struct Layer
{
	const char* name;
	uint32_t index, cin, cout;
	Kind kind;
	int low;
	uint32_t wide, tall; // of a group's output, as the manifest says
};
constexpr Layer kLayers[] = {
	{ "AcoProducts0", 0, 16, 16, Kind::Pool, 0, 8, 4 }, { "AcoProducts1", 1, 16, 32, Kind::Pool, 0, 8, 4 }, { "AcoProducts2", 2, 32, 64, Kind::Pool, 0, 8, 4 },
	{ "AcoProducts7", 7, 32, 32, Kind::Up, 0, 32, 8 }, { "AcoProducts9", 9, 16, 16, Kind::Up, 0, 32, 8 }, { "AcoProducts10", 10, 16, 16, Kind::Conv, -128, 16, 16 },
	{ "AcoProducts11", 11, 16, 16, Kind::Up, 0, 32, 16 }, { "AcoProductsRows11", 11, 16, 16, Kind::Up, 0, 32, 16 },
};

// The port's tensors (EnsureTensor): a pixel around it, 16 channels after each other
struct Tensor
{
	uint32_t w, h, channels, padded, rows;
	std::vector<uint32_t> words;
	Tensor(uint32_t width, uint32_t height, uint32_t c) : w(width), h(height), channels(c), padded((width + 15u) / 16u * 16u + 18u), rows(height + 4u),
		words(size_t{ c } / 16u * rows * padded * 4u + 16384u) {}
	uint8_t* At(int x, int y, uint32_t c)
	{
		return reinterpret_cast<uint8_t*>(words.data()) + ((size_t{ c } / 16u * rows + static_cast<size_t>(y + 1)) * padded + static_cast<size_t>(x + 1)) * 16u + c % 16u;
	}
};

uint8_t* At(Image& image, int x, int y, uint32_t c) { return reinterpret_cast<uint8_t*>(image.texels.data()) + (static_cast<size_t>(y) * image.w + static_cast<size_t>(x)) * 16u + c; }

using Random = std::mt19937;
int Between(Random& g, int a, int b) { return a + static_cast<int>(g() % static_cast<uint32_t>(b - a + 1)); }

// how: 0 as a network's are, most of them small, 1 any, 2 the ends of what a byte holds
std::vector<int8_t> MakeWeights(Random& g, uint32_t cin, uint32_t cout, int how)
{
	std::vector<int8_t> w(xefg_unet_products::WeightBytes(cin, cout));
	const uint32_t blocks = cin / 16u;
	const auto at = [&](uint32_t slice, uint32_t row, uint32_t column, uint32_t k) -> int8_t& { return w[((slice * 9u + row * 3u + column) * blocks) * 256u + k]; };
	for (auto& v : w)
		v = static_cast<int8_t>(how == 0 ? Between(g, -12, 12) * Between(g, 0, 6) / 2 : how == 1 ? Between(g, -128, 127) : std::array{ -128, 127, 0, -127, 1 }[g() % 5u]);
	for (uint32_t slice = 0; slice < cout / 16u; ++slice)
		for (uint32_t row = 0; row < 3u; ++row)
			for (uint32_t k = 0; k < blocks * 256u; ++k)
				if (at(slice, row, 1, k) == -128 && at(slice, row, 0, k) == 127 && at(slice, row, 2, k) == 127)
					at(slice, row, 1, k) = -127; // the one sum that doesn't fit
	return w;
}

int gFailed = 0;

// w x h: of the layer's input, UP: of what it writes. shrink: the smaller tensor has more than the half of that, as model 16's padded one
template <typename Device>
void Compare(Device& gpu, const std::string& directory, const Layer& layer, uint32_t w, uint32_t h, int how, uint32_t shrink, uint32_t seed)
{
	Random g(seed);
	const bool up = layer.kind == Kind::Up, pool = layer.kind == Kind::Pool, first = layer.index == 0u, last = layer.index == 11u;
	std::ifstream file(directory + "/" + layer.name + ".spv", std::ios::binary);
	const std::vector<char> bytes((std::istreambuf_iterator<char>(file)), {});
	std::vector<uint32_t> code(bytes.size() / 4u);
	std::memcpy(code.data(), bytes.data(), code.size() * 4u);
	if (code.empty())
	{
		std::printf("FAIL: no %s.spv\n", layer.name);
		++gFailed;
		return;
	}

	const uint32_t outW = pool ? (w + 1u) / 2u : w, outH = pool ? (h + 1u) / 2u : h, W = pool ? 2u * outW : outW, H = pool ? 2u * outH : outH;
	Tensor in(up ? (w + 1u) / 2u + shrink : w, up ? (h + 1u) / 2u + shrink : h, layer.cin), skip(w + shrink, h + shrink, layer.cin), out(outW, outH, layer.cout);
	Image texture{ w + (last ? shrink : 0u), h + (last ? shrink : 0u) }, picture{ outW, outH };
	texture.texels.resize(size_t{ texture.w } * texture.h * 4u);
	picture.texels.assign(size_t{ outW } * outH * 4u, 0xA5A5A5A5u);
	for (uint32_t c = 0; c < layer.cin; ++c)
	{
		for (int y = 0; y < static_cast<int>(in.h); ++y)
			for (int x = 0; x < static_cast<int>(in.w); ++x)
				*in.At(x, y, c) = static_cast<uint8_t>(up ? Between(g, -128, 127) : Between(g, 0, 127));
		for (int y = 0; y < static_cast<int>(skip.h); ++y)
			for (int x = 0; x < static_cast<int>(skip.w); ++x)
				*skip.At(x, y, c) = static_cast<uint8_t>(Between(g, 0, 127));
	}
	for (auto& word : texture.texels)
		word = g() & 0x7F7F7F7Fu;

	// What the convolution reads, a pixel around it too
	const auto input = [&](int x, int y, uint32_t c) -> int {
		if (first)
			return (x < 0 || y < 0 || x >= static_cast<int>(w) || y >= static_cast<int>(h) ? 0 : *At(texture, x, y, c)) - 128;
		if (!up)
			return x < 0 || y < 0 || x >= static_cast<int>(w) || y >= static_cast<int>(h) ? 0 : static_cast<int8_t>(*in.At(x, y, c));
		if (x < 0 || y < 0 || x >= static_cast<int>(w) || y >= static_cast<int>(h))
			return 0;
		const int nx = x >> 1, ny = y >> 1, fx = x & 1 ? nx + 1 : nx - 1, fy = y & 1 ? ny + 1 : ny - 1;
		const auto low = [&](int a, int b) { return static_cast<int>(static_cast<int8_t>(*in.At(a, b, c))); };
		const int sum = 9 * low(nx, ny) + 3 * low(fx, ny) + 3 * low(nx, fy) + low(fx, fy);
		return std::clamp((last ? *At(texture, x, y, c) : *skip.At(x, y, c)) + sum / 16, 0, 127);
	};
	std::vector<int> cached(size_t{ layer.cin } * (H + 2u) * (W + 2u));
	const auto cell = [&](int x, int y, uint32_t c) -> int& { return cached[(size_t{ c } * (H + 2u) + static_cast<size_t>(y + 1)) * (W + 2u) + static_cast<size_t>(x + 1)]; };
	for (uint32_t c = 0; c < layer.cin; ++c)
		for (int y = -1; y <= static_cast<int>(H); ++y)
			for (int x = -1; x <= static_cast<int>(W); ++x)
				cell(x, y, c) = input(x, y, c);

	const std::vector<int8_t> weights = MakeWeights(g, layer.cin, layer.cout, how);
	std::vector<float> scales(size_t{ layer.cout } * 2u);
	const uint32_t blocks = layer.cin / 16u;
	std::vector<uint8_t> want(size_t{ outW } * outH * layer.cout);
	std::vector<int> sums(size_t{ outW } * outH);
	for (uint32_t oc = 0; oc < layer.cout; ++oc)
	{
		const auto conv = [&](int x, int y) {
			int sum = 0;
			for (int row = 0; row < 3; ++row)
				for (int column = 0; column < 3; ++column)
					for (uint32_t b = 0; b < blocks; ++b)
					{
						const int8_t* const k = &weights[(((size_t{ oc } / 16u * 9u + static_cast<size_t>(row * 3 + column)) * blocks + b) * 16u + oc % 16u) * 16u];
						for (uint32_t i = 0; i < 16u; ++i)
							sum += k[i] * cell(x + column - 1, y + row - 1, b * 16u + i);
					}
			return sum;
		};
		for (int y = 0; y < static_cast<int>(outH); ++y)
			for (int x = 0; x < static_cast<int>(outW); ++x)
				sums[static_cast<size_t>(y) * outW + static_cast<size_t>(x)] =
					pool ? (std::max)({ conv(2 * x, 2 * y), conv(2 * x + 1, 2 * y), conv(2 * x, 2 * y + 1), conv(2 * x + 1, 2 * y + 1) }) : conv(x, y);
		// Most of them end up inside of what a byte holds, some at both ends
		const auto [least, most] = std::minmax_element(sums.begin(), sums.end());
		const float below = static_cast<float>(layer.low) - 10.0f - 0.01f * static_cast<float>(g() % 2000u);
		scales[oc] = (140.0f - below) / static_cast<float>((std::max)(*most - *least, 1));
		scales[layer.cout + oc] = below - scales[oc] * static_cast<float>(*least);
		for (size_t i = 0; i < sums.size(); ++i)
			want[size_t{ oc } * sums.size() + i] =
				static_cast<uint8_t>(std::clamp(static_cast<int>(std::fma(static_cast<float>(sums[i]), scales[oc], scales[layer.cout + oc])), layer.low, 127));
	}

	const auto lists = xefg_unet_products::MakeLists(weights, layer.cin, layer.cout, first);
	std::vector<uint32_t> params = xefg_unet_products::MakeParams(scales, lists);
	std::vector<uint32_t> half(params.begin(), params.begin() + layer.cout * 2u), start(params.begin() + layer.cout * 2u, params.end());
	const uint32_t push[12] = { W, H, last ? 0u : out.padded, 0u, first ? 0u : in.rows, first ? 0u : in.padded, outW, outH, last ? 0u : out.rows, 0u,
		up && !last ? skip.padded : 0u, up && !last ? skip.rows : 0u };
	size_t filled = 0;
	for (uint32_t slice = 0; slice < layer.cout / 16u; ++slice)
	{
		const size_t count = xefg_unet_products::ProductsPerSlice(layer.cin);
		const auto kernel = lists.products.empty() ? std::vector<uint32_t>{} : xefg_unet_products::Fill(code, slice, std::span(lists.products).subspan(slice * count, count));
		if (kernel.empty())
		{
			std::printf("FAIL: %s can't be filled\n", layer.name);
			++gFailed;
			return;
		}
		filled += kernel.size() * 4u;
		Run run;
		run.buffers = { { 3u, &half }, { 4u, &start } };
		if (!first) run.buffers[1u] = &in.words;
		if (first || last) run.images[6u] = &texture;
		if (last) run.images[7u] = &picture;
		else run.buffers[5u] = &out.words;
		if (up && !last) run.buffers[6u] = &skip.words;
		gpu.Dispatch(kernel, push, run, (outW + layer.wide - 1u) / layer.wide, (outH + layer.tall - 1u) / layer.tall);
	}

	size_t wrong = 0, between = 0;
	for (uint32_t oc = 0; oc < layer.cout; ++oc)
		for (int y = 0; y < static_cast<int>(outH); ++y)
			for (int x = 0; x < static_cast<int>(outW); ++x)
			{
				const uint8_t made = last ? *At(picture, x, y, oc) : *out.At(x, y, oc), wanted = want[(size_t{ oc } * outH + static_cast<size_t>(y)) * outW + static_cast<size_t>(x)];
				wrong += made != wanted;
				between += static_cast<int8_t>(wanted) > layer.low && static_cast<int8_t>(wanted) < 127;
			}
	// Nothing may be written around the tensor: the next layer takes that for 0
	size_t outside = 0;
	if (!last)
		for (uint32_t c = 0; c < layer.cout; ++c)
			for (int y = -1; y < static_cast<int>(out.rows) - 1; ++y)
				for (int x = -1; x < static_cast<int>(out.padded) - 1; ++x)
					outside += (x < 0 || y < 0 || x >= static_cast<int>(outW) || y >= static_cast<int>(outH)) && *out.At(x, y, c) != 0u;
	std::printf("%s: %-17s %3u x %2u, weights %d: %zu bytes, %zu of them not at an end, %zu differ, %zu around it, kernels of %zu bytes\n", wrong || outside ? "FAIL" : "ok", layer.name,
		outW, outH, how, want.size(), between, wrong, outside, filled);
	gFailed += wrong != 0u || outside != 0u || between * 2u < want.size();
}
} // namespace

int main(int argc, char** argv)
{
	if (argc != 2)
	{
		std::printf("usage: %s <xefg_mfg_programs\\vulkan\\dp4a>\n", argv[0]);
		return 2;
	}
	{
		// 127 less -128 and 127 more doesn't fit in three weights: the usual kernels go on then
		std::vector<int8_t> w(xefg_unet_products::WeightBytes(16u, 16u));
		w[0] = w[2u * 256u] = 127;
		w[256u] = -127;
		const bool fits = !xefg_unet_products::MakeLists(w, 16u, 16u, false).products.empty();
		w[256u] = -128;
		if (!fits || !xefg_unet_products::MakeLists(w, 16u, 16u, false).products.empty())
		{
			std::printf("FAIL: the sum that doesn't fit\n");
			++gFailed;
		}
	}
	Gpu gpu;
	uint32_t seed = 1u;
	for (const Layer& layer : kLayers)
	{
		Compare(gpu, argv[1], layer, 70u, 37u, 0, 0u, ++seed);
		Compare(gpu, argv[1], layer, 33u, 18u, 1, 0u, ++seed);
		Compare(gpu, argv[1], layer, 64u, 32u, 2, 0u, ++seed);
		if (layer.kind == Kind::Up)
			Compare(gpu, argv[1], layer, 45u, 27u, 0, 7u, ++seed);
	}
	std::printf("%d failed\n", gFailed);
	return gFailed != 0;
}
