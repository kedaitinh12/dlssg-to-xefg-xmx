// SPDX-License-Identifier: GPL-3.0-or-later
//
// One SPIR-V kernel through the Mesa of BuildMesa.sh, without a graphics card: body.bin and config.json come into the folder that this runs in.
// usage: compile_null <file.spv> <tables>
// tables: a letter for each descriptor table that isn't the kernel's own buffers: b a buffer, t a texture to read, i one to write.
// Nothing is dispatched. After Valarck's experiments/aco-win-rdna2/compile_null.cpp (GPL-3.0), see NOTICE.md.
#include <vulkan/vulkan.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <vector>

#define CHECK(x) if (const VkResult r = (x); r != VK_SUCCESS) { std::fprintf(stderr, "line %d: %d\n", __LINE__, r); return 1; }

int main(int argc, char** argv)
{
	if (argc != 3)
		return 2;
	VkApplicationInfo app{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
	app.apiVersion = VK_API_VERSION_1_3;
	VkInstanceCreateInfo ii{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
	ii.pApplicationInfo = &app;
	VkInstance instance;
	CHECK(vkCreateInstance(&ii, nullptr, &instance));
	uint32_t one = 1u;
	VkPhysicalDevice card = VK_NULL_HANDLE;
	vkEnumeratePhysicalDevices(instance, &one, &card);
	if (!card)
		return 1;
	VkPhysicalDeviceProperties properties;
	vkGetPhysicalDeviceProperties(card, &properties);
	std::printf("%s\n", properties.deviceName);

	const float priority = 1.0f;
	const VkDeviceQueueCreateInfo queue{ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, 0, 1, &priority };
	VkPhysicalDeviceFeatures features{};
	features.shaderInt16 = VK_TRUE;
	VkPhysicalDeviceVulkan12Features f12{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
	f12.shaderInt8 = f12.vulkanMemoryModel = f12.storageBuffer8BitAccess = VK_TRUE;
	VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrix{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, &f12, VK_TRUE, VK_FALSE };
	VkPhysicalDeviceVulkan13Features f13{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &matrix };
	f13.shaderIntegerDotProduct = f13.subgroupSizeControl = f13.computeFullSubgroups = f13.maintenance4 = VK_TRUE;
	const char* const names[] = { VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME };
	const VkDeviceCreateInfo di{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f13, 0, 1, &queue, 0, nullptr, 1, names, &features };
	VkDevice device;
	CHECK(vkCreateDevice(card, &di, nullptr, &device));

	std::vector<VkDescriptorSetLayout> sets;
	const auto set = [&](const std::vector<VkDescriptorSetLayoutBinding>& b) {
		const VkDescriptorSetLayoutCreateInfo li{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, static_cast<uint32_t>(b.size()), b.data() };
		sets.emplace_back();
		return vkCreateDescriptorSetLayout(device, &li, nullptr, &sets.back());
	};
	std::vector<VkDescriptorSetLayoutBinding> buffers;
	for (uint32_t i = 0; i < 8u; ++i)
		buffers.push_back({ i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr });
	CHECK(set(buffers));
	for (const char* t = argv[2]; *t; ++t)
		CHECK(set({ { 0, *t == 't' ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : *t == 'i' ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
			VK_SHADER_STAGE_COMPUTE_BIT, nullptr } }));
	const VkPushConstantRange constants{ VK_SHADER_STAGE_COMPUTE_BIT, 0, 64 };
	const VkPipelineLayoutCreateInfo pi{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, static_cast<uint32_t>(sets.size()), sets.data(), 1, &constants };
	VkPipelineLayout layout;
	CHECK(vkCreatePipelineLayout(device, &pi, nullptr, &layout));

	std::ifstream file(argv[1], std::ios::binary);
	const std::vector<char> code((std::istreambuf_iterator<char>(file)), {});
	const VkShaderModuleCreateInfo mi{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, code.size(), reinterpret_cast<const uint32_t*>(code.data()) };
	VkShaderModule module;
	CHECK(vkCreateShaderModule(device, &mi, nullptr, &module));
	const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo wave{ VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, 32 };
	VkComputePipelineCreateInfo ci{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
	ci.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &wave, VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT, VK_SHADER_STAGE_COMPUTE_BIT,
		module, "main", nullptr };
	ci.layout = layout;
	setenv("XEMFG_ACO_EXPORT", "1", 1);
	VkPipeline pipeline;
	CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline));
}
