#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// How AMD's Vulkan driver for Windows takes a kernel of aco_unet.bin: VK_KHR_pipeline_binary gives out what the driver made of a shader with the same layout, the
// kernel takes its code's place (AcoPalBinary.h), and a pipeline is made of that. Every step can be refused, and then the caller stays with the ordinary shaders.
// Nothing here is Windows' own: tests/aco/aco_vulkan_driver_test.cpp has a driver made up for it.

#include "../MfgPort/Aco/AcoPalBinary.h"
#include "../MfgPort/Aco/AcoShell.h"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <vector>

namespace xefg_aco::vk
{

// 48 words of constants: what any driver with Vulkan 1.4 takes, and AMD's have VK_KHR_pipeline_binary only with it
inline constexpr uint32_t kPushBytes = 48u * 4u;

struct Functions
{
	PFN_vkCreateShaderModule createModule = nullptr;
	PFN_vkDestroyShaderModule destroyModule = nullptr;
	PFN_vkCreateComputePipelines createPipelines = nullptr;
	PFN_vkDestroyPipeline destroyPipeline = nullptr;
	PFN_vkCreatePipelineBinariesKHR createBinaries = nullptr;
	PFN_vkGetPipelineBinaryDataKHR binaryData = nullptr;
	PFN_vkDestroyPipelineBinaryKHR destroyBinary = nullptr;

	template <class Load>
	bool From(Load&& load) noexcept
	{
		createModule = reinterpret_cast<PFN_vkCreateShaderModule>(load("vkCreateShaderModule"));
		destroyModule = reinterpret_cast<PFN_vkDestroyShaderModule>(load("vkDestroyShaderModule"));
		createPipelines = reinterpret_cast<PFN_vkCreateComputePipelines>(load("vkCreateComputePipelines"));
		destroyPipeline = reinterpret_cast<PFN_vkDestroyPipeline>(load("vkDestroyPipeline"));
		createBinaries = reinterpret_cast<PFN_vkCreatePipelineBinariesKHR>(load("vkCreatePipelineBinariesKHR"));
		binaryData = reinterpret_cast<PFN_vkGetPipelineBinaryDataKHR>(load("vkGetPipelineBinaryDataKHR"));
		destroyBinary = reinterpret_cast<PFN_vkDestroyPipelineBinaryKHR>(load("vkDestroyPipelineBinaryKHR"));
		return createModule && destroyModule && createPipelines && destroyPipeline && createBinaries && binaryData && destroyBinary;
	}
};

class Driver
{
public:
	// layout: set 0 a sampled image, set 1 a storage image, both at binding 0, and kPushBytes of push constants. The caller's
	void Use(const Functions& functions, VkDevice device, VkPipelineLayout layout) noexcept { *this = {}, f_ = functions, device_ = device, layout_ = layout; }

	// The chip that the driver compiles for, and where it has what a shader is given. Null: known. Otherwise why not, for the log
	const char* Ask() noexcept
	{
		if (asked_)
			return why_;
		asked_ = true;
		try
		{
			std::vector<uint8_t> files[3];
			pal::Object objects[3];
			const std::span<const uint32_t> shaders[]{ shell::kWrites, shell::kCopies, shell::kWhole };
			for (uint32_t i = 0u; i < 3u; ++i)
				if ((why_ = Compile(shaders[i], 64u, 1u + i, files[i])) != nullptr || (why_ = pal::Open(files[i], objects[i])) != nullptr)
					return why_;
			if ((why_ = pal::Find(objects[0], objects[1], objects[2], places_)) != nullptr)
				return why_;
			machine_ = objects[2].Machine();
		}
		catch (...)
		{
			why_ = "memory";
		}
		return why_;
	}
	uint8_t Machine() const noexcept { return machine_; }
	const pal::Places& Places() const noexcept { return places_; }

	// kernel: the pack's for Machine(). Chips of one line have the same file there, so that it can name another. number: another one for each. Null when it is made
	const char* Make(std::span<const uint8_t> kernel, uint32_t number, VkPipeline& pipeline) noexcept
	{
		pipeline = VK_NULL_HANDLE;
		if (const char* const why = Ask())
			return why;
		try
		{
			pal::Object k;
			if (pal::Open(kernel, k) != nullptr)
				return "kernel";
			const pal::Value* const shared = k.Stage()->Find(".lds_size");
			std::vector<uint8_t> shellFile, made;
			if (const char* const why = Compile(shell::kWhole, shared ? static_cast<uint32_t>(shared->number) : 0u, 16u + number, shellFile))
				return why;
			if (const char* const why = pal::Put(shellFile, kernel, places_, made))
				return why;
			return Load(made, shared ? static_cast<uint32_t>(shared->number) : 0u, 16u + number, pipeline);
		}
		catch (...)
		{
			return "memory";
		}
	}

private:
	struct Shader
	{
		VkShaderModule module = VK_NULL_HANDLE;
		uint32_t numbers[2]{};
		VkSpecializationMapEntry entries[2]{ { 0u, 0u, 4u }, { 1u, 4u, 4u } };
		VkSpecializationInfo special{ 2u, entries, sizeof(numbers), numbers };
		VkPipelineShaderStageRequiredSubgroupSizeCreateInfo wave{ VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, 32u };
		VkComputePipelineCreateInfo info{};
	};
	bool Begin(Shader& s, std::span<const uint32_t> code, uint32_t sharedBytes, uint32_t number, const void* next) noexcept
	{
		VkShaderModuleCreateInfo m{};
		m.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
		m.codeSize = code.size_bytes();
		m.pCode = code.data();
		if (f_.createModule(device_, &m, nullptr, &s.module) != VK_SUCCESS)
			return false;
		s.numbers[0] = sharedBytes < 4u ? 1u : (sharedBytes + 3u) / 4u;
		s.numbers[1] = number;
		s.info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
		s.info.pNext = next;
		s.info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
		s.info.stage.pNext = &s.wave;
		s.info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
		s.info.stage.module = s.module;
		s.info.stage.pName = "main";
		s.info.stage.pSpecializationInfo = &s.special;
		s.info.layout = layout_;
		return true;
	}

	// The binary of a pipeline that the driver makes of a shell
	const char* Compile(std::span<const uint32_t> code, uint32_t sharedBytes, uint32_t number, std::vector<uint8_t>& file)
	{
		VkPipelineCreateFlags2CreateInfoKHR keeps{};
		keeps.sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR;
		keeps.flags = VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR;
		Shader s;
		if (!Begin(s, code, sharedBytes, number, &keeps))
			return "shell_module";
		VkPipeline pipeline = VK_NULL_HANDLE;
		const VkResult made = f_.createPipelines(device_, VK_NULL_HANDLE, 1u, &s.info, nullptr, &pipeline);
		const char* const why = made != VK_SUCCESS || !pipeline ? "shell_pipeline" : Take(pipeline, file);
		if (pipeline)
			f_.destroyPipeline(device_, pipeline, nullptr);
		f_.destroyModule(device_, s.module, nullptr);
		return why;
	}
	const char* Take(VkPipeline pipeline, std::vector<uint8_t>& file)
	{
		VkPipelineBinaryCreateInfoKHR of{};
		of.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR;
		of.pipeline = pipeline;
		VkPipelineBinaryHandlesInfoKHR handles{};
		handles.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR;
		if (f_.createBinaries(device_, &of, nullptr, &handles) != VK_SUCCESS || handles.pipelineBinaryCount != 1u)
			return "binary_count";
		VkPipelineBinaryKHR binary = VK_NULL_HANDLE;
		handles.pPipelineBinaries = &binary;
		if (f_.createBinaries(device_, &of, nullptr, &handles) != VK_SUCCESS || !binary)
			return "binary";
		VkPipelineBinaryDataInfoKHR what{};
		what.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_DATA_INFO_KHR;
		what.pipelineBinary = binary;
		VkPipelineBinaryKeyKHR key{};
		key.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR;
		size_t bytes = 0u;
		const char* why = "binary_data";
		if (f_.binaryData(device_, &what, &key, &bytes, nullptr) == VK_SUCCESS && bytes != 0u && bytes <= kMostPack)
		{
			try
			{
				file.resize(bytes);
				if (f_.binaryData(device_, &what, &key, &bytes, file.data()) == VK_SUCCESS && bytes <= file.size())
					file.resize(bytes), why = nullptr;
			}
			catch (...)
			{
				why = "memory";
			}
		}
		f_.destroyBinary(device_, binary, nullptr);
		return why;
	}

	// As the shell was made, but for its code
	const char* Load(std::vector<uint8_t>& file, uint32_t sharedBytes, uint32_t number, VkPipeline& pipeline) noexcept
	{
		// A key of its own, or the driver could take it for the shell
		VkPipelineBinaryKeyKHR key{};
		key.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR;
		key.keySize = 16u;
		uint64_t sums[2]{ 0xCBF29CE484222325ull, 0x9E3779B97F4A7C15ull };
		for (const uint8_t b : file)
			for (uint64_t& sum : sums)
				sum = (sum ^ b) * 0x100000001B3ull;
		std::memcpy(key.key, sums, sizeof(sums));
		VkPipelineBinaryDataKHR data{};
		data.dataSize = file.size();
		data.pData = file.data();
		const VkPipelineBinaryKeysAndDataKHR all{ 1u, &key, &data };
		VkPipelineBinaryCreateInfoKHR from{};
		from.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR;
		from.pKeysAndDataInfo = &all;
		VkPipelineBinaryKHR binary = VK_NULL_HANDLE;
		VkPipelineBinaryHandlesInfoKHR handles{};
		handles.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR;
		handles.pipelineBinaryCount = 1u;
		handles.pPipelineBinaries = &binary;
		if (f_.createBinaries(device_, &from, nullptr, &handles) != VK_SUCCESS || !binary)
			return "binary_refused";

		VkPipelineBinaryInfoKHR uses{};
		uses.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR;
		uses.binaryCount = 1u;
		uses.pPipelineBinaries = &binary;
		const char* why = "shell_module";
		Shader s;
		if (Begin(s, shell::kWhole, sharedBytes, number, &uses))
		{
			if (f_.createPipelines(device_, VK_NULL_HANDLE, 1u, &s.info, nullptr, &pipeline) != VK_SUCCESS)
				pipeline = VK_NULL_HANDLE;
			why = pipeline ? nullptr : "pipeline_refused";
			f_.destroyModule(device_, s.module, nullptr);
		}
		f_.destroyBinary(device_, binary, nullptr);
		return why;
	}

	Functions f_{};
	VkDevice device_ = VK_NULL_HANDLE;
	VkPipelineLayout layout_ = VK_NULL_HANDLE;
	pal::Places places_;
	const char* why_ = nullptr;
	uint8_t machine_ = 0u;
	bool asked_ = false;
};

} // namespace xefg_aco::vk
