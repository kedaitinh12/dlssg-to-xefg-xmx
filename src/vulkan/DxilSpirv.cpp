#include "xvk_internal.h"
#include "DxilSpirv.h"
#include "SpirvFuse.h"

#ifdef XEMFG_DXIL_SPIRV
#include <dxil_spirv_c.h>
#endif

namespace xvk
{
#ifndef XEMFG_DXIL_SPIRV
bool CanTranslateDxil() noexcept { return false; }

std::unique_ptr<Program> TranslateDxil(const std::string&, const void*, size_t, const RootLayout&, std::string& error)
{
	error = "this build has no dxil-spirv";
	return nullptr;
}
#else
namespace
{
	// As many registers of one class as there are numbers between two bases
	constexpr uint32_t kRegisters = 64;
	static_assert(kUavBase - kSrvBase == kRegisters && kCbvBase - kUavBase == kRegisters && kSamplerBase - kCbvBase == kRegisters);

	struct Asked
	{
		const RootLayout& root;
		std::string* error;
		bool constants = false; // the shader reads the root signature's

		bool Takes(const dxil_spv_d3d_binding& at, const char* what) const
		{
			// It asks for each descriptor by itself when it isn't given the whole range
			if (at.range_size == UINT_MAX)
				return false;
			if (at.register_space == 0 && at.range_size == 1 && at.register_index < kRegisters)
				return true;
			*error = std::string(what) + std::to_string(at.register_index) + " of space " + std::to_string(at.register_space) + ", " + std::to_string(at.range_size) + " of them";
			return false;
		}
	};

	bool IsBuffer(dxil_spv_resource_kind kind) { return kind == DXIL_SPV_RESOURCE_KIND_RAW_BUFFER || kind == DXIL_SPV_RESOURCE_KIND_STRUCTURED_BUFFER; }

	dxil_spv_bool Srv(void* user, const dxil_spv_d3d_binding* at, dxil_spv_srv_vulkan_binding* to)
	{
		const auto& asked = *static_cast<const Asked*>(user);
		if (!asked.Takes(*at, "t"))
			return DXIL_SPV_FALSE;
		*to = {};
		to->buffer_binding.binding = kSrvBase + at->register_index;
		to->buffer_binding.descriptor_type = IsBuffer(at->kind) ? DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO : DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY;
		return DXIL_SPV_TRUE;
	}

	dxil_spv_bool Uav(void* user, const dxil_spv_uav_d3d_binding* at, dxil_spv_uav_vulkan_binding* to)
	{
		const auto& asked = *static_cast<const Asked*>(user);
		if (!asked.Takes(at->d3d_binding, "u"))
			return DXIL_SPV_FALSE;
		if (at->has_counter)
		{
			*asked.error = "a UAV with a counter";
			return DXIL_SPV_FALSE;
		}
		*to = {};
		to->buffer_binding.binding = kUavBase + at->d3d_binding.register_index;
		to->buffer_binding.descriptor_type = IsBuffer(at->d3d_binding.kind) ? DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO : DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY;
		return DXIL_SPV_TRUE;
	}

	dxil_spv_bool Cbv(void* user, const dxil_spv_d3d_binding* at, dxil_spv_cbv_vulkan_binding* to)
	{
		auto& asked = *static_cast<Asked*>(user);
		*to = {};
		for (const auto& parameter : asked.root.parameters)
			if (parameter.type == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS && parameter.shaderRegister == at->register_index && parameter.space == at->register_space)
			{
				asked.constants = true;
				to->push_constant = DXIL_SPV_TRUE; // from the first word: there is one such parameter (PipelineState::Init)
				return DXIL_SPV_TRUE;
			}
		if (!asked.Takes(*at, "b"))
			return DXIL_SPV_FALSE;
		to->vulkan.uniform_binding.binding = kCbvBase + at->register_index;
		return DXIL_SPV_TRUE;
	}

	dxil_spv_bool Sampler(void* user, const dxil_spv_d3d_binding* at, dxil_spv_vulkan_binding* to)
	{
		if (!static_cast<const Asked*>(user)->Takes(*at, "s"))
			return DXIL_SPV_FALSE;
		*to = {};
		to->binding = kSamplerBase + at->register_index;
		return DXIL_SPV_TRUE;
	}

	void Said(void* user, dxil_spv_log_level level, const char* message)
	{
		if (level < DXIL_SPV_LOG_LEVEL_ERROR || !message)
			return;
		auto& error = *static_cast<std::string*>(user);
		if (error.empty() && (error = message).ends_with('\n'))
			error.pop_back();
	}

	struct Blob
	{
		dxil_spv_parsed_blob it = nullptr;
		~Blob() { if (it) dxil_spv_parsed_blob_free(it); }
	};

	struct Converter
	{
		dxil_spv_converter it = nullptr;
		~Converter() { if (it) dxil_spv_converter_free(it); }
	};
}

bool CanTranslateDxil() noexcept { return true; }

std::unique_ptr<Program> TranslateDxil(const std::string& sha256, const void* dxil, size_t bytes, const RootLayout& root, std::string& error)
{
	error.clear();
	struct Listening
	{
		explicit Listening(std::string& error) { dxil_spv_set_thread_log_callback(Said, &error); }
		~Listening() { dxil_spv_set_thread_log_callback(nullptr, nullptr); }
	} listening(error);
	const auto fail = [&](const char* why) {
		if (error.empty())
			error = why;
		return nullptr;
	};

	Blob blob;
	if (dxil_spv_parse_dxil_blob(dxil, bytes, &blob.it) != DXIL_SPV_SUCCESS)
		return fail("it isn't DXIL that can be read");
	Converter converter;
	if (dxil_spv_create_converter(blob.it, &converter.it) != DXIL_SPV_SUCCESS)
		return fail("no converter");

	uint32_t words = 0;
	for (const auto& parameter : root.parameters)
		if (parameter.type == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS)
			words = parameter.num32;
	Asked asked{ root, &error };
	dxil_spv_converter_set_srv_remapper(converter.it, Srv, &asked);
	dxil_spv_converter_set_uav_remapper(converter.it, Uav, &asked);
	dxil_spv_converter_set_cbv_remapper(converter.it, Cbv, &asked);
	dxil_spv_converter_set_sampler_remapper(converter.it, Sampler, &asked);
	dxil_spv_converter_set_root_constant_word_count(converter.it, words);

	// As the files have it: the products of the GPU, buffers from wherever their first element is, and Vulkan's first memory model, since the game's device may not have
	// the other one. And sums as they are written, where the driver would be free to round once instead of twice: FuseProducts says where it is once
	const dxil_spv_option_shader_i8_dot products{ { DXIL_SPV_OPTION_SHADER_I8_DOT }, DXIL_SPV_TRUE };
	const dxil_spv_option_ssbo_alignment alignment{ { DXIL_SPV_OPTION_SSBO_ALIGNMENT }, 1 };
	const dxil_spv_option_vulkan_memory_model memory{ { DXIL_SPV_OPTION_VULKAN_MEMORY_MODEL }, DXIL_SPV_FALSE };
	const dxil_spv_option_precise_control sums{ { DXIL_SPV_OPTION_PRECISE_CONTROL }, DXIL_SPV_TRUE, DXIL_SPV_FALSE };
	for (const dxil_spv_option_base* option : { &products.base, &alignment.base, &memory.base, &sums.base })
		if (dxil_spv_converter_add_option(converter.it, option) != DXIL_SPV_SUCCESS)
			return fail("an option that it doesn't know");

	dxil_spv_compiled_spirv made{};
	if (dxil_spv_converter_run(converter.it) != DXIL_SPV_SUCCESS || dxil_spv_converter_get_compiled_spirv(converter.it, &made) != DXIL_SPV_SUCCESS || !made.data || made.size % 4)
		return fail("it can't be translated");

	auto program = std::make_unique<Program>();
	program->sha256 = sha256;
	program->spirv.assign(static_cast<const uint32_t*>(made.data), static_cast<const uint32_t*>(made.data) + made.size / 4);
	FuseProducts(program->spirv);
	program->pushConstantBytes = asked.constants ? words * 4 : 0;
	const auto shape = VulkanDp4aPolicy::InspectSpirvInterface(program->spirv.data(), program->spirv.size());
	if (!shape.valid)
		return fail("what came out isn't SPIR-V that can be read");
	for (const auto& binding : shape.bindings)
		switch (binding.type)
		{
		case VulkanDp4aPolicy::DescriptorType::StorageBuffer: program->bindings.push_back({ binding.binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER }); break;
		case VulkanDp4aPolicy::DescriptorType::UniformBuffer: program->bindings.push_back({ binding.binding, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER }); break;
		case VulkanDp4aPolicy::DescriptorType::SampledImage: program->bindings.push_back({ binding.binding, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE }); break;
		case VulkanDp4aPolicy::DescriptorType::StorageImage: program->bindings.push_back({ binding.binding, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE }); break;
		case VulkanDp4aPolicy::DescriptorType::Sampler: program->bindings.push_back({ binding.binding, VK_DESCRIPTOR_TYPE_SAMPLER }); break;
		default: return fail("a binding of another kind");
		}
	return program;
}
#endif
} // namespace xvk
