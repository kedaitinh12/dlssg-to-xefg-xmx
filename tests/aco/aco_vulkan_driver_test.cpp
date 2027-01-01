// SPDX-License-Identifier: GPL-3.0-or-later
//
// AcoVulkanDriver.h against a driver made up here: which calls it makes, in which order and with what in them, that it gives everything back, and what
// happens when any one of them is refused. Each kernel of aco_unet.bin for each chip goes through it. What AMD's driver says to this, it doesn't show.
//
// C++23. usage: aco_vulkan_driver_test <aco_unet.bin>
#include "made_up_binary.h"
#include "../../src/MfgPort/Aco/AcoUNetPolicy.h"
#include "../../src/vulkan/AcoVulkanDriver.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>

namespace aco = xefg_aco;
namespace vk = xefg_aco::vk;

namespace
{
[[noreturn]] void Fail(const string& what)
{
	fprintf(stderr, "FAIL: %s\n", what.c_str());
	exit(1);
}
void Expect(bool good, const string& what)
{
	if (!good)
		Fail(what);
}

struct Module
{
	vector<uint32_t> code;
};
struct Pipeline
{
	Bytes file; // as the driver gives it out
	bool loaded = false;
};
struct Binary
{
	Bytes file;
	Bytes key;
};

struct Made
{
	uint32_t flags = 0x4E;
	pal::Places places{ 0, 1, 2 };
	uint32_t binaries = 1;
	int refuse = -1; // the call, counted from 0
	int call = 0;
	int modules = 0, pipelines = 0, opened = 0; // what hasn't been given back
	Bytes lastKey, lastFile;
	vector<uint32_t> numbers;

	bool Refused() { return call++ == refuse; }
} driver;

VkDevice const kDevice = reinterpret_cast<VkDevice>(uintptr_t(0x10));
VkPipelineLayout const kLayout = reinterpret_cast<VkPipelineLayout>(uintptr_t(0x20));

template <class T, class Handle> T* As(Handle h) { return reinterpret_cast<T*>(h); }

VkResult VKAPI_CALL CreateModule(VkDevice device, const VkShaderModuleCreateInfo* info, const VkAllocationCallbacks*, VkShaderModule* made)
{
	Expect(device == kDevice && info->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO && info->codeSize % 4 == 0, "a shader module");
	if (driver.Refused())
		return VK_ERROR_OUT_OF_HOST_MEMORY;
	driver.modules++;
	*made = reinterpret_cast<VkShaderModule>(new Module{ { info->pCode, info->pCode + info->codeSize / 4 } });
	return VK_SUCCESS;
}
void VKAPI_CALL DestroyModule(VkDevice, VkShaderModule m, const VkAllocationCallbacks*)
{
	driver.modules--;
	delete As<Module>(m);
}

template <class T> const T* Next(const void* next, VkStructureType type)
{
	for (; next; next = static_cast<const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo*>(next)->pNext)
		if (static_cast<const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo*>(next)->sType == type)
			return static_cast<const T*>(next);
	return nullptr;
}

VkResult VKAPI_CALL CreatePipelines(VkDevice, VkPipelineCache cache, uint32_t count, const VkComputePipelineCreateInfo* info, const VkAllocationCallbacks*, VkPipeline* made)
{
	*made = VK_NULL_HANDLE;
	Expect(!cache && count == 1 && info->layout == kLayout && info->stage.stage == VK_SHADER_STAGE_COMPUTE_BIT && string(info->stage.pName) == "main", "a pipeline");
	const auto* const wave = Next<VkPipelineShaderStageRequiredSubgroupSizeCreateInfo>(info->stage.pNext, VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO);
	Expect(wave && wave->requiredSubgroupSize == 32, "waves of 32");
	const auto* const special = info->stage.pSpecializationInfo;
	Expect(special && special->mapEntryCount == 2 && special->dataSize == 8, "its numbers");
	uint32_t numbers[2];
	memcpy(numbers, special->pData, sizeof(numbers));
	const auto& code = As<Module>(info->stage.module)->code;
	const auto* const keeps = Next<VkPipelineCreateFlags2CreateInfoKHR>(info->pNext, VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR);
	const auto* const from = Next<VkPipelineBinaryInfoKHR>(info->pNext, VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR);
	// The two don't go together
	Expect((keeps != nullptr) != (from != nullptr), "a pipeline is either kept or loaded");
	if (driver.Refused())
		return VK_ERROR_INITIALIZATION_FAILED;
	auto* const p = new Pipeline;
	if (from)
	{
		Expect(from->binaryCount == 1, "one binary");
		p->file = As<Binary>(from->pPipelineBinaries[0])->file, p->loaded = true;
		driver.lastFile = p->file, driver.lastKey = As<Binary>(from->pPipelineBinaries[0])->key;
	}
	else
	{
		Expect(keeps->flags == VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR, "what is kept");
		driver.numbers.push_back(numbers[1]);
		const auto same = [&](const auto& shell) { return equal(code.begin(), code.end(), begin(shell), end(shell)); };
		const auto& at = driver.places;
		vector<uint32_t> has;
		if (same(aco::shell::kWrites)) has = { at.written };
		else if (same(aco::shell::kCopies)) has = { at.read, at.written };
		else if (same(aco::shell::kWhole)) has = { at.read, at.written, at.push, at.push + 1 };
		else Fail("a shader that isn't one of the shells");
		p->file = Driver(driver.flags, has, numbers[0] * 4);
	}
	driver.pipelines++;
	*made = reinterpret_cast<VkPipeline>(p);
	return VK_SUCCESS;
}
void VKAPI_CALL DestroyPipeline(VkDevice, VkPipeline p, const VkAllocationCallbacks*)
{
	driver.pipelines--;
	delete As<Pipeline>(p);
}

VkResult VKAPI_CALL CreateBinaries(VkDevice, const VkPipelineBinaryCreateInfoKHR* info, const VkAllocationCallbacks*, VkPipelineBinaryHandlesInfoKHR* out)
{
	Expect((info->pipeline != VK_NULL_HANDLE) + (info->pKeysAndDataInfo != nullptr) + (info->pPipelineCreateInfo != nullptr) == 1, "a binary comes from one thing");
	if (driver.Refused())
		return VK_ERROR_INITIALIZATION_FAILED;
	if (!out->pPipelineBinaries)
	{
		out->pipelineBinaryCount = driver.binaries;
		return VK_SUCCESS;
	}
	Expect(out->pipelineBinaryCount == 1, "room for it");
	auto* const b = new Binary;
	if (info->pipeline)
	{
		Expect(!As<Pipeline>(info->pipeline)->loaded, "from a pipeline that was kept");
		b->file = As<Pipeline>(info->pipeline)->file, b->key = { 1, 2, 3, 4 };
	}
	else
	{
		const auto& all = *info->pKeysAndDataInfo;
		Expect(all.binaryCount == 1 && all.pPipelineBinaryKeys->sType == VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR && all.pPipelineBinaryKeys->keySize == 16, "a key");
		const auto* const data = static_cast<const uint8_t*>(all.pPipelineBinaryData->pData);
		b->file.assign(data, data + all.pPipelineBinaryData->dataSize), b->key.assign(all.pPipelineBinaryKeys->key, all.pPipelineBinaryKeys->key + 16);
	}
	driver.opened++;
	out->pPipelineBinaries[0] = reinterpret_cast<VkPipelineBinaryKHR>(b);
	return VK_SUCCESS;
}
VkResult VKAPI_CALL BinaryData(VkDevice, const VkPipelineBinaryDataInfoKHR* info, VkPipelineBinaryKeyKHR* key, size_t* bytes, void* data)
{
	const auto& b = *As<Binary>(info->pipelineBinary);
	Expect(key && key->sType == VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR, "room for the key");
	if (driver.Refused())
		return VK_ERROR_OUT_OF_HOST_MEMORY;
	if (data)
	{
		if (*bytes < b.file.size())
			return VK_ERROR_OUT_OF_HOST_MEMORY;
		memcpy(data, b.file.data(), b.file.size());
	}
	*bytes = b.file.size(), key->keySize = uint32_t(b.key.size());
	return VK_SUCCESS;
}
void VKAPI_CALL DestroyBinary(VkDevice, VkPipelineBinaryKHR b, const VkAllocationCallbacks*)
{
	driver.opened--;
	delete As<Binary>(b);
}

vk::Functions Functions(const char* without = "")
{
	vk::Functions f;
	const bool all = f.From([&](const char* name) -> PFN_vkVoidFunction {
		const pair<const char*, PFN_vkVoidFunction> has[]{
			{ "vkCreateShaderModule", reinterpret_cast<PFN_vkVoidFunction>(&CreateModule) }, { "vkDestroyShaderModule", reinterpret_cast<PFN_vkVoidFunction>(&DestroyModule) },
			{ "vkCreateComputePipelines", reinterpret_cast<PFN_vkVoidFunction>(&CreatePipelines) }, { "vkDestroyPipeline", reinterpret_cast<PFN_vkVoidFunction>(&DestroyPipeline) },
			{ "vkCreatePipelineBinariesKHR", reinterpret_cast<PFN_vkVoidFunction>(&CreateBinaries) }, { "vkGetPipelineBinaryDataKHR", reinterpret_cast<PFN_vkVoidFunction>(&BinaryData) },
			{ "vkDestroyPipelineBinaryKHR", reinterpret_cast<PFN_vkVoidFunction>(&DestroyBinary) } };
		for (const auto& [n, at] : has)
			if (string(n) == name && string(without) != name)
				return at;
		return nullptr;
	});
	Expect(all == (without[0] == 0), "whether the driver has all of it");
	return f;
}
void AllBack(int pipelines = 0) { Expect(!driver.modules && driver.pipelines == pipelines && !driver.opened, "everything is given back"); }
} // namespace

int main(int argc, char** argv)
{
	if (argc < 2)
		Fail("usage: aco_vulkan_driver_test <aco_unet.bin>");
	ifstream f(argv[1], ios::binary);
	const Bytes file(istreambuf_iterator<char>(f), {});
	aco::Pack pack;
	Expect(pack.Open(file), "the file of the kernels");
	for (const char* name : { "vkCreateShaderModule", "vkCreatePipelineBinariesKHR", "vkGetPipelineBinaryDataKHR", "vkDestroyPipelineBinaryKHR" })
		Functions(name);
	const auto functions = Functions();

	aco::PackHead head;
	memcpy(&head, file.data(), sizeof(head));
	uint32_t kernels = 0;
	for (const pal::Places places : { pal::Places{ 0, 1, 2 }, { 49, 48, 0 } })
		for (uint32_t i = 0; i < head.entries; i++)
		{
			aco::PackEntry e;
			memcpy(&e, file.data() + sizeof(head) + i * sizeof(e), sizeof(e));
			if (e.kernel == uint32_t(aco::Kernel::TailCompose))
				continue;
			driver = {};
			driver.places = places, driver.flags = e.machine;
			vk::Driver d;
			d.Use(functions, kDevice, kLayout);
			Expect(d.Ask() == nullptr && d.Machine() == e.machine && d.Places().read == places.read && d.Places().written == places.written && d.Places().push == places.push, "what it finds out");
			const int asked = driver.call;
			Expect(d.Ask() == nullptr && driver.call == asked, "it asks once");
			AllBack();
			const span<const uint8_t> kernel(file.data() + e.at, e.bytes);
			VkPipeline made = VK_NULL_HANDLE;
			const char* const why = d.Make(kernel, i, made);
			Expect(!why && made, string("a kernel's pipeline: ") + (why ? why : ""));
			AllBack(1);
			pal::Object in, out;
			Expect(!pal::Open(kernel, in) && !pal::Open(driver.lastFile, out) && equal(in.code.begin(), in.code.end(), out.code.begin(), out.code.end(), [](auto, auto) { return true; }), "what the driver got");
			const auto key = driver.lastKey;
			DestroyPipeline(kDevice, made, nullptr);
			// Another one has another key, though the same kernel would do with the same
			VkPipeline again = VK_NULL_HANDLE;
			Expect(!d.Make(kernel, i, again) && driver.lastKey == key, "the same key for the same file");
			DestroyPipeline(kDevice, again, nullptr);
			AllBack();
			kernels++;
		}
	printf("%u kernels get to the driver\n", kernels);

	// Whichever call is refused, it says so, and leaves nothing behind
	const auto kernel = pack.Find(aco::Kernel::Conv10, 78).elf;
	driver = {};
	{
		vk::Driver d;
		d.Use(functions, kDevice, kLayout);
		VkPipeline made = VK_NULL_HANDLE;
		Expect(!d.Make(kernel, 1, made), "it works");
		DestroyPipeline(kDevice, made, nullptr);
	}
	const int calls = driver.call;
	for (int refuse = 0; refuse < calls; refuse++)
	{
		driver = {};
		driver.refuse = refuse;
		vk::Driver d;
		d.Use(functions, kDevice, kLayout);
		VkPipeline made = VK_NULL_HANDLE;
		const char* const why = d.Make(kernel, 1, made);
		Expect(why && !made, "call " + to_string(refuse) + " refused");
		AllBack();
		const int before = driver.call;
		if (d.Ask()) // it doesn't ask again after it was refused
			Expect(d.Make(kernel, 2, made) != nullptr && driver.call == before, "no second try");
	}
	printf("%d calls, each refused once: nothing is left behind\n", calls);

	const auto refused = [&](const char* as) {
		vk::Driver d;
		d.Use(functions, kDevice, kLayout);
		VkPipeline made = VK_NULL_HANDLE;
		const char* const why = d.Make(kernel, 1, made);
		if (!why || made || string(why) != as)
			Fail(string("refused as ") + (why ? why : "nothing") + ", not " + as);
		AllBack();
	};
	driver = {}, driver.binaries = 2, refused("binary_count");
	driver = {}, driver.binaries = 0, refused("binary_count");
	{
		driver = {}, driver.flags = 0x36; // RX 6800
		vk::Driver d;
		d.Use(functions, kDevice, kLayout);
		Expect(!d.Ask() && !pal::ChipOfMachine(d.Machine()), "a card that there are no kernels for");
		AllBack();
	}
	printf("PASS\n");
}
