// SPDX-License-Identifier: GPL-3.0-or-later
//
// src/vulkan/RayQueryWave32.h with SPIR-V modules put together here and a driver that only writes down what it is asked for.

#include "vulkan/RayQueryWave32.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <set>

using namespace VulkanHost::RayQueryWave32;

static int checks = 0, failed = 0;
#define CHECK(x) do { ++checks; if (!(x)) { ++failed; std::printf("FAIL %d: %s\n", __LINE__, #x); } } while (0)

// ---- Modules

struct Spirv
{
	std::vector<uint32_t> code{ 0x07230203u, 0x00010500u, 0u, 100u, 0u };
	Spirv& Op(uint32_t op, std::initializer_list<uint32_t> operands)
	{
		code.push_back(static_cast<uint32_t>(operands.size() + 1u) << 16u | op);
		code.insert(code.end(), operands);
		return *this;
	}
	Spirv& Capability(uint32_t c) { return Op(17u, { c }); }
	Spirv& Entry(uint32_t id, const char* name, uint32_t model = 5u)
	{
		std::vector<uint32_t> words(std::strlen(name) / 4u + 1u);
		std::memcpy(words.data(), name, std::strlen(name));
		code.push_back(static_cast<uint32_t>(words.size() + 3u) << 16u | 15u);
		code.push_back(model);
		code.push_back(id);
		code.insert(code.end(), words.begin(), words.end());
		return *this;
	}
	Spirv& Size(uint32_t id, uint32_t x, uint32_t y, uint32_t z) { return Op(16u, { id, 17u, x, y, z }); }
};
// A shader with ray queries, as a compiler writes it
static Spirv Rays(uint32_t x, uint32_t y, uint32_t z) { return Spirv().Capability(1u).Capability(4472u).Entry(4u, "main").Size(4u, x, y, z); }

static const Card kRdna{ kAmd, 32u, 64u, 128u, true, true, true };

// ---- A driver

namespace driver
{
struct Asked
{
	uint32_t width = 0u; // 0: nothing was asked for
	VkPipelineShaderStageCreateFlags flags = 0u;
	const void* rest = nullptr; // what the chain goes on with
};
static std::vector<std::vector<Asked>> calls;
static std::set<uint64_t> alive;
static uint64_t next = 1u;
static int refuseWide = 0; // this many of the pipelines that ask for a width, the first ones, fail
static VkResult with = VK_ERROR_INITIALIZATION_FAILED;

static uint64_t Id(VkPipeline p) { return (uint64_t)p; }

static VkResult VKAPI_CALL Create(VkDevice, VkPipelineCache, uint32_t count, const VkComputePipelineCreateInfo* infos, const VkAllocationCallbacks*, VkPipeline* out)
{
	calls.emplace_back();
	VkResult r = VK_SUCCESS;
	for (uint32_t i = 0u; i < count; ++i)
	{
		Asked a;
		a.flags = infos[i].stage.flags;
		a.rest = infos[i].stage.pNext;
		if (const auto* s = static_cast<const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo*>(infos[i].stage.pNext);
			s && s->sType == VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO)
		{
			a.width = s->requiredSubgroupSize;
			a.rest = s->pNext;
		}
		calls.back().push_back(a);
		if (a.width != 0u && refuseWide > 0)
		{
			--refuseWide;
			out[i] = VK_NULL_HANDLE;
			r = with;
			continue;
		}
		alive.insert(next);
		out[i] = (VkPipeline)next++;
	}
	return r;
}
static void VKAPI_CALL Destroy(VkDevice, VkPipeline p, const VkAllocationCallbacks*) { CHECK(alive.erase(Id(p)) == 1u); }
} // namespace driver

static VkShaderModule Handle(uint64_t n) { return (VkShaderModule)n; }
static VkShaderModuleCreateInfo Info(const Spirv& s) { return { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0u, s.code.size() * 4u, s.code.data() }; }
static VkComputePipelineCreateInfo Pipeline(VkShaderModule module, const char* name = "main", VkPipelineShaderStageCreateFlags flags = 0u, const void* chain = nullptr)
{
	VkComputePipelineCreateInfo p{};
	p.stage.pNext = chain;
	p.stage.flags = flags;
	p.stage.module = module;
	p.stage.pName = name;
	return p;
}

int main(int argc, char** argv)
{
	const auto decide = [](const Spirv& s, const Card& card = kRdna, VkPipelineShaderStageCreateFlags flags = 0u, const void* chain = nullptr, const char* name = "main") {
		return Decide(card, Read(s.code.data(), s.code.size()), Pipeline(Handle(1u), name, flags, chain).stage);
	};
	constexpr VkPipelineShaderStageCreateFlags kFull = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;

	// What a module says
	{
		const Shader s = Read(Rays(8u, 8u, 1u).code.data(), Rays(8u, 8u, 1u).code.size());
		CHECK(s.rays && !s.lanes && s.entries.size() == 1u && s.entries[0].name == "main" && s.entries[0].size[0] == 8u && s.entries[0].size[1] == 8u && s.entries[0].size[2] == 1u);
		const Spirv two = Spirv().Capability(4472u).Entry(4u, "a long name").Entry(5u, "b").Entry(6u, "pixel", 4u).Size(5u, 32u, 2u, 1u).Size(4u, 64u, 1u, 1u);
		const Shader t = Read(two.code.data(), two.code.size());
		CHECK(t.entries.size() == 2u && t.entries[0].name == "a long name" && t.entries[0].size[0] == 64u && t.entries[1].name == "b" && t.entries[1].size[0] == 32u);
		CHECK(!Read(nullptr, 100u).rays && !Read(two.code.data(), 3u).rays);
		std::vector<uint32_t> cut = Rays(8u, 8u, 1u).code;
		cut.pop_back(); // the last instruction is longer than what is there
		CHECK(!Read(cut.data(), cut.size()).rays);
		cut[5] = 0u;
		CHECK(!Read(cut.data(), cut.size()).rays);
	}

	// Full subgroups only where a row of the workgroup is a multiple of 32: not by all of it
	CHECK(decide(Rays(8u, 8u, 1u)).wave32 && !decide(Rays(8u, 8u, 1u)).full);
	CHECK(decide(Rays(8u, 4u, 1u)).wave32 && !decide(Rays(8u, 4u, 1u)).full);
	CHECK(decide(Rays(1u, 32u, 1u)).wave32 && !decide(Rays(1u, 32u, 1u)).full);
	CHECK(decide(Rays(32u, 1u, 1u)).full && decide(Rays(64u, 2u, 1u)).full && !decide(Rays(48u, 2u, 1u)).full);
	Card partly = kRdna;
	partly.full = false;
	CHECK(decide(Rays(32u, 1u, 1u), partly).wave32 && !decide(Rays(32u, 1u, 1u), partly).full);
	// The game asks for them by itself: possible for the first, not for the second
	CHECK(decide(Rays(32u, 1u, 1u), kRdna, kFull).wave32 && !decide(Rays(8u, 8u, 1u), kRdna, kFull).wave32);

	// The card: AMD, and one that knows 32 and more. Vega has 64 alone
	Card vega = kRdna, other = kRdna, unknown = kRdna, off = kRdna, stage = kRdna, small = kRdna, one = kRdna;
	vega.least = 64u;
	other.vendor = 0x10DEu;
	unknown.least = unknown.most = 0u;
	off.sizes = false;
	stage.compute = false;
	one.most = 32u;
	small.mostSubgroups = 1u;
	for (const Card& c : { vega, other, unknown, off, stage, one })
		CHECK(!Can(c) && !decide(Rays(8u, 8u, 1u), c).wave32);
	CHECK(!decide(Rays(8u, 8u, 1u), small).wave32 && decide(Rays(8u, 4u, 1u), small).wave32); // 64 lanes don't fit into one subgroup of 32

	// The shader: ray queries, and nothing in it that can see the width
	CHECK(!decide(Spirv().Capability(1u).Entry(4u, "main").Size(4u, 8u, 8u, 1u)).wave32);
	CHECK(decide(Spirv().Capability(4471u).Entry(4u, "main").Size(4u, 8u, 8u, 1u)).wave32);
	for (uint32_t c : { 61u, 62u, 63u, 64u, 65u, 66u, 67u, 68u, 4423u, 4431u, 5297u, 6026u })
		CHECK(!decide(Spirv().Capability(c).Capability(4472u).Entry(4u, "main").Size(4u, 8u, 8u, 1u)).wave32);
	CHECK(decide(Spirv().Capability(60u).Capability(69u).Capability(4472u).Entry(4u, "main").Size(4u, 8u, 8u, 1u)).wave32);
	CHECK(!decide(Rays(8u, 8u, 1u).Op(16u, { 4u, 35u, 64u })).wave32);        // SubgroupSize
	CHECK(!decide(Rays(8u, 8u, 1u).Op(16u, { 4u, 36u, 2u })).wave32);         // SubgroupsPerWorkgroup
	CHECK(!decide(Rays(8u, 8u, 1u).Op(331u, { 4u, 37u, 9u })).wave32);        // SubgroupsPerWorkgroupId
	CHECK(!decide(Rays(8u, 8u, 1u).Op(331u, { 4u, 38u, 9u, 9u, 9u })).wave32); // LocalSizeId
	CHECK(!decide(Spirv().Capability(4472u).Entry(4u, "main")).wave32);
	// gl_WorkGroupSize: a constant that stands above the size. By specialization constants it isn't known, by plain ones it is
	const auto sized = [&](uint32_t constant, uint32_t composite) {
		return Rays(1u, 1u, 1u).Op(71u, { 20u, 11u, 25u }).Op(constant, { 2u, 10u, 32u }).Op(constant, { 2u, 11u, 2u }).Op(constant, { 2u, 12u, 1u }).Op(composite, { 3u, 20u, 10u, 11u, 12u });
	};
	CHECK(decide(sized(43u, 44u)).full);
	CHECK(!decide(sized(50u, 51u)).wave32 && !decide(sized(50u, 44u)).wave32 && !decide(sized(43u, 51u)).wave32);
	// Another entry point, and one that isn't there
	CHECK(!decide(Rays(8u, 8u, 1u), kRdna, 0u, nullptr, "other").wave32 && !decide(Rays(8u, 8u, 1u), kRdna, 0u, nullptr, nullptr).wave32);

	// The game's request: a width of its own, also deeper in the chain, or one that varies
	VkPipelineShaderStageRequiredSubgroupSizeCreateInfo own{ VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, 64u };
	VkPipelineShaderStageRequiredSubgroupSizeCreateInfo first{ static_cast<VkStructureType>(1234), &own, 0u };
	CHECK(!decide(Rays(8u, 8u, 1u), kRdna, 0u, &own).wave32 && !decide(Rays(8u, 8u, 1u), kRdna, 0u, &first).wave32 && !decide(Rays(8u, 8u, 1u), kRdna, 1u).wave32);
	first.pNext = nullptr;
	CHECK(decide(Rays(8u, 8u, 1u), kRdna, 0u, &first).wave32);

	// The device: what the driver is asked for
	Device device;
	device.Start(kRdna);
	const Spirv rays = Rays(8u, 8u, 1u), rows = Rays(32u, 1u, 1u), plain = Spirv().Capability(1u).Entry(4u, "main").Size(4u, 8u, 8u, 1u);
	device.Made(Handle(1u), Info(rays));
	device.Made(Handle(2u), Info(plain));
	device.Made(Handle(3u), Info(rows));
	VkPipeline out[3]{};
	const auto create = [&](const std::vector<VkComputePipelineCreateInfo>& infos) {
		driver::calls.clear();
		return device.Create(&driver::Create, &driver::Destroy, VkDevice{}, VkPipelineCache{}, static_cast<uint32_t>(infos.size()), infos.data(), nullptr, out);
	};
	const std::vector<VkComputePipelineCreateInfo> three{ Pipeline(Handle(1u), "main", 0u, &first), Pipeline(Handle(2u)), Pipeline(Handle(3u)) };
	CHECK(create(three) == VK_SUCCESS && driver::calls.size() == 1u && device.Changed() == 2u && device.Refused() == 0u);
	{
		const auto& c = driver::calls[0];
		CHECK(c[0].width == 32u && c[0].flags == 0u && c[0].rest == &first && c[1].width == 0u && c[1].flags == 0u && c[2].width == 32u && c[2].flags == kFull);
		CHECK(three[0].stage.pNext == &first && three[2].stage.flags == 0u); // the game's own is as it was
	}
	CHECK(create({ Pipeline(Handle(2u)) }) == VK_SUCCESS && driver::calls.size() == 1u && driver::calls[0][0].width == 0u && device.Changed() == 2u);

	// The driver doesn't take it: the game's own request, and nothing of the first try is left over
	for (const VkResult why : { VK_ERROR_INITIALIZATION_FAILED, VK_INCOMPLETE /* above 0, as VK_PIPELINE_COMPILE_REQUIRED is */ })
	{
		driver::alive.clear();
		driver::with = why;
		driver::refuseWide = 1;
		const uint32_t before = device.Refused();
		CHECK(create(three) == VK_SUCCESS && driver::calls.size() == 2u && device.Refused() == before + 2u && driver::alive.size() == 3u);
		for (const auto& a : driver::calls[1])
			CHECK(a.width == 0u && a.flags == 0u);
		CHECK(driver::calls[1][0].rest == &first);
		for (const VkPipeline p : out)
			CHECK(driver::alive.count(driver::Id(p)) == 1u);
	}

	// A module that is gone, and another one with the same handle. And one that is only in the request
	device.Gone(Handle(1u));
	CHECK(create({ Pipeline(Handle(1u)) }) == VK_SUCCESS && driver::calls[0][0].width == 0u);
	device.Made(Handle(3u), Info(plain));
	CHECK(create({ Pipeline(Handle(3u)) }) == VK_SUCCESS && driver::calls[0][0].width == 0u);
	const VkShaderModuleCreateInfo here = Info(rays);
	CHECK(create({ Pipeline(VkShaderModule{}, "main", 0u, &here) }) == VK_SUCCESS && driver::calls[0][0].width == 32u && driver::calls[0][0].rest == &here);

	Device old;
	old.Start(vega);
	old.Made(Handle(1u), Info(rays));
	driver::calls.clear();
	const auto info = Pipeline(Handle(1u));
	CHECK(old.Create(&driver::Create, &driver::Destroy, VkDevice{}, VkPipelineCache{}, 1u, &info, nullptr, out) == VK_SUCCESS && driver::calls[0][0].width == 0u && old.Changed() == 0u);

	// Modules that a compiler made: the mod's own, all of compute and without a ray query
	int real = 0, known = 0;
	if (argc > 1)
		for (const auto& f : std::filesystem::directory_iterator(argv[1]))
		{
			if (f.path().extension() != ".spv")
				continue;
			std::vector<uint32_t> code(f.file_size() / 4u);
			std::ifstream(f.path(), std::ios::binary).read(reinterpret_cast<char*>(code.data()), static_cast<std::streamsize>(code.size() * 4u));
			const Shader s = Read(code.data(), code.size());
			++real;
			known += !s.rays && s.entries.size() == 1u && s.entries[0].size[0] != 0u && s.entries[0].size[1] != 0u && s.entries[0].size[2] != 0u;
		}
	std::printf("%d of %d real modules are read\n", known, real);
	CHECK(argc < 2 || (real > 20 && known == real));

	std::printf("rt_wave32_test: %d checks, %d failed\n", checks, failed);
	return failed != 0;
}
