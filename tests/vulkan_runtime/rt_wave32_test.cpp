// SPDX-License-Identifier: GPL-3.0-or-later
//
// src/vulkan/RayQueryWave32.h and RemixRadeon.h with SPIR-V modules put together here and a driver that only writes down what it is asked for.

#include "vulkan/RemixRadeon.h"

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

// ---- RTX Remix on Radeon

// As the compiler writes Remix's shader: ballots in a function, 32 x 32
static Spirv Sparse(uint32_t x = 32u, uint32_t y = 32u, uint32_t z = 1u, bool ballot = true, const char* name = "main")
{
	Spirv s = Spirv().Capability(1u).Capability(61u).Capability(64u).Entry(4u, name).Size(4u, x, y, z);
	s.Op(54u, { 1u, 4u, 0u, 2u }).Op(248u, { 5u });
	if (ballot)
		s.Op(339u, { 6u, 7u, 8u, 9u });
	return s.Op(253u, {}).Op(56u, {});
}

namespace gpu
{
static uint32_t lanes = 64u, least = 32u, most = 64u, vendor = kAmd, version = VK_API_VERSION_1_3;
static VkBool32 sizes = VK_TRUE, full = VK_TRUE;
static bool extension = true;
static std::set<VkFormat> notDrawn;
static VkImageUsageFlags asked = 0u;
static const void* askedList = nullptr;
static VkResult image = VK_SUCCESS;
static uint32_t mips = 15u;

static void VKAPI_CALL Properties(VkPhysicalDevice, VkPhysicalDeviceProperties2* p)
{
	p->properties.vendorID = vendor;
	p->properties.apiVersion = version;
	for (auto* n = static_cast<VkBaseOutStructure*>(p->pNext); n; n = n->pNext)
		if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES)
			reinterpret_cast<VkPhysicalDeviceSubgroupProperties*>(n)->subgroupSize = lanes;
		else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES)
			reinterpret_cast<VkPhysicalDeviceVulkan11Properties*>(n)->subgroupSize = lanes;
		else if (auto* s = reinterpret_cast<VkPhysicalDeviceSubgroupSizeControlProperties*>(n); n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES)
			s->minSubgroupSize = least, s->maxSubgroupSize = most, s->maxComputeWorkgroupSubgroups = 128u, s->requiredSubgroupSizeStages = VK_SHADER_STAGE_COMPUTE_BIT;
}
static void VKAPI_CALL Features(VkPhysicalDevice, VkPhysicalDeviceFeatures2* f)
{
	auto* const s = static_cast<VkPhysicalDeviceSubgroupSizeControlFeatures*>(f->pNext);
	s->subgroupSizeControl = sizes, s->computeFullSubgroups = full;
}
static VkResult VKAPI_CALL Extensions(VkPhysicalDevice, const char*, uint32_t* count, VkExtensionProperties* out)
{
	const char* const names[] = { "VK_KHR_ray_query", VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME };
	*count = extension ? 2u : 1u;
	for (uint32_t i = 0u; out && i < *count; ++i)
		std::strcpy(out[i].extensionName, names[i]);
	return VK_SUCCESS;
}
static void VKAPI_CALL Formats(VkPhysicalDevice, VkFormat format, VkFormatProperties* p)
{
	*p = {};
	p->optimalTilingFeatures = notDrawn.count(format) ? 0u : VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
}
static VkResult VKAPI_CALL Images(VkPhysicalDevice, const VkPhysicalDeviceImageFormatInfo2* i, VkImageFormatProperties2* p)
{
	asked = i->usage;
	askedList = i->pNext;
	p->imageFormatProperties = { { 16384u, 16384u, 1u }, mips, 2048u, VK_SAMPLE_COUNT_1_BIT, 1u << 30u };
	return image;
}
} // namespace gpu

static void Remix()
{
	namespace R = VulkanHost::RemixRadeon;
	const auto decide = [](const Spirv& s, VkPipelineShaderStageCreateFlags flags = 0u, const void* chain = nullptr, const char* name = "main", const Card& card = kRdna) {
		return Decide(card, Read(s.code.data(), s.code.size()), Pipeline(Handle(1u), name, flags, chain).stage, true);
	};

	// The shader: by its size and its ballots, whatever its name
	CHECK(Read(Sparse().code.data(), Sparse().code.size()).ballot && !Read(Sparse(32u, 32u, 1u, false).code.data(), Sparse(32u, 32u, 1u, false).code.size()).ballot);
	CHECK(decide(Sparse()).wave32 && decide(Sparse()).full);
	CHECK(decide(Sparse(32u, 32u, 1u, true, "compact_active_pixels"), 0u, nullptr, "compact_active_pixels").wave32);
	CHECK(!decide(Sparse(32u, 32u, 1u, false)).wave32 && !decide(Sparse(16u, 8u, 1u)).wave32 && !decide(Sparse(32u, 32u, 2u)).wave32 && !decide(Sparse(64u, 16u, 1u)).wave32);
	CHECK(!decide(Rays(32u, 32u, 1u)).wave32); // the game's other shaders keep the driver's choice, ray queries too
	CHECK(!Decide(kRdna, Read(Sparse().code.data(), Sparse().code.size()), Pipeline(Handle(1u)).stage).wave32); // and in other games this one does
	const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo own{ VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, 64u };
	CHECK(!decide(Sparse(), 1u).wave32 && !decide(Sparse(), 0u, &own).wave32 && !decide(Sparse(), 0u, nullptr, "other").wave32);
	std::vector<uint32_t> cut = Sparse().code;
	cut[cut.size() - 7u] = 339u; // an instruction without a length
	CHECK(!Read(cut.data(), cut.size()).ballot && Read(cut.data(), cut.size()).entries.empty());

	// Its pipeline among others. One that the driver refuses isn't made with 64 lanes
	{
		Device device;
		device.Start(kRdna, true);
		CHECK(device.OfRemix());
		const Spirv sparse = Sparse(), rays = Rays(8u, 8u, 1u), ballots = Sparse(8u, 8u, 1u);
		device.Made(Handle(1u), Info(sparse));
		device.Made(Handle(2u), Info(rays));
		device.Made(Handle(3u), Info(ballots));
		const VkComputePipelineCreateInfo infos[]{ Pipeline(Handle(2u)), Pipeline(Handle(1u)), Pipeline(Handle(3u)) };
		VkPipeline out[3]{};
		driver::calls.clear();
		CHECK(device.Create(&driver::Create, &driver::Destroy, VkDevice{}, VkPipelineCache{}, 3u, infos, nullptr, out) == VK_SUCCESS);
		CHECK(driver::calls.size() == 1u && driver::calls[0][0].width == 0u && driver::calls[0][1].width == 32u && driver::calls[0][2].width == 0u && device.Changed() == 1u);
		CHECK(driver::calls[0][1].flags == VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT);
		driver::calls.clear();
		driver::refuseWide = 1;
		CHECK(device.Create(&driver::Create, &driver::Destroy, VkDevice{}, VkPipelineCache{}, 1u, infos + 1, nullptr, out) == driver::with);
		CHECK(driver::calls.size() == 1u && out[0] == VK_NULL_HANDLE && device.Refused() == 1u);
		driver::refuseWide = 0;
	}

	// The game
	VkApplicationInfo app{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
	VkInstanceCreateInfo instance{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
	CHECK(!R::IsRemix(nullptr) && !R::IsRemix(&instance));
	instance.pApplicationInfo = &app;
	CHECK(!R::IsRemix(&instance));
	for (const auto& [name, is] : { std::pair{ "DXVK_NvRemix", true }, { "dxvk-remix", true }, { "DXVK", false }, { "vkd3d", false }, { "remi", false }, { "", false } })
	{
		app.pEngineName = name;
		CHECK(R::IsRemix(&instance) == is);
	}

	// The card. The vendor may be another one's, from a mod that says NVIDIA
	const auto ask = [] { return R::Ask(&gpu::Properties, &gpu::Features, &gpu::Extensions, VkPhysicalDevice{}); };
	CHECK(R::Can(ask()) && ask().lanes == 64u && ask().card.mostSubgroups == 128u);
	gpu::vendor = 0x10DEu;
	CHECK(R::Can(ask()));
	gpu::lanes = gpu::least = gpu::most = 32u; // a real one of NVIDIA's
	CHECK(!R::Can(ask()));
	gpu::lanes = 64u, gpu::least = gpu::most = 64u, gpu::vendor = kAmd; // Vega
	CHECK(!R::Can(ask()));
	gpu::least = 32u, gpu::full = VK_FALSE;
	CHECK(!R::Can(ask()));
	gpu::full = VK_TRUE, gpu::extension = false;
	CHECK(R::Can(ask()));
	gpu::version = VK_API_VERSION_1_2;
	CHECK(!R::Can(ask()));
	gpu::version = VK_API_VERSION_1_3, gpu::extension = true;
	CHECK(!R::Can(R::Ask(nullptr, &gpu::Features, &gpu::Extensions, VkPhysicalDevice{})));

	// What the game is told: in both structures, and nothing else of them
	VkPhysicalDeviceVulkan11Properties eleven{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES };
	VkPhysicalDeviceSubgroupProperties lanes{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES, &eleven, 64u, 1u, 2u, VK_TRUE };
	eleven.subgroupSize = 64u, eleven.maxMultiviewViewCount = 7u;
	CHECK(R::Say32(&lanes) && lanes.subgroupSize == 32u && eleven.subgroupSize == 32u && lanes.supportedStages == 1u && lanes.supportedOperations == 2u && eleven.maxMultiviewViewCount == 7u);
	VkPhysicalDeviceSubgroupSizeControlProperties other{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES, nullptr, 32u, 64u, 128u, 0u };
	CHECK(!R::Say32(&other) && !R::Say32(nullptr) && other.maxSubgroupSize == 64u);

	// The device: both features and the extension, and the game's own structures as they were
	const R::Adapter card = ask();
	struct Unknown
	{
		VkStructureType sType;
		const void* pNext;
	};
	const char* const names[] = { "VK_KHR_ray_query" };
	Unknown theirs{ static_cast<VkStructureType>(1000999999), nullptr };
	VkDeviceCreateInfo game{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &theirs };
	game.enabledExtensionCount = 1u, game.ppEnabledExtensionNames = names;
	{
		R::Request r;
		CHECK(r.Make(game, card) && r.Info().enabledExtensionCount == 2u && r.Info().ppEnabledExtensionNames[0] == names[0]);
		CHECK(std::strcmp(r.Info().ppEnabledExtensionNames[1], VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME) == 0 && game.enabledExtensionCount == 1u);
		const auto* const f = static_cast<const VkPhysicalDeviceSubgroupSizeControlFeatures*>(r.Info().pNext);
		CHECK(f->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES && f->subgroupSizeControl && f->computeFullSubgroups && f->pNext == &theirs);
	}
	{
		VkPhysicalDeviceSubgroupSizeControlFeatures half{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES, &theirs, VK_TRUE, VK_FALSE };
		game.pNext = &half;
		R::Request r;
		CHECK(r.Make(game, card) && r.Info().pNext != &half && !half.computeFullSubgroups);
		const auto* const f = static_cast<const VkPhysicalDeviceSubgroupSizeControlFeatures*>(r.Info().pNext);
		CHECK(f->subgroupSizeControl && f->computeFullSubgroups && f->pNext == &theirs);
		half.computeFullSubgroups = VK_TRUE;
		R::Request again;
		CHECK(again.Make(game, card) && again.Info().pNext == &half);
		VkPhysicalDeviceVulkan13Features all{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
		all.pNext = &theirs, all.robustImageAccess = VK_TRUE;
		game.pNext = &all;
		R::Request third;
		CHECK(third.Make(game, card) && !all.subgroupSizeControl);
		const auto* const g = static_cast<const VkPhysicalDeviceVulkan13Features*>(third.Info().pNext);
		CHECK(g != &all && g->subgroupSizeControl && g->computeFullSubgroups && g->robustImageAccess && g->pNext == &theirs);
		theirs.pNext = &all; // behind something that can't be copied
		game.pNext = &theirs;
		all.pNext = nullptr;
		R::Request not_;
		CHECK(!not_.Make(game, card));
		theirs.pNext = nullptr;
	}
	{
		const char* const has[] = { VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME };
		game.pNext = nullptr, game.ppEnabledExtensionNames = has;
		R::Request r, newer, none;
		CHECK(r.Make(game, card) && r.Info().enabledExtensionCount == 1u);
		R::Adapter without = card;
		without.extension = false;
		game.enabledExtensionCount = 0u, game.ppEnabledExtensionNames = nullptr;
		CHECK(newer.Make(game, without) && newer.Info().enabledExtensionCount == 0u);
		CHECK(none.Make(game, card) && none.Info().enabledExtensionCount == 1u);
	}

	// The textures
	VkImageCreateInfo image{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
	image.imageType = VK_IMAGE_TYPE_2D, image.format = VK_FORMAT_R8G8B8A8_UNORM, image.extent = { 4096u, 4096u, 1u }, image.mipLevels = 13u, image.arrayLayers = 1u;
	image.samples = VK_SAMPLE_COUNT_1_BIT, image.tiling = VK_IMAGE_TILING_OPTIMAL;
	image.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
	const auto lacks = [](const VkImageCreateInfo& i) { return R::LacksColor(i, &gpu::Formats, &gpu::Images, VkPhysicalDevice{}); };
	CHECK(lacks(image) && gpu::asked == (image.usage | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT));
	const auto with = [&](auto change) {
		VkImageCreateInfo i = image;
		change(i);
		return lacks(i);
	};
	CHECK(!with([](VkImageCreateInfo& i) { i.mipLevels = 1u; }) && !with([](VkImageCreateInfo& i) { i.imageType = VK_IMAGE_TYPE_3D; }));
	CHECK(!with([](VkImageCreateInfo& i) { i.tiling = VK_IMAGE_TILING_LINEAR; }) && !with([](VkImageCreateInfo& i) { i.usage &= ~VK_IMAGE_USAGE_SAMPLED_BIT; }));
	CHECK(!with([](VkImageCreateInfo& i) { i.usage &= ~VK_IMAGE_USAGE_TRANSFER_DST_BIT; }) && !with([](VkImageCreateInfo& i) { i.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT; }));
	CHECK(!with([](VkImageCreateInfo& i) { i.usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT; }) && !with([](VkImageCreateInfo& i) { i.flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT; }));
	CHECK(!with([](VkImageCreateInfo& i) { i.flags = VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT; }) && !with([](VkImageCreateInfo& i) { i.extent.width = 32768u; }));
	CHECK(!with([&](VkImageCreateInfo& i) { i.pNext = &theirs; }) && !with([](VkImageCreateInfo& i) { i.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT; }));
	const VkFormat views[] = { VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R16G16B16A16_SFLOAT };
	const VkImageFormatListCreateInfo list{ VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO, nullptr, 2u, views };
	const auto listed = [&](VkImageCreateInfo& i) { i.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT, i.pNext = &list; };
	CHECK(with(listed) && gpu::askedList == &list);
	gpu::notDrawn = { VK_FORMAT_R16G16B16A16_SFLOAT };
	CHECK(!with(listed) && lacks(image));
	gpu::notDrawn = { VK_FORMAT_R8G8B8A8_UNORM }; // as with the compressed ones
	CHECK(!lacks(image));
	gpu::notDrawn.clear();
	gpu::mips = 12u;
	CHECK(!lacks(image));
	gpu::mips = 15u, gpu::image = VK_ERROR_FORMAT_NOT_SUPPORTED;
	CHECK(!lacks(image));
	gpu::image = VK_SUCCESS;
	CHECK(!R::LacksColor(image, nullptr, &gpu::Images, VkPhysicalDevice{}) && !R::LacksColor(image, &gpu::Formats, nullptr, VkPhysicalDevice{}));
}

int main(int argc, char** argv)
{
	Remix();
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
