#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// XEFG_VK_RT_WAVE32=1, off by default: a Vulkan game's compute shaders that trace rays with ray queries run 32 lanes wide on AMD cards that can
// do 32 and 64, where the driver picks one by itself. Fewer lanes wait for the longest ray then. Nobody has measured yet whether it helps.
//
// Only a shader for which the width can't be seen in the result is changed: none with a subgroup operation, none that asks for a width itself, and
// none whose workgroup isn't known here. If the driver doesn't take the changed request, it gets the game's.
//
// In RTX Remix's games it is another shader, and for another reason: RemixRadeon.h.
//
// The rules are for the unit test tests/vulkan_runtime/rt_wave32_test.cpp as well; what hooks the device is in VulkanHost.cpp.

#include <vulkan/vulkan.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace VulkanHost::RayQueryWave32
{
	inline constexpr uint32_t kLanes = 32u;
	inline constexpr uint32_t kAmd = 0x1002u;

	// ---- What a shader is

	struct EntryPoint
	{
		std::string name;
		uint32_t size[3]{}; // of the workgroup. 0: not known
	};
	struct Shader
	{
		bool rays = false;   // it has ray queries
		bool lanes = false;  // what it does can depend on the subgroup
		bool ballot = false; // it collects a bit of every lane
		std::vector<EntryPoint> entries; // of compute
	};

	// The parts of a SPIR-V module that say so. One that can't be read has no rays
	inline Shader Read(const uint32_t* code, size_t words)
	{
		constexpr uint32_t OpEntryPoint = 15, OpExecutionMode = 16, OpCapability = 17, OpConstant = 43, OpConstantComposite = 44, OpFunction = 54, OpDecorate = 71,
			OpExecutionModeId = 331, OpGroupNonUniformBallot = 339;
		constexpr uint32_t kCompute = 5, kLocalSize = 17, kSubgroupSize = 35, kSubgroupsPerWorkgroup = 36, kSubgroupsPerWorkgroupId = 37, kLocalSizeId = 38, kBuiltIn = 11,
			kWorkgroupSize = 25;
		Shader s;
		if (!code || words < 5u || code[0] != 0x07230203u)
			return s;
		struct Entry
		{
			uint32_t id = 0u;
			EntryPoint point;
		};
		std::vector<Entry> entries;
		std::map<uint32_t, uint32_t> constants;
		std::map<uint32_t, std::vector<uint32_t>> composites;
		uint32_t sizeId = 0u; // of the constant that stands above every LocalSize
		size_t functions = words;
		const auto sizeOf = [&](uint32_t id, uint32_t x, uint32_t y, uint32_t z) {
			for (Entry& e : entries)
				if (e.id == id)
					e.point.size[0] = x, e.point.size[1] = y, e.point.size[2] = z;
		};
		for (size_t i = 5u; i < words;)
		{
			const uint32_t op = code[i] & 0xFFFFu, count = code[i] >> 16u;
			if (count == 0u || i + count > words)
				return {};
			const uint32_t* const w = code + i;
			if (op == OpFunction) // everything that counts comes before the first one, but for the ballots
			{
				functions = i;
				break;
			}
			i += count;
			switch (op)
			{
			case OpCapability:
				if (count >= 2u)
				{
					const uint32_t c = w[1];
					s.rays |= c == 4471u || c == 4472u; // RayQueryProvisionalKHR, RayQueryKHR
					// GroupNonUniform and its kinds, SubgroupBallotKHR, SubgroupVoteKHR, SubgroupDispatch, GroupNonUniformPartitionedNV, the Intel ones, GroupNonUniformRotateKHR
					s.lanes |= (c >= 61u && c <= 68u) || c == 58u || c == 4423u || c == 4431u || c == 5297u || (c >= 5568u && c <= 5570u) || c == 5579u || c == 6026u;
				}
				break;
			case OpEntryPoint:
				if (count >= 4u && w[1] == kCompute)
				{
					const char* const name = reinterpret_cast<const char*>(w + 3);
					const size_t most = (count - 3u) * 4u;
					const void* const end = std::memchr(name, 0, most);
					if (!end)
						return {};
					entries.push_back({ w[2], { std::string(name, static_cast<const char*>(end)), {} } });
				}
				break;
			case OpExecutionMode:
				if (count >= 6u && w[2] == kLocalSize)
					sizeOf(w[1], w[3], w[4], w[5]);
				else if (count >= 3u)
					s.lanes |= w[2] == kSubgroupSize || w[2] == kSubgroupsPerWorkgroup;
				break;
			case OpExecutionModeId: // the size by a constant that the game can set for the pipeline
				if (count >= 3u && w[2] == kLocalSizeId)
					sizeOf(w[1], 0u, 0u, 0u);
				else if (count >= 3u)
					s.lanes |= w[2] == kSubgroupsPerWorkgroupId;
				break;
			case OpDecorate:
				if (count >= 4u && w[2] == kBuiltIn && w[3] == kWorkgroupSize)
					sizeId = w[1];
				break;
			case OpConstant:
				if (count == 4u)
					constants[w[2]] = w[3];
				break;
			case OpConstantComposite:
				if (count == 6u)
					composites[w[2]] = { w[3], w[4], w[5] };
				break;
			default:
				break;
			}
		}
		if (sizeId != 0u) // known only if it is made of plain constants, not of specialization constants
		{
			uint32_t size[3]{};
			if (const auto it = composites.find(sizeId); it != composites.end())
				for (size_t k = 0u; k < 3u; ++k)
					if (const auto c = constants.find(it->second[k]); c != constants.end())
						size[k] = c->second;
			for (Entry& e : entries)
				std::memcpy(e.point.size, size, sizeof(size));
		}
		for (size_t i = functions; s.lanes && !s.ballot && i < words; i += code[i] >> 16u)
		{
			if ((code[i] >> 16u) == 0u)
				return {};
			s.ballot = (code[i] & 0xFFFFu) == OpGroupNonUniformBallot;
		}
		for (Entry& e : entries)
			s.entries.push_back(std::move(e.point));
		return s;
	}

	// The shader that RTX Remix wrote for 32 lanes and for no other number: it lists the pixels of a tile of 32 x 32 that need rays
	// (compact_active_pixels.comp.slang), by the ballot of a row
	inline bool OfRemix(const Shader& s, const EntryPoint& e) noexcept
	{
		return s.ballot && e.size[0] == 32u && e.size[1] == 32u && e.size[2] == 1u;
	}

	// ---- What a card is

	struct Card
	{
		uint32_t vendor = 0u;
		uint32_t least = 0u, most = 0u; // minSubgroupSize and maxSubgroupSize
		uint32_t mostSubgroups = 0u;    // maxComputeWorkgroupSubgroups
		bool compute = false;           // a compute shader's width can be asked for
		bool sizes = false, full = false; // subgroupSizeControl and computeFullSubgroups are on for this device
	};
	inline bool Can(const Card& c) noexcept
	{
		return c.vendor == kAmd && c.sizes && c.compute && c.least <= kLanes && c.least != 0u && c.most > kLanes;
	}

	// ---- What is asked of the driver

	struct Change
	{
		bool wave32 = false;
		bool full = false;         // with REQUIRE_FULL_SUBGROUPS
		const char* why = nullptr; // not
	};
	// remix: the device is of a game with RTX Remix, which was told that the card has 32 lanes. Its one shader that needs them gets them, and no other
	inline Change Decide(const Card& card, const Shader& shader, const VkPipelineShaderStageCreateInfo& stage, bool remix = false)
	{
		constexpr VkPipelineShaderStageCreateFlags kVarying = 1u, kFull = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
		if (!Can(card))
			return { false, false, "the card" };
		if (!remix && !shader.rays)
			return { false, false, "no ray queries" };
		if (!remix && shader.lanes)
			return { false, false, "subgroup operations" };
		if ((stage.flags & kVarying) != 0u)
			return { false, false, "the game lets the width vary" };
		struct Node
		{
			VkStructureType sType;
			const Node* pNext;
		};
		for (const Node* n = static_cast<const Node*>(stage.pNext); n; n = n->pNext)
			if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO)
				return { false, false, "the game asks for a width" };
		const EntryPoint* entry = nullptr;
		for (const EntryPoint& e : shader.entries)
			if (stage.pName && e.name == stage.pName)
				entry = &e;
		if (!entry || entry->size[0] == 0u || entry->size[1] == 0u || entry->size[2] == 0u)
			return { false, false, "the workgroup's size isn't known" };
		if (remix && !OfRemix(shader, *entry))
			return { false, false, "not the one that is written for 32 lanes" };
		if (static_cast<uint64_t>(entry->size[0]) * entry->size[1] * entry->size[2] > static_cast<uint64_t>(kLanes) * card.mostSubgroups)
			return { false, false, "a workgroup too large" };
		// Full subgroups are only allowed where a row of the workgroup is a multiple of the width (VUID-VkPipelineShaderStageCreateInfo-pNext-02757)
		const bool rows = entry->size[0] % kLanes == 0u;
		if ((stage.flags & kFull) != 0u && !rows)
			return { false, false, "the game asks for full subgroups" };
		return { true, card.full && rows, nullptr };
	}

	// ---- A device

	class Device
	{
	public:
		void Start(const Card& c, bool ofRemix = false) noexcept { card = c, remix = ofRemix; }
		const Card& Of() const noexcept { return card; }
		bool OfRemix() const noexcept { return remix; }

		void Made(VkShaderModule module, const VkShaderModuleCreateInfo& info)
		{
			Shader s = Read(info.pCode, info.codeSize / 4u);
			std::scoped_lock lock(mutex);
			if (remix ? s.ballot : s.rays)
				shaders[module] = std::move(s);
			else
				shaders.erase(module); // of one that is gone, which had this handle
		}
		void Gone(VkShaderModule module)
		{
			std::scoped_lock lock(mutex);
			shaders.erase(module);
		}

		// In the place of next, with the same result where nothing is changed
		VkResult Create(PFN_vkCreateComputePipelines next, PFN_vkDestroyPipeline destroy, VkDevice device, VkPipelineCache cache, uint32_t count,
			const VkComputePipelineCreateInfo* infos, const VkAllocationCallbacks* allocator, VkPipeline* pipelines)
		{
			std::vector<VkComputePipelineCreateInfo> changed;
			std::vector<VkPipelineShaderStageRequiredSubgroupSizeCreateInfo> sizes;
			uint32_t n = 0u;
			if (infos && pipelines && destroy && Can(card))
				for (uint32_t i = 0u; i < count; ++i)
				{
					const VkPipelineShaderStageCreateInfo& stage = infos[i].stage;
					Change c;
					if (stage.module != VK_NULL_HANDLE)
					{
						std::scoped_lock lock(mutex);
						const auto it = shaders.find(stage.module);
						if (it == shaders.end())
							continue;
						c = Decide(card, it->second, stage, remix);
					}
					else if (const auto* own = Inline(stage.pNext))
						c = Decide(card, Read(own->pCode, own->codeSize / 4u), stage, remix);
					if (!c.wave32)
						continue;
					if (changed.empty())
					{
						changed.assign(infos, infos + count);
						sizes.resize(count);
					}
					sizes[i] = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, const_cast<void*>(stage.pNext), kLanes };
					changed[i].stage.pNext = &sizes[i];
					if (c.full)
						changed[i].stage.flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
					++n;
				}
			if (n == 0u)
				return next(device, cache, count, infos, allocator, pipelines);
			for (uint32_t i = 0u; i < count; ++i)
				pipelines[i] = VK_NULL_HANDLE;
			const VkResult result = next(device, cache, count, changed.data(), allocator, pipelines);
			if (result == VK_SUCCESS)
			{
				wide.fetch_add(n, std::memory_order_relaxed);
				return VK_SUCCESS;
			}
			if (remix) // with 64 lanes it would lose half of the pixels: a game that goes on without it is better
			{
				refused.fetch_add(n, std::memory_order_relaxed);
				return result;
			}
			// Also where the driver only would have to compile it: the game asks not to wait for that, and its own request may be in the cache
			for (uint32_t i = 0u; i < count; ++i)
			{
				if (pipelines[i] != VK_NULL_HANDLE)
					destroy(device, pipelines[i], allocator);
				pipelines[i] = VK_NULL_HANDLE;
			}
			refused.fetch_add(n, std::memory_order_relaxed);
			return next(device, cache, count, infos, allocator, pipelines);
		}

		uint32_t Changed() const noexcept { return wide.load(std::memory_order_relaxed); }
		uint32_t Refused() const noexcept { return refused.load(std::memory_order_relaxed); }

	private:
		static const VkShaderModuleCreateInfo* Inline(const void* chain) noexcept
		{
			for (auto* n = static_cast<const VkShaderModuleCreateInfo*>(chain); n; n = static_cast<const VkShaderModuleCreateInfo*>(n->pNext))
				if (n->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO)
					return n;
			return nullptr;
		}

		Card card;
		bool remix = false;
		std::mutex mutex;
		std::map<VkShaderModule, Shader> shaders; // those with ray queries, or with ballots in Remix's games
		std::atomic<uint32_t> wide{ 0u }, refused{ 0u };
	};
} // namespace VulkanHost::RayQueryWave32
