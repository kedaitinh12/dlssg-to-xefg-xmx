#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Games with RTX Remix (Portal with RTX and others) on Radeon. Part of XEFG_VK_RT_WAVE32=1, off by default.
//
// 1. Remix traces rays only for a part of the pixels (sparse rendering) where the card says that it has 32 lanes. AMD's driver says 64, although RX 5000
//    and newer can do 32 as well, so Remix traces them all. Here Remix is told 32, and its one shader that is written for them is asked for with 32
//    (RayQueryWave32.h, OfRemix). The others keep the driver's choice.
// 2. Remix draws the smaller sizes of its textures without having said so when it makes them (VUID-VkFramebufferCreateInfo-pAttachments-00877). AMD's
//    driver leaves them black, and what is far away with them. Here the missing usage is added.
//
// Both findings are from a Vulkan layer that is used with its author's permission; NOTICE.md. Measured there on an RX 9070 XT, never with this mod.
//
// The rules are for the unit test tests/vulkan_runtime/rt_wave32_test.cpp as well; what hooks the game is in VulkanHost.cpp.

#include "RayQueryWave32.h"
#include "VulkanFeatureChain.h"

namespace VulkanHost::RemixRadeon
{
	// Remix's renderer calls itself DXVK_NvRemix
	inline bool IsRemix(const VkInstanceCreateInfo* info) noexcept
	{
		const char* s = info && info->pApplicationInfo ? info->pApplicationInfo->pEngineName : nullptr;
		constexpr char name[] = "remix";
		for (; s && *s; ++s)
		{
			size_t k = 0u;
			while (k < 5u && (s[k] | 0x20) == name[k])
				++k;
			if (k == 5u)
				return true;
		}
		return false;
	}

	// ---- The card

	struct Adapter
	{
		RayQueryWave32::Card card; // what a device can have, not what one has
		uint32_t lanes = 0u;       // that the driver says
		uint32_t version = 0u;
		bool extension = false;    // VK_EXT_subgroup_size_control
	};
	inline Adapter Ask(PFN_vkGetPhysicalDeviceProperties2 properties, PFN_vkGetPhysicalDeviceFeatures2 features, PFN_vkEnumerateDeviceExtensionProperties extensions,
		VkPhysicalDevice physical)
	{
		Adapter a;
		uint32_t count = 0u;
		if (!properties || !features || !extensions || extensions(physical, nullptr, &count, nullptr) != VK_SUCCESS)
			return a;
		std::vector<VkExtensionProperties> all(count);
		if (extensions(physical, nullptr, &count, all.data()) != VK_SUCCESS)
			return a;
		all.resize(count);
		for (const VkExtensionProperties& e : all)
			a.extension |= std::strcmp(e.extensionName, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME) == 0;
		VkPhysicalDeviceSubgroupSizeControlProperties sizes{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES };
		VkPhysicalDeviceSubgroupProperties lanes{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES, &sizes };
		VkPhysicalDeviceProperties2 p{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &lanes };
		properties(physical, &p);
		VkPhysicalDeviceSubgroupSizeControlFeatures can{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES };
		VkPhysicalDeviceFeatures2 f{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &can };
		features(physical, &f);
		a.lanes = lanes.subgroupSize;
		a.version = p.properties.apiVersion;
		// 64 lanes are AMD's alone. The vendor's number isn't asked for: OptiScaler can say NVIDIA in its place, and Remix's games are where that is used
		a.card.vendor = a.lanes == 64u ? RayQueryWave32::kAmd : p.properties.vendorID;
		a.card.least = sizes.minSubgroupSize;
		a.card.most = sizes.maxSubgroupSize;
		a.card.mostSubgroups = sizes.maxComputeWorkgroupSubgroups;
		a.card.compute = (sizes.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u;
		a.card.sizes = can.subgroupSizeControl == VK_TRUE;
		a.card.full = can.computeFullSubgroups == VK_TRUE;
		return a;
	}
	// Remix can be told 32: what it does with that can be kept
	inline bool Can(const Adapter& a) noexcept
	{
		return a.lanes == 64u && RayQueryWave32::Can(a.card) && a.card.full && a.card.mostSubgroups >= RayQueryWave32::kLanes &&
			(a.extension || a.version >= VK_API_VERSION_1_3);
	}
	// In what the driver has answered. False: it wasn't asked how many lanes there are
	inline bool Say32(void* chain) noexcept
	{
		bool said = false;
		for (auto* n = static_cast<VkBaseOutStructure*>(chain); n; n = n->pNext)
			if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES)
				reinterpret_cast<VkPhysicalDeviceSubgroupProperties*>(n)->subgroupSize = RayQueryWave32::kLanes, said = true;
			else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES)
				reinterpret_cast<VkPhysicalDeviceVulkan11Properties*>(n)->subgroupSize = RayQueryWave32::kLanes, said = true;
		return said;
	}

	// ---- The device: with what a shader's width can be asked for

	class Request
	{
	public:
		// False: it can't be added, Info is the game's
		bool Make(const VkDeviceCreateInfo& game, const Adapter& a)
		{
			info = game;
			const auto off = [](const VkBaseInStructure* n) {
				if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES)
				{
					const auto* const f = reinterpret_cast<const VkPhysicalDeviceVulkan13Features*>(n);
					return f->subgroupSizeControl != VK_TRUE || f->computeFullSubgroups != VK_TRUE;
				}
				const auto* const f = reinterpret_cast<const VkPhysicalDeviceSubgroupSizeControlFeatures*>(n);
				return f->subgroupSizeControl != VK_TRUE || f->computeFullSubgroups != VK_TRUE;
			};
			if (const VkBaseInStructure* const there = Find(game.pNext); !there)
			{
				added = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES, const_cast<void*>(game.pNext), VK_TRUE, VK_TRUE };
				info.pNext = &added;
			}
			else if (off(there)) // the game's own aren't written to
			{
				if (!chain.Copy(game.pNext, false, true))
					return false;
				info.pNext = chain.Head();
				auto* const n = const_cast<VkBaseInStructure*>(Find(info.pNext));
				if (auto* const f = reinterpret_cast<VkPhysicalDeviceVulkan13Features*>(n); n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES)
					f->subgroupSizeControl = f->computeFullSubgroups = VK_TRUE;
				else
				{
					auto* const own = reinterpret_cast<VkPhysicalDeviceSubgroupSizeControlFeatures*>(n);
					own->subgroupSizeControl = own->computeFullSubgroups = VK_TRUE;
				}
			}
			names.assign(game.ppEnabledExtensionNames, game.ppEnabledExtensionNames + game.enabledExtensionCount);
			bool there = !a.extension;
			for (const char* const n : names)
				there |= n && std::strcmp(n, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME) == 0;
			if (!there)
				names.push_back(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
			info.enabledExtensionCount = static_cast<uint32_t>(names.size());
			info.ppEnabledExtensionNames = names.data();
			return true;
		}
		const VkDeviceCreateInfo& Info() const noexcept { return info; }

		Request() = default;
		Request(const Request&) = delete;
		Request& operator=(const Request&) = delete;

	private:
		// The one of the two structures that says it. Only one of them can be there
		static const VkBaseInStructure* Find(const void* first) noexcept
		{
			for (auto* n = static_cast<const VkBaseInStructure*>(first); n; n = n->pNext)
				if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES || n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES)
					return n;
			return nullptr;
		}

		VkDeviceCreateInfo info{};
		VulkanHost::FeatureChain chain;
		VkPhysicalDeviceSubgroupSizeControlFeatures added{};
		std::vector<const char*> names;
	};

	// ---- The textures

	// One that is made to be read, with smaller sizes, and that the driver can also draw to: only its usage was left out
	inline bool LacksColor(const VkImageCreateInfo& i, PFN_vkGetPhysicalDeviceFormatProperties formats, PFN_vkGetPhysicalDeviceImageFormatProperties2 images,
		VkPhysicalDevice physical)
	{
		constexpr VkImageUsageFlags needs = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
		constexpr VkImageUsageFlags none = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT;
		constexpr VkImageCreateFlags special = VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT | VK_IMAGE_CREATE_SPARSE_ALIASED_BIT |
			VK_IMAGE_CREATE_ALIAS_BIT | VK_IMAGE_CREATE_DISJOINT_BIT | VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT;
		if (!formats || !images || i.imageType != VK_IMAGE_TYPE_2D || i.tiling != VK_IMAGE_TILING_OPTIMAL || i.samples != VK_SAMPLE_COUNT_1_BIT || i.mipLevels < 2u ||
			(i.usage & needs) != needs || (i.usage & none) != 0u || (i.flags & special) != 0u)
			return false;
		// Of what can follow, only the list of the views' formats is known not to matter
		const auto* const list = static_cast<const VkImageFormatListCreateInfo*>(i.pNext);
		if (list && (list->sType != VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO || list->pNext || (list->viewFormatCount != 0u && !list->pViewFormats)))
			return false;
		if ((i.flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) != 0u && (!list || list->viewFormatCount == 0u))
			return false;
		const auto drawn = [&](VkFormat format) {
			VkFormatProperties p{};
			formats(physical, format, &p);
			return (p.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) != 0u;
		};
		if (!drawn(i.format))
			return false;
		for (uint32_t k = 0u; list && k < list->viewFormatCount; ++k)
			if (!drawn(list->pViewFormats[k]))
				return false;
		const VkPhysicalDeviceImageFormatInfo2 ask{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2, i.pNext, i.format, i.imageType, i.tiling,
			i.usage | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, i.flags };
		VkImageFormatProperties2 can{ VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2 };
		if (images(physical, &ask, &can) != VK_SUCCESS)
			return false;
		const VkImageFormatProperties& most = can.imageFormatProperties;
		return i.extent.width <= most.maxExtent.width && i.extent.height <= most.maxExtent.height && i.extent.depth <= most.maxExtent.depth &&
			i.mipLevels <= most.maxMipLevels && i.arrayLayers <= most.maxArrayLayers && (most.sampleCounts & VK_SAMPLE_COUNT_1_BIT) != 0u;
	}
} // namespace VulkanHost::RemixRadeon
