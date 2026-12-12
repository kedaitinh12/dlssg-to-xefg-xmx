// SPDX-License-Identifier: GPL-3.0-or-later
//
// vkd3d-proton D3D12-to-Vulkan interop layer (v17r68a).
// Adapted from upstream dlssg-to-xefg src/Exports.cpp:109-243, 386-397 (GPL-3.0-or-later; see NOTICE.md).

#include "Vkd3dInterop.h"

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
#include "../Log.h"
#include "xvk.h"

#include <atomic>
#include <iterator>
#include <vector>

namespace Vkd3dInterop
{
namespace
{
	bool EnvIndicatesDisabled(const wchar_t* name) noexcept
	{
		wchar_t buf[32]{};
		const DWORD n = GetEnvironmentVariableW(name, buf, static_cast<DWORD>(std::size(buf)));
		if (n == 0u || n >= std::size(buf))
			return false;
		return Vkd3dInteropPolicy::IsDisabledEnvValue(std::wstring_view(buf, n));
	}

	bool IsDepthFormat(VkFormat fmt) noexcept
	{
		switch (fmt)
		{
		case VK_FORMAT_D16_UNORM:
		case VK_FORMAT_X8_D24_UNORM_PACK32:
		case VK_FORMAT_D32_SFLOAT:
		case VK_FORMAT_D16_UNORM_S8_UINT:
		case VK_FORMAT_D24_UNORM_S8_UINT:
		case VK_FORMAT_D32_SFLOAT_S8_UINT:
			return true;
		default:
			return false;
		}
	}

	bool ProbePhysicalCoopMatInt8(PFN_vkGetInstanceProcAddr gipa, VkInstance instance, VkPhysicalDevice phys) noexcept
	{
		if (!gipa || !instance || !phys)
			return false;
		const auto getProps = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
			gipa(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
		if (!getProps)
			return false;
		uint32_t count = 0u;
		if (getProps(phys, &count, nullptr) != VK_SUCCESS || count == 0u)
			return false;
		try
		{
			std::vector<VkCooperativeMatrixPropertiesKHR> props(count);
			for (auto& p : props)
				p.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
			if (getProps(phys, &count, props.data()) != VK_SUCCESS)
				return false;
			for (uint32_t i = 0u; i < count; ++i)
			{
				const auto& p = props[i];
				if (p.scope == VK_SCOPE_SUBGROUP_KHR &&
					p.AType == VK_COMPONENT_TYPE_SINT8_KHR &&
					p.BType == VK_COMPONENT_TYPE_SINT8_KHR &&
					p.CType == VK_COMPONENT_TYPE_SINT32_KHR &&
					p.ResultType == VK_COMPONENT_TYPE_SINT32_KHR &&
					p.MSize == 16u && p.NSize == 16u && p.KSize == 16u)
				{
					return true;
				}
			}
		}
		catch (...)
		{
		}
		return false;
	}

	void EmitImageBarrier(VkCommandBuffer cmdBuf, PFN_vkCmdPipelineBarrier cmdBarrier,
		const ResourceMapper::Entry& e, VkImageLayout oldLayout, VkImageLayout newLayout) noexcept
	{
		if (!cmdBuf || !cmdBarrier || !e.image || oldLayout == newLayout)
			return;
		VkImageMemoryBarrier barrier{};
		barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
		barrier.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
		barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
		barrier.oldLayout = oldLayout;
		barrier.newLayout = newLayout;
		barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		barrier.image = e.image;
		barrier.subresourceRange.aspectMask = e.aspect;
		barrier.subresourceRange.baseMipLevel = 0u;
		barrier.subresourceRange.levelCount = e.mipLevels ? e.mipLevels : 1u;
		barrier.subresourceRange.baseArrayLayer = 0u;
		barrier.subresourceRange.layerCount = e.arrayLayers ? e.arrayLayers : 1u;
		cmdBarrier(cmdBuf,
			VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
			VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
			0u,
			0u, nullptr,
			0u, nullptr,
			1u, &barrier);
	}
} // namespace

bool IsDisabledByEnv() noexcept
{
	return Vkd3dInteropPolicy::ResolveEnvDisabled(
		EnvIndicatesDisabled(L"XEFG_VKD3D_INTEROP"),
		EnvIndicatesDisabled(L"DLSSG_TO_XEFG_VKD3D_INTEROP"));
}

ProbeResult ProbeDevice(ID3D12Device* d3dDevice, int32_t effectivePath, int32_t model) noexcept
{
	ProbeResult out{};
	if (!d3dDevice)
		return out;

	Vkd3dInteropPolicy::EnableInput in{};
	in.effectivePath = effectivePath;
	in.model = model;
	in.envDisabled = IsDisabledByEnv();

	if (!in.envDisabled)
	{
		Microsoft::WRL::ComPtr<ID3D12DXVKInteropDevice1> interop;
		if (SUCCEEDED(d3dDevice->QueryInterface(IID_PPV_ARGS(&interop))) && interop)
		{
			in.hasInteropInterface = true;
			out.interop = interop;

			// Prefer winevulkan.dll on Wine/Proton before falling back to vulkan-1.dll
			// (adapted from upstream dlssg-to-xefg Exports.cpp:168-173).
			HMODULE vulkanMod = GetModuleHandleW(L"winevulkan.dll");
			if (!vulkanMod)
				vulkanMod = LoadLibraryW(L"vulkan-1.dll");

			out.getInstanceProcAddr = vulkanMod
				? reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(vulkanMod, "vkGetInstanceProcAddr"))
				: nullptr;
			in.hasVulkanEntryPoint = (out.getInstanceProcAddr != nullptr);

			if (in.hasVulkanEntryPoint &&
				SUCCEEDED(interop->GetVulkanHandles(&out.instance, &out.physicalDevice, &out.device)) &&
				out.instance != VK_NULL_HANDLE &&
				out.physicalDevice != VK_NULL_HANDLE &&
				out.device != VK_NULL_HANDLE)
			{
				in.hasVulkanHandles = true;

				const VkPhysicalDeviceFeatures2* features = nullptr;
				interop->GetDeviceFeatures(&features);
				for (auto next = static_cast<const VkBaseInStructure*>(features ? features->pNext : nullptr);
					next; next = next->pNext)
				{
					if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR)
					{
						in.coopMatrixFeature =
							reinterpret_cast<const VkPhysicalDeviceCooperativeMatrixFeaturesKHR*>(next)->cooperativeMatrix != 0u;
					}
					else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES)
					{
						const auto* f13 = reinterpret_cast<const VkPhysicalDeviceVulkan13Features*>(next);
						in.subgroupSizeControl = (f13->subgroupSizeControl != 0u);
						in.computeFullSubgroups = (f13->computeFullSubgroups != 0u);
					}
					else if (next->sType == static_cast<VkStructureType>(1000659000))
					{
						// VkPhysicalDeviceCooperativeMatrixMaintenance1FeaturesEXT, 5th VkBool32 member
						in.coopMatrixCoordsFeature = (reinterpret_cast<const VkBool32*>(next + 1)[4] != 0u);
					}
				}

				VkPhysicalDeviceDriverProperties driver{};
				driver.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
				VkPhysicalDeviceProperties2 props{};
				props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
				props.pNext = &driver;
				if (const auto getProps2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
					out.getInstanceProcAddr(out.instance, "vkGetPhysicalDeviceProperties2")))
				{
					getProps2(out.physicalDevice, &props);
					in.isMesaRadv = (driver.driverID == VK_DRIVER_ID_MESA_RADV);
				}

				in.hardwareCoopMatSupported = ProbePhysicalCoopMatInt8(
					out.getInstanceProcAddr, out.instance, out.physicalDevice);
			}
		}
	}

	out.coopMatrixFeature = in.coopMatrixFeature;
	out.coopMatrixCoordsFeature = in.coopMatrixCoordsFeature;
	out.subgroupSizeControl = in.subgroupSizeControl;
	out.computeFullSubgroups = in.computeFullSubgroups;
	out.isMesaRadv = in.isMesaRadv;
	out.hardwareCoopMatSupported = in.hardwareCoopMatSupported;

	const auto dec = Vkd3dInteropPolicy::EvaluateEnable(in);
	out.available = dec.enabled;
	out.radvOverride = dec.radvOverride;
	out.reason = dec.reason;

	if (!out.available)
		out.interop.Reset();

	// Log once when vkd3d-proton interop is present (or explicitly disabled) to record the gate outcome.
	if (in.hasInteropInterface || in.envDisabled)
	{
		static std::atomic<bool> sLoggedOnce{ false };
		if (!sLoggedOnce.exchange(true, std::memory_order_acq_rel))
		{
			try
			{
				Log::Info("vkd3d_interop {}", Vkd3dInteropPolicy::FormatGateLog(
					out.reason,
					out.coopMatrixFeature,
					out.coopMatrixCoordsFeature,
					out.subgroupSizeControl && out.computeFullSubgroups,
					out.isMesaRadv));
			}
			catch (...)
			{
			}
		}
	}

	return out;
}

ResourceMapper::ResourceMapper(ID3D12Device* xvkDevice, ID3D12DXVKInteropDevice1* interop) noexcept
	: m_xvkDevice(xvkDevice), m_interop(interop)
{
}

ID3D12Resource* ResourceMapper::Wrap(ID3D12Resource* resource, D3D12_RESOURCE_STATES currentState) noexcept
{
	if (!resource || !m_xvkDevice || !m_interop)
		return nullptr;

	try
	{
		auto it = m_entries.find(resource);
		if (it != m_entries.end())
		{
			// The game may hand the same resource over in another D3D12 state than last time: vkd3d-proton
			// keeps the image in that state's layout, so it is the old layout of the next barrier.
			VkImageLayout layoutNow = it->second.currentLayout;
			m_interop->GetVulkanImageLayout(resource, currentState, &layoutNow);
			it->second.trackedState = currentState;
			it->second.ownerLayout = layoutNow;
			it->second.currentLayout = layoutNow;
			return it->second.wrapped.Get();
		}

		UINT64 imageHandle = 0u;
		UINT64 offset = 0u;
		VkFormat format = VK_FORMAT_UNDEFINED;
		if (FAILED(m_interop->GetVulkanResourceInfo1(resource, &imageHandle, &offset, &format)) || !imageHandle)
			return nullptr;

		VkImageLayout ownerLayout = VK_IMAGE_LAYOUT_GENERAL;
		m_interop->GetVulkanImageLayout(resource, currentState, &ownerLayout);

		const D3D12_RESOURCE_DESC desc = resource->GetDesc();
		Microsoft::WRL::ComPtr<ID3D12Resource> wrapped;
		const VkImage vkImage = reinterpret_cast<VkImage>(imageHandle);
		if (FAILED(xvk::WrapExternalImage(m_xvkDevice, desc, vkImage, format, IID_PPV_ARGS(&wrapped))) || !wrapped)
			return nullptr;

		Entry entry{};
		entry.wrapped = wrapped;
		entry.image = vkImage;
		entry.format = format;
		entry.aspect = !IsDepthFormat(format) ? VK_IMAGE_ASPECT_COLOR_BIT
			: (format == VK_FORMAT_D16_UNORM_S8_UINT || format == VK_FORMAT_D24_UNORM_S8_UINT ||
			   format == VK_FORMAT_D32_SFLOAT_S8_UINT)
			? VkImageAspectFlags(VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)
			: VkImageAspectFlags(VK_IMAGE_ASPECT_DEPTH_BIT);
		entry.mipLevels = desc.MipLevels ? static_cast<uint32_t>(desc.MipLevels) : 1u;
		entry.arrayLayers = desc.DepthOrArraySize ? static_cast<uint32_t>(desc.DepthOrArraySize) : 1u;
		entry.ownerLayout = ownerLayout;
		entry.currentLayout = ownerLayout;
		entry.trackedState = currentState;

		auto [inserted, _] = m_entries.emplace(resource, std::move(entry));
		return inserted->second.wrapped.Get();
	}
	catch (...)
	{
		return nullptr;
	}
}

void ResourceMapper::TransitionToGeneral(VkCommandBuffer cmdBuf, PFN_vkCmdPipelineBarrier cmdPipelineBarrier) noexcept
{
	if (!cmdBuf || !cmdPipelineBarrier)
		return;
	for (auto& [_, entry] : m_entries)
	{
		if (entry.currentLayout != VK_IMAGE_LAYOUT_GENERAL)
		{
			EmitImageBarrier(cmdBuf, cmdPipelineBarrier, entry, entry.currentLayout, VK_IMAGE_LAYOUT_GENERAL);
			entry.currentLayout = VK_IMAGE_LAYOUT_GENERAL;
		}
	}
}

void ResourceMapper::RestoreLayouts(VkCommandBuffer cmdBuf, PFN_vkCmdPipelineBarrier cmdPipelineBarrier) noexcept
{
	if (!cmdBuf || !cmdPipelineBarrier || !m_interop)
		return;
	for (auto& [resource, entry] : m_entries)
	{
		VkImageLayout targetLayout = entry.ownerLayout;
		m_interop->GetVulkanImageLayout(resource, entry.trackedState, &targetLayout);
		if (entry.currentLayout != targetLayout)
		{
			EmitImageBarrier(cmdBuf, cmdPipelineBarrier, entry, entry.currentLayout, targetLayout);
			entry.currentLayout = targetLayout;
		}
	}
}

void ResourceMapper::Clear() noexcept
{
	m_entries.clear();
}

ScopedCommandBufferInterop::ScopedCommandBufferInterop(
	ID3D12DXVKInteropDevice1* interop, ID3D12CommandList* cmdList) noexcept
	: m_interop(interop), m_cmdList(cmdList)
{
	if (!m_interop || !m_cmdList)
		return;
	VkCommandBuffer cb = VK_NULL_HANDLE;
	if (SUCCEEDED(m_interop->BeginVkCommandBufferInterop(m_cmdList, &cb)) && cb != VK_NULL_HANDLE)
	{
		m_commandBuffer = cb;
		m_active = true;
	}
}

ScopedCommandBufferInterop::~ScopedCommandBufferInterop() noexcept
{
	End();
}

void ScopedCommandBufferInterop::End() noexcept
{
	if (m_active && m_interop && m_cmdList)
		m_interop->EndVkCommandBufferInterop(m_cmdList);
	m_active = false;
	m_commandBuffer = VK_NULL_HANDLE;
}

} // namespace Vkd3dInterop
#endif
