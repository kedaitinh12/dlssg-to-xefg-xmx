// SPDX-License-Identifier: GPL-3.0-or-later
//
// vkd3d-proton D3D12-to-Vulkan interop layer (v17r68a).
// Adapted from upstream dlssg-to-xefg src/Exports.cpp:109-243, 386-397 (GPL-3.0-or-later; see NOTICE.md).

#include "Vkd3dInterop.h"

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
#include "../Log.h"
#include "../ContextLifecycle.h"
#include "xvk.h"
#include "VulkanCoopMat.h"
#include "VulkanPolicy.h"
#include "../Plugin.h"
#include "../MfgKernels.h"
#include "../XeFG.h"
#include "../MfgPort/Cuda/OverlayNative.h"
#include "../MfgPort/Dp4aNetworkPort.h"
#include "../MfgPort/WaveMatrix.h"
#include "../MfgPort/Wmma/wmma_route.h"

#include <algorithm>
#include <atomic>
#include <iterator>
#include <cstring>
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

	bool AskWhetherDescriptorHeap(ID3D12DXVKInteropDevice1* interop) noexcept
	{
		try
		{
			UINT count = 0u;
			if (FAILED(interop->GetDeviceExtensions(&count, nullptr)) || count == 0u)
				return false;
			std::vector<const char*> names(count, nullptr);
			return SUCCEEDED(interop->GetDeviceExtensions(&count, names.data())) &&
				Vkd3dInteropPolicy::UsesDescriptorHeap(names.data(), (std::min)(count, static_cast<UINT>(names.size())));
		}
		catch (...)
		{
			return false;
		}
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

bool CanPadSplat(ID3D12Device* xvkDevice) noexcept
{
	return xvk::HasPaddedSplat(xvkDevice);
}

void PadSplat(ID3D12Device* xvkDevice, bool on) noexcept
{
	xvk::SetSplatPadded(xvkDevice, on);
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
				out.usesDescriptorHeap = AskWhetherDescriptorHeap(interop.Get());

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
					out.isMesaRadv,
					out.usesDescriptorHeap));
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

ID3D12Resource* ResourceMapper::FindWrapped(ID3D12Resource* resource) const noexcept
{
	if (!resource)
		return nullptr;
	const auto it = m_entries.find(resource);
	return (it != m_entries.end()) ? it->second.wrapped.Get() : nullptr;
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

namespace
{
	HMODULE SelfModuleHandle() noexcept
	{
		HMODULE mod = nullptr;
		GetModuleHandleExW(
			GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
			reinterpret_cast<LPCWSTR>(&SelfModuleHandle), &mod);
		return mod;
	}

	D3D12_RESOURCE_STATES ResourceStateForNgxParam(const char* name) noexcept
	{
		if (!name)
			return D3D12_RESOURCE_STATE_COMMON;
		if (std::strcmp(name, "DLSSG.Backbuffer") == 0)
			return D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
		if (std::strcmp(name, "DLSSG.OutputInterpolated") == 0 ||
			std::strcmp(name, "DLSSG.OutputReal") == 0)
			return D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
		if (std::strcmp(name, "DLSSG.HUDLess") == 0 ||
			std::strcmp(name, "Opti.Hudless") == 0 ||
			std::strcmp(name, "DLSSG.Depth") == 0 ||
			std::strcmp(name, "DLSSG.MVecs") == 0)
			return D3D12_RESOURCE_STATE_COPY_DEST;
		return D3D12_RESOURCE_STATE_COMMON;
	}

	// Per-Evaluate NGXParameter wrapper translating D3D12 resources into xvk-wrapped VkImages
	// (adapted from upstream dlssg-to-xefg Exports.cpp:79-149, GPL-3.0-or-later).
	class Vkd3dParameters final : public NGXParameter
	{
	public:
		Vkd3dParameters(const NGXParameter& inner, ResourceMapper& mapper,
			VkCommandBuffer cmdBuf, PFN_vkCmdPipelineBarrier cmdBarrier) noexcept
			: m_inner(inner), m_mapper(mapper), m_cmdBuf(cmdBuf), m_cmdBarrier(cmdBarrier)
		{
		}

		bool PreWrapKnownResources() noexcept
		{
			static constexpr const char* kResourceKeys[] = {
				"DLSSG.Backbuffer",
				"DLSSG.OutputInterpolated",
				"DLSSG.OutputReal",
				"DLSSG.HUDLess",
				"Opti.Hudless",
				"DLSSG.Depth",
				"DLSSG.MVecs",
			};
			for (const char* key : kResourceKeys)
			{
				ID3D12Resource* res = nullptr;
				if (m_inner.Get(key, &res) == NGX_SUCCESS && res)
				{
					if (!m_mapper.Wrap(res, ResourceStateForNgxParam(key)))
					{
						m_wrapFailed = true;
						return false;
					}
				}
			}
			return true;
		}

		bool AnyWrapFailed() const noexcept { return m_wrapFailed; }

		void Set(const char*, unsigned long long) override {}
		void Set(const char*, float) override {}
		void Set(const char*, double) override {}
		void Set(const char*, unsigned int) override {}
		void Set(const char*, int) override {}
		void Set(const char*, ID3D11Resource*) override {}
		void Set(const char*, ID3D12Resource*) override {}
		void Set(const char*, void*) override {}

		NGXResult Get(const char* name, unsigned long long* value) const override { return m_inner.Get(name, value); }
		NGXResult Get(const char* name, float* value) const override { return m_inner.Get(name, value); }
		NGXResult Get(const char* name, double* value) const override { return m_inner.Get(name, value); }
		NGXResult Get(const char* name, unsigned int* value) const override { return m_inner.Get(name, value); }
		NGXResult Get(const char* name, int* value) const override { return m_inner.Get(name, value); }
		NGXResult Get(const char* name, ID3D11Resource** value) const override { return m_inner.Get(name, value); }
		NGXResult Get(const char* name, void** value) const override { return m_inner.Get(name, value); }

		NGXResult Get(const char* name, ID3D12Resource** value) const override
		{
			if (!value)
				return NGX_FAIL_INVALID_PARAMETER;
			ID3D12Resource* res = nullptr;
			const NGXResult r = m_inner.Get(name, &res);
			if (r != NGX_SUCCESS || !res)
			{
				*value = res;
				return r;
			}
			if (ID3D12Resource* cached = m_mapper.FindWrapped(res))
			{
				*value = cached;
				return NGX_SUCCESS;
			}
			ID3D12Resource* wrapped = m_mapper.Wrap(res, ResourceStateForNgxParam(name));
			if (!wrapped)
			{
				m_wrapFailed = true;
				*value = nullptr;
				return NGX_FAIL_PLATFORM_ERROR;
			}
			m_mapper.TransitionToGeneral(m_cmdBuf, m_cmdBarrier);
			*value = wrapped;
			return NGX_SUCCESS;
		}

		void Reset() override {}

	private:
		const NGXParameter& m_inner;
		ResourceMapper& m_mapper;
		VkCommandBuffer m_cmdBuf = VK_NULL_HANDLE;
		PFN_vkCmdPipelineBarrier m_cmdBarrier = nullptr;
		mutable bool m_wrapFailed = false;
	};
} // namespace

Runtime::~Runtime() noexcept
{
	Shutdown();
}

bool Runtime::Initialize(ID3D12Device* d3dDevice, int32_t effectivePath, int32_t model) noexcept
{
	if (!kRuntimeRoutingEnabled || !d3dDevice)
		return false;

	if (m_ready && m_d3dDevice.Get() == d3dDevice)
		return !m_fallbackState.fellBack;

	Shutdown();

	const ProbeResult probe = ProbeDevice(d3dDevice, effectivePath, model);
	if (!probe.available || !probe.interop || !probe.getInstanceProcAddr ||
		probe.instance == VK_NULL_HANDLE || probe.physicalDevice == VK_NULL_HANDLE || probe.device == VK_NULL_HANDLE)
	{
		return false;
	}

	const auto gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(
		probe.getInstanceProcAddr(probe.instance, "vkGetDeviceProcAddr"));
	if (!gdpa)
		return false;

	const auto cmdBarrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(
		gdpa(probe.device, "vkCmdPipelineBarrier"));
	if (!cmdBarrier)
		return false;

	// Without this heap the game would go on with descriptors that aren't there: rather Direct3D 12's path then. By vkd3d's own device, which is
	// what its command lists take, not by the one that an overlay may have put before it
	Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> heapAtEnd;
	if (probe.usesDescriptorHeap)
	{
		D3D12_DESCRIPTOR_HEAP_DESC heap{};
		heap.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
		heap.NumDescriptors = 1u;
		heap.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
		Microsoft::WRL::ComPtr<ID3D12Device> own;
		if (FAILED(probe.interop->QueryInterface(IID_PPV_ARGS(&own))) || !own ||
			FAILED(own->CreateDescriptorHeap(&heap, IID_PPV_ARGS(&heapAtEnd))) || !heapAtEnd)
		{
			Log::Warn("vkd3d_interop \"state\":\"init_failed\",\"reason\":\"descriptor_heap\"");
			return false;
		}
	}

	xvk::DeviceDesc desc{};
	desc.instance = probe.instance;
	desc.physicalDevice = probe.physicalDevice;
	desc.device = probe.device;
	desc.getInstanceProcAddr = probe.getInstanceProcAddr;
	desc.programModule = SelfModuleHandle();
	desc.recorded = true;
	desc.recordedFamily = 0u;
	desc.coopMatrixExtensions = true;

	Microsoft::WRL::ComPtr<ID3D12Device> xvkDev;
	if (FAILED(xvk::CreateDevice(desc, IID_PPV_ARGS(&xvkDev))) || !xvkDev)
	{
		Log::Warn("vkd3d_interop \"state\":\"init_failed\",\"reason\":\"xvk_device\"");
		return false;
	}

	if (!XeFG::Load() || !MfgKernels::Install(XeFG::Module()))
	{
		Log::Warn("vkd3d_interop \"state\":\"init_failed\",\"reason\":\"no_port\"");
		return false;
	}

	std::string coopReason;
	const bool coopOk = VulkanCoopMat::Install(
		xvkDev.Get(),
		coopReason,
		xvk::MatCLayout::Unknown,
		probe.subgroupSizeControl,
		probe.computeFullSubgroups);
	if (!coopOk)
	{
		Log::Warn("vkd3d_interop \"state\":\"init_failed\",\"reason\":\"{}\"",
			coopReason.empty() ? "coopmat_install_failed" : coopReason);
		return false;
	}
	xvk::SetCoopMatrixEnabled(xvkDev.Get(), true);

	Microsoft::WRL::ComPtr<ID3D12CommandAllocator> alloc;
	if (FAILED(xvkDev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc))) || !alloc)
	{
		Log::Warn("vkd3d_interop \"state\":\"init_failed\",\"reason\":\"command_allocator\"");
		return false;
	}

	float tsPeriod = 0.0f;
	uint32_t tsValidBits = 0u;
	const auto getPhysProps2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
		probe.getInstanceProcAddr(probe.instance, "vkGetPhysicalDeviceProperties2"));
	const auto getQueueProps = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
		probe.getInstanceProcAddr(probe.instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
	if (getPhysProps2)
	{
		VkPhysicalDeviceProperties2 props2{};
		props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
		getPhysProps2(probe.physicalDevice, &props2);
		tsPeriod = props2.properties.limits.timestampPeriod;
	}
	if (getQueueProps)
	{
		uint32_t qCount = 0u;
		getQueueProps(probe.physicalDevice, &qCount, nullptr);
		if (qCount > 0u)
		{
			std::vector<VkQueueFamilyProperties> qProps(qCount);
			getQueueProps(probe.physicalDevice, &qCount, qProps.data());
			tsValidBits = qProps[0].timestampValidBits;
		}
	}

	m_d3dDevice = d3dDevice;
	m_interop = probe.interop;
	m_xvkDevice = std::move(xvkDev);
	m_xvkAllocator = std::move(alloc);
	m_xvkCmdList.Reset();
	m_heapAtEnd = std::move(heapAtEnd);
	m_vkDevice = probe.device;
	m_vkCmdPipelineBarrier = cmdBarrier;
	m_vkCreateQueryPool = reinterpret_cast<PFN_vkCreateQueryPool>(gdpa(probe.device, "vkCreateQueryPool"));
	m_vkDestroyQueryPool = reinterpret_cast<PFN_vkDestroyQueryPool>(gdpa(probe.device, "vkDestroyQueryPool"));
	m_vkCmdResetQueryPool = reinterpret_cast<PFN_vkCmdResetQueryPool>(gdpa(probe.device, "vkCmdResetQueryPool"));
	m_vkCmdWriteTimestamp = reinterpret_cast<PFN_vkCmdWriteTimestamp>(gdpa(probe.device, "vkCmdWriteTimestamp"));
	m_vkGetQueryPoolResults = reinterpret_cast<PFN_vkGetQueryPoolResults>(gdpa(probe.device, "vkGetQueryPoolResults"));
	m_profPool = VK_NULL_HANDLE;
	m_profTimestampPeriod = tsPeriod;
	m_profValidBits = tsValidBits;
	m_profReadIdx = 0u;
	m_profWriteIdx = 0u;
	m_profPending.fill(false);
	m_profNotReadyCounted.fill(false);
	m_profFrameStart.fill(false);
	m_profWindow = {};
	m_profInitFailed = false;
	m_fallbackState = {};
	m_radvOverride = probe.radvOverride;
	m_ready = true;

	Log::Info("vkd3d_interop \"state\":\"ready\",\"radv_override\":{},\"heap_at_end\":{}",
		m_radvOverride ? "true" : "false", m_heapAtEnd ? "true" : "false");
	return true;
}

void Runtime::Shutdown() noexcept
{
	if (m_xvkDevice)
		xvk::WaitRecordedIdle(m_xvkDevice.Get(), 1'000'000'000ull);
	if (m_profPool != VK_NULL_HANDLE && m_vkDestroyQueryPool && m_vkDevice != VK_NULL_HANDLE &&
		!Log::IsProcessShuttingDown())
	{
		m_vkDestroyQueryPool(m_vkDevice, m_profPool, nullptr);
	}
	m_profPool = VK_NULL_HANDLE;
	m_vkDevice = VK_NULL_HANDLE;
	m_vkCreateQueryPool = nullptr;
	m_vkDestroyQueryPool = nullptr;
	m_vkCmdResetQueryPool = nullptr;
	m_vkCmdWriteTimestamp = nullptr;
	m_vkGetQueryPoolResults = nullptr;
	m_profTimestampPeriod = 0.0f;
	m_profValidBits = 0u;
	m_profReadIdx = 0u;
	m_profWriteIdx = 0u;
	m_profPending.fill(false);
	m_profNotReadyCounted.fill(false);
	m_profFrameStart.fill(false);
	m_profWindow = {};
	m_profInitFailed = false;
	m_xvkCmdList.Reset();
	m_xvkAllocator.Reset();
	if (m_xvkDevice)
	{
		xefg_dp4a_port::Release(m_xvkDevice.Get());
		xefg_wave_matrix::Release(m_xvkDevice.Get());
		xefg_wmma::ReleasePaddedSplats(m_xvkDevice.Get());
	}
	m_xvkDevice.Reset();
	m_heapAtEnd.Reset();
	m_interop.Reset();
	m_d3dDevice.Reset();
	m_vkCmdPipelineBarrier = nullptr;
	m_fallbackState = {};
	m_radvOverride = false;
	m_ready = false;
}

void Runtime::HarvestProfilerLocked() noexcept
{
	if (m_profPool == VK_NULL_HANDLE || !m_vkGetQueryPoolResults || m_vkDevice == VK_NULL_HANDLE)
		return;

	for (uint32_t iter = 0u; iter < kProfRingSlots; ++iter)
	{
		const uint32_t slot = m_profReadIdx;
		if (!m_profPending[slot])
			break;

		uint64_t data[2]{};
		const VkResult qRes = m_vkGetQueryPoolResults(
			m_vkDevice,
			m_profPool,
			slot * 2u,
			2u,
			sizeof(data),
			data,
			sizeof(uint64_t),
			VK_QUERY_RESULT_64_BIT);
		if (qRes == VK_NOT_READY)
		{
			// Counted once per sample; later frames retry the same slot without counting again
			if (!m_profNotReadyCounted[slot])
			{
				m_profNotReadyCounted[slot] = true;
				m_profWindow.RecordNotReady();
			}
			break;
		}
		if (qRes != VK_SUCCESS)
		{
			m_profPending[slot] = false;
			m_profReadIdx = (slot + 1u) % kProfRingSlots;
			break;
		}

		const float ms = VulkanPolicy::ComputeGpuTimestampMs(
			data[0], data[1], m_profValidBits, m_profTimestampPeriod);
		Vkd3dInteropPolicy::GpuProfilerSummary summary{};
		if (ms >= 0.0f && m_profWindow.FeedSample(static_cast<double>(ms), m_profFrameStart[slot], 1u, summary))
		{
			Log::Info(
				"GPU time (60-frame avg): {:.3f} ms/real frame, {:.3f} ms/gen frame (stale={}) "
				"api=vkd3d_interop interp_ms={:.3f} hud_ms={:.3f} not_ready={} ring_full={} total_only=1",
				summary.avgRealMs, summary.avgGenMs, summary.ringFull,
				summary.avgRealMs, 0.0, summary.notReady, summary.ringFull);
		}
		m_profPending[slot] = false;
		m_profNotReadyCounted[slot] = false;
		m_profReadIdx = (slot + 1u) % kProfRingSlots;
	}
}

void Runtime::RecordFallbackOutcome(
	const Vkd3dInteropPolicy::RuntimeStepOutcome& outcome, bool& outFellBack) noexcept
{
	const auto dec = Vkd3dInteropPolicy::EvaluateRuntimeFallback(m_fallbackState, outcome);
	outFellBack = dec.fellBack;
	if (dec.justFellBack)
	{
		try
		{
			Log::Warn("vkd3d_interop {}",
				Vkd3dInteropPolicy::FormatFallbackLog(dec.reason, dec.consecutiveExecuteErrors));
		}
		catch (...)
		{
		}
	}
}

NGXResult Runtime::Evaluate(ID3D12GraphicsCommandList* d3dCmdList, const NGXParameter& params,
	const EvalCallback& invokeEval, bool& outFellBack, bool& outRecordedOnCmdList) noexcept
{
	outFellBack = m_fallbackState.fellBack;
	outRecordedOnCmdList = false;

	if (!IsAvailable() || !d3dCmdList || !invokeEval)
		return NGX_FAIL_PLATFORM_ERROR;

	// Unwrap ReShade 6.7+ / overlay command-list proxies before vkd3d interop (same idea as upstream WithoutReShade in src/Vkd3d.h, GPL-3).
	Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> unwrapped;
	ID3D12GraphicsCommandList* interopCmdList = d3dCmdList;
	if (single_overlay::native::Unwrap<ID3D12GraphicsCommandList>(d3dCmdList, unwrapped) &&
	    unwrapped && unwrapped.Get() != d3dCmdList)
	{
		interopCmdList = unwrapped.Get();
		OverlayUnwrapStats::Record("overlay");
		static std::atomic<bool> sLoggedUnwrap{false};
		if (!sLoggedUnwrap.exchange(true, std::memory_order_acq_rel))
			Log::Info("vkd3d_interop \"cmdlist\":\"unwrapped\",\"wrapper\":\"overlay\"");
	}

	// Step 1: BeginVkCommandBufferInterop (records directly into vkd3d's active VkCommandBuffer).
	ScopedCommandBufferInterop scopedInterop(m_interop.Get(), interopCmdList);
	if (!scopedInterop.Active())
	{
		Vkd3dInteropPolicy::RuntimeStepOutcome outcome{};
		outcome.beginFailed = true;
		RecordFallbackOutcome(outcome, outFellBack);
		return NGX_FAIL_PLATFORM_ERROR;
	}

	scopedInterop.SetHeapAtEnd(m_heapAtEnd.Get());
	const VkCommandBuffer cmdBuf = scopedInterop.CommandBuffer();

	// Step 2: Fresh per-Evaluate ResourceMapper so raw ID3D12Resource* keys never alias across frames.
	ResourceMapper mapper(m_xvkDevice.Get(), m_interop.Get());
	Vkd3dParameters wrappedParams(params, mapper, cmdBuf, m_vkCmdPipelineBarrier);
	if (!wrappedParams.PreWrapKnownResources())
	{
		scopedInterop.End();
		mapper.Clear();
		Vkd3dInteropPolicy::RuntimeStepOutcome outcome{};
		outcome.wrapFailed = true;
		RecordFallbackOutcome(outcome, outFellBack);
		return NGX_FAIL_PLATFORM_ERROR;
	}

	static const bool sGpuProfilerEnv = []() noexcept {
		wchar_t buf[16]{};
		const DWORD n = GetEnvironmentVariableW(L"XEFG_GPU_PROFILER", buf, static_cast<DWORD>(std::size(buf)));
		return n > 0 && n < std::size(buf) && VulkanPolicy::IsOnWord(std::wstring_view(buf, n));
	}();
	const bool profWanted = Vkd3dInteropPolicy::ShouldEnableInteropGpuProfiler(
		sGpuProfilerEnv, Plugin::options.gpuProfiler.load(std::memory_order_relaxed),
		m_profTimestampPeriod, m_profValidBits);
	bool profRecording = false;
	uint32_t profWriteSlot = 0u;
	if (profWanted && !m_profInitFailed && m_vkDevice != VK_NULL_HANDLE &&
		m_vkCreateQueryPool && m_vkCmdResetQueryPool && m_vkCmdWriteTimestamp && m_vkGetQueryPoolResults)
	{
		if (m_profPool == VK_NULL_HANDLE)
		{
			VkQueryPoolCreateInfo qci{};
			qci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
			qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
			qci.queryCount = kProfRingSlots * 2u;
			if (m_vkCreateQueryPool(m_vkDevice, &qci, nullptr, &m_profPool) != VK_SUCCESS)
			{
				m_profPool = VK_NULL_HANDLE;
				m_profInitFailed = true;
			}
		}
		if (m_profPool != VK_NULL_HANDLE)
		{
			HarvestProfilerLocked();
			profWriteSlot = m_profWriteIdx;
			if (m_profPending[profWriteSlot])
			{
				m_profWindow.RecordRingFull();
			}
			else
			{
				m_vkCmdResetQueryPool(cmdBuf, m_profPool, profWriteSlot * 2u, 2u);
				m_vkCmdWriteTimestamp(cmdBuf, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, m_profPool, profWriteSlot * 2u + 0u);
				profRecording = true;
			}
		}
	}

	mapper.TransitionToGeneral(cmdBuf, m_vkCmdPipelineBarrier);

	// Step 3: Begin xvk recording into vkd3d's VkCommandBuffer and run XeFG Evaluate.
	if (!xvk::BeginRecording(m_xvkDevice.Get(), cmdBuf))
	{
		mapper.RestoreLayouts(cmdBuf, m_vkCmdPipelineBarrier);
		scopedInterop.End();
		mapper.Clear();
		Vkd3dInteropPolicy::RuntimeStepOutcome outcome{};
		outcome.recordingFailed = true;
		RecordFallbackOutcome(outcome, outFellBack);
		return NGX_FAIL_PLATFORM_ERROR;
	}

	HRESULT listHr = S_OK;
	if (!m_xvkCmdList)
	{
		listHr = m_xvkDevice->CreateCommandList(
			0u, D3D12_COMMAND_LIST_TYPE_DIRECT, m_xvkAllocator.Get(), nullptr, IID_PPV_ARGS(&m_xvkCmdList));
	}
	else
	{
		listHr = m_xvkAllocator->Reset();
		if (SUCCEEDED(listHr))
			listHr = m_xvkCmdList->Reset(m_xvkAllocator.Get(), nullptr);
	}

	if (FAILED(listHr) || !m_xvkCmdList)
	{
		xvk::CancelRecording(m_xvkDevice.Get());
		mapper.RestoreLayouts(cmdBuf, m_vkCmdPipelineBarrier);
		scopedInterop.End();
		mapper.Clear();
		Vkd3dInteropPolicy::RuntimeStepOutcome outcome{};
		outcome.recordingFailed = true;
		RecordFallbackOutcome(outcome, outFellBack);
		return NGX_FAIL_PLATFORM_ERROR;
	}

	NGXResult evalRes = NGX_FAIL_PLATFORM_ERROR;
	try
	{
		outRecordedOnCmdList = true;
		evalRes = invokeEval(m_xvkCmdList.Get(), wrappedParams);
	}
	catch (...)
	{
		evalRes = NGX_FAIL_PLATFORM_ERROR;
	}

	(void)m_xvkCmdList->Close();

	// Step 4: RestoreLayouts BEFORE EndRecording and EndVkCommandBufferInterop.
	mapper.RestoreLayouts(cmdBuf, m_vkCmdPipelineBarrier);
	xvk::EndRecording(m_xvkDevice.Get());

	if (profRecording && evalRes == NGX_SUCCESS)
	{
		m_vkCmdWriteTimestamp(cmdBuf, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, m_profPool, profWriteSlot * 2u + 1u);
		m_profPending[profWriteSlot] = true;
		m_profNotReadyCounted[profWriteSlot] = false;
		m_profFrameStart[profWriteSlot] = (params.GetOr<uint32_t>("DLSSG.MultiFrameIndex", 1u) <= 1u);
		m_profWriteIdx = (profWriteSlot + 1u) % kProfRingSlots;
	}

	// Step 5: EndVkCommandBufferInterop and clear per-Evaluate ResourceMapper.
	scopedInterop.End();
	mapper.Clear();

	Vkd3dInteropPolicy::RuntimeStepOutcome outcome{};
	if (wrappedParams.AnyWrapFailed())
		outcome.wrapFailed = true;
	else if (evalRes != NGX_SUCCESS)
		outcome.executeFailed = true;

	RecordFallbackOutcome(outcome, outFellBack);
	return evalRes;
}

} // namespace Vkd3dInterop
#endif
