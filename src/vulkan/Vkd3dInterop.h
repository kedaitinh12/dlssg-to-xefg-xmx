#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// vkd3d-proton D3D12-to-Vulkan interop layer (v17r68a — interop primitives, feature/RADV probe,
// resource/layout mapper, and Begin/End command-buffer interop scope).
//
// Interfaces ID3D12DXVKInteropDevice / ID3D12DXVKInteropDevice1 and the RADV / layout-mapping
// approach are adapted from upstream dlssg-to-xefg (src/Exports.cpp:19-47, 109-243, 368-398,
// GPL-3.0-or-later; see NOTICE.md).
//
// In v17r68a, runtime routing is kept off (kRuntimeRoutingEnabled = false); v17r68b connects
// this layer to VulkanRuntime/xvk and activates frame-pair boundary switching.

#include "Vkd3dInteropPolicy.h"
#include "../NGX.h"

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#include <d3d12.h>
#include <wrl/client.h>
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#ifndef VK_USE_PLATFORM_WIN32_KHR
#define VK_USE_PLATFORM_WIN32_KHR
#endif
#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <string>

// vkd3d-proton's window to the Vulkan objects behind its D3D12 ones (vkd3d_device_vkd3d_ext.idl;
// copied from upstream dlssg-to-xefg src/Exports.cpp:19-47, GPL-3.0-or-later).
MIDL_INTERFACE("39da4e09-bd1c-4198-9fae-86bbe3be41fd")
ID3D12DXVKInteropDevice : public IUnknown
{
	virtual HRESULT STDMETHODCALLTYPE GetDXGIAdapter(REFIID iid, void** object) = 0;
	virtual HRESULT STDMETHODCALLTYPE GetInstanceExtensions(UINT* count, const char** extensions) = 0;
	virtual HRESULT STDMETHODCALLTYPE GetDeviceExtensions(UINT* count, const char** extensions) = 0;
	virtual HRESULT STDMETHODCALLTYPE GetDeviceFeatures(const VkPhysicalDeviceFeatures2** features) = 0;
	virtual HRESULT STDMETHODCALLTYPE GetVulkanHandles(VkInstance* instance, VkPhysicalDevice* physicalDevice,
		VkDevice* device) = 0;
	virtual HRESULT STDMETHODCALLTYPE GetVulkanQueueInfo(ID3D12CommandQueue* queue, VkQueue* vkQueue, UINT32* family) = 0;
	virtual void STDMETHODCALLTYPE GetVulkanImageLayout(ID3D12Resource* resource, D3D12_RESOURCE_STATES state,
		VkImageLayout* layout) = 0;
	virtual HRESULT STDMETHODCALLTYPE GetVulkanResourceInfo(ID3D12Resource* resource, UINT64* handle, UINT64* offset) = 0;
	virtual HRESULT STDMETHODCALLTYPE LockCommandQueue(ID3D12CommandQueue* queue) = 0;
	virtual HRESULT STDMETHODCALLTYPE UnlockCommandQueue(ID3D12CommandQueue* queue) = 0;
};

MIDL_INTERFACE("902d8115-59eb-4406-9518-fe00f991ee65")
ID3D12DXVKInteropDevice1 : public ID3D12DXVKInteropDevice
{
	virtual HRESULT STDMETHODCALLTYPE GetVulkanResourceInfo1(ID3D12Resource* resource, UINT64* handle, UINT64* offset,
		VkFormat* format) = 0;
	virtual HRESULT STDMETHODCALLTYPE CreateInteropCommandQueue(const D3D12_COMMAND_QUEUE_DESC* desc, UINT32 family,
		ID3D12CommandQueue** queue) = 0;
	virtual HRESULT STDMETHODCALLTYPE CreateInteropCommandAllocator(D3D12_COMMAND_LIST_TYPE type, UINT32 family,
		ID3D12CommandAllocator** allocator) = 0;
	virtual HRESULT STDMETHODCALLTYPE BeginVkCommandBufferInterop(ID3D12CommandList* list, VkCommandBuffer* commandBuffer) = 0;
	virtual HRESULT STDMETHODCALLTYPE EndVkCommandBufferInterop(ID3D12CommandList* list) = 0;
};

namespace Vkd3dInterop
{
	// Part 2 (v17r68b): vkd3d-proton D3D12-to-Vulkan interop routing enabled by default (XEFG_VKD3D_INTEROP=0 disables).
	inline constexpr bool kRuntimeRoutingEnabled = true;

	struct ProbeResult
	{
		bool available = false;
		bool radvOverride = false;
		Vkd3dInteropPolicy::EnableReason reason = Vkd3dInteropPolicy::EnableReason::NoInteropInterface;

		VkInstance instance = VK_NULL_HANDLE;
		VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
		VkDevice device = VK_NULL_HANDLE;
		PFN_vkGetInstanceProcAddr getInstanceProcAddr = nullptr;

		bool coopMatrixFeature = false;
		bool coopMatrixCoordsFeature = false;
		bool subgroupSizeControl = false;
		bool computeFullSubgroups = false;
		bool isMesaRadv = false;
		bool hardwareCoopMatSupported = false;

		Microsoft::WRL::ComPtr<ID3D12DXVKInteropDevice1> interop;
	};

	bool IsDisabledByEnv() noexcept;

	// Probes whether `d3dDevice` is a vkd3d-proton device that satisfies the v17r68 Model-16 coopmat gate.
	// Emits a one-shot diagnostic log when falling back to the legacy bridge or enabling via RADV override.
	ProbeResult ProbeDevice(ID3D12Device* d3dDevice, int32_t effectivePath, int32_t model) noexcept;

	// Caches xvk-wrapped ID3D12Resource* entries per source ID3D12Resource* and tracks each resource's
	// vkd3d-proton VkImageLayout so layouts are transitioned to GENERAL on entry and restored before
	// EndVkCommandBufferInterop (adapted from upstream Vkd3dParameters + RestoreLayouts).
	class ResourceMapper
	{
	public:
		struct Entry
		{
			Microsoft::WRL::ComPtr<ID3D12Resource> wrapped;
			VkImage image = VK_NULL_HANDLE;
			VkFormat format = VK_FORMAT_UNDEFINED;
			VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
			uint32_t mipLevels = 1u;
			uint32_t arrayLayers = 1u;
			VkImageLayout ownerLayout = VK_IMAGE_LAYOUT_GENERAL;
			VkImageLayout currentLayout = VK_IMAGE_LAYOUT_GENERAL;
			D3D12_RESOURCE_STATES trackedState = D3D12_RESOURCE_STATE_COMMON;
		};

		ResourceMapper(ID3D12Device* xvkDevice, ID3D12DXVKInteropDevice1* interop) noexcept;

		// Wraps `resource` once via GetVulkanResourceInfo1 + GetVulkanImageLayout + xvk::WrapExternalImage.
		// Subsequent requests for the same `ID3D12Resource*` return the cached wrapper.
		ID3D12Resource* Wrap(ID3D12Resource* resource, D3D12_RESOURCE_STATES currentState) noexcept;
		ID3D12Resource* FindWrapped(ID3D12Resource* resource) const noexcept;

		// Transitions any wrapped image whose layout != GENERAL into VK_IMAGE_LAYOUT_GENERAL on `cmdBuf`.
		void TransitionToGeneral(VkCommandBuffer cmdBuf, PFN_vkCmdPipelineBarrier cmdPipelineBarrier) noexcept;

		// Restores every wrapped image back to vkd3d-proton's expected layout for its tracked D3D12 state.
		void RestoreLayouts(VkCommandBuffer cmdBuf, PFN_vkCmdPipelineBarrier cmdPipelineBarrier) noexcept;

		void Clear() noexcept;
		size_t Size() const noexcept { return m_entries.size(); }

	private:
		ID3D12Device* m_xvkDevice = nullptr;
		ID3D12DXVKInteropDevice1* m_interop = nullptr;
		std::map<ID3D12Resource*, Entry> m_entries;
	};

	// RAII BeginVkCommandBufferInterop / EndVkCommandBufferInterop scope.
	// Records directly into vkd3d-proton's active VkCommandBuffer without vkQueueSubmit or LockCommandQueue.
	class ScopedCommandBufferInterop
	{
	public:
		ScopedCommandBufferInterop(ID3D12DXVKInteropDevice1* interop, ID3D12CommandList* cmdList) noexcept;
		~ScopedCommandBufferInterop() noexcept;

		ScopedCommandBufferInterop(const ScopedCommandBufferInterop&) = delete;
		ScopedCommandBufferInterop& operator=(const ScopedCommandBufferInterop&) = delete;

		bool Active() const noexcept { return m_active; }
		VkCommandBuffer CommandBuffer() const noexcept { return m_commandBuffer; }
		void End() noexcept;

	private:
		ID3D12DXVKInteropDevice1* m_interop = nullptr;
		ID3D12CommandList* m_cmdList = nullptr;
		VkCommandBuffer m_commandBuffer = VK_NULL_HANDLE;
		bool m_active = false;
	};

	// Manages a recorded xvk ID3D12Device on vkd3d-proton's own VkDevice for Model 16 WMMA/coopmat (v17r68b).
	// Records directly into vkd3d-proton's active VkCommandBuffer via Begin/EndVkCommandBufferInterop with
	// zero secondary VkDevice, zero vkQueueSubmit, fresh per-Evaluate ResourceMapper, and automatic fallback.
	class Runtime
	{
	public:
		Runtime() noexcept = default;
		~Runtime() noexcept;

		Runtime(const Runtime&) = delete;
		Runtime& operator=(const Runtime&) = delete;

		bool Initialize(ID3D12Device* d3dDevice, int32_t effectivePath, int32_t model) noexcept;
		void Shutdown() noexcept;

		bool IsAvailable() const noexcept { return m_ready && !m_fallbackState.fellBack; }
		bool FellBack() const noexcept { return m_fallbackState.fellBack; }
		ID3D12Device* XvkDevice() const noexcept { return m_xvkDevice.Get(); }
		ID3D12Device* D3DDevice() const noexcept { return m_d3dDevice.Get(); }

		using EvalCallback = std::function<NGXResult(ID3D12GraphicsCommandList*, const NGXParameter&)>;
		NGXResult Evaluate(ID3D12GraphicsCommandList* d3dCmdList, const NGXParameter& params,
			const EvalCallback& invokeEval, bool& outFellBack, bool& outRecordedOnCmdList) noexcept;

	private:
		void RecordFallbackOutcome(const Vkd3dInteropPolicy::RuntimeStepOutcome& outcome, bool& outFellBack) noexcept;

		Microsoft::WRL::ComPtr<ID3D12Device> m_d3dDevice;
		Microsoft::WRL::ComPtr<ID3D12DXVKInteropDevice1> m_interop;
		Microsoft::WRL::ComPtr<ID3D12Device> m_xvkDevice;
		Microsoft::WRL::ComPtr<ID3D12CommandAllocator> m_xvkAllocator;
		Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> m_xvkCmdList;
		void HarvestProfilerLocked() noexcept;

		static constexpr uint32_t kProfRingSlots = 16u;

		VkDevice m_vkDevice = VK_NULL_HANDLE;
		PFN_vkCmdPipelineBarrier m_vkCmdPipelineBarrier = nullptr;
		PFN_vkCreateQueryPool m_vkCreateQueryPool = nullptr;
		PFN_vkDestroyQueryPool m_vkDestroyQueryPool = nullptr;
		PFN_vkCmdResetQueryPool m_vkCmdResetQueryPool = nullptr;
		PFN_vkCmdWriteTimestamp m_vkCmdWriteTimestamp = nullptr;
		PFN_vkGetQueryPoolResults m_vkGetQueryPoolResults = nullptr;
		VkQueryPool m_profPool = VK_NULL_HANDLE;
		float m_profTimestampPeriod = 0.0f;
		uint32_t m_profValidBits = 0u;
		uint32_t m_profReadIdx = 0u;
		uint32_t m_profWriteIdx = 0u;
		std::array<bool, kProfRingSlots> m_profPending{};
		std::array<bool, kProfRingSlots> m_profFrameStart{};
		std::array<bool, kProfRingSlots> m_profNotReadyCounted{};
		Vkd3dInteropPolicy::GpuProfilerWindow m_profWindow{};
		bool m_profInitFailed = false;
		Vkd3dInteropPolicy::RuntimeFallbackState m_fallbackState{};
		bool m_radvOverride = false;
		bool m_ready = false;
	};
} // namespace Vkd3dInterop
#endif
