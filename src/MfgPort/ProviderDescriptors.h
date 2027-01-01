#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
// Provider descriptor and placed-resource tracking for W1d (D3D12 OpticalCompose).
// Installed ONLY when W1d or XEFG_OPTICAL_D3D12_PROBE=1 is enabled at startup,
// and disabled when XEFG_DISPATCH_DUMP=1. Every device hook calls the original
// first and early-exits when thread-local inProvider is false.

#include "OpticalD3d12Policy.h"

#include <atomic>
#include <cstdint>
#include <string>

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
#include <d3d12.h>
#endif

namespace xefg_provider_desc
{
	// Thread-local nesting depth set during XeFG::Init, BuildPipelines, and Execute
	// on both DLSS-G and host routes so non-provider game calls never touch mutex/maps.
	inline thread_local uint32_t gInProviderDepth = 0u;

	inline void EnterProviderCall() noexcept { ++gInProviderDepth; }
	inline void LeaveProviderCall() noexcept { if (gInProviderDepth > 0u) --gInProviderDepth; }
	inline bool IsInProviderCall() noexcept { return gInProviderDepth > 0u; }

	struct ScopedProviderCall
	{
		bool active = false;
		explicit ScopedProviderCall(bool enable = true) noexcept : active(enable)
		{
			if (active) EnterProviderCall();
		}
		~ScopedProviderCall() noexcept
		{
			if (active) LeaveProviderCall();
		}
		ScopedProviderCall(const ScopedProviderCall&) = delete;
		ScopedProviderCall& operator=(const ScopedProviderCall&) = delete;
	};

	struct DescriptorRecord
	{
		uint64_t resource = 0; // raw pointer identity only — NEVER dereference after recording
		uint32_t viewFormat = 0;
		uint32_t viewDim = 0;  // 0=unknown, 1=buffer, 4=texture2d
		uint32_t mip = 0;
		uint32_t layer = 0;
		bool defaultMapping = true;
		bool isUav = false;
		bool isBuffer = false;
		uint64_t firstElement = 0;
		uint64_t byteOffset = 0;
		uint64_t bytes = 0;
		uint64_t gpuVa = 0; // buffer SRVs
		uint32_t width = 0;
		uint32_t height = 0;
		// Where one that the provider has placed lies, 0 for any other
		uint64_t heap = 0;
		uint64_t heapOffset = 0;
		uint64_t placedSize = 0;
	};

	struct PlacedRecord
	{
		uint64_t heap = 0;
		uint64_t offset = 0;
		uint64_t size = 0;
		uint32_t generation = 0; // XeFG::Init call that made it
	};

	// A new XeFG::Init. Resources of earlier contexts are never told to us when they go, and their heaps' addresses are
	// used again: overlap is only looked for among resources of the same Init.
	// Inline: tools/XeFgGraphProbe.cpp includes cuda_route.h without linking ProviderDescriptors.cpp.
	inline std::atomic<uint32_t> gProviderGeneration{ 0u };
	inline void BeginProviderInit() noexcept { gProviderGeneration.fetch_add(1u, std::memory_order_acq_rel); }

	using LogFunction = void (*)(const char* stage, const std::string& fields) noexcept;
	void SetLog(LogFunction log) noexcept;

	// True when XEFG_OPTICAL_D3D12_PROBE=1 is set in the environment.
	bool ProbeEnvEnabled() noexcept;
	// True when XEFG_DISPATCH_DUMP=1 is set in the environment (disables W1d hooks).
	bool DispatchDumpEnvEnabled() noexcept;

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
	// Installs hooks on slots 14, 18, 19, 23, 24, 29 via cuda_route ApplyDevice.
	// MUST only be called when W1d or XEFG_OPTICAL_D3D12_PROBE=1 is enabled at startup.
	bool InstallDeviceHooks(ID3D12Device* device, bool w1dEnabled, bool probeEnabled) noexcept;
	bool HooksInstalled() noexcept;

	// Callbacks invoked from cuda_route device vtable hooks (only after original call succeeds).
	void OnCreateShaderResourceView(ID3D12Device* device, ID3D12Resource* resource,
		const D3D12_SHADER_RESOURCE_VIEW_DESC* desc, D3D12_CPU_DESCRIPTOR_HANDLE dest) noexcept;
	void OnCreateUnorderedAccessView(ID3D12Device* device, ID3D12Resource* resource,
		ID3D12Resource* counterResource, const D3D12_UNORDERED_ACCESS_VIEW_DESC* desc,
		D3D12_CPU_DESCRIPTOR_HANDLE dest) noexcept;
	void OnCopyDescriptors(ID3D12Device* device, UINT numDestRanges,
		const D3D12_CPU_DESCRIPTOR_HANDLE* destStarts, const UINT* destSizes,
		UINT numSrcRanges, const D3D12_CPU_DESCRIPTOR_HANDLE* srcStarts, const UINT* srcSizes,
		D3D12_DESCRIPTOR_HEAP_TYPE heapType) noexcept;
	void OnCopyDescriptorsSimple(ID3D12Device* device, UINT numDescriptors,
		D3D12_CPU_DESCRIPTOR_HANDLE destStart, D3D12_CPU_DESCRIPTOR_HANDLE srcStart,
		D3D12_DESCRIPTOR_HEAP_TYPE heapType) noexcept;
	void OnCreatePlacedResource(ID3D12Device* device, ID3D12Heap* heap, UINT64 heapOffset,
		const D3D12_RESOURCE_DESC* desc, ID3D12Resource* created) noexcept;

	// Places of this mod's own after XeFG's in its shader visible heap, which is made that much larger: first those for the shown pictures of a
	// pair, then those for the game's output of one frame, then those of AcoCompose.h. The GPU still reads the last ones, so there are enough for a
	// dozen pairs at 6x
	inline constexpr uint32_t kShownDescriptors = 64u;
	inline constexpr uint32_t kOutputDescriptors = 64u;
	inline constexpr uint32_t kComposeDescriptors = 8u;
	inline constexpr uint32_t kOwnDescriptors = kShownDescriptors + kOutputDescriptors + kComposeDescriptors;
	void OnLargerDescriptorHeap(IUnknown* heap, uint32_t ownFrom) noexcept;
	// One of them. False: this heap has none, as the game's or one from before the hooks
	bool OwnDescriptor(ID3D12Device* device, ID3D12DescriptorHeap* heap, uint32_t index,
		D3D12_CPU_DESCRIPTOR_HANDLE& cpu, D3D12_GPU_DESCRIPTOR_HANDLE& gpu) noexcept;

	// Resolve GPU descriptor handle using the currently bound CBV_SRV_UAV heap (or fallback heap).
	bool ResolveGpuHandle(ID3D12Device* device, ID3D12DescriptorHeap* heap,
		D3D12_GPU_DESCRIPTOR_HANDLE gpuHandle, uint32_t descriptorOffset,
		OpticalD3d12Policy::D3d12DescriptorInfo& out) noexcept;

	// Resolve a tracked CPU descriptor handle directly (fallback for ClearUnorderedAccessViewUint).
	bool ResolveCpuHandle(D3D12_CPU_DESCRIPTOR_HANDLE cpuHandle,
		OpticalD3d12Policy::D3d12DescriptorInfo& out) noexcept;

	// Check if a provider-created placed resource overlaps any other tracked XeFG placed resource.
	bool HasPlacedOverlap(uint64_t resourcePtr) noexcept;
#endif

	void ResetTracking() noexcept;

} // namespace xefg_provider_desc
