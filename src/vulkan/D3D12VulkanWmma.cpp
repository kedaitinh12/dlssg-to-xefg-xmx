// D3D12 -> Vulkan VK_KHR_cooperative_matrix (hardware WMMA INT8) bridge for AMD RDNA 4 / RDNA 3.
// See D3D12VulkanWmma.h for the architecture overview.
#include "../D3D12VulkanWmma.h"
#include "../FenceStatus.h"
#include "../BridgeFaultTest.h"
#include "../StallWatchdog.h"
#include <dxgi1_4.h>

#include "../FrameGenerator.h"
#include "../Log.h"
#include "../ShutdownAdmission.h"
#include "../FineFlow.h"
#include "../Plugin.h"
#include "../MfgPort/Cuda/cuda_layers.h"
#include "../MfgPort/Cuda/cuda_route.h"
#include "../MfgKernels.h"
#include "../VulkanPrograms.h"
#include "../XeFG.h"
#include "xvk.h"
#include "DxilSpirv.h"
#include "VulkanCoopMat.h"
#include "VulkanHost.h"
#include "VulkanPolicy.h"
#include "../WineCompat.h"

#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <thread>
#include <unordered_map>
#include <vector>

namespace D3D12VulkanWmma
{
namespace
{
using Microsoft::WRL::ComPtr;

constexpr uint32_t kRingSize = 8;
constexpr uint32_t kLayerBenchQueriesPerSlot = 2u * xvk::CoopMatrixLayerTimestamps::kMaxPairs;
constexpr uint32_t kPassBenchQueriesPerSlot = 2u * xvk::PassTimestamps::kMaxPairs;
constexpr uint32_t kMaxFrames = FrameGenerator::MaxFrames;
constexpr int kExecuteCommandListsSlot = 10;

HMODULE SelfModule() noexcept
{
	HMODULE mod = nullptr;
	GetModuleHandleExW(
		GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
		reinterpret_cast<LPCWSTR>(&SelfModule), &mod);
	return mod;
}

HMODULE ModuleOfAddress(const void* addr) noexcept
{
	if (!addr)
		return nullptr;
	HMODULE mod = nullptr;
	if (!GetModuleHandleExW(
			GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
			reinterpret_cast<LPCWSTR>(addr), &mod))
		return nullptr;
	return mod;
}

// Stability safeguard: bypasses third-party vulkan-1.dll Detours hooks (e.g. OptiScaler Vulkan_wDx12 /
// CommandBufferStateTracker) on the private D3D12->Vulkan WMMA compute device after verifying via
// VulkanPolicy::ShouldEnableDirectIcdBypass that VkDevice is directly backed by a known GPU ICD
// (no handle-wrapping Vulkan layer).
struct DirectIcdResolver
{
	VkDevice device = VK_NULL_HANDLE;
	PFN_vkGetDeviceProcAddr loaderGdpa = nullptr;
	PFN_vkGetDeviceProcAddr icdGdpa = nullptr;
	HMODULE icdModule = nullptr;
	uint32_t bypassedCount = 0;
	std::string icdName;

	void Reset() noexcept
	{
		device = VK_NULL_HANDLE;
		loaderGdpa = nullptr;
		icdGdpa = nullptr;
		icdModule = nullptr;
		bypassedCount = 0;
		icdName.clear();
	}

	bool Init(VkDevice dev, PFN_vkGetDeviceProcAddr gdpa, bool allowBypass)
	{
		Reset();
		device = dev;
		loaderGdpa = gdpa;
		if (!allowBypass || !dev || !gdpa)
			return false;

		const PFN_vkVoidFunction probeFn = gdpa(dev, "vkGetImageMemoryRequirements");
		if (!probeFn)
			return false;

		HMODULE probeMod = ModuleOfAddress(reinterpret_cast<const void*>(probeFn));
		if (!probeMod)
			return false;

		wchar_t pathBuf[MAX_PATH]{};
		const DWORD pathLen = GetModuleFileNameW(probeMod, pathBuf, MAX_PATH);
		if (pathLen == 0 || pathLen >= MAX_PATH)
			return false;

		const std::wstring_view pathView(pathBuf, pathLen);
		if (!VulkanPolicy::IsKnownVulkanIcdName(pathView))
			return false;

		const auto icdGipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
			GetProcAddress(probeMod, "vk_icdGetInstanceProcAddr"));
		if (!icdGipa)
			return false;

		const auto candGdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(
			icdGipa(VK_NULL_HANDLE, "vkGetDeviceProcAddr"));
		HMODULE candGdpaMod = candGdpa ? ModuleOfAddress(reinterpret_cast<const void*>(candGdpa)) : nullptr;
		const PFN_vkVoidFunction icdProbeFn =
			(candGdpa && candGdpaMod == probeMod) ? candGdpa(dev, "vkGetImageMemoryRequirements") : nullptr;

		VulkanPolicy::DirectIcdInitProbe probe{};
		probe.allowBypass = allowBypass;
		probe.loaderProbeFn = reinterpret_cast<const void*>(probeFn);
		probe.probeModule = static_cast<const void*>(probeMod);
		probe.probeModulePath = pathView;
		probe.icdGdpaFn = reinterpret_cast<const void*>(candGdpa);
		probe.icdGdpaModule = static_cast<const void*>(candGdpaMod);
		probe.icdProbeFn = reinterpret_cast<const void*>(icdProbeFn);
		if (!VulkanPolicy::ShouldEnableDirectIcdBypass(probe))
			return false;

		icdModule = probeMod;
		icdGdpa = candGdpa;
		const size_t slash = pathView.find_last_of(L"\\/");
		const std::wstring_view leaf = (slash == std::wstring_view::npos) ? pathView : pathView.substr(slash + 1);
		icdName.reserve(leaf.size());
		for (wchar_t ch : leaf)
			icdName.push_back((ch >= 32 && ch < 127) ? static_cast<char>(ch) : '?');
		return true;
	}

	PFN_vkVoidFunction Resolve(const char* name) noexcept
	{
		PFN_vkVoidFunction loaderFn = (loaderGdpa && device && name) ? loaderGdpa(device, name) : nullptr;
		if (!icdGdpa || !icdModule || !name || !VulkanPolicy::ShouldBypassWmmaDeviceProc(name))
			return loaderFn;
		HMODULE loaderMod = loaderFn ? ModuleOfAddress(reinterpret_cast<const void*>(loaderFn)) : nullptr;
		if (loaderFn && loaderMod == icdModule)
			return loaderFn;
		PFN_vkVoidFunction directFn = icdGdpa(device, name);
		HMODULE directMod = directFn ? ModuleOfAddress(reinterpret_cast<const void*>(directFn)) : nullptr;
		if (VulkanPolicy::ShouldUseDirectIcdProc(
				name,
				reinterpret_cast<const void*>(loaderFn),
				static_cast<const void*>(loaderMod),
				reinterpret_cast<const void*>(directFn),
				static_cast<const void*>(directMod),
				static_cast<const void*>(icdModule)))
		{
			++bypassedCount;
			return directFn;
		}
		return loaderFn;
	}

	static PFN_vkVoidFunction VKAPI_PTR DeviceProcOverride(void* user, const char* name)
	{
		auto* self = static_cast<DirectIcdResolver*>(user);
		return self ? self->Resolve(name) : nullptr;
	}
};

std::wstring EnvString(const wchar_t* name)
{
	wchar_t value[64]{};
	const DWORD len = GetEnvironmentVariableW(name, value, static_cast<DWORD>(std::size(value)));
	return (len && len < std::size(value)) ? std::wstring(value, len) : std::wstring();
}

VkFormat DxgiToVkFormat(DXGI_FORMAT fmt) noexcept
{
	switch (fmt)
	{
	case DXGI_FORMAT_R8G8B8A8_UNORM:
	case DXGI_FORMAT_R8G8B8A8_TYPELESS:
		return VK_FORMAT_R8G8B8A8_UNORM;
	case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
		return VK_FORMAT_R8G8B8A8_SRGB;
	case DXGI_FORMAT_B8G8R8A8_UNORM:
	case DXGI_FORMAT_B8G8R8A8_TYPELESS:
		return VK_FORMAT_B8G8R8A8_UNORM;
	case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
		return VK_FORMAT_B8G8R8A8_SRGB;
	case DXGI_FORMAT_R10G10B10A2_UNORM:
	case DXGI_FORMAT_R10G10B10A2_TYPELESS:
		return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
	case DXGI_FORMAT_R16G16B16A16_FLOAT:
	case DXGI_FORMAT_R16G16B16A16_TYPELESS:
		return VK_FORMAT_R16G16B16A16_SFLOAT;
	case DXGI_FORMAT_R11G11B10_FLOAT:
		return VK_FORMAT_B10G11R11_UFLOAT_PACK32;
	case DXGI_FORMAT_R32_FLOAT:
	case DXGI_FORMAT_R32_TYPELESS:
		return VK_FORMAT_R32_SFLOAT;
	case DXGI_FORMAT_R16_FLOAT:
		return VK_FORMAT_R16_SFLOAT;
	case DXGI_FORMAT_R16_UNORM:
	case DXGI_FORMAT_R16_TYPELESS:
		return VK_FORMAT_R16_UNORM;
	case DXGI_FORMAT_R16G16_FLOAT:
	case DXGI_FORMAT_R16G16_TYPELESS:
		return VK_FORMAT_R16G16_SFLOAT;
	case DXGI_FORMAT_R16G16_SNORM:
		return VK_FORMAT_R16G16_SNORM;
	case DXGI_FORMAT_R16G16_UNORM:
		return VK_FORMAT_R16G16_UNORM;
	case DXGI_FORMAT_R16G16B16A16_UNORM:
		return VK_FORMAT_R16G16B16A16_UNORM;
	case DXGI_FORMAT_R32_UINT:
		return VK_FORMAT_R32_UINT;
	case DXGI_FORMAT_R16_UINT:
		return VK_FORMAT_R16_UINT;
	case DXGI_FORMAT_R32G32_FLOAT:
	case DXGI_FORMAT_R32G32_TYPELESS:
		return VK_FORMAT_R32G32_SFLOAT;
	case DXGI_FORMAT_R32G32B32A32_FLOAT:
	case DXGI_FORMAT_R32G32B32A32_TYPELESS:
		return VK_FORMAT_R32G32B32A32_SFLOAT;
	default:
		return VK_FORMAT_UNDEFINED;
	}
}

struct SharedImport
{
	VkImage vkImage = VK_NULL_HANDLE;
	VkDeviceMemory vkMemory = VK_NULL_HANDLE;
	ComPtr<ID3D12Resource> xvkResource;
	// Retain the backing D3D12 shared resource until Vulkan image/memory are destroyed
	// so D3D12 can never unmap the shared GPU VA while an in-flight Vulkan WMMA batch reads it.
	ComPtr<ID3D12Resource> d3dResource;
	VkFormat format = VK_FORMAT_UNDEFINED;
	uint32_t width = 0;
	uint32_t height = 0;
	uint64_t allocBytes = 0;
	bool deviceLocal = false;
	bool isOutput = false;
	bool zeroCopy = false;
	bool evicted = false;
};

struct OutputCopy
{
	ComPtr<ID3D12Resource> sharedOutput;
	ComPtr<ID3D12Resource> gameOutput;
	D3D12_RESOURCE_STATES outputState = D3D12_RESOURCE_STATE_COMMON;
};

struct PendingBatch
{
	ID3D12GraphicsCommandList* cmdList = nullptr;
	ContextSettings settings{};
	ComPtr<ID3D12Resource> prevBackbuffer, prevHudless, prevDepth, prevMvecs;
	ComPtr<ID3D12Resource> nextBackbuffer, nextHudless, nextDepth, nextMvecs;
	xefgd_frame_t prevData{};
	xefgd_frame_t nextData{};
	ComPtr<ID3D12Resource> sharedOutputs[kMaxFrames];
	xefgd_2d_t outputBases[kMaxFrames]{};
	uint32_t frameCount = 1;
	std::vector<OutputCopy> copies;
	ComPtr<ID3D12Resource> directFirstGameOutput;
	D3D12_RESOURCE_STATES directFirstOutputState = D3D12_RESOURCE_STATE_COMMON;
	ComPtr<ID3D12Resource> fallbackRealFrame;
	D3D12_RESOURCE_STATES fallbackRealFrameState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
	// Holds shared ownership of every Vulkan SharedImport referenced by the pre-recorded command buffer
	// across both out-of-pending race windows (post-record/pre-push and post-pop/pre-submit).
	std::vector<std::shared_ptr<SharedImport>> keptImports;
	bool preRecorded = false;
	bool anyOutputCopy = false;
	uint32_t vkSlot = 0;
	uint64_t vkSlotToken = 0;
	uint64_t contextEpoch = 0;
};

struct ParkedPostCopyAlloc
{
	ComPtr<ID3D12CommandAllocator> alloc;
	ComPtr<ID3D12CommandQueue> queue;
	ComPtr<ID3D12Fence> fence;
	uint64_t doneValue = 0;
	bool signalPending = false;
	std::vector<ComPtr<ID3D12Resource>> resources;
	std::vector<std::shared_ptr<SharedImport>> imports;
};

struct PostCopyRing
{
	ComPtr<ID3D12CommandAllocator> alloc[kRingSize];
	ComPtr<ID3D12GraphicsCommandList> list[kRingSize];
	ComPtr<ID3D12CommandAllocator> preTsAlloc[kRingSize];
	ComPtr<ID3D12GraphicsCommandList> preTsList[kRingSize];
	ComPtr<ID3D12QueryHeap> tsHeap;
	ComPtr<ID3D12Resource> tsReadback;
	const uint64_t* tsMapped = nullptr;
	bool tsPending[kRingSize]{};
	uint32_t tsFrames[kRingSize]{};
	bool tsReady = false;
	bool tsAttempted = false;
	ComPtr<ID3D12CommandQueue> slotQueue[kRingSize];
	ComPtr<ID3D12Fence> slotFence[kRingSize];
	uint64_t doneFence[kRingSize]{};
	bool slotSignalPending[kRingSize]{};
	std::vector<ComPtr<ID3D12Resource>> slotResources[kRingSize];
	std::vector<std::shared_ptr<SharedImport>> slotImports[kRingSize];
	std::vector<ParkedPostCopyAlloc> parkedAllocs; // busy allocators parked with their owning queue + private fence + copy resources/imports
	uint32_t cursor = 0;
	bool ready = false;
};

#define BRIDGE_VK_DEV_FNS(X)                     \
	X(vkDestroyDevice)                           \
	X(vkGetDeviceQueue)                          \
	X(vkCreateCommandPool)                       \
	X(vkDestroyCommandPool)                      \
	X(vkAllocateCommandBuffers)                  \
	X(vkResetCommandBuffer)                      \
	X(vkBeginCommandBuffer)                      \
	X(vkEndCommandBuffer)                        \
	X(vkQueueSubmit2)                            \
	X(vkCreateImage)                             \
	X(vkDestroyImage)                            \
	X(vkGetImageMemoryRequirements)              \
	X(vkAllocateMemory)                          \
	X(vkFreeMemory)                              \
	X(vkBindImageMemory)                         \
	X(vkGetMemoryWin32HandlePropertiesKHR)       \
	X(vkCreateSemaphore)                         \
	X(vkDestroySemaphore)                        \
	X(vkImportSemaphoreWin32HandleKHR)           \
	X(vkWaitSemaphores)                          \
	X(vkGetSemaphoreCounterValue)                \
	X(vkCreateFence)                             \
	X(vkDestroyFence)                            \
	X(vkWaitForFences)                           \
	X(vkCmdCopyImage)                            \
	X(vkCmdPipelineBarrier)

struct Bridge
{
	std::mutex mutex;
	std::mutex reasonMutex;
	std::atomic<bool> active{ false };
	bool attempted = false;
	std::string reason = "not_attempted";

	// D3D12 side
	ComPtr<ID3D12Device> d3dDevice;
	ComPtr<ID3D12Device> nativeD3DDevice;
	ComPtr<ID3D12Fence> sharedFence;
	ComPtr<ID3D12Fence> nativeSharedFence;
	HANDLE fenceEvent = nullptr;
	std::atomic<uint64_t> fenceValue{ 0 };
	PostCopyRing directRing;
	PostCopyRing computeRing;
	PostCopyRing nativeDirectRing;
	PostCopyRing nativeComputeRing;
	struct QueueFenceEntry
	{
		ComPtr<ID3D12Fence> fence;
		uint64_t nextValue = 0;
		uint64_t lastSignaled = 0;
	};
	// Dedicated private completion fence per ID3D12CommandQueue so out-of-order Direct vs Compute
	// completion can never mask an in-flight post-copy on another queue.
	std::unordered_map<ID3D12CommandQueue*, QueueFenceEntry> queueFences;

	// Vulkan side
	HMODULE vulkanDll = nullptr;
	PFN_vkGetInstanceProcAddr gipa = nullptr;
	DirectIcdResolver icdResolver;
	VkInstance instance = VK_NULL_HANDLE;
	VkPhysicalDevice physical = VK_NULL_HANDLE;
	VkDevice device = VK_NULL_HANDLE;
	VkQueue queue = VK_NULL_HANDLE;
	uint32_t queueFamily = 0;
	VkPhysicalDeviceMemoryProperties memProps{};
	VkCommandPool cmdPool = VK_NULL_HANDLE;
	VkCommandBuffer cmdBufs[kRingSize]{};
	uint64_t vkSlotDoneFence[kRingSize]{};
	uint64_t vkSlotOwner[kRingSize]{};
	uint64_t nextSlotToken = 1;
	std::atomic<uint64_t> lastSubmittedVkFence{ 0 };
	std::atomic<uint64_t> prevSubmittedVkFence{ 0 };
	std::atomic<uint64_t> lastSignaledBridgeFence{ 0 };
	uint32_t vkCursor = 0;
	VkSemaphore sharedSemaphore = VK_NULL_HANDLE;

	// Optional in-game Vulkan GPU timestamp benchmark (on by default; set XEFG_WMMA_GPU_BENCH=0 to disable).
	PFN_vkCreateQueryPool vkCreateQueryPool = nullptr;
	PFN_vkDestroyQueryPool vkDestroyQueryPool = nullptr;
	PFN_vkCmdResetQueryPool vkCmdResetQueryPool = nullptr;
	PFN_vkCmdWriteTimestamp vkCmdWriteTimestamp = nullptr;
	PFN_vkGetQueryPoolResults vkGetQueryPoolResults = nullptr;
	VkQueryPool gpuBenchPool = VK_NULL_HANDLE;
	float timestampPeriodNs = 0.0f;
	uint32_t timestampValidBits = 0;
	bool gpuBenchSlotPending[kRingSize]{};
	uint32_t gpuBenchSlotFrames[kRingSize]{};
	VulkanPolicy::BatchStrideKind gpuBenchSlotStride[kRingSize]{};
	VulkanPolicy::BatchStrideKind gpuBenchActiveStride = VulkanPolicy::BatchStrideKind::None;
	bool stride5UnavailableWarned = false;
	uint32_t gpuBenchMixedSkipped = 0;
	uint32_t gpuBenchFallbackSkipped = 0;
	std::chrono::steady_clock::time_point gpuBenchSkipLastLogAt{};
	VulkanPolicy::GpuBenchWindow gpuBenchWindow;
	VulkanPolicy::GpuBenchWindow d3d12BridgeBenchWindow;
	// Opt-in per-layer cooperative-matrix timing (XEFG_COOP_MATRIX_LAYER_BENCH=1): its own pool, kLayerBenchQueriesPerSlot
	// queries per ring slot, read back only after the slot's fence has signaled.
	VkQueryPool layerBenchPool = VK_NULL_HANDLE;
	xvk::CoopMatrixLayerTimestamps layerBenchSlot[kRingSize]{};
	bool layerBenchSlotPending[kRingSize]{};
	uint32_t layerBenchSlotFrames[kRingSize]{};
	bool layerBenchFull = false;
	uint64_t layerUsBatchCounter = 0;
	VulkanPolicy::CoopLayerBenchWindow layerBenchWindow;
	VulkanPolicy::CoopLayerUsWindow layerUsWindow;
	// Opt-in per-pass timing of the non-WMMA work XeFG records (XEFG_NON_WMMA_PASS_BENCH=1 or with CoopLayerBench)
	VkQueryPool passBenchPool = VK_NULL_HANDLE;
	xvk::PassTimestamps passBenchSlot[kRingSize]{};
	bool passBenchSlotPending[kRingSize]{};
	uint32_t passBenchSlotFrames[kRingSize]{};
	std::vector<uint64_t> passBenchTs;
	VulkanPolicy::PassBenchWindow passBenchWindow;
	std::atomic<uint64_t> appendSameCmdList{ 0 };
	std::atomic<uint64_t> appendSeparateCmdList{ 0 };
	bool globalPriorityHigh = false;
	bool hasMemoryPriority = false;
	std::string lastFaultStage;

#define BRIDGE_FIELD(name) PFN_##name name = nullptr;
	BRIDGE_VK_DEV_FNS(BRIDGE_FIELD)
#undef BRIDGE_FIELD

	// xvk + XeFG Vulkan context
	ComPtr<ID3D12Device> xvkDevice;
	ComPtr<ID3D12CommandAllocator> xvkAlloc;
	ComPtr<ID3D12GraphicsCommandList> xvkList;
	xefgd_handle_t xefgContext = nullptr;
	ContextSettings contextSettings{};
	uint32_t lastRenderW = 0;
	uint32_t lastRenderH = 0;
	uint32_t lastOutputW = 0;
	uint32_t lastOutputH = 0;
	std::atomic<bool> contextReady{ false };
	ShutdownAdmission hookAdmission;
	std::atomic<bool> initInFlight{ false };
	std::atomic<bool> resetRequested{ false };
	bool contextFailed = false;
	uint32_t contextFailCount = 0;
	std::chrono::steady_clock::time_point contextFailedAt{};
	ContextSettings failedContextSettings{};
	uint32_t tileM = 0;
	uint32_t tileN = 0;
	uint32_t tileK = 0;
	uint32_t coopLayers = 0;

	uint64_t contextEpoch = 1;

	struct RetiredImport
	{
		uint64_t retireFence = 0;
		std::chrono::steady_clock::time_point retireAfter{};
		std::shared_ptr<SharedImport> imp;
	};
	struct RetiredContext
	{
		uint64_t retireFence = 0;
		xefgd_handle_t handle = nullptr;
	};
	struct PendingInitUpload
	{
		VkFence fence = VK_NULL_HANDLE;
		xefgd_handle_t ctx = nullptr;
	};

	// Cached D3D12 -> Vulkan shared imports keyed by ID3D12Resource*
	std::unordered_map<ID3D12Resource*, std::shared_ptr<SharedImport>> imports;
	std::unordered_map<ID3D12Resource*, bool> directOutEligible;
	// Deferred retirement queues for contexts/imports whose 500ms drain timed out (never destroy while GPU may still read them)
	std::vector<RetiredImport> retiredImports;
	std::vector<RetiredContext> retiredContexts;
	std::vector<PendingInitUpload> pendingInitUploads;
	std::atomic<size_t> importCount{ 0 };
	std::atomic<size_t> retiredCount{ 0 };
	std::atomic<uint64_t> directZeroCopyOuts{ 0 };

	// Pending batches keyed by ID3D12GraphicsCommandList*
	std::mutex pendingMutex;
	std::atomic<uint32_t> pendingCount{ 0 };
	std::vector<PendingBatch> pending;

	// Bounded auto-recovery after transient VK_ERROR_DEVICE_LOST / GPU stall while D3D12 stays healthy
	// Requires both cooldown and 8 consecutive clean fallback frames (f5low-fg docs/ROBUSTNESS.md)
	static constexpr uint32_t kMinCleanFallbackFrames = 8u;
	std::atomic<bool> recoveryNeeded{ false };
	std::atomic<bool> recoveryInFlight{ false };
	std::atomic<uint32_t> cleanFallbackFrames{ 0 };
	uint32_t recoveryAttempts = 0;
	std::chrono::steady_clock::time_point lastFaultAt{};

	// Telemetry
	std::atomic<uint64_t> batches{ 0 };
	std::atomic<uint64_t> fallbacks{ 0 };
	std::atomic<uint64_t> staleFallbackBatches{ 0 };
	std::atomic<uint64_t> totalCpuWaitUs{ 0 };
	std::atomic<uint64_t> cpuWaitSamples{ 0 };
	std::atomic<uint64_t> totalSlotWaitUs{ 0 };
	std::atomic<uint64_t> slotWaitSamples{ 0 };
	// v17r13 (Magpie PresentationJobTiming): per-window wait attribution (Deadline vs Capacity vs Resource)
	std::atomic<uint64_t> benchDeadlineWaitUs{ 0 };
	std::atomic<uint64_t> benchDeadlineSamples{ 0 };
	std::atomic<uint64_t> benchCapacityWaitUs{ 0 };
	std::atomic<uint64_t> benchCapacitySamples{ 0 };
	std::atomic<uint64_t> benchResourceWaitUs{ 0 };
	std::atomic<uint64_t> benchResourceSamples{ 0 };
	std::atomic<bool> vramLoggedFirstWindow{ false };
	std::atomic<uint32_t> latestCadenceBaseUs{ 0u };
	VulkanPolicy::BenchRegressionMonitor benchRegressionMonitor{};
	std::atomic<uint64_t> paceTimeouts{ 0 };
	std::atomic<bool> lastSkipCpuPaceWait{ false };
	std::atomic<uint32_t> paceWaitActive{ 0 };
	std::atomic<uint64_t> emaRealFrameUs{ 0 };
	std::chrono::steady_clock::time_point lastScheduleAt{};
};

constexpr uint32_t kMaxRecoveryAttempts = 3u;
constexpr auto kRecoveryCooldown = std::chrono::seconds(5);

// Kept alive for process lifetime (same policy as VulkanRuntime.cpp: never call into a torn-down GPU driver in CRT exit).
Bridge& gBridge = *new Bridge;

VramTelemetry QueryVramTelemetryLocked() noexcept
{
	VramTelemetry vt{};
	vt.vkActive = gBridge.active.load(std::memory_order_acquire) && gBridge.physical != VK_NULL_HANDLE;
	if (vt.vkActive && gBridge.gipa && gBridge.instance)
	{
		struct LocalMemBudgetProps
		{
			VkStructureType sType;
			void* pNext;
			VkDeviceSize heapBudget[VK_MAX_MEMORY_HEAPS];
			VkDeviceSize heapUsage[VK_MAX_MEMORY_HEAPS];
		};
		struct LocalMemProps2
		{
			VkStructureType sType;
			void* pNext;
			VkPhysicalDeviceMemoryProperties memoryProperties;
		};
		using GetMemProps2Fn = void(VKAPI_PTR*)(VkPhysicalDevice, LocalMemProps2*);
		if (const auto getMemProps2 = reinterpret_cast<GetMemProps2Fn>(
			    gBridge.gipa(gBridge.instance, "vkGetPhysicalDeviceMemoryProperties2")))
		{
			constexpr uint32_t kVkMemoryHeapDeviceLocalBit = 0x00000001u;
			LocalMemBudgetProps budget{};
			budget.sType = static_cast<VkStructureType>(1000237000); // VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT
			LocalMemProps2 props2{};
			props2.sType = static_cast<VkStructureType>(1000059006); // VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2
			props2.pNext = &budget;
			getMemProps2(gBridge.physical, &props2);
			const auto& mp = props2.memoryProperties;
			for (uint32_t h = 0; h < mp.memoryHeapCount && h < VK_MAX_MEMORY_HEAPS; ++h)
			{
				if (budget.heapBudget[h] > 0 || budget.heapUsage[h] > 0)
					vt.vkBudgetExt = true;
				if ((mp.memoryHeaps[h].flags & kVkMemoryHeapDeviceLocalBit) != 0)
				{
					vt.vkLocalUsageBytes += budget.heapUsage[h];
					vt.vkLocalBudgetBytes += budget.heapBudget[h];
				}
				else
				{
					vt.vkNonLocalUsageBytes += budget.heapUsage[h];
					vt.vkNonLocalBudgetBytes += budget.heapBudget[h];
				}
			}
		}
	}

	for (const auto& kv : gBridge.imports)
	{
		if (!kv.second) continue;
		if (kv.second->deviceLocal)
			vt.importedLocalBytes += kv.second->allocBytes;
		else
			vt.importedNonLocalBytes += kv.second->allocBytes;
	}

	const auto xs = xvk::QueryAllocStats();
	vt.xvkLocalBytes = xs.deviceLocalBytes;
	vt.xvkNonLocalBytes = xs.nonLocalBytes;
	vt.xvkStagingBytes = xs.stagingBytes;
	return vt;
}

void LogVramSnapshotWithTelemetry(
	ID3D12Device* d3dDevice,
	const char* stage,
	const VramTelemetry& vt,
	uint32_t regGenFrames = 0u,
	double regBatchAvgMs = 0.0,
	double regBestAvgMs = 0.0) noexcept
{
	double dxgiLocalUsageMib = 0.0, dxgiLocalBudgetMib = 0.0;
	double dxgiNonLocalUsageMib = 0.0, dxgiNonLocalBudgetMib = 0.0;
	bool dxgiOk = false;

	if (d3dDevice)
	{
		const LUID luid = d3dDevice->GetAdapterLuid();
		ComPtr<IDXGIFactory4> factory4;
		if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory4))) && factory4)
		{
			ComPtr<IDXGIAdapter3> adapter3;
			if (SUCCEEDED(factory4->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter3))) && adapter3)
			{
				DXGI_QUERY_VIDEO_MEMORY_INFO localInfo{}, nonLocalInfo{};
				if (SUCCEEDED(adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &localInfo)))
				{
					dxgiLocalUsageMib = static_cast<double>(localInfo.CurrentUsage) / (1024.0 * 1024.0);
					dxgiLocalBudgetMib = static_cast<double>(localInfo.Budget) / (1024.0 * 1024.0);
					dxgiOk = true;
				}
				if (SUCCEEDED(adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &nonLocalInfo)))
				{
					dxgiNonLocalUsageMib = static_cast<double>(nonLocalInfo.CurrentUsage) / (1024.0 * 1024.0);
					dxgiNonLocalBudgetMib = static_cast<double>(nonLocalInfo.Budget) / (1024.0 * 1024.0);
				}
			}
		}
	}

	constexpr double kMib = 1024.0 * 1024.0;
	const uint32_t baseUs = gBridge.latestCadenceBaseUs.load(std::memory_order_acquire);
	const double baseMs = baseUs > 0u ? (static_cast<double>(baseUs) * 0.001) : -1.0;
	std::string regSuffix;
	if (regGenFrames > 0u && regBatchAvgMs > 0.0 && regBestAvgMs > 0.0)
	{
		regSuffix = std::format(",\"gen_frames\":{},\"batch_avg_ms\":{:.3f},\"best_batch_avg_ms\":{:.3f}",
			regGenFrames, regBatchAvgMs, regBestAvgMs);
	}
	Log::Info(
		"vram_snapshot \"stage\":\"{}\",\"base_ms\":{:.3f},\"dxgi_ok\":{},\"dxgi_local_mib\":{:.1f},\"dxgi_local_budget_mib\":{:.1f},"
		"\"dxgi_nonlocal_mib\":{:.1f},\"dxgi_nonlocal_budget_mib\":{:.1f},"
		"\"vk_budget_ext\":{},\"vk_local_mib\":{:.1f},\"vk_local_budget_mib\":{:.1f},\"vk_nonlocal_mib\":{:.1f},"
		"\"vk_import_local_mib\":{:.1f},\"vk_import_nonlocal_mib\":{:.1f},"
		"\"vk_xvk_local_mib\":{:.1f},\"vk_xvk_nonlocal_mib\":{:.1f},\"vk_staging_mib\":{:.1f}{}",
		stage ? stage : "unknown", baseMs, dxgiOk ? "true" : "false",
		dxgiLocalUsageMib, dxgiLocalBudgetMib, dxgiNonLocalUsageMib, dxgiNonLocalBudgetMib,
		vt.vkBudgetExt ? "true" : "false",
		static_cast<double>(vt.vkLocalUsageBytes) / kMib,
		static_cast<double>(vt.vkLocalBudgetBytes) / kMib,
		static_cast<double>(vt.vkNonLocalUsageBytes) / kMib,
		static_cast<double>(vt.importedLocalBytes) / kMib,
		static_cast<double>(vt.importedNonLocalBytes) / kMib,
		static_cast<double>(vt.xvkLocalBytes) / kMib,
		static_cast<double>(vt.xvkNonLocalBytes) / kMib,
		static_cast<double>(vt.xvkStagingBytes) / kMib,
		regSuffix);
}

// ---- ID3D12CommandQueue::ExecuteCommandLists vtable hook ----------------------------------------------
using ExecuteCommandListsFn = void (STDMETHODCALLTYPE*)(ID3D12CommandQueue*, UINT, ID3D12CommandList* const*);

struct QueueHookEntry
{
	void** vtable = nullptr;
	ExecuteCommandListsFn original = nullptr;
};

std::mutex gQueueHookMutex;
std::array<QueueHookEntry, 8> gQueueHooks{};
std::atomic<size_t> gQueueHookCount{ 0 };

VulkanPolicy::QueueHookLookupResult<ExecuteCommandListsFn> FindOriginalExecute(ID3D12CommandQueue* queue) noexcept
{
	void** vt = queue ? *reinterpret_cast<void***>(queue) : nullptr;
	const size_t n = gQueueHookCount.load(std::memory_order_acquire);
	return VulkanPolicy::ResolveQueueHookOriginal(gQueueHooks.data(), n, vt);
}

bool PatchQueueVtable(ID3D12CommandQueue* queue, ExecuteCommandListsFn hookFn) noexcept
{
	if (!queue)
		return false;
	void** vt = *reinterpret_cast<void***>(queue);
	if (!vt || !vt[kExecuteCommandListsSlot])
		return false;

	std::lock_guard lock(gQueueHookMutex);
	const size_t n = gQueueHookCount.load(std::memory_order_relaxed);
	for (size_t i = 0; i < n; ++i)
	{
		if (gQueueHooks[i].vtable == vt)
			return true;
	}
	if (n >= gQueueHooks.size())
		return false;

	void* orig = vt[kExecuteCommandListsSlot];
	if (orig == reinterpret_cast<void*>(hookFn))
		return true;

	// Publish the original pointer before patching the vtable slot so concurrent ExecuteCommandLists callers
	// on other threads never observe a null FindOriginalExecute result and drop GPU work.
	gQueueHooks[n] = { vt, reinterpret_cast<ExecuteCommandListsFn>(orig) };
	gQueueHookCount.store(n + 1, std::memory_order_release);

	{
		static const bool pinned = []() noexcept {
			HMODULE selfMod = nullptr;
			return GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
				reinterpret_cast<LPCWSTR>(&gQueueHooks), &selfMod) != 0;
		}();
		(void)pinned;
	}
	DWORD oldProtect = 0;
	if (!VirtualProtect(&vt[kExecuteCommandListsSlot], sizeof(void*), PAGE_EXECUTE_READWRITE, &oldProtect))
	{
		gQueueHookCount.store(n, std::memory_order_release);
		return false;
	}

	InterlockedExchangePointer(&vt[kExecuteCommandListsSlot], reinterpret_cast<void*>(hookFn));
	DWORD ignored = 0;
	VirtualProtect(&vt[kExecuteCommandListsSlot], sizeof(void*), oldProtect, &ignored);
	return true;
}

// Forward declaration
bool SameContextSettings(const ContextSettings& a, const ContextSettings& b) noexcept
{
	return a.width == b.width &&
		a.height == b.height &&
		a.format == b.format &&
		a.initFlags == b.initFlags &&
		a.uiMode == b.uiMode &&
		a.model == b.model;
}

void SubmitBatchOnQueue(ID3D12CommandQueue* queue, ExecuteCommandListsFn origExec, PendingBatch& batch) noexcept;

void STDMETHODCALLTYPE HookExecuteCommandLists(
	ID3D12CommandQueue* self, UINT numCommandLists, ID3D12CommandList* const* ppCommandLists)
{
	const auto resolved = FindOriginalExecute(self);
	ExecuteCommandListsFn orig = resolved.fn;
	if (!orig)
		return;
	if (resolved.usedFallback)
	{
		static std::atomic<bool> sWarnedVtableFallback{ false };
		if (!sWarnedVtableFallback.exchange(true, std::memory_order_relaxed))
			Log::Warn("D3D12->Vulkan WMMA bridge: ExecuteCommandLists called on unrecognized vtable (overlay/ReShade copy); forwarding via primary original hook");
	}

	if (gBridge.pendingCount.load(std::memory_order_acquire) == 0 || !numCommandLists || !ppCommandLists)
	{
		orig(self, numCommandLists, ppCommandLists);
		return;
	}
	ShutdownAdmission::Guard hookGuard(gBridge.hookAdmission);
	if (!hookGuard)
	{
		orig(self, numCommandLists, ppCommandLists);
		return;
	}

	std::vector<PendingBatch> matched;
	{
		std::lock_guard lock(gBridge.pendingMutex);
		if (!gBridge.pending.empty())
		{
			for (UINT i = 0; i < numCommandLists; ++i)
			{
				for (auto it = gBridge.pending.begin(); it != gBridge.pending.end();)
				{
					if (static_cast<ID3D12CommandList*>(it->cmdList) == ppCommandLists[i])
					{
						matched.push_back(std::move(*it));
						it = gBridge.pending.erase(it);
					}
					else
					{
						++it;
					}
				}
			}
			gBridge.pendingCount.store(static_cast<uint32_t>(gBridge.pending.size()), std::memory_order_release);
		}
	}

	// Execute the game's command list(s) first so CaptureRealFrame copies land in our shared D3D12 input textures.
	orig(self, numCommandLists, ppCommandLists);

	for (auto& batch : matched)
		SubmitBatchOnQueue(self, orig, batch);
}

bool EnsurePostCopyRing(ID3D12Device* dev, D3D12_COMMAND_LIST_TYPE type, PostCopyRing& ring) noexcept
{
	if (ring.ready)
		return true;

	for (uint32_t i = 0; i < kRingSize; ++i)
	{
		if (FAILED(dev->CreateCommandAllocator(type, IID_PPV_ARGS(&ring.alloc[i]))))
			return false;
		if (FAILED(dev->CreateCommandList(0, type, ring.alloc[i].Get(), nullptr, IID_PPV_ARGS(&ring.list[i]))))
			return false;
		ring.list[i]->Close();
		ring.doneFence[i] = 0;
	}
	ring.cursor = 0;
	ring.ready = true;
	return true;
}

bool EnsurePostCopyTimestampResources(ID3D12Device* dev, D3D12_COMMAND_LIST_TYPE type, PostCopyRing& ring) noexcept
{
	if (ring.tsReady)
		return true;
	if (ring.tsAttempted || !dev)
		return false;
	ring.tsAttempted = true;

	D3D12_QUERY_HEAP_DESC qDesc{};
	qDesc.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
	qDesc.Count = kRingSize * 2u;
	if (FAILED(dev->CreateQueryHeap(&qDesc, IID_PPV_ARGS(&ring.tsHeap))) || !ring.tsHeap)
		return false;

	D3D12_HEAP_PROPERTIES rbHeap{ D3D12_HEAP_TYPE_READBACK };
	D3D12_RESOURCE_DESC rbDesc{};
	rbDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
	rbDesc.Width = static_cast<UINT64>(kRingSize) * 2u * sizeof(uint64_t);
	rbDesc.Height = 1;
	rbDesc.DepthOrArraySize = 1;
	rbDesc.MipLevels = 1;
	rbDesc.SampleDesc.Count = 1;
	rbDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
	if (FAILED(dev->CreateCommittedResource(&rbHeap, D3D12_HEAP_FLAG_NONE, &rbDesc,
			D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&ring.tsReadback))) || !ring.tsReadback)
	{
		ring.tsHeap.Reset();
		return false;
	}
	void* mapped = nullptr;
	const D3D12_RANGE readRange{ 0, static_cast<SIZE_T>(rbDesc.Width) };
	if (FAILED(ring.tsReadback->Map(0, &readRange, &mapped)) || !mapped)
	{
		ring.tsReadback.Reset();
		ring.tsHeap.Reset();
		return false;
	}
	ring.tsMapped = static_cast<const uint64_t*>(mapped);

	for (uint32_t i = 0; i < kRingSize; ++i)
	{
		if (FAILED(dev->CreateCommandAllocator(type, IID_PPV_ARGS(&ring.preTsAlloc[i]))) ||
			FAILED(dev->CreateCommandList(0, type, ring.preTsAlloc[i].Get(), nullptr, IID_PPV_ARGS(&ring.preTsList[i]))) ||
			FAILED(ring.preTsList[i]->Close()))
		{
			for (uint32_t j = 0; j <= i; ++j)
			{
				ring.preTsList[j].Reset();
				ring.preTsAlloc[j].Reset();
			}
			const D3D12_RANGE zeroRange{ 0, 0 };
			ring.tsReadback->Unmap(0, &zeroRange);
			ring.tsMapped = nullptr;
			ring.tsReadback.Reset();
			ring.tsHeap.Reset();
			return false;
		}
	}
	ring.tsReady = true;
	return true;
}

bool WaitFenceCpu(ID3D12Fence* fence, HANDLE ev, uint64_t target, DWORD timeoutMs = 500u) noexcept
{
	if (!target || !fence)
		return true;
	const auto st0 = xefg_fence::ClassifyFenceDone(fence->GetCompletedValue(), target);
	if (st0 == xefg_fence::FenceState::Completed)
		return true;
	// Used to retire slots and drain at teardown: after device removal nothing is in flight.
	if (st0 == xefg_fence::FenceState::DeviceRemoved)
		return true;
	if (SUCCEEDED(fence->SetEventOnCompletion(target, ev)))
	{
		WaitForSingleObject(ev, timeoutMs);
		return xefg_fence::IsFenceSafeToRetire(fence->GetCompletedValue(), target);
	}
	return false;
}

// Bounded timeline-semaphore drain (replaces unbounded vkQueueWaitIdle so a stalled queue can never freeze the game).
bool DrainVulkanQueueLocked(uint64_t timeoutNs, bool* outDeviceLost = nullptr) noexcept
{
	if (outDeviceLost)
		*outDeviceLost = false;

	// 1) Drain any timed-out XeFG::Init weight-upload submissions (private VkFence separate from timeline semaphore).
	if (!gBridge.pendingInitUploads.empty() && gBridge.device && gBridge.vkWaitForFences)
	{
		auto it = gBridge.pendingInitUploads.begin();
		while (it != gBridge.pendingInitUploads.end())
		{
			if (it->fence)
			{
				const VkResult fres = gBridge.vkWaitForFences(gBridge.device, 1, &it->fence, VK_TRUE, timeoutNs);
				if (fres == VK_ERROR_DEVICE_LOST)
				{
					if (outDeviceLost)
						*outDeviceLost = true;
					return false;
				}
				if (fres != VK_SUCCESS)
					return false;
				if (gBridge.vkDestroyFence)
					gBridge.vkDestroyFence(gBridge.device, it->fence, nullptr);
			}
			if (it->ctx)
				XeFG::Destroy(it->ctx);
			it = gBridge.pendingInitUploads.erase(it);
		}
	}

	// 2) Drain both Vulkan batch submissions and any later D3D12 PostCopyRing fence on the shared timeline semaphore.
	const uint64_t target = std::max(
		gBridge.lastSubmittedVkFence.load(std::memory_order_acquire),
		gBridge.lastSignaledBridgeFence.load(std::memory_order_acquire));
	if (!target || !gBridge.device || !gBridge.sharedSemaphore || !gBridge.vkWaitSemaphores)
		return true;
	VkSemaphoreWaitInfo waitInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO };
	waitInfo.semaphoreCount = 1;
	waitInfo.pSemaphores = &gBridge.sharedSemaphore;
	waitInfo.pValues = &target;
	const VkResult res = gBridge.vkWaitSemaphores(gBridge.device, &waitInfo, timeoutNs);
	if (res == VK_ERROR_DEVICE_LOST && outDeviceLost)
		*outDeviceLost = true;
	return res == VK_SUCCESS;
}

uint32_t FindMemoryType(const VkPhysicalDeviceMemoryProperties& props, uint32_t typeBits, VkMemoryPropertyFlags required) noexcept
{
	for (uint32_t i = 0; i < props.memoryTypeCount; ++i)
	{
		if ((typeBits & (1u << i)) && (props.memoryTypes[i].propertyFlags & required) == required)
			return i;
	}
	for (uint32_t i = 0; i < props.memoryTypeCount; ++i)
	{
		if (typeBits & (1u << i))
			return i;
	}
	return UINT32_MAX;
}

Bridge::QueueFenceEntry* EnsureQueueFenceLocked(ID3D12CommandQueue* queue, ID3D12Device* ringDev) noexcept
{
	if (!queue || !ringDev)
		return nullptr;
	auto it = gBridge.queueFences.find(queue);
	if (it != gBridge.queueFences.end() && it->second.fence)
		return &it->second;
	Bridge::QueueFenceEntry entry{};
	if (FAILED(ringDev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&entry.fence))) || !entry.fence)
		return nullptr;
	auto [inserted, _] = gBridge.queueFences.emplace(queue, std::move(entry));
	return &inserted->second;
}

// If a private per-queue Signal() failed after origExec(), retry signaling a fresh milestone on that exact queue.
// Returns true only when a valid per-queue fence milestone is established (never falls back to the shared fence).
bool RetryPendingQueueSignalLocked(ID3D12CommandQueue* queue, ID3D12Fence* fence, uint64_t& doneValue, bool& signalPending) noexcept
{
	if (!signalPending)
		return true;
	if (!queue || !fence)
		return false;
	uint64_t qVal = doneValue + 1u;
	if (auto it = gBridge.queueFences.find(queue); it != gBridge.queueFences.end())
		qVal = ++it->second.nextValue;
	if (SUCCEEDED(queue->Signal(fence, qVal)))
	{
		doneValue = qVal;
		signalPending = false;
		if (auto it = gBridge.queueFences.find(queue); it != gBridge.queueFences.end() && qVal > it->second.lastSignaled)
			it->second.lastSignaled = qVal;
		return true;
	}
	return false;
}

bool WaitSlotOrParkedReadyLocked(ID3D12CommandQueue* queue, ID3D12Fence* fence, uint64_t& doneValue, bool& signalPending, uint32_t timeoutMs) noexcept
{
	if (signalPending)
	{
		if (!RetryPendingQueueSignalLocked(queue, fence, doneValue, signalPending))
			return false;
	}
	if (!fence || doneValue == 0)
		return true;
	return WaitFenceCpu(fence, gBridge.fenceEvent, doneValue, timeoutMs);
}

void ReapCompletedParkedAllocsLocked(PostCopyRing& ring) noexcept
{
	// Non-blocking release of slot copy resources/imports once their owning queue's private fence completes.
	for (uint32_t i = 0; i < kRingSize; ++i)
	{
		if (ring.slotResources[i].empty() && ring.slotImports[i].empty())
			continue;
		if (ring.slotSignalPending[i] &&
			!RetryPendingQueueSignalLocked(ring.slotQueue[i].Get(), ring.slotFence[i].Get(), ring.doneFence[i], ring.slotSignalPending[i]))
			continue;
		if (!ring.slotSignalPending[i] && (!ring.slotFence[i] || ring.doneFence[i] == 0 || ring.slotFence[i]->GetCompletedValue() >= ring.doneFence[i]))
		{
			ring.slotResources[i].clear();
			ring.slotImports[i].clear();
		}
	}
	for (auto it = ring.parkedAllocs.begin(); it != ring.parkedAllocs.end();)
	{
		if (it->signalPending && !RetryPendingQueueSignalLocked(it->queue.Get(), it->fence.Get(), it->doneValue, it->signalPending))
		{
			++it;
			continue;
		}
		if (!it->signalPending && (!it->fence || it->doneValue == 0 || it->fence->GetCompletedValue() >= it->doneValue))
			it = ring.parkedAllocs.erase(it);
		else
			++it;
	}
}

void ReapAllCompletedPostCopyRingsLocked() noexcept
{
	ReapCompletedParkedAllocsLocked(gBridge.directRing);
	ReapCompletedParkedAllocsLocked(gBridge.computeRing);
	ReapCompletedParkedAllocsLocked(gBridge.nativeDirectRing);
	ReapCompletedParkedAllocsLocked(gBridge.nativeComputeRing);
}

bool DrainPostCopyRingLocked(PostCopyRing& ring, uint32_t timeoutMs) noexcept
{
	for (uint32_t i = 0; i < kRingSize; ++i)
	{
		if (ring.slotSignalPending[i] || (ring.slotFence[i] && ring.doneFence[i]))
		{
			if (!WaitSlotOrParkedReadyLocked(ring.slotQueue[i].Get(), ring.slotFence[i].Get(),
				ring.doneFence[i], ring.slotSignalPending[i], timeoutMs))
				return false;
		}
		ring.slotResources[i].clear();
		ring.slotImports[i].clear();
	}
	for (auto it = ring.parkedAllocs.begin(); it != ring.parkedAllocs.end();)
	{
		if (it->signalPending || (it->fence && it->doneValue))
		{
			if (!WaitSlotOrParkedReadyLocked(it->queue.Get(), it->fence.Get(),
				it->doneValue, it->signalPending, timeoutMs))
				return false;
		}
		it = ring.parkedAllocs.erase(it);
	}
	return true;
}

void ResetPostCopyRing(PostCopyRing& ring) noexcept
{
	if (ring.tsReadback && ring.tsMapped)
	{
		const D3D12_RANGE zeroRange{ 0, 0 };
		ring.tsReadback->Unmap(0, &zeroRange);
	}
	ring.tsMapped = nullptr;
	ring.tsReadback.Reset();
	ring.tsHeap.Reset();
	ring.tsReady = false;
	ring.tsAttempted = false;
	for (uint32_t i = 0; i < kRingSize; ++i)
	{
		ring.preTsList[i].Reset();
		ring.preTsAlloc[i].Reset();
		ring.tsPending[i] = false;
		ring.tsFrames[i] = 0;
		ring.list[i].Reset();
		ring.alloc[i].Reset();
		ring.slotQueue[i].Reset();
		ring.slotFence[i].Reset();
		ring.doneFence[i] = 0;
		ring.slotSignalPending[i] = false;
		ring.slotResources[i].clear();
		ring.slotImports[i].clear();
	}
	ring.parkedAllocs.clear();
	ring.cursor = 0;
	ring.ready = false;
}

void MarkBridgeFaultLocked(const char* stage, int vkResult) noexcept
{
	gBridge.lastFaultStage = stage ? stage : "unknown";
	Log::Warn("vk_bridge_fault \"stage\":\"{}\",\"result\":{},\"device_lost\":{},\"recovery_attempt\":{}",
		gBridge.lastFaultStage, vkResult,
		(vkResult == static_cast<int>(VK_ERROR_DEVICE_LOST)) ? "true" : "false",
		gBridge.recoveryAttempts + 1u);
	gBridge.active.store(false, std::memory_order_release);
	gBridge.contextReady.store(false, std::memory_order_release);
	gBridge.hookAdmission.Close();
	gBridge.cleanFallbackFrames.store(0u, std::memory_order_release);
	gBridge.lastFaultAt = std::chrono::steady_clock::now();

	const bool d3dAlive = gBridge.d3dDevice && gBridge.d3dDevice->GetDeviceRemovedReason() == S_OK;
	if (d3dAlive && gBridge.recoveryAttempts < kMaxRecoveryAttempts)
	{
		gBridge.recoveryNeeded.store(true, std::memory_order_release);
		Log::Warn("D3D12->Vulkan WMMA bridge: {} timed out/failed (result {}), temporarily falling back to D3D12 (recovery {}/{} in 5s)",
			stage, vkResult, gBridge.recoveryAttempts + 1u, kMaxRecoveryAttempts);
	}
	else
	{
		gBridge.recoveryNeeded.store(false, std::memory_order_release);
		Log::Warn("D3D12->Vulkan WMMA bridge: {} timed out/failed (result {}), disabling bridge and falling back to D3D12",
			stage, vkResult);
	}
}

bool DestroyImport(Bridge& b, SharedImport& imp, bool forceDestroy = true) noexcept
{
	const bool hadWrapped = imp.zeroCopy && (imp.xvkResource != nullptr || imp.vkImage != VK_NULL_HANDLE);
	imp.xvkResource.Reset();
	if (hadWrapped && b.xvkDevice)
	{
		if (!forceDestroy)
		{
			// On normal frame reaping, delegate vkDestroyImage/vkFreeMemory to xvk's grave queue
			// (after imp.xvkResource.Reset() so VkImageViews are queued first in FIFO order).
			// Teardown invariant: TeardownVulkanLocked() resets gBridge.xvkDevice (draining all graves)
			// strictly BEFORE calling gBridge.vkDestroyDevice(gBridge.device, nullptr), so these
			// by-value handles and function pointers stay valid for the grave queue's entire lifetime.
			const VkDevice dev = b.device;
			const auto destroyImage = b.vkDestroyImage;
			const auto freeMemory = b.vkFreeMemory;
			const VkImage img = imp.vkImage;
			const VkDeviceMemory mem = imp.vkMemory;
			ComPtr<ID3D12Resource> d3dRes = imp.d3dResource;
			if (!img && !mem)
			{
				imp.d3dResource.Reset();
				return true;
			}
			if (xvk::DeferDestroyAfterRecorded(b.xvkDevice.Get(), [dev, destroyImage, freeMemory, img, mem, d3dRes]() noexcept {
				if (img && dev && destroyImage)
					destroyImage(dev, img, nullptr);
				if (mem && dev && freeMemory)
					freeMemory(dev, mem, nullptr);
				(void)d3dRes;
			}))
			{
				imp.vkImage = VK_NULL_HANDLE;
				imp.vkMemory = VK_NULL_HANDLE;
				imp.d3dResource.Reset();
				return true;
			}
			// Device already abandoned: fall through to direct cleanup below.
		}
		else
		{
			// Teardown / forced-destroy path: wait up to 50 ms for recorded idle before direct destroy.
			(void)xvk::WaitRecordedIdle(b.xvkDevice.Get(), 50'000'000ull);
		}
	}
	if (imp.vkImage)
	{
		if (b.device && b.vkDestroyImage)
			b.vkDestroyImage(b.device, imp.vkImage, nullptr);
		imp.vkImage = VK_NULL_HANDLE;
	}
	if (imp.vkMemory)
	{
		if (b.device && b.vkFreeMemory)
			b.vkFreeMemory(b.device, imp.vkMemory, nullptr);
		imp.vkMemory = VK_NULL_HANDLE;
	}
	imp.d3dResource.Reset();
	return true;
}

bool FenceValueCompletedLocked(uint64_t value) noexcept
{
	if (value == 0 || !gBridge.device || !gBridge.sharedSemaphore || !gBridge.vkWaitSemaphores)
		return true;
	VkSemaphoreWaitInfo waitInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO };
	waitInfo.semaphoreCount = 1;
	waitInfo.pSemaphores = &gBridge.sharedSemaphore;
	waitInfo.pValues = &value;
	return gBridge.vkWaitSemaphores(gBridge.device, &waitInfo, 0ull) == VK_SUCCESS;
}

void ReapRetiredLocked(bool forceAll = false) noexcept
{
	// Release post-copy slot/parked resource & import refs only for queues whose own private fence completed.
	// Any still-in-flight post-copy keeps imp.use_count() >= 2, preventing premature DestroyImport even if sharedFence advanced.
	if (!forceAll)
		ReapAllCompletedPostCopyRingsLocked();

	if (!gBridge.retiredImports.empty())
	{
		auto it = gBridge.retiredImports.begin();
		const auto now = std::chrono::steady_clock::now();
		while (it != gBridge.retiredImports.end())
		{
			if (!it->imp)
			{
				it = gBridge.retiredImports.erase(it);
				continue;
			}
			if (forceAll || (it->imp.use_count() == 1 && now >= it->retireAfter && FenceValueCompletedLocked(it->retireFence)))
			{
				if (DestroyImport(gBridge, *it->imp, forceAll))
					it = gBridge.retiredImports.erase(it);
				else
					++it;
			}
			else
			{
				++it;
			}
		}
	}
	if (!gBridge.retiredContexts.empty())
	{
		auto it = gBridge.retiredContexts.begin();
		while (it != gBridge.retiredContexts.end())
		{
			if (forceAll || FenceValueCompletedLocked(it->retireFence))
			{
				if (it->handle)
					XeFG::Destroy(it->handle);
				it = gBridge.retiredContexts.erase(it);
			}
			else
			{
				++it;
			}
		}
	}
	gBridge.retiredCount.store(gBridge.retiredImports.size() + gBridge.retiredContexts.size(), std::memory_order_release);
}

// Imports a D3D12_HEAP_FLAG_SHARED texture into Vulkan via VK_KHR_external_memory_win32 and creates
// its companion xvk texture on b.xvkDevice. Caller holds b.mutex.
// retainD3D: keep a reference on the D3D12 resource for the import's lifetime (our own input copies and outputs, which
// are only released after ForgetResource retires the import behind the bridge fence). Game-owned direct outputs pass
// false: they are never ForgetResource'd, so a reference would keep every old game output alive until the bridge resets.
std::shared_ptr<SharedImport> GetOrImportLocked(Bridge& b, ID3D12Resource* d3dRes, bool isOutput, bool retainD3D = true) noexcept
{
	if (!d3dRes)
		return nullptr;

	auto it = b.imports.find(d3dRes);
	if (it != b.imports.end())
		return it->second;

	auto logImportFail = [](const char* step, const D3D12_RESOURCE_DESC& d, int64_t code) noexcept {
		static std::atomic<bool> logged{ false };
		if (!logged.exchange(true, std::memory_order_relaxed))
			Log::Warn("D3D12->Vulkan WMMA bridge: resource import failed at {} (fmt={}, {}x{}, flags={:#x}, code={:#x}), falling back to D3D12",
				step, static_cast<uint32_t>(d.Format), static_cast<uint64_t>(d.Width), d.Height,
				static_cast<uint32_t>(d.Flags), static_cast<uint64_t>(code));
	};

	const D3D12_RESOURCE_DESC desc = d3dRes->GetDesc();
	if (!CanShareTexture(desc))
	{
		logImportFail("CanShareTexture", desc, 0);
		return nullptr;
	}

	const VkFormat vkFmt = DxgiToVkFormat(desc.Format);
	if (vkFmt == VK_FORMAT_UNDEFINED)
	{
		logImportFail("DxgiToVkFormat", desc, static_cast<int64_t>(desc.Format));
		return nullptr;
	}

	D3D12_HEAP_PROPERTIES heapProps{};
	D3D12_HEAP_FLAGS heapFlags = D3D12_HEAP_FLAG_NONE;
	if (SUCCEEDED(d3dRes->GetHeapProperties(&heapProps, &heapFlags)) &&
		(heapFlags & D3D12_HEAP_FLAG_SHARED) == 0)
	{
		logImportFail("GetHeapProperties(non_shared)", desc, static_cast<int64_t>(heapFlags));
		return nullptr;
	}

	HANDLE ntHandle = nullptr;
	const HRESULT shareHr = b.d3dDevice->CreateSharedHandle(d3dRes, nullptr, GENERIC_ALL, nullptr, &ntHandle);
	if (FAILED(shareHr) || !ntHandle)
	{
		logImportFail("CreateSharedHandle", desc, static_cast<int64_t>(shareHr));
		return nullptr;
	}

	VkExternalMemoryImageCreateInfo extInfo{ VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO };
	extInfo.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT;

	VkImageCreateInfo imgInfo{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, &extInfo };
	imgInfo.imageType = VK_IMAGE_TYPE_2D;
	imgInfo.format = vkFmt;
	imgInfo.extent = { static_cast<uint32_t>(desc.Width), desc.Height, 1u };
	imgInfo.mipLevels = desc.MipLevels ? desc.MipLevels : 1u;
	imgInfo.arrayLayers = desc.DepthOrArraySize ? desc.DepthOrArraySize : 1u;
	imgInfo.samples = VK_SAMPLE_COUNT_1_BIT;
	imgInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
	imgInfo.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
	// Mirror D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS onto VK_IMAGE_USAGE_STORAGE_BIT even for inputs
	// (e.g. Tier 4 Tone-Map Matcher outputs and software-unjittered motion vectors). On AMD RDNA 3,
	// ALLOW_UNORDERED_ACCESS changes surface tiling/DCC metadata; omitting STORAGE_BIT causes a
	// D3D12<->Vulkan layout mismatch and DXGI_ERROR_DEVICE_HUNG on the first Vulkan WMMA batch.
	const bool needsStorageBit = isOutput || ((desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0);
	imgInfo.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
		(needsStorageBit ? VK_IMAGE_USAGE_STORAGE_BIT : 0u);
	imgInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	imgInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

	SharedImport imp{};
	imp.format = vkFmt;
	imp.width = static_cast<uint32_t>(desc.Width);
	imp.height = desc.Height;
	imp.isOutput = isOutput;

	bool mutableOk = (b.vkCreateImage(b.device, &imgInfo, nullptr, &imp.vkImage) == VK_SUCCESS);
	if (!mutableOk)
	{
		imgInfo.flags = 0;
		if (b.vkCreateImage(b.device, &imgInfo, nullptr, &imp.vkImage) != VK_SUCCESS)
		{
			CloseHandle(ntHandle);
			return nullptr;
		}
	}

	VkMemoryWin32HandlePropertiesKHR handleProps{ VK_STRUCTURE_TYPE_MEMORY_WIN32_HANDLE_PROPERTIES_KHR };
	if (b.vkGetMemoryWin32HandlePropertiesKHR(
			b.device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT, ntHandle, &handleProps) != VK_SUCCESS)
	{
		CloseHandle(ntHandle);
		DestroyImport(b, imp);
		return nullptr;
	}

	VkMemoryRequirements memReq{};
	b.vkGetImageMemoryRequirements(b.device, imp.vkImage, &memReq);

	const uint32_t memType = FindMemoryType(
		b.memProps, memReq.memoryTypeBits & handleProps.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
	if (memType == UINT32_MAX)
	{
		CloseHandle(ntHandle);
		DestroyImport(b, imp);
		return nullptr;
	}

	VkMemoryDedicatedAllocateInfo dedInfo{ VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, nullptr };
	dedInfo.image = imp.vkImage;

	VkImportMemoryWin32HandleInfoKHR importInfo{ VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR, &dedInfo };
	importInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT;
	importInfo.handle = ntHandle;

	VkMemoryAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &importInfo };
	allocInfo.allocationSize = memReq.size;
	allocInfo.memoryTypeIndex = memType;

	const VkResult allocRes = b.vkAllocateMemory(b.device, &allocInfo, nullptr, &imp.vkMemory);
	// D3D12_RESOURCE_BIT duplicates the handle in the driver; close our NT handle regardless of outcome.
	CloseHandle(ntHandle);

	if (allocRes != VK_SUCCESS || b.vkBindImageMemory(b.device, imp.vkImage, imp.vkMemory, 0) != VK_SUCCESS)
	{
		DestroyImport(b, imp);
		return nullptr;
	}
	imp.allocBytes = memReq.size;
	imp.deviceLocal = (memType < b.memProps.memoryTypeCount) &&
	                  ((b.memProps.memoryTypes[memType].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0);

	// Keep shared bridge textures resident in VRAM under WDDM memory pressure (NTE Context 1 eviction guard).
	if (b.d3dDevice && d3dRes)
	{
		ComPtr<ID3D12Device1> dev1;
		if (SUCCEEDED(b.d3dDevice.As(&dev1)) && dev1)
		{
			ID3D12Pageable* pageable = d3dRes;
			const D3D12_RESIDENCY_PRIORITY prio = D3D12_RESIDENCY_PRIORITY_HIGH;
			(void)dev1->SetResidencyPriority(1u, &pageable, &prio);
		}
	}

	// Zero-copy: wrap the imported D3D12 shared VkImage directly as an xvk ID3D12Resource so XeFG
	// samples inputs and writes outputs directly without per-frame full-resolution vkCmdCopyImage copies.
	D3D12_RESOURCE_DESC xvkDesc = desc;
	xvkDesc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
	xvkDesc.Flags = isOutput ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;

	if (mutableOk &&
		SUCCEEDED(xvk::WrapExternalImage(b.xvkDevice.Get(), xvkDesc, imp.vkImage, vkFmt, IID_PPV_ARGS(&imp.xvkResource))) &&
		imp.xvkResource && xvk::ImageOf(imp.xvkResource.Get()) == imp.vkImage)
	{
		imp.zeroCopy = true;
	}
	else
	{
		// Fallback: allocate a separate xvk texture and copy per frame if mutable external views are unsupported.
		const D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_DEFAULT };
		const D3D12_RESOURCE_STATES xvkState = isOutput
			? D3D12_RESOURCE_STATE_UNORDERED_ACCESS
			: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
		if (FAILED(b.xvkDevice->CreateCommittedResource(
				&heap, D3D12_HEAP_FLAG_NONE, &xvkDesc, xvkState, nullptr, IID_PPV_ARGS(&imp.xvkResource))) ||
			!imp.xvkResource || !xvk::ImageOf(imp.xvkResource.Get()))
		{
			DestroyImport(b, imp);
			return nullptr;
		}
		imp.zeroCopy = false;
	}

	if (retainD3D)
		imp.d3dResource = d3dRes;
	auto sp = std::make_shared<SharedImport>(std::move(imp));
	auto [inserted, _] = b.imports.emplace(d3dRes, std::move(sp));
	b.importCount.store(b.imports.size(), std::memory_order_release);
	return inserted->second;
}

VkImageMemoryBarrier MakeImageBarrier(VkImage img,
	VkImageLayout oldLayout, VkImageLayout newLayout,
	VkAccessFlags srcAccess, VkAccessFlags dstAccess) noexcept
{
	VkImageMemoryBarrier barrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
	barrier.srcAccessMask = srcAccess;
	barrier.dstAccessMask = dstAccess;
	barrier.oldLayout = oldLayout;
	barrier.newLayout = newLayout;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.image = img;
	barrier.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
	return barrier;
}

void RecordCopyImage(const Bridge& b, VkCommandBuffer cmd, VkImage src, VkImage dst, uint32_t w, uint32_t h) noexcept
{
	VkImageCopy region{};
	region.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
	region.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
	region.extent = { w, h, 1 };
	b.vkCmdCopyImage(cmd, src, VK_IMAGE_LAYOUT_GENERAL, dst, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
}

void RecordD3D12CopiesBatched(ID3D12GraphicsCommandList* list, const std::vector<OutputCopy>& copies) noexcept
{
	D3D12_RESOURCE_BARRIER barriers[kMaxFrames * 2]{};
	UINT count = 0;
	const size_t n = std::min<size_t>(copies.size(), kMaxFrames);
	for (size_t i = 0; i < n; ++i)
	{
		const auto& cp = copies[i];
		if (cp.outputState != D3D12_RESOURCE_STATE_COPY_DEST)
		{
			barriers[count].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
			barriers[count].Transition = { cp.gameOutput.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, cp.outputState, D3D12_RESOURCE_STATE_COPY_DEST };
			++count;
		}
		if (cp.outputState != D3D12_RESOURCE_STATE_COPY_SOURCE)
		{
			barriers[count].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
			barriers[count].Transition = { cp.sharedOutput.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, cp.outputState, D3D12_RESOURCE_STATE_COPY_SOURCE };
			++count;
		}
	}
	if (count)
		list->ResourceBarrier(count, barriers);

	for (size_t i = 0; i < n; ++i)
		list->CopyResource(copies[i].gameOutput.Get(), copies[i].sharedOutput.Get());

	for (UINT i = 0; i < count; ++i)
		std::swap(barriers[i].Transition.StateBefore, barriers[i].Transition.StateAfter);
	if (count)
		list->ResourceBarrier(count, barriers);
}

void RecordD3D12RealFrameFallbackCopies(ID3D12GraphicsCommandList* list, ID3D12Resource* realFrame,
	D3D12_RESOURCE_STATES realFrameState, const std::vector<OutputCopy>& copies) noexcept
{
	if (!realFrame || copies.empty())
		return;
	D3D12_RESOURCE_BARRIER barriers[kMaxFrames + 1]{};
	UINT count = 0;
	// Transition the real backbuffer source ONCE from its tracked capture state (XeFGInputState) to COPY_SOURCE.
	if (realFrameState != D3D12_RESOURCE_STATE_COPY_SOURCE)
	{
		barriers[count].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
		barriers[count].Transition = { realFrame, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, realFrameState, D3D12_RESOURCE_STATE_COPY_SOURCE };
		++count;
	}
	const size_t n = std::min<size_t>(copies.size(), kMaxFrames);
	for (size_t i = 0; i < n; ++i)
	{
		const auto& cp = copies[i];
		if (cp.outputState != D3D12_RESOURCE_STATE_COPY_DEST)
		{
			barriers[count].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
			barriers[count].Transition = { cp.gameOutput.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, cp.outputState, D3D12_RESOURCE_STATE_COPY_DEST };
			++count;
		}
	}
	if (count)
		list->ResourceBarrier(count, barriers);
	for (size_t i = 0; i < n; ++i)
		list->CopyResource(copies[i].gameOutput.Get(), realFrame);
	for (UINT i = 0; i < count; ++i)
		std::swap(barriers[i].Transition.StateBefore, barriers[i].Transition.StateAfter);
	if (count)
		list->ResourceBarrier(count, barriers);
}

std::string FormatResourceDebugName(ID3D12Resource* res) noexcept
{
	if (!res)
		return "(null)";
	// WKPDID_D3DDebugObjectNameW = {429b8c22-9188-4b0c-8742-acb0bf85c200}
	static constexpr GUID kD3DDebugObjectNameW = {
		0x429b8c22, 0x9188, 0x4b0c, { 0x87, 0x42, 0xac, 0xb0, 0xbf, 0x85, 0xc2, 0x00 }
	};
	wchar_t wbuf[128]{};
	UINT sz = static_cast<UINT>(sizeof(wbuf) - sizeof(wchar_t));
	if (SUCCEEDED(res->GetPrivateData(kD3DDebugObjectNameW, &sz, wbuf)) && sz >= sizeof(wchar_t))
	{
		const size_t chars = sz / sizeof(wchar_t);
		wbuf[chars < 128 ? chars : 127] = L'\0';
		std::string out;
		out.reserve(chars);
		for (size_t i = 0; i < chars && wbuf[i] != L'\0'; ++i)
			out.push_back((wbuf[i] >= 0x20 && wbuf[i] < 0x7f) ? static_cast<char>(wbuf[i]) : '?');
		if (!out.empty())
			return out;
	}
	return "(unnamed)";
}

void RunRealFrameFallbackLocked(ID3D12CommandQueue* queue, ExecuteCommandListsFn origExec, const PendingBatch& batch) noexcept
{
	ID3D12Resource* realFrame = batch.fallbackRealFrame ? batch.fallbackRealFrame.Get() : batch.nextBackbuffer.Get();
	// Forensics for WMMA exit transitions; capped so a bridge stuck in fallback can't flood the log every frame.
	static std::atomic<uint32_t> sFallbackLogs{ 0 };
	if (sFallbackLogs.fetch_add(1, std::memory_order_relaxed) < 64u)
		Log::Info("wmma_real_frame_fallback cmdList=0x{:X} epoch={} cur_epoch={} src_kind={} src=0x{:X} ({}) nextBB=0x{:X} ({}) directOut=0x{:X} ({}) copies={}",
			reinterpret_cast<uintptr_t>(batch.cmdList),
			batch.contextEpoch, gBridge.contextEpoch,
			batch.fallbackRealFrame ? "fallbackRealFrame" : "nextBackbuffer",
			reinterpret_cast<uintptr_t>(realFrame), FormatResourceDebugName(realFrame),
			reinterpret_cast<uintptr_t>(batch.nextBackbuffer.Get()), FormatResourceDebugName(batch.nextBackbuffer.Get()),
			reinterpret_cast<uintptr_t>(batch.directFirstGameOutput.Get()), FormatResourceDebugName(batch.directFirstGameOutput.Get()),
			batch.copies.size());
	if (!queue || !origExec || !realFrame)
		return;
	const D3D12_RESOURCE_DESC srcDesc = realFrame->GetDesc();
	std::vector<OutputCopy> fallbackCopies;
	auto tryPush = [&](ID3D12Resource* dst, D3D12_RESOURCE_STATES dstState) {
		if (!dst || dst == realFrame) return;
		for (const auto& existing : fallbackCopies)
			if (existing.gameOutput.Get() == dst) return;
		const D3D12_RESOURCE_DESC d = dst->GetDesc();
		if (d.Dimension == srcDesc.Dimension && d.Width == srcDesc.Width && d.Height == srcDesc.Height &&
			d.Format == srcDesc.Format && d.SampleDesc.Count == srcDesc.SampleDesc.Count)
		{
			fallbackCopies.push_back({ realFrame, dst, dstState });
		}
	};
	tryPush(batch.directFirstGameOutput.Get(), batch.directFirstOutputState);
	for (const auto& cp : batch.copies)
		tryPush(cp.gameOutput.Get(), cp.outputState);
	if (fallbackCopies.empty())
		return;
	ComPtr<ID3D12Device> queueDev;
	const bool isNativeQueue = SUCCEEDED(queue->GetDevice(IID_PPV_ARGS(&queueDev))) && queueDev &&
		gBridge.nativeD3DDevice && queueDev.Get() == gBridge.nativeD3DDevice.Get() &&
		gBridge.nativeD3DDevice.Get() != gBridge.d3dDevice.Get();
	ID3D12Fence* useFence = (isNativeQueue && gBridge.nativeSharedFence) ? gBridge.nativeSharedFence.Get() : gBridge.sharedFence.Get();
	ID3D12Device* ringDev = (isNativeQueue && gBridge.nativeD3DDevice) ? gBridge.nativeD3DDevice.Get() : gBridge.d3dDevice.Get();
	const D3D12_COMMAND_LIST_TYPE qType = queue->GetDesc().Type;
	const D3D12_COMMAND_LIST_TYPE useType = (qType == D3D12_COMMAND_LIST_TYPE_COMPUTE) ? D3D12_COMMAND_LIST_TYPE_COMPUTE : D3D12_COMMAND_LIST_TYPE_DIRECT;
	PostCopyRing& ring = isNativeQueue
		? ((useType == D3D12_COMMAND_LIST_TYPE_COMPUTE) ? gBridge.nativeComputeRing : gBridge.nativeDirectRing)
		: ((useType == D3D12_COMMAND_LIST_TYPE_COMPUTE) ? gBridge.computeRing : gBridge.directRing);
	if (!useFence || !ringDev || !EnsurePostCopyRing(ringDev, useType, ring))
		return;
	ReapCompletedParkedAllocsLocked(ring);
	// Acquire the queue's private completion fence BEFORE submitting any post-copy command list.
	auto* qf = EnsureQueueFenceLocked(queue, ringDev);
	if (!qf || !qf->fence)
		return;
	const uint32_t slot = ring.cursor++ % kRingSize;
	if (WaitSlotOrParkedReadyLocked(ring.slotQueue[slot].Get(), ring.slotFence[slot].Get(),
		ring.doneFence[slot], ring.slotSignalPending[slot], 500u) &&
		SUCCEEDED(ring.alloc[slot]->Reset()) &&
		SUCCEEDED(ring.list[slot]->Reset(ring.alloc[slot].Get(), nullptr)))
	{
		ring.slotResources[slot].clear();
		ring.slotImports[slot].clear();
		ring.slotResources[slot].reserve(1u + fallbackCopies.size());
		ring.slotResources[slot].push_back(realFrame);
		for (const auto& cp : fallbackCopies)
			ring.slotResources[slot].push_back(cp.gameOutput);
		auto keepImpIfImported = [&](ID3D12Resource* r) {
			if (!r) return;
			if (auto it = gBridge.imports.find(r); it != gBridge.imports.end() && it->second)
				ring.slotImports[slot].push_back(it->second);
		};
		keepImpIfImported(realFrame);
		for (const auto& cp : fallbackCopies)
			keepImpIfImported(cp.gameOutput.Get());
		for (const auto& imp : batch.keptImports)
			if (imp) ring.slotImports[slot].push_back(imp);
		RecordD3D12RealFrameFallbackCopies(ring.list[slot].Get(), realFrame, batch.fallbackRealFrameState, fallbackCopies);
		ring.list[slot]->Close();
		ID3D12CommandList* postLists[1] = { ring.list[slot].Get() };
		origExec(queue, 1, postLists);
		const uint64_t doneVal = gBridge.fenceValue.fetch_add(1, std::memory_order_acq_rel) + 1;
		if (SUCCEEDED(queue->Signal(useFence, doneVal)))
			gBridge.lastSignaledBridgeFence.store(doneVal, std::memory_order_release);
		const uint64_t qVal = ++qf->nextValue;
		ring.slotQueue[slot] = queue;
		ring.slotFence[slot] = qf->fence;
		if (SUCCEEDED(queue->Signal(qf->fence.Get(), qVal)))
		{
			qf->lastSignaled = qVal;
			ring.doneFence[slot] = qVal;
			ring.slotSignalPending[slot] = false;
		}
		else
		{
			// Private signal failed after submit: never fall back to shared useFence.
			// Block slot reuse and teardown until a retry signal on this exact queue succeeds and completes.
			ring.doneFence[slot] = qVal;
			ring.slotSignalPending[slot] = true;
		}
	}
}

// Strict, cached-once qualification for writing directly into the game/OptiScaler output texture (zero-copy).
// Runs at most once per unique ID3D12Resource* (cached true/false in b.directOutEligible) so hot-path overhead is zero.
bool IsDirectGameOutputEligibleLocked(Bridge& b, ID3D12Resource* gameOut, D3D12_RESOURCE_STATES outputState) noexcept
{
	if (!gameOut || outputState != D3D12_RESOURCE_STATE_COMMON)
		return false;
	if (auto it = b.directOutEligible.find(gameOut); it != b.directOutEligible.end())
		return it->second;

	bool eligible = false;
	const D3D12_RESOURCE_DESC desc = gameOut->GetDesc();
	const bool shapeOk =
		desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D &&
		desc.MipLevels == 1 &&
		desc.DepthOrArraySize == 1 &&
		desc.SampleDesc.Count == 1 &&
		(desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0 &&
		(desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) == 0 &&
		DxgiToVkFormat(desc.Format) != VK_FORMAT_UNDEFINED;

	if (shapeOk)
	{
		D3D12_HEAP_PROPERTIES heapProps{};
		D3D12_HEAP_FLAGS heapFlags = D3D12_HEAP_FLAG_NONE;
		if (SUCCEEDED(gameOut->GetHeapProperties(&heapProps, &heapFlags)) &&
			heapProps.Type == D3D12_HEAP_TYPE_DEFAULT &&
			(heapFlags & D3D12_HEAP_FLAG_SHARED) != 0)
		{
			auto imp = GetOrImportLocked(b, gameOut, true, false);
			eligible = (imp != nullptr && imp->zeroCopy);
		}
	}

	if (b.directOutEligible.size() >= 256u)
		b.directOutEligible.clear();
	b.directOutEligible.emplace(gameOut, eligible);
	return eligible;
}

// Records the entire Vulkan XeFG batch into a ring VkCommandBuffer while holding gBridge.mutex.
// Called early from ScheduleBatch so HookExecuteCommandLists only signals, submits, and waits (low RenderSubmit latency).
bool RecordVulkanBatchLocked(PendingBatch& batch) noexcept
{
	if (!gBridge.active.load(std::memory_order_acquire) || !gBridge.xefgContext)
		return false;

	if (!gBridge.retiredImports.empty() || !gBridge.retiredContexts.empty())
		ReapRetiredLocked();

	std::vector<std::shared_ptr<SharedImport>> batchImports;
	batchImports.reserve(8u + batch.frameCount);
	auto importOrNull = [&](ID3D12Resource* r, bool isOut) -> SharedImport* {
		if (!r)
			return nullptr;
		auto sp = GetOrImportLocked(gBridge, r, isOut);
		if (!sp)
			return nullptr;
		batchImports.push_back(sp);
		return sp.get();
	};

	SharedImport* prevBB = importOrNull(batch.prevBackbuffer.Get(), false);
	SharedImport* prevD  = importOrNull(batch.prevDepth.Get(), false);
	SharedImport* prevMV = importOrNull(batch.prevMvecs.Get(), false);
	SharedImport* prevHL = importOrNull(batch.prevHudless.Get(), false);

	SharedImport* nextBB = importOrNull(batch.nextBackbuffer.Get(), false);
	SharedImport* nextD  = importOrNull(batch.nextDepth.Get(), false);
	SharedImport* nextMV = importOrNull(batch.nextMvecs.Get(), false);
	SharedImport* nextHL = importOrNull(batch.nextHudless.Get(), false);

	if (!prevBB || !prevD || !prevMV || !nextBB || !nextD || !nextMV)
		return false;

	gBridge.lastRenderW = nextMV->width ? nextMV->width : nextD->width;
	gBridge.lastRenderH = nextMV->height ? nextMV->height : nextD->height;
	gBridge.lastOutputW = batch.settings.width ? batch.settings.width : nextBB->width;
	gBridge.lastOutputH = batch.settings.height ? batch.settings.height : nextBB->height;

	SharedImport* outImports[kMaxFrames]{};
	ID3D12Resource* xvkOutPtrs[kMaxFrames]{};
	for (uint32_t i = 0; i < batch.frameCount; ++i)
	{
		outImports[i] = importOrNull(batch.sharedOutputs[i].Get(), true);
		if (!outImports[i])
			return false;
		xvkOutPtrs[i] = outImports[i]->xvkResource.Get();
	}

	// Query completed timeline value once, prefer an unowned slot that is ALREADY completed (0 ms wait),
	// and only fall back to waiting on the earliest-finishing unowned slot if all slots are still in flight.
	uint64_t completedVal = 0;
	bool haveCompletedVal = false;
	if (gBridge.device && gBridge.sharedSemaphore && gBridge.vkGetSemaphoreCounterValue)
	{
		haveCompletedVal = (gBridge.vkGetSemaphoreCounterValue(gBridge.device, gBridge.sharedSemaphore, &completedVal) == VK_SUCCESS);
	}

	uint32_t vkSlot = kRingSize;
	if (haveCompletedVal)
	{
		for (uint32_t probe = 0; probe < kRingSize; ++probe)
		{
			const uint32_t candidate = (gBridge.vkCursor + probe) % kRingSize;
			if (gBridge.vkSlotOwner[candidate] == 0 && gBridge.vkSlotDoneFence[candidate] <= completedVal)
			{
				vkSlot = candidate;
				break;
			}
		}
	}
	if (vkSlot >= kRingSize)
	{
		uint64_t bestFence = UINT64_MAX;
		for (uint32_t probe = 0; probe < kRingSize; ++probe)
		{
			const uint32_t candidate = (gBridge.vkCursor + probe) % kRingSize;
			if (gBridge.vkSlotOwner[candidate] == 0 && gBridge.vkSlotDoneFence[candidate] < bestFence)
			{
				bestFence = gBridge.vkSlotDoneFence[candidate];
				vkSlot = candidate;
			}
		}
	}
	if (vkSlot >= kRingSize)
		return false;
	gBridge.vkCursor = (vkSlot + 1u) % kRingSize;
	if (gBridge.vkSlotDoneFence[vkSlot] && (!haveCompletedVal || gBridge.vkSlotDoneFence[vkSlot] > completedVal))
	{
		VkSemaphoreWaitInfo waitInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO };
		waitInfo.semaphoreCount = 1;
		waitInfo.pSemaphores = &gBridge.sharedSemaphore;
		waitInfo.pValues = &gBridge.vkSlotDoneFence[vkSlot];
		const auto slotWaitStart = std::chrono::steady_clock::now();
		const uint64_t slotTimeoutNs = VulkanPolicy::WmmaAdaptiveWaitTimeoutNs(gBridge.emaRealFrameUs.load(std::memory_order_relaxed));
		const VkResult waitRes = gBridge.vkWaitSemaphores(gBridge.device, &waitInfo, slotTimeoutNs);
		const auto slotWaitUs = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
			std::chrono::steady_clock::now() - slotWaitStart).count());
		gBridge.totalSlotWaitUs.fetch_add(slotWaitUs, std::memory_order_relaxed);
		gBridge.slotWaitSamples.fetch_add(1u, std::memory_order_relaxed);
		if (gBridge.gpuBenchPool)
		{
			gBridge.benchCapacityWaitUs.fetch_add(slotWaitUs, std::memory_order_relaxed);
			gBridge.benchCapacitySamples.fetch_add(1u, std::memory_order_relaxed);
		}
		if (waitRes == VK_ERROR_DEVICE_LOST)
		{
			MarkBridgeFaultLocked("vkWaitSemaphores", static_cast<int>(waitRes));
			return false;
		}
		if (waitRes != VK_SUCCESS)
		{
			// Transient VK_TIMEOUT: keep the live Vulkan device and in-flight submissions intact;
			// simply fall back to D3D12 for this frame instead of tearing down an active device.
			static std::atomic<uint64_t> lastTimeoutLogMs{ 0 };
			const uint64_t nowMs = GetTickCount64();
			uint64_t prevMs = lastTimeoutLogMs.load(std::memory_order_relaxed);
			if (nowMs - prevMs >= 5000u && lastTimeoutLogMs.compare_exchange_strong(prevMs, nowMs, std::memory_order_relaxed))
				Log::Warn("D3D12->Vulkan WMMA bridge: slot fence wait timed out (result {}), falling back to D3D12 for this frame without device teardown",
					static_cast<int>(waitRes));
			return false;
		}
	}

	// Non-blocking readback of completed GPU timestamps for this slot (fence already signaled above).
	if (gBridge.gpuBenchPool && gBridge.gpuBenchSlotPending[vkSlot])
	{
		gBridge.gpuBenchSlotPending[vkSlot] = false;
		uint64_t ts[2]{};
		if (gBridge.vkGetQueryPoolResults(
				gBridge.device, gBridge.gpuBenchPool, vkSlot * 2u, 2u,
				sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
		{
			const VulkanPolicy::BatchStrideKind sampleStride = gBridge.gpuBenchSlotStride[vkSlot];
			if (sampleStride == VulkanPolicy::BatchStrideKind::Mixed || sampleStride == VulkanPolicy::BatchStrideKind::Fallback)
			{
				if (sampleStride == VulkanPolicy::BatchStrideKind::Mixed)
					++gBridge.gpuBenchMixedSkipped;
				else
					++gBridge.gpuBenchFallbackSkipped;
				const auto now = std::chrono::steady_clock::now();
				if (gBridge.gpuBenchSkipLastLogAt.time_since_epoch().count() == 0 ||
					(now - gBridge.gpuBenchSkipLastLogAt) >= std::chrono::seconds(5))
				{
					Log::Info("wmma_gpu_bench excluded non-uniform batches (mixed={}, fallback={})",
						gBridge.gpuBenchMixedSkipped, gBridge.gpuBenchFallbackSkipped);
					gBridge.gpuBenchMixedSkipped = 0;
					gBridge.gpuBenchFallbackSkipped = 0;
					gBridge.gpuBenchSkipLastLogAt = now;
				}
			}
			else if (sampleStride == VulkanPolicy::BatchStrideKind::Stride4 || sampleStride == VulkanPolicy::BatchStrideKind::Stride5)
			{
				if (gBridge.gpuBenchActiveStride != sampleStride)
				{
					if (gBridge.gpuBenchActiveStride == VulkanPolicy::BatchStrideKind::Stride4 ||
						gBridge.gpuBenchActiveStride == VulkanPolicy::BatchStrideKind::Stride5)
					{
						Log::Info("wmma_gpu_bench stride switched {} -> {} (resetting benchmark window)",
							VulkanPolicy::BatchStrideTag(gBridge.gpuBenchActiveStride),
							VulkanPolicy::BatchStrideTag(sampleStride));
					}
					gBridge.gpuBenchActiveStride = sampleStride;
					gBridge.gpuBenchWindow.Reset();
					gBridge.d3d12BridgeBenchWindow.Reset();
					gBridge.benchRegressionMonitor.Reset();
				}
				const float batchMs = VulkanPolicy::ComputeGpuTimestampMs(
					ts[0], ts[1], gBridge.timestampValidBits, gBridge.timestampPeriodNs);
				const auto rep = gBridge.gpuBenchWindow.Sample(batchMs, gBridge.gpuBenchSlotFrames[vkSlot]);
				if (rep.ready)
				{
					// Scope is XeFG::Execute only (excludes D3D12<->Vk input/output copies);
					// amortized_per_gen_frame_ms divides batch time by gen_frames because optical flow is shared per batch.
					Log::Info(
						"wmma_gpu_bench \"scope\":\"xefg_execute_only\",\"render\":\"{}x{}\",\"output\":\"{}x{}\",\"stride\":{},\"batches\":{},\"gen_frames\":{},\"batch_avg_ms\":{:.3f},"
						"\"batch_p50_ms\":{:.3f},\"batch_p95_ms\":{:.3f},\"batch_min_ms\":{:.3f},"
						"\"batch_max_ms\":{:.3f},\"amortized_per_gen_frame_ms\":{:.3f}",
						gBridge.lastRenderW, gBridge.lastRenderH, gBridge.lastOutputW, gBridge.lastOutputH,
						VulkanPolicy::BatchStrideTag(sampleStride), rep.batches, rep.genFrames, rep.batchAvgMs, rep.batchP50Ms, rep.batchP95Ms,
						rep.batchMinMs, rep.batchMaxMs, rep.perGenFrameAvgMs);
					if (!gBridge.vramLoggedFirstWindow.exchange(true, std::memory_order_acq_rel))
					{
						const auto vt = QueryVramTelemetryLocked();
						LogVramSnapshotWithTelemetry(gBridge.d3dDevice.Get(), "first_bench_window", vt);
					}
					const auto regDec = gBridge.benchRegressionMonitor.Observe(rep.batches, rep.genFrames, rep.batchAvgMs);
					if (regDec.shouldLog)
					{
						const auto vt = QueryVramTelemetryLocked();
						LogVramSnapshotWithTelemetry(
							gBridge.d3dDevice.Get(), "bench_regression", vt,
							rep.genFrames, rep.batchAvgMs, regDec.bestAvgMs);
					}
				}
			}
		}
	}

	// Poll opt-in tune parity readbacks recorded by the previous batch on this slot (its fence has signaled above;
	// copies recorded on other ring slots may still be in flight), then tag this batch's parity copies with the slot.
	xvk::PollCoopMatrixParity(gBridge.xvkDevice.Get(), vkSlot);
	xvk::SetCoopMatrixParitySlot(gBridge.xvkDevice.Get(), vkSlot);

	// Per-layer timing of this slot's previous batch (its fence has signaled above):
	// Always-on 1-in-300 sampled coopmat_layer_us (10s window), plus full coopmat_layer_bench when enabled.
	if (gBridge.layerBenchPool && gBridge.layerBenchSlotPending[vkSlot])
	{
		gBridge.layerBenchSlotPending[vkSlot] = false;
		xvk::CoopMatrixLayerTimestamps& stamps = gBridge.layerBenchSlot[vkSlot];
		uint64_t ts[kLayerBenchQueriesPerSlot]{};
		if (stamps.used >= 2u && stamps.used <= kLayerBenchQueriesPerSlot &&
			gBridge.vkGetQueryPoolResults(gBridge.device, gBridge.layerBenchPool, stamps.firstQuery, stamps.used,
				sizeof(uint64_t) * stamps.used, ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
		{
			const VulkanPolicy::BatchStrideKind kind = gBridge.gpuBenchSlotStride[vkSlot];
			const bool uniform = kind == VulkanPolicy::BatchStrideKind::Stride4 || kind == VulkanPolicy::BatchStrideKind::Stride5;
			double seconds[17]{}; // a layer runs more than once in a batch
			for (uint32_t pair = 0; pair < stamps.used / 2u; ++pair)
			{
				const float ms = VulkanPolicy::ComputeGpuTimestampMs(
					ts[pair * 2u], ts[pair * 2u + 1u], gBridge.timestampValidBits, gBridge.timestampPeriodNs);
				if (stamps.layer[pair] - 1u < std::size(seconds))
					seconds[stamps.layer[pair] - 1u] += ms >= 0.0f ? ms * 0.001 : 1.0; // KernelTrial leaves out what takes a second
				if (ms >= 0.0f)
					gBridge.layerUsWindow.AddLaunch(stamps.layer[pair], static_cast<double>(ms) * 1000.0, stamps.outW[pair], stamps.outH[pair]);
				if (gBridge.layerBenchFull && uniform)
				{
					gBridge.layerBenchWindow.AddLaunch(stamps.layer[pair], ms,
						stamps.outW[pair], stamps.outH[pair], stamps.outSlices[pair],
						stamps.gridX[pair], stamps.gridY[pair], stamps.gridZ[pair]);
				}
			}
			xvk::TookCoopMatrixTimes(gBridge.xvkDevice.Get(), stamps, seconds);
			const uint64_t nowMs = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
				std::chrono::steady_clock::now().time_since_epoch()).count());
			const auto usRep = gBridge.layerUsWindow.EndSampledBatch(nowMs);
			if (usRep.ready)
			{
				std::string kernels;
				for (uint32_t i = 0; i < usRep.entryCount; ++i)
				{
					const auto& e = usRep.entries[i];
					const auto& info = xefg_cuda::kLayers[e.layer - 1u].info;
					kernels += std::format("{}{}:{:.1f}", i ? "," : "", info.kernel, e.usPerBatch);
				}
				Log::Info("coopmat_layer_us \"resolution\":\"{}x{}\",\"samples\":{},\"total_us\":{:.1f},\"tops\":{:.2f},\"kernels\":\"{}\"",
					gBridge.lastOutputW, gBridge.lastOutputH, usRep.samples, usRep.totalUs, usRep.totalTops, kernels);
			}
			if (gBridge.layerBenchFull && uniform)
			{
				const auto rep = gBridge.layerBenchWindow.EndBatch(gBridge.layerBenchSlotFrames[vkSlot], stamps.dropped);
				if (rep.ready)
				{
					std::string layers;
					for (uint32_t i = 0; i < rep.entryCount; ++i)
					{
						const auto& e = rep.entries[i];
						const auto& info = xefg_cuda::kLayers[e.layer - 1u].info;
						layers += std::format("{}{{\"kernel\":\"{}\",\"program\":\"{}\",\"ms_per_batch\":{:.3f},"
							"\"launches_per_batch\":{:.2f},\"share_pct\":{:.1f},\"out\":\"{}x{}x{}\",\"grid\":\"{}x{}x{}\"}}",
							i ? "," : "", info.kernel, info.program, e.msPerBatch, e.launchesPerBatch, e.sharePercent,
							e.outW, e.outH, e.outSlices, e.gridX, e.gridY, e.gridZ);
					}
					Log::Info("coopmat_layer_bench \"render\":\"{}x{}\",\"output\":\"{}x{}\",\"stride\":{},\"batches\":{},\"gen_frames\":{},\"timed_ms_per_batch\":{:.3f},"
						"\"dropped_per_batch\":{:.2f},\"layers\":[{}]",
						gBridge.lastRenderW, gBridge.lastRenderH, gBridge.lastOutputW, gBridge.lastOutputH,
						VulkanPolicy::BatchStrideTag(kind), rep.batches, rep.genFrames, rep.timedMsPerBatch, rep.droppedPerBatch,
						layers);
				}
			}
		}
	}

	// Per-pass timing of this slot's previous batch (non-WMMA passes), same rules as the per-layer timing above
	if (gBridge.passBenchPool && gBridge.passBenchSlotPending[vkSlot])
	{
		gBridge.passBenchSlotPending[vkSlot] = false;
		xvk::PassTimestamps& stamps = gBridge.passBenchSlot[vkSlot];
		const VulkanPolicy::BatchStrideKind kind = gBridge.gpuBenchSlotStride[vkSlot];
		const bool uniform = kind == VulkanPolicy::BatchStrideKind::Stride4 || kind == VulkanPolicy::BatchStrideKind::Stride5;
		gBridge.passBenchTs.resize(kPassBenchQueriesPerSlot);
		uint64_t* ts = gBridge.passBenchTs.data();
		if (uniform && stamps.used >= 2u && stamps.used <= kPassBenchQueriesPerSlot &&
			gBridge.vkGetQueryPoolResults(gBridge.device, gBridge.passBenchPool, stamps.firstQuery, stamps.used,
				sizeof(uint64_t) * stamps.used, ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
		{
			for (uint32_t pair = 0; pair < stamps.used / 2u; ++pair)
			{
				gBridge.passBenchWindow.AddLaunch(stamps.program[pair], static_cast<VulkanPolicy::PassKind>(stamps.kind[pair]),
					VulkanPolicy::ComputeGpuTimestampMs(ts[pair * 2u], ts[pair * 2u + 1u], gBridge.timestampValidBits, gBridge.timestampPeriodNs),
					stamps.gridX[pair], stamps.gridY[pair], stamps.gridZ[pair]);
			}
			const auto rep = gBridge.passBenchWindow.EndBatch(gBridge.passBenchSlotFrames[vkSlot], stamps.dropped);
			if (rep.ready)
			{
				std::string passes;
				for (uint32_t i = 0; i < rep.entryCount; ++i)
				{
					const auto& e = rep.entries[i];
					passes += std::format("{}{{\"program\":\"{:016x}\",\"kind\":\"{}\",\"ms_per_batch\":{:.3f},"
						"\"launches_per_batch\":{:.2f},\"share_pct\":{:.1f},\"grid\":\"{}x{}x{}\",\"grid_variants\":{}}}",
						i ? "," : "", e.key, VulkanPolicy::PassKindName(e.kind), e.msPerBatch, e.launchesPerBatch, e.sharePercent,
						e.gridX, e.gridY, e.gridZ, e.gridVariants);
				}
				Log::Info("non_wmma_pass_bench \"render\":\"{}x{}\",\"output\":\"{}x{}\",\"stride\":{},\"batches\":{},\"gen_frames\":{},"
					"\"timed_ms_per_batch\":{:.3f},\"other_ms_per_batch\":{:.3f},\"dropped_per_batch\":{:.2f},\"programs\":{},"
					"\"overflow_launches\":{},\"passes\":[{}]",
					gBridge.lastRenderW, gBridge.lastRenderH, gBridge.lastOutputW, gBridge.lastOutputH,
					VulkanPolicy::BatchStrideTag(kind), rep.batches, rep.genFrames, rep.timedMsPerBatch, rep.otherMsPerBatch,
					rep.droppedPerBatch, rep.programs, rep.overflowLaunches, passes);
			}
		}
	}

	VkCommandBuffer cmd = gBridge.cmdBufs[vkSlot];
	gBridge.vkResetCommandBuffer(cmd, 0);
	VkCommandBufferBeginInfo beginInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
	beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	if (gBridge.vkBeginCommandBuffer(cmd, &beginInfo) != VK_SUCCESS)
		return false;

	if (gBridge.gpuBenchPool)
		gBridge.vkCmdResetQueryPool(cmd, gBridge.gpuBenchPool, vkSlot * 2u, 2u);
	const bool sampleLayerTimestamps = gBridge.layerBenchPool &&
		(gBridge.layerBenchFull || VulkanPolicy::CoopLayerUsWindow::ShouldSample(gBridge.layerUsBatchCounter) || xvk::WantsCoopMatrixTimes(gBridge.xvkDevice.Get()));
	++gBridge.layerUsBatchCounter;
	if (gBridge.layerBenchPool)
	{
		gBridge.layerBenchSlotPending[vkSlot] = false;
		gBridge.layerBenchSlot[vkSlot] = {};
		if (sampleLayerTimestamps)
			gBridge.vkCmdResetQueryPool(cmd, gBridge.layerBenchPool, vkSlot * kLayerBenchQueriesPerSlot, kLayerBenchQueriesPerSlot);
	}
	if (gBridge.passBenchPool)
	{
		gBridge.passBenchSlotPending[vkSlot] = false;
		gBridge.vkCmdResetQueryPool(cmd, gBridge.passBenchPool, vkSlot * kPassBenchQueriesPerSlot, kPassBenchQueriesPerSlot);
	}

	// Open xvk recording BEFORE copyInput so any pendingInit_ (UNDEFINED -> GENERAL)
	// layout transitions on newly created xvk resources flush before we copy frame pixels into them.
	bool execOk = false;
	if (xvk::BeginRecording(gBridge.xvkDevice.Get(), cmd))
	{
		// Prepare D3D12 shared inputs & outputs for XeFG compute. Zero-copy imports only need a single
		// batched acquire barrier (zero vkCmdCopyImage); non-zero-copy fallbacks copy into xvk textures.
		SharedImport* const inputs[8] = { prevBB, prevD, prevMV, prevHL, nextBB, nextD, nextMV, nextHL };
		VkImageMemoryBarrier copyPreIn[16]{};
		VkImageMemoryBarrier computeReady[8 + kMaxFrames]{};
		VkImage xvkInImgs[8]{};
		uint32_t copyPreInCount = 0;
		uint32_t computeReadyCount = 0;
		bool anyInputCopy = false;
		for (uint32_t i = 0; i < 8; ++i)
		{
			if (!inputs[i])
				continue;
			VkImage xvkImg = xvk::ImageOf(inputs[i]->xvkResource.Get());
			xvkInImgs[i] = xvkImg;
			if (inputs[i]->zeroCopy)
			{
				computeReady[computeReadyCount++] = MakeImageBarrier(inputs[i]->vkImage, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
					0, VK_ACCESS_SHADER_READ_BIT);
			}
			else
			{
				anyInputCopy = true;
				copyPreIn[copyPreInCount++] = MakeImageBarrier(inputs[i]->vkImage, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
					0, VK_ACCESS_TRANSFER_READ_BIT);
				copyPreIn[copyPreInCount++] = MakeImageBarrier(xvkImg, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
					VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
				computeReady[computeReadyCount++] = MakeImageBarrier(xvkImg, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
					VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
			}
		}
		for (uint32_t i = 0; i < batch.frameCount; ++i)
		{
			if (outImports[i]->zeroCopy)
			{
				computeReady[computeReadyCount++] = MakeImageBarrier(outImports[i]->vkImage, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
					0, VK_ACCESS_SHADER_WRITE_BIT);
			}
		}
		if (copyPreInCount)
			gBridge.vkCmdPipelineBarrier(cmd,
				VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
				VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, copyPreInCount, copyPreIn);
		if (anyInputCopy)
		{
			for (uint32_t i = 0; i < 8; ++i)
			{
				if (inputs[i] && !inputs[i]->zeroCopy)
					RecordCopyImage(gBridge, cmd, inputs[i]->vkImage, xvkInImgs[i], inputs[i]->width, inputs[i]->height);
			}
		}
		if (computeReadyCount)
			gBridge.vkCmdPipelineBarrier(cmd,
				anyInputCopy ? (VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT) : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
				VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
				0, 0, nullptr, 0, nullptr, computeReadyCount, computeReady);

		// Record the entire XeFG batch (all 28 layers, with 17 INT8 layers on hardware VK_KHR_cooperative_matrix).
		xefgd_exec_params_t vkParams{};
		vkParams.prev = batch.prevData;
		vkParams.prev.backBuffer.pResource = prevBB->xvkResource.Get();
		vkParams.prev.depth.pResource = prevD->xvkResource.Get();
		vkParams.prev.motionVectors.pResource = prevMV->xvkResource.Get();
		vkParams.prev.hudlessColor.pResource = prevHL ? prevHL->xvkResource.Get() : nullptr;

		vkParams.next = batch.nextData;
		vkParams.next.backBuffer.pResource = nextBB->xvkResource.Get();
		vkParams.next.depth.pResource = nextD->xvkResource.Get();
		vkParams.next.motionVectors.pResource = nextMV->xvkResource.Get();
		vkParams.next.hudlessColor.pResource = nextHL ? nextHL->xvkResource.Get() : nullptr;

		vkParams.ppOutputs = xvkOutPtrs;
		vkParams.pOutputBases = batch.outputBases;
		vkParams.numInterpolatedFrames = static_cast<uint8_t>(batch.frameCount);
		vkParams.networkScales = FineFlow::Scales(Plugin::options.fineFlow.load(std::memory_order_relaxed), batch.settings.model);
		vkParams.firstFrameIndex = 0;
		vkParams.frameCount = static_cast<uint8_t>(batch.frameCount);
		vkParams.uiCompositionEnabled = batch.settings.uiMode != XEFGD_UI_MODE_AUTO;

		bool listReady = false;
		if (!gBridge.xvkList)
		{
			listReady = SUCCEEDED(gBridge.xvkDevice->CreateCommandList(
				0, D3D12_COMMAND_LIST_TYPE_DIRECT, gBridge.xvkAlloc.Get(), nullptr, IID_PPV_ARGS(&gBridge.xvkList))) &&
				gBridge.xvkList != nullptr;
		}
		else
		{
			listReady = SUCCEEDED(gBridge.xvkAlloc->Reset()) &&
				SUCCEEDED(gBridge.xvkList->Reset(gBridge.xvkAlloc.Get(), nullptr));
		}

		if (listReady)
		{
			if (VulkanPolicy::GetWmmaLdsStrideMode() == 1 && !xvk::HasCoopMatrixStride5(gBridge.xvkDevice.Get()) &&
				!gBridge.stride5UnavailableWarned)
			{
				gBridge.stride5UnavailableWarned = true;
				Log::Warn("WMMA Stride 5 requested in menu, but stride5 SPIR-V set is unavailable; continuing on Stride 4");
			}
			// Use BOTTOM_OF_PIPE for both timestamps so prior input copies finish before the start mark.
			if (gBridge.gpuBenchPool)
			{
				xvk::ResetCoopMatrixBatchStride(gBridge.xvkDevice.Get());
				gBridge.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, gBridge.gpuBenchPool, vkSlot * 2u + 0u);
			}
			if (sampleLayerTimestamps)
			{
				xvk::CoopMatrixLayerTimestamps& stamps = gBridge.layerBenchSlot[vkSlot];
				stamps = {};
				stamps.pool = gBridge.layerBenchPool;
				stamps.firstQuery = vkSlot * kLayerBenchQueriesPerSlot;
				stamps.capacity = kLayerBenchQueriesPerSlot;
				stamps.size = (uint64_t{ gBridge.lastRenderW } << 48u) ^ (uint64_t{ gBridge.lastRenderH } << 32u) ^ (uint64_t{ gBridge.lastOutputW } << 16u) ^ gBridge.lastOutputH;
				xvk::SetCoopMatrixLayerTimestamps(gBridge.xvkDevice.Get(), &stamps);
			}
			else
				xvk::SetCoopMatrixLayerTimestamps(gBridge.xvkDevice.Get(), nullptr); // whose turn it is, without the times
			if (gBridge.passBenchPool)
			{
				xvk::PassTimestamps& passStamps = gBridge.passBenchSlot[vkSlot];
				passStamps.pool = gBridge.passBenchPool;
				passStamps.firstQuery = vkSlot * kPassBenchQueriesPerSlot;
				passStamps.capacity = kPassBenchQueriesPerSlot;
				passStamps.used = 0;
				passStamps.dropped = 0;
				xvk::SetPassTimestamps(gBridge.xvkDevice.Get(), &passStamps);
			}
			const xefgd_result_t res = XeFG::Execute(gBridge.xefgContext, gBridge.xvkList.Get(), vkParams);
			gBridge.xvkList->Close();
			if (sampleLayerTimestamps)
				xvk::SetCoopMatrixLayerTimestamps(gBridge.xvkDevice.Get(), nullptr);
			if (gBridge.passBenchPool)
				xvk::SetPassTimestamps(gBridge.xvkDevice.Get(), nullptr);
			execOk = (res == XEFGD_RESULT_SUCCESS);
			if (execOk)
				xefg_cuda::NoteDeltaWarpD3d12Execute();
			if (gBridge.gpuBenchPool)
			{
				uint32_t s4 = 0u, s5 = 0u, fb = 0u;
				xvk::ConsumeCoopMatrixBatchStride(gBridge.xvkDevice.Get(), s4, s5, fb);
				gBridge.gpuBenchSlotStride[vkSlot] = VulkanPolicy::ClassifyBatchStride(s4, s5, fb);
			}
			if (execOk && gBridge.gpuBenchPool)
				gBridge.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, gBridge.gpuBenchPool, vkSlot * 2u + 1u);
		}
		if (execOk)
			xvk::EndRecording(gBridge.xvkDevice.Get());
		else
			xvk::CancelRecording(gBridge.xvkDevice.Get());
	}

	if (!execOk)
	{
		gBridge.vkEndCommandBuffer(cmd);
		return false;
	}

	// Publish generated outputs back to D3D12. Zero-copy outputs were written directly by XeFG compute
	// and only need a single release barrier; non-zero-copy fallbacks copy xvkOut -> shared vkImage first.
	VkImageMemoryBarrier preOut[kMaxFrames * 2]{};
	VkImageMemoryBarrier postOut[kMaxFrames]{};
	VkImage xvkOutImgs[kMaxFrames]{};
	uint32_t preOutCount = 0;
	uint32_t postOutCount = 0;
	bool anyOutputCopy = false;
	for (uint32_t i = 0; i < batch.frameCount; ++i)
	{
		if (outImports[i]->zeroCopy)
		{
			postOut[postOutCount++] = MakeImageBarrier(outImports[i]->vkImage, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
				VK_ACCESS_SHADER_WRITE_BIT, 0);
		}
		else
		{
			anyOutputCopy = true;
			VkImage xvkOut = xvk::ImageOf(outImports[i]->xvkResource.Get());
			xvkOutImgs[i] = xvkOut;
			preOut[preOutCount++] = MakeImageBarrier(xvkOut, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
				VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
			preOut[preOutCount++] = MakeImageBarrier(outImports[i]->vkImage, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
				0, VK_ACCESS_TRANSFER_WRITE_BIT);
			postOut[postOutCount++] = MakeImageBarrier(outImports[i]->vkImage, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
				VK_ACCESS_TRANSFER_WRITE_BIT, 0);
		}
	}
	if (preOutCount)
		gBridge.vkCmdPipelineBarrier(cmd,
			VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
			VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, preOutCount, preOut);
	if (anyOutputCopy)
	{
		for (uint32_t i = 0; i < batch.frameCount; ++i)
		{
			if (!outImports[i]->zeroCopy)
				RecordCopyImage(gBridge, cmd, xvkOutImgs[i], outImports[i]->vkImage, outImports[i]->width, outImports[i]->height);
		}
	}
	if (postOutCount)
		gBridge.vkCmdPipelineBarrier(cmd,
			anyOutputCopy ? (VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT) : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
			VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
			0, 0, nullptr, 0, nullptr, postOutCount, postOut);

	if (gBridge.vkEndCommandBuffer(cmd) != VK_SUCCESS)
	{
		xvk::DiscardLastRecording(gBridge.xvkDevice.Get());
		return false;
	}

	uint64_t slotToken = gBridge.nextSlotToken++;
	if (slotToken == 0)
		slotToken = gBridge.nextSlotToken++;
	gBridge.vkSlotOwner[vkSlot] = slotToken;
	batch.keptImports = std::move(batchImports);
	batch.preRecorded = true;
	batch.anyOutputCopy = anyOutputCopy;
	batch.vkSlot = vkSlot;
	batch.vkSlotToken = slotToken;
	batch.contextEpoch = gBridge.contextEpoch;
	return true;
}

void SubmitBatchOnQueue(ID3D12CommandQueue* queue, ExecuteCommandListsFn origExec, PendingBatch& batch) noexcept
{
	std::lock_guard lock(gBridge.mutex);
	struct SlotReleaseGuard
	{
		uint32_t slot = kRingSize;
		uint64_t token = 0;
		void ReleaseNow() noexcept
		{
			if (slot < kRingSize && token != 0 && gBridge.vkSlotOwner[slot] == token)
				gBridge.vkSlotOwner[slot] = 0;
			slot = kRingSize;
			token = 0;
		}
		~SlotReleaseGuard() { ReleaseNow(); }
	} slotGuard{ batch.preRecorded ? batch.vkSlot : kRingSize, batch.preRecorded ? batch.vkSlotToken : 0 };

	// If the bridge is temporarily inactive/rebuilding or a concurrent context change invalidated this batch,
	// never execute or re-record stale frame data onto a mismatched context; copy the real frame (nextBackbuffer)
	// into every matching output texture via PostCopyRing so the game always presents a valid frame.
	if (!gBridge.active.load(std::memory_order_acquire) || !gBridge.xefgContext ||
		batch.contextEpoch != gBridge.contextEpoch || !SameContextSettings(gBridge.contextSettings, batch.settings))
	{
		slotGuard.ReleaseNow();
		gBridge.fallbacks.fetch_add(1, std::memory_order_relaxed);
		gBridge.staleFallbackBatches.fetch_add(1, std::memory_order_relaxed);
		RunRealFrameFallbackLocked(queue, origExec, batch);
		return;
	}
	const bool validOwnership = batch.preRecorded &&
		batch.vkSlot < kRingSize && batch.vkSlotToken != 0 && gBridge.vkSlotOwner[batch.vkSlot] == batch.vkSlotToken;
	if (!validOwnership)
	{
		slotGuard.ReleaseNow();
		if (!RecordVulkanBatchLocked(batch))
		{
			gBridge.fallbacks.fetch_add(1, std::memory_order_relaxed);
			return;
		}
		slotGuard.slot = batch.vkSlot;
		slotGuard.token = batch.vkSlotToken;
	}
	const uint32_t vkSlot = batch.vkSlot;
	const bool anyOutputCopy = batch.anyOutputCopy;
	VkCommandBuffer cmd = gBridge.cmdBufs[vkSlot];

	// Match fence and post-copy command list device layer (wrapper vs unwrapped native) to the queue.
	ComPtr<ID3D12Device> queueDev;
	const bool isNativeQueue = SUCCEEDED(queue->GetDevice(IID_PPV_ARGS(&queueDev))) && queueDev &&
		gBridge.nativeD3DDevice && queueDev.Get() == gBridge.nativeD3DDevice.Get() &&
		gBridge.nativeD3DDevice.Get() != gBridge.d3dDevice.Get();
	ID3D12Fence* useFence = (isNativeQueue && gBridge.nativeSharedFence)
		? gBridge.nativeSharedFence.Get()
		: gBridge.sharedFence.Get();
	ID3D12Device* ringDev = (isNativeQueue && gBridge.nativeD3DDevice)
		? gBridge.nativeD3DDevice.Get()
		: gBridge.d3dDevice.Get();

	// Optional D3D12-side bridge stall timer (active alongside wmma_gpu_bench):
	// records D3D12 GPU ts[0] immediately before Signal and ts[1] immediately after Wait (before post-copies)
	// so (d3d12_stall_p50_ms - vk_exec_p50_ms) isolates pure bridge sync + context-switch overhead.
	PostCopyRing* preparedRing = nullptr;
	Bridge::QueueFenceEntry* preparedQf = nullptr;
	uint32_t preparedSlot = 0;
	bool preparedSlotReady = false;
	bool preTsRecorded = false;
	if (gBridge.gpuBenchPool && !batch.copies.empty())
	{
		const D3D12_COMMAND_LIST_TYPE qType = queue->GetDesc().Type;
		const D3D12_COMMAND_LIST_TYPE useType = (qType == D3D12_COMMAND_LIST_TYPE_COMPUTE)
			? D3D12_COMMAND_LIST_TYPE_COMPUTE
			: D3D12_COMMAND_LIST_TYPE_DIRECT;
		PostCopyRing& ring = isNativeQueue
			? ((useType == D3D12_COMMAND_LIST_TYPE_COMPUTE) ? gBridge.nativeComputeRing : gBridge.nativeDirectRing)
			: ((useType == D3D12_COMMAND_LIST_TYPE_COMPUTE) ? gBridge.computeRing : gBridge.directRing);
		if (EnsurePostCopyRing(ringDev, useType, ring))
		{
			ReapCompletedParkedAllocsLocked(ring);
			auto* qf = EnsureQueueFenceLocked(queue, ringDev);
			if (qf && qf->fence)
			{
				const uint32_t slot = ring.cursor++ % kRingSize;
				const auto postWaitStart = std::chrono::steady_clock::now();
				bool slotReady = WaitSlotOrParkedReadyLocked(ring.slotQueue[slot].Get(), ring.slotFence[slot].Get(),
					ring.doneFence[slot], ring.slotSignalPending[slot], 500u);
				const uint64_t postWaitUs = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
					std::chrono::steady_clock::now() - postWaitStart).count());
				if (gBridge.gpuBenchPool)
				{
					gBridge.benchCapacityWaitUs.fetch_add(postWaitUs, std::memory_order_relaxed);
					gBridge.benchCapacitySamples.fetch_add(1u, std::memory_order_relaxed);
				}
				bool slotParked = false;
				if (!slotReady)
				{
					ComPtr<ID3D12CommandAllocator> spare;
					if (ring.parkedAllocs.size() < 16u &&
						SUCCEEDED(ringDev->CreateCommandAllocator(useType, IID_PPV_ARGS(&spare))) && spare)
					{
						ring.parkedAllocs.push_back({
							std::move(ring.alloc[slot]),
							std::move(ring.slotQueue[slot]),
							std::move(ring.slotFence[slot]),
							ring.doneFence[slot],
							ring.slotSignalPending[slot],
							std::move(ring.slotResources[slot]),
							std::move(ring.slotImports[slot])
						});
						ring.alloc[slot] = std::move(spare);
						ring.doneFence[slot] = 0;
						ring.slotSignalPending[slot] = false;
						ring.tsPending[slot] = false;
						slotReady = true;
						slotParked = true;
						Log::Warn("D3D12->Vulkan WMMA bridge: post-copy fence timed out (500 ms), parked busy allocator (parked={})",
							ring.parkedAllocs.size());
					}
				}
				preparedRing = &ring;
				preparedQf = qf;
				preparedSlot = slot;
				preparedSlotReady = slotReady;

				if (slotReady && !slotParked && EnsurePostCopyTimestampResources(ringDev, useType, ring))
				{
					if (ring.tsPending[slot] && ring.tsMapped)
					{
						const uint64_t ts0 = ring.tsMapped[slot * 2u + 0u];
						const uint64_t ts1 = ring.tsMapped[slot * 2u + 1u];
						uint64_t qFreq = 0;
						if (SUCCEEDED(queue->GetTimestampFrequency(&qFreq)) && qFreq > 0 && ts1 >= ts0)
						{
							const float stallMs = static_cast<float>(
								static_cast<double>(ts1 - ts0) * 1000.0 / static_cast<double>(qFreq));
							gBridge.benchResourceWaitUs.fetch_add(static_cast<uint64_t>(stallMs * 1000.0f), std::memory_order_relaxed);
							gBridge.benchResourceSamples.fetch_add(1u, std::memory_order_relaxed);
							const auto rep = gBridge.d3d12BridgeBenchWindow.Sample(stallMs, ring.tsFrames[slot]);
							if (rep.ready)
							{
								const uint64_t dUs = gBridge.benchDeadlineWaitUs.exchange(0, std::memory_order_relaxed);
								const uint64_t dN = gBridge.benchDeadlineSamples.exchange(0, std::memory_order_relaxed);
								const uint64_t cUs = gBridge.benchCapacityWaitUs.exchange(0, std::memory_order_relaxed);
								const uint64_t cN = gBridge.benchCapacitySamples.exchange(0, std::memory_order_relaxed);
								const uint64_t rUs = gBridge.benchResourceWaitUs.exchange(0, std::memory_order_relaxed);
								const uint64_t rN = gBridge.benchResourceSamples.exchange(0, std::memory_order_relaxed);
								const float deadlineAvgMs = dN ? (static_cast<float>(dUs) / (1000.0f * static_cast<float>(dN))) : 0.0f;
								const float capacityAvgMs = cN ? (static_cast<float>(cUs) / (1000.0f * static_cast<float>(cN))) : 0.0f;
								const float resourceAvgMs = rN ? (static_cast<float>(rUs) / (1000.0f * static_cast<float>(rN))) : 0.0f;
								Log::Info(
									"wmma_bridge_bench \"scope\":\"d3d12_signal_to_wait\",\"stride\":{},\"batches\":{},\"gen_frames\":{},"
									"\"d3d12_stall_avg_ms\":{:.3f},\"d3d12_stall_p50_ms\":{:.3f},\"d3d12_stall_p95_ms\":{:.3f},"
									"\"d3d12_stall_min_ms\":{:.3f},\"d3d12_stall_max_ms\":{:.3f},"
									"\"wait_deadline_avg_ms\":{:.3f},\"wait_capacity_avg_ms\":{:.3f},\"wait_resource_avg_ms\":{:.3f},"
									"\"append_same_cmdlist\":{},\"append_sep_cmdlist\":{},\"direct_zero_copy_outs\":{}",
									VulkanPolicy::BatchStrideTag(gBridge.gpuBenchActiveStride),
									rep.batches, rep.genFrames, rep.batchAvgMs, rep.batchP50Ms, rep.batchP95Ms,
									rep.batchMinMs, rep.batchMaxMs,
									deadlineAvgMs, capacityAvgMs, resourceAvgMs,
									gBridge.appendSameCmdList.exchange(0, std::memory_order_relaxed),
									gBridge.appendSeparateCmdList.exchange(0, std::memory_order_relaxed),
									gBridge.directZeroCopyOuts.exchange(0, std::memory_order_relaxed));
							}
						}
						ring.tsPending[slot] = false;
					}
					if (SUCCEEDED(ring.preTsAlloc[slot]->Reset()) &&
						SUCCEEDED(ring.preTsList[slot]->Reset(ring.preTsAlloc[slot].Get(), nullptr)))
					{
						ring.preTsList[slot]->EndQuery(ring.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, slot * 2u + 0u);
						if (SUCCEEDED(ring.preTsList[slot]->Close()))
						{
							ID3D12CommandList* preLists[1] = { ring.preTsList[slot].Get() };
							origExec(queue, 1, preLists);
							preTsRecorded = true;
						}
					}
				}
			}
		}
	}

	auto sealPreTsOnEarlyExit = [&]() noexcept {
		if (!preTsRecorded || !preparedRing || !preparedQf || !preparedQf->fence)
			return;
		const uint64_t qVal = ++preparedQf->nextValue;
		preparedRing->slotQueue[preparedSlot] = queue;
		preparedRing->slotFence[preparedSlot] = preparedQf->fence;
		if (SUCCEEDED(queue->Signal(preparedQf->fence.Get(), qVal)))
		{
			preparedQf->lastSignaled = qVal;
			preparedRing->doneFence[preparedSlot] = qVal;
			preparedRing->slotSignalPending[preparedSlot] = false;
		}
		else
		{
			preparedRing->doneFence[preparedSlot] = qVal;
			preparedRing->slotSignalPending[preparedSlot] = true;
		}
	};

	// 1) D3D12 signals Vulkan that CaptureRealFrame copies are complete.
	const uint64_t waitVal = gBridge.fenceValue.fetch_add(1, std::memory_order_acq_rel) + 1;
	const uint64_t signalVal = gBridge.fenceValue.fetch_add(1, std::memory_order_acq_rel) + 1;
	if (FAILED(queue->Signal(useFence, waitVal)))
	{
		sealPreTsOnEarlyExit();
		gBridge.fallbacks.fetch_add(1, std::memory_order_relaxed);
		return;
	}

	// 2) Vulkan runs the entire XeFG batch (all 17 hardware WMMA INT8 layers) in one submission.
	// Use Vulkan 1.3 vkQueueSubmit2 (synchronization2) to avoid OptiScaler's Vulkan_wDx12::hk_vkQueueSubmit hook.
	VkSemaphoreSubmitInfo waitSemInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
	waitSemInfo.semaphore = gBridge.sharedSemaphore;
	waitSemInfo.value = waitVal;
	waitSemInfo.stageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;

	VkCommandBufferSubmitInfo cmdInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
	cmdInfo.commandBuffer = cmd;

	VkSemaphoreSubmitInfo signalSemInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
	signalSemInfo.semaphore = gBridge.sharedSemaphore;
	signalSemInfo.value = signalVal;
	signalSemInfo.stageMask = anyOutputCopy ? VK_PIPELINE_STAGE_2_COPY_BIT : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;

	VkSubmitInfo2 submitInfo{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
	submitInfo.waitSemaphoreInfoCount = 1;
	submitInfo.pWaitSemaphoreInfos = &waitSemInfo;
	submitInfo.commandBufferInfoCount = 1;
	submitInfo.pCommandBufferInfos = &cmdInfo;
	submitInfo.signalSemaphoreInfoCount = 1;
	submitInfo.pSignalSemaphoreInfos = &signalSemInfo;

	const VkResult submitRes = gBridge.vkQueueSubmit2(gBridge.queue, 1, &submitInfo, VK_NULL_HANDLE);
	if (submitRes != VK_SUCCESS)
	{
		sealPreTsOnEarlyExit();
		gBridge.fallbacks.fetch_add(1, std::memory_order_relaxed);
		if (submitRes == VK_ERROR_DEVICE_LOST)
			MarkBridgeFaultLocked("vkQueueSubmit2", static_cast<int>(submitRes));
		return;
	}
	gBridge.vkSlotDoneFence[vkSlot] = signalVal;
	if (gBridge.gpuBenchPool)
	{
		gBridge.gpuBenchSlotPending[vkSlot] = true;
		gBridge.gpuBenchSlotFrames[vkSlot] = batch.frameCount;
	}
	if (gBridge.layerBenchPool)
	{
		gBridge.layerBenchSlotPending[vkSlot] = gBridge.layerBenchSlot[vkSlot].used >= 2u;
		gBridge.layerBenchSlotFrames[vkSlot] = batch.frameCount;
	}
	if (gBridge.passBenchPool)
	{
		gBridge.passBenchSlotPending[vkSlot] = gBridge.passBenchSlot[vkSlot].used >= 2u;
		gBridge.passBenchSlotFrames[vkSlot] = batch.frameCount;
	}
	const uint64_t prevSubmitted = gBridge.lastSubmittedVkFence.exchange(signalVal, std::memory_order_acq_rel);
	gBridge.prevSubmittedVkFence.store(prevSubmitted, std::memory_order_release);
	gBridge.lastSignaledBridgeFence.store(signalVal, std::memory_order_release);

	// 3) D3D12 waits on Vulkan completion (GPU-side wait, zero CPU stall).
	StallWatchdog::RecordModFence(useFence, signalVal);
	StallWatchdog::RecordGpuWait("vk_wmma_shared_wait", useFence, signalVal);
	queue->Wait(useFence, signalVal);

	uint64_t batchDoneFence = signalVal;

	// 4) Copy generated shared outputs into the game's output texture(s) on D3D12.
	if (!batch.copies.empty())
	{
		PostCopyRing* activeRing = preparedRing;
		Bridge::QueueFenceEntry* activeQf = preparedQf;
		uint32_t slot = preparedSlot;
		bool slotReady = preparedSlotReady;
		if (!activeRing)
		{
			const D3D12_COMMAND_LIST_TYPE qType = queue->GetDesc().Type;
			const D3D12_COMMAND_LIST_TYPE useType = (qType == D3D12_COMMAND_LIST_TYPE_COMPUTE)
				? D3D12_COMMAND_LIST_TYPE_COMPUTE
				: D3D12_COMMAND_LIST_TYPE_DIRECT;
			PostCopyRing& ring = isNativeQueue
				? ((useType == D3D12_COMMAND_LIST_TYPE_COMPUTE) ? gBridge.nativeComputeRing : gBridge.nativeDirectRing)
				: ((useType == D3D12_COMMAND_LIST_TYPE_COMPUTE) ? gBridge.computeRing : gBridge.directRing);

			if (EnsurePostCopyRing(ringDev, useType, ring))
			{
				ReapCompletedParkedAllocsLocked(ring);
				auto* qf = EnsureQueueFenceLocked(queue, ringDev);
				if (qf && qf->fence)
				{
					slot = ring.cursor++ % kRingSize;
					slotReady = WaitSlotOrParkedReadyLocked(ring.slotQueue[slot].Get(), ring.slotFence[slot].Get(),
						ring.doneFence[slot], ring.slotSignalPending[slot], 500u);
					if (!slotReady)
					{
						// Never reset a command allocator that the GPU may still be reading (f5low-fg ROBUSTNESS.md):
						// park the busy allocator TOGETHER with its owning queue, private fence, doneValue, and signalPending state.
						ComPtr<ID3D12CommandAllocator> spare;
						if (ring.parkedAllocs.size() < 16u &&
							SUCCEEDED(ringDev->CreateCommandAllocator(useType, IID_PPV_ARGS(&spare))) && spare)
						{
							ring.parkedAllocs.push_back({
								std::move(ring.alloc[slot]),
								std::move(ring.slotQueue[slot]),
								std::move(ring.slotFence[slot]),
								ring.doneFence[slot],
								ring.slotSignalPending[slot],
								std::move(ring.slotResources[slot]),
								std::move(ring.slotImports[slot])
							});
							ring.alloc[slot] = std::move(spare);
							ring.doneFence[slot] = 0;
							ring.slotSignalPending[slot] = false;
							slotReady = true;
							Log::Warn("D3D12->Vulkan WMMA bridge: post-copy fence timed out (500 ms), parked busy allocator (parked={})",
								ring.parkedAllocs.size());
						}
					}
					activeRing = &ring;
					activeQf = qf;
				}
			}
		}
		if (activeRing && activeQf && activeQf->fence)
		{
			PostCopyRing& ring = *activeRing;
			auto* qf = activeQf;
			if (slotReady &&
					SUCCEEDED(ring.alloc[slot]->Reset()) &&
					SUCCEEDED(ring.list[slot]->Reset(ring.alloc[slot].Get(), nullptr)))
				{
					ring.slotResources[slot].clear();
					ring.slotImports[slot].clear();
					ring.slotResources[slot].reserve(batch.copies.size() * 2u);
					for (const auto& cp : batch.copies)
					{
						ring.slotResources[slot].push_back(cp.sharedOutput);
						ring.slotResources[slot].push_back(cp.gameOutput);
					}
					// Keep all batch SharedImports alive until THIS queue's private post-copy fence completes
					// so ReapRetiredLocked(false) can never destroy an evicted import while Direct/Compute copy is still running.
					ring.slotImports[slot] = batch.keptImports;
					if (preTsRecorded && ring.tsReady && ring.tsHeap && ring.tsReadback)
					{
						ring.list[slot]->EndQuery(ring.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, slot * 2u + 1u);
						ring.list[slot]->ResolveQueryData(ring.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP,
							slot * 2u, 2u, ring.tsReadback.Get(), static_cast<UINT64>(slot) * 2u * sizeof(uint64_t));
						ring.tsPending[slot] = true;
						ring.tsFrames[slot] = batch.frameCount;
					}
					RecordD3D12CopiesBatched(ring.list[slot].Get(), batch.copies);
					const HRESULT closeHr = ring.list[slot]->Close();
					if (SUCCEEDED(closeHr) && BridgeFaultTest::ShouldInjectCloseFail())
					{
						Log::Warn("WARNING: D3D12->Vulkan WMMA bridge: TestCloseFail (skipping ExecuteCommandLists)");
					}
					else if (SUCCEEDED(closeHr))
					{
						BridgeFaultTest::MaybeInjectQueueStall(bridge_fault_test::Kind::Wmma, ringDev, queue);
						ID3D12CommandList* postLists[1] = { ring.list[slot].Get() };
						origExec(queue, 1, postLists);

						const uint64_t doneVal = gBridge.fenceValue.fetch_add(1, std::memory_order_acq_rel) + 1;
						if (SUCCEEDED(queue->Signal(useFence, doneVal)))
						{
							gBridge.lastSignaledBridgeFence.store(doneVal, std::memory_order_release);
							batchDoneFence = doneVal;
						}
						const uint64_t qVal = ++qf->nextValue;
						ring.slotQueue[slot] = queue;
						ring.slotFence[slot] = qf->fence;
						if (SUCCEEDED(queue->Signal(qf->fence.Get(), qVal)))
						{
							qf->lastSignaled = qVal;
							ring.doneFence[slot] = qVal;
							ring.slotSignalPending[slot] = false;
						}
						else
						{
							// Private signal failed after submit: never fall back to shared useFence.
							// Block slot reuse and teardown until a retry signal on this exact queue succeeds and completes.
							ring.doneFence[slot] = qVal;
							ring.slotSignalPending[slot] = true;
						}
					}
			}
		}
	}

	// If ForgetResource evicted any import while this batch was outside gBridge.pending (between record and push,
	// or between pop and submit), bind its deferred destruction to THIS batch's exact GPU completion fence.
	if (!batch.keptImports.empty())
	{
		const auto retireAfter = std::chrono::steady_clock::now() + std::chrono::milliseconds(150);
		for (auto& imp : batch.keptImports)
		{
			if (!imp || !imp->evicted)
				continue;
			bool updated = false;
			for (auto& r : gBridge.retiredImports)
			{
				if (r.imp.get() == imp.get())
				{
					if (batchDoneFence > r.retireFence)
						r.retireFence = batchDoneFence;
					if (retireAfter > r.retireAfter)
						r.retireAfter = retireAfter;
					updated = true;
					break;
				}
			}
			if (!updated)
			{
				gBridge.retiredImports.push_back({ batchDoneFence, retireAfter, imp });
				gBridge.retiredCount.store(gBridge.retiredImports.size() + gBridge.retiredContexts.size(), std::memory_order_release);
			}
		}
		batch.keptImports.clear();
	}

	gBridge.batches.fetch_add(1, std::memory_order_relaxed);
}

ComPtr<ID3D12Device> UnwrapNativeDevice(ID3D12Device* device) noexcept
{
	ComPtr<ID3D12Fence> probeFence;
	ComPtr<ID3D12Device> native;
	if (device && SUCCEEDED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&probeFence))) &&
		SUCCEEDED(probeFence->GetDevice(IID_PPV_ARGS(&native))) && native)
	{
		return native;
	}
	return device;
}

bool HasExtension(const std::vector<VkExtensionProperties>& exts, const char* name, uint32_t* specOut = nullptr) noexcept
{
	for (const auto& e : exts)
	{
		if (std::strcmp(e.extensionName, name) == 0)
		{
			if (specOut)
				*specOut = e.specVersion;
			return true;
		}
	}
	return false;
}
} // namespace

bool CanShareTexture(const D3D12_RESOURCE_DESC& desc) noexcept
{
	if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D)
		return false;
	if (desc.SampleDesc.Count > 1)
		return false;
	if (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)
		return false;
	return DxgiToVkFormat(desc.Format) != VK_FORMAT_UNDEFINED;
}

bool Active() noexcept
{
	return gBridge.active.load(std::memory_order_acquire);
}

bool ContextReady() noexcept
{
	return gBridge.active.load(std::memory_order_acquire) && gBridge.contextReady.load(std::memory_order_acquire);
}

bool WantsSharedTextures() noexcept
{
	return gBridge.active.load(std::memory_order_acquire) ||
		gBridge.recoveryNeeded.load(std::memory_order_acquire) ||
		gBridge.recoveryInFlight.load(std::memory_order_acquire);
}

bool TeardownVulkanLocked() noexcept
{
	gBridge.contextReady.store(false, std::memory_order_release);
	gBridge.active.store(false, std::memory_order_release);
	gBridge.hookAdmission.Close();
	if (!Log::IsProcessShuttingDown())
		gBridge.hookAdmission.WaitDrained(250u);

	// Wait (bounded) for any ScheduleBatch thread currently inside outside-mutex vkWaitSemaphores
	// before destroying gBridge.sharedSemaphore or gBridge.device.
	for (uint32_t i = 0; i < 150u && gBridge.paceWaitActive.load(std::memory_order_acquire) > 0u; ++i)
		Sleep(1);
	if (gBridge.paceWaitActive.load(std::memory_order_acquire) > 0u)
		return false;

	// Drain in-flight Vulkan submissions (including any pending XeFG::Init upload fence and PostCopyRing timeline value).
	// If the device is still alive (not VK_ERROR_DEVICE_LOST) and the queue did not finish draining, abort teardown
	// and defer retry instead of freeing in-use resources.
	bool deviceLost = false;
	const bool drained = DrainVulkanQueueLocked(500'000'000ull, &deviceLost);
	if (!drained && !deviceLost)
	{
		Log::Warn("D3D12VulkanWmma: teardown deferred (vk_queue busy, fences_pending=init:{} slots:{})",
			gBridge.pendingInitUploads.size(), gBridge.pendingCount.load(std::memory_order_acquire));
		return false;
	}

	// Explicitly verify EVERY D3D12 PostCopyRing (all active slots AND parked allocators) and EVERY
	// tracked ID3D12CommandQueue's own private completion fence finished before resetting rings or freeing imports.
	// Using per-queue fences guarantees a faster Compute queue can never mask an in-flight Direct queue copy.
	if (!DrainPostCopyRingLocked(gBridge.directRing, 500u) ||
		!DrainPostCopyRingLocked(gBridge.computeRing, 500u) ||
		!DrainPostCopyRingLocked(gBridge.nativeDirectRing, 500u) ||
		!DrainPostCopyRingLocked(gBridge.nativeComputeRing, 500u))
		return false;
	size_t pendingQueueFences = 0;
	for (const auto& kv : gBridge.queueFences)
	{
		if (kv.second.fence && kv.second.lastSignaled &&
			!WaitFenceCpu(kv.second.fence.Get(), gBridge.fenceEvent, kv.second.lastSignaled, 500u))
			++pendingQueueFences;
	}
	if (pendingQueueFences > 0)
	{
		Log::Warn("D3D12VulkanWmma: teardown deferred (d3d12 fences_pending={} slots={})",
			pendingQueueFences, gBridge.pendingCount.load(std::memory_order_acquire));
		return false;
	}

	// Verify any timed-out matC probe on gBridge.device has completed BEFORE tearing down any
	// Vulkan resource, VkDevice, or parent VkInstance; if still in flight (and device not lost),
	// abort teardown cleanly so a later recovery pass can retry with intact device & instance.
	if (gBridge.device && !VulkanCoopMat::ReapPendingProbes(gBridge.device, true, deviceLost))
		return false;

	// Clean up any remaining pendingInitUploads (only reachable here if deviceLost == true).
	if (!gBridge.pendingInitUploads.empty())
		Log::Warn("D3D12VulkanWmma: exit retire under deviceLost with init fences_pending={}", gBridge.pendingInitUploads.size());
	for (auto& pi : gBridge.pendingInitUploads)
	{
		if (pi.fence && gBridge.device && gBridge.vkDestroyFence)
			gBridge.vkDestroyFence(gBridge.device, pi.fence, nullptr);
		if (pi.ctx)
			XeFG::Destroy(pi.ctx);
	}
	gBridge.pendingInitUploads.clear();

	{
		std::lock_guard plock(gBridge.pendingMutex);
		gBridge.pending.clear();
		gBridge.pendingCount.store(0, std::memory_order_release);
	}

	for (auto& kv : gBridge.imports)
	{
		if (kv.second)
			DestroyImport(gBridge, *kv.second);
	}
	gBridge.imports.clear();
	ReapRetiredLocked(true);
	gBridge.directOutEligible.clear();
	gBridge.importCount.store(0, std::memory_order_release);

	if (gBridge.xefgContext)
	{
		XeFG::Destroy(gBridge.xefgContext);
		gBridge.xefgContext = nullptr;
	}
	// Lifetime invariant: xvkDevice MUST be destroyed before vkDestroyDevice(gBridge.device) below so
	// ~Device() drains all DeferDestroyAfterRecorded callbacks while gBridge.device and its Vulkan
	// function pointers remain valid.
	gBridge.xvkList.Reset();
	gBridge.xvkAlloc.Reset();
	gBridge.xvkDevice.Reset();

	if (gBridge.device)
	{
		if (gBridge.gpuBenchPool && gBridge.vkDestroyQueryPool)
			gBridge.vkDestroyQueryPool(gBridge.device, gBridge.gpuBenchPool, nullptr);
		if (gBridge.layerBenchPool && gBridge.vkDestroyQueryPool)
			gBridge.vkDestroyQueryPool(gBridge.device, gBridge.layerBenchPool, nullptr);
		if (gBridge.passBenchPool && gBridge.vkDestroyQueryPool)
			gBridge.vkDestroyQueryPool(gBridge.device, gBridge.passBenchPool, nullptr);
		if (gBridge.sharedSemaphore && gBridge.vkDestroySemaphore)
			gBridge.vkDestroySemaphore(gBridge.device, gBridge.sharedSemaphore, nullptr);
		if (gBridge.cmdPool && gBridge.vkDestroyCommandPool)
			gBridge.vkDestroyCommandPool(gBridge.device, gBridge.cmdPool, nullptr);
		if (gBridge.vkDestroyDevice)
			gBridge.vkDestroyDevice(gBridge.device, nullptr);
	}
	gBridge.gpuBenchPool = VK_NULL_HANDLE;
	gBridge.layerBenchPool = VK_NULL_HANDLE;
	gBridge.layerBenchFull = false;
	gBridge.layerUsBatchCounter = 0;
	gBridge.layerBenchWindow.Reset();
	gBridge.layerUsWindow.Reset();
	gBridge.passBenchPool = VK_NULL_HANDLE;
	gBridge.passBenchWindow.Reset();
	for (uint32_t i = 0; i < kRingSize; ++i)
	{
		gBridge.layerBenchSlot[i] = {};
		gBridge.layerBenchSlotPending[i] = false;
		gBridge.layerBenchSlotFrames[i] = 0;
		gBridge.passBenchSlot[i].used = 0;
		gBridge.passBenchSlot[i].dropped = 0;
		gBridge.passBenchSlotPending[i] = false;
		gBridge.passBenchSlotFrames[i] = 0;
	}
	gBridge.timestampPeriodNs = 0.0f;
	gBridge.timestampValidBits = 0;
	for (uint32_t i = 0; i < kRingSize; ++i)
	{
		gBridge.gpuBenchSlotPending[i] = false;
		gBridge.gpuBenchSlotFrames[i] = 0;
		gBridge.gpuBenchSlotStride[i] = VulkanPolicy::BatchStrideKind::None;
	}
	gBridge.gpuBenchActiveStride = VulkanPolicy::BatchStrideKind::None;
	gBridge.stride5UnavailableWarned = false;
	gBridge.gpuBenchMixedSkipped = 0;
	gBridge.gpuBenchFallbackSkipped = 0;
	gBridge.gpuBenchSkipLastLogAt = {};
	gBridge.gpuBenchWindow.Reset();
	gBridge.d3d12BridgeBenchWindow.Reset();
	gBridge.appendSameCmdList.store(0, std::memory_order_relaxed);
	gBridge.appendSeparateCmdList.store(0, std::memory_order_relaxed);
	gBridge.globalPriorityHigh = false;
	gBridge.sharedSemaphore = VK_NULL_HANDLE;
	gBridge.cmdPool = VK_NULL_HANDLE;
	for (uint32_t i = 0; i < kRingSize; ++i)
	{
		gBridge.cmdBufs[i] = VK_NULL_HANDLE;
		gBridge.vkSlotDoneFence[i] = 0;
		gBridge.vkSlotOwner[i] = 0;
	}
	gBridge.device = VK_NULL_HANDLE;
	gBridge.queue = VK_NULL_HANDLE;
	gBridge.physical = VK_NULL_HANDLE;

	if (gBridge.instance && gBridge.gipa)
	{
		if (const auto destroyInst = reinterpret_cast<PFN_vkDestroyInstance>(gBridge.gipa(gBridge.instance, "vkDestroyInstance")))
			destroyInst(gBridge.instance, nullptr);
	}
	gBridge.instance = VK_NULL_HANDLE;

	gBridge.sharedFence.Reset();
	gBridge.nativeSharedFence.Reset();
	if (gBridge.fenceEvent)
	{
		CloseHandle(gBridge.fenceEvent);
		gBridge.fenceEvent = nullptr;
	}
	gBridge.fenceValue.store(0, std::memory_order_release);
	gBridge.lastSubmittedVkFence.store(0, std::memory_order_release);
	gBridge.prevSubmittedVkFence.store(0, std::memory_order_release);
	gBridge.lastSignaledBridgeFence.store(0, std::memory_order_release);
	gBridge.vkCursor = 0;

	ResetPostCopyRing(gBridge.directRing);
	ResetPostCopyRing(gBridge.computeRing);
	ResetPostCopyRing(gBridge.nativeDirectRing);
	ResetPostCopyRing(gBridge.nativeComputeRing);
	gBridge.queueFences.clear();

	gBridge.contextFailed = false;
	gBridge.contextFailCount = 0;
	++gBridge.contextEpoch;
	return true;
}


// Runs a one-time 1-workgroup (32-thread) Wave32 16x16x16 cooperative-matrix accumulator layout probe
// during bridge initialization (0 runtime cost per frame) and logs whether the driver's matC[i] lane
// mapping matches RADV's register-only layout (g = lane >> 4, p = lane & 15, C[g + i * 2][p]).
xvk::MatCLayout RunMatCRegisterProbe(PFN_vkGetDeviceProcAddr gdpa,
	PFN_vkGetPhysicalDeviceProperties2 getProps2) noexcept
{
	const auto getMatrixProps = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
		gBridge.gipa(gBridge.instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
	if (!getMatrixProps)
		return xvk::MatCLayout::Unknown;

	VkPhysicalDeviceCooperativeMatrixPropertiesKHR matrix{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR };
	VkPhysicalDeviceSubgroupSizeControlProperties sizes{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES, &matrix };
	VkPhysicalDeviceProperties2 props{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &sizes };
	getProps2(gBridge.physical, &props);
	if (!(matrix.cooperativeMatrixSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
		!(sizes.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
		sizes.minSubgroupSize > 32 || sizes.maxSubgroupSize < 32)
		return xvk::MatCLayout::Unknown;

	std::array<VkCooperativeMatrixPropertiesKHR, 256> shapes{};
	for (auto& shape : shapes)
		shape.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
	uint32_t count = static_cast<uint32_t>(shapes.size());
	if (getMatrixProps(gBridge.physical, &count, shapes.data()) != VK_SUCCESS ||
		std::none_of(shapes.begin(), shapes.begin() + count, [](const auto& shape) {
			return shape.scope == VK_SCOPE_SUBGROUP_KHR && shape.MSize == 16 && shape.NSize == 16 &&
				shape.CType == VK_COMPONENT_TYPE_SINT32_KHR;
		}))
		return xvk::MatCLayout::Unknown;

	return VulkanCoopMat::ProbeMatCLayout(
		gBridge.instance, gBridge.physical, gBridge.device, gBridge.queueFamily, gBridge.queue,
		gBridge.gipa, gdpa, "D3D12->Vulkan WMMA bridge");
}

bool InstallLocked(ID3D12Device* d3dDevice, std::string& reason) noexcept
{
	reason.clear();
	if (gBridge.attempted)
	{
		reason = gBridge.reason;
		return gBridge.active.load(std::memory_order_acquire);
	}
	gBridge.attempted = true;

	auto fail = [&](const char* code) -> bool {
		{
			std::lock_guard rlock(gBridge.reasonMutex);
			gBridge.reason = code;
		}
		reason = code;
		gBridge.active.store(false, std::memory_order_release);
		return false;
	};

	const std::wstring envBridge = EnvString(L"XEFG_D3D12_VULKAN_WMMA");
	if (VulkanPolicy::IsOffWord(envBridge))
		return fail("environment_off");
	if (!VulkanPolicy::IsOnWord(envBridge) && !Plugin::options.d3d12VulkanWmmaBridge.load(std::memory_order_acquire))
		return fail("disabled_in_options");

	if (!d3dDevice)
		return fail("no_d3d12_device");

	if (!VulkanPrograms::Installed().Usable() && !xvk::CanTranslateDxil())
		return fail("no_vulkan_models");

	struct ScopedVulkanHostBypass
	{
		ScopedVulkanHostBypass() noexcept { VulkanHost::SetInternalBridgeBypass(true); }
		~ScopedVulkanHostBypass() noexcept { VulkanHost::SetInternalBridgeBypass(false); }
	} bypassHost;

	// Load vulkan-1.dll dynamically so we have zero link-time dependency on Vulkan.
	if (!gBridge.vulkanDll)
		gBridge.vulkanDll = LoadLibraryW(L"vulkan-1.dll");
	if (!gBridge.vulkanDll)
		return fail("no_vulkan_loader");

	gBridge.gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(gBridge.vulkanDll, "vkGetInstanceProcAddr"));
	if (!gBridge.gipa)
		return fail("no_gipa");

	const auto createInstance = reinterpret_cast<PFN_vkCreateInstance>(gBridge.gipa(VK_NULL_HANDLE, "vkCreateInstance"));
	if (!createInstance)
		return fail("no_create_instance");

	VkApplicationInfo appInfo{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
	appInfo.pApplicationName = "dlssg-to-xefg-wmma";
	appInfo.apiVersion = VK_API_VERSION_1_3;

	VkInstanceCreateInfo instInfo{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
	instInfo.pApplicationInfo = &appInfo;

	VkResult made = createInstance(&instInfo, nullptr, &gBridge.instance);
	if (made != VK_SUCCESS || !gBridge.instance)
	{
		// Often it's a layer that other programs put into every Vulkan instance, an overlay or a recorder. Nothing of this instance is shown, so
		// once more without them. The loader reads this from the environment at each call
		constexpr const wchar_t* kDisable = L"VK_LOADER_LAYERS_DISABLE";
		std::wstring before; // whole, however long, for it is put back
		if (const DWORD all = GetEnvironmentVariableW(kDisable, nullptr, 0))
		{
			before.resize(all);
			before.resize(GetEnvironmentVariableW(kDisable, before.data(), all));
		}
		SetEnvironmentVariableW(kDisable, VulkanPolicy::WithoutImplicitLayers(before).c_str());
		gBridge.instance = VK_NULL_HANDLE;
		const VkResult first = std::exchange(made, createInstance(&instInfo, nullptr, &gBridge.instance));
		SetEnvironmentVariableW(kDisable, before.empty() ? nullptr : before.c_str());
		Log::Info("d3d12_vulkan_wmma \"create_instance\":{},\"without_implicit_layers\":{}", static_cast<int>(first), static_cast<int>(made));
	}
	if (made != VK_SUCCESS || !gBridge.instance)
		return fail("create_instance_failed");

	const auto enumPhys = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(gBridge.gipa(gBridge.instance, "vkEnumeratePhysicalDevices"));
	const auto getProps2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(gBridge.gipa(gBridge.instance, "vkGetPhysicalDeviceProperties2"));
	const auto getFeats2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(gBridge.gipa(gBridge.instance, "vkGetPhysicalDeviceFeatures2"));
	const auto getMemProps = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(gBridge.gipa(gBridge.instance, "vkGetPhysicalDeviceMemoryProperties"));
	const auto getQueueFams = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(gBridge.gipa(gBridge.instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
	const auto enumExts = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(gBridge.gipa(gBridge.instance, "vkEnumerateDeviceExtensionProperties"));
	const auto createDevice = reinterpret_cast<PFN_vkCreateDevice>(gBridge.gipa(gBridge.instance, "vkCreateDevice"));
	const auto gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(gBridge.gipa(gBridge.instance, "vkGetDeviceProcAddr"));

	if (!enumPhys || !getProps2 || !getFeats2 || !getMemProps || !getQueueFams || !enumExts || !createDevice || !gdpa)
		return fail("instance_functions");

	uint32_t physCount = 0;
	if (enumPhys(gBridge.instance, &physCount, nullptr) != VK_SUCCESS || !physCount)
		return fail("no_physical_device");

	std::vector<VkPhysicalDevice> physList(physCount);
	if (enumPhys(gBridge.instance, &physCount, physList.data()) != VK_SUCCESS)
		return fail("no_physical_device");

	// Match exact physical GPU by adapter LUID (immune to DXGI spoofing).
	const LUID d3dLuid = d3dDevice->GetAdapterLuid();
	VkPhysicalDevice matchedPhys = VK_NULL_HANDLE;
	uint32_t matchedVendor = 0;
	uint32_t matchedDeviceId = 0;
	std::string matchedDeviceName;
	for (VkPhysicalDevice pd : physList)
	{
		VkPhysicalDeviceDriverProperties driverProps{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES };
		VkPhysicalDeviceIDProperties idProps{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES, &driverProps };
		VkPhysicalDeviceProperties2 props2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &idProps };
		getProps2(pd, &props2);

		if (props2.properties.apiVersion < VK_API_VERSION_1_3)
			continue;

		if (idProps.deviceLUIDValid == VK_TRUE &&
			std::memcmp(idProps.deviceLUID, &d3dLuid, sizeof(LUID)) == 0)
		{
			matchedPhys = pd;
			matchedVendor = VulkanPolicy::DriverVendor(static_cast<uint32_t>(driverProps.driverID), props2.properties.vendorID);
			matchedDeviceId = props2.properties.deviceID;
			matchedDeviceName = props2.properties.deviceName;
			break;
		}
	}

	if (!matchedPhys)
		return fail("no_luid_match");

	// Verify required device extensions for xvk + VK_KHR_cooperative_matrix + D3D12 Win32 interop.
	uint32_t extCount = 0;
	if (enumExts(matchedPhys, nullptr, &extCount, nullptr) != VK_SUCCESS || !extCount)
		return fail("no_extensions");
	std::vector<VkExtensionProperties> exts(extCount);
	if (enumExts(matchedPhys, nullptr, &extCount, exts.data()) != VK_SUCCESS)
		return fail("no_extensions");

	// Optional diagnostic query: VK_AMD_shader_core_properties2 (active compute units & core features)
	uint32_t amdActiveCUs = 0;
	uint32_t amdCoreFeatures = 0;
	const bool hasAmdShaderCoreProps2 = HasExtension(exts, "VK_AMD_shader_core_properties2");
	if (hasAmdShaderCoreProps2)
	{
		struct LocalAmdShaderCoreProps2
		{
			VkStructureType sType;
			void* pNext;
			VkFlags shaderCoreFeatures;
			uint32_t activeComputeUnitCount;
		} amdCore2{ static_cast<VkStructureType>(1000227000), nullptr, 0, 0 };
		VkPhysicalDeviceProperties2 coreProps2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &amdCore2 };
		getProps2(matchedPhys, &coreProps2);
		amdCoreFeatures = amdCore2.shaderCoreFeatures;
		amdActiveCUs = amdCore2.activeComputeUnitCount;
	}

	uint32_t coopSpec = 0;
	if (!HasExtension(exts, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) ||
		!HasExtension(exts, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME, &coopSpec) ||
		!HasExtension(exts, VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME) ||
		!HasExtension(exts, VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME))
	{
		return fail("missing_interop_or_coopmat_ext");
	}

	const bool hasPipeExecExt = HasExtension(exts, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
	const bool hasMemPrioExt = HasExtension(exts, "VK_EXT_memory_priority");
	// Opt-in only: RDNA 4 Windows A/B tests showed no measurable gain from HIGH over default priority.
	const bool allowHighPrio = VulkanPolicy::IsOnWord(EnvString(L"XEFG_D3D12_VULKAN_WMMA_HIGH_PRIORITY"));
	const char* globalPriorityExtName = nullptr;
	if (allowHighPrio)
	{
		if (HasExtension(exts, VK_KHR_GLOBAL_PRIORITY_EXTENSION_NAME))
			globalPriorityExtName = VK_KHR_GLOBAL_PRIORITY_EXTENSION_NAME;
		else if (HasExtension(exts, VK_EXT_GLOBAL_PRIORITY_EXTENSION_NAME))
			globalPriorityExtName = VK_EXT_GLOBAL_PRIORITY_EXTENSION_NAME;
	}

	// Query supported features so we only enable features the driver actually advertises.
	struct LocalMemPrioFeats { VkStructureType sType; void* pNext; VkBool32 memoryPriority; };
	LocalMemPrioFeats memPrioFeats{ static_cast<VkStructureType>(1000238000), nullptr, VK_FALSE };
	VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pipeExecFeats{
		VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR,
		hasMemPrioExt ? &memPrioFeats : nullptr };
	VkPhysicalDeviceCooperativeMatrixFeaturesKHR coopFeats{
		VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
		hasPipeExecExt ? static_cast<void*>(&pipeExecFeats) : (hasMemPrioExt ? static_cast<void*>(&memPrioFeats) : nullptr) };
	VkPhysicalDeviceVulkan13Features vk13{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &coopFeats };
	VkPhysicalDeviceVulkan12Features vk12{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &vk13 };
	VkPhysicalDeviceVulkan11Features vk11{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &vk12 };
	VkPhysicalDeviceFeatures2 feats2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &vk11 };
	getFeats2(matchedPhys, &feats2);

	if (!coopFeats.cooperativeMatrix || !vk12.timelineSemaphore || !vk12.shaderInt8 ||
		!vk12.storageBuffer8BitAccess || !vk12.vulkanMemoryModel || !vk12.vulkanMemoryModelDeviceScope ||
		!vk13.synchronization2 || !vk13.maintenance4 || !vk13.shaderIntegerDotProduct ||
		!feats2.features.shaderStorageImageExtendedFormats)
	{
		return fail("missing_vulkan13_features");
	}

	// Pick a compute + transfer queue family. RDNA 4 (gfx12) defaults to the graphics queue family (family 0),
	// validated ~0.10-0.11 ms faster per batch in both CPU-bound and GPU-bound 2x2 tests; RDNA 3 and other GPUs
	// default to a dedicated Async Compute family. XEFG_D3D12_VULKAN_WMMA_GFX_QUEUE=0/1 overrides in either direction.
	uint32_t famCount = 0;
	getQueueFams(matchedPhys, &famCount, nullptr);
	if (!famCount)
		return fail("no_queue_family");
	std::vector<VkQueueFamilyProperties> fams(famCount);
	getQueueFams(matchedPhys, &famCount, fams.data());

	VkPhysicalDeviceCooperativeMatrixPropertiesKHR coopProps{
		VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR };
	VkPhysicalDeviceProperties2 coopProps2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &coopProps };
	getProps2(matchedPhys, &coopProps2);
	const bool coopMatComputeSupported =
		(coopProps.cooperativeMatrixSupportedStages == 0u) ||
		((coopProps.cooperativeMatrixSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u);

	const auto amdArch = VulkanPolicy::ClassifyAmdArch(matchedVendor, matchedDeviceId, matchedDeviceName, false);
	const auto envQueueRaw = EnvString(L"XEFG_D3D12_VULKAN_WMMA_GFX_QUEUE");
	const auto envQueuePref = VulkanPolicy::ParseWmmaQueuePreference(envQueueRaw);
	const int32_t uiQueueMode = Plugin::options.wmmaQueueMode.load(std::memory_order_relaxed);
	const bool isWine = WineCompat::IsWineOrProton();
	const auto queuePref = VulkanPolicy::ResolveWmmaQueuePreference(envQueueRaw, uiQueueMode);
	const bool preferGfxQueue = VulkanPolicy::ShouldPreferWmmaGraphicsQueue(queuePref, amdArch, isWine);

	std::vector<uint32_t> famFlags(famCount);
	for (uint32_t i = 0; i < famCount; ++i)
		famFlags[i] = static_cast<uint32_t>(fams[i].queueFlags);

	const auto qChoice = VulkanPolicy::SelectWmmaQueueFamily(
		famFlags.data(), famCount, preferGfxQueue, coopMatComputeSupported);
	if (qChoice.family == UINT32_MAX)
		return fail("no_compute_queue");
	const uint32_t chosenFamily = qChoice.family;

	if (qChoice.fellBackFromPreferred)
	{
		Log::Info("D3D12->Vulkan WMMA bridge: preferred {} queue family unavailable (missing COMPUTE|TRANSFER); falling back to family {} ({})",
			preferGfxQueue ? "graphics" : "async-compute", chosenFamily,
			qChoice.hasGraphics ? "graphics" : "async-compute");
	}
	else
	{
		const char* policySource =
			envQueuePref == VulkanPolicy::WmmaQueuePreference::ForceGraphics ? "env=1" :
			envQueuePref == VulkanPolicy::WmmaQueuePreference::ForceCompute ? "env=0" :
			queuePref == VulkanPolicy::WmmaQueuePreference::ForceGraphics ? "ui=graphics" :
			queuePref == VulkanPolicy::WmmaQueuePreference::ForceCompute ? "ui=compute" :
			(amdArch == VulkanPolicy::AmdArch::Rdna4 ? (isWine ? "rdna4_wine_async_default" : "rdna4_win_default") : "async_default");
		Log::Info("D3D12->Vulkan WMMA bridge: selected queue family {} ({}, policy={})",
			chosenFamily, qChoice.hasGraphics ? "graphics" : "async-compute", policySource);
	}

	const bool enablePipeExecProps = hasPipeExecExt && (pipeExecFeats.pipelineExecutableInfo == VK_TRUE);
	const bool enableMemPrio = hasMemPrioExt && (memPrioFeats.memoryPriority == VK_TRUE);

	// Build minimal enabled feature chain for private VkDevice.
	LocalMemPrioFeats enableMemPrioFeats{ static_cast<VkStructureType>(1000238000), nullptr, VK_TRUE };
	VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR enablePipeExec{
		VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR,
		enableMemPrio ? &enableMemPrioFeats : nullptr };
	enablePipeExec.pipelineExecutableInfo = VK_TRUE;

	VkPhysicalDeviceCooperativeMatrixFeaturesKHR enableCoop{
		VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
		enablePipeExecProps ? static_cast<void*>(&enablePipeExec) : (enableMemPrio ? static_cast<void*>(&enableMemPrioFeats) : nullptr) };
	enableCoop.cooperativeMatrix = VK_TRUE;

	VkPhysicalDeviceVulkan13Features enable13{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &enableCoop };
	enable13.synchronization2 = VK_TRUE;
	enable13.maintenance4 = VK_TRUE;
	enable13.shaderIntegerDotProduct = VK_TRUE;
	enable13.subgroupSizeControl = vk13.subgroupSizeControl;
	enable13.computeFullSubgroups = vk13.computeFullSubgroups;

	VkPhysicalDeviceVulkan12Features enable12{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &enable13 };
	enable12.timelineSemaphore = VK_TRUE;
	enable12.shaderInt8 = VK_TRUE;
	enable12.storageBuffer8BitAccess = VK_TRUE;
	enable12.uniformAndStorageBuffer8BitAccess = vk12.uniformAndStorageBuffer8BitAccess;
	enable12.shaderFloat16 = vk12.shaderFloat16;
	enable12.vulkanMemoryModel = VK_TRUE;
	enable12.vulkanMemoryModelDeviceScope = VK_TRUE;
	enable12.scalarBlockLayout = vk12.scalarBlockLayout;

	VkPhysicalDeviceVulkan11Features enable11{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &enable12 };
	enable11.storageBuffer16BitAccess = vk11.storageBuffer16BitAccess;

	VkPhysicalDeviceFeatures2 enableFeats{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &enable11 };
	enableFeats.features.shaderStorageImageExtendedFormats = VK_TRUE;
	enableFeats.features.shaderStorageImageWriteWithoutFormat = feats2.features.shaderStorageImageWriteWithoutFormat;
	enableFeats.features.shaderInt16 = feats2.features.shaderInt16;

	std::vector<const char*> enabledExts = {
		VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME,
		VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME,
		VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME,
		VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME,
	};
	if (enablePipeExecProps)
		enabledExts.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
	if (enableMemPrio)
		enabledExts.push_back("VK_EXT_memory_priority");

	const float priority = 1.0f;
	VkDeviceQueueGlobalPriorityCreateInfoKHR globalPrioInfo{
		VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR, nullptr, VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR };
	VkDeviceQueueCreateInfo qInfo{ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
	qInfo.queueFamilyIndex = chosenFamily;
	qInfo.queueCount = 1;
	qInfo.pQueuePriorities = &priority;

	bool requestedHighPrio = false;
	if (globalPriorityExtName)
	{
		enabledExts.push_back(globalPriorityExtName);
		qInfo.pNext = &globalPrioInfo;
		requestedHighPrio = true;
	}

	VkDeviceCreateInfo devInfo{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &enableFeats };
	devInfo.queueCreateInfoCount = 1;
	devInfo.pQueueCreateInfos = &qInfo;
	devInfo.enabledExtensionCount = static_cast<uint32_t>(enabledExts.size());
	devInfo.ppEnabledExtensionNames = enabledExts.data();

	VkResult devRes = createDevice(matchedPhys, &devInfo, nullptr, &gBridge.device);
	if ((devRes != VK_SUCCESS || !gBridge.device) && requestedHighPrio)
	{
		// Gracefully fall back to default queue priority if driver/OS returns VK_ERROR_NOT_PERMITTED_KHR.
		enabledExts.pop_back();
		qInfo.pNext = nullptr;
		devInfo.enabledExtensionCount = static_cast<uint32_t>(enabledExts.size());
		devInfo.ppEnabledExtensionNames = enabledExts.data();
		requestedHighPrio = false;
		devRes = createDevice(matchedPhys, &devInfo, nullptr, &gBridge.device);
	}
	if (devRes != VK_SUCCESS || !gBridge.device)
		return fail("create_device_failed");
	gBridge.globalPriorityHigh = requestedHighPrio;
	gBridge.hasMemoryPriority = enableMemPrio;
	Log::Info("D3D12->Vulkan WMMA bridge: Vulkan compute queue global_priority={}",
		requestedHighPrio ? "HIGH (opt-in)" : "default");

	gBridge.physical = matchedPhys;
	gBridge.queueFamily = chosenFamily;
	getMemProps(matchedPhys, &gBridge.memProps);

	const bool allowIcdBypass = !VulkanPolicy::IsOffWord(EnvString(L"XEFG_D3D12_VULKAN_WMMA_ICD_BYPASS"));
	gBridge.icdResolver.Init(gBridge.device, gdpa, allowIcdBypass);

	bool fnsOk = true;
#define LOAD_BRIDGE_FN(name)                                                       \
	gBridge.name = reinterpret_cast<PFN_##name>(gBridge.icdResolver.Resolve(#name)); \
	fnsOk &= (gBridge.name != nullptr);
	BRIDGE_VK_DEV_FNS(LOAD_BRIDGE_FN)
#undef LOAD_BRIDGE_FN
	if (!fnsOk)
		return fail("device_functions");

	gBridge.vkGetDeviceQueue(gBridge.device, chosenFamily, 0, &gBridge.queue);

	// Initialize GPU timestamp query pools:
	//   - Always-on low-overhead sampled per-layer timing (coopmat_layer_us: 1 frame in 300, emitted every 10 s)
	//   - Opt-in full gpuBench / layerBench / passBench when requested via env or UI.
	const auto envLayerBenchInit = EnvString(L"XEFG_COOP_MATRIX_LAYER_BENCH");
	const bool uiLayerBenchInit = Plugin::options.coopLayerBench.load(std::memory_order_relaxed);
	const bool layerBenchOn = VulkanPolicy::ResolveCoopLayerBench(envLayerBenchInit, uiLayerBenchInit);
	const bool allowGpuBench = VulkanPolicy::ShouldEnableWmmaGpuBench(
		EnvString(L"XEFG_WMMA_GPU_BENCH"),
		Plugin::options.wmmaGpuBench.load(std::memory_order_relaxed),
		Plugin::options.gpuProfiler.load(std::memory_order_relaxed),
		envLayerBenchInit, uiLayerBenchInit);
	if (fams[chosenFamily].timestampValidBits > 0u)
	{
		VkPhysicalDeviceProperties2 tsProps2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
		getProps2(matchedPhys, &tsProps2);
		const float periodNs = tsProps2.properties.limits.timestampPeriod;
		gBridge.vkCreateQueryPool = reinterpret_cast<PFN_vkCreateQueryPool>(gBridge.icdResolver.Resolve("vkCreateQueryPool"));
		gBridge.vkDestroyQueryPool = reinterpret_cast<PFN_vkDestroyQueryPool>(gBridge.icdResolver.Resolve("vkDestroyQueryPool"));
		gBridge.vkCmdResetQueryPool = reinterpret_cast<PFN_vkCmdResetQueryPool>(gBridge.icdResolver.Resolve("vkCmdResetQueryPool"));
		gBridge.vkCmdWriteTimestamp = reinterpret_cast<PFN_vkCmdWriteTimestamp>(gBridge.icdResolver.Resolve("vkCmdWriteTimestamp"));
		gBridge.vkGetQueryPoolResults = reinterpret_cast<PFN_vkGetQueryPoolResults>(gBridge.icdResolver.Resolve("vkGetQueryPoolResults"));
		if (periodNs > 0.0f && gBridge.vkCreateQueryPool && gBridge.vkDestroyQueryPool &&
			gBridge.vkCmdResetQueryPool && gBridge.vkCmdWriteTimestamp && gBridge.vkGetQueryPoolResults)
		{
			gBridge.timestampPeriodNs = periodNs;
			gBridge.timestampValidBits = fams[chosenFamily].timestampValidBits;

			// Always-on sampled per-layer pool (1-in-300 batches unless layerBenchOn requests every batch)
			VkQueryPoolCreateInfo lci{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
			lci.queryType = VK_QUERY_TYPE_TIMESTAMP;
			lci.queryCount = kRingSize * kLayerBenchQueriesPerSlot;
			if (gBridge.vkCreateQueryPool(gBridge.device, &lci, nullptr, &gBridge.layerBenchPool) == VK_SUCCESS)
			{
				gBridge.layerBenchFull = layerBenchOn;
				gBridge.layerUsBatchCounter = 0;
				gBridge.layerBenchWindow.Reset();
				gBridge.layerUsWindow.Reset();
				if (layerBenchOn)
				{
					const char* benchSource = VulkanPolicy::IsOnWord(envLayerBenchInit) ? "env" : "ui";
					Log::Info("D3D12->Vulkan WMMA bridge: per-layer cooperative-matrix timing on ({} queries per batch, source={})",
						kLayerBenchQueriesPerSlot, benchSource);
				}
			}
			else
			{
				gBridge.layerBenchPool = VK_NULL_HANDLE;
				gBridge.layerBenchFull = false;
				Log::Info("coopmat_layer_us \"status\":\"disabled\",\"reason\":\"query_pool_failed\"");
			}

			if (allowGpuBench)
			{
				VkQueryPoolCreateInfo qci{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
				qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
				qci.queryCount = kRingSize * 2u;
				if (gBridge.vkCreateQueryPool(gBridge.device, &qci, nullptr, &gBridge.gpuBenchPool) == VK_SUCCESS)
				{
					gBridge.gpuBenchWindow.Reset();
					const auto envPassBench = EnvString(L"XEFG_NON_WMMA_PASS_BENCH");
					if (VulkanPolicy::ResolveNonWmmaPassBench(envPassBench, layerBenchOn))
					{
						VkQueryPoolCreateInfo pci{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
						pci.queryType = VK_QUERY_TYPE_TIMESTAMP;
						pci.queryCount = kRingSize * kPassBenchQueriesPerSlot;
						if (gBridge.vkCreateQueryPool(gBridge.device, &pci, nullptr, &gBridge.passBenchPool) == VK_SUCCESS)
						{
							gBridge.passBenchWindow.Reset();
							Log::Info("D3D12->Vulkan WMMA bridge: per-pass non-WMMA timing on ({} queries per batch, source={})",
								kPassBenchQueriesPerSlot, VulkanPolicy::IsOnWord(envPassBench) ? "env" : "coop_layer_bench");
						}
						else
						{
							gBridge.passBenchPool = VK_NULL_HANDLE;
							Log::Warn("D3D12->Vulkan WMMA bridge: per-pass timing requested but the query pool could not be created");
						}
					}
				}
			}
		}
		else
		{
			Log::Info("coopmat_layer_us \"status\":\"disabled\",\"reason\":\"no_timestamp_period\"");
		}
	}
	else
	{
		Log::Info("coopmat_layer_us \"status\":\"disabled\",\"reason\":\"no_timestamp_bits\"");
	}
	if (!gBridge.queue)
		return fail("no_queue");

	// Create Vulkan command pool and ring command buffers.
	VkCommandPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
	poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
	poolInfo.queueFamilyIndex = chosenFamily;
	if (gBridge.vkCreateCommandPool(gBridge.device, &poolInfo, nullptr, &gBridge.cmdPool) != VK_SUCCESS)
		return fail("command_pool_failed");

	VkCommandBufferAllocateInfo cbInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
	cbInfo.commandPool = gBridge.cmdPool;
	cbInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
	cbInfo.commandBufferCount = kRingSize;
	if (gBridge.vkAllocateCommandBuffers(gBridge.device, &cbInfo, gBridge.cmdBufs) != VK_SUCCESS)
		return fail("command_buffers_failed");

	xvk::MatCLayout probedMatCLayout = xvk::MatCLayout::Unknown;
	if (matchedVendor == 0x1002u && enable13.subgroupSizeControl && enable13.computeFullSubgroups)
	{
		probedMatCLayout = RunMatCRegisterProbe(gdpa, getProps2);
		if (probedMatCLayout == xvk::MatCLayout::Emulated)
			return fail("emulated_coopmat_skipped");
	}

	// Create D3D12 shared fence and import it into Vulkan as a timeline semaphore.
	if (FAILED(d3dDevice->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&gBridge.sharedFence))))
		return fail("shared_fence_failed");

	HANDLE fenceHandle = nullptr;
	if (FAILED(d3dDevice->CreateSharedHandle(gBridge.sharedFence.Get(), nullptr, GENERIC_ALL, nullptr, &fenceHandle)) || !fenceHandle)
		return fail("shared_fence_handle_failed");

	VkSemaphoreTypeCreateInfo semType{ VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO };
	semType.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
	semType.initialValue = 0;

	VkSemaphoreCreateInfo semInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &semType };
	if (gBridge.vkCreateSemaphore(gBridge.device, &semInfo, nullptr, &gBridge.sharedSemaphore) != VK_SUCCESS)
	{
		CloseHandle(fenceHandle);
		return fail("vulkan_semaphore_failed");
	}

	VkImportSemaphoreWin32HandleInfoKHR semImport{ VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR };
	semImport.semaphore = gBridge.sharedSemaphore;
	semImport.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT;
	semImport.handle = fenceHandle;

	const VkResult semRes = gBridge.vkImportSemaphoreWin32HandleKHR(gBridge.device, &semImport);
	ComPtr<ID3D12Device> nativeDev = UnwrapNativeDevice(d3dDevice);
	if (semRes == VK_SUCCESS && nativeDev && nativeDev.Get() != d3dDevice)
		nativeDev->OpenSharedHandle(fenceHandle, IID_PPV_ARGS(&gBridge.nativeSharedFence));
	CloseHandle(fenceHandle);
	if (semRes != VK_SUCCESS)
		return fail("semaphore_import_failed");

	gBridge.fenceEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
	if (!gBridge.fenceEvent)
		return fail("fence_event_failed");

	// Mount xvk (D3D12-on-Vulkan recorded device) and install hardware VK_KHR_cooperative_matrix shaders.
	xvk::DeviceDesc xvkDesc{};
	xvkDesc.instance = gBridge.instance;
	xvkDesc.physicalDevice = gBridge.physical;
	xvkDesc.device = gBridge.device;
	xvkDesc.getInstanceProcAddr = gBridge.gipa;
	if (gBridge.icdResolver.icdGdpa)
	{
		xvkDesc.deviceProcOverride = &DirectIcdResolver::DeviceProcOverride;
		xvkDesc.deviceProcOverrideUser = &gBridge.icdResolver;
	}
	xvkDesc.programModule = SelfModule();
	xvkDesc.recorded = true;
	xvkDesc.recordedFamily = chosenFamily;
	xvkDesc.coopMatrixExtensions = true;
	xvkDesc.coopMatrixSpec = coopSpec;
	xvkDesc.pipelineExecutableProperties = enablePipeExecProps;
	xvkDesc.memoryPriority = enableMemPrio;
	xvkDesc.shaderInt16Enabled = enableFeats.features.shaderInt16 == VK_TRUE;
	xvkDesc.rewrittenWarpEnabled = false; // the model 18 warp never runs here
	if (xefg_cuda::DeltaWarpAllRequested())
	{
		// Only then: these also decide what else the layer may use, and the bridge is to stay as it was without the option
		xvkDesc.subgroupSizeControlEnabled = (vk13.subgroupSizeControl == VK_TRUE);
		xvkDesc.computeFullSubgroupsEnabled = (vk13.computeFullSubgroups == VK_TRUE);
		xvkDesc.storageImageWriteWithoutFormatEnabled = (feats2.features.shaderStorageImageWriteWithoutFormat == VK_TRUE);
		xvkDesc.rewrittenWarpAllEnabled = true;
		xvkDesc.opticalComposeCrashLatched = xefg_cuda::BeginDeltaWarpAllLatch(d3dDevice);
		const auto anyAmdEnv = EnvString(L"XEFG_VK_WARP_ANY_AMD");
		xvkDesc.warpAnyAmd = VulkanPolicy::IsOffWord(anyAmdEnv) ? false
		                   : (VulkanPolicy::IsOnWord(anyAmdEnv) ? true
		                                                        : Plugin::options.vulkanWarpAnyAmd.load(std::memory_order_relaxed));
	}

	if (FAILED(xvk::CreateDevice(xvkDesc, IID_PPV_ARGS(&gBridge.xvkDevice))) || !gBridge.xvkDevice)
		return fail("xvk_device_failed");

	if (gBridge.icdResolver.bypassedCount > 0)
	{
		Log::Info("D3D12->Vulkan WMMA bridge: bypassed {} intercepted device procs directly to {}",
			gBridge.icdResolver.bypassedCount, gBridge.icdResolver.icdName);
	}

	// Recorded xvk devices require an active xvk::BeginRecording(cmd) before
	// CreateCommandList can open recording, so create xvkList lazily on first execute.
	if (FAILED(gBridge.xvkDevice->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&gBridge.xvkAlloc))) || !gBridge.xvkAlloc)
	{
		return fail("xvk_alloc_failed");
	}

	std::string coopReason;
	if (!VulkanCoopMat::Install(gBridge.xvkDevice.Get(), coopReason, probedMatCLayout))
		return fail(coopReason.empty() ? "coopmat_install_failed" : coopReason.c_str());

	const auto coopStatus = xefg_cuda::CoopMatrixSnapshot();
	if (coopStatus.layers == 0)
		return fail("no_coopmat_modules");

	xvk::SetCoopMatrixEnabled(gBridge.xvkDevice.Get(), true);

	// Hook ID3D12CommandQueue::ExecuteCommandLists on both the caller's device and the native runtime device.
	gBridge.d3dDevice = d3dDevice;
	gBridge.nativeD3DDevice = UnwrapNativeDevice(d3dDevice);

	// Live shared-handle texture interop probe (Stuffed Turkey technique, 0% runtime overhead):
	// Verify D3D12_HEAP_FLAG_SHARED -> VK_KHR_external_memory_win32 texture import works on this driver/GPU
	// before arming the bridge, avoiding first-frame fallback or hang on hybrid-GPU / Wine setups.
	{
		D3D12_HEAP_PROPERTIES probeHeap{ D3D12_HEAP_TYPE_DEFAULT };
		D3D12_RESOURCE_DESC probeDesc{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, 64, 64, 1, 1,
			DXGI_FORMAT_R8G8B8A8_UNORM, { 1, 0 }, D3D12_TEXTURE_LAYOUT_UNKNOWN,
			D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };
		ComPtr<ID3D12Resource> probeTex;
		if (FAILED(d3dDevice->CreateCommittedResource(&probeHeap, D3D12_HEAP_FLAG_SHARED, &probeDesc,
			D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&probeTex))) || !probeTex)
		{
			return fail("shared_texture_probe_create_failed");
		}
		auto probeImp = GetOrImportLocked(gBridge, probeTex.Get(), true);
		gBridge.imports.erase(probeTex.Get());
		if (!probeImp)
			return fail("shared_texture_probe_failed");
		DestroyImport(gBridge, *probeImp);
		probeImp.reset();
		probeTex.Reset();
	}

	bool hookedQueue = false;
	auto tryHookQueue = [&](ID3D12Device* dev, D3D12_COMMAND_LIST_TYPE type) {
		if (!dev)
			return;
		D3D12_COMMAND_QUEUE_DESC qd{};
		qd.Type = type;
		ComPtr<ID3D12CommandQueue> probeQ;
		if (SUCCEEDED(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&probeQ))) && probeQ)
			hookedQueue |= PatchQueueVtable(probeQ.Get(), &HookExecuteCommandLists);
	};
	tryHookQueue(d3dDevice, D3D12_COMMAND_LIST_TYPE_DIRECT);
	tryHookQueue(d3dDevice, D3D12_COMMAND_LIST_TYPE_COMPUTE);
	if (gBridge.nativeD3DDevice.Get() != d3dDevice)
	{
		tryHookQueue(gBridge.nativeD3DDevice.Get(), D3D12_COMMAND_LIST_TYPE_DIRECT);
		tryHookQueue(gBridge.nativeD3DDevice.Get(), D3D12_COMMAND_LIST_TYPE_COMPUTE);
	}
	if (!hookedQueue)
		return fail("queue_hook_failed");

	gBridge.tileM = static_cast<uint32_t>(coopStatus.major);
	gBridge.tileN = static_cast<uint32_t>((coopStatus.minor >> 8) & 0xFF);
	gBridge.tileK = static_cast<uint32_t>(coopStatus.minor & 0xFF);
	gBridge.coopLayers = coopStatus.layers;
	{
		std::lock_guard rlock(gBridge.reasonMutex);
		gBridge.reason.clear();
	}
	gBridge.active.store(true, std::memory_order_release);

	Log::Info("D3D12->Vulkan WMMA bridge ready (vendor {:#06x}, queue family {}, VK_KHR_cooperative_matrix {}x{}x{} s8->s32, {} hardware WMMA shaders, vk_memory_priority={})",
		matchedVendor, chosenFamily, gBridge.tileM, gBridge.tileN, gBridge.tileK, gBridge.coopLayers,
		enableMemPrio ? "true" : "false");
	if (hasAmdShaderCoreProps2)
		Log::Info("D3D12->Vulkan WMMA bridge AMD core props: activeCUs={}, shaderCoreFeatures={:#x}",
			amdActiveCUs, amdCoreFeatures);
	return true;
}

bool Install(ID3D12Device* d3dDevice, std::string& reason) noexcept
{
	std::lock_guard lock(gBridge.mutex);
	return InstallLocked(d3dDevice, reason);
}


bool EnsureContext(const ContextSettings& settings) noexcept
{
	// Serialize concurrent EnsureContext calls (e.g. TryRecoverAsync vs WarmupContextAsync) without
	// holding gBridge.mutex so UI/render threads calling Snapshot() or ForgetResource() never stall.
	static std::mutex sInitSerialize;
	std::lock_guard initSerializeLock(sInitSerialize);
	const auto tStart = std::chrono::steady_clock::now();
	auto elapsedMs = [&]() noexcept -> long long {
		return std::chrono::duration_cast<std::chrono::milliseconds>(
			std::chrono::steady_clock::now() - tStart).count();
	};

	auto markFailed = [&]() noexcept {
		std::lock_guard lock(gBridge.mutex);
		if (!gBridge.contextFailed || !SameContextSettings(gBridge.failedContextSettings, settings))
			gBridge.contextFailCount = 1;
		else if (gBridge.contextFailCount < 3u)
			++gBridge.contextFailCount;
		gBridge.contextFailed = true;
		gBridge.contextFailedAt = std::chrono::steady_clock::now();
		gBridge.failedContextSettings = settings;
		return false;
	};

	// Never hold gBridge.mutex across XeFG::CreateContext / XeFG::Init / vkQueueSubmit2 / vkWaitForFences
	// so UI/render threads calling Snapshot() or ForgetResource() can never stall on async init.
	xefgd_handle_t oldCtx = nullptr;
	VkCommandBuffer initCmd = VK_NULL_HANDLE;
	{
		std::lock_guard lock(gBridge.mutex);
		if (!gBridge.active.load(std::memory_order_acquire) || !gBridge.xvkDevice)
			return false;

		if (gBridge.xefgContext && SameContextSettings(gBridge.contextSettings, settings))
			return true;

		const uint64_t failElapsedMs = gBridge.contextFailed
			? static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
				std::chrono::steady_clock::now() - gBridge.contextFailedAt).count())
			: 0ull;
		if (gBridge.contextFailed &&
			!VulkanPolicy::CanRetryFailedWmmaContext(
				gBridge.contextFailCount, failElapsedMs, SameContextSettings(gBridge.failedContextSettings, settings)))
			return false;

		// Drain in-flight Vulkan work with a bounded timeout so destroying any prior context and
		// reusing cmdBufs[0] for XeFG::Init weight uploads can never hang indefinitely.
		gBridge.contextReady.store(false, std::memory_order_release);
		gBridge.hookAdmission.Close();
		if (!Log::IsProcessShuttingDown())
			gBridge.hookAdmission.WaitDrained(250u);
		if (!DrainVulkanQueueLocked(500'000'000ull))
		{
			MarkBridgeFaultLocked("DrainVulkanQueue", static_cast<int>(VK_TIMEOUT));
			gBridge.contextFailed = true;
			gBridge.failedContextSettings = settings;
			return false;
		}
		++gBridge.contextEpoch;
		{
			std::lock_guard plock(gBridge.pendingMutex);
			for (auto& b : gBridge.pending)
			{
				b.preRecorded = false;
				b.vkSlotToken = 0;
				b.contextEpoch = 0;
			}
		}
		for (uint32_t i = 0; i < kRingSize; ++i)
		{
			gBridge.vkSlotDoneFence[i] = 0;
			gBridge.vkSlotOwner[i] = 0;
		}

		ReapRetiredLocked();
		oldCtx = gBridge.xefgContext;
		gBridge.xefgContext = nullptr;
		initCmd = gBridge.cmdBufs[0];
	}

	if (oldCtx)
		XeFG::Destroy(oldCtx);

	XeFG::OverrideModel(settings.model);

	// Recorded xvk devices require an open VkCommandBuffer + xvk::BeginRecording()
	// during XeFG::Init because libxess_fg creates internal command lists to upload
	// neural network weights and initialize resources.
	gBridge.vkResetCommandBuffer(initCmd, 0);
	VkCommandBufferBeginInfo beginInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
	beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	if (gBridge.vkBeginCommandBuffer(initCmd, &beginInfo) != VK_SUCCESS)
	{
		Log::Warn("D3D12->Vulkan WMMA bridge: vkBeginCommandBuffer failed for XeFG::Init, falling back to D3D12");
		return markFailed();
	}

	if (!xvk::BeginRecording(gBridge.xvkDevice.Get(), initCmd))
	{
		gBridge.vkEndCommandBuffer(initCmd);
		Log::Warn("D3D12->Vulkan WMMA bridge: xvk::BeginRecording failed for XeFG::Init, falling back to D3D12");
		return markFailed();
	}

	Log::Info("D3D12->Vulkan WMMA bridge: async init start ({}x{}, format {}, model {})",
		settings.width, settings.height, static_cast<uint32_t>(settings.format), settings.model);

	xefgd_handle_t ctx = nullptr;
	const bool newWarp = xvk::IsDeltaWarpUntested(gBridge.xvkDevice.Get());
	// Until every pipeline is built, CreateContext and Init, whichever way out
	struct WarpLatchScope
	{
		bool used = false, armedHere = false, built = false;
		~WarpLatchScope()
		{
			if (used)
				xefg_cuda::EndDeltaWarpAllLatchBuild(armedHere, built);
		}
	} warpLatch{ newWarp, newWarp && xefg_cuda::ArmDeltaWarpAllLatch() };
	xvk::SetOpticalOutput(gBridge.xvkDevice.Get(), VulkanPolicy::OpticalOutputBits(static_cast<uint32_t>(settings.format)),
		(settings.initFlags & XEFGD_INIT_FLAG_INVERTED_DEPTH) != 0 ? 1 : 0, settings.model);
	const xefgd_result_t createRes = XeFG::CreateContext(gBridge.xvkDevice.Get(), &ctx);
	if (createRes != XEFGD_RESULT_SUCCESS || !ctx)
	{
		xvk::CancelRecording(gBridge.xvkDevice.Get());
		gBridge.vkEndCommandBuffer(initCmd);
		Log::Warn("D3D12->Vulkan WMMA bridge: XeFG::CreateContext failed (result {}, {} ms), falling back to D3D12",
			static_cast<int>(createRes), elapsedMs());
		return markFailed();
	}
	Log::Info("D3D12->Vulkan WMMA bridge: XeFG::CreateContext ok ({} ms), starting XeFG::Init", elapsedMs());

	xefgd_init_params_t init{};
	init.outputResolution = { settings.width, settings.height };
	init.backBufferFormat = static_cast<uint32_t>(settings.format);
	init.initFlags = settings.initFlags;
	init.maxInterpolatedFrames = kMaxFrames;
	init.creationNodeMask = 1;
	init.visibleNodeMask = 1;
	init.uiMode = settings.uiMode;

	const xefgd_result_t initRes = [&] {
		MfgKernels::ScopedBypassNativeReplacements bypassNativeReplacements;
		return XeFG::Init(ctx, init);
	}();
	Log::Info("D3D12->Vulkan WMMA bridge: XeFG::Init returned {} ({} ms)", static_cast<int>(initRes), elapsedMs());
	if (initRes != XEFGD_RESULT_SUCCESS)
	{
		xvk::CancelRecording(gBridge.xvkDevice.Get());
		gBridge.vkEndCommandBuffer(initCmd);
		XeFG::Destroy(ctx);
		Log::Warn("D3D12->Vulkan WMMA bridge: XeFG::Init failed (result {}, {} ms), falling back to D3D12",
			static_cast<int>(initRes), elapsedMs());
		return markFailed();
	}
	warpLatch.built = true;
	xvk::EndRecording(gBridge.xvkDevice.Get());
	const VkResult endRes = gBridge.vkEndCommandBuffer(initCmd);
	if (endRes != VK_SUCCESS)
	{
		xvk::DiscardLastRecording(gBridge.xvkDevice.Get());
		XeFG::Destroy(ctx);
		Log::Warn("D3D12->Vulkan WMMA bridge: XeFG::Init vkEndCommandBuffer failed (vkEnd {}, {} ms), falling back to D3D12",
			static_cast<int>(endRes), elapsedMs());
		return markFailed();
	}

	// Submit XeFG::Init weight uploads via Vulkan 1.3 vkQueueSubmit2 (bypassing OptiScaler's
	// Vulkan_wDx12::hk_vkQueueSubmit hook) with a private local VkFence instead of the imported
	// D3D12 WDDM sharedSemaphore, so init never touches cross-API D3D12/Vulkan sync while the game renders.
	VkFenceCreateInfo fenceInfo{ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
	VkFence initFence = VK_NULL_HANDLE;
	if (gBridge.vkCreateFence(gBridge.device, &fenceInfo, nullptr, &initFence) != VK_SUCCESS || !initFence)
	{
		xvk::DiscardLastRecording(gBridge.xvkDevice.Get());
		XeFG::Destroy(ctx);
		Log::Warn("D3D12->Vulkan WMMA bridge: vkCreateFence failed for XeFG::Init, falling back to D3D12");
		return markFailed();
	}

	VkCommandBufferSubmitInfo cmdInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
	cmdInfo.commandBuffer = initCmd;

	VkSubmitInfo2 submitInfo{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
	submitInfo.commandBufferInfoCount = 1;
	submitInfo.pCommandBufferInfos = &cmdInfo;

	Log::Info("D3D12->Vulkan WMMA bridge: submitting XeFG::Init weight upload on queue family {} ({} ms)",
		gBridge.queueFamily, elapsedMs());
	const VkResult subRes = gBridge.vkQueueSubmit2(gBridge.queue, 1, &submitInfo, initFence);
	if (subRes != VK_SUCCESS)
	{
		xvk::DiscardLastRecording(gBridge.xvkDevice.Get());
		gBridge.vkDestroyFence(gBridge.device, initFence, nullptr);
		XeFG::Destroy(ctx);
		Log::Warn("D3D12->Vulkan WMMA bridge: XeFG::Init vkQueueSubmit2 failed (result {}, {} ms), falling back to D3D12",
			static_cast<int>(subRes), elapsedMs());
		return markFailed();
	}

	const VkResult waitRes = gBridge.vkWaitForFences(gBridge.device, 1, &initFence, VK_TRUE, 2'000'000'000ull);
	if (waitRes != VK_SUCCESS)
	{
		// Retain initFence + ctx on the bridge so DrainVulkanQueueLocked / TeardownVulkanLocked
		// waits for this upload submission before destroying the command pool or Vulkan device.
		{
			std::lock_guard lock(gBridge.mutex);
			gBridge.pendingInitUploads.push_back({ initFence, ctx });
			MarkBridgeFaultLocked("XeFG::Init vkWaitForFences", static_cast<int>(waitRes));
		}
		return markFailed();
	}
	gBridge.vkDestroyFence(gBridge.device, initFence, nullptr);

	if (gBridge.resetRequested.exchange(false, std::memory_order_acq_rel))
	{
		XeFG::Destroy(ctx);
		return false;
	}

	{
		std::lock_guard lock(gBridge.mutex);
		gBridge.xefgContext = ctx;
		gBridge.contextSettings = settings;
		gBridge.contextFailed = false;
		gBridge.contextFailCount = 0;
		gBridge.benchRegressionMonitor.Reset();
		gBridge.vramLoggedFirstWindow.store(false, std::memory_order_release);
	}
	xvk::FlushPipelineCaches(gBridge.xvkDevice.Get());
	gBridge.hookAdmission.Open();
	gBridge.contextReady.store(true, std::memory_order_release);
	Log::Info("D3D12->Vulkan WMMA bridge context ready ({} ms): {}x{}, format {}, model {}, {}x{}x{} hardware WMMA",
		elapsedMs(), settings.width, settings.height, static_cast<uint32_t>(settings.format), settings.model,
		gBridge.tileM, gBridge.tileN, gBridge.tileK);
	return true;
}

void WarmupContextAsync(const ContextSettings& settings) noexcept
{
	if (!Active())
		return;
	if (gBridge.initInFlight.exchange(true, std::memory_order_acq_rel))
		return;

	gBridge.resetRequested.store(false, std::memory_order_release);
	try
	{
		std::thread([settings]() noexcept {
			SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
			EnsureContext(settings);
			gBridge.initInFlight.store(false, std::memory_order_release);
		}).detach();
	}
	catch (...)
	{
		gBridge.initInFlight.store(false, std::memory_order_release);
	}
}

void ResetContext() noexcept
{
	gBridge.contextReady.store(false, std::memory_order_release);
	gBridge.hookAdmission.Close();
	if (!Log::IsProcessShuttingDown())
		gBridge.hookAdmission.WaitDrained(250u);
	gBridge.vramLoggedFirstWindow.store(false, std::memory_order_release);
	if (gBridge.initInFlight.load(std::memory_order_acquire))
	{
		gBridge.resetRequested.store(true, std::memory_order_release);
		return;
	}
	std::lock_guard lock(gBridge.mutex);
	gBridge.benchRegressionMonitor.Reset();
	if (VulkanPolicy::ShouldResetWmmaFailedState(gBridge.xefgContext != nullptr))
	{
		gBridge.contextFailed = false;
		gBridge.contextFailCount = 0;
	}
	if (gBridge.xefgContext)
	{
		const auto drainStart = std::chrono::steady_clock::now();
		const uint64_t d3d12CompletedBefore = gBridge.sharedFence ? gBridge.sharedFence->GetCompletedValue() : 0ull;
		const uint64_t lastSignaledBefore = gBridge.lastSignaledBridgeFence.load(std::memory_order_acquire);
		const uint64_t lastVkBefore = gBridge.lastSubmittedVkFence.load(std::memory_order_acquire);
		const uint64_t fenceValBefore = gBridge.fenceValue.load(std::memory_order_acquire);
		uint32_t invalidatedPending = 0u;

		// Advance epoch and invalidate any unsubmitted PendingBatch/slot ownership BEFORE draining
		// (matching WarmupContextAsync) so HookExecuteCommandLists never submits stale Vulkan work
		// against a context being torn down.
		++gBridge.contextEpoch;
		{
			std::lock_guard plock(gBridge.pendingMutex);
			for (auto& b : gBridge.pending)
			{
				b.preRecorded = false;
				b.vkSlotToken = 0;
				b.contextEpoch = 0;
				++invalidatedPending;
			}
		}
		for (uint32_t i = 0; i < kRingSize; ++i)
			gBridge.vkSlotOwner[i] = 0;

		const bool vkDrained = DrainVulkanQueueLocked(500'000'000ull);
		if (vkDrained)
		{
			for (uint32_t i = 0; i < kRingSize; ++i)
				gBridge.vkSlotDoneFence[i] = 0;
		}
		const bool ringsDrained =
			DrainPostCopyRingLocked(gBridge.directRing, 500u) &&
			DrainPostCopyRingLocked(gBridge.computeRing, 500u) &&
			DrainPostCopyRingLocked(gBridge.nativeDirectRing, 500u) &&
			DrainPostCopyRingLocked(gBridge.nativeComputeRing, 500u);
		const double drainMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - drainStart).count();
		const uint64_t d3d12CompletedAfter = gBridge.sharedFence ? gBridge.sharedFence->GetCompletedValue() : 0ull;
		Log::Info("wmma_reset_diag \"d3d12_completed_before\":{},\"d3d12_completed_after\":{},\"last_signaled\":{},\"last_vk\":{},\"fence_val\":{},\"invalidated_pending\":{},\"stale_fallbacks\":{},\"vk_drained\":{},\"rings_drained\":{},\"drain_ms\":{:.2f}",
			d3d12CompletedBefore, d3d12CompletedAfter, lastSignaledBefore, lastVkBefore, fenceValBefore,
			invalidatedPending, gBridge.staleFallbackBatches.load(std::memory_order_relaxed),
			vkDrained ? "true" : "false", ringsDrained ? "true" : "false", drainMs);
		if (VulkanPolicy::CanDestroyWmmaContextOnReset(vkDrained, ringsDrained))
		{
			XeFG::Destroy(gBridge.xefgContext);
			ReapRetiredLocked();
		}
		else
		{
			const uint64_t fence = std::max(
				gBridge.lastSubmittedVkFence.load(std::memory_order_acquire),
				gBridge.lastSignaledBridgeFence.load(std::memory_order_acquire));
			gBridge.retiredContexts.push_back({ fence, gBridge.xefgContext });
			gBridge.retiredCount.store(gBridge.retiredImports.size() + gBridge.retiredContexts.size(), std::memory_order_release);
			Log::Warn("D3D12->Vulkan WMMA bridge: ResetContext drain timed out (vk={}, rings={}); deferring XeFG context destroy until fence {} completes",
				vkDrained ? "ok" : "timeout", ringsDrained ? "ok" : "timeout", fence);
		}
		gBridge.xefgContext = nullptr;
		gBridge.directOutEligible.clear();
	}
}

bool NeedsRecovery() noexcept
{
	return gBridge.recoveryNeeded.load(std::memory_order_acquire);
}

void RecordCleanFallbackFrame() noexcept
{
	if (gBridge.recoveryNeeded.load(std::memory_order_acquire))
		gBridge.cleanFallbackFrames.fetch_add(1u, std::memory_order_acq_rel);
}

void ResetCleanFallbackFrames() noexcept
{
	gBridge.cleanFallbackFrames.store(0u, std::memory_order_release);
}

bool TryRecoverAsync(const ContextSettings& settings) noexcept
{
	if (!gBridge.recoveryNeeded.load(std::memory_order_acquire) ||
		gBridge.recoveryInFlight.load(std::memory_order_acquire) ||
		gBridge.initInFlight.load(std::memory_order_acquire))
		return false;

	ComPtr<ID3D12Device> d3dDev;
	uint32_t attempt = 0;
	{
		std::lock_guard lock(gBridge.mutex);
		if (!gBridge.recoveryNeeded.load(std::memory_order_acquire) ||
			gBridge.active.load(std::memory_order_acquire) ||
			gBridge.recoveryAttempts >= kMaxRecoveryAttempts)
			return false;
		if (gBridge.cleanFallbackFrames.load(std::memory_order_acquire) < Bridge::kMinCleanFallbackFrames ||
			(std::chrono::steady_clock::now() - gBridge.lastFaultAt) < kRecoveryCooldown)
			return false;
		if (!gBridge.d3dDevice || gBridge.d3dDevice->GetDeviceRemovedReason() != S_OK)
		{
			gBridge.recoveryNeeded.store(false, std::memory_order_release);
			return false;
		}
		d3dDev = gBridge.d3dDevice;
		attempt = ++gBridge.recoveryAttempts;
		gBridge.recoveryNeeded.store(false, std::memory_order_release);
		gBridge.recoveryInFlight.store(true, std::memory_order_release);
	}

	try
	{
		std::thread([d3dDev, settings, attempt]() noexcept {
			SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
			std::string reason;
			bool deferred = false;
			bool installed = false;
			bool armedInitInFlight = false;
			{
				std::lock_guard lock(gBridge.mutex);
				if (!TeardownVulkanLocked())
				{
					deferred = true;
					gBridge.lastFaultAt = std::chrono::steady_clock::now();
					if (gBridge.recoveryAttempts > 0u)
						--gBridge.recoveryAttempts;
					gBridge.recoveryNeeded.store(true, std::memory_order_release);
				}
				else
				{
					// Arm initInFlight BEFORE InstallLocked publishes active=true so ScheduleBatch
					// never spawns a redundant WarmupContextAsync thread during recovery.
					gBridge.resetRequested.store(false, std::memory_order_release);
					gBridge.initInFlight.store(true, std::memory_order_release);
					armedInitInFlight = true;
					gBridge.attempted = false;
					installed = InstallLocked(d3dDev.Get(), reason);
					if (!installed)
					{
						gBridge.initInFlight.store(false, std::memory_order_release);
						armedInitInFlight = false;
					}
				}
			}
			if (deferred)
			{
				Log::Warn("D3D12->Vulkan WMMA bridge: recovery teardown deferred (active paceWait or queue still busy); will retry safely");
				gBridge.recoveryInFlight.store(false, std::memory_order_release);
				return;
			}
			if (installed)
			{
				const bool ctxOk = EnsureContext(settings);
				if (armedInitInFlight)
					gBridge.initInFlight.store(false, std::memory_order_release);
				if (ctxOk)
				{
					Log::Info("D3D12->Vulkan WMMA bridge: recovery attempt {}/{} succeeded", attempt, kMaxRecoveryAttempts);
				}
				else
				{
					Log::Warn("D3D12->Vulkan WMMA bridge: recovery attempt {}/{} reinstalled device but XeFG context init failed",
						attempt, kMaxRecoveryAttempts);
				}
			}
			else
			{
				Log::Warn("D3D12->Vulkan WMMA bridge: recovery attempt {}/{} failed ({})",
					attempt, kMaxRecoveryAttempts, reason.empty() ? "unknown" : reason);
			}
			gBridge.recoveryInFlight.store(false, std::memory_order_release);
		}).detach();
		return true;
	}
	catch (...)
	{
		gBridge.recoveryInFlight.store(false, std::memory_order_release);
		return false;
	}
}

bool ScheduleBatch(
	ID3D12GraphicsCommandList* cmdList,
	const ContextSettings& settings,
	const FrameInputs& prev,
	const FrameInputs& next,
	ID3D12Resource* const* sharedOutputs,
	const xefgd_2d_t* outputBases,
	uint32_t frameCount,
	ID3D12Resource* firstGameOutput,
	D3D12_RESOURCE_STATES outputState,
	bool skipCpuPaceWait) noexcept
{
	if (!Active() || !cmdList || !sharedOutputs || !outputBases || !firstGameOutput || frameCount == 0 || frameCount > kMaxFrames)
		return false;
	if (!prev.backbuffer || !prev.depth || !prev.mvecs || !next.backbuffer || !next.depth || !next.mvecs)
		return false;

	// Never block the game/Streamline render thread while Vulkan context init is running asynchronously.
	if (gBridge.initInFlight.load(std::memory_order_acquire))
		return false;

	if (!gBridge.contextReady.load(std::memory_order_acquire))
	{
		{
			std::lock_guard lock(gBridge.mutex);
			if (gBridge.contextFailed)
			{
				const uint64_t failElapsedMs = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
					std::chrono::steady_clock::now() - gBridge.contextFailedAt).count());
				if (!VulkanPolicy::CanRetryFailedWmmaContext(
					gBridge.contextFailCount, failElapsedMs, SameContextSettings(gBridge.failedContextSettings, settings)))
					return false;
			}
		}
		WarmupContextAsync(settings);
		return false;
	}

	// Snapshot the N-1 Vulkan batch fence (2 batches ago) rather than N (currently executing on GPU)
	// so normal 1-frame-in-flight CPU/GPU overlap stays intact (0 ms RenderSubmit stall, no -2..3 FPS drop
	// or base-FPS pacing clumping) while still capping Vulkan queue depth if CPU ever runs >2 frames ahead.
	const uint64_t prevVkFence = !skipCpuPaceWait
		? gBridge.prevSubmittedVkFence.load(std::memory_order_acquire)
		: 0ull;

	PendingBatch batch{};
	batch.cmdList = cmdList;
	batch.settings = settings;
	batch.prevBackbuffer = prev.backbuffer;
	batch.prevHudless = prev.hudless;
	batch.prevDepth = prev.depth;
	batch.prevMvecs = prev.mvecs;
	batch.prevData = prev.data;
	batch.nextBackbuffer = next.backbuffer;
	batch.nextHudless = next.hudless;
	batch.nextDepth = next.depth;
	batch.nextMvecs = next.mvecs;
	batch.nextData = next.data;
	batch.fallbackRealFrame = next.realBackbuffer ? next.realBackbuffer : next.backbuffer;
	batch.fallbackRealFrameState = next.realBackbufferState;
	batch.frameCount = frameCount;
	for (uint32_t i = 0; i < frameCount; ++i)
	{
		batch.sharedOutputs[i] = sharedOutputs[i];
		batch.outputBases[i] = outputBases[i];
	}

	// Drop any stale unsubmitted entry for the same command list first and free its owned slot only if token matches.
	struct StaleSlotRef { uint32_t slot = 0; uint64_t token = 0; };
	StaleSlotRef staleSlots[kRingSize]{};
	uint32_t staleSlotCount = 0;
	{
		std::lock_guard plock(gBridge.pendingMutex);
		for (auto it = gBridge.pending.begin(); it != gBridge.pending.end();)
		{
			if (it->cmdList == cmdList)
			{
				if (it->preRecorded && it->vkSlot < kRingSize && it->vkSlotToken != 0 && staleSlotCount < kRingSize)
					staleSlots[staleSlotCount++] = { it->vkSlot, it->vkSlotToken };
				it = gBridge.pending.erase(it);
			}
			else
			{
				++it;
			}
		}
		gBridge.pendingCount.store(static_cast<uint32_t>(gBridge.pending.size()), std::memory_order_release);
	}

	// Verify context settings, check cached zero-copy eligibility for firstGameOutput, and pre-record
	// the Vulkan command buffer now so HookExecuteCommandLists never stalls on CPU XeFG::Execute recording.
	{
		std::lock_guard lock(gBridge.mutex);
		for (uint32_t i = 0; i < staleSlotCount; ++i)
		{
			if (gBridge.vkSlotOwner[staleSlots[i].slot] == staleSlots[i].token)
				gBridge.vkSlotOwner[staleSlots[i].slot] = 0;
		}
		if (!gBridge.xefgContext || !SameContextSettings(gBridge.contextSettings, settings))
		{
			const uint64_t failElapsedMs = gBridge.contextFailed
				? static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
					std::chrono::steady_clock::now() - gBridge.contextFailedAt).count())
				: 0ull;
			const bool alreadyFailed = gBridge.contextFailed &&
				!VulkanPolicy::CanRetryFailedWmmaContext(
					gBridge.contextFailCount, failElapsedMs, SameContextSettings(gBridge.failedContextSettings, settings));
			gBridge.contextReady.store(false, std::memory_order_release);
			if (!alreadyFailed)
				WarmupContextAsync(settings);
			return false;
		}

		const auto scheduleNow = std::chrono::steady_clock::now();
		if (gBridge.lastScheduleAt.time_since_epoch().count() != 0)
		{
			const auto dtUs = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
				scheduleNow - gBridge.lastScheduleAt).count());
			if (dtUs >= 2'000ull && dtUs <= 100'000ull)
			{
				const uint64_t prev = gBridge.emaRealFrameUs.load(std::memory_order_relaxed);
				const uint64_t next = (prev == 0u) ? dtUs : ((prev * 7ull + dtUs) / 8ull);
				gBridge.emaRealFrameUs.store(next, std::memory_order_relaxed);
			}
		}
		gBridge.lastScheduleAt = scheduleNow;

		const bool directFirstOut = IsDirectGameOutputEligibleLocked(gBridge, firstGameOutput, outputState);
		if (directFirstOut)
		{
			batch.sharedOutputs[0] = firstGameOutput;
			batch.directFirstGameOutput = firstGameOutput;
			batch.directFirstOutputState = outputState;
			gBridge.directZeroCopyOuts.fetch_add(1, std::memory_order_relaxed);
		}
		else
		{
			batch.copies.push_back({ sharedOutputs[0], firstGameOutput, outputState });
		}

		if (!RecordVulkanBatchLocked(batch))
		{
			gBridge.fallbacks.fetch_add(1, std::memory_order_relaxed);
			return false;
		}
	}

	gBridge.lastSkipCpuPaceWait.store(skipCpuPaceWait, std::memory_order_relaxed);

	// Overlap-preserving 1-frame-in-flight pacing (outside gBridge.mutex): wait for Batch N-1 after
	// Batch N+1 is already recorded. Bracket with paceWaitActive so TeardownVulkanLocked never destroys
	// the Vulkan device or timeline semaphore while this wait is executing.
	if (prevVkFence)
	{
		VkDevice waitDev = VK_NULL_HANDLE;
		VkSemaphore waitSem = VK_NULL_HANDLE;
		PFN_vkWaitSemaphores waitFn = nullptr;
		{
			std::lock_guard lock(gBridge.mutex);
			if (gBridge.active.load(std::memory_order_acquire) && gBridge.device && gBridge.sharedSemaphore && gBridge.vkWaitSemaphores)
			{
				waitDev = gBridge.device;
				waitSem = gBridge.sharedSemaphore;
				waitFn = gBridge.vkWaitSemaphores;
				gBridge.paceWaitActive.fetch_add(1u, std::memory_order_acq_rel);
			}
		}
		if (waitFn)
		{
			struct PaceWaitGuard { ~PaceWaitGuard() { gBridge.paceWaitActive.fetch_sub(1u, std::memory_order_release); } } guard;
			VkSemaphoreWaitInfo paceWait{ VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO };
			paceWait.semaphoreCount = 1;
			paceWait.pSemaphores = &waitSem;
			paceWait.pValues = &prevVkFence;
			const auto waitStart = std::chrono::steady_clock::now();
			const uint64_t paceTimeoutNs = VulkanPolicy::WmmaAdaptiveWaitTimeoutNs(gBridge.emaRealFrameUs.load(std::memory_order_relaxed));
			const VkResult paceRes = waitFn(waitDev, &paceWait, paceTimeoutNs);
			const auto waitUs = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
				std::chrono::steady_clock::now() - waitStart).count());
			gBridge.totalCpuWaitUs.fetch_add(waitUs, std::memory_order_relaxed);
			gBridge.cpuWaitSamples.fetch_add(1u, std::memory_order_relaxed);
			if (gBridge.gpuBenchPool)
			{
				gBridge.benchDeadlineWaitUs.fetch_add(waitUs, std::memory_order_relaxed);
				gBridge.benchDeadlineSamples.fetch_add(1u, std::memory_order_relaxed);
			}
			if (paceRes == VK_TIMEOUT)
				gBridge.paceTimeouts.fetch_add(1u, std::memory_order_relaxed);
		}
	}

	{
		std::lock_guard lock(gBridge.pendingMutex);
		gBridge.pending.push_back(std::move(batch));
		gBridge.pendingCount.store(static_cast<uint32_t>(gBridge.pending.size()), std::memory_order_release);
	}
	return true;
}

bool AppendOutputCopy(
	ID3D12GraphicsCommandList* cmdList,
	ID3D12Resource* sharedOutput,
	ID3D12Resource* gameOutput,
	D3D12_RESOURCE_STATES outputState) noexcept
{
	if (!Active() || !cmdList || !sharedOutput || !gameOutput)
		return false;

	std::lock_guard lock(gBridge.pendingMutex);
	for (auto& b : gBridge.pending)
	{
		if (b.cmdList == cmdList)
		{
			b.copies.push_back({ sharedOutput, gameOutput, outputState });
			gBridge.appendSameCmdList.fetch_add(1, std::memory_order_relaxed);
			return true;
		}
	}
	gBridge.appendSeparateCmdList.fetch_add(1, std::memory_order_relaxed);
	return false;
}

void ForgetResource(ID3D12Resource* resource) noexcept
{
	if (!resource || gBridge.importCount.load(std::memory_order_acquire) == 0)
		return;

	// 1) Invalidate any unsubmitted PendingBatch referencing this resource BEFORE retiring its VkImage/VkDeviceMemory
	//    so HookExecuteCommandLists never submits a pre-recorded VkCommandBuffer with destroyed Vulkan handles
	//    (fixes 0x887A0005 DXGI_ERROR_DEVICE_REMOVED when switching WMMA -> XMX Port).
	struct StaleSlotRef { uint32_t slot = 0; uint64_t token = 0; };
	StaleSlotRef staleSlots[kRingSize]{};
	uint32_t staleSlotCount = 0;
	{
		std::lock_guard plock(gBridge.pendingMutex);
		for (auto& b : gBridge.pending)
		{
			bool references = (b.prevBackbuffer.Get() == resource || b.prevHudless.Get() == resource ||
				b.prevDepth.Get() == resource || b.prevMvecs.Get() == resource ||
				b.nextBackbuffer.Get() == resource || b.nextHudless.Get() == resource ||
				b.nextDepth.Get() == resource || b.nextMvecs.Get() == resource ||
				b.directFirstGameOutput.Get() == resource);
			if (!references)
			{
				for (uint32_t i = 0; i < b.frameCount && i < kMaxFrames; ++i)
					if (b.sharedOutputs[i].Get() == resource) { references = true; break; }
			}
			if (!references)
			{
				for (const auto& cp : b.copies)
					if (cp.sharedOutput.Get() == resource || cp.gameOutput.Get() == resource) { references = true; break; }
			}
			if (references)
			{
				if (b.preRecorded && b.vkSlot < kRingSize && b.vkSlotToken != 0 && staleSlotCount < kRingSize)
					staleSlots[staleSlotCount++] = { b.vkSlot, b.vkSlotToken };
				b.preRecorded = false;
				b.vkSlotToken = 0;
				b.contextEpoch = 0;
			}
		}
	}

	// 2) Always defer DestroyImport until BOTH the latest signaled D3D12+Vulkan bridge fence (including PostCopyRing)
	//    AND a 150 ms grace period have elapsed, avoiding synchronous vkFreeMemory while D3D12 still reads the shared texture.
	std::lock_guard lock(gBridge.mutex);
	for (uint32_t i = 0; i < staleSlotCount; ++i)
	{
		if (gBridge.vkSlotOwner[staleSlots[i].slot] == staleSlots[i].token)
			gBridge.vkSlotOwner[staleSlots[i].slot] = 0;
	}
	gBridge.directOutEligible.erase(resource);
	auto it = gBridge.imports.find(resource);
	if (it != gBridge.imports.end())
	{
		const uint64_t fence = std::max(
			gBridge.lastSubmittedVkFence.load(std::memory_order_acquire),
			gBridge.lastSignaledBridgeFence.load(std::memory_order_acquire));
		const auto retireAfter = std::chrono::steady_clock::now() + std::chrono::milliseconds(150);
		if (it->second)
		{
			it->second->evicted = true;
			gBridge.retiredImports.push_back({ fence, retireAfter, std::move(it->second) });
			gBridge.retiredCount.store(gBridge.retiredImports.size() + gBridge.retiredContexts.size(), std::memory_order_release);
		}
		gBridge.imports.erase(it);
		gBridge.importCount.store(gBridge.imports.size(), std::memory_order_release);
	}
	ReapRetiredLocked();
}

bool IsQuiescent(QuiescentDiag* outDiag) noexcept
{
	QuiescentDiag diag{};
	diag.pendingCount = gBridge.pendingCount.load(std::memory_order_acquire);
	diag.lastSignaledBridgeFence = gBridge.lastSignaledBridgeFence.load(std::memory_order_acquire);
	diag.lastSubmittedVkFence = gBridge.lastSubmittedVkFence.load(std::memory_order_acquire);
	diag.fenceValue = gBridge.fenceValue.load(std::memory_order_acquire);
	diag.staleFallbackBatches = gBridge.staleFallbackBatches.load(std::memory_order_relaxed);

	std::unique_lock lock(gBridge.mutex, std::try_to_lock);
	if (!lock.owns_lock())
	{
		diag.lockContended = true;
		diag.quiescent = false;
		if (outDiag)
			*outDiag = diag;
		return false;
	}

	diag.retiredImports = static_cast<uint32_t>(gBridge.retiredImports.size());
	diag.retiredContexts = static_cast<uint32_t>(gBridge.retiredContexts.size());
	diag.d3d12Completed = gBridge.sharedFence ? gBridge.sharedFence->GetCompletedValue() : diag.lastSignaledBridgeFence;
	diag.hasNativeFence = (gBridge.nativeSharedFence != nullptr);
	diag.nativeCompleted = gBridge.nativeSharedFence ? gBridge.nativeSharedFence->GetCompletedValue() : diag.lastSignaledBridgeFence;

	auto countBusyRing = [&](const PostCopyRing& ring) noexcept {
		for (uint32_t i = 0; i < kRingSize; ++i)
		{
			const bool done = !ring.slotSignalPending[i] &&
				(!ring.slotFence[i] || ring.doneFence[i] == 0 || ring.slotFence[i]->GetCompletedValue() >= ring.doneFence[i]);
			if (!done)
				++diag.busyRingSlots;
		}
		for (const auto& p : ring.parkedAllocs)
		{
			const bool done = !p.signalPending &&
				(!p.fence || p.doneValue == 0 || p.fence->GetCompletedValue() >= p.doneValue);
			if (!done)
				++diag.busyParkedAllocs;
		}
	};
	countBusyRing(gBridge.directRing);
	countBusyRing(gBridge.computeRing);
	countBusyRing(gBridge.nativeDirectRing);
	countBusyRing(gBridge.nativeComputeRing);

	const bool d3d12Done = (diag.lastSignaledBridgeFence == 0) || !gBridge.sharedFence ||
		(diag.d3d12Completed >= diag.lastSignaledBridgeFence);
	const bool nativeDone = (diag.lastSignaledBridgeFence == 0) || !diag.hasNativeFence ||
		(diag.nativeCompleted >= diag.lastSignaledBridgeFence);

	diag.quiescent = (diag.pendingCount == 0u) && d3d12Done && nativeDone &&
		(diag.busyRingSlots == 0u) && (diag.busyParkedAllocs == 0u);
	if (outDiag)
		*outDiag = diag;
	return diag.quiescent;
}

void LogPendingBatches(const char* stage) noexcept
{
	const char* tag = stage ? stage : "unknown";
	std::unique_lock lock(gBridge.pendingMutex, std::try_to_lock);
	if (!lock.owns_lock())
	{
		Log::Info("wmma_pending_batches stage={} lock_contended=true pending_atomic={}",
			tag, gBridge.pendingCount.load(std::memory_order_acquire));
		return;
	}
	if (gBridge.pending.empty())
	{
		Log::Info("wmma_pending_batches stage={} count=0", tag);
		return;
	}
	Log::Info("wmma_pending_batches stage={} count={}", tag, gBridge.pending.size());
	for (size_t i = 0; i < gBridge.pending.size(); ++i)
	{
		const PendingBatch& b = gBridge.pending[i];
		std::string outs;
		for (uint32_t f = 0; f < b.frameCount && f < kMaxFrames; ++f)
		{
			if (f > 0) outs += ", ";
			outs += std::format("0x{:X}({})", reinterpret_cast<uintptr_t>(b.sharedOutputs[f].Get()),
				FormatResourceDebugName(b.sharedOutputs[f].Get()));
		}
		Log::Info("  pending[{}] cmdList=0x{:X} epoch={} frames={} preRec={} nextBB=0x{:X}({}) prevBB=0x{:X}({}) nextDepth=0x{:X}({}) nextMV=0x{:X}({}) nextHL=0x{:X}({}) fallbackRF=0x{:X}({}) directOut=0x{:X}({}) sharedOuts=[{}] copies={}",
			i,
			reinterpret_cast<uintptr_t>(b.cmdList),
			b.contextEpoch,
			b.frameCount,
			b.preRecorded ? "true" : "false",
			reinterpret_cast<uintptr_t>(b.nextBackbuffer.Get()), FormatResourceDebugName(b.nextBackbuffer.Get()),
			reinterpret_cast<uintptr_t>(b.prevBackbuffer.Get()), FormatResourceDebugName(b.prevBackbuffer.Get()),
			reinterpret_cast<uintptr_t>(b.nextDepth.Get()), FormatResourceDebugName(b.nextDepth.Get()),
			reinterpret_cast<uintptr_t>(b.nextMvecs.Get()), FormatResourceDebugName(b.nextMvecs.Get()),
			reinterpret_cast<uintptr_t>(b.nextHudless.Get()), FormatResourceDebugName(b.nextHudless.Get()),
			reinterpret_cast<uintptr_t>(b.fallbackRealFrame.Get()), FormatResourceDebugName(b.fallbackRealFrame.Get()),
			reinterpret_cast<uintptr_t>(b.directFirstGameOutput.Get()), FormatResourceDebugName(b.directFirstGameOutput.Get()),
			outs,
			b.copies.size());
	}
}

void PollReap() noexcept
{
	if (gBridge.retiredCount.load(std::memory_order_acquire) == 0u)
		return;
	std::unique_lock lock(gBridge.mutex, std::try_to_lock);
	if (!lock.owns_lock())
		return;
	ReapRetiredLocked(false);
}

uint64_t LastSignaledBridgeFence() noexcept
{
	if (!gBridge.active.load(std::memory_order_acquire))
		return 0ull;
	return (std::max)(
		gBridge.lastSignaledBridgeFence.load(std::memory_order_acquire),
		gBridge.lastSubmittedVkFence.load(std::memory_order_acquire));
}

bool IsBridgeFenceComplete(uint64_t value) noexcept
{
	if (value == 0ull || !gBridge.active.load(std::memory_order_acquire))
		return true;
	std::unique_lock lock(gBridge.mutex, std::try_to_lock);
	if (!lock.owns_lock())
		return false;
	if (!gBridge.sharedFence)
		return true;
	return xefg_fence::IsFenceSafeToRetire(gBridge.sharedFence->GetCompletedValue(), value);
}

VramTelemetry QueryVramTelemetry() noexcept
{
	std::lock_guard lock(gBridge.mutex);
	return QueryVramTelemetryLocked();
}

void UpdateCadenceBaseMs(float baseMs) noexcept
{
	if (baseMs > 0.0f && std::isfinite(baseMs))
	{
		const double us = static_cast<double>(baseMs) * 1000.0;
		const uint32_t clamped = us >= static_cast<double>(UINT32_MAX) ? UINT32_MAX : static_cast<uint32_t>(us + 0.5);
		gBridge.latestCadenceBaseUs.store(clamped, std::memory_order_release);
	}
}

void LogVramSnapshot(ID3D12Device* d3dDevice, const char* stage) noexcept
{
	const auto vt = QueryVramTelemetry();
	LogVramSnapshotWithTelemetry(d3dDevice, stage, vt);
}

Status Snapshot() noexcept
{
	Status s;
	s.built = true;
	s.active = gBridge.active.load(std::memory_order_acquire);
	s.tileM = gBridge.tileM;
	s.tileN = gBridge.tileN;
	s.tileK = gBridge.tileK;
	s.coopLayers = gBridge.coopLayers;
	s.batches = gBridge.batches.load(std::memory_order_relaxed);
	s.fallbacks = gBridge.fallbacks.load(std::memory_order_relaxed);
	const uint64_t waitSamples = gBridge.cpuWaitSamples.load(std::memory_order_relaxed);
	s.avgCpuWaitMs = waitSamples ? (static_cast<float>(gBridge.totalCpuWaitUs.load(std::memory_order_relaxed)) / (1000.0f * static_cast<float>(waitSamples))) : 0.0f;
	const uint64_t slotSamples = gBridge.slotWaitSamples.load(std::memory_order_relaxed);
	s.avgSlotWaitMs = slotSamples ? (static_cast<float>(gBridge.totalSlotWaitUs.load(std::memory_order_relaxed)) / (1000.0f * static_cast<float>(slotSamples))) : 0.0f;
	s.paceTimeouts = gBridge.paceTimeouts.load(std::memory_order_relaxed);
	s.lastSkipCpuPaceWait = gBridge.lastSkipCpuPaceWait.load(std::memory_order_relaxed);
	{
		std::lock_guard lock(gBridge.reasonMutex);
		s.reason = gBridge.reason;
	}
	return s;
}
} // namespace D3D12VulkanWmma
