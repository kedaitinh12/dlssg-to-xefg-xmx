#include "FrameGenerator.h"
#include "Timing/FeatureMeasure.h"
#include "InterpolationTimePolicy.h"
#include "FenceStatus.h"
#include "D3DCompilerLoader.h"
#include "VulkanRuntime.h"
#include "HudShaderCache.h"
#include <d3dcompiler.h>
#include "AsyncFrameTimer.h"
#include "ContextLifecycle.h"
#include "D3D12QueueFence.h"
#include "HangWatchdog.h"
#include "HwFlipQueue.h"
#include "WineCompat.h"
#include "Log.h"
#include "MfgKernels.h"
#include "MfgPort/Cuda/CudaPolicy.h"
#include "BridgeFaultTest.h"
#include "StallWatchdog.h"
#include "StackRoom.h"
#include "MfgPort/Cuda/cuda_route.h"
#include "MfgPort/Cuda/OverlayNative.h"
#include "MfgPort/AdapterIdentity.h"
#include "D3D12VulkanWmma.h"
#include "vulkan/Vkd3dInterop.h"
#include "vulkan/VulkanPolicy.h"
#include "MfgPort/ExecuteGuard.h"
#include "MfgPort/HalfInputs.h"
#include "MfgPort/SplatPaddedPolicy.h"
#include "MfgPort/Wmma/MfgUNetChainPolicy.h"
#include "MfgPort/Wmma/wmma_route.h"
#include "MfgPort/Dp4aPort.h"
#include "MfgPort/Dp4aNetworkPort.h"
#include "MfgPort/OpticalD3d12.h"
#include "MfgPort/FallbackFlowScalePolicy.h"
#include "MvEdgeFixPolicy.h"
#include "WarpProbe.h"
#include "QueueHooks.h"
#include "Plugin.h"
#include "RealVendor.h"
#include "RealVendorPolicy.h"
#include "ssgi/SsgiRoute.h"
#include "Util.h"

#include <DirectXMath.h>

#include <algorithm>
#include <cmath>
#include <cwchar>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <optional>
#include <numbers>
#include <span>
#include <string>
#include <utility>
#include <vector>

using namespace DirectX;

namespace
{
	// The optional fatbin is built from src/MfgPort/Cuda/xefg_cuda_layers.cu when CudaRoot is set.
	// Its absence is not an error: XeFG keeps running the DXIL/DP4a programs.
	std::vector<unsigned char> LoadCudaFatbin(const std::filesystem::path& path)
	{
		std::ifstream file(path, std::ios::binary);
		if (!file)
			return {};

		std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(file)), {});
		if (file.bad() || bytes.empty() || bytes.size() > 16 * 1024 * 1024)
			return {};

		return bytes;
	}

	void CudaRouteLog(const char* stage, const std::string& fields) noexcept
	{
		try
		{
			Log::Info("{} {}", stage, fields);
		}
		catch (...)
		{
		}
	}

	struct CachedAdapterVendor
	{
		uint32_t realVendorId = 0;
		uint32_t dxgiVendorId = 0;
		uint32_t realDeviceId = 0;
		uint32_t RealIds() const noexcept { return (realVendorId & 0xFFFFu) << 16 | (realDeviceId & 0xFFFFu); }
	};

	CachedAdapterVendor ResolveRealVendorIds(ID3D12Device* device) noexcept
	{
		const auto snap = xefg_wmma::Snapshot();
		if (snap.vendorId != 0 && snap.vendorId != RealVendorPolicy::kIntelVendorId && (snap.dxgiVendorId != 0 || snap.dxgiSpoofed))
			return { snap.vendorId, snap.dxgiVendorId };

		if (!device)
			return {};

		static std::mutex cacheMutex;
		static bool cached = false;
		static LUID cachedLuid{};
		static CachedAdapterVendor cachedValue{};

		const LUID luid = device->GetAdapterLuid();
		std::lock_guard lock(cacheMutex);
		if (cached && cachedLuid.HighPart == luid.HighPart && cachedLuid.LowPart == luid.LowPart)
			return cachedValue;

		const auto probe = adapter_identity::Probe(luid);
		cachedLuid = luid;
		cachedValue = { probe.vendorId, probe.dxgiVendorId, probe.deviceId };
		cached = true;
		return cachedValue;
	}
} // namespace

// States of the DLSSG resources when EvaluateFeature is called (same as dlssg-to-fsr3 assumes)
constexpr auto BackbufferState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr auto InputState = D3D12_RESOURCE_STATE_COPY_DEST; // depth, mvecs, hudless
constexpr auto OutputState = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

// What XeFG wants for its inputs, our copies always rest in this state
constexpr auto XeFGInputState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

// XeFG's own XMX network, shipped in libxess_fg.dll. XeFG only picks it on Intel GPUs whose driver reports XMX
constexpr int32_t XeFGXmxModel = 17;

// The mod's passes in XeFG's XMX network (src/xmx/XmxPasses.h)
static bool XmxPassesWanted() noexcept { return XmxPasses::Wanted(Plugin::options.xmxPasses.load(std::memory_order_relaxed)); }

// The raw DXGI_FORMAT number says nothing in a log, the games' formats are worth naming
static const char* FormatName(DXGI_FORMAT format)
{
	switch (format)
	{
	case DXGI_FORMAT_R8G8B8A8_UNORM:
		return "R8G8B8A8_UNORM";
	case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
		return "R8G8B8A8_UNORM_SRGB";
	case DXGI_FORMAT_B8G8R8A8_UNORM:
		return "B8G8R8A8_UNORM";
	case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
		return "B8G8R8A8_UNORM_SRGB";
	case DXGI_FORMAT_R10G10B10A2_UNORM:
		return "R10G10B10A2_UNORM";
	case DXGI_FORMAT_R16G16B16A16_FLOAT:
		return "R16G16B16A16_FLOAT";
	default:
		return "unknown format";
	}
}

// XeFG's HDR support is R10G10B10A2_UNORM in HDR10 / BT.2100 only, scRGB (FP16) is rejected. A resource doesn't
// carry its color space, so the format is the only hint there is: FP16 on a swap chain means scRGB HDR in practice
static const char* HdrDescription(DXGI_FORMAT format)
{
	switch (format)
	{
	case DXGI_FORMAT_R10G10B10A2_UNORM:
		return "HDR10 / BT.2100";
	case DXGI_FORMAT_R16G16B16A16_FLOAT:
		return "scRGB, not supported by XeFG";
	case DXGI_FORMAT_R8G8B8A8_UNORM:
	case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
	case DXGI_FORMAT_B8G8R8A8_UNORM:
	case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
		return "SDR";
	default:
		return "unknown color space";
	}
}

static bool IsHdrFormat(DXGI_FORMAT format) noexcept
{
	return format == DXGI_FORMAT_R10G10B10A2_UNORM || format == DXGI_FORMAT_R16G16B16A16_FLOAT;
}

// XeFG only accepts 8-bit UNORM/sRGB and HDR10 R10G10B10A2_UNORM; scRGB FP16 (R16G16B16A16_FLOAT) is rejected by libxess_fg.
static bool IsSupportedXeFGColorFormat(DXGI_FORMAT format) noexcept
{
	switch (format)
	{
	case DXGI_FORMAT_R8G8B8A8_UNORM:
	case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
	case DXGI_FORMAT_B8G8R8A8_UNORM:
	case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
	case DXGI_FORMAT_R10G10B10A2_UNORM:
		return true;
	default:
		return false;
	}
}

// XeFG stock network. libxess_fg.dll does not ship its multi frame variant (16), which Init would switch to for
// more than one generated frame, so it gets forced. The XMX port publishes 16, and then Init loads the cheaper MFG
// model: one optical flow field for the whole batch instead of one per generated frame

namespace IntelDirectBridge
{
	constexpr uint32_t kDirectRingSize = 8;
	using ExecuteCommandListsFn = QueueHooks::ExecuteCommandListsFn;

	struct PendingDirectJob
	{
		ID3D12CommandList* cmdList = nullptr;
		ID3D12CommandList* unwrappedCmdList = nullptr;
		std::shared_ptr<void> contextKeepAlive;
		xefgd_handle_t handle = nullptr;
		xefgd_exec_params_t params{};
		ID3D12Resource* outputsCopy[FrameGenerator::MaxFrames]{};
		xefgd_2d_t outputBasesCopy[FrameGenerator::MaxFrames]{};
		float interpolationTime = 0.0f;
		// Only single-output jobs (2x / direct output) own their ppOutputs/pOutputBases copies. Multi-frame
		// batches keep pointing at Context::outputs / outputBases: XeFG requires the same ppOutputs array for
		// every frame of a pair, and the context arrays stay alive through contextKeepAlive.
		bool ownsOutputArrays = false;
		ComPtr<ID3D12Resource> srcOutput;
		ComPtr<ID3D12Resource> dstOutput;
		D3D12_RESOURCE_STATES outputState = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
		bool logFirst = false;
		int32_t model = 0;
		int32_t activeModel = 0;
		uint32_t frameCount = 0;
		uint32_t initMaxFrames = 0;
		uint32_t outputFlags = 0;
		XmxUploads::Context* uploads = nullptr; // the context's
		XmxPasses::Context* passes = nullptr;   // the same
		XmxPasses::Frame passesFrame;
	};

	struct BridgeState
	{
		std::mutex mutex;
		ID3D12Device* boundDevice = nullptr;
		ComPtr<ID3D12Device> deviceRef;
		ComPtr<ID3D12CommandQueue> directQueue;
		ComPtr<ID3D12Fence> bridgeFence;
		uint64_t bridgeFenceValue = 0;
		ComPtr<ID3D12Fence> directFence;
		uint64_t directFenceValue = 0;
		HANDLE directFenceEvent = nullptr;

		ComPtr<ID3D12CommandAllocator> alloc[kDirectRingSize];
		ComPtr<ID3D12GraphicsCommandList> list[kDirectRingSize];
		uint64_t slotFence[kDirectRingSize]{};
		std::shared_ptr<void> slotContextKeepAlive[kDirectRingSize];
		ComPtr<ID3D12Resource> slotOutputKeepAlive[kDirectRingSize];
		ComPtr<ID3D12Resource> slotSrcOutputKeepAlive[kDirectRingSize];
		uint32_t ringIndex = 0;

		std::atomic<ID3D12CommandQueue*> directQueueRaw{ nullptr };

		std::mutex pendingMutex;
		std::vector<PendingDirectJob> pending;
		std::atomic<uint32_t> pendingCount{ 0 };
		std::atomic<uint64_t> totalExecuted{ 0 };
		std::atomic<bool> disabledByWatchdog{ false };

		bool loggedHookFailure = false;
	};

	// Kept alive for process lifetime so CRT exit never calls into a torn-down D3D12 driver.
	BridgeState& gBridge = *new BridgeState;

	// Vtable patching is shared via QueueHooks so Intel DIRECT bridge and O0 Queue Probe never clobber each other.

	bool WaitDirectFenceLocked(uint64_t target, DWORD timeoutMs) noexcept
	{
		if (target == 0 || !gBridge.directFence)
			return true;
		const auto fenceSt = xefg_fence::ClassifyFenceDone(gBridge.directFence->GetCompletedValue(), target);
		if (fenceSt == xefg_fence::FenceState::Completed)
			return true;
		// Device removed: nothing is in flight any more, so the slot / keep-alives can be retired.
		if (fenceSt == xefg_fence::FenceState::DeviceRemoved)
			return true;
		if (!gBridge.directFenceEvent)
			return false;
		if (FAILED(gBridge.directFence->SetEventOnCompletion(target, gBridge.directFenceEvent)))
			return false;
		// The event can also be from an earlier wait that was given up, for a lower value: only the fence says that this one is reached
		for (const ULONGLONG until = GetTickCount64() + timeoutMs;;)
		{
			const ULONGLONG now = GetTickCount64();
			WaitForSingleObject(gBridge.directFenceEvent, now < until ? static_cast<DWORD>(until - now) : 0u);
			if (xefg_fence::ClassifyFenceDone(gBridge.directFence->GetCompletedValue(), target) != xefg_fence::FenceState::Pending)
				return true;
			if (now >= until)
				return false;
		}
	}

	void CopyResourceOnDirectList(
		ID3D12GraphicsCommandList* cmdList, ID3D12Resource* dst, ID3D12Resource* src,
		D3D12_RESOURCE_STATES state) noexcept
	{
		if (!cmdList || !dst || !src || dst == src)
			return;

		D3D12_RESOURCE_BARRIER barriers[2]{};
		barriers[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
		barriers[0].Transition = { src, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, state, D3D12_RESOURCE_STATE_COPY_SOURCE };
		barriers[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
		barriers[1].Transition = { dst, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, state, D3D12_RESOURCE_STATE_COPY_DEST };
		cmdList->ResourceBarrier(2, barriers);

		cmdList->CopyResource(dst, src);

		std::swap(barriers[0].Transition.StateBefore, barriers[0].Transition.StateAfter);
		std::swap(barriers[1].Transition.StateBefore, barriers[1].Transition.StateAfter);
		cmdList->ResourceBarrier(2, barriers);
	}

	void ExecuteDirectJobOnQueue(ID3D12CommandQueue* callerQueue, PendingDirectJob& job) noexcept
	{
		std::lock_guard lock(gBridge.mutex);
		if (!gBridge.directQueue || !gBridge.bridgeFence || !gBridge.directFence || !job.handle)
			return;

		const uint64_t bridgeVal = ++gBridge.bridgeFenceValue;
		if (FAILED(callerQueue->Signal(gBridge.bridgeFence.Get(), bridgeVal)))
			return;
		StallWatchdog::RecordGpuWait("fg_direct_bridge_wait", gBridge.bridgeFence.Get(), bridgeVal);
	if (FAILED(gBridge.directQueue->Wait(gBridge.bridgeFence.Get(), bridgeVal)))
			return;

		const uint32_t slot = gBridge.ringIndex % kDirectRingSize;
		if (!WaitDirectFenceLocked(gBridge.slotFence[slot], 500u))
		{
			Log::Warn("Intel DIRECT queue bridge: ring slot {} timed out waiting for prior direct execution", slot);
			return;
		}
		gBridge.slotContextKeepAlive[slot].reset();
		gBridge.slotOutputKeepAlive[slot].Reset();
		gBridge.slotSrcOutputKeepAlive[slot].Reset();

		ID3D12CommandAllocator* alloc = gBridge.alloc[slot].Get();
		ID3D12GraphicsCommandList* list = gBridge.list[slot].Get();
		if (!alloc || !list || FAILED(alloc->Reset()) || FAILED(list->Reset(alloc, nullptr)))
			return;

		// Repoint params arrays into the job's owned copies only for single-output jobs (the caller's
		// directOutputs array lives on its stack). Multi-frame jobs keep the shared context arrays.
		if (job.ownsOutputArrays)
		{
			job.params.ppOutputs = job.outputsCopy;
			job.params.pOutputBases = job.outputBasesCopy;
		}

		if (job.logFirst)
		{
			Log::Info("First XeFG::Execute (Intel DIRECT bridge): model={} (active={}), callerCmdList=COMPUTE (2) -> directQueue=DIRECT (0), frameCount={}, initMaxFrames={}, outputFlags={:#x}",
				job.model, job.activeModel, job.frameCount, job.initMaxFrames, job.outputFlags);
		}

		xefgd_result_t execRes = static_cast<xefgd_result_t>(-1);
		{
			Log::ScopedDredEvent dredEvent(list, L"dlssg-to-xefg: intel-direct-execute");
			const XmxUploads::Scope uploads(job.uploads, list, job.params);
			XmxPasses::Scope passes(job.passes, list, job.passesFrame);
			execRes = XeFG::Execute(job.handle, list, job.params, passes.Time(job.interpolationTime));
			passes.Finish(execRes == XEFGD_RESULT_SUCCESS);
			if (execRes == XEFGD_RESULT_SUCCESS)
				xefg_cuda::NoteDeltaWarpD3d12Execute();
		}
		if (execRes == XEFGD_RESULT_SUCCESS)
		{
			CopyResourceOnDirectList(list, job.dstOutput.Get(), job.srcOutput.Get(), job.outputState);
		}
		else if (execRes < 0)
		{
			Log::Error("XeFG Execute error (Intel DIRECT bridge): {}", execRes);
		}

		if (FAILED(list->Close()))
		{
			if (job.passes)
				job.passes->Forget();
			return;
		}
		if (BridgeFaultTest::ShouldInjectCloseFail())
		{
			Log::Warn("WARNING: Intel DIRECT queue bridge: TestCloseFail (skipping ExecuteCommandLists)");
			return;
		}
		if (BridgeFaultTest::IsStallArmed(bridge_fault_test::Kind::Intel))
		{
			ComPtr<ID3D12Device> bridgeDev;
			if (SUCCEEDED(gBridge.directQueue->GetDevice(IID_PPV_ARGS(&bridgeDev))) && bridgeDev)
				BridgeFaultTest::MaybeInjectQueueStall(bridge_fault_test::Kind::Intel, bridgeDev.Get(), gBridge.directQueue.Get());
		}

		ID3D12CommandList* submitList = list;
		gBridge.directQueue->ExecuteCommandLists(1, &submitList);

		const uint64_t doneVal = ++gBridge.directFenceValue;
		if (SUCCEEDED(gBridge.directQueue->Signal(gBridge.directFence.Get(), doneVal)))
		{
			gBridge.slotFence[slot] = doneVal;
			gBridge.slotContextKeepAlive[slot] = std::move(job.contextKeepAlive);
			gBridge.slotOutputKeepAlive[slot] = std::move(job.dstOutput);
			gBridge.slotSrcOutputKeepAlive[slot] = std::move(job.srcOutput);
			++gBridge.ringIndex;
			gBridge.totalExecuted.fetch_add(1u, std::memory_order_relaxed);
			StallWatchdog::RecordModFence(gBridge.directFence.Get(), doneVal);
		StallWatchdog::RecordGpuWait("fg_caller_direct_wait", gBridge.directFence.Get(), doneVal);
		callerQueue->Wait(gBridge.directFence.Get(), doneVal);
		}
	}

	bool BridgeExecuteHandler(
		ID3D12CommandQueue* self, UINT numCommandLists, ID3D12CommandList* const* ppCommandLists,
		ExecuteCommandListsFn orig) noexcept
	{
		if (!orig)
			return true;

		if (self == gBridge.directQueueRaw.load(std::memory_order_acquire) ||
			gBridge.pendingCount.load(std::memory_order_acquire) == 0 ||
			!numCommandLists || !ppCommandLists)
		{
			orig(self, numCommandLists, ppCommandLists);
			return true;
		}

		struct MatchedSlice
		{
			UINT cmdIndex = 0;
			PendingDirectJob job;
		};
		std::vector<MatchedSlice> matched;
		{
			std::lock_guard lock(gBridge.pendingMutex);
			if (!gBridge.pending.empty())
			{
				for (UINT i = 0; i < numCommandLists; ++i)
				{
					ID3D12CommandList* cl = ppCommandLists[i];
					for (auto it = gBridge.pending.begin(); it != gBridge.pending.end();)
					{
						if (cl == it->cmdList || (it->unwrappedCmdList && cl == it->unwrappedCmdList))
						{
							matched.push_back({ i, std::move(*it) });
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

		if (matched.empty())
		{
			orig(self, numCommandLists, ppCommandLists);
			return true;
		}

		// Split the caller's ExecuteCommandLists batch at each matched command list so any subsequent
		// command list in the same submission sees the fence-synchronized DIRECT output.
		UINT sliceStart = 0;
		for (size_t m = 0; m < matched.size(); ++m)
		{
			const UINT targetIdx = matched[m].cmdIndex;
			if (targetIdx >= sliceStart)
			{
				orig(self, targetIdx - sliceStart + 1, ppCommandLists + sliceStart);
				sliceStart = targetIdx + 1;
			}
			ExecuteDirectJobOnQueue(self, matched[m].job);
		}
		if (sliceStart < numCommandLists)
			orig(self, numCommandLists - sliceStart, ppCommandLists + sliceStart);
		return true;
	}

	void ResetLocked() noexcept
	{
		const bool drained = WaitDirectFenceLocked(gBridge.directFenceValue, 500u);
		if (drained)
		{
			for (uint32_t i = 0; i < kDirectRingSize; ++i)
			{
				gBridge.slotContextKeepAlive[i].reset();
				gBridge.slotOutputKeepAlive[i].Reset();
				gBridge.slotSrcOutputKeepAlive[i].Reset();
				gBridge.slotFence[i] = 0;
			}
		}
		gBridge.directQueueRaw.store(nullptr, std::memory_order_release);
		for (uint32_t i = 0; i < kDirectRingSize; ++i)
		{
			gBridge.list[i].Reset();
			gBridge.alloc[i].Reset();
		}
		gBridge.directQueue.Reset();
		gBridge.bridgeFence.Reset();
		gBridge.directFence.Reset();
		gBridge.deviceRef.Reset();
		gBridge.boundDevice = nullptr;
		gBridge.bridgeFenceValue = 0;
		gBridge.directFenceValue = 0;
		gBridge.ringIndex = 0;
		gBridge.totalExecuted.store(0u, std::memory_order_release);
		gBridge.disabledByWatchdog.store(false, std::memory_order_release);
	}

	bool EnsureReady(ID3D12Device* dev) noexcept
	{
		if (!dev)
			return false;
		std::lock_guard lock(gBridge.mutex);
		if (gBridge.boundDevice == dev && gBridge.directQueue)
			return true;

		if (gBridge.boundDevice != nullptr)
			ResetLocked();

		D3D12_COMMAND_QUEUE_DESC qd{};
		qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
		qd.Priority = D3D12_COMMAND_QUEUE_PRIORITY_NORMAL;
		qd.Flags = D3D12_COMMAND_QUEUE_FLAG_NONE;
		if (FAILED(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&gBridge.directQueue))) || !gBridge.directQueue)
			return false;

		if (FAILED(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gBridge.bridgeFence))) ||
			FAILED(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gBridge.directFence))))
		{
			ResetLocked();
			return false;
		}
		if (!gBridge.directFenceEvent)
			gBridge.directFenceEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);

		for (uint32_t i = 0; i < kDirectRingSize; ++i)
		{
			if (FAILED(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&gBridge.alloc[i]))) ||
				FAILED(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, gBridge.alloc[i].Get(), nullptr, IID_PPV_ARGS(&gBridge.list[i]))) ||
				FAILED(gBridge.list[i]->Close()))
			{
				ResetLocked();
				return false;
			}
		}

		QueueHooks::SetExecuteBridgeHandler(&BridgeExecuteHandler);
		bool hooked = false;
		auto tryHook = [&](ID3D12Device* d, D3D12_COMMAND_LIST_TYPE type) {
			D3D12_COMMAND_QUEUE_DESC probeDesc{};
			probeDesc.Type = type;
			ComPtr<ID3D12CommandQueue> probeQ;
			if (SUCCEEDED(d->CreateCommandQueue(&probeDesc, IID_PPV_ARGS(&probeQ))) && probeQ)
				hooked |= QueueHooks::HookQueueExecuteForBridge(probeQ.Get());
		};
		tryHook(dev, D3D12_COMMAND_LIST_TYPE_COMPUTE);
		tryHook(dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
		ComPtr<ID3D12Device> nativeDev;
		single_overlay::native::Unwrap<ID3D12Device>(dev, nativeDev);
		if (nativeDev && nativeDev.Get() != dev)
		{
			tryHook(nativeDev.Get(), D3D12_COMMAND_LIST_TYPE_COMPUTE);
			tryHook(nativeDev.Get(), D3D12_COMMAND_LIST_TYPE_DIRECT);
		}
		if (!hooked)
		{
			if (!gBridge.loggedHookFailure)
			{
				gBridge.loggedHookFailure = true;
				Log::Warn("Intel DIRECT queue bridge: failed to hook ID3D12CommandQueue::ExecuteCommandLists; falling back to caller queue");
			}
			ResetLocked();
			return false;
		}

		gBridge.boundDevice = dev;
		gBridge.deviceRef = dev;
		gBridge.directQueueRaw.store(gBridge.directQueue.Get(), std::memory_order_release);
		Log::Info("Intel DIRECT queue bridge ready (routing COMPUTE XeFG::Execute calls to fence-synchronized DIRECT queue)");
		return true;
	}

	bool Schedule(
		ID3D12Device* dev, ID3D12GraphicsCommandList* cmdList, ID3D12GraphicsCommandList* unwrappedCmdList,
		std::shared_ptr<void> contextKeepAlive, xefgd_handle_t handle,
		const xefgd_exec_params_t& params, uint32_t outputCount, float interpolationTime,
		ID3D12Resource* srcOutput, ID3D12Resource* dstOutput, D3D12_RESOURCE_STATES outputState,
		bool logFirst, int32_t model, int32_t activeModel, uint32_t frameCount,
		uint32_t initMaxFrames, uint32_t outputFlags, XmxUploads::Context* uploads, XmxPasses::Context* passes,
		const XmxPasses::Frame& passesFrame) noexcept
	{
		if (gBridge.disabledByWatchdog.load(std::memory_order_acquire))
			return false;
		if (!EnsureReady(dev) || !cmdList || !handle)
			return false;

		PendingDirectJob job{};
		job.cmdList = cmdList;
		job.unwrappedCmdList = unwrappedCmdList;
		job.contextKeepAlive = std::move(contextKeepAlive);
		job.handle = handle;
		job.uploads = uploads;
		job.passes = passes;
		job.passesFrame = passesFrame;
		job.params = params;
		job.ownsOutputArrays = (outputCount <= 1u);
		const uint32_t copyCount = std::min(outputCount, FrameGenerator::MaxFrames);
		for (uint32_t i = 0; i < copyCount; ++i)
		{
			job.outputsCopy[i] = params.ppOutputs ? params.ppOutputs[i] : nullptr;
			job.outputBasesCopy[i] = params.pOutputBases ? params.pOutputBases[i] : xefgd_2d_t{};
		}
		job.interpolationTime = interpolationTime;
		job.srcOutput = srcOutput;
		job.dstOutput = dstOutput;
		job.outputState = outputState;
		job.logFirst = logFirst;
		job.model = model;
		job.activeModel = activeModel;
		job.frameCount = frameCount;
		job.initMaxFrames = initMaxFrames;
		job.outputFlags = outputFlags;

		std::lock_guard lock(gBridge.pendingMutex);
		const uint32_t pendingNow = static_cast<uint32_t>(gBridge.pending.size());
		const uint64_t executedNow = gBridge.totalExecuted.load(std::memory_order_acquire);
		if (VulkanPolicy::ShouldTripIntelDirectBridgeWatchdog(pendingNow, executedNow))
		{
			gBridge.pending.clear();
			gBridge.pendingCount.store(0, std::memory_order_release);
			gBridge.disabledByWatchdog.store(true, std::memory_order_release);
			Log::Warn("Intel DIRECT queue bridge watchdog tripped: {} queued jobs were not consumed by ExecuteCommandLists (totalExecuted={}); auto-disabling DIRECT bridge and falling back to caller command list",
				pendingNow, executedNow);
			return false;
		}
		gBridge.pending.push_back(std::move(job));
		gBridge.pendingCount.store(static_cast<uint32_t>(gBridge.pending.size()), std::memory_order_release);
		return true;
	}

	void DrainAndClearPending() noexcept
	{
		{
			std::lock_guard lock(gBridge.pendingMutex);
			gBridge.pending.clear();
			gBridge.pendingCount.store(0, std::memory_order_release);
		}
		std::lock_guard lock(gBridge.mutex);
		if (!gBridge.directQueue)
			return;
		if (WaitDirectFenceLocked(gBridge.directFenceValue, 500u))
		{
			for (uint32_t i = 0; i < kDirectRingSize; ++i)
			{
				gBridge.slotContextKeepAlive[i].reset();
				gBridge.slotOutputKeepAlive[i].Reset();
				gBridge.slotSrcOutputKeepAlive[i].Reset();
			}
		}
	}
}

static ContextOwnershipCoordinator& ContextOwner() noexcept
{
	static ContextOwnershipCoordinator* coordinator = new ContextOwnershipCoordinator;
	return *coordinator;
}

struct ParkedContextEntry
{
	std::shared_ptr<FrameGenerator::Context> context;
	ComPtr<ID3D12Device> device;
	ContextReuseKey key{};
	std::vector<std::shared_ptr<DeferredDestroy::FenceSignal>> signals;
	uint64_t parkedAtMs = 0;
};

static std::mutex gParkedContextMutex;
// Never destroyed: a context still parked when the process exits would otherwise be torn down during static
// destruction (~Context -> xefg_wmma::OnContextDestroyed -> gUNetChain, wmma_route.cpp's static, already gone),
// an ACCESS_VIOLATION after "Session end" (Silent Hill 2, #515, dll+0xB75E5). Like ContextOwner() above.
static std::optional<ParkedContextEntry>& gParkedContext = *new std::optional<ParkedContextEntry>();

static ContextReuseNetworkPath ToReuseNetworkPath(Plugin::Network net) noexcept
{
	switch (net)
	{
	case Plugin::Network::Cuda: return ContextReuseNetworkPath::Cuda;
	case Plugin::Network::Fallback: return ContextReuseNetworkPath::Fallback;
	case Plugin::Network::XmxNative: return ContextReuseNetworkPath::XmxNative;
	case Plugin::Network::Wmma: return ContextReuseNetworkPath::Wmma;
	case Plugin::Network::Dp4aPerformance: return ContextReuseNetworkPath::Dp4aPerformance;
	case Plugin::Network::XmxPort:
	default: return ContextReuseNetworkPath::XmxPort;
	}
}

static uint64_t QueryDeviceAdapterLuidU64(ID3D12Device* dev) noexcept
{
	if (!dev)
		return 0;
	const LUID luid = dev->GetAdapterLuid();
	return (static_cast<uint64_t>(static_cast<uint32_t>(luid.HighPart)) << 32) |
		static_cast<uint64_t>(static_cast<uint32_t>(luid.LowPart));
}

static void AppendWmmaBridgeSignal(std::vector<std::shared_ptr<DeferredDestroy::FenceSignal>>& signals)
{
	const uint64_t bridgeFence = D3D12VulkanWmma::LastSignaledBridgeFence();
	if (bridgeFence > 0ull && !D3D12VulkanWmma::IsBridgeFenceComplete(bridgeFence))
	{
		signals.push_back(DeferredDestroy::MakeCompletedFenceSignal([bridgeFence]() noexcept {
			return D3D12VulkanWmma::IsBridgeFenceComplete(bridgeFence);
		}));
	}
}

namespace
{
	std::mutex gActiveFrameGenMutex;
	FrameGenerator* gActiveFrameGen = nullptr;

	int64_t QpcNow() noexcept
	{
		LARGE_INTEGER li{};
		QueryPerformanceCounter(&li);
		return li.QuadPart;
	}

	int64_t QpcFreq() noexcept
	{
		static const int64_t sFreq = []() noexcept {
			LARGE_INTEGER li{};
			return (QueryPerformanceFrequency(&li) && li.QuadPart > 0) ? li.QuadPart : 0;
		}();
		return sFreq;
	}

	const int64_t gPluginLoadQpc = QpcNow();
	std::atomic<int64_t> gInitXeFgLoadTicks{ 0 };
	std::atomic<int64_t> gInitModelPortTicks{ 0 };
	std::atomic<int64_t> gInitCudaInstallTicks{ 0 };
	std::atomic<int64_t> gInitWmmaInstallTicks{ 0 };
	std::atomic<int64_t> gInitWmmaDeferredTicks{ 0 };
	std::atomic<bool> gHasWmmaDeferredTicks{ false };
	std::atomic<bool> gFirstContextInitTimingLogged{ false };

	bool InstallMfgKernelsTimed()
	{
		const int64_t t0 = QpcNow();
		const bool ok = MfgKernels::Install(XeFG::Module());
		const int64_t t1 = QpcNow();
		if (t1 > t0)
			gInitModelPortTicks.fetch_add(t1 - t0, std::memory_order_relaxed);
		return ok;
	}
}

void FrameGenerator::RecordXeFgLoadTicks(int64_t ticks) noexcept
{
	if (ticks > 0)
		gInitXeFgLoadTicks.fetch_add(ticks, std::memory_order_relaxed);
}

void FrameGenerator::RecordWmmaDeferredTicks(int64_t ticks) noexcept
{
	if (ticks > 0)
		gInitWmmaDeferredTicks.fetch_add(ticks, std::memory_order_relaxed);
	gHasWmmaDeferredTicks.store(true, std::memory_order_release);
}

FrameGenerator::FrameGenerator(ID3D12Device* device, bool vkd3dInterop) : device(device), vkd3dInterop(vkd3dInterop), dredWatchdog(vkd3dInterop ? nullptr : device)
{
	dredArmedQpc = QpcNow();
	{
		std::lock_guard lock(gActiveFrameGenMutex);
		gActiveFrameGen = this;
	}
	if (!vkd3dInterop && QueueHooks::IsProbeOrOverlapActive(/*isHost=*/false))
		QueueHooks::EnsureProbeInstalled(device, /*isHost=*/false, nullptr);
}

void FrameGenerator::LogPendingHudOverlayExit() noexcept
{
	HudTier::OverlayExitInfo exitInfo{};
	if (!hudTierState.ConsumeOverlayExit(exitInfo))
		return;
	if (!loggedHudOverlay)
		return;
	const char* hudlessSrc = loggedHudOverlayBackbuffer ? "backbuffer" : "raw";
	loggedHudOverlay = false;
	loggedHudOverlayBackbuffer = false;
	if (const char* reason = HudTier::OverlayExitReasonField(exitInfo.reason))
		Log::Info("hud_tier \"state\":\"overlay_exit\",\"frames\":{},\"ms\":{},\"hudless\":\"{}\",\"reason\":\"{}\"",
			exitInfo.frames, exitInfo.durationMs, hudlessSrc, reason);
	else
		Log::Info("hud_tier \"state\":\"overlay_exit\",\"frames\":{},\"ms\":{},\"hudless\":\"{}\"",
			exitInfo.frames, exitInfo.durationMs, hudlessSrc);
}

// See DriverOptimize.h. One for all generators, as it holds for a whole device
struct DriverRequest
{
	std::mutex mutex;
	DriverOptimize policy;
	ID3D12Device* device = nullptr; // only to be compared, it may be gone
	ComPtr<ID3D12Device6> asked;    // the one it's asked of, for as long as it is
	uint32_t lines = 0u;

	// With mutex held. why: what the driver gets it back for
	void Do(DriverOptimize::Call call, ID3D12Device6* device6, uint64_t now, const char* why) noexcept
	{
		constexpr uint32_t kLines = 40u;
		const bool was = policy.On(), ask = call == DriverOptimize::Call::Ask;
		BOOL more = FALSE;
		const HRESULT hr = device6 ? device6->SetBackgroundProcessingMode(ask ? D3D12_BACKGROUND_PROCESSING_MODE_ALLOW_INTRUSIVE_MEASUREMENTS
			: D3D12_BACKGROUND_PROCESSING_MODE_ALLOWED, D3D12_MEASUREMENTS_ACTION_KEEP_ALL, nullptr, &more) : E_NOINTERFACE;
		const bool news = policy.Answer(now, call, SUCCEEDED(hr), more != FALSE);
		if (!policy.On())
			asked = nullptr;
		else if (asked.Get() != device6)
			asked = device6;
		if (!news || lines++ >= kLines)
			return;
		if (FAILED(hr))
			Log::Warn("Driver optimization: it can't be {} ({:#010x})", ask ? "asked for" : "left to the driver again", static_cast<uint32_t>(hr));
		else if (!ask)
			Log::Info("Driver optimization: up to the driver again, {}", why);
		else
			Log::Info("Driver optimization: {}, the driver {}", was ? "goes on" : "asked for", more ? "wants to see more frames" : "needs no more frames");
	}

	// Of another thread, for games that stop generating frames without a word (StallWatchdog.h)
	static void Poll() noexcept
	{
		auto& r = Get();
		std::scoped_lock guard(r.mutex);
		if (const uint64_t now = GetTickCount64(); r.asked && r.policy.Idle(now))
			r.Do(DriverOptimize::Call::Leave, r.asked.Get(), now, "no frames are generated");
	}

	// Never destroyed: when the process ends the device may be gone before
	static DriverRequest& Get() noexcept
	{
		static DriverRequest* const one = new DriverRequest;
		return *one;
	}
};

bool FrameGenerator::DriverOptimizes() noexcept
{
	auto& r = DriverRequest::Get();
	const uint64_t now = GetTickCount64();
	std::scoped_lock guard(r.mutex);
	if (r.device != device.Get())
	{
		if (r.asked)
			r.Do(DriverOptimize::Call::Leave, r.asked.Get(), now, "another device generates the frames");
		r.device = device.Get();
		r.policy = {};
		if (vkd3dInterop || VulkanRuntime::IsXvkDevice(device.Get()) || ResolveRealVendorIds(device.Get()).realVendorId != 0x10DEu)
			r.policy.Never();
	}
	const auto& o = Plugin::options;
	const bool warps = o.rewrittenWarpD3d12.load(std::memory_order_relaxed) || o.rewrittenWarpAll.load(std::memory_order_relaxed) ||
		o.opticalComposeD3d12.load(std::memory_order_relaxed);
	const auto call = r.policy.Next(now, warps && o.driverOptimizes.load(std::memory_order_relaxed), xefg_pipelines_created.load(std::memory_order_relaxed), warps);
	if (call != DriverOptimize::Call::None)
	{
		ComPtr<ID3D12Device6> device6 = r.asked;
		if (!device6)
			device.As(&device6);
		r.Do(call, device6.Get(), now, "it isn't needed");
		if (r.policy.On())
			StallWatchdog::SetPollCallback(&DriverRequest::Poll);
	}
	return r.policy.Watches(now);
}

FrameGenerator::~FrameGenerator()
{
	{
		auto& r = DriverRequest::Get();
		std::scoped_lock guard(r.mutex);
		if (r.device == device.Get())
		{
			if (r.asked && !Log::IsProcessShuttingDown())
				r.Do(DriverOptimize::Call::Leave, r.asked.Get(), GetTickCount64(), "frame generation is off");
			r.device = nullptr;
		}
	}
	if (!vkd3dInterop)
	{
		QueueHooks::NotifyOverlapDisarm("destroy");
		QueueHooks::ShutdownOverlap(!Log::IsProcessShuttingDown());
	}
	if (warp_probe::IsEnabled())
		warp_probe::NotifyHardReset();
	hudTierState.EndOverlay(GetTickCount64());
	LogPendingHudOverlayExit();
	if (const auto p = execErrDedup.FlushPending(); p.hasPrevSummary)
		Log::Warn("XeFG Execute error {} repeated {}x before release", p.prevCode, p.prevSuppressed);
	if (const auto p = execWarnDedup.FlushPending(); p.hasPrevSummary)
		Log::Debug("XeFG Execute warning {} repeated {}x before release", p.prevCode, p.prevSuppressed);
	if (evalDiag.TotalEvals() > 0u)
	{
		const uint64_t maskedStock = xefg_wmma::MaskedStockDispatches();
		if (maskedStock > 0u)
			Log::Info("{} masked_stock={}", evalDiag.FormatSummary("D3D12", "release"), maskedStock);
		else
			Log::Info("{}", evalDiag.FormatSummary("D3D12", "release"));
	}
	completionStamp.LogAndReset("release");
	if (completionStamp.readback)
	{
		if (completionStamp.mapped)
		{
			completionStamp.readback->Unmap(0, nullptr);
			completionStamp.mapped = nullptr;
		}
		completionStamp.ready = false;
		DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(completionStamp.readback)),
			/*heavy=*/false, ActiveGpuSignals());
	}
	xefg_wmma::SetAbPairState(false, 2u, true);
	xefg_cuda::SetAbPairState(false, true);
	mfgCopiesVerifier.Retire(ActiveGpuSignals());
	if (abProfiler.IsActive())
		abProfiler.ShutdownDeferred(ActiveGpuSignals());
	// Destroy XeFG context while gActiveFrameGen is still registered so OnContextDestroyed retires U-Net chain buffers
	// with explicit ActiveGpuSignals(), then unregister this generator before members tear down.
	context.reset();
	xefg_dp4a_port::Release(device.Get());
	xefg_warp_times::Release();
	xefg_wave_matrix::Release(device.Get());
	xefg_optical_d3d12::OnCleanShutdown(device && FAILED(device->GetDeviceRemovedReason()));
	xefg_cuda::NoteDeltaWarpAllCleanShutdown(device && FAILED(device->GetDeviceRemovedReason()));
	xefg_wmma::NoteAcoUNetCleanShutdown(device && FAILED(device->GetDeviceRemovedReason()));
	std::lock_guard lock(gActiveFrameGenMutex);
	if (gActiveFrameGen == this)
		gActiveFrameGen = nullptr;
}

std::vector<std::shared_ptr<DeferredDestroy::FenceSignal>> FrameGenerator::ActiveGpuSignals() const
{
	std::vector<std::shared_ptr<DeferredDestroy::FenceSignal>> out;
	{
		std::lock_guard lock(activeSignalsMutex);
		out = activeGpuSignals;
	}
	AppendWmmaBridgeSignal(out);
	return out;
}

bool FrameGenerator::TryParkContext() noexcept
{
	if (vkd3dInterop || !context || !context->handle || !device)
		return false;
	// The D3D12->Vulkan WMMA bridge keeps its own per-generator init/refresh state (async init, shared-texture
	// refresh, pinned pre-refresh textures); a new generator would start that over on an adopted handle
	if (settings.useWmmaBridge || context->sharedTexturesMode)
		return false;
	if (Log::IsProcessShuttingDown() || wmmaExitPending || vramGuard.active)
		return false;
	if (context->deviceLostLatched || context->consecutiveExecuteFailures > 0u)
		return false;
	if (FAILED(device->GetDeviceRemovedReason()))
		return false;
	if (context->generation == 0 || context->generation != ContextOwner().ActiveGeneration())
		return false;

	auto sigs = ActiveGpuSignals();
	ParkedContextEntry entry{};
	entry.device = device;
	entry.key = context->reuseKey;
	entry.key.bridgeGeneration = context->generation;
	entry.signals = std::move(sigs);
	entry.parkedAtMs = GetTickCount64();
	entry.context = std::move(context);

	std::optional<ParkedContextEntry> prev;
	{
		std::lock_guard lock(gParkedContextMutex);
		prev = std::exchange(gParkedContext, std::move(entry));
	}
	if (prev.has_value())
	{
		Log::Info("context_reuse \"state\":\"dropped\",\"reason\":\"replaced\"");
		DeferredDestroy::Add(std::move(prev->context), /*heavy=*/true, std::move(prev->signals));
	}
	return true;
}

bool FrameGenerator::HasParkedContext() noexcept
{
	std::lock_guard lock(gParkedContextMutex);
	return gParkedContext.has_value();
}

void FrameGenerator::DropParkedContext(const char* reason) noexcept
{
	std::optional<ParkedContextEntry> prev;
	{
		std::lock_guard lock(gParkedContextMutex);
		prev = std::exchange(gParkedContext, std::nullopt);
	}
	if (!prev.has_value())
		return;
	Log::Info("context_reuse \"state\":\"dropped\",\"reason\":\"{}\"", reason ? reason : "unknown");
	DeferredDestroy::Add(std::move(prev->context), /*heavy=*/true, std::move(prev->signals));
}

void FrameGenerator::SweepParkedContext(uint64_t nowMs) noexcept
{
	std::optional<ParkedContextEntry> dropped;
	const char* reason = nullptr;
	ComPtr<ID3D12Device> devToCheck;
	uint64_t parkedAt = 0;
	{
		std::lock_guard lock(gParkedContextMutex);
		if (!gParkedContext.has_value())
			return;
		const bool shuttingDown = Log::IsProcessShuttingDown();
		parkedAt = gParkedContext->parkedAtMs;
		if (ShouldDropParked(nowMs, parkedAt, /*vramGuardActive=*/false, /*deviceRemoved=*/false, shuttingDown))
		{
			reason = shuttingDown ? "shutdown" : "expired";
			dropped = std::exchange(gParkedContext, std::nullopt);
		}
		else
		{
			devToCheck = gParkedContext->device;
		}
	}
	if (dropped.has_value())
	{
		Log::Info("context_reuse \"state\":\"dropped\",\"reason\":\"{}\"", reason);
		DeferredDestroy::Add(std::move(dropped->context), /*heavy=*/true, std::move(dropped->signals));
		return;
	}
	if (devToCheck && FAILED(devToCheck->GetDeviceRemovedReason()))
		DropParkedContext("device_removed");
}

void FrameGenerator::RecordOverlayUnwrapped(const char* wrapper) noexcept
{
	OverlayUnwrapStats::Record(wrapper);
}

void FrameGenerator::LogOverlayExit() noexcept
{
	static std::atomic<bool> sLogged{ false };
	if (sLogged.exchange(true, std::memory_order_acq_rel))
		return;
	Log::Info("overlay_exit \"unwrapped_lists\":{},\"wrapper\":\"{}\"",
		OverlayUnwrapStats::TotalCount(), OverlayUnwrapStats::LastWrapper());
}

void FrameGenerator::Context::ClearMfgDirectPair()
{
	if (mfgDirectOut0)
		DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(mfgDirectOut0)));
	std::fill(std::begin(mfgDirectArray), std::end(mfgDirectArray), nullptr);
	mfgDirectPair = false;
	mfgPublishedCount = 0;
	mfgNextIndex = 0;
}

FrameGenerator::Context::~Context()
{
	for (auto& out : outputs)
		D3D12VulkanWmma::ForgetResource(out.Get());
	for (auto& f : frames)
	{
		D3D12VulkanWmma::ForgetResource(f.backbuffer.Get());
		D3D12VulkanWmma::ForgetResource(f.hudless.Get());
		D3D12VulkanWmma::ForgetResource(f.depth.Get());
		D3D12VulkanWmma::ForgetResource(f.spareDepth.Get());
		D3D12VulkanWmma::ForgetResource(f.mvecs.Get());
		D3D12VulkanWmma::ForgetResource(f.spareMotion.Get());
	}
	ContextOwner().ResetIfOwner(generation, retiredForReplacement, []() noexcept {
		IntelDirectBridge::DrainAndClearPending();
		D3D12VulkanWmma::ResetContext();
		xefg_cuda::InvalidateCache();
	});

	if (handle)
	{
		StallWatchdog::OnContextInactive();
		xefg_wmma::OnContextDestroyed(handle);
		if (auto result = XeFG::Destroy(handle); result != XEFGD_RESULT_SUCCESS)
			Log::Warn("XeFG Destroy error: {}", result);
	}
	// cudaheld.1: prune now-unreferenced provider PSOs so repeated FG restarts never exhaust gHeld (256-slot cap).
	xefg_cuda::ContextRetired();
}

static void XeFGLogCallback(const char* message, xefgd_logging_level_t level, void*)
{
	switch (level)
	{
	case XEFGD_LOGGING_LEVEL_ERROR:
		Log::Error("XeFG: {}", message);
		break;
	case XEFGD_LOGGING_LEVEL_WARNING:
		Log::Warn("XeFG: {}", message);
		break;
	default:
		Log::Info("XeFG: {}", message);
		break;
	}
}

static std::atomic<uint32_t> gTextureSeq{ 0 };

static ComPtr<ID3D12Resource> CreateTexture(ID3D12Device* device, D3D12_RESOURCE_DESC desc,
	D3D12_RESOURCE_STATES state, const wchar_t* name, const char* purpose, bool wantShared = false)
{
	ComPtr<ID3D12Resource> texture;
	D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_DEFAULT };

	// The desc comes from the game's resource, whose Alignment belongs to how the game placed it (a placed or reserved
	// resource in its own heap). A committed copy must let the runtime pick: a carried-over value is rejected with
	// E_INVALIDARG (Monster Hunter Wilds' motion vectors, 1706x960 R16G16_FLOAT, every frame, so FG never ran;
	// Streamline logs the same "unsupported alignment ... overridden to 0" for its own clones).
	const UINT64 gameAlignment = desc.Alignment;
	desc.Alignment = 0;

	const bool tryShared = wantShared && D3D12VulkanWmma::CanShareTexture(desc);
	bool usedShared = false;
	HRESULT hr = E_FAIL;
	if (tryShared)
	{
		D3D12_RESOURCE_DESC sharedDesc = desc;
		sharedDesc.Alignment = 0;
		hr = device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_SHARED, &sharedDesc, state, nullptr,
			IID_PPV_ARGS(&texture));
		usedShared = SUCCEEDED(hr);
	}
	if (FAILED(hr))
		hr = device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr,
			IID_PPV_ARGS(&texture));
	if (FAILED(hr))
	{
		// The desc is built from the game's resource, so it has to be in the message to identify the culprit
		Log::Error("CreateCommittedResource error: {:X} for {}, {}x{}x{}, mips {}, format {}, flags {:X}, layout {}, samples {}/{}, dimension {}, game alignment {}",
			(uint32_t)hr, purpose, desc.Width, desc.Height, desc.DepthOrArraySize, desc.MipLevels,
			(uint32_t)desc.Format, (uint32_t)desc.Flags, (uint32_t)desc.Layout, desc.SampleDesc.Count,
			desc.SampleDesc.Quality, (uint32_t)desc.Dimension, gameAlignment);
		return nullptr;
	}

	// DRED lists the allocations that covered a faulting VA by name, so every texture gets its purpose and a
	// creation number (logged with each "Creating XeFG context") to tell which copy, from which context, was freed.
	const uint32_t seq = gTextureSeq.fetch_add(1, std::memory_order_relaxed) + 1;
	const std::wstring fullName = std::format(L"{} [{}] #{}", name,
		std::wstring(purpose, purpose + std::strlen(purpose)), seq);
	texture->SetName(fullName.c_str());
	const D3D12_RESOURCE_DESC actualDesc = texture->GetDesc();
	const D3D12_RESOURCE_ALLOCATION_INFO allocInfo = device->GetResourceAllocationInfo(0, 1, &actualDesc);
	const uint64_t gpuVa = static_cast<uint64_t>(texture->GetGPUVirtualAddress());
	Log::Info("tex_alloc #{} [{}] ptr=0x{:X} va=0x{:X} size={} {}x{} fmt={} shared={}",
		seq, purpose, reinterpret_cast<uintptr_t>(texture.Get()), gpuVa,
		static_cast<uint64_t>(allocInfo.SizeInBytes), actualDesc.Width, actualDesc.Height,
		static_cast<uint32_t>(actualDesc.Format), usedShared ? "true" : "false");
	return texture;
}

// The format of a color's or motion vectors' copy, which XeFG and the mod's own passes read through a view of its format (FakeMichau's dlssg-to-xefg):
// - a view of a typeless one isn't valid, and Windows removes the device for that (887A0001);
// - an sRGB one would give XeFG linear values, which it writes to its UNORM outputs as they are: darker generated frames.
static DXGI_FORMAT StoredFormat(DXGI_FORMAT format) noexcept
{
	switch (format)
	{
	case DXGI_FORMAT_B8G8R8X8_TYPELESS:
	case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
		return DXGI_FORMAT_B8G8R8X8_UNORM;
	default:
		return TypedFormat(format);
	}
}

// Depth copies become plain color textures where the format allows, anything can read those through SRVs
static void MakeReadableDepth(D3D12_RESOURCE_DESC& desc)
{
	switch (desc.Format)
	{
	case DXGI_FORMAT_R32_TYPELESS:
	case DXGI_FORMAT_D32_FLOAT:
	case DXGI_FORMAT_R16_TYPELESS:
	case DXGI_FORMAT_D16_UNORM:
		desc.Format = TypedFormat(desc.Format);
		desc.Flags &= ~D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
		break;
	// Streamline's copy of the game's depth (kBufferTypeDepth, as in Cyberpunk 2077): the floats' bits, which XeFG would read through a view of
	// integers (FakeMichau's dlssg-to-xefg)
	case DXGI_FORMAT_R32_UINT:
		desc.Format = DXGI_FORMAT_R32_FLOAT;
		desc.Flags &= ~D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
		break;
	case DXGI_FORMAT_R32_FLOAT:
	case DXGI_FORMAT_R16_FLOAT:
		// Alan Wake 2 (Northlight) and other engines submitting R16_FLOAT / R32_FLOAT depth:
		// strip ALLOW_DEPTH_STENCIL so the copy is SRV-readable and shareable with Vulkan WMMA.
		desc.Flags &= ~D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
		break;
	default:
		break;
	}
}

static bool IsDepth32StencilFormat(DXGI_FORMAT fmt) noexcept
{
	return fmt == DXGI_FORMAT_R32G8X24_TYPELESS ||
		fmt == DXGI_FORMAT_D32_FLOAT_S8X24_UINT ||
		fmt == DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
}

// Extracts plane 0 (32-bit float depth) from a D32_FLOAT_S8X24 / R32G8X24 depth-stencil texture into a plain
// D3D12_HEAP_FLAG_SHARED R32_FLOAT Texture2D via a DEFAULT-heap scratch buffer so the D3D12->Vulkan WMMA bridge
// can import depth without hitting D3D12's ban on sharing ALLOW_DEPTH_STENCIL resources.
static bool CaptureDepth32Plane0(ID3D12Device* device, ID3D12GraphicsCommandList* cmdList, ID3D12Resource* source,
	D3D12_RESOURCE_STATES sourceState, ComPtr<ID3D12Resource>& copy, ComPtr<ID3D12Resource>& scratch, const char* purpose)
{
	const D3D12_RESOURCE_DESC rawSrcDesc = source->GetDesc();
	D3D12_RESOURCE_DESC srcDesc = rawSrcDesc;
	srcDesc.Alignment = 0;
	srcDesc.Flags = D3D12_RESOURCE_FLAG_NONE;
	srcDesc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
	srcDesc.MipLevels = 1;
	srcDesc.DepthOrArraySize = 1;

	D3D12_RESOURCE_DESC dstDesc = srcDesc;
	dstDesc.Format = DXGI_FORMAT_R32_FLOAT;

	D3D12_PLACED_SUBRESOURCE_FOOTPRINT srcFootprint{};
	UINT64 srcBytes = 0;
	device->GetCopyableFootprints(&srcDesc, 0, 1, 0, &srcFootprint, nullptr, nullptr, &srcBytes);

	D3D12_PLACED_SUBRESOURCE_FOOTPRINT dstFootprint{};
	UINT64 dstBytes = 0;
	device->GetCopyableFootprints(&dstDesc, 0, 1, 0, &dstFootprint, nullptr, nullptr, &dstBytes);

	const bool validPlane0Fmt =
		srcFootprint.Footprint.Format == DXGI_FORMAT_R32_TYPELESS ||
		srcFootprint.Footprint.Format == DXGI_FORMAT_R32_FLOAT ||
		srcFootprint.Footprint.Format == DXGI_FORMAT_D32_FLOAT;
	const bool sameDims =
		srcFootprint.Footprint.Width == dstFootprint.Footprint.Width &&
		srcFootprint.Footprint.Height == dstFootprint.Footprint.Height &&
		srcFootprint.Footprint.Depth == dstFootprint.Footprint.Depth &&
		dstFootprint.Footprint.Width > 0u && dstFootprint.Footprint.Height > 0u;
	const UINT commonPitch = std::max(srcFootprint.Footprint.RowPitch, dstFootprint.Footprint.RowPitch);
	const UINT64 rowBytes = static_cast<UINT64>(dstFootprint.Footprint.Width) * 4u;

	if (srcBytes == 0 || srcBytes == UINT64_MAX || dstBytes == 0 || dstBytes == UINT64_MAX ||
		!validPlane0Fmt || !sameDims || commonPitch < rowBytes ||
		(commonPitch % D3D12_TEXTURE_DATA_PITCH_ALIGNMENT) != 0)
	{
		static std::atomic<bool> logged{ false };
		if (!logged.exchange(true, std::memory_order_relaxed))
			Log::Warn("CaptureDepth32Plane0 skipped (srcFmt={}, srcFpFmt={}, srcPitch={}, dstPitch={}, srcBytes={}, dstBytes={}, {}x{})",
				static_cast<uint32_t>(rawSrcDesc.Format), static_cast<uint32_t>(srcFootprint.Footprint.Format),
				srcFootprint.Footprint.RowPitch, dstFootprint.Footprint.RowPitch, srcBytes, dstBytes,
				static_cast<uint64_t>(rawSrcDesc.Width), rawSrcDesc.Height);
		return false;
	}

	// AMD RDNA drivers can report a wider RowPitch for R32G8X24 plane 0 than for plain R32_FLOAT
	// (e.g., 7168 vs 6912 for 1708x960). D3D12 CopyTextureRegion allows any RowPitch >= minimum
	// that stays aligned to D3D12_TEXTURE_DATA_PITCH_ALIGNMENT (256), so share the larger pitch.
	srcFootprint.Footprint.RowPitch = commonPitch;
	dstFootprint.Footprint.RowPitch = commonPitch;

	const UINT64 requiredBytes =
		static_cast<UINT64>(commonPitch) * (dstFootprint.Footprint.Height - 1u) + rowBytes;
	const UINT64 bufBytes = std::max(std::max(srcBytes, dstBytes), requiredBytes);
	if (scratch && scratch->GetDesc().Width < bufBytes)
	{
		DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(scratch)));
	}
	if (!scratch)
	{
		D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_DEFAULT };
		D3D12_RESOURCE_DESC bufDesc{};
		bufDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
		bufDesc.Width = bufBytes;
		bufDesc.Height = 1;
		bufDesc.DepthOrArraySize = 1;
		bufDesc.MipLevels = 1;
		bufDesc.Format = DXGI_FORMAT_UNKNOWN;
		bufDesc.SampleDesc.Count = 1;
		bufDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
		if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &bufDesc,
				D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&scratch))) || !scratch)
			return false;
		scratch->SetName(L"dlssg-to-xefg depth plane0 scratch");
	}

	if (copy)
	{
		const auto copyDesc = copy->GetDesc();
		if (copyDesc.Dimension != dstDesc.Dimension || copyDesc.Width != dstDesc.Width || copyDesc.Height != dstDesc.Height ||
			copyDesc.DepthOrArraySize != dstDesc.DepthOrArraySize || copyDesc.MipLevels != dstDesc.MipLevels ||
			copyDesc.Format != dstDesc.Format || copyDesc.SampleDesc.Count != dstDesc.SampleDesc.Count ||
			copyDesc.Layout != dstDesc.Layout || copyDesc.Flags != dstDesc.Flags)
		{
			D3D12VulkanWmma::ForgetResource(copy.Get());
			DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(copy)));
		}
	}
	if (!copy)
		copy = CreateTexture(device, dstDesc, XeFGInputState, L"dlssg-to-xefg depth plane0 copy", purpose, true);
	if (!copy)
		return false;

	D3D12_RESOURCE_BARRIER pre[2]{};
	UINT preCount = 0;
	if (sourceState != D3D12_RESOURCE_STATE_COPY_SOURCE)
	{
		pre[preCount].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
		pre[preCount].Transition = { source, 0, sourceState, D3D12_RESOURCE_STATE_COPY_SOURCE };
		++preCount;
	}
	if (XeFGInputState != D3D12_RESOURCE_STATE_COPY_DEST)
	{
		pre[preCount].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
		pre[preCount].Transition = { copy.Get(), 0, XeFGInputState, D3D12_RESOURCE_STATE_COPY_DEST };
		++preCount;
	}
	if (preCount)
		cmdList->ResourceBarrier(preCount, pre);

	D3D12_TEXTURE_COPY_LOCATION srcLoc{};
	srcLoc.pResource = source;
	srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
	srcLoc.SubresourceIndex = 0;

	D3D12_TEXTURE_COPY_LOCATION bufSrcLoc{};
	bufSrcLoc.pResource = scratch.Get();
	bufSrcLoc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
	bufSrcLoc.PlacedFootprint = srcFootprint;
	cmdList->CopyTextureRegion(&bufSrcLoc, 0, 0, 0, &srcLoc, nullptr);

	D3D12_RESOURCE_BARRIER mid{};
	mid.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
	mid.Transition = { scratch.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
		D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE };
	cmdList->ResourceBarrier(1, &mid);

	D3D12_TEXTURE_COPY_LOCATION dstLoc{};
	dstLoc.pResource = copy.Get();
	dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
	dstLoc.SubresourceIndex = 0;

	D3D12_TEXTURE_COPY_LOCATION bufDstLoc{};
	bufDstLoc.pResource = scratch.Get();
	bufDstLoc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
	bufDstLoc.PlacedFootprint = dstFootprint;
	cmdList->CopyTextureRegion(&dstLoc, 0, 0, 0, &bufDstLoc, nullptr);

	D3D12_RESOURCE_BARRIER post[3]{};
	UINT postCount = 0;
	for (UINT i = 0; i < preCount; ++i)
	{
		post[postCount] = pre[i];
		std::swap(post[postCount].Transition.StateBefore, post[postCount].Transition.StateAfter);
		++postCount;
	}
	post[postCount].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
	post[postCount].Transition = { scratch.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
		D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON };
	++postCount;
	cmdList->ResourceBarrier(postCount, post);
	return true;
}

struct PendingCaptureCopy
{
	ID3D12Resource* destination{};
	ID3D12Resource* source{};
	D3D12_RESOURCE_STATES sourceState{};
	bool copyMip0Only{ false };
	D3D12_RESOURCE_STATES destinationState{ XeFGInputState };
};

// Prepares copy texture for source (recreated on desc change) and queues a batched CopyResource instead of
// issuing per-texture ResourceBarrier flushes (cuts 8 barriers down to 2 per real frame across CUDA/XMX/DP4a).
static bool SameTextureDesc(const D3D12_RESOURCE_DESC& a, const D3D12_RESOURCE_DESC& b) noexcept
{
	return a.Dimension == b.Dimension && a.Width == b.Width && a.Height == b.Height &&
		a.DepthOrArraySize == b.DepthOrArraySize && a.MipLevels == b.MipLevels &&
		a.Format == b.Format && a.SampleDesc.Count == b.SampleDesc.Count &&
		a.SampleDesc.Quality == b.SampleDesc.Quality && a.Layout == b.Layout &&
		a.Flags == b.Flags;
}

static bool PrepareCapture(ID3D12Device* device, ID3D12GraphicsCommandList* cmdList, ID3D12Resource* source,
	D3D12_RESOURCE_STATES sourceState, ComPtr<ID3D12Resource>& copy, const char* purpose,
	PendingCaptureCopy* pending, UINT& pendingCount, bool wantShared = false,
	bool isDepth = false, ComPtr<ID3D12Resource>* depthScratch = nullptr,
	ComPtr<ID3D12Resource>* spare = nullptr, bool allowUav = false)
{
	if (!source)
	{
		copy.Reset();
		return false;
	}

	auto desc = source->GetDesc();

	// On Unreal Engine 5 / REDengine 4 DX12 games, depth is typically D32_FLOAT_S8X24 / R32G8X24_TYPELESS.
	// Extract plane 0 into a shared R32_FLOAT texture only when the D3D12->Vulkan hardware WMMA bridge is active.
	if (wantShared && isDepth && depthScratch &&
		desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.SampleDesc.Count == 1 &&
		IsDepth32StencilFormat(desc.Format))
	{
		if (CaptureDepth32Plane0(device, cmdList, source, sourceState, copy, *depthScratch, purpose))
			return true;
	}

	// The copy only ever rests in XeFGInputState and gets read through an SRV, so none of the source's flags are
	// needed. Inheriting them can make CreateCommittedResource reject the desc: ALLOW_CROSS_ADAPTER needs a cross
	// adapter heap, ALLOW_SIMULTANEOUS_ACCESS can't be combined with a depth resource, and ALLOW_UNORDERED_ACCESS
	// can't be used with MSAA. A non committed layout (row major, 64KB swizzle) can be rejected the same way.
	// Mip-chain guard (MSFS 2024 submits R32_FLOAT depth with 11 mips): for single-plane 2D textures with
	// MipLevels > 1, allocate a 1-mip internal copy and use CopyTextureRegion + TransitionMip0 on subresource 0
	// so game mip 1..N states remain untouched and VRAM/copy bandwidth are saved.
	const bool isMultiPlaneDepth = IsDepth32StencilFormat(desc.Format) ||
		desc.Format == DXGI_FORMAT_R24G8_TYPELESS || desc.Format == DXGI_FORMAT_D24_UNORM_S8_UINT;
	const bool copyMip0Only = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D &&
		desc.MipLevels > 1 && desc.SampleDesc.Count == 1 && desc.DepthOrArraySize == 1 && !isMultiPlaneDepth;
	if (copyMip0Only)
		desc.MipLevels = 1;

	desc.Flags &= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
	if (allowUav && !isDepth && desc.SampleDesc.Count == 1)
		desc.Flags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
	desc.Alignment = 0;
	desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;

	if (isDepth)
		MakeReadableDepth(desc);
	else
		desc.Format = StoredFormat(desc.Format);

	if (copy)
	{
		const auto copyDesc = copy->GetDesc();
		if (!SameTextureDesc(copyDesc, desc))
		{
			// provkey.1: Dying Light 2 & The Beast alternate depth/motion formats every frame; keep one spare copy
			// per slot so alternating formats swap in place with zero VRAM reallocation or context recreation.
			if (spare && *spare && SameTextureDesc((*spare)->GetDesc(), desc))
			{
				copy.Swap(*spare);
			}
			else if (spare)
			{
				if (*spare)
				{
					D3D12VulkanWmma::ForgetResource((*spare).Get());
					DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(*spare)));
				}
				*spare = std::move(copy);
			}
			else
			{
				D3D12VulkanWmma::ForgetResource(copy.Get());
				DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(copy)));
			}
		}
	}

	if (!copy)
		copy = CreateTexture(device, desc, XeFGInputState, L"dlssg-to-xefg input copy", purpose, wantShared);

	if (!copy)
		return false;

	pending[pendingCount++] = { copy.Get(), source, sourceState, copyMip0Only };
	return true;
}

static void FlushCaptureCopies(ID3D12GraphicsCommandList* cmdList, const PendingCaptureCopy* pending, UINT count)
{
	if (!count)
		return;

	D3D12_RESOURCE_BARRIER before[10]{};
	UINT beforeCount = 0;
	for (UINT i = 0; i < count; ++i)
	{
		const UINT subresource = pending[i].copyMip0Only ? 0u : D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
		if (pending[i].destinationState != D3D12_RESOURCE_STATE_COPY_DEST)
		{
			before[beforeCount].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
			before[beforeCount].Transition = { pending[i].destination, subresource,
				pending[i].destinationState, D3D12_RESOURCE_STATE_COPY_DEST };
			++beforeCount;
		}
		if (pending[i].sourceState != D3D12_RESOURCE_STATE_COPY_SOURCE)
		{
			// Deduplicate if the game aliases two inputs to the same resource
			bool seen = false;
			for (UINT j = 0; j < i; ++j)
			{
				if (pending[j].source == pending[i].source) { seen = true; break; }
			}
			if (!seen)
			{
				before[beforeCount].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
				before[beforeCount].Transition = { pending[i].source, subresource,
					pending[i].sourceState, D3D12_RESOURCE_STATE_COPY_SOURCE };
				++beforeCount;
			}
		}
	}
	if (beforeCount)
		cmdList->ResourceBarrier(beforeCount, before);

	for (UINT i = 0; i < count; ++i)
	{
		if (pending[i].copyMip0Only)
		{
			D3D12_TEXTURE_COPY_LOCATION dstLoc{};
			dstLoc.pResource = pending[i].destination;
			dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
			dstLoc.SubresourceIndex = 0;
			D3D12_TEXTURE_COPY_LOCATION srcLoc{};
			srcLoc.pResource = pending[i].source;
			srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
			srcLoc.SubresourceIndex = 0;
			cmdList->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nullptr);
		}
		else
		{
			cmdList->CopyResource(pending[i].destination, pending[i].source);
		}
	}

	if (beforeCount)
	{
		for (UINT i = 0; i < beforeCount; ++i)
			std::swap(before[i].Transition.StateBefore, before[i].Transition.StateAfter);
		cmdList->ResourceBarrier(beforeCount, before);
	}
}

struct SubrectKeys
{
	const char* baseX;
	const char* baseY;
	const char* width;
	const char* height;
};

constexpr SubrectKeys kBackbufferSubrect{
	"DLSSG.BackbufferSubrectBaseX", "DLSSG.BackbufferSubrectBaseY",
	"DLSSG.BackbufferSubrectWidth", "DLSSG.BackbufferSubrectHeight"
};
constexpr SubrectKeys kDepthSubrect{
	"DLSSG.DepthSubrectBaseX", "DLSSG.DepthSubrectBaseY",
	"DLSSG.DepthSubrectWidth", "DLSSG.DepthSubrectHeight"
};
constexpr SubrectKeys kMVecsSubrect{
	"DLSSG.MVecsSubrectBaseX", "DLSSG.MVecsSubrectBaseY",
	"DLSSG.MVecsSubrectWidth", "DLSSG.MVecsSubrectHeight"
};
constexpr SubrectKeys kHudlessSubrect{
	"DLSSG.HUDLessSubrectBaseX", "DLSSG.HUDLessSubrectBaseY",
	"DLSSG.HUDLessSubrectWidth", "DLSSG.HUDLessSubrectHeight"
};

static xefgd_resource_t Subrect(const NGXParameter& params, const SubrectKeys& keys, ID3D12Resource* resource)
{
	xefgd_resource_t subrect{};
	const auto desc = resource->GetDesc();
	const uint32_t resW = static_cast<uint32_t>(desc.Width);
	const uint32_t resH = desc.Height;
	subrect.base = { params.GetOr<uint32_t>(keys.baseX, 0), params.GetOr<uint32_t>(keys.baseY, 0) };
	subrect.size = { params.GetOr<uint32_t>(keys.width, 0), params.GetOr<uint32_t>(keys.height, 0) };

	if (subrect.size.x == 0 || subrect.size.y == 0 || subrect.base.x >= resW || subrect.base.y >= resH)
	{
		subrect.base = {};
		subrect.size = { resW, resH };
	}
	else
	{
		subrect.size.x = std::min(subrect.size.x, resW - subrect.base.x);
		subrect.size.y = std::min(subrect.size.y, resH - subrect.base.y);
	}

	return subrect;
}

static bool IsFiniteVec3(const XMFLOAT3& v) noexcept
{
	return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

static XMFLOAT3 GetVector(const NGXParameter& params, const char* keyX, const char* keyY, const char* keyZ)
{
	const XMFLOAT3 v{ params.GetOr(keyX, 0.0f), params.GetOr(keyY, 0.0f), params.GetOr(keyZ, 0.0f) };
	return IsFiniteVec3(v) ? v : XMFLOAT3{ 0.0f, 0.0f, 0.0f };
}

// XeFG's scene change detection uses the forward axis
static void GetViewMatrix(const NGXParameter& params, float* out)
{
	const XMFLOAT3 pos = GetVector(params, "DLSSG.CameraPosX", "DLSSG.CameraPosY", "DLSSG.CameraPosZ");
	const XMFLOAT3 right = GetVector(params, "DLSSG.CameraRightX", "DLSSG.CameraRightY", "DLSSG.CameraRightZ");
	const XMFLOAT3 up = GetVector(params, "DLSSG.CameraUpX", "DLSSG.CameraUpY", "DLSSG.CameraUpZ");
	const XMFLOAT3 forward = GetVector(params, "DLSSG.CameraFwdX", "DLSSG.CameraFwdY", "DLSSG.CameraFwdZ");

	// All zero (or sanitized non-finite) disables XeFG's scene change detection
	if (forward.x == 0.0f && forward.y == 0.0f && forward.z == 0.0f)
		return;

	XMVECTOR p = XMLoadFloat3(&pos);
	XMMATRIX view = { XMVectorSet(right.x, up.x, forward.x, 0.0f), XMVectorSet(right.y, up.y, forward.y, 0.0f),
					  XMVectorSet(right.z, up.z, forward.z, 0.0f),
					  XMVectorSet(-XMVectorGetX(XMVector3Dot(p, XMLoadFloat3(&right))),
								  -XMVectorGetX(XMVector3Dot(p, XMLoadFloat3(&up))),
								  -XMVectorGetX(XMVector3Dot(p, XMLoadFloat3(&forward))), 1.0f) };

	memcpy(out, view.r, sizeof(view));
}

// Near/far/fov from a perspective view to clip matrix, dlssg-to-fsr3's approach. Near and far come out in depth
// buffer order
static bool CameraFromViewToClip(const NGXParameter& params, float& cameraNear, float& cameraFar, float& fov)
{
	float(*viewToClip)[4] = nullptr;
	params.Get("DLSSG.CameraViewToClip", reinterpret_cast<void**>(&viewToClip));

	if (params.GetOr<uint32_t>("DLSSG.OrthoProjection", 0) || !viewToClip)
		return false;

	// Some games (RTX Remix ones) pass zero or identity
	float m[4][4] = {};
	if (memcmp(viewToClip, m, sizeof(m)) == 0)
		return false;

	m[0][0] = m[1][1] = m[2][2] = m[3][3] = 1.0f;
	if (memcmp(viewToClip, m, sizeof(m)) == 0)
		return false;

	const double b = viewToClip[1][1];
	const double c = viewToClip[2][2];
	const double d = viewToClip[3][2];
	const double e = viewToClip[2][3];

	if (e < 0.0)
	{
		cameraNear = (float)(c == 0.0 ? 0.0 : d / c);
		cameraFar = (float)(d / (c + 1.0));
	}
	else
	{
		cameraNear = (float)(c == 0.0 ? 0.0 : -d / c);
		cameraFar = (float)(-d / (c - 1.0));
	}

	fov = (float)(2.0 * std::atan(1.0 / b));

	return std::isfinite(cameraNear) && std::isfinite(cameraFar) && std::isfinite(fov) && cameraNear >= 0.0f && cameraFar >= 0.0f && fov > 0.0f;
}

// Unreal's executables live in Binaries\<platform> and end with -Shipping
static bool IsUnrealEngine()
{
	static const bool isUnreal = []
		{
			wchar_t path[MAX_PATH]{};
			GetModuleFileNameW(nullptr, path, MAX_PATH);
			_wcslwr_s(path);

			std::wstring_view exe = path;
			return exe.find(L"\\binaries\\win64\\") != exe.npos || exe.find(L"\\binaries\\wingdk\\") != exe.npos ||
				exe.ends_with(L"-shipping.exe");
		}();

	return isUnreal;
}

// Resolves effective depth polarity through a multi-frame hysteresis latch so XEFGD_INIT_FLAG_INVERTED_DEPTH and
// the projection matrix always agree, transient menu/loading zero matrices never cause context rebuild thrashing,
// and manual user depthInvertedOverride (allowDepthInference == false) is always respected.
static bool ResolveEffectiveDepthInverted(const NGXParameter& params, bool reportedInverted, bool allowDepthInference,
	VulkanPolicy::DepthPolarityLatch& latch)
{
	bool hasInferred = false;
	bool inferredInverted = reportedInverted;

	if (allowDepthInference)
	{
		float cameraNear = 0.0f;
		float cameraFar = 0.0f;
		float fov = 0.0f;
		if (!IsUnrealEngine() && CameraFromViewToClip(params, cameraNear, cameraFar, fov))
		{
			hasInferred = true;
			inferredInverted = (cameraNear == 0.0f && cameraFar > 0.0f) ||
				(cameraFar > 0.0f && cameraNear > cameraFar);
		}
		else
		{
			cameraNear = params.GetOr("DLSSG.CameraNear", 0.0f);
			cameraFar = params.GetOr("DLSSG.CameraFar", 0.0f);
			if (cameraNear > 0.0f && cameraFar > 0.0f && cameraNear > cameraFar)
			{
				hasInferred = true;
				inferredInverted = true;
			}
		}
	}

	bool newlyLatched = false;
	const bool resolved = latch.Resolve(reportedInverted, allowDepthInference, hasInferred, inferredInverted, &newlyLatched);
	if (newlyLatched && resolved != reportedInverted)
	{
		static bool loggedDepthMismatch = false;
		if (!loggedDepthMismatch)
		{
			loggedDepthMismatch = true;
			Log::Warn("CameraViewToClip depth polarity ({}) differs from DLSSG.DepthInverted ({}) for {} frames; latching projection polarity",
				resolved ? "inverted" : "standard", reportedInverted ? "inverted" : "standard",
				VulkanPolicy::DepthPolarityLatch::kConfirmFrames);
		}
	}
	return resolved;
}

// Shared camera near/far/fov resolver used by GetProjectionMatrix and MV edge pre-pass (v17r77).
static void ResolveCameraNearFar(const NGXParameter& params, bool depthInverted, bool allowDepthInference,
	float& cameraNear, float& cameraFar, float& fov)
{
	cameraNear = 0.0f;
	cameraFar = 0.0f;
	fov = 0.0f;

	// Unreal doesn't pass a correct CameraViewToClip, its separate camera values are fine
	if (!IsUnrealEngine() && CameraFromViewToClip(params, cameraNear, cameraFar, fov))
	{
		// Matrix values are already in depth-buffer order; depthInverted was already resolved consistently for initFlags.
		if (depthInverted)
			std::swap(cameraNear, cameraFar);
	}
	else
	{
		cameraNear = params.GetOr("DLSSG.CameraNear", 0.0f);
		cameraFar = params.GetOr("DLSSG.CameraFar", 0.0f);
		fov = params.GetOr("DLSSG.CameraFOV", 0.0f);

		// Some games pass degrees, some radians
		if (fov > 10.0f)
			fov *= std::numbers::pi_v<float> / 180.0f;

		if (cameraFar > 0.0f)
			VulkanPolicy::NormalizeCameraPlanes(cameraNear, cameraFar, depthInverted, allowDepthInference);
	}
}

// Left handed perspective matrix (row vectors) matching the depth buffer: inverted depth swaps near and far,
// cameraFar == 0 means an infinite far plane
static void GetProjectionMatrix(const NGXParameter& params, bool depthInverted, bool allowDepthInference, float aspectRatio, float* out)
{
	float cameraNear = 0.0f;
	float cameraFar = 0.0f;
	float fov = 0.0f;
	ResolveCameraNearFar(params, depthInverted, allowDepthInference, cameraNear, cameraFar, fov);

	if (float paramAspectRatio = params.GetOr("DLSSG.CameraAspectRatio", 0.0f); paramAspectRatio > 0.0f)
		aspectRatio = paramAspectRatio;

	if (cameraNear <= 0.0f || cameraFar < 0.0f || fov <= 0.0f || aspectRatio <= 0.0f)
		return;

	const bool infinite = cameraFar == 0.0f;
	const float h = 1.0f / std::tan(fov * 0.5f);
	const float w = h / aspectRatio;

	// z_ndc = (a * z + b) / z
	float a;
	float b;

	if (infinite)
	{
		a = depthInverted ? 0.0f : 1.0f;
		b = depthInverted ? cameraNear : -cameraNear;
	}
	else
	{
		if (XMScalarNearEqual(cameraNear, cameraFar, 0.00001f))
			cameraFar++;

		const float range = cameraFar - cameraNear;
		a = depthInverted ? -cameraNear / range : cameraFar / range;
		b = depthInverted ? cameraNear * cameraFar / range : -cameraNear * cameraFar / range;
	}

	const float projection[16] = { w, 0, 0, 0, 0, h, 0, 0, 0, 0, a, 1, 0, 0, b, 0 };
	memcpy(out, projection, sizeof(projection));
}

// The ported XMX MFG model is XeFG's XMX network. Without the program set XeFG keeps its default DP4a model.
static bool PortAvailable()
{
	static const bool available = []
		{
			const bool installed = InstallMfgKernelsTimed();
			Log::Info("Ported XMX MFG model available: {}", installed);
			return installed;
		}();

	return available;
}

// XeFG's own XMX check plus real physical adapter verification (bypassing DXGI spoofing):
// XMX (native) is strictly restricted to real Intel GPUs (vendor 0x8086) whose driver supports XMX.
static int32_t NativeModel(ID3D12Device* device)
{
	static const int32_t model = [device]
		{
			const auto probe = device ? adapter_identity::Probe(device->GetAdapterLuid()) : adapter_identity::ProbeResult{};
			if (device)
			{
				const LUID hagsLuid = device->GetAdapterLuid();
				if (adapter_identity::MarkHagsLoggedForLuid(hagsLuid))
				{
					const auto hags = adapter_identity::ProbeHags(hagsLuid);
					Log::Info("hags {}", adapter_identity::FormatHagsJson(hags));
				}
			}
			if (probe.vendorId != 0)
				Plugin::gpuVendorId.store(probe.vendorId, std::memory_order_relaxed);
			const bool isRealIntel = (probe.vendorId == 0x8086);
			const int32_t picked = [&]
				{
					const auto ids = ResolveRealVendorIds(device);
					RealVendor::Scope realVendor(device, RealVendorPolicy::ShouldShowRealVendorToXeFG(0, ids.realVendorId, ids.dxgiVendorId,
						RealVendor::IsDisabledByEnv()), ids.RealIds(), ids.dxgiVendorId);
					return XeFG::AutoModel(device);
				}();
			const bool nativeXmxAllowed = isRealIntel && (picked == XeFGXmxModel);

			Plugin::xmxSupport = nativeXmxAllowed ? Plugin::XmxSupport::Supported : Plugin::XmxSupport::Unsupported;
			if (picked == XeFGXmxModel && !isRealIntel)
			{
				Log::Warn("XeFG reported XMX model {} on non-Intel GPU (vendor 0x{:04X}, {}); restricting XMX (native) to Intel GPUs with XMX",
					picked, probe.vendorId, adapter_identity::WideToAsciiJson(probe.description));
			}
			Log::Info("XeFG model: {} (real vendor 0x{:04X}, native XMX: {})",
				picked, probe.vendorId, nativeXmxAllowed ? "supported" : "unsupported");
			return nativeXmxAllowed ? XeFGXmxModel : MfgKernels::Dp4aModel;
		}();

	return model;
}

// Probes the GPU once, as early as a device is available: XeFG's own XMX network first, then the ported model and its
// CUDA tensor-core and AMD WMMA INT8 routes. The menu uses the flags to grey out paths that would fail, and the first
// context no longer runs these checks. A later different device keeps the first device's answer.
void FrameGenerator::ProbeSupport(ID3D12Device* device)
{
	if (!device)
		return;

	static std::once_flag once;
	std::call_once(once, [device]
		{
			const auto hwfq = HwFlipQueue::QueryOnce(device, WineCompat::IsWineOrProton());
			Log::Info("WDDM 3.0 Hardware Flip Queue (HwFlipQueueEnabled): {}", HwFlipQueue::StateName(hwfq));
			const int32_t native = NativeModel(device);

			// XeFG's own XMX network works here; the port and its CUDA/WMMA routes are only needed when it doesn't.
			if (native == XeFGXmxModel)
			{
				Plugin::cudaSupport = Plugin::CudaSupport::Unsupported;
				Plugin::wmmaSupport = Plugin::WmmaSupport::Unsupported;
				Log::Info("XeFG native XMX network available, CUDA/WMMA routes not applicable");
				return;
			}

			static std::once_flag routeLogOnce;
			std::call_once(routeLogOnce, [] {
				ExecuteGuard::SetLog(CudaRouteLog);
				xefg_cuda::SetLog(CudaRouteLog);
				xefg_wmma::SetLog(CudaRouteLog);
				xefg_dp4a_perf::SetLogFunction(CudaRouteLog);
				xefg_dp4a_port::SetLog(CudaRouteLog);
				xefg_wave_matrix::SetLog(CudaRouteLog);
				xefg_optical_d3d12::SetLog(CudaRouteLog);
				xefg_wmma::InitPaddedSplatPrograms(MfgKernels::ProgramsDirectory());
			});
			{
				const LUID adapterLuid = device->GetAdapterLuid();
				const auto dp4aProbe = adapter_identity::Probe(adapterLuid);
				xefg_dp4a_perf::InitCrashLatch(adapterLuid, dp4aProbe.deviceId);
			}

			Plugin::cudaSupport = Plugin::CudaSupport::Unsupported;
			Plugin::wmmaSupport = Plugin::WmmaSupport::Unsupported;

			if (ExecuteGuard::CheckForeignMods())
			{
				Log::Info("Hardware matrix routes skipped: yielded to foreign FG mod");
				return;
			}

			ExecuteGuard::Install(XeFG::ExecuteAddress());

			// Publishing the ported model patches libxess_fg.dll process wide. It's installed even when another path
			// is selected, so the menu knows whether CUDA/WMMA are available and switching paths needs no new context.
			const bool mfgModel = InstallMfgKernelsTimed();

			if (!mfgModel)
			{
				Log::Info("Hardware matrix routes skipped: the ported MFG model is not available");
				return;
			}



			wchar_t tensorCores[16]{};
			const DWORD tensorCoresLength = GetEnvironmentVariableW(L"XEFG_TENSOR_CORES", tensorCores, 16);
			const bool tensorOff = tensorCoresLength && tensorCoresLength < 16 && (tensorCores[0] == L'0'
				|| _wcsicmp(tensorCores, L"off") == 0 || _wcsicmp(tensorCores, L"false") == 0);

			{
				const int64_t tCuda0 = QpcNow();
				if (tensorOff)
				{
					Log::Info("Tensor-core route disabled by XEFG_TENSOR_CORES");
				}
				else
				{
					const auto fatbin = LoadCudaFatbin(MfgKernels::ProgramsDirectory() / L"xefg_cuda_layers.fatbin");
					std::string reason;
					if (xefg_cuda::Install(device, XeFG::Module(), fatbin, reason))
					{
						Plugin::cudaSupport = Plugin::CudaSupport::Supported;
						// The route's hooks stay installed, but only a context that selects CUDA turns Dispatch replacement on
						xefg_cuda::SetEnabled(false);
					}
					else
					{
						Log::Info("Tensor-core route inactive: {}", reason);
					}
				}

				xefg_cuda::SetDeltaWarpD3d12Config(
					Plugin::options.rewrittenWarpD3d12.load(std::memory_order_relaxed),
					false,
					MfgKernels::ProgramsDirectory().wstring().c_str(),
					Plugin::options.rewrittenWarpAll.load(std::memory_order_relaxed));
				const bool wantCleanerUiInit = Plugin::CleanerUiMayRun();
				xefg_optical_d3d12::Configure(
					Plugin::options.opticalComposeD3d12.load(std::memory_order_relaxed),
					/*isVulkanRoute=*/false,
					MfgKernels::ProgramsDirectory() / L"delta_fg",
					MfgKernels::ProgramsDirectory(),
					Plugin::options.columnSplatD3d12.load(std::memory_order_relaxed),
					Plugin::options.sharpMotion.load(std::memory_order_relaxed),
					wantCleanerUiInit,
					Plugin::options.cleanerUiLayer.load(std::memory_order_relaxed),
					Plugin::options.composeWave32.load(std::memory_order_relaxed));
				xefg_dp4a_port::ConfigureFastNetworks(Plugin::options.fastNetworksD3d12.load(std::memory_order_relaxed),
					MfgKernels::ProgramsDirectory() / L"delta_fg");
				// Enable lightweight DX12 compute PSO blob cache + disk persistence on AMD/Intel/non-CUDA too
				if (Plugin::cudaSupport != Plugin::CudaSupport::Supported)
				{
					if (xefg_cuda::InstallBlobCacheOnly(device, XeFG::Module()))
						Log::Info("D3D12 compute PSO blob cache active (disk-backed)");
				}
				xefg_optical_d3d12::InitForDevice(device);
				const int64_t tCuda1 = QpcNow();
				if (tCuda1 > tCuda0)
					gInitCudaInstallTicks.fetch_add(tCuda1 - tCuda0, std::memory_order_relaxed);
			}

			std::string wmmaReason;
			std::string vkWmmaFailureReason;
			xefg_wmma::SetRetireResourceCallback([](ID3D12Resource* rawRes) noexcept {
				if (!rawRes)
					return;
				ComPtr<ID3D12Resource> owned = rawRes;
				std::vector<std::shared_ptr<DeferredDestroy::FenceSignal>> signals;
				{
					std::lock_guard lock(gActiveFrameGenMutex);
					if (gActiveFrameGen)
						signals = gActiveFrameGen->ActiveGpuSignals();
				}
				DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(owned)), /*heavy=*/false, std::move(signals));
			});
			const auto isEnvOnW = [](const wchar_t* name) noexcept {
				wchar_t buf[16]{};
				const DWORD len = GetEnvironmentVariableW(name, buf, static_cast<DWORD>(std::size(buf)));
				return len > 0 && len < std::size(buf) && VulkanPolicy::IsOnWord(std::wstring_view(buf, len));
			};
			const bool cudaOk = Plugin::cudaSupport.load(std::memory_order_relaxed) == Plugin::CudaSupport::Supported;
			const bool envForceWmma =
				isEnvOnW(L"XEFG_NVIDIA_LINALG") ||
				isEnvOnW(L"XEFG_WMMA") ||
				isEnvOnW(L"XEFG_D3D12_NATIVE_WMMA") ||
				isEnvOnW(L"XEFG_D3D12_NATIVE_WMMA_LINALG");
			const int32_t nativeWmmaUiMode = Plugin::options.d3d12NativeWmmaMode.load(std::memory_order_relaxed);
			const int32_t deferUiMode =
				(Plugin::options.path.load(std::memory_order_relaxed) == Plugin::Path::Wmma) ? 1 : nativeWmmaUiMode;
			const bool deferNvidiaLinAlg = VulkanPolicy::ShouldDeferNvidiaLinAlg(
				Plugin::gpuVendorId.load(std::memory_order_relaxed),
				cudaOk,
				envForceWmma,
				deferUiMode);
			const int64_t tWmma0 = QpcNow();
			if (xefg_wmma::Install(device, XeFG::Module(), MfgKernels::ProgramsDirectory() / L"wmma", wmmaReason, nativeWmmaUiMode, deferNvidiaLinAlg))
			{
				xefg_wmma::SetEnabled(false);
				const auto st = xefg_wmma::Snapshot();
				const char* archName = st.arch == xefg_wmma::Arch::Nvidia ? "NVIDIA RTX (SM 6.10 LinAlg 16x32x8)"
				                     : st.arch == xefg_wmma::Arch::Rdna4 ? "RDNA 4 (gfx12)"
				                     : st.arch == xefg_wmma::Arch::Rdna3 ? "RDNA 3 (gfx11)"
				                                                         : "RDNA 2 (gfx10.3)";
				if (st.arch == xefg_wmma::Arch::Rdna2)
				{
					Plugin::wmmaSupport = Plugin::WmmaSupport::Supported;
					if (xefg_wmma::Rdna2DefaultStockActive())
					{
						Log::Info("WMMA route ready (RDNA 2 stock default, cooperative matrix cores: NO): {} ({}, device 0x{:04X}, {} dot4 shaders armed, mode: stock (rdna2_default; XEFG_RDNA2_DOT4=1 to enable dot4))",
							st.gpuName.empty() ? "AMD RDNA 2" : st.gpuName, archName, st.deviceId, st.overrideLayers);
					}
					else
					{
						Log::Info("WMMA route ready (RDNA 2 D3D12 DP4a / dot4, cooperative matrix cores: NO): {} ({}, device 0x{:04X}, {} shaders, mode: {})",
							st.gpuName.empty() ? "AMD RDNA 2" : st.gpuName, archName, st.deviceId, st.overrideLayers,
							xefg_wmma::Dot4SplitActive() ? "dot4_split (safety lock)" : (xefg_wmma::Dot4Wave64Active() ? "dot4add_i8packed (Wave64)" : "dot4add_i8packed (Wave32)"));
					}
				}
				else if (st.nativeWmmaActive)
				{
					Plugin::wmmaSupport = Plugin::WmmaSupport::Supported;
					const auto backend = static_cast<VulkanPolicy::D3D12NativeWmmaBackend>(st.nativeWmmaBackend);
					if (st.nvidiaLinAlgDeferred)
					{
						Log::Info("WMMA route deferred (D3D12 native primary, CUDA active): {} ({}, device 0x{:04X}, backend: {}; shaders/selftest/PSO precreate deferred until WMMA is selected)",
							st.gpuName.empty() ? "NVIDIA GPU" : st.gpuName,
							archName, st.deviceId, VulkanPolicy::D3D12NativeWmmaBackendName(backend));
					}
					else
					{
						Log::Info("WMMA route ready (D3D12 native primary, cooperative matrix cores: YES): {} ({}, device 0x{:04X}, {} shaders, backend: {}, zero Vulkan bridge)",
							st.gpuName.empty() ? (st.arch == xefg_wmma::Arch::Nvidia ? "NVIDIA GPU" : "AMD GPU") : st.gpuName,
							archName, st.deviceId, st.overrideLayers, VulkanPolicy::D3D12NativeWmmaBackendName(backend));
					}
				}
				else if (st.preferD3D12Dot4)
				{
					Plugin::wmmaSupport = Plugin::WmmaSupport::Supported;
					Log::Info("WMMA route ready (RDNA 3 iGPU D3D12 DP4a / dot4, cooperative matrix cores: NO): {} ({}, device 0x{:04X}, {} shaders, mode: {}; set XEFG_RDNA3_IGPU_VK_WMMA=1 to use Vulkan WMMA bridge)",
						st.gpuName.empty() ? "AMD RDNA 3 iGPU" : st.gpuName, archName, st.deviceId, st.overrideLayers,
						xefg_wmma::Dot4SplitActive() ? "dot4_split (safety lock)" : (xefg_wmma::Dot4Wave64Active() ? "dot4add_i8packed (Wave64)" : "dot4add_i8packed (Wave32)"));
				}
				else
				{
					if (st.dxgiSpoofed)
					{
						Log::Info("WMMA hardware probe ready: {} ({}, device 0x{:04X}, WaveMMA tier {}, source: {}, bypassed DXGI spoof 0x{:04X}:0x{:04X})",
							st.gpuName.empty() ? "AMD GPU" : st.gpuName, archName, st.deviceId, st.waveMmaTier,
							st.probeSource, st.dxgiVendorId, st.dxgiDeviceId);
					}
					else
					{
						Log::Info("WMMA hardware probe ready: {} ({}, device 0x{:04X}, WaveMMA tier {}, source: {})",
							st.gpuName.empty() ? "AMD GPU" : st.gpuName, archName, st.deviceId, st.waveMmaTier,
							st.probeSource);
					}
					const auto vkd3dProbe = Vkd3dInterop::kRuntimeRoutingEnabled
						? Vkd3dInterop::ProbeDevice(device, Vkd3dInteropPolicy::kPathWmma, Vkd3dInteropPolicy::kMfgModel)
						: Vkd3dInterop::ProbeResult{};
					if (vkd3dProbe.available)
					{
						Plugin::wmmaSupport = Plugin::WmmaSupport::Supported;
						Log::Info("WMMA route ready (vkd3d-proton Vulkan interop primary, cooperative matrix cores: YES): reusing vkd3d VkDevice (zero secondary VkDevice)");
					}
					else
					{
					std::string vkWmmaReason;
					if (D3D12VulkanWmma::Install(device, vkWmmaReason))
					{
						Plugin::wmmaSupport = Plugin::WmmaSupport::Supported;
						const auto vkSt = D3D12VulkanWmma::Snapshot();
						Log::Info("WMMA route ready (Vulkan bridge fallback, cooperative matrix cores: YES): D3D12 -> Vulkan VK_KHR_cooperative_matrix ({}x{}x{} s8->s32, {} hardware WMMA shaders)",
							vkSt.tileM, vkSt.tileN, vkSt.tileK, vkSt.coopLayers);
					}
					else
					{
						vkWmmaFailureReason = vkWmmaReason.empty() ? "unknown" : vkWmmaReason;
						Log::Info("WMMA D3D12->Vulkan hardware bridge unavailable ({}); XMX Port runs stock D3D12 DXIL directly",
							vkWmmaFailureReason);
					}
					}
				}
			}
			else
			{
				const auto st = xefg_wmma::Snapshot();
				Log::Info("WMMA route inactive: {} (real GPU: {}, vendor 0x{:04X}, device 0x{:04X}, source: {}, DXGI spoofed: {}, WaveMMA tier: {})",
					wmmaReason, st.gpuName.empty() ? "unknown" : st.gpuName, st.vendorId, st.deviceId,
					st.probeSource.empty() ? "none" : st.probeSource, st.dxgiSpoofed ? "true" : "false", st.waveMmaTier);
			}
			{
				const int64_t tWmma1 = QpcNow();
				if (tWmma1 > tWmma0)
					gInitWmmaInstallTicks.fetch_add(tWmma1 - tWmma0, std::memory_order_relaxed);
			}

			// Normalize unsupported default/saved path (e.g. XMX (native) on AMD/NVIDIA) to the GPU's preferred path.
			const auto curPath = Plugin::options.path.load(std::memory_order_relaxed);
			const uint32_t vid = Plugin::gpuVendorId.load(std::memory_order_relaxed);
			const bool pathExplicit = Plugin::options.pathExplicit.load(std::memory_order_relaxed);
			const bool autoRdna2Dp4a = xefg_dp4a_perf::ShouldAutoSelectDp4aPerformance(
				vid, xefg_wmma::IsRdna2(), /*isD3D12=*/true, pathExplicit);
			const auto resolved = Plugin::ResolveEffectivePath(
				curPath,
				vid,
				Plugin::xmxSupport.load(std::memory_order_relaxed) == Plugin::XmxSupport::Supported,
				Plugin::cudaSupport.load(std::memory_order_relaxed) == Plugin::CudaSupport::Supported,
				Plugin::wmmaSupport.load(std::memory_order_relaxed) == Plugin::WmmaSupport::Supported,
				PortAvailable(),
				/*dp4aPerfReady=*/true,
				autoRdna2Dp4a);
			if (resolved != curPath)
			{
				Plugin::options.path.store(resolved, std::memory_order_relaxed);
				if (autoRdna2Dp4a && resolved == Plugin::Path::Dp4aPerformance)
				{
					Log::Info("auto_path {}", xefg_dp4a_perf::FormatAutoPathLog(static_cast<int32_t>(curPath)));
				}
				else if (curPath == Plugin::Path::Wmma && vid == 0x1002u)
				{
					if (pathExplicit)
						Plugin::RecordPathFallback(curPath, resolved);
					std::string detail;
					if (!vkWmmaFailureReason.empty())
						detail = "native_disabled, vulkan_bridge:" + vkWmmaFailureReason;
					else if (!wmmaReason.empty())
						detail = wmmaReason;
					else
						detail = "wmma_disabled_or_unavailable";
					Log::Warn("Model '{}' unavailable on AMD GPU ({}); automatically switched to '{}'",
						Plugin::PathName(curPath), detail, Plugin::PathName(resolved));
				}
				else
				{
					if (pathExplicit)
						Plugin::RecordPathFallback(curPath, resolved);
					Log::Warn("Model '{}' is not supported on GPU vendor 0x{:04X}; automatically switched to '{}'",
						Plugin::PathName(curPath), vid, Plugin::PathName(resolved));
				}
			}
		});
}

static Plugin::Path EffectiveD3D12Path(bool xmxReady)
{
	const auto requested = Plugin::options.path.load(std::memory_order_relaxed);
	const bool needPort = VulkanPolicy::NeedsD3D12PortInstall(static_cast<int32_t>(requested), xmxReady);
	const uint32_t vid = Plugin::gpuVendorId.load(std::memory_order_relaxed);
	const bool autoRdna2Dp4a = xefg_dp4a_perf::ShouldAutoSelectDp4aPerformance(
		vid, xefg_wmma::IsRdna2(), /*isD3D12=*/true, Plugin::options.pathExplicit.load(std::memory_order_relaxed));
	return Plugin::ResolveEffectivePath(
		requested,
		vid,
		xmxReady,
		Plugin::cudaSupport.load(std::memory_order_relaxed) == Plugin::CudaSupport::Supported,
		Plugin::wmmaSupport.load(std::memory_order_relaxed) == Plugin::WmmaSupport::Supported && xefg_wmma::Supported(),
		needPort ? PortAvailable() : false,
		/*dp4aPerfReady=*/true,
		autoRdna2Dp4a);
}

static int32_t PickModel(ID3D12Device* device)
{
	const int32_t native = NativeModel(device);
	const auto eff = EffectiveD3D12Path(native == XeFGXmxModel);

	switch (eff)
	{
	case Plugin::Path::Fallback:
	case Plugin::Path::Dp4aPerformance:
		return MfgKernels::Dp4aModel;
	case Plugin::Path::XmxNative:
		return (native == XeFGXmxModel) ? XeFGXmxModel : (PortAvailable() ? MfgKernels::MfgModel : MfgKernels::Dp4aModel);
	case Plugin::Path::Cuda:
	case Plugin::Path::Wmma:
	case Plugin::Path::XmxPort:
	default:
		return PortAvailable() ? MfgKernels::MfgModel : MfgKernels::Dp4aModel;
	}
}

void FrameGenerator::QueryCurrentD3D12PathAndModel(int32_t& outEffectivePath, int32_t& outModel) noexcept
{
	const bool xmxReady = Plugin::xmxSupport.load(std::memory_order_relaxed) == Plugin::XmxSupport::Supported;
	const auto eff = EffectiveD3D12Path(xmxReady);
	outEffectivePath = static_cast<int32_t>(eff);
	switch (eff)
	{
	case Plugin::Path::Fallback:
	case Plugin::Path::Dp4aPerformance:
		outModel = MfgKernels::Dp4aModel;
		break;
	case Plugin::Path::XmxNative:
		outModel = xmxReady ? XeFGXmxModel : (PortAvailable() ? MfgKernels::MfgModel : MfgKernels::Dp4aModel);
		break;
	case Plugin::Path::Cuda:
	case Plugin::Path::Wmma:
	case Plugin::Path::XmxPort:
	default:
		outModel = PortAvailable() ? MfgKernels::MfgModel : MfgKernels::Dp4aModel;
		break;
	}
}

void FrameGenerator::EnsureLegacyWmmaBridgeFallback(ID3D12Device* d3dDevice) noexcept
{
	if (!d3dDevice || D3D12VulkanWmma::Active() || xefg_wmma::NativeWmmaActive() || xefg_wmma::PrefersD3D12Dot4())
		return;
	static std::once_flag sVkd3dLegacyFallbackInit;
	std::call_once(sVkd3dLegacyFallbackInit, [d3dDevice]() {
		std::string reason;
		if (D3D12VulkanWmma::Install(d3dDevice, reason))
		{
			Plugin::wmmaSupport.store(Plugin::WmmaSupport::Supported, std::memory_order_relaxed);
			const auto vkSt = D3D12VulkanWmma::Snapshot();
			Log::Warn("vkd3d_interop fallback: activated legacy D3D12->Vulkan WMMA bridge ({}x{}x{} s8->s32, {} shaders)",
				vkSt.tileM, vkSt.tileN, vkSt.tileK, vkSt.coopLayers);
		}
		else
		{
			Log::Warn("vkd3d_interop fallback: legacy D3D12->Vulkan WMMA bridge unavailable ({}); using D3D12 XMX Port",
				reason.empty() ? "unknown" : reason);
		}
	});
}

// The ported model runs on the CUDA tensor-core route when NVIDIA resolves to CUDA.
static bool UseCuda(int32_t model)
{
	if (model != MfgKernels::MfgModel)
		return false;

	const auto eff = EffectiveD3D12Path(Plugin::xmxSupport.load(std::memory_order_relaxed) == Plugin::XmxSupport::Supported);
	if (xefg_dp4a_perf::GuardMatrixBackend(static_cast<int32_t>(eff), xefg_dp4a_perf::MatrixBackend::CudaTensor) == xefg_dp4a_perf::MatrixBackend::None)
		return false;
	return eff == Plugin::Path::Cuda;
}

// The ported model runs on the AMD WMMA INT8 route when AMD resolves to WMMA (including safety fallback from XMX (native)).
// Live A/B baseline override for D3D12 dot4 / native WMMA (XEFG_AB_TOGGLE_KEY; zero overhead when off)
static std::atomic<bool> gAbForceBaselineDot4{ false };

static bool UseWmma(int32_t model)
{
	if (model != MfgKernels::MfgModel || !xefg_wmma::Supported())
		return false;

	const auto eff = EffectiveD3D12Path(Plugin::xmxSupport.load(std::memory_order_relaxed) == Plugin::XmxSupport::Supported);
	if (xefg_dp4a_perf::GuardMatrixBackend(static_cast<int32_t>(eff), xefg_dp4a_perf::MatrixBackend::AmdDriverExt) == xefg_dp4a_perf::MatrixBackend::None)
		return false;
	return eff == Plugin::Path::Wmma;
}

static bool EnsureNvidiaLinAlgReadyTimed(ID3D12Device* device, bool onLiveSwitch = false) noexcept
{
	// Nothing deferred: leave the decision to the callers exactly as before (a WMMA path served by the Vulkan
	// bridge has no active D3D12 route, so Supported() would wrongly turn it off).
	if (!xefg_wmma::IsNvidiaLinAlgDeferred())
		return true;

	const int64_t t0 = QpcNow();
	bool ranNow = false;
	const bool ok = xefg_wmma::EnsureNvidiaLinAlgReady(device, &ranNow);
	const int64_t t1 = QpcNow();
	if (ranNow && t1 > t0)
		FrameGenerator::RecordWmmaDeferredTicks(t1 - t0);

	if (!ok)
	{
		Plugin::wmmaSupport.store(Plugin::WmmaSupport::Unsupported, std::memory_order_relaxed);
		if (onLiveSwitch)
		{
			if (Plugin::cudaSupport.load(std::memory_order_relaxed) == Plugin::CudaSupport::Supported)
				Plugin::options.path.store(Plugin::Path::Cuda, std::memory_order_relaxed);
			Log::Warn("wmma_route {{\"state\":\"unavailable\",\"reason\":\"deferred_selftest_failed\"}}");
		}
	}
	return ok;
}

static VulkanPolicy::WmmaD3D12Backend ActiveWmmaBackend(int32_t model, bool bridgeAvailable)
{
	return VulkanPolicy::ResolveWmmaD3D12Backend(
		UseWmma(model),
		xefg_wmma::NativeWmmaActive(),
		xefg_wmma::UsesD3D12Dot4Override(),
		bridgeAvailable);
}

static bool UseWmmaBridge(int32_t model, bool bridgeAvailable)
{
	return ActiveWmmaBackend(model, bridgeAvailable) == VulkanPolicy::WmmaD3D12Backend::VulkanBridge;
}

bool FrameGenerator::OnWmmaBridge() noexcept
{
	int32_t path = 0, model = 0;
	QueryCurrentD3D12PathAndModel(path, model);
	return UseWmmaBridge(model, D3D12VulkanWmma::WantsSharedTextures());
}

static bool UseWmmaD3D12Override(int32_t model)
{
	const auto backend = ActiveWmmaBackend(model, D3D12VulkanWmma::Active() || D3D12VulkanWmma::WantsSharedTextures());
	return backend == VulkanPolicy::WmmaD3D12Backend::NativeWmma || backend == VulkanPolicy::WmmaD3D12Backend::Dot4;
}

static Plugin::Network CurrentNetwork(int32_t model)
{
	if (model == XeFGXmxModel)
		return Plugin::Network::XmxNative;

	if (model != MfgKernels::MfgModel)
	{
		const auto eff = EffectiveD3D12Path(
			Plugin::xmxSupport.load(std::memory_order_relaxed) == Plugin::XmxSupport::Supported);
		if (eff == Plugin::Path::Dp4aPerformance && !xefg_dp4a_perf::IsDegradedToFallback())
			return Plugin::Network::Dp4aPerformance;
		return Plugin::Network::Fallback;
	}

	if (xefg_cuda::Enabled())
		return Plugin::Network::Cuda;

	if (UseWmma(model))
		return Plugin::Network::Wmma;

	return Plugin::Network::XmxPort;
}

// Not at every start, as many passes are made one by one: a few of them say enough
static void TellOfStackRoom(const char* what, size_t left, size_t used) noexcept
{
	static std::atomic<uint32_t> sTold{ 0u };
	constexpr uint32_t kTold = 12u;
	const uint32_t told = sTold.fetch_add(1u, std::memory_order_relaxed);
	if (told < kTold)
		Log::Info("Room on the stack: the game's thread has {} KB left, which may be too little for {}. So that ran on a thread of its own{}{}", left / 1024u, what,
			used != 0u ? ", where it took " + std::to_string((used + 1023u) / 1024u) + " KB" : std::string(), told + 1u == kTold ? ". No more lines about this" : "");
}
[[maybe_unused]] static const bool sTellsOfStackRoom = (stack_room::gTell.store(&TellOfStackRoom, std::memory_order_release), true);

bool FrameGenerator::CreateContextWithRoom()
{
	// What is let go of during the start waits for the GPU's work that this thread knows of, so that goes along
	return stack_room::Do("XeFG's start", [this, signals = DeferredDestroy::tActiveSignals, one = DeferredDestroy::tActiveSignal]
		{
			const DeferredDestroy::ScopedSignals all(signals);
			const auto before = std::exchange(DeferredDestroy::tActiveSignal, one);
			const bool made = CreateContext();
			DeferredDestroy::tActiveSignal = before;
			return made;
		});
}

bool FrameGenerator::CreateContext()
{
	const int64_t tCreateContextStartQpc = QpcNow();
	// Usually already done at NGX Init. Kept as a fallback when the game never called Init with a device.
	ProbeSupport(device.Get());


	bool useWmmaNow = UseWmma(settings.model);
	if (useWmmaNow)
		useWmmaNow = EnsureNvidiaLinAlgReadyTimed(device.Get(), /*onLiveSwitch=*/false) &&
			xefg_wmma::ValidateContextBeforeInit(settings.width, settings.height);
	const bool useCudaNow = UseCuda(settings.model);
	const Plugin::Network expectedNet = [&]() noexcept {
		if (settings.model == XeFGXmxModel)
			return Plugin::Network::XmxNative;
		if (settings.model != MfgKernels::MfgModel)
		{
			const auto eff = EffectiveD3D12Path(
				Plugin::xmxSupport.load(std::memory_order_relaxed) == Plugin::XmxSupport::Supported);
			return (eff == Plugin::Path::Dp4aPerformance && !xefg_dp4a_perf::IsDegradedToFallback())
				? Plugin::Network::Dp4aPerformance
				: Plugin::Network::Fallback;
		}
		if (useCudaNow)
			return Plugin::Network::Cuda;
		if (useWmmaNow)
			return Plugin::Network::Wmma;
		return Plugin::Network::XmxPort;
	}();
	xefg_cuda::SetDeltaWarpD3d12XmxPort(expectedNet == Plugin::Network::XmxPort);
	// For Intel native XMX, keep libxess_fg.dll's native model selection (modelOverrideSet = 0) and default
	// maxInterpolatedFrames = MaxFrames (5 = 6x), overridable via XEFG_INTEL_NATIVE_MAX_FRAMES (1..5).
	uint32_t intelNativeMaxEnv = 0;
	if (settings.model == XeFGXmxModel)
	{
		wchar_t envBuf[16]{};
		const DWORD len = GetEnvironmentVariableW(L"XEFG_INTEL_NATIVE_MAX_FRAMES", envBuf, static_cast<DWORD>(std::size(envBuf)));
		if (len > 0 && len < std::size(envBuf))
		{
			const unsigned long parsed = wcstoul(envBuf, nullptr, 10);
			if (parsed >= 1ul && parsed <= MaxFrames)
				intelNativeMaxEnv = static_cast<uint32_t>(parsed);
		}
	}
	const uint32_t initMaxFrames = VulkanPolicy::IntelNativeMaxInterpolatedFrames(
		settings.model, XeFGXmxModel, MaxFrames, intelNativeMaxEnv);
	ContextReuseKey expectedKey{};
	expectedKey.devicePtr = reinterpret_cast<uintptr_t>(device.Get());
	expectedKey.adapterLuid = QueryDeviceAdapterLuidU64(device.Get());
	expectedKey.width = settings.width;
	expectedKey.height = settings.height;
	expectedKey.format = static_cast<uint32_t>(settings.format);
	expectedKey.initFlags = settings.initFlags;
	expectedKey.uiMode = settings.uiMode;
	expectedKey.maxFrames = initMaxFrames;
	expectedKey.model = settings.model;
	expectedKey.networkPath = ToReuseNetworkPath(expectedNet);
	expectedKey.bridgeGeneration = ContextOwner().ActiveGeneration();
	expectedKey.settingFlags = (settings.softwareUnjitterMvecs ? kContextReuseUnjitter : 0u) |
		(settings.mvEdgeFixActive ? kContextReuseMvEdgeFix : 0u);

	if (!vkd3dInterop && settings.useWmmaBridge)
		DropParkedContext("bridge");
	else if (!vkd3dInterop)
	{
		std::optional<ParkedContextEntry> parked;
		bool adopt = false;
		const char* dropReason = nullptr;
		const uint64_t nowMs = GetTickCount64();
		const bool devRemoved = device ? FAILED(device->GetDeviceRemovedReason()) : true;
		{
			std::lock_guard lock(gParkedContextMutex);
			if (gParkedContext.has_value())
			{
				const bool matches = ContextReuseKeyMatches(gParkedContext->key, expectedKey);
				const bool dropByState = ShouldDropParked(nowMs, gParkedContext->parkedAtMs,
					vramGuard.active, devRemoved, Log::IsProcessShuttingDown());
				adopt = matches && !dropByState;
				if (!adopt)
				{
					const bool resized = gParkedContext->key.width != expectedKey.width ||
						gParkedContext->key.height != expectedKey.height;
					dropReason = ContextReuseDropReason(Log::IsProcessShuttingDown(), devRemoved,
						vramGuard.active, dropByState && !devRemoved && !vramGuard.active, resized);
				}
				parked = std::exchange(gParkedContext, std::nullopt);
			}
		}
		if (parked.has_value() && adopt)
		{
			xefg_cuda::SetEnabled(useCudaNow);
			xefg_wmma::SetActiveResolution(settings.width, settings.height);
			xefg_wmma::SetEnabled(useWmmaNow);
			context = std::move(parked->context);
			context->gameReadsDoneGen = ++nextGameReadsDoneGen;
			context->gameReadsDoneSet = false;
			context->gameReadsDoneReason = "none";
			context->lastUsedIntelBridge = false;
			context->retiredForReplacement = false;
			context->pairValid = false;
			context->ClearMfgDirectPair();
			context->mfgDirectReason = "none";
			for (auto& f : context->frames)
				f.valid = false;
			context->batchGeneratedThrough = 0;
			context->lastRealFrameTickMs = 0;
			context->hasPrevCamera = false;
			context->hasPrevFov = false;
			context->hasPrevRawHudless = false;
			context->uiTransitionCooldown = 0;
			context->consecutiveExecuteFailures = 0;
			context->stallCooldownEvaluations = 0;
			context->stallCooldownUntilMs = 0;
			xefg_wmma::InvalidateShareFlows(context->handle);
			vramDrift.Reset();
			cadenceTracker.RestartSequence();
			evalDiag.OnContextRecreated();
	completionStamp.LogAndReset("reset");
			lastDownstreamWaitNs = 0;
			hudTierState.NotifyTransition(nowMs);
			LogPendingHudOverlayExit();
			routeLaunches = UseWmma(settings.model) ? xefg_wmma::Snapshot().launches : xefg_cuda::Snapshot().launches;
			routeFrames = 0;
			routeReported = false;
			lastExecRoute = ActiveExecRoute::None;
			currentExecRoute = ActiveExecRoute::None;
			currentExecRouteReason = "";
			const uint64_t parkedMs = (nowMs >= parked->parkedAtMs) ? (nowMs - parked->parkedAtMs) : 0;
			Log::Info("context_reuse \"state\":\"adopted\",\"parked_ms\":{}", parkedMs);
			return true;
		}
		if (parked.has_value())
		{
			Log::Info("context_reuse \"state\":\"dropped\",\"reason\":\"{}\"", dropReason);
			DeferredDestroy::Add(std::move(parked->context), /*heavy=*/true, std::move(parked->signals));
		}
	}

	auto newContext = std::make_shared<Context>();

	// Publishing the ported model patches libxess_fg.dll process wide, so it runs before the first context. The probe
	// already installed it when XeFG's own XMX network isn't available; this also covers a port path chosen later.
	const bool mfgModel = settings.model == MfgKernels::MfgModel && InstallMfgKernelsTimed();

	if (!mfgModel && settings.model == MfgKernels::MfgModel)
	{
		// The route runs the ported model, so without the port there's nothing for it to launch
		Log::Info("Hardware matrix route skipped: the ported MFG model is not available");
	}

	bool wmmaEnabled = UseWmma(settings.model);
	if (wmmaEnabled)
		wmmaEnabled = EnsureNvidiaLinAlgReadyTimed(device.Get(), /*onLiveSwitch=*/false) &&
			xefg_wmma::ValidateContextBeforeInit(settings.width, settings.height);
	xefg_cuda::SetEnabled(UseCuda(settings.model));
	xefg_wmma::SetActiveResolution(settings.width, settings.height);
	xefg_wmma::SetEnabled(wmmaEnabled);

	// Process wide, they also affect other XeFG contexts. Must happen before the context picks its model
	// (initMaxFrames is worked out before the context reuse check, which keys on it).
	if (VulkanPolicy::ShouldPatchMaxInterpolatedFrames(initMaxFrames))
		XeFG::SetMaxInterpolatedFrames(initMaxFrames);
	else
		XeFG::ClearMaxInterpolatedFrames();
	const bool overrideModel = VulkanPolicy::ShouldOverrideXeFGModel(settings.model, XeFGXmxModel);
	if (overrideModel)
		XeFG::OverrideModel(settings.model);
	else
		XeFG::ClearModelOverride();

	xefg_wmma::ResetFallbackFlowShaderSetLog();
	xefg_wmma::ResetRsOverrideStats();
	xefg_cuda::ResetPsoHookStats();
	xefg_cuda::ResetResidencyPriorityStats();
	xefg_dp4a_port::ResetPipelineStats();
	if (settings.model == XeFGXmxModel)
		XmxPasses::Watch(device.Get(), XeFG::Module());
	const auto xmxPassesBefore = XmxPasses::Count();
	const auto vendorIds = ResolveRealVendorIds(device.Get());
	const bool showRealVendor = RealVendorPolicy::ShouldShowRealVendorToXeFG(
		settings.model, vendorIds.realVendorId, vendorIds.dxgiVendorId, RealVendor::IsDisabledByEnv());

	const auto psoCacheBefore = xefg_cuda::PipelineCacheStats();
	const int64_t tCreateStartQpc = QpcNow();
	int64_t tInitStartQpc = tCreateStartQpc;
	{
		RealVendor::Scope realVendor(device.Get(), showRealVendor, vendorIds.RealIds(), vendorIds.dxgiVendorId);
		if (auto result = XeFG::CreateContext(device.Get(), &newContext->handle); result != XEFGD_RESULT_SUCCESS)
		{
			const HRESULT removed = device ? device->GetDeviceRemovedReason() : S_OK;
			if (FAILED(removed))
			{
				Log::Error("XeFG CreateContext error: {} (D3D12 device removed: {} {:#010x})",
					result, Log::DeviceRemovedName(static_cast<uint32_t>(removed)), static_cast<uint32_t>(removed));
				Log::DumpDred(device.Get());
			}
			else
				Log::Error("XeFG CreateContext error: {}", result);
			return false;
		}

		XeFG::SetLoggingCallback(newContext->handle, XEFGD_LOGGING_LEVEL_INFO, XeFGLogCallback);

		xefgd_init_params_t initParams{};
		initParams.outputResolution = { settings.width, settings.height };
		initParams.backBufferFormat = settings.format;
		initParams.initFlags = settings.initFlags;
		initParams.maxInterpolatedFrames = initMaxFrames;
		initParams.uiMode = settings.uiMode;

		Plugin::CheckNgxOtaOverrideOnce();
		tInitStartQpc = QpcNow();
		Log::Info("Creating XeFG context: {}x{}, format: {}, flags: {:X}, ui mode: {}, maxFrames: {}, model: {}{}, textures from #{}", settings.width,
			settings.height, (uint32_t)settings.format, settings.initFlags, settings.uiMode, initMaxFrames, settings.model,
			overrideModel ? "" : " (auto/native)", gTextureSeq.load(std::memory_order_relaxed) + 1);

		if (VulkanPolicy::NeedsHdrBootstrapReinit(static_cast<uint32_t>(settings.format), initMaxFrames, hdrBootstrapped, GetUpstreamParityFlags().disableHdrBootstrap))
		{
			xefgd_init_params_t bootParams = initParams;
			bootParams.maxInterpolatedFrames = 1;
			if (const auto bootRes = XeFG::Init(newContext->handle, bootParams); bootRes == XEFGD_RESULT_SUCCESS)
			{
				hdrBootstrapped = true;
				Log::Info("XeFG HDR10 bootstrap reinit: Init(1) -> Init({})", initMaxFrames);
			}
			else
			{
				Log::Warn("XeFG HDR10 bootstrap Init(1) returned {}; continuing with Init({})", bootRes, initMaxFrames);
			}
		}

		if (auto result = XeFG::Init(newContext->handle, initParams); result != XEFGD_RESULT_SUCCESS)
		{
			const HRESULT removed = device ? device->GetDeviceRemovedReason() : S_OK;
			if (FAILED(removed))
			{
				Log::Error("XeFG Init error: {} (D3D12 device removed: {} {:#010x})",
					result, Log::DeviceRemovedName(static_cast<uint32_t>(removed)), static_cast<uint32_t>(removed));
				Log::DumpDred(device.Get());
				return false;
			}
			Log::Error("XeFG Init error: {}", result);
			if (settings.model != MfgKernels::Dp4aModel)
			{
				Log::Warn("XeFG Init failed for model {} (error {}); automatically falling back to DP4a model {}",
					settings.model, result, MfgKernels::Dp4aModel);
				portedModelInitFailed = true;
				newContext.reset();
				settings.model = MfgKernels::Dp4aModel;
				settings.useWmmaBridge = false;
				return CreateContext();
			}
			return false;
		}
	}

	newContext->maxInterpolatedFrames = initMaxFrames;
	newContext->activeModel = XeFG::ContextModel(newContext->handle);
	if (settings.model == XeFGXmxModel)
	{
		const auto uploads = XmxUploads::ModeOf(Plugin::options.xmxUploads.load(std::memory_order_relaxed));
		newContext->uploads = std::make_unique<XmxUploads::Context>(device.Get(), uploads);
		Log::Info("XMX network's constants: {}", XmxUploads::Name(uploads));
	}
	if (settings.model == XeFGXmxModel || (settings.model == MfgKernels::Dp4aModel && XmxPasses::StandIn()))
	{
		newContext->passes = std::make_unique<XmxPasses::Context>(device.Get(), xmxPassesBefore);
		const auto known = XmxPasses::Count();
		Log::Info("XMX passes: of XeFG's {} pipelines the mod knows {} splats and {} stems", known.made - xmxPassesBefore.made,
			known.scales - xmxPassesBefore.scales, known.stems - xmxPassesBefore.stems);
	}
	else
		XmxPasses::ClearStatus(); // the menu would go on saying what the last one had
	newContext->shareFlowsGeneration = 1;
	xefg_wmma::InvalidateShareFlows(newContext->handle);
	if (settings.model == XeFGXmxModel || (newContext->activeModel != 0 && newContext->activeModel != settings.model))
	{
		Log::Info("XeFG context ready: active model {}, init maxInterpolatedFrames {}",
			newContext->activeModel, newContext->maxInterpolatedFrames);
	}
	{
		const int64_t tInitEndQpc = QpcNow();
		const int64_t qpcFreq = QpcFreq();
		const auto psoCacheAfter = xefg_cuda::PipelineCacheStats();
		const double createMs = init_timing::DeltaMs(tCreateStartQpc, tInitStartQpc, qpcFreq);
		const double initMs = init_timing::DeltaMs(tInitStartQpc, tInitEndQpc, qpcFreq);
		Log::Info("XeFG D3D12 context timing: create_ms={:.2f}, init_ms={:.2f}, total_ms={:.2f}, pso_cache_hits={}, pso_cache_misses={}",
			createMs, initMs, createMs + initMs,
			psoCacheAfter.hits - psoCacheBefore.hits,
			psoCacheAfter.misses - psoCacheBefore.misses);
		xefg_cuda::FlushBlobCache(true); // many a game never shuts DLSS-G down
		{
			const bool isRecreate = gFirstContextInitTimingLogged.exchange(true, std::memory_order_acq_rel);
			init_timing::Fields tf{};
			tf.recreate = isRecreate;
			tf.xefgCreateMs = createMs;
			tf.xefgInitMs = initMs;
			tf.hudPipelinesMs = init_timing::TicksToMs(hudPipelinesTicks, qpcFreq);
			if (!isRecreate)
			{
				tf.totalMs = init_timing::DeltaMs(gPluginLoadQpc, tInitEndQpc, qpcFreq);
				tf.xefgLoadMs = init_timing::TicksToMs(gInitXeFgLoadTicks.load(std::memory_order_relaxed), qpcFreq);
				tf.modelPortMs = init_timing::TicksToMs(gInitModelPortTicks.load(std::memory_order_relaxed), qpcFreq);
				tf.cudaInstallMs = init_timing::TicksToMs(gInitCudaInstallTicks.load(std::memory_order_relaxed), qpcFreq);
				tf.wmmaInstallMs = init_timing::TicksToMs(gInitWmmaInstallTicks.load(std::memory_order_relaxed), qpcFreq);
				const int64_t preContextEndQpc = (hudPipelinesStartQpc > 0) ? hudPipelinesStartQpc : tCreateContextStartQpc;
				tf.preContextMs = init_timing::DeltaMs(dredArmedQpc, preContextEndQpc, qpcFreq);
			}
			else
			{
				tf.totalMs = init_timing::DeltaMs(tCreateContextStartQpc, tInitEndQpc, qpcFreq);
				tf.preContextMs = init_timing::DeltaMs(tCreateContextStartQpc, tCreateStartQpc, qpcFreq);
			}
			if (gHasWmmaDeferredTicks.exchange(false, std::memory_order_acq_rel))
			{
				tf.hasWmmaDeferred = true;
				tf.wmmaDeferredMs = init_timing::TicksToMs(gInitWmmaDeferredTicks.exchange(0, std::memory_order_acq_rel), qpcFreq);
				if (isRecreate && tf.preContextMs >= tf.wmmaDeferredMs)
					tf.preContextMs -= tf.wmmaDeferredMs;
			}
			hudPipelinesStartQpc = 0;
			hudPipelinesTicks = 0;
			Log::Info("init_timing {}", init_timing::FormatInitTimingJson(tf));
		}
		const auto rsOv = xefg_wmma::GetRsOverrideStats();
		Log::Info("rs_override \"applied\":{},\"skipped_route_off\":{}", rsOv.applied, rsOv.skippedRouteOff);
		{
			const auto psoHook = xefg_cuda::GetPsoHookStats();
			const auto dp4aPso = xefg_dp4a_port::GetPipelineStats();
			xefg_cuda_policy::PsoHookDiagnosticFields psoDiag{};
			psoDiag.calls = psoHook.calls;
			psoDiag.providerStrict = psoHook.providerStrict;
			psoDiag.providerLayered = psoHook.providerLayered;
			psoDiag.other = psoHook.other;
			psoDiag.otherCallers = psoHook.otherCallers;
			psoDiag.originProviderHits = psoHook.originProviderHits;
			psoDiag.maxOriginFrames = psoHook.maxOriginFrames;
			psoDiag.dp4aCoarse = dp4aPso.coarse;
			psoDiag.dp4aRefine = dp4aPso.refine;
			psoDiag.dp4aUnet = dp4aPso.unet;
			psoDiag.dot4Tagged = xefg_wmma::GetDot4TaggedLayerCount();
			psoDiag.streamCalls = psoHook.streamCalls;
			psoDiag.streamCompute = psoHook.streamCompute;
			psoDiag.streamProvider = psoHook.streamProvider;
			psoDiag.streamRefused = psoHook.streamRefused;
			psoDiag.outsideInit = psoHook.outsideInit;
			Log::Info("pso_hook {}", xefg_cuda_policy::FormatPsoHookLogJson(psoDiag));
		}
		{
			const auto resStats = xefg_cuda::GetResidencyPriorityStats();
			xefg_cuda_policy::ResidencyPriorityDiagnosticFields resDiag{};
			resDiag.mode = static_cast<xefg_cuda_policy::ResidencyPriorityMode>(resStats.mode);
			resDiag.calls = resStats.calls;
			resDiag.objects = resStats.objects;
			resDiag.high = resStats.high;
			resDiag.maxRequested = resStats.maxRequested;
			Log::Info("residency_priority {}", xefg_cuda_policy::FormatResidencyPriorityLogJson(resDiag));
		}
		StallWatchdog::OnContextReady(
			[](const std::string& json) noexcept { Log::Info("stall {}", json); },
			[]() noexcept -> const char* { return xefg_cuda::Enabled() ? "cuda" : "dxil"; },
			[]() -> std::string { return xefg_cuda::WrappedOwner(); });
		D3D12VulkanWmma::LogVramSnapshot(device.Get(), "context_ready");
	}

	vramDrift.Reset();
	cadenceTracker.RestartSequence();
	evalDiag.OnContextRecreated();
	mfgCopiesVerifier.Retire(ActiveGpuSignals());
	if (abProfiler.IsActive())
		abProfiler.ShutdownDeferred(ActiveGpuSignals());
	xefg_measure::OnContextRecreated(xefg_measure::Route::DlssgD3D12);
	if (abConfig.valid)
	{
		abState.OnContextReset(abConfig);
		for (auto& s : abSetStats)
		{
			s.realFrameMs.clear();
			s.genFrameMs.clear();
			s.notReady = false;
			s.passOverflow = 0u;
		}
		abPassStats.clear();
		Log::Info("In-game A/B schedule reset after XeFG context recreation ({}x{})", settings.width, settings.height);
	}
	lastDownstreamWaitNs = 0;
	newContext->sharedTexturesMode = !vkd3dInterop && UseWmmaBridge(settings.model, D3D12VulkanWmma::WantsSharedTextures());
	// Transfer global bridge/cache ownership ONLY AFTER XeFG::CreateContext() and XeFG::Init() succeeded,
	// serialized against any deferred ~Context() so an old destructor can never reset the new live bridge.
	xefg_pipelines_created.fetch_add(1u, std::memory_order_relaxed); // XeFG's own, and what the mod put in their place
	std::shared_ptr<Context> retiredOld;
	ContextOwner().Commit([&](uint64_t gen) noexcept {
		newContext->generation = gen;
		newContext->reuseKey = expectedKey;
		newContext->reuseKey.bridgeGeneration = gen;
		if (context)
		{
			context->retiredForReplacement = true;
			retiredOld = std::move(context);
		}
		context = std::move(newContext);
		context->gameReadsDoneGen = ++nextGameReadsDoneGen;
		context->gameReadsDoneSet = false;
		context->gameReadsDoneReason = "none";
		context->lastUsedIntelBridge = false;
		if (UseWmmaBridge(settings.model, D3D12VulkanWmma::Active()))
		{
			const D3D12VulkanWmma::ContextSettings vkSettings{
				settings.width, settings.height, settings.format, settings.initFlags, settings.uiMode, settings.model
			};
			D3D12VulkanWmma::WarmupContextAsync(vkSettings);
		}
	});
	if (retiredOld)
	{
		IntelDirectBridge::DrainAndClearPending();
		DeferredDestroy::Add(std::move(retiredOld), /*heavy=*/true, ActiveGpuSignals());
	}

	hudTierState.NotifyTransition(GetTickCount64());
	LogPendingHudOverlayExit();
	routeLaunches = UseWmma(settings.model) ? xefg_wmma::Snapshot().launches : xefg_cuda::Snapshot().launches;
	routeFrames = 0;
	routeReported = false;
	lastExecRoute = ActiveExecRoute::None;
	currentExecRoute = ActiveExecRoute::None;
	currentExecRouteReason = "";
	Log::ReinstallCrashFilter();
	return true;
}

void FrameGenerator::WatchMemory() noexcept
{
	if (!device)
		return;
	memoryWatch.Start(device->GetAdapterLuid(), 0u, xefg_card::Sensors::Ask::Memory);
	xefg_card::Reading r;
	const uint64_t answers = memoryWatch.Latest(r);
	if (answers == movedOffAnswers)
		return;
	const bool first = movedOffAnswers == 0u;
	movedOffAnswers = answers;
	const xefg_card::Promise& p = r.promise;
	if (first && p.allMB > 0.0)
		Log::Info("Windows can promise {:.1f} GB to programs, RAM ({:.1f} GB) and page file together. {:.1f} GB of it are left", p.allMB / 1024.0, p.ramMB / 1024.0, p.leftMB / 1024.0);
	switch (promised.Add(p))
	{
	case xefg_card::PromiseWatch::Says::Short:
		Log::Warn("Windows has only {:.0f} MB left of the {:.1f} GB that it can promise to programs, RAM and page file together. When nothing is left, the game or its driver closes. "
			"A page file that Windows sizes itself, on a drive with free space, or fewer open programs leave more", p.leftMB, p.allMB / 1024.0);
		break;
	case xefg_card::PromiseWatch::Says::Enough:
		Log::Info("Windows has {:.1f} GB left for programs again", p.leftMB / 1024.0);
		break;
	default:
		break;
	}
	const double mb = r.inRamMB;
	movedOffAnew = xefg_card::Spills(mb);
	switch (movedOff.Add(mb))
	{
	case xefg_card::SpillWatch::Says::Off:
		Log::Warn("Windows has moved {:.0f} MB of the game's memory from the graphics card to the main memory: a known cause of stutter. Lower textures or fewer generated frames leave more room", mb);
		break;
	case xefg_card::SpillWatch::Says::Back:
		Log::Info("The game's memory is on the graphics card again");
		break;
	default:
		break;
	}
}

bool FrameGenerator::PollVramGuard(uint32_t requestedCount) noexcept
{
	if (!Plugin::options.vramGuard.load(std::memory_order_relaxed))
	{
		if (vramGuard.active || vramGuard.stepDown > 0u)
		{
			vramGuard.Reset();
			Log::Info("Adaptive VRAM guard disabled by user, restoring full MFG multiplier");
		}
		return false;
	}

	if (!vramAdapterChecked)
	{
		vramAdapterChecked = true;
		ComPtr<IDXGIFactory4> factory;
		if (device && SUCCEEDED(adapter_identity::CreateDxgiFactory4Safe(&factory)))
		{
			const LUID luid = device->GetAdapterLuid();
			ComPtr<IDXGIAdapter1> adapter;
			if (SUCCEEDED(factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter))) && adapter)
				adapter.As(&vramAdapter);
		}
	}

	if (!vramAdapter)
		return false;

	// Poll every 8 real frames to keep QueryVideoMemoryInfo overhead negligible
	if ((vramPollCounter++ & 7u) != 0)
		return vramGuard.active;

	DXGI_QUERY_VIDEO_MEMORY_INFO memInfo{};
	if (FAILED(vramAdapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &memInfo)) || memInfo.Budget == 0)
		return vramGuard.active;

	vramUsageMiB = static_cast<uint32_t>(memInfo.CurrentUsage / (1024ull * 1024ull));
	vramBudgetMiB = static_cast<uint32_t>(memInfo.Budget / (1024ull * 1024ull));
	if (const auto drift = vramDrift.Sample(vramUsageMiB, vramBudgetMiB, 8u); drift.ready)
	{
		if (drift.warn)
			Log::Warn("VRAM drift check (window {}, {} consecutive rising 240-real-frame windows): {} -> {} MiB ({:+} MiB / {} MiB budget) - possible VRAM leak",
				drift.windowIndex, drift.risingStreak, drift.baselineMiB, drift.currentMiB, drift.deltaMiB, vramBudgetMiB);
		else
			Log::Info("VRAM drift baseline (240 real frames post-warmup): {} -> {} MiB ({:+} MiB / {} MiB budget)",
				drift.baselineMiB, drift.currentMiB, drift.deltaMiB, vramBudgetMiB);
	}

	const uint64_t nowMs = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
		std::chrono::steady_clock::now().time_since_epoch()).count());
	switch (vramGuard.Update(memInfo.CurrentUsage, memInfo.Budget, requestedCount, nowMs, std::exchange(movedOffAnew, false)))
	{
	case VulkanPolicy::VramGuardState::Transition::Engaged:
		DropParkedContext("vram_guard");
		Log::Warn("Adaptive VRAM guard engaged ({} MiB / {} MiB budget): stepping down MFG by {} to prevent swap stutter",
			vramUsageMiB, vramBudgetMiB, vramGuard.stepDown);
		break;
	case VulkanPolicy::VramGuardState::Transition::Easing:
		Log::Info("Adaptive VRAM guard easing ({} MiB / {} MiB budget): step-down now {}",
			vramUsageMiB, vramBudgetMiB, vramGuard.stepDown);
		break;
	case VulkanPolicy::VramGuardState::Transition::Released:
		Log::Info("Adaptive VRAM guard released ({} MiB / {} MiB budget): restoring full MFG multiplier",
			vramUsageMiB, vramBudgetMiB);
		break;
	default:
		break;
	}

	return vramGuard.active;
}


// ---- Half-res depth & motion vector capture (v17r61, ported from upstream dlssg-to-xefg GPL-3.0) ----
static DXGI_FORMAT HalfDepthViewFormat(DXGI_FORMAT format) noexcept
{
	switch (format)
	{
	case DXGI_FORMAT_R32_TYPELESS:
	case DXGI_FORMAT_D32_FLOAT:
	case DXGI_FORMAT_R32_FLOAT:
		return DXGI_FORMAT_R32_FLOAT;
	case DXGI_FORMAT_R32_UINT: // the floats' bits, see MakeReadableDepth
		return DXGI_FORMAT_R32_UINT;
	case DXGI_FORMAT_R16_TYPELESS:
	case DXGI_FORMAT_D16_UNORM:
	case DXGI_FORMAT_R16_UNORM:
		return DXGI_FORMAT_R16_UNORM;
	case DXGI_FORMAT_R24G8_TYPELESS:
	case DXGI_FORMAT_D24_UNORM_S8_UINT:
		return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
	case DXGI_FORMAT_R32G8X24_TYPELESS:
	case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
		return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
	default:
		return DXGI_FORMAT_UNKNOWN;
	}
}

static DXGI_FORMAT HalfVectorViewFormat(DXGI_FORMAT format) noexcept
{
	switch (TypedFormat(format))
	{
	case DXGI_FORMAT_R16G16_FLOAT:
	case DXGI_FORMAT_R32G32_FLOAT:
	case DXGI_FORMAT_R16G16B16A16_FLOAT:
	case DXGI_FORMAT_R32G32B32A32_FLOAT:
		return TypedFormat(format);
	default:
		return DXGI_FORMAT_UNKNOWN;
	}
}

static void HalfBarrier(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* resource,
	D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) noexcept
{
	if (!resource || before == after)
		return;
	D3D12_RESOURCE_BARRIER b{};
	b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
	b.Transition.pResource = resource;
	b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
	b.Transition.StateBefore = before;
	b.Transition.StateAfter = after;
	cmdList->ResourceBarrier(1, &b);
}

static bool EnsureHalfTexture(ID3D12Device* dev, ComPtr<ID3D12Resource>& target,
	uint32_t w, uint32_t h, DXGI_FORMAT fmt, bool shared, const wchar_t* name) noexcept
{
	if (target)
	{
		const auto d = target->GetDesc();
		D3D12_HEAP_FLAGS flags = D3D12_HEAP_FLAG_NONE;
		if (d.Width == w && d.Height == h && d.Format == fmt &&
			(d.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0 &&
			(!shared || (SUCCEEDED(target->GetHeapProperties(nullptr, &flags)) && (flags & D3D12_HEAP_FLAG_SHARED) != 0)))
		{
			return true;
		}
		D3D12VulkanWmma::ForgetResource(target.Get());
		DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(target)));
	}
	D3D12_HEAP_PROPERTIES hp{};
	hp.Type = D3D12_HEAP_TYPE_DEFAULT;
	D3D12_RESOURCE_DESC rd{};
	rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
	rd.Width = w;
	rd.Height = h;
	rd.DepthOrArraySize = 1;
	rd.MipLevels = 1;
	rd.Format = fmt;
	rd.SampleDesc.Count = 1;
	rd.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
	rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
	if (FAILED(dev->CreateCommittedResource(&hp, shared ? D3D12_HEAP_FLAG_SHARED : D3D12_HEAP_FLAG_NONE, &rd, XeFGInputState, nullptr, IID_PPV_ARGS(&target))) || !target)
		return false;
	target->SetName(name);
	return true;
}

static MvEdgeFixPolicy::Mode ReadMvEdgeFixMode() noexcept
{
	return MvEdgeFixPolicy::Chosen(Plugin::options.mvEdgeFixMode.load(std::memory_order_relaxed), Plugin::options.cleanTrails.load(std::memory_order_relaxed));
}

// Whether HalfInputs.hlsl can read them: plain 2D textures of formats with a view
static bool HalfReadable(ID3D12Resource* depth, ID3D12Resource* mvecs) noexcept
{
	const auto depthDesc = depth->GetDesc();
	const auto vectorDesc = mvecs->GetDesc();
	const auto readable = [](const D3D12_RESOURCE_DESC& desc) {
		return desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.SampleDesc.Count == 1 &&
			!(desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE);
	};
	return readable(depthDesc) && readable(vectorDesc) &&
		HalfDepthViewFormat(depthDesc.Format) != DXGI_FORMAT_UNKNOWN &&
		HalfVectorViewFormat(vectorDesc.Format) != DXGI_FORMAT_UNKNOWN;
}

FrameGenerator::HalfPass& FrameGenerator::HalfPassOf(ID3D12Resource* depth)
{
	return depth->GetDesc().Format == DXGI_FORMAT_R32_UINT ? halfUintPass : halfPass;
}

bool FrameGenerator::HalfUsable(ID3D12Resource* depth, ID3D12Resource* mvecs,
	const xefgd_resource_t& backBufferSub, const xefgd_resource_t& depthSub, const xefgd_resource_t& mvecSub)
{
	const auto size = backBufferSub.size;
	using xefg_splat_policy::CanHalve;
	return depth && mvecs && !HalfPassOf(depth).failed && size.x >= 2 && size.y >= 2 &&
		CanHalve(depthSub.size.x, size.x) && CanHalve(depthSub.size.y, size.y) &&
		CanHalve(mvecSub.size.x, size.x) && CanHalve(mvecSub.size.y, size.y) && HalfReadable(depth, mvecs);
}

bool FrameGenerator::ResampleDepthToMvSize(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* depth,
	const xefgd_resource_t& depthSub, const xefgd_resource_t& mvSub,
	const D3D12_RESOURCE_DESC& mvDesc, bool wantShared, Frame& frame)
{
	if (depthResamplePass.failed || !cmdList || !depth ||
		depthSub.size.x == 0 || depthSub.size.y == 0 ||
		mvSub.size.x == 0 || mvSub.size.y == 0 ||
		mvDesc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || mvDesc.SampleDesc.Count != 1)
	{
		return false;
	}
	const DXGI_FORMAT depthFormat = HalfDepthViewFormat(depth->GetDesc().Format);
	if (depthFormat == DXGI_FORMAT_UNKNOWN || depthFormat == DXGI_FORMAT_R32_UINT) // the shader reads floats
		return false;

	if (!depthResamplePass.pipeline)
	{
		static constexpr const char kDepthResampleHlsl[] =
			"Texture2D<float> SrcDepth : register(t0);\n"
			"RWTexture2D<float> DstDepth : register(u0);\n"
			"cbuffer Params : register(b0) {\n"
			"    uint depthBaseX, depthBaseY, depthW, depthH;\n"
			"    uint mvBaseX, mvBaseY, mvW, mvH;\n"
			"};\n"
			"[numthreads(8, 8, 1)]\n"
			"void main(uint3 id : SV_DispatchThreadID) {\n"
			"    if (id.x >= mvW || id.y >= mvH) return;\n"
			"    uint sx = depthBaseX + min((id.x * depthW) / mvW, depthW - 1u);\n"
			"    uint sy = depthBaseY + min((id.y * depthH) / mvH, depthH - 1u);\n"
			"    DstDepth[uint2(mvBaseX + id.x, mvBaseY + id.y)] = SrcDepth.Load(int3(sx, sy, 0));\n"
			"}\n";
		ComPtr<ID3DBlob> csBlob;
		const void* csBytecode = nullptr;
		size_t csBytecodeLen = 0;
		const auto precompiled = hud_shaders::FindPrecompiledHudShader(
			kDepthResampleHlsl, sizeof(kDepthResampleHlsl) - 1, "main", "cs_5_0", 0);
		if (precompiled.bytes && precompiled.size > 0)
		{
			csBytecode = precompiled.bytes;
			csBytecodeLen = precompiled.size;
		}
		else
		{
			Log::Info("hud_shader {{\"entry\":\"main\",\"source\":\"fallback\",\"reason\":\"{}\"}}",
				precompiled.missReason ? precompiled.missReason : "missing");
			const D3DCompileFn compileFn = LoadSystemD3DCompile();
			if (!compileFn)
			{
				depthResamplePass.failed = true;
				return false;
			}
			ComPtr<ID3DBlob> errBlob;
			HRESULT hr = compileFn(kDepthResampleHlsl, sizeof(kDepthResampleHlsl) - 1, "DepthResample",
				nullptr, nullptr, "main", "cs_5_0", 0, 0, &csBlob, &errBlob);
			if (FAILED(hr) || !csBlob)
			{
				Log::Warn("Depth resample pass: shader compile failed ({:X})", static_cast<uint32_t>(hr));
				depthResamplePass.failed = true;
				return false;
			}
			csBytecode = csBlob->GetBufferPointer();
			csBytecodeLen = csBlob->GetBufferSize();
		}
		D3D12_DESCRIPTOR_RANGE ranges[2]{};
		ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
		ranges[0].NumDescriptors = 1;
		ranges[0].BaseShaderRegister = 0;
		ranges[0].OffsetInDescriptorsFromTableStart = 0;
		ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
		ranges[1].NumDescriptors = 1;
		ranges[1].BaseShaderRegister = 0;
		ranges[1].OffsetInDescriptorsFromTableStart = 1;

		D3D12_ROOT_PARAMETER rootParams[2]{};
		rootParams[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
		rootParams[0].Constants.ShaderRegister = 0;
		rootParams[0].Constants.Num32BitValues = 8;
		rootParams[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
		rootParams[1].DescriptorTable.NumDescriptorRanges = 2;
		rootParams[1].DescriptorTable.pDescriptorRanges = ranges;

		D3D12_ROOT_SIGNATURE_DESC rsDesc{};
		rsDesc.NumParameters = 2;
		rsDesc.pParameters = rootParams;
		ComPtr<ID3DBlob> sigBlob, rsErrBlob;
		HRESULT hr = D3D12SerializeRootSignature(&rsDesc, D3D_ROOT_SIGNATURE_VERSION_1, &sigBlob, &rsErrBlob);
		if (SUCCEEDED(hr) && sigBlob)
			hr = device->CreateRootSignature(0, sigBlob->GetBufferPointer(), sigBlob->GetBufferSize(), IID_PPV_ARGS(&depthResamplePass.rootSignature));
		const D3D12_DESCRIPTOR_HEAP_DESC heapDesc{
			D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, DepthResamplePass::Sets * 2,
			D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0
		};
		if (SUCCEEDED(hr))
			hr = device->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&depthResamplePass.heap));
		D3D12_COMPUTE_PIPELINE_STATE_DESC psoDesc{};
		psoDesc.pRootSignature = depthResamplePass.rootSignature.Get();
		psoDesc.CS = { csBytecode, csBytecodeLen };
		if (SUCCEEDED(hr))
			hr = stack_room::ComputePipeline(device, &psoDesc, IID_PPV_ARGS(&depthResamplePass.pipeline));
		if (FAILED(hr))
		{
			Log::Warn("Depth resample pass: pipeline creation failed ({:X})", static_cast<uint32_t>(hr));
			depthResamplePass.failed = true;
			return false;
		}
	}

	const uint32_t targetW = static_cast<uint32_t>(mvDesc.Width);
	const uint32_t targetH = mvDesc.Height;
	if (frame.depth)
	{
		const auto d = frame.depth->GetDesc();
		if (d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.Width != targetW || d.Height != targetH ||
			d.Format != DXGI_FORMAT_R32_FLOAT || d.MipLevels != 1 || d.SampleDesc.Count != 1 ||
			(d.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) == 0)
		{
			D3D12VulkanWmma::ForgetResource(frame.depth.Get());
			DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(frame.depth)));
		}
	}
	if (!frame.depth)
	{
		D3D12_HEAP_PROPERTIES hp{};
		hp.Type = D3D12_HEAP_TYPE_DEFAULT;
		D3D12_RESOURCE_DESC rd{};
		rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
		rd.Width = targetW;
		rd.Height = targetH;
		rd.DepthOrArraySize = 1;
		rd.MipLevels = 1;
		rd.Format = DXGI_FORMAT_R32_FLOAT;
		rd.SampleDesc.Count = 1;
		rd.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
		rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
		const D3D12_HEAP_FLAGS heapFlags = wantShared ? D3D12_HEAP_FLAG_SHARED : D3D12_HEAP_FLAG_NONE;
		if (FAILED(device->CreateCommittedResource(&hp, heapFlags, &rd, XeFGInputState, nullptr, IID_PPV_ARGS(&frame.depth))) || !frame.depth)
			return false;
		frame.depth->SetName(L"Depth copy");
	}

	const uint32_t increment = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	const uint32_t first = (depthResamplePass.next++ % DepthResamplePass::Sets) * 2u;
	auto cpu = depthResamplePass.heap->GetCPUDescriptorHandleForHeapStart();
	auto gpu = depthResamplePass.heap->GetGPUDescriptorHandleForHeapStart();
	cpu.ptr += static_cast<size_t>(first) * increment;
	gpu.ptr += static_cast<uint64_t>(first) * increment;

	D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc{};
	srvDesc.Format = depthFormat;
	srvDesc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
	srvDesc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
	srvDesc.Texture2D.MipLevels = 1;
	device->CreateShaderResourceView(depth, &srvDesc, cpu);
	cpu.ptr += increment;

	D3D12_UNORDERED_ACCESS_VIEW_DESC uavDesc{};
	uavDesc.Format = DXGI_FORMAT_R32_FLOAT;
	uavDesc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
	device->CreateUnorderedAccessView(frame.depth.Get(), nullptr, &uavDesc, cpu);

	const uint32_t constants[8] = {
		depthSub.base.x, depthSub.base.y, depthSub.size.x, depthSub.size.y,
		mvSub.base.x, mvSub.base.y, mvSub.size.x, mvSub.size.y
	};
	ID3D12DescriptorHeap* heaps[] = { depthResamplePass.heap.Get() };
	HalfBarrier(cmdList, depth, InputState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
	HalfBarrier(cmdList, frame.depth.Get(), XeFGInputState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	cmdList->SetDescriptorHeaps(1, heaps);
	cmdList->SetComputeRootSignature(depthResamplePass.rootSignature.Get());
	cmdList->SetPipelineState(depthResamplePass.pipeline.Get());
	cmdList->SetComputeRoot32BitConstants(0, 8, constants, 0);
	cmdList->SetComputeRootDescriptorTable(1, gpu);
	cmdList->Dispatch((mvSub.size.x + 7u) / 8u, (mvSub.size.y + 7u) / 8u, 1u);
	HalfBarrier(cmdList, depth, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, InputState);
	HalfBarrier(cmdList, frame.depth.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, XeFGInputState);
	return true;
}

bool FrameGenerator::CaptureHalf(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* depth, ID3D12Resource* mvecs,
	xefgd_2d_t result, const xefgd_resource_t& depthSub, const xefgd_resource_t& mvecSub, bool depthInverted, bool shared, Frame& frame)
{
	if (vkd3dInterop)
		return false;
	const DXGI_FORMAT depthFormat = HalfDepthViewFormat(depth->GetDesc().Format);
	const DXGI_FORMAT vectorFormat = HalfVectorViewFormat(mvecs->GetDesc().Format);
	if (depthFormat == DXGI_FORMAT_UNKNOWN || vectorFormat == DXGI_FORMAT_UNKNOWN)
		return false;

	auto& halfPass = HalfPassOf(depth);
	if (!halfPass.pipeline)
	{
		D3D12_COMPUTE_PIPELINE_STATE_DESC pipelineDesc{};
		pipelineDesc.CS = &halfPass == &halfUintPass ? D3D12_SHADER_BYTECODE{ HalfInputsUint, sizeof(HalfInputsUint) }
			: D3D12_SHADER_BYTECODE{ HalfInputs, sizeof(HalfInputs) };
		const D3D12_DESCRIPTOR_HEAP_DESC heapDesc{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, HalfPass::Sets * 4,
			D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 };

		HRESULT hr = device->CreateRootSignature(0, pipelineDesc.CS.pShaderBytecode, pipelineDesc.CS.BytecodeLength, IID_PPV_ARGS(&halfPass.rootSignature));
		pipelineDesc.pRootSignature = halfPass.rootSignature.Get();
		if (SUCCEEDED(hr))
			hr = device->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&halfPass.heap));
		if (SUCCEEDED(hr))
			hr = stack_room::ComputePipeline(device, &pipelineDesc, IID_PPV_ARGS(&halfPass.pipeline));
		if (FAILED(hr))
		{
			Log::Warn("Smaller depth and motion vectors: pass creation failed ({:X}), copying them as they are", static_cast<uint32_t>(hr));
			halfPass.failed = true;
			return false;
		}
	}

	if (!EnsureHalfTexture(device.Get(), frame.depth, result.x, result.y, DXGI_FORMAT_R32_FLOAT, shared, L"HalfDepth") ||
		!EnsureHalfTexture(device.Get(), frame.mvecs, result.x, result.y, DXGI_FORMAT_R16G16_FLOAT, shared, L"HalfMVecs"))
	{
		return false;
	}

	const uint32_t increment = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	const uint32_t first = (halfPass.next++ % HalfPass::Sets) * 4u;
	auto cpu = halfPass.heap->GetCPUDescriptorHandleForHeapStart();
	auto gpu = halfPass.heap->GetGPUDescriptorHandleForHeapStart();
	cpu.ptr += static_cast<size_t>(first) * increment;
	gpu.ptr += static_cast<uint64_t>(first) * increment;

	const auto makeView = [&](ID3D12Resource* resource, DXGI_FORMAT format, bool write) {
		if (write)
		{
			D3D12_UNORDERED_ACCESS_VIEW_DESC uavDesc{};
			uavDesc.Format = format;
			uavDesc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
			device->CreateUnorderedAccessView(resource, nullptr, &uavDesc, cpu);
		}
		else
		{
			D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc{};
			srvDesc.Format = format;
			srvDesc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
			srvDesc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
			srvDesc.Texture2D.MipLevels = 1;
			device->CreateShaderResourceView(resource, &srvDesc, cpu);
		}
		cpu.ptr += increment;
	};

	makeView(depth, depthFormat, false);
	makeView(mvecs, vectorFormat, false);
	makeView(frame.depth.Get(), DXGI_FORMAT_R32_FLOAT, true);
	makeView(frame.mvecs.Get(), DXGI_FORMAT_R16G16_FLOAT, true);

	const uint32_t constants[11] = {
		depthSub.base.x, depthSub.base.y, mvecSub.base.x, mvecSub.base.y,
		depthSub.size.x, depthSub.size.y, mvecSub.size.x, mvecSub.size.y,
		result.x, result.y, depthInverted ? 1u : 0u
	};
	ID3D12DescriptorHeap* heaps[] = { halfPass.heap.Get() };

	HalfBarrier(cmdList, depth, InputState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
	HalfBarrier(cmdList, mvecs, InputState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
	HalfBarrier(cmdList, frame.depth.Get(), XeFGInputState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	HalfBarrier(cmdList, frame.mvecs.Get(), XeFGInputState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	cmdList->SetDescriptorHeaps(1, heaps);
	cmdList->SetComputeRootSignature(halfPass.rootSignature.Get());
	cmdList->SetPipelineState(halfPass.pipeline.Get());
	cmdList->SetComputeRoot32BitConstants(0, static_cast<UINT>(std::size(constants)), constants, 0);
	cmdList->SetComputeRootDescriptorTable(1, gpu);
	cmdList->Dispatch((result.x + 7u) / 8u, (result.y + 7u) / 8u, 1u);
	HalfBarrier(cmdList, depth, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, InputState);
	HalfBarrier(cmdList, mvecs, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, InputState);
	HalfBarrier(cmdList, frame.depth.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, XeFGInputState);
	HalfBarrier(cmdList, frame.mvecs.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, XeFGInputState);
	return true;
}

bool FrameGenerator::CaptureRealFrame(ID3D12GraphicsCommandList* cmdList, const NGXParameter& params,
	ID3D12GraphicsCommandList* captureList, ID3D12Resource* batchedOutputReal,
	bool* outBatchedOutputRealDone)
{
	if (outBatchedOutputRealDone)
		*outBatchedOutputRealDone = false;
	static bool warnedCameraMotion = false;
	if (params.GetOr<uint32_t>("DLSSG.CameraMotionIncluded", 1) == 0 && !std::exchange(warnedCameraMotion, true))
		Log::Warn("DLSSG.CameraMotionIncluded is 0, the camera's motion is missing from the motion vectors");

	Plugin::ApplyBrokenHudlessQuirkOnce();

	auto backbuffer = params.GetOr<ID3D12Resource*>("DLSSG.Backbuffer", nullptr);
	const auto bbDesc = backbuffer->GetDesc();
	const auto backbufferFormat = TypedFormat(bbDesc.Format);
	auto rawHudless = params.GetOr<ID3D12Resource*>("DLSSG.HUDLess", nullptr);
	if (!rawHudless && !IsHdrFormat(backbufferFormat))
	{
		if (auto optiHudless = params.GetOr<ID3D12Resource*>("Opti.Hudless", nullptr);
			optiHudless && optiHudless != backbuffer)
		{
			rawHudless = optiHudless;
			static bool loggedOptiHudless = false;
			if (!std::exchange(loggedOptiHudless, true))
				Log::Info("UnityUpscalerBridge: using Opti.Hudless as HUD-less source (SDR)");
		}
	}
	// Neither the game nor OptiScaler has one: it may be in what the game drew
	if (rawHudless || vkd3dInterop)
		find_hudless::NotNeeded(rawHudless != nullptr);
	else
	{
		rawHudless = find_hudless::Find(device.Get(), backbuffer);
		find_hudless::Judge(captureList ? captureList : cmdList, backbuffer, BackbufferState);
	}
	if (!hudlessSteady.Use(rawHudless != nullptr))
		rawHudless = nullptr;
	const bool hudlessUiEnabled = Plugin::options.hudlessUi.load(std::memory_order_relaxed);
	const bool hideHudless = Plugin::options.debugHideHudless.load(std::memory_order_relaxed);
	auto hudless = (hudlessUiEnabled && !hideHudless) ? rawHudless : nullptr;
	auto depth = params.GetOr<ID3D12Resource*>("DLSSG.Depth", nullptr);
	auto mvecs = params.GetOr<ID3D12Resource*>("DLSSG.MVecs", nullptr);
	auto output = params.GetOr<ID3D12Resource*>("DLSSG.OutputInterpolated", nullptr);

	const int depthOverride = Plugin::options.depthInvertedOverride.load(std::memory_order_relaxed);
	const bool allowDepthInference = (depthOverride == 0);
	const bool depthInverted = ResolveEffectiveDepthInverted(
		params,
		XeFgEnabler::ApplyTriStateOverride(depthOverride, params.GetOr<uint32_t>("DLSSG.DepthInverted", 0) != 0),
		allowDepthInference,
		depthPolarityLatch);
	const bool mvecJittered = XeFgEnabler::ApplyTriStateOverride(
		Plugin::options.jitteredMvOverride.load(std::memory_order_relaxed),
		params.GetOr<uint32_t>("DLSSG.MvecJittered", 0) != 0);
	auto hudlessFormat = hudless ? TypedFormat(hudless->GetDesc().Format) : DXGI_FORMAT_UNKNOWN;

	// Guard against aliased or mismatched HUD-less textures (format class, size, MSAA, or subrect).
	bool hudlessFormatMismatch = false;
	if (hudless)
	{
		const auto hlDesc = hudless->GetDesc();
		const auto bbSubrect = Subrect(params, kBackbufferSubrect, backbuffer);
		const auto hlSubrect = Subrect(params, kHudlessSubrect, hudless);
		const bool baseMismatch = (hlSubrect.base.x != bbSubrect.base.x || hlSubrect.base.y != bbSubrect.base.y);
		const bool structuralBad =
			hlDesc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || hlDesc.SampleDesc.Count > 1 || baseMismatch;
		const auto hlClass = VulkanPolicy::ClassifyDxgiColorFormat(static_cast<uint32_t>(hudlessFormat), IsHdrFormat(hudlessFormat));
		const auto bbClass = VulkanPolicy::ClassifyDxgiColorFormat(static_cast<uint32_t>(backbufferFormat), IsHdrFormat(backbufferFormat));
		const auto mismatch = VulkanPolicy::CheckHudlessCompatibility(
			hlClass, static_cast<uint32_t>(hudlessFormat), hlSubrect.size.x, hlSubrect.size.y,
			bbClass, static_cast<uint32_t>(backbufferFormat), bbSubrect.size.x, bbSubrect.size.y);
		const bool sizeOrGeometryBad = structuralBad ||
			mismatch == VulkanPolicy::HudlessMismatchReason::Size ||
			mismatch == VulkanPolicy::HudlessMismatchReason::FormatClassAndSize;

		if (hudless == backbuffer)
		{
			static bool warnedHudlessAlias = false;
			if (!std::exchange(warnedHudlessAlias, true))
				Log::Warn("Ignoring HUD-less input because it aliases back buffer; falling back to UI Auto");
			hudless = nullptr;
			hudlessFormat = DXGI_FORMAT_UNKNOWN;
		}
		else if (sizeOrGeometryBad)
		{
			if (context && !context->hudlessMismatchLogged)
			{
				context->hudlessMismatchLogged = true;
				const char* reasonStr = (mismatch != VulkanPolicy::HudlessMismatchReason::None)
					? VulkanPolicy::HudlessMismatchReasonName(mismatch)
					: "geometry";
				Log::Warn("hudless_mismatch \"reason\":\"{}\",\"hudless\":\"{}x{} ({})\",\"backbuffer\":\"{}x{} ({})\"",
					reasonStr,
					hlSubrect.size.x, hlSubrect.size.y, FormatName(hudlessFormat),
					bbSubrect.size.x, bbSubrect.size.y, FormatName(backbufferFormat));
			}
			hudless = nullptr;
			hudlessFormat = DXGI_FORMAT_UNKNOWN;
		}
		else if (mismatch == VulkanPolicy::HudlessMismatchReason::FormatClass)
		{
			if (HudTierPass::IsToneMapMatchSupported(backbufferFormat))
			{
				hudlessFormatMismatch = true;
			}
			else
			{
				if (context && !context->hudlessMismatchLogged)
				{
					context->hudlessMismatchLogged = true;
					Log::Warn("hudless_mismatch \"reason\":\"format_class\",\"hudless\":\"{}x{} ({})\",\"backbuffer\":\"{}x{} ({})\"",
						hlSubrect.size.x, hlSubrect.size.y, FormatName(hudlessFormat),
						bbSubrect.size.x, bbSubrect.size.y, FormatName(backbufferFormat));
				}
				hudless = nullptr;
				hudlessFormat = DXGI_FORMAT_UNKNOWN;
			}
		}
	}

	Settings wanted;
	ID3D12Resource* const targetForDesc = output ? output : backbuffer;
	auto outputDesc = targetForDesc->GetDesc();
	wanted.width = (uint32_t)outputDesc.Width;
	wanted.height = outputDesc.Height;
	// Whether Cleaner UI can go by the game's picture without interface
	const auto isWhole = [&](const SubrectKeys& keys, ID3D12Resource* picture)
		{
			auto region = Subrect(params, keys, picture);
			region.pResource = picture;
			return xefg_optical_d3d12::IsCleanerUiPicture(region, wanted.width, wanted.height);
		};
	const bool hudlessWhole = !vkd3dInterop && hudless && !hudlessFormatMismatch && isWhole(kHudlessSubrect, hudless) && isWhole(kBackbufferSubrect, backbuffer);
	xefg_optical_d3d12::CleanerUiColors().SetAlone(onlyByHudless.Next(rawHudless != nullptr, hudlessWhole, params.GetOr<ID3D12Resource*>("DLSSG.HUDLess", nullptr) &&
		Plugin::HudlessFromNvngx(params.GetOr<void*>("DLSSG.ClipToPrevClip", nullptr), params.GetOr<void*>("DLSSG.PrevClipToClip", nullptr))));
	wanted.format = TypedFormat(outputDesc.Format);
	wanted.initFlags = (depthInverted ? XEFGD_INIT_FLAG_INVERTED_DEPTH : 0) |
		(mvecJittered ? XEFGD_INIT_FLAG_JITTERED_MV : 0);
	const int32_t curPath = static_cast<int32_t>(Plugin::options.path.load(std::memory_order_relaxed));
	if (loggedPath != -1 && curPath != loggedPath)
		portedModelInitFailed = false;
	wanted.model = vkd3dInterop ? MfgKernels::MfgModel : PickModel(device.Get());
	if (portedModelInitFailed && wanted.model != MfgKernels::Dp4aModel)
		wanted.model = MfgKernels::Dp4aModel;

	// 3-Tier Adaptive HUD Protection (Tier 3 Hybrid = Tone-Map Match + Static HUD Mask): poll readbacks & evaluate.
	const auto requestedHudMode = static_cast<HudTier::Mode>(
		std::clamp(Plugin::options.hudTierMode.load(std::memory_order_relaxed), 0, HudTier::kHudTierModeMax));
	const auto mvEdgeFixEnvMode = ReadMvEdgeFixMode();
	const bool needHudCompute = (requestedHudMode != HudTier::Mode::Off) ||
		Plugin::options.hudSplitCompare.load(std::memory_order_relaxed) ||
		(mvecJittered && wanted.model == MfgKernels::MfgModel) ||
		(mvEdgeFixEnvMode != MvEdgeFixPolicy::Mode::Off);
	bool hudComputeReady = false;
	if (!vkd3dInterop && needHudCompute)
	{
		const bool measureHudInit = !context || !hudTierPass.Available();
		const int64_t tHudStart = measureHudInit ? QpcNow() : 0;
		if (measureHudInit && hudPipelinesStartQpc == 0)
			hudPipelinesStartQpc = tHudStart;
		hudComputeReady = hudTierPass.EnsureInitialized(device.Get(), wanted.width, wanted.height);
		if (measureHudInit)
		{
			const int64_t tHudEnd = QpcNow();
			if (tHudEnd > tHudStart)
				hudPipelinesTicks += (tHudEnd - tHudStart);
		}
	}
	if (hudComputeReady && requestedHudMode != HudTier::Mode::Off)
	{
		float diffFrac = 0.0f;
		bool fromToneMatched = false;
		hudTierPass.LetGrainPass(Plugin::options.hudGrain.load(std::memory_order_relaxed));
		if (hudTierPass.PollDiffFraction(diffFrac, fromToneMatched))
			hudTierState.FeedHudDiffFraction(diffFrac, fromToneMatched, false, GetTickCount64());
		float staticFrac = 0.0f;
		if (hudTierPass.PollStaticFraction(staticFrac))
			hudTierState.FeedStaticHudFraction(staticFrac);
	}

	if (rawHudless && !hideHudless)
	{
		const auto hlDesc = rawHudless->GetDesc();
		if (hudTierState.NotifyHudlessSource(
			static_cast<uint64_t>(reinterpret_cast<uintptr_t>(rawHudless)),
			static_cast<uint32_t>(hlDesc.Width), hlDesc.Height, static_cast<uint32_t>(hlDesc.Format)))
		{
			static uint64_t sLastResetLogMs = 0;
			static uint32_t sResetCount = 0;
			++sResetCount;
			const uint64_t nowMs = GetTickCount64();
			if (sLastResetLogMs == 0 || (nowMs - sLastResetLogMs) >= 5000ull)
			{
				Log::Info("HUD protection: HUDLess source changed ({}x{}, DXGI_FORMAT {}); reset everHealthy latch (count={})",
					static_cast<uint32_t>(hlDesc.Width), hlDesc.Height, static_cast<uint32_t>(hlDesc.Format), sResetCount);
				sResetCount = 0;
				sLastResetLogMs = nowMs;
			}
		}
	}

	const bool tier4AutoOpt = Plugin::options.hudTier4Auto.load(std::memory_order_relaxed);
	// By the frame before: a game that gives its picture without the interface has no use for them
	if (!vkd3dInterop && hudDecision.wantsCleanerUi)
		xefg_optical_d3d12::EnsureCleanerUiPsosStarted();
	const auto optStatus = (!vkd3dInterop) ? xefg_optical_d3d12::GetStatus() : xefg_optical_d3d12::Status{};
	const bool cleanerUiFrozen = !vkd3dInterop && xefg_measure::IsMeasuringOnRoute(xefg_measure::Route::DlssgD3D12);
	const uint64_t hudNowMs = GetTickCount64();
	cleanerUiRealPair = OpticalD3d12Policy::NextHudPair(cleanerUiRealPair, false);
	if (!vkd3dInterop)
	{
		xefg_optical_d3d12::CleanerUiStatsSample statsSample{};
		while (xefg_optical_d3d12::ConsumeCleanerUiStats(statsSample))
		{
			hudTierState.FeedCleanerUiStats(
				statsSample.hudTiles, statsSample.dragTiles, statsSample.totalTiles,
				statsSample.movingTiles, statsSample.layerTiles,
				statsSample.consecutivePair, optStatus.cleanerUiUsable, cleanerUiFrozen, hudNowMs, tier4AutoOpt);
		}
	}

	HudTier::Inputs hudInputs{};
	hudInputs.mode = requestedHudMode;
	hudInputs.hudlessUiEnabled = hudlessUiEnabled;
	hudInputs.hasGameHudless = !hideHudless && rawHudless != nullptr;
	hudInputs.hudlessStructurallyValid = hudless != nullptr && !hudlessFormatMismatch;
	hudInputs.hudlessFormatMismatch = hudless != nullptr && hudlessFormatMismatch;
	hudInputs.hasSeparateUiPlane = false;
	hudInputs.gpuComputeAvailable = hudComputeReady;
	hudInputs.toneMapMatchAvailable = hudComputeReady && HudTierPass::IsToneMapMatchSupported(backbufferFormat);
	hudInputs.hudAlpha = hudComputeReady && Plugin::options.hudAlphaComposite.load(std::memory_order_relaxed) && hudTierPass.CanBlendAlpha(backbufferFormat);
	hudInputs.preferNativeForWmma = UseWmmaBridge(wanted.model, D3D12VulkanWmma::Active() || D3D12VulkanWmma::NeedsRecovery());
	hudInputs.cleanerUiUsable = !vkd3dInterop && optStatus.cleanerUiUsable;
	hudInputs.cleanerUiReason = (!vkd3dInterop && !optStatus.cleanerUiReason.empty()) ? optStatus.cleanerUiReason.c_str() : "unavailable";
	if (Plugin::options.debugLines.load(std::memory_order_relaxed)) // drawn by XeFG's own last pass, which Cleaner UI replaces (Valarck's v25)
	{
		hudInputs.cleanerUiUsable = false;
		hudInputs.cleanerUiReason = "debug_lines";
	}
	hudInputs.tier4AutoEnabled = tier4AutoOpt;
	hudInputs.cleanerUiFirst = tier4AutoOpt;
	hudInputs.cleanerUiByImage = hudlessWhole && optStatus.cleanerUiByPicture;
	hudInputs.cleanerUiJudges = optStatus.cleanerUiJudges;
	hudInputs.cleanerUiFrozen = cleanerUiFrozen;
	hudDecision = hudTierState.Evaluate(hudInputs);
	if (!vkd3dInterop)
		xefg_optical_d3d12::SetCleanerUiNeedsComposition(hudDecision.wantsCleanerUi);

	if (!hasLoggedHudTier || hudDecision.activeTier != loggedHudTier)
	{
		hasLoggedHudTier = true;
		loggedHudTier = hudDecision.activeTier;
		Log::Info("HUD protection tier: {} (reason: {}, diff={:.2f}%, static={:.2f}%)",
			HudTier::ActiveTierShortName(hudDecision.activeTier), hudDecision.reason,
			hudTierState.LastDiffFraction() * 100.0f, hudTierState.LastStaticFraction() * 100.0f);
	}
	{
		if (hudTierState.ConsumeRecovered())
			Log::Info("hud_tier \"state\":\"recovered\",\"diff\":{:.4f}", hudTierState.LastDiffFraction());
		LogPendingHudOverlayExit();
		const bool nowOverlay = hudTierState.IsInOverlay();
		if (nowOverlay && !loggedHudOverlay)
		{
			bool canSub = false;
			if (hudDecision.substituteBackbufferForHudless && backbuffer && hudless)
			{
				const auto bbDesc = backbuffer->GetDesc();
				const auto hlDesc = hudless->GetDesc();
				const bool stateCompat =
					bbDesc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D &&
					hlDesc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D &&
					bbDesc.SampleDesc.Count == hlDesc.SampleDesc.Count;
				canSub = HudTier::CanSubstituteBackbufferForHudless(
					true, static_cast<uint32_t>(bbDesc.Width), bbDesc.Height, static_cast<uint32_t>(bbDesc.Format),
					true, static_cast<uint32_t>(hlDesc.Width), hlDesc.Height, static_cast<uint32_t>(hlDesc.Format),
					stateCompat);
			}
			loggedHudOverlayBackbuffer = canSub;
			if (canSub)
				Log::Info("hud_tier \"state\":\"overlay\",\"diff\":{:.4f},\"hudless\":\"backbuffer\"", hudTierState.LastDiffFraction());
			else
				Log::Info("hud_tier \"state\":\"overlay\",\"diff\":{:.4f},\"hudless\":\"kept\",\"reason\":\"format_mismatch\"", hudTierState.LastDiffFraction());
		}
		loggedHudOverlay = nowOverlay;
		if (!nowOverlay)
			loggedHudOverlayBackbuffer = false;
	}

	// Only keep HUD-less capture when Tier 1 Native, Tier 2 Diff-Composite, Tier 4 Tone-Map Match, Cleaner UI by it, or diff-guard needs it.
	if (!hudDecision.useXeFgNativeUi && !hudDecision.useHudlessAsSceneSource && !hudDecision.runHudDiffGuard && !hudDecision.runToneMapMatch &&
		!hudDecision.cleanerUiByImage && !(hudlessWhole && hudlessMatch.Busy()))
	{
		hudless = nullptr;
		hudlessFormat = DXGI_FORMAT_UNKNOWN;
	}

	wanted.uiMode = hudDecision.useXeFgNativeUi ? XEFGD_UI_MODE_BACKBUFFER_HUDLESS : XEFGD_UI_MODE_AUTO;

	// XMX Port / CUDA / WMMA (model 16) payload omits JitteredMV reconstruction shader variants (e.g. 35112441167526893749578).
	// Unjitter motion vectors in-place on our private single-sampled UAV mvecs copy and clear XEFGD_INIT_FLAG_JITTERED_MV.
	// If the motion vector resource cannot be unjittered safely, fall back to DP4a (model 18) with JITTERED_MV intact.
	if (mvecJittered && wanted.model == MfgKernels::MfgModel)
	{
		const auto mvDesc = mvecs ? mvecs->GetDesc() : D3D12_RESOURCE_DESC{};
		const bool canUnjitter = hudComputeReady && mvecs &&
			mvDesc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D &&
			mvDesc.SampleDesc.Count == 1 &&
			(mvDesc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) == 0 &&
			hudTierPass.CanUnjitterMotionVectors(mvDesc.Format);
		if (canUnjitter)
		{
			wanted.initFlags &= ~XEFGD_INIT_FLAG_JITTERED_MV;
			wanted.softwareUnjitterMvecs = true;
		}
		else
		{
			wanted.model = MfgKernels::Dp4aModel;
		}
	}

	// Switching between the D3D12->Vulkan WMMA bridge and native D3D12 paths (e.g. WMMA <-> XMX Port) must
	// recreate the context so ResetContext() drains the Vulkan queue and DeferredDestroy retires shared textures
	// after ActiveGpuSignals() complete, avoiding vkd3d_queue hangs/page faults from in-place shared texture swaps.
	wanted.useWmmaBridge = !vkd3dInterop && VulkanPolicy::ShouldUseWmmaBridgeForSettings(
		UseWmmaBridge(wanted.model, D3D12VulkanWmma::WantsSharedTextures()), D3D12VulkanWmma::WantsSharedTextures());

	// Opt-in MV edge pre-pass (v17r77, XEFG_MV_EDGE_FIX=1|2): evaluated once per context using clamped subrect sizes.
	MvEdgeFixPolicy::ActivationDecision mvEdgeFixDecision{};
	if (mvEdgeFixEnvMode != MvEdgeFixPolicy::Mode::Off)
	{
		const auto mvDesc = mvecs ? mvecs->GetDesc() : D3D12_RESOURCE_DESC{};
		auto depthCopyDesc = depth ? depth->GetDesc() : D3D12_RESOURCE_DESC{};
		if (depth)
			MakeReadableDepth(depthCopyDesc);
		xefgd_resource_t checkDepthSub = Subrect(params, kDepthSubrect, depth);
		xefgd_resource_t checkMvSub = Subrect(params, kMVecsSubrect, mvecs);
		if (!GetUpstreamParityFlags().noInputClamp)
		{
			(void)XeFgEnabler::ClampSharedDepthMotionSize(
				checkDepthSub.size.x, checkDepthSub.size.y, checkMvSub.size.x, checkMvSub.size.y);
		}
		MvEdgeFixPolicy::ActivationInputs mvEdgeIn{};
		mvEdgeIn.mode = mvEdgeFixEnvMode;
		mvEdgeIn.hudComputeReady = hudComputeReady;
		mvEdgeIn.wantShared = UseWmmaBridge(wanted.model, D3D12VulkanWmma::WantsSharedTextures());
		mvEdgeIn.mvResourceValid = mvecs != nullptr &&
			mvDesc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D &&
			mvDesc.SampleDesc.Count == 1 &&
			(mvDesc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) == 0;
		mvEdgeIn.depthResourceValid = depth != nullptr &&
			depthCopyDesc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D &&
			depthCopyDesc.SampleDesc.Count == 1;
		mvEdgeIn.mvFormatSupported = hudComputeReady && hudTierPass.IsMvEdgeFixMvFormatSupported(mvDesc.Format);
		mvEdgeIn.depthFormatSupported = HudTierPass::MvEdgeFixDepthSrvFormat(depthCopyDesc.Format) != DXGI_FORMAT_UNKNOWN;
		mvEdgeIn.shaderReady = hudComputeReady && hudTierPass.IsMvEdgeFixShaderReady(mvDesc.Format);
		mvEdgeIn.mvSubrectW = checkMvSub.size.x;
		mvEdgeIn.mvSubrectH = checkMvSub.size.y;
		mvEdgeIn.depthSubrectW = checkDepthSub.size.x;
		mvEdgeIn.depthSubrectH = checkDepthSub.size.y;
		mvEdgeFixDecision = MvEdgeFixPolicy::EvaluateActivation(mvEdgeIn);
		wanted.mvEdgeFixActive = mvEdgeFixDecision.active;
	}

	// XMX Port and CUDA share model 16 on native D3D12 without a context change; WMMA toggles wanted.useWmmaBridge above.
	// Log the switch, and say whether it took effect below
	const auto path = EffectiveD3D12Path(Plugin::xmxSupport.load(std::memory_order_relaxed) == Plugin::XmxSupport::Supported);
	const bool dp4aLatched = (path == Plugin::Path::Dp4aPerformance) && xefg_dp4a_perf::IsLatchedOff();
	const bool dp4aFellBack = (path == Plugin::Path::Dp4aPerformance) && xefg_dp4a_perf::IsFallenBack();
	const int32_t dp4aDegradedState = dp4aLatched ? 1 : (dp4aFellBack ? 2 : 0);
	const bool pathChanged = (int32_t)path != loggedPath || dp4aDegradedState != loggedDp4aDegradedState;

	if (pathChanged)
	{
		loggedPath = (int32_t)path;
		loggedDp4aDegradedState = dp4aDegradedState;
		const auto displayPath = xefg_dp4a_perf::FormatNetworkPathLogName(
			Plugin::PathName(path), static_cast<int32_t>(path), dp4aLatched, dp4aFellBack);
		Log::Info("Network path: {}, model {}", displayPath, wanted.model);

		// A switch can retry a context that failed to start
		createFailed = false;
	}

	auto logFormatTransition = [&]() {
		// Logged whenever the formats change, they decide whether XeFG's HDR path can work at all: HDR10 is
		// R10G10B10A2_UNORM, scRGB is FP16 and unsupported, and the HDR inputs must all share one format
		const auto describe = [](const char* name, DXGI_FORMAT format)
			{
				if (format == DXGI_FORMAT_UNKNOWN)
					return std::format("{}: none", name);

				return std::format("{}: {} ({}, {})", name, FormatName(format), (uint32_t)format, HdrDescription(format));
			};

		Log::Info("HDR formats, {}; {}; {}", describe("back buffer", backbufferFormat), describe("HUD-less", hudlessFormat),
			describe("output", wanted.format));

		if (backbufferFormat == DXGI_FORMAT_R16G16B16A16_FLOAT)
			Log::Warn("16-bit HDR (scRGB) couldn't be converted for XeFG, which doesn't take it. Use HDR10 or turn HDR off, "
				"otherwise frame generation can fail or show wrong colors");
		else if (hudlessFormat != DXGI_FORMAT_UNKNOWN && hudlessFormat != backbufferFormat)
			Log::Warn("HUD-less color is {}, but the back buffer is {}, XeFG's HDR path needs every input in the same "
				"HDR10 format", FormatName(hudlessFormat), FormatName(backbufferFormat));

		if (wanted.softwareUnjitterMvecs && !settings.softwareUnjitterMvecs)
			Log::Info("XMX Port: software motion-vector unjitter active (clearing XEFGD_INIT_FLAG_JITTERED_MV for model 16)");
	};

	auto teardownContextForReplacement = [&](bool wasUsingWmmaBridge) {
		if (!context)
			return;
		if (wasUsingWmmaBridge)
		{
			// Proactively evict shared texture imports from the WMMA bridge before ResetContext()
			// drains and retires them, rather than waiting for deferred ~Context().
			for (auto& out : context->outputs)
				D3D12VulkanWmma::ForgetResource(out.Get());
			for (auto& f : context->frames)
			{
				D3D12VulkanWmma::ForgetResource(f.backbuffer.Get());
				D3D12VulkanWmma::ForgetResource(f.hudless.Get());
				D3D12VulkanWmma::ForgetResource(f.depth.Get());
				D3D12VulkanWmma::ForgetResource(f.spareDepth.Get());
				D3D12VulkanWmma::ForgetResource(f.mvecs.Get());
				D3D12VulkanWmma::ForgetResource(f.spareMotion.Get());
			}
		}
		// Reset global WMMA/CUDA context state now under the ownership lock (before new context creation)
		// so the old context's deferred destructor never races with or wipes the new active bridge/cache.
		DropParkedContext("route_changed");
		ContextOwner().ResetBeforeReplacement(context->generation, []() noexcept {
			D3D12VulkanWmma::ResetContext();
			xefg_cuda::InvalidateCache();
		});
		context->retiredForReplacement = true;
		DeferredDestroy::Add(std::move(context), /*heavy=*/true, ActiveGpuSignals());
	};

	// Two-phase non-blocking WMMA exit (v17r12): wait for D3D12/Vulkan quiescence before tearing down.
	if (wmmaExitPending)
	{
		if (wanted.useWmmaBridge || !context)
		{
			Log::Info("WMMA exit cancelled (switched back to WMMA or context gone); resetting exit wait state");
			// Captures were skipped while waiting, so the last captured frame is stale: never pair it with the next one.
			if (context)
			{
				for (auto& f : context->frames)
					f.valid = false;
				context->pairValid = false;
				context->ClearMfgDirectPair();
			}
			wmmaExitPending = false;
			exitWaitFrames = 0;
			exitWaitStartMs = 0;
			wmmaExitDiagRemaining = 0;
		}
		else
		{
			++exitWaitFrames;
			const uint64_t elapsedMs = GetTickCount64() - exitWaitStartMs;
			D3D12VulkanWmma::QuiescentDiag diag{};
			const bool quiescent = D3D12VulkanWmma::IsQuiescent(&diag);
			const auto action = VulkanPolicy::EvaluateWmmaExitWait(exitWaitFrames, elapsedMs, quiescent);
			if (action == VulkanPolicy::WmmaExitWaitAction::Wait)
				return false;

			if (action == VulkanPolicy::WmmaExitWaitAction::ProceedTimeout)
			{
				Log::Warn("WMMA exit wait timed out after {} ms (exitWaitFrames={}): d3d12_completed={}, last_signaled={}, pending={}, busy_rings={}, busy_parked={}, lock_contended={}, stale_fallbacks={}; proceeding with teardown",
					elapsedMs, exitWaitFrames, diag.d3d12Completed, diag.lastSignaledBridgeFence,
					diag.pendingCount, diag.busyRingSlots, diag.busyParkedAllocs,
					diag.lockContended ? "true" : "false", diag.staleFallbackBatches);
			}
			else
			{
				Log::Info("WMMA exit quiescent after {} ms (exitWaitFrames={}): d3d12_completed={}, last_signaled={}, pending={}, stale_fallbacks={}",
					elapsedMs, exitWaitFrames, diag.d3d12Completed, diag.lastSignaledBridgeFence,
					diag.pendingCount, diag.staleFallbackBatches);
			}

			wmmaExitPending = false;
			exitWaitFrames = 0;
			exitWaitStartMs = 0;
			logFormatTransition();
			settings = wanted;
			createFailed = false;
			teardownContextForReplacement(/*wasUsingWmmaBridge=*/true);
			createDelayFrames = VulkanPolicy::WmmaExitCreateDelayFrames(true, false);
			Log::Info("Deferring XeFG context creation after WMMA teardown: skipping teardown frame + createDelayFrames={} ({} total frame(s) skipped)",
				createDelayFrames, createDelayFrames + 1u);
			// Do not decrement createDelayFrames on the teardown frame itself.
			return false;
		}
	}

	if (wanted != settings)
	{
		const bool wasUsingWmmaBridge = settings.useWmmaBridge || (context && context->sharedTexturesMode);
		static const bool sWmmaExitSync = []() noexcept {
			wchar_t buf[16]{};
			const DWORD len = GetEnvironmentVariableW(L"XEFG_WMMA_EXIT_SYNC", buf, static_cast<DWORD>(std::size(buf)));
			return len > 0 && len < std::size(buf) && VulkanPolicy::IsOnWord(std::wstring_view(buf, len));
		}();
		const bool leavingWmmaBridge = context && wasUsingWmmaBridge && !wanted.useWmmaBridge;
		if (context && VulkanPolicy::WmmaExitWaitFrames(wasUsingWmmaBridge, wanted.useWmmaBridge, sWmmaExitSync) > 0u)
		{
			wmmaExitPending = true;
			exitWaitFrames = 0;
			exitWaitStartMs = GetTickCount64();
			wmmaExitDiagRemaining = VulkanPolicy::kWmmaExitDiagTraceFrames;
			D3D12VulkanWmma::QuiescentDiag diag{};
			D3D12VulkanWmma::IsQuiescent(&diag);
			Log::Info("WMMA exit phase 1: waiting for GPU quiescence (min exitWaitFrames={}, timeout={} ms; d3d12_completed={}, last_signaled={}, pending={}, busy_rings={}, busy_parked={}, lock_contended={})",
				VulkanPolicy::kWmmaExitMinWaitFrames, VulkanPolicy::kWmmaExitTimeoutMs,
				diag.d3d12Completed, diag.lastSignaledBridgeFence, diag.pendingCount,
				diag.busyRingSlots, diag.busyParkedAllocs, diag.lockContended ? "true" : "false");
			D3D12VulkanWmma::LogPendingBatches("wmma_exit_phase1");
			return false;
		}

		logFormatTransition();
		settings = wanted;
		createFailed = false;
		createDelayFrames = VulkanPolicy::WmmaExitCreateDelayFrames(wasUsingWmmaBridge, wanted.useWmmaBridge);
		if (leavingWmmaBridge && sWmmaExitSync)
		{
			wmmaExitDiagRemaining = VulkanPolicy::kWmmaExitDiagTraceFrames;
			D3D12VulkanWmma::QuiescentDiag diag{};
			D3D12VulkanWmma::IsQuiescent(&diag);
			Log::Info("WMMA exit sync mode (XEFG_WMMA_EXIT_SYNC=1): bypassing phase-1 wait -> immediate teardown + ResetContext (createDelayFrames={}, d3d12_completed={}, last_signaled={}, pending={}, busy_rings={}, busy_parked={})",
				createDelayFrames, diag.d3d12Completed, diag.lastSignaledBridgeFence,
				diag.pendingCount, diag.busyRingSlots, diag.busyParkedAllocs);
			D3D12VulkanWmma::LogPendingBatches("wmma_exit_sync");
		}
		if (context)
		{
			teardownContextForReplacement(wasUsingWmmaBridge);
			if (createDelayFrames > 0u)
			{
				Log::Info("Deferring XeFG context creation after WMMA teardown: skipping teardown frame + createDelayFrames={} ({} total frame(s) skipped)",
					createDelayFrames, createDelayFrames + 1u);
				return false;
			}
		}
	}

	if (!IsSupportedXeFGColorFormat(settings.format) || !IsSupportedXeFGColorFormat(backbufferFormat) ||
		settings.width == 0 || settings.height == 0)
	{
		createFailed = true;
		return false;
	}

	if (!context && !createFailed && createDelayFrames > 0u)
	{
		--createDelayFrames;
		return false;
	}

	if (!context && !createFailed)
		createFailed = !CreateContextWithRoom();

	if (!context)
		return false;

	bool wmmaLiveEnabled = UseWmma(settings.model);
	if (wmmaLiveEnabled && xefg_wmma::IsNvidiaLinAlgDeferred())
		wmmaLiveEnabled = stack_room::Do("the switch to cooperative vectors", [this] { return EnsureNvidiaLinAlgReadyTimed(device.Get(), /*onLiveSwitch=*/true); });
	xefg_cuda::SetEnabled(UseCuda(settings.model));
	xefg_wmma::SetEnabled(wmmaLiveEnabled);
	const bool debugLines = Plugin::options.debugLines.load(std::memory_order_relaxed);
	static std::atomic<int> sLastDebugLines{ -1 };
	if (sLastDebugLines.exchange(debugLines ? 1 : 0, std::memory_order_relaxed) != (debugLines ? 1 : 0))
		XeFG::SetDebugLines(debugLines);
	xefg_optical_d3d12::SetDebugLines(debugLines);

	// After CreateContext: before it, the route has not been installed yet
	if (pathChanged && path == Plugin::Path::Cuda)
	{
		const auto route = xefg_cuda::Snapshot();

		if (route.state != xefg_cuda::State::Active)
			Log::Warn("CUDA path selected, but the tensor-core route is unavailable ({}), the DXIL port runs instead",
				route.reason.empty() ? std::string("not installed") : route.reason);
	}
	else if (pathChanged && path == Plugin::Path::Wmma)
	{
		const auto route = xefg_wmma::Snapshot();

		if (route.state != xefg_wmma::State::Active)
		{
			Log::Warn("WMMA path selected, but the WMMA INT8 route is unavailable ({}; GPU: {}, vendor 0x{:04X}, device 0x{:04X}, source: {}, DXGI spoofed: {}), stock D3D12 DXIL runs instead",
				route.reason.empty() ? std::string("not installed") : route.reason,
				route.gpuName.empty() ? std::string("unknown") : route.gpuName,
				route.vendorId, route.deviceId,
				route.probeSource.empty() ? std::string("none") : route.probeSource,
				route.dxgiSpoofed ? "true" : "false");
		}
		else
		{
			const auto backend = ActiveWmmaBackend(settings.model, D3D12VulkanWmma::Active() || D3D12VulkanWmma::WantsSharedTextures());
			const bool coopMat = VulkanPolicy::WmmaBackendUsesCoopMatrix(backend);
			const char* backendLabel =
				(backend == VulkanPolicy::WmmaD3D12Backend::NativeWmma) ? "D3D12 native primary"
				: (backend == VulkanPolicy::WmmaD3D12Backend::VulkanBridge) ? "Vulkan bridge fallback"
				: (backend == VulkanPolicy::WmmaD3D12Backend::Dot4)
					? (xefg_wmma::Rdna2DefaultStockActive() ? "stock (rdna2_default; XEFG_RDNA2_DOT4=1 to enable dot4)" : "D3D12 DP4a / dot4")
				: "stock D3D12 DXIL fallback";
			Log::Info("WMMA path active on {} (0x{:04X}): backend={}, cooperative matrix cores: {}",
				route.gpuName.empty() ? std::string("unknown") : route.gpuName,
				route.deviceId, backendLabel, coopMat ? "YES" : "NO");
		}
	}
	else if (pathChanged && !UseWmma(settings.model))
	{
		const auto route = xefg_wmma::Snapshot();
		if (route.vendorId == 0x1002)
		{
			if (route.state != xefg_wmma::State::Active)
			{
				Log::Info("WMMA not selected on AMD GPU {} (0x{:04X}): route unavailable ({}, WaveMMA tier {}, source: {})",
					route.gpuName.empty() ? std::string("unknown") : route.gpuName, route.deviceId,
					route.reason.empty() ? std::string("not installed") : route.reason,
					route.waveMmaTier, route.probeSource.empty() ? std::string("none") : route.probeSource);
			}
			else if (settings.model != MfgKernels::MfgModel)
			{
				Log::Info("WMMA not selected on AMD GPU {} (0x{:04X}): active model is {} (requires ported model {})",
					route.gpuName.empty() ? std::string("unknown") : route.gpuName, route.deviceId,
					settings.model, MfgKernels::MfgModel);
			}
			else
			{
				Log::Info("WMMA available on AMD GPU {} (0x{:04X}) but not active because Network path is '{}' (running stock D3D12 DXIL; switch to WMMA to enable)",
					route.gpuName.empty() ? std::string("unknown") : route.gpuName, route.deviceId, Plugin::PathName(path));
			}
		}
	}

	if (pathChanged && (UseCuda(settings.model) || UseWmma(settings.model)))
	{
		routeLaunches = UseWmma(settings.model) ? xefg_wmma::Snapshot().launches : xefg_cuda::Snapshot().launches;
		routeFrames = 0;
		routeReported = false;
		lastExecRoute = ActiveExecRoute::None;
		currentExecRoute = ActiveExecRoute::None;
		currentExecRouteReason = "";
	}

	const bool wantShared = UseWmmaBridge(settings.model, D3D12VulkanWmma::WantsSharedTextures());
	const bool wmmaReadyRefresh = wantShared && context->wmmaFallbackTouchedShared && D3D12VulkanWmma::ContextReady();
	if (context->sharedTexturesMode != wantShared || wmmaReadyRefresh)
	{
		// v17r54: ON by default (verified 6/6 clean switches on Hell is Us); set XEFG_WMMA_KEEP_PREREFRESH=0 to disable.
		static const bool sWmmaKeepPreRefresh = []() noexcept {
			wchar_t buf[16]{};
			const DWORD len = GetEnvironmentVariableW(L"XEFG_WMMA_KEEP_PREREFRESH", buf, static_cast<DWORD>(std::size(buf)));
			if (len == 0 || len >= std::size(buf))
				return true;
			return !VulkanPolicy::IsOffWord(std::wstring_view(buf, len));
		}();
		const bool keepPreRefresh = wmmaReadyRefresh && sWmmaKeepPreRefresh;
		Log::Info("Releasing input copies and outputs (shared {} -> {}, refresh {}, keep_prerefresh {}), next textures from #{}",
			context->sharedTexturesMode, wantShared, wmmaReadyRefresh, keepPreRefresh, gTextureSeq.load(std::memory_order_relaxed) + 1);
		const auto signals = keepPreRefresh ? std::vector<std::shared_ptr<DeferredDestroy::FenceSignal>>{} : ActiveGpuSignals();
		auto releaseTex = [&](ComPtr<ID3D12Resource>& res) {
			if (res)
			{
				D3D12VulkanWmma::ForgetResource(res.Get());
				if (keepPreRefresh)
					context->pinnedPreRefresh.push_back(std::move(res));
				else
					DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(res)), /*heavy=*/false, signals);
			}
		};
		for (auto& out : context->outputs)
			releaseTex(out);
		for (auto& f : context->frames)
		{
			releaseTex(f.backbuffer);
			releaseTex(f.hudless);
			f.matchedHudless = nullptr;
			releaseTex(f.depth);
			releaseTex(f.spareDepth);
			releaseTex(f.depthScratch);
			releaseTex(f.mvecs);
			releaseTex(f.spareMotion);
			f.valid = false;
		}
		context->pairValid = false;
		context->ClearMfgDirectPair();
		context->batchGeneratedThrough = 0;
		context->sharedTexturesMode = wantShared;
		context->wmmaFallbackTouchedShared = false;
		if (wmmaReadyRefresh)
		{
			if (keepPreRefresh)
				Log::Info("WMMA Vulkan bridge ready: refreshed shared textures (pinned {} pre-refresh textures until context teardown)",
					context->pinnedPreRefresh.size());
			else
				Log::Info("WMMA Vulkan bridge ready: refreshed shared textures cleanly after D3D12 init fallback");
		}
	}

	context->AdvanceSlot();
	auto& frame = context->frames[context->current];
	auto& previous = context->frames[context->PrevIndex()];
	// P0: record all game-resource reads onto OptiScaler.DLSSG.CaptureList when provided.
	ID3D12GraphicsCommandList* const copyCmdList = captureList ? captureList : cmdList;

	const xefgd_resource_t preBbSub = Subrect(params, kBackbufferSubrect, backbuffer);
	const xefgd_resource_t preDepthSub = Subrect(params, kDepthSubrect, depth);
	const xefgd_resource_t preMvSub = Subrect(params, kMVecsSubrect, mvecs);
	const bool isCudaRoute = UseCuda(settings.model);
	const bool paddedSplatOnRoute = vkd3dInterop ? Vkd3dInterop::CanPadSplat(device.Get()) : !wantShared && (context->passes ? XmxPassesWanted() && context->passes->CanPad()
		: xefg_wmma::PaddedSplatReadyFor(settings.model));
	const auto rawSplatPadOverride = xefg_splat_policy::ReadSplatPadOverride();
	auto splatPadOverride = rawSplatPadOverride;
	const bool needMvecsUav = settings.softwareUnjitterMvecs || settings.mvEdgeFixActive;
	const bool halfRequested = Plugin::options.halfInputs.load(std::memory_order_relaxed) && !vkd3dInterop;
	if (settings.model == MfgKernels::Dp4aModel)
	{
		const auto capEffPath = EffectiveD3D12Path(Plugin::xmxSupport.load(std::memory_order_relaxed) == Plugin::XmxSupport::Supported);
		const auto capRuntimePath = (capEffPath == Plugin::Path::Dp4aPerformance && xefg_dp4a_perf::IsDegradedToFallback())
			? Plugin::Path::Fallback
			: capEffPath;
		// Faster motion splat writes no padding, and half inputs need it. They save about a tenth of the time at the output's own size, so where they can run it gives way:
		// it doesn't take a frame whose splat is padded
		const bool halfRuns = halfRequested && !wantShared && !needMvecsUav && HalfUsable(depth, mvecs, preBbSub, preDepthSub, preMvSub) &&
			xefg_splat_policy::ResolveHalfInputsAndPadSplat(preBbSub.size.x, preBbSub.size.y, preDepthSub.size.x, preDepthSub.size.y,
				preMvSub.size.x, preMvSub.size.y, true, paddedSplatOnRoute, rawSplatPadOverride).runHalfInputs;
		const auto capFeat = xefg_dp4a_perf::ResolveDp4aFeatures({
			static_cast<int32_t>(capRuntimePath),
			Plugin::options.shareFlows.load(std::memory_order_relaxed),
			Plugin::options.shareFlowsExplicit.load(std::memory_order_relaxed),
			static_cast<int8_t>(rawSplatPadOverride),
			capRuntimePath != capEffPath,
			!halfRuns && xefg_optical_d3d12::WantsColumnSplat()
		});
		if (!capFeat.allowPaddedSplat)
			splatPadOverride = xefg_splat_policy::SplatPadOverride::ForceOff;
	}
	const auto halfDecision = xefg_splat_policy::ResolveHalfInputsAndPadSplat(
		preBbSub.size.x, preBbSub.size.y,
		preDepthSub.size.x, preDepthSub.size.y,
		preMvSub.size.x, preMvSub.size.y,
		halfRequested, paddedSplatOnRoute, splatPadOverride);
	if (halfDecision.deniedNoPaddedSplat)
	{
		// Keep the user's choice: the padded splat PSO can become ready a few frames after the first capture
		// (XeFG creates its pipelines lazily), so this frame just runs full-res inputs. Logged once.
		static std::atomic<bool> loggedNoPaddedSplat{false};
		if (!loggedNoPaddedSplat.exchange(true, std::memory_order_relaxed))
			Log::Info("half_inputs \"no_padded_splat\"");
	}
	const bool canCaptureHalf = halfDecision.runHalfInputs && !wantShared && !needMvecsUav &&
		HalfUsable(depth, mvecs, preBbSub, preDepthSub, preMvSub);
	Plugin::halfInputsUsable.store(halfDecision.halfUsable && paddedSplatOnRoute && !wantShared && !needMvecsUav && !vkd3dInterop,
		std::memory_order_relaxed);

	// Depth and motion vectors of different sizes, as an upscaler's depth with motion vectors of the output's size, which XeFG turns down:
	// both at the smaller one of the two. Where that isn't possible a smaller depth is made as large as the vectors
	xefgd_2d_t reduced = { (preBbSub.size.x + 1u) / 2u, (preBbSub.size.y + 1u) / 2u };
	bool captureReduced = canCaptureHalf;
	bool resampledDepthToMv = false;
	bool wantResampleDepthToMv = false;
	if (!canCaptureHalf && !GetUpstreamParityFlags().noInputClamp && depth && mvecs)
	{
		uint32_t tmpDw = preDepthSub.size.x, tmpDh = preDepthSub.size.y;
		uint32_t tmpMw = preMvSub.size.x, tmpMh = preMvSub.size.y;
		const auto preClampRes = XeFgEnabler::ClampSharedDepthMotionSize(tmpDw, tmpDh, tmpMw, tmpMh);
		if (preClampRes == XeFgEnabler::DepthMotionClampResult::LargeMismatch && !vkd3dInterop && !needMvecsUav && !HalfPassOf(depth).failed &&
			HalfReadable(depth, mvecs))
		{
			captureReduced = true;
			reduced = { xefg_splat_policy::SharedInputSide(tmpDw, tmpMw), xefg_splat_policy::SharedInputSide(tmpDh, tmpMh) };
		}
		else
			wantResampleDepthToMv = XeFgEnabler::ShouldResampleDepthToMv(
				preDepthSub.size.x, preDepthSub.size.y, preMvSub.size.x, preMvSub.size.y, preClampRes);
	}
	PendingCaptureCopy pendingCopies[5]{};
	UINT pendingCopyCount = 0;
	bool captured = PrepareCapture(device.Get(), copyCmdList, backbuffer, BackbufferState, frame.backbuffer, "Backbuffer", pendingCopies, pendingCopyCount, wantShared);
	frame.halved = false;
	frame.padSplat = halfDecision.padSplat;
	if (!captureReduced)
	{
		if (!wantResampleDepthToMv)
			captured &= PrepareCapture(device.Get(), copyCmdList, depth, InputState, frame.depth, "Depth copy", pendingCopies, pendingCopyCount, wantShared, true, &frame.depthScratch, &frame.spareDepth);
		captured &= PrepareCapture(device.Get(), copyCmdList, mvecs, InputState, frame.mvecs, "MVecs copy", pendingCopies, pendingCopyCount, wantShared, false, nullptr, &frame.spareMotion, needMvecsUav);
	}
	const bool hudlessCaptured = hudless &&
		PrepareCapture(device.Get(), copyCmdList, hudless, InputState, frame.hudless, "HUDLess copy", pendingCopies, pendingCopyCount, wantShared);
	if (!hudlessCaptured && frame.hudless)
	{
		D3D12VulkanWmma::ForgetResource(frame.hudless.Get());
		DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(frame.hudless)));
	}
	// C1b (FakeMichau / Delta-FG build 31 "Optimize MFG copies"): batch DLSSG.OutputReal copy
	// with backbuffer capture so backbuffer transitions to COPY_SOURCE once instead of twice.
	bool queuedBatchedOutputReal = false;
	if (batchedOutputReal && !captureList && pendingCopyCount > 0 && pendingCopyCount < std::size(pendingCopies) &&
		pendingCopies[0].source == backbuffer && !pendingCopies[0].copyMip0Only &&
		batchedOutputReal != backbuffer && batchedOutputReal != depth &&
		batchedOutputReal != mvecs && batchedOutputReal != hudless)
	{
		bool aliasesDst = false;
		for (UINT i = 0; i < pendingCopyCount; ++i)
		{
			if (pendingCopies[i].destination == batchedOutputReal)
			{
				aliasesDst = true;
				break;
			}
		}
		if (!aliasesDst)
		{
			pendingCopies[pendingCopyCount++] = { batchedOutputReal, backbuffer, BackbufferState, false, OutputState };
			queuedBatchedOutputReal = true;
		}
	}
	FlushCaptureCopies(copyCmdList, pendingCopies, pendingCopyCount);
	if (queuedBatchedOutputReal && outBatchedOutputRealDone)
		*outBatchedOutputRealDone = true;
	if (wantResampleDepthToMv && captured)
	{
		resampledDepthToMv = ResampleDepthToMvSize(copyCmdList, depth, preDepthSub, preMvSub, mvecs->GetDesc(), wantShared, frame);
		if (!resampledDepthToMv)
		{
			PendingCaptureCopy depthFallback[1]{};
			UINT depthFallbackCount = 0;
			captured &= PrepareCapture(device.Get(), copyCmdList, depth, InputState, frame.depth, "Depth copy", depthFallback, depthFallbackCount, wantShared, true, &frame.depthScratch, &frame.spareDepth);
			FlushCaptureCopies(copyCmdList, depthFallback, depthFallbackCount);
		}
	}
	if (captureReduced && captured)
	{
		if (CaptureHalf(copyCmdList, depth, mvecs, reduced, preDepthSub, preMvSub, depthInverted, wantShared, frame))
		{
			frame.halved = true;
			frame.padSplat = canCaptureHalf || xefg_splat_policy::ResolveHalfInputsAndPadSplat(preBbSub.size.x, preBbSub.size.y,
				reduced.x, reduced.y, reduced.x, reduced.y, false, paddedSplatOnRoute, splatPadOverride).padSplat;
			static bool loggedShared = false;
			if (!canCaptureHalf && !std::exchange(loggedShared, true))
				Log::Info("Depth {}x{} and motion vectors {}x{} -> {}x{} both", preDepthSub.size.x, preDepthSub.size.y,
					preMvSub.size.x, preMvSub.size.y, reduced.x, reduced.y);
		}
		else
		{
			PendingCaptureCopy fallbackCopies[2]{};
			UINT fallbackCount = 0;
			captured &= PrepareCapture(device.Get(), copyCmdList, depth, InputState, frame.depth, "Depth copy", fallbackCopies, fallbackCount, wantShared, true, &frame.depthScratch, &frame.spareDepth);
			captured &= PrepareCapture(device.Get(), copyCmdList, mvecs, InputState, frame.mvecs, "MVecs copy", fallbackCopies, fallbackCount, wantShared, false, nullptr, &frame.spareMotion, needMvecsUav);
			FlushCaptureCopies(copyCmdList, fallbackCopies, fallbackCount);
			frame.padSplat = halfDecision.smallInputs && paddedSplatOnRoute &&
				splatPadOverride != xefg_splat_policy::SplatPadOverride::ForceOff;
		}
	}

	if (!context->loggedSplatInputs || (!context->loggedSplatInputsReady && paddedSplatOnRoute))
	{
		context->loggedSplatInputs = true;
		context->loggedSplatInputsReady = paddedSplatOnRoute;
		const char* overrideStr = (splatPadOverride == xefg_splat_policy::SplatPadOverride::ForceOn) ? "on"
			: ((splatPadOverride == xefg_splat_policy::SplatPadOverride::ForceOff) ? "off" : "auto");
		Log::Info("splat_inputs \"backbuffer\":\"{}x{}\",\"depth\":\"{}x{}\",\"mv\":\"{}x{}\",\"smallInputs\":{},\"padSplat\":{},\"paddedReady\":{},\"cuda\":{},\"override\":\"{}\"",
			preBbSub.size.x, preBbSub.size.y,
			preDepthSub.size.x, preDepthSub.size.y,
			preMvSub.size.x, preMvSub.size.y,
			halfDecision.smallInputs ? "true" : "false",
			frame.padSplat ? "true" : "false",
			paddedSplatOnRoute ? "true" : "false",
			isCudaRoute ? "true" : "false",
			overrideStr);
	}

	const bool ignoreGameReset = Plugin::options.ignoreGameReset.load(std::memory_order_relaxed);
	const bool rawGameReset = (params.GetOr<uint32_t>("DLSSG.Reset", 0) != 0);
	const auto storm = context->resetStormDetector.Observe(rawGameReset, ignoreGameReset);
	if (storm.justEnteredStorm)
		Log::Warn("fg_reset \"state\":\"game_reset_storm\",\"consecutive_frames\":{}", storm.consecutiveFrames);
	const bool gameReset = storm.effectiveGameReset;
	const bool hudTransitionFrame = gameReset || !previous.valid || !previous.backbuffer;

	frame.matchedHudless = nullptr;
	frame.rawHudRecheckRecorded = false;
	if (hudComputeReady && captured)
	{
		hudTierPass.BeginRealFrame();
		// Tier 4 Tone-Map Match (conditional inline): runs ONLY when HUDLess color/format mismatches Backbuffer.
		if (hudDecision.runToneMapMatch && hudlessCaptured && frame.hudless)
		{
			const int32_t tmMode = std::clamp(Plugin::options.toneMapMatchMode.load(std::memory_order_relaxed), 0, 2);
			const bool forceRefit = hudTransitionFrame || !context->pairValid;
			frame.matchedHudless = hudTierPass.RecordToneMapMatch(cmdList, context->current, wantShared,
				frame.backbuffer.Get(), XeFGInputState, frame.hudless.Get(), XeFGInputState, XeFGInputState,
				tmMode, forceRefit);
		}
		// Tier 1 Native (or Tier 3 recovery monitoring): analyze-only 1/16-pixel Real vs Hudless diff guard.
		// Also runs a periodic (~500ms) raw HUDless recheck in Tier 3 tonemap-mismatch so recovery to Tier 1
		// is detected without changing the tone-matched composite source.
		const bool runRawRecheck = hudDecision.runRawRecheck && hudlessCaptured && frame.hudless &&
			!hudTransitionFrame && hudTierState.ShouldRunRawRecheck(GetTickCount64());
		const bool runDiffGuard = !runRawRecheck && hudDecision.runHudDiffGuard && !hudDecision.runHudDiffComposite &&
			hudlessCaptured && frame.hudless && !hudTransitionFrame &&
			hudTierState.ShouldRunDiffGuard(++context->hudDiffGuardFrameCounter);
		if (runRawRecheck || runDiffGuard)
		{
			// RecordHudDiffGuard always measures the raw game/HUDFix HUDless resource (frame.hudless),
			// never the backbuffer-substituted input handed to XeFG during an overlay, so overlay exit cannot ping-pong.
			hudTierPass.RecordHudDiffGuard(cmdList, frame.backbuffer.Get(), XeFGInputState,
				frame.hudless.Get(), XeFGInputState, !runRawRecheck && hudDecision.activeTier == HudTier::ActiveTier::Tier2DiffComposite);
			frame.rawHudRecheckRecorded = runRawRecheck;
		}
		// Tier 3 Static HUD Mask: update per-pixel temporal stability map across consecutive real frames.
		if (hudDecision.runStaticHudUpdate)
		{
			hudTierPass.RecordStaticHudUpdate(cmdList, frame.backbuffer.Get(), XeFGInputState,
				previous.valid ? previous.backbuffer.Get() : nullptr, XeFGInputState, hudTransitionFrame);
		}
	}

	auto& data = frame.data;
	data = {};

	if (captured)
	{
		data.backBuffer = Subrect(params, kBackbufferSubrect, backbuffer);
		data.depth = Subrect(params, kDepthSubrect, depth);
		data.motionVectors = Subrect(params, kMVecsSubrect, mvecs);
		if (resampledDepthToMv)
		{
			static bool loggedDepthResample = false;
			if (!std::exchange(loggedDepthResample, true))
				Log::Info("Resampled smaller depth ({}x{}) to match motion vector resolution ({}x{})",
					data.depth.size.x, data.depth.size.y, data.motionVectors.size.x, data.motionVectors.size.y);
			data.depth.base = data.motionVectors.base;
			data.depth.size = data.motionVectors.size;
		}
		else if (!frame.halved && !GetUpstreamParityFlags().noInputClamp)
		{
			const uint32_t rawDepthW = data.depth.size.x, rawDepthH = data.depth.size.y;
			const uint32_t rawMvW = data.motionVectors.size.x, rawMvH = data.motionVectors.size.y;
			const auto clampRes = XeFgEnabler::ClampSharedDepthMotionSize(
				data.depth.size.x, data.depth.size.y, data.motionVectors.size.x, data.motionVectors.size.y);
			if (clampRes == XeFgEnabler::DepthMotionClampResult::Clamped)
			{
				static bool loggedDepthMvClamp = false;
				if (!std::exchange(loggedDepthMvClamp, true))
					Log::Info("Clamped mismatched depth ({}x{}) and motion vector ({}x{}) subrects to shared area {}x{}",
						rawDepthW, rawDepthH, rawMvW, rawMvH, data.depth.size.x, data.depth.size.y);
			}
			else if (clampRes == XeFgEnabler::DepthMotionClampResult::LargeMismatch)
			{
				static bool warnedDepthMvLarge = false;
				if (!std::exchange(warnedDepthMvLarge, true))
					Log::Warn("Depth ({}x{}) and motion vector ({}x{}) subrects differ beyond small-clamp tolerance; leaving extents untouched",
						rawDepthW, rawDepthH, rawMvW, rawMvH);
			}
		}

		if (hudlessCaptured && frame.hudless)
			data.hudlessColor = Subrect(params, kHudlessSubrect, hudless);
	}
	frame.hudlessWhole = captured && hudlessCaptured && hudlessWhole;
	frame.adaptedHudless.Reset();
	if (frame.hudlessWhole && frame.hudless && frame.backbuffer)
	{
		bool recorded = false;
		frame.adaptedHudless = hudlessMatch.Record(device.Get(), cmdList, frame.backbuffer.Get(), frame.hudless.Get(), settings.width, settings.height,
			xefg_optical_d3d12::CleanerUiColors(), recorded);
	}

	{
		uint32_t outBaseX = 0, outBaseY = 0, outW = 0, outH = 0;
		const bool hasOutBaseX = (params.Get("DLSSG.OutputInterpolatedSubrectBaseX", &outBaseX) == NGX_SUCCESS);
		const bool hasOutBaseY = (params.Get("DLSSG.OutputInterpolatedSubrectBaseY", &outBaseY) == NGX_SUCCESS);
		const bool hasOutW = (params.Get("DLSSG.OutputInterpolatedSubrectWidth", &outW) == NGX_SUCCESS);
		const bool hasOutH = (params.Get("DLSSG.OutputInterpolatedSubrectHeight", &outH) == NGX_SUCCESS);
		const VulkanPolicy::Subrect2D bbSub{
			data.backBuffer.base.x, data.backBuffer.base.y,
			data.backBuffer.size.x, data.backBuffer.size.y
		};
		frame.outputInterpolatedSubrect = VulkanPolicy::ResolveOutputInterpolatedSubrect(
			outBaseX, outBaseY, outW, outH, hasOutBaseX, hasOutBaseY, hasOutW, hasOutH,
			bbSub, settings.width, settings.height);
		context->outputInterpolatedSubrect = frame.outputInterpolatedSubrect;
		context->hasOutputInterpolatedSubrect = true;
	}
	// XeFG writes its interpolated region at the resolved OutputInterpolatedSubrect offset
	std::ranges::fill(context->outputBases, xefgd_2d_t{ frame.outputInterpolatedSubrect.baseX, frame.outputInterpolatedSubrect.baseY });

	GetViewMatrix(params, data.viewMatrix);
	float givenView[16];
	std::memcpy(givenView, data.viewMatrix, sizeof(givenView));
	const bool cameraWrong = cameraRows.Wrong();
	if (cameraWrong)
		LastView::NoTurn(data.viewMatrix);
	const bool viewKept = context->lastView.Fill(data.viewMatrix);
	if (static bool said = false; viewKept && !std::exchange(said, true))
		Log::Info("A frame came without the game's camera, which the ones before it had. Such frames keep the view of the one before, or XeFG would take them for another scene");
	GetProjectionMatrix(params, depthInverted, allowDepthInference, (float)settings.width / (float)settings.height,
		data.projectionMatrix);

	data.outputResolution[0] = (float)settings.width;
	data.outputResolution[1] = (float)settings.height;
	const float jx = params.GetOr("DLSSG.JitterOffsetX", 0.0f);
	const float jy = params.GetOr("DLSSG.JitterOffsetY", 0.0f);
	data.jitterOffset[0] = std::isfinite(jx) ? jx : 0.0f;
	data.jitterOffset[1] = std::isfinite(jy) ? jy : 0.0f;

	// Unlike Streamline's constant, the NGX parameter already converts to pixels
	const float mvsx = params.GetOr("DLSSG.MvecScaleX", 1.0f);
	const float mvsy = params.GetOr("DLSSG.MvecScaleY", 1.0f);
	data.motionVectorScale[0] = (std::isfinite(mvsx) && mvsx != 0.0f) ? mvsx : 1.0f;
	data.motionVectorScale[1] = (std::isfinite(mvsy) && mvsy != 0.0f) ? mvsy : 1.0f;
	if (frame.halved && preMvSub.size.x > 0u && preMvSub.size.y > 0u)
	{
		// The vectors are still in pixels of their source
		data.motionVectorScale[0] *= static_cast<float>(reduced.x) / static_cast<float>(preMvSub.size.x);
		data.motionVectorScale[1] *= static_cast<float>(reduced.y) / static_cast<float>(preMvSub.size.y);
		data.depth = { nullptr, {}, reduced };
		data.motionVectors = { nullptr, {}, reduced };
	}
	if (captured && (frame.halved || resampledDepthToMv))
	{
		const xefgd_2d_t given = frame.halved ? reduced : preMvSub.size;
		data.jitterOffset[0] = xefg_splat_policy::JitterInCells(data.jitterOffset[0], preDepthSub.size.x, given.x);
		data.jitterOffset[1] = xefg_splat_policy::JitterInCells(data.jitterOffset[1], preDepthSub.size.y, given.y);
	}

	bool reset = gameReset;
	uint32_t resetMask = gameReset ? FgResetPolicy::kGameReset : 0u;

	// Long-pause / Alt+Tab / window-minimize history reset: if >500ms elapsed between consecutive real frames,
	// flush stale history so the first resumed frame never smears (1 GetTickCount64 subtraction/frame, ~0 overhead).
	const uint64_t nowTickMs = GetTickCount64();
	if (captured && previous.valid && context->lastRealFrameTickMs != 0 &&
		nowTickMs > context->lastRealFrameTickMs && (nowTickMs - context->lastRealFrameTickMs) > 500ull)
	{
		reset = true;
		resetMask |= FgResetPolicy::kLongPause;
	}
	if (captured)
		context->lastRealFrameTickMs = nowTickMs;
	if (context->resumeReset)
	{
		reset = true;
		resetMask |= FgResetPolicy::kInterpResume;
		if (captured)
			context->resumeReset = false;
	}
	if (resetMask & (FgResetPolicy::kGameReset | FgResetPolicy::kLongPause | FgResetPolicy::kInterpResume))
	{
		hudTierState.NotifyTransition(nowTickMs);
		LogPendingHudOverlayExit();
	}

	// Dynamic Resolution / Subrect Change Detector: reset XeFG history if active render/viewport rect changed
	if (captured && previous.valid)
	{
		const auto same2d = [](const xefgd_2d_t& a, const xefgd_2d_t& b) noexcept {
			return a.x == b.x && a.y == b.y;
		};
		if (!same2d(data.backBuffer.base, previous.data.backBuffer.base) ||
			!same2d(data.backBuffer.size, previous.data.backBuffer.size) ||
			!same2d(data.depth.size, previous.data.depth.size) ||
			!same2d(data.motionVectors.size, previous.data.motionVectors.size) ||
			frame.outputInterpolatedSubrect != previous.outputInterpolatedSubrect)
		{
			reset = true;
			resetMask |= FgResetPolicy::kSubrect;
		}
	}

	// Camera Cut & Teleport Detector + GhostBuster anti-ghosting (internal safety resets still apply when
	// ignoreGameReset is on; adaptive camera-step scale prevents meter-threshold false positives in UE cm-scale games)
	constexpr uint32_t kSyntheticResetQuietFrames = 4u;
	if (reset)
	{
		context->syntheticResetQuietFrames = kSyntheticResetQuietFrames;
	}
	else if (context->syntheticResetQuietFrames > 0u)
		--context->syntheticResetQuietFrames;
	if (!vkd3dInterop && (reset || xefg_measure::IsOverlapSuspended()))
		QueueHooks::NotifyOverlapSkipPair();
	const bool quietBeforeSynthetic = context->syntheticResetQuietFrames > 0u;

	const bool camCutOn = Plugin::options.cameraCutDetection.load(std::memory_order_relaxed);
	const bool ghostBusterOn = Plugin::options.ghostBuster.load(std::memory_order_relaxed);
	if (camCutOn || ghostBusterOn)
	{
		const XMFLOAT3 curPos = GetVector(params, "DLSSG.CameraPosX", "DLSSG.CameraPosY", "DLSSG.CameraPosZ");
		const XMFLOAT3 curFwd = GetVector(params, "DLSSG.CameraFwdX", "DLSSG.CameraFwdY", "DLSSG.CameraFwdZ");
		const bool cameraFinite = XeFgEnabler::IsFiniteCameraPose(curPos.x, curPos.y, curPos.z, curFwd.x, curFwd.y, curFwd.z);
		const float fwdLenSq = cameraFinite ? (curFwd.x * curFwd.x + curFwd.y * curFwd.y + curFwd.z * curFwd.z) : 0.0f;
		const bool hasCamera = cameraFinite && fwdLenSq > 1e-6f;
		if (!cameraFinite)
		{
			XeFgEnabler::HandleNonFiniteCameraPose(camCutOn, reset, context->hasPrevCamera, context->syntheticResetQuietFrames, kSyntheticResetQuietFrames);
			if (camCutOn)
				resetMask |= FgResetPolicy::kCameraCut;
		}
		float curFov = params.GetOr("DLSSG.CameraFOV", 0.0f);
		if (!std::isfinite(curFov))
			curFov = 0.0f;
		if (curFov > 10.0f)
			curFov *= std::numbers::pi_v<float> / 180.0f;
		xemfg_ssgi::route::TellFov(curFov);

		float distSq = 0.0f;
		float fwdDot = 1.0f;
		bool sustainedTurn = false;
		bool syntheticResetTriggered = false;
		if (hasCamera && context->hasPrevCamera)
		{
			const float dx = curPos.x - context->prevCameraPos[0];
			const float dy = curPos.y - context->prevCameraPos[1];
			const float dz = curPos.z - context->prevCameraPos[2];
			distSq = dx * dx + dy * dy + dz * dz;

			const float invCur = 1.0f / std::sqrt(fwdLenSq);
			const float prevLenSq = context->prevCameraFwd[0] * context->prevCameraFwd[0] +
				context->prevCameraFwd[1] * context->prevCameraFwd[1] +
				context->prevCameraFwd[2] * context->prevCameraFwd[2];
			fwdDot = (prevLenSq > 1e-6f)
				? ((curFwd.x * context->prevCameraFwd[0] + curFwd.y * context->prevCameraFwd[1] +
				    curFwd.z * context->prevCameraFwd[2]) * invCur / std::sqrt(prevLenSq))
				: 1.0f;

			if (ghostBusterOn && !reset)
			{
				const float curFwdArr[3] = { curFwd.x * invCur, curFwd.y * invCur, curFwd.z * invCur };
				const float invPrev = (prevLenSq > 1e-6f) ? (1.0f / std::sqrt(prevLenSq)) : 0.0f;
				const float prevFwdArr[3] = {
					context->prevCameraFwd[0] * invPrev,
					context->prevCameraFwd[1] * invPrev,
					context->prevCameraFwd[2] * invPrev
				};
				sustainedTurn = context->cameraTurnGuard.ObserveAndCheckSustainedTurn(curFwdArr, prevFwdArr, fwdDot);
			}
			context->cameraMoved = context->cameraMoved || distSq > 0.0f || fwdDot < 0.999999f;
			const float cutThresholdSq = context->cameraMotionScale.CutThresholdSq();
			const float hardTeleportSq = context->cameraMotionScale.HardTeleportThresholdSq();
			// GhostBuster already checks sharper rotation snaps (fwdDot < 0.707); only check 120-deg flip when GhostBuster is off.
			if (camCutOn && (distSq > hardTeleportSq || (!quietBeforeSynthetic && (distSq > cutThresholdSq || (!ghostBusterOn && fwdDot < -0.5f)))))
			{
				syntheticResetTriggered = true;
				resetMask |= FgResetPolicy::kCameraCut;
			}
		}

		if (ghostBusterOn && !quietBeforeSynthetic)
		{
			const bool camMvIncluded = params.GetOr<uint32_t>("DLSSG.CameraMotionIncluded", 1) != 0;
			if (XeFgEnabler::ShouldGhostBusterReset(true, hasCamera, context->hasPrevCamera, fwdDot,
				curFov, context->prevCameraFov, context->hasPrevFov, camMvIncluded, distSq,
				context->cameraMotionScale.GhostBusterMoveThresholdSq(), sustainedTurn))
			{
				syntheticResetTriggered = true;
				resetMask |= FgResetPolicy::kGhostBuster;
			}
		}

		// Detectors also run on frames that are already resetting so fg_reset can name every reason, but the
		// side effects keep the pre-v17r62 behaviour: a camera cut / GhostBuster reset (and its quiet window)
		// only starts when nothing earlier in this frame (game reset, long pause, subrect, non-finite pose) reset it.
		if (syntheticResetTriggered && !reset)
		{
			reset = true;
			context->syntheticResetQuietFrames = kSyntheticResetQuietFrames;
		}

		if (reset || !hasCamera || !ghostBusterOn)
			context->cameraTurnGuard.Reset();
		if (hasCamera && context->hasPrevCamera)
			context->cameraMotionScale.ObserveCandidate(std::sqrt(distSq), reset);

		if (hasCamera)
		{
			context->prevCameraPos[0] = curPos.x;
			context->prevCameraPos[1] = curPos.y;
			context->prevCameraPos[2] = curPos.z;
			context->prevCameraFwd[0] = curFwd.x;
			context->prevCameraFwd[1] = curFwd.y;
			context->prevCameraFwd[2] = curFwd.z;
			context->hasPrevCamera = true;
		}
		if (curFov > 0.01f)
		{
			context->prevCameraFov = curFov;
			context->hasPrevFov = true;
		}
	}

	// Force history reset + 10-frame UI transition cooldown only when the game's raw HUD-less presence toggles
	// (not when HudTierPolicy internally switches between Tier 1 Native and Tier 3 Static Mask).
	const bool curRawHudless = (rawHudless != nullptr);
	bool rawHudlessToggled = false;
	if (captured && context->hasPrevRawHudless && curRawHudless != context->prevRawHudless)
	{
		rawHudlessToggled = true;
		if (!ignoreGameReset)
			reset = true;
		if (Plugin::options.uiTransitionCooldown.load(std::memory_order_relaxed))
		{
			context->uiTransitionCooldown = 10u;
			Log::Info("HUD-less state changed ({} -> {}), skipping interpolation for 10 frames",
				context->prevRawHudless, curRawHudless);
		}
	}
	if (captured)
	{
		context->prevRawHudless = curRawHudless;
		context->hasPrevRawHudless = true;
	}

	bool inUiCooldown = false;
	if (context->uiTransitionCooldown > 0u)
	{
		--context->uiTransitionCooldown;
		inUiCooldown = true;
		reset = true;
		resetMask |= FgResetPolicy::kUiCooldown;
	}

	if (settings.mvEdgeFixActive)
	{
		if (captured && mvecs && frame.mvecs && frame.depth)
		{
			float deltaRawX = 0.0f;
			float deltaRawY = 0.0f;
			bool unjitterFolded = false;
			if (settings.softwareUnjitterMvecs && previous.valid && !reset)
			{
				const float dpx = previous.data.jitterOffset[0] - data.jitterOffset[0];
				const float dpy = previous.data.jitterOffset[1] - data.jitterOffset[1];
				const float rx = dpx / data.motionVectorScale[0];
				const float ry = dpy / data.motionVectorScale[1];
				if (std::isfinite(rx) && std::isfinite(ry))
				{
					deltaRawX = rx;
					deltaRawY = ry;
					unjitterFolded = true;
				}
			}

			float rawNear = 0.0f;
			float rawFar = 0.0f;
			float dummyFov = 0.0f;
			ResolveCameraNearFar(params, depthInverted, allowDepthInference, rawNear, rawFar, dummyFov);
			const auto planes = MvEdgeFixPolicy::ResolvePlanesForMeters(rawNear, rawFar);
			const uint32_t edgeFlags = (depthInverted ? MvEdgeFixPolicy::kFlagDepthInverted : 0u) |
				(planes.ratioOnly ? MvEdgeFixPolicy::kFlagRatioOnly : 0u);

			hudTierPass.RecordMvEdgeFix(copyCmdList,
				mvecs, InputState,
				frame.depth.Get(), XeFGInputState,
				frame.mvecs.Get(), XeFGInputState,
				data.motionVectors.base.x, data.motionVectors.base.y,
				data.depth.base.x, data.depth.base.y,
				data.motionVectors.size.x, data.motionVectors.size.y,
				deltaRawX, deltaRawY,
				edgeFlags, planes.nearPlane, planes.farPlane,
				static_cast<uint32_t>(mvEdgeFixEnvMode));

			const uint32_t curEdgeMode = static_cast<uint32_t>(mvEdgeFixEnvMode);
			if (!context->loggedMvEdgeFix || context->loggedMvEdgeFixMode != curEdgeMode)
			{
				context->loggedMvEdgeFix = true;
				context->loggedMvEdgeFixMode = curEdgeMode;
				Log::Info("mv_edge_fix \"state\":\"active\",\"mode\":{},\"mv_fmt\":{},\"depth_fmt\":{},\"depth_inverted\":{},\"near\":{:.4f},\"far\":{:.4f},\"unjitter_folded\":{}",
					static_cast<uint32_t>(mvEdgeFixEnvMode),
					static_cast<uint32_t>(frame.mvecs->GetDesc().Format),
					static_cast<uint32_t>(frame.depth->GetDesc().Format),
					depthInverted, planes.nearPlane, planes.farPlane,
					settings.softwareUnjitterMvecs || unjitterFolded);
			}
		}
	}
	else
	{
		if (mvEdgeFixEnvMode != MvEdgeFixPolicy::Mode::Off && !context->loggedMvEdgeFix)
		{
			context->loggedMvEdgeFix = true;
			Log::Info("mv_edge_fix \"state\":\"skipped\",\"reason\":\"{}\"",
				MvEdgeFixPolicy::SkipReasonName(mvEdgeFixDecision.reason));
		}
		if (captured && settings.softwareUnjitterMvecs && mvecs && frame.mvecs && previous.valid && !reset)
		{
			const float dpx = previous.data.jitterOffset[0] - data.jitterOffset[0];
			const float dpy = previous.data.jitterOffset[1] - data.jitterOffset[1];
			const float deltaRawX = dpx / data.motionVectorScale[0];
			const float deltaRawY = dpy / data.motionVectorScale[1];
			if (std::isfinite(deltaRawX) && std::isfinite(deltaRawY))
			{
				hudTierPass.RecordUnjitterMotionVectors(copyCmdList, mvecs, InputState,
					frame.mvecs.Get(), XeFGInputState,
					data.motionVectors.base.x, data.motionVectors.base.y,
					data.motionVectors.size.x, data.motionVectors.size.y,
					deltaRawX, deltaRawY);
			}
		}
	}

	if (reset)
	{
		context->consecutiveExecuteFailures = 0;
		context->stallCooldownEvaluations = 0;
		context->stallCooldownUntilMs = 0;
		++context->shareFlowsGeneration;
	}

	data.resetHistory = reset;
	if (reset)
		cleanerUiRealPair = OpticalD3d12Policy::NextHudPair(cleanerUiRealPair, true);
	if (!vkd3dInterop)
		hudTierState.NotifyCleanerUiRealPair(reset, nowTickMs); // for the next pair

	// XeFG needs both frames to have hudless or neither
	const bool hudlessMismatch = (frame.hudless != nullptr) != (previous.hudless != nullptr);
	if (captured && previous.valid && (hudlessMismatch || (rawHudlessToggled && !ignoreGameReset && !inUiCooldown)))
		resetMask |= FgResetPolicy::kHudlessMismatch;

	context->pairValid = captured && previous.valid && !reset && !inUiCooldown && !hudlessMismatch;
	// Where the game gives no picture without interface, the shown one's alpha may tell where that is
	frame.alphaHudless.Reset();
	if (Plugin::options.hudByAlpha.load(std::memory_order_relaxed) && captured && !vkd3dInterop && !rawHudless && hudDecision.runCleanerUi &&
		isWhole(kBackbufferSubrect, backbuffer) && frame.backbuffer && frame.mvecs)
	{
		const auto drawn = Subrect(params, kMVecsSubrect, mvecs).size;
		const bool goesOn = context->pairValid && previous.alphaHudless && previous.backbuffer;
		HudByAlpha::Input in{};
		in.shown = frame.backbuffer.Get();
		in.shownBefore = goesOn ? previous.backbuffer.Get() : nullptr;
		in.before = goesOn ? previous.alphaHudless.Get() : nullptr;
		in.vectors = frame.mvecs.Get();
		in.vectorBase[0] = data.motionVectors.base.x;
		in.vectorBase[1] = data.motionVectors.base.y;
		in.vectorSize[0] = data.motionVectors.size.x;
		in.vectorSize[1] = data.motionVectors.size.y;
		in.vectorScale[0] = data.motionVectorScale[0];
		in.vectorScale[1] = data.motionVectorScale[1];
		in.rendered[0] = drawn.x;
		in.rendered[1] = drawn.y;
		in.width = settings.width;
		in.height = settings.height;
		bool recorded = false;
		frame.alphaHudless = hudByAlpha.Record(device.Get(), cmdList, in, recorded);
	}

	// Both pictures have the game's colors, or both the shown ones'
	const bool sameColors = (previous.adaptedHudless != nullptr) == (frame.adaptedHudless != nullptr);
	cleanerUiWaits = cleanerUiWait.Wait(previous.hudlessWhole && sameColors, frame.hudlessWhole) && hudDecision.cleanerUiByImage;
	if (sameColors && frame.adaptedHudless && previous.hudlessWhole)
		xefg_optical_d3d12::CleanerUiColors().MatchedPair();
	// Once they are known to be of use, XeFG's networks work on the pictures without interface: one that stands still in a picture that moves
	// puts the motion that they find beside it off, most of all beside something thin, as a crosshair
	cleanerUiFeeds = context->pairValid && hudDecision.runCleanerUi && hudDecision.cleanerUiByImage && !cleanerUiWaits && previous.hudlessWhole &&
		frame.hudlessWhole && sameColors && optStatus.cleanerUiCanFeed && hudTierPass.Available();
	// Panels that slide, where XeFG has them in its picture
	frame.panels = {};
	if (!Plugin::options.hudPanels.load(std::memory_order_relaxed) || !context->pairValid)
	{
	}
	else if (vkd3dInterop || wantShared || cleanerUiFeeds || !isWhole(kBackbufferSubrect, backbuffer) || !frame.backbuffer || !previous.backbuffer || !frame.mvecs ||
		!frame.depth || data.depth.size.x != data.motionVectors.size.x || data.depth.size.y != data.motionVectors.size.y)
	{
		HudPanels::NotHere();
	}
	else
	{
		HudPanels::Input in{};
		in.shown = frame.backbuffer.Get();
		in.shownBefore = previous.backbuffer.Get();
		in.vectors = frame.mvecs.Get();
		in.depth = frame.depth.Get();
		in.vectorBase[0] = data.motionVectors.base.x;
		in.vectorBase[1] = data.motionVectors.base.y;
		in.vectorSize[0] = data.motionVectors.size.x;
		in.vectorSize[1] = data.motionVectors.size.y;
		in.depthBase[0] = data.depth.base.x;
		in.depthBase[1] = data.depth.base.y;
		in.vectorScale[0] = data.motionVectorScale[0];
		in.vectorScale[1] = data.motionVectorScale[1];
		in.inverted = depthInverted;
		in.width = settings.width;
		in.height = settings.height;
		frame.panels = hudPanels.Record(device.Get(), cmdList, in);
	}
	// What only one of the two real frames has, behind something that moves and at the picture's edges
	frame.trails = false;
	if (!Plugin::options.cleanTrails.load(std::memory_order_relaxed) || !context->pairValid)
	{
	}
	else if (const auto fits = [](const Frame& f) { return f.backbuffer && f.mvecs && f.depth && f.data.depth.size.x == f.data.motionVectors.size.x &&
			f.data.depth.size.y == f.data.motionVectors.size.y; };
		vkd3dInterop || wantShared || !isWhole(kBackbufferSubrect, backbuffer) || !fits(frame) || !fits(previous) || params.GetOr<uint32_t>("DLSSG.CameraMotionIncluded", 1) == 0u)
		CleanTrails::Say(CleanTrails::State::NotHere);
	else
	{
		const auto side = [&](const Frame& f) {
			CleanTrails::Side s{};
			s.picture = f.backbuffer.Get();
			if (previous.hudlessWhole && frame.hudlessWhole && sameColors)
				s.alone = (f.adaptedHudless ? f.adaptedHudless : f.hudless).Get();
			s.vectors = f.mvecs.Get();
			s.depth = f.depth.Get();
			s.vectorBase[0] = f.data.motionVectors.base.x;
			s.vectorBase[1] = f.data.motionVectors.base.y;
			s.vectorSize[0] = f.data.motionVectors.size.x;
			s.vectorSize[1] = f.data.motionVectors.size.y;
			s.depthBase[0] = f.data.depth.base.x;
			s.depthBase[1] = f.data.depth.base.y;
			s.vectorScale[0] = f.data.motionVectorScale[0];
			s.vectorScale[1] = f.data.motionVectorScale[1];
			return s;
		};
		CleanTrails::Input in{};
		in.now = side(frame);
		in.before = side(previous);
		in.inverted = depthInverted;
		float fov = 0.0f;
		ResolveCameraNearFar(params, depthInverted, allowDepthInference, in.nearPlane, in.farPlane, fov);
		in.width = settings.width;
		in.height = settings.height;
		in.show = Plugin::options.ghostBusterShow.load(std::memory_order_relaxed);
		frame.trails = cleanTrails.Record(device.Get(), cmdList, in);
	}
	// Now and then, whether the game's camera turns as its picture does
	{
		CameraWatch::Vectors of{};
		of.base[0] = data.motionVectors.base.x;
		of.base[1] = data.motionVectors.base.y;
		of.size[0] = data.motionVectors.size.x;
		of.size[1] = data.motionVectors.size.y;
		of.scale[0] = data.motionVectorScale[0];
		of.scale[1] = data.motionVectorScale[1];
		of.usable = captured && !vkd3dInterop && !wantShared && params.GetOr<uint32_t>("DLSSG.CameraMotionIncluded", 1) != 0u;
		cameraRows.Frame(device.Get(), cmdList, of.usable ? frame.mvecs.Get() : nullptr, givenView, data.projectionMatrix, of, context->pairValid && !reset);
	}
	// A cut that neither the game nor its camera tells of is seen in the pictures
	frame.cutLooked = false;
	if (!camCutOn || !context->pairValid)
	{
	}
	else if (vkd3dInterop || wantShared || !isWhole(kBackbufferSubrect, backbuffer) || !frame.backbuffer || !previous.backbuffer || !frame.mvecs ||
		params.GetOr<uint32_t>("DLSSG.CameraMotionIncluded", 1) == 0u)
		SceneCut::Say(SceneCut::State::NotHere);
	else if (context->cameraMoved)
		SceneCut::Say(SceneCut::State::CameraTells);
	else
	{
		SceneCut::Input in{};
		in.shown = frame.backbuffer.Get();
		in.shownBefore = previous.backbuffer.Get();
		in.vectors = frame.mvecs.Get();
		in.vectorBase[0] = data.motionVectors.base.x;
		in.vectorBase[1] = data.motionVectors.base.y;
		in.vectorSize[0] = data.motionVectors.size.x;
		in.vectorSize[1] = data.motionVectors.size.y;
		in.vectorScale[0] = data.motionVectorScale[0];
		in.vectorScale[1] = data.motionVectorScale[1];
		in.width = settings.width;
		in.height = settings.height;
		frame.cutLooked = sceneCut.Record(device.Get(), cmdList, in);
	}
	if (!context->pairValid)
		context->ClearMfgDirectPair();
	if (captured && previous.valid && context->resetLogTracker.Observe(context->pairValid, resetMask))
		Log::Info("fg_reset \"reason\":\"{}\"", FgResetPolicy::FormatReasons(resetMask));
	if (captured && warp_probe::IsEnabled())
	{
		static constexpr float none[16]{};
		warp_probe::ObserveFrame(viewKept || cameraWrong ? none : data.viewMatrix, reset || !context->pairValid, nowTickMs);
	}
	context->batchGeneratedThrough = 0;
	context->directOutput = false;
	frame.valid = captured;
	return (captureList != nullptr) && captured;
}

FrameGenerator::InterpolateResult FrameGenerator::Interpolate(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* output,
	D3D12_RESOURCE_DESC outputDesc, uint32_t frameIndex, uint32_t frameCount, float interpolationTime, bool callerRecording,
	ID3D12Resource* outputReal, ID3D12Resource* backbuffer)
{
	interfaceMissing = false;
	composedIntoOutput = false;
	if (!context)
		return InterpolateResult::NoContext;
	if (context->deviceLostLatched)
		return InterpolateResult::Cooldown;
	if (!context->pairValid)
		return InterpolateResult::MissingPair;

	if (context->stallCooldownEvaluations > 0 || context->stallCooldownUntilMs != 0)
	{
		if (context->stallCooldownEvaluations > 0)
			--context->stallCooldownEvaluations;
		if (context->stallCooldownEvaluations > 0 || GetTickCount64() < context->stallCooldownUntilMs)
			return InterpolateResult::Cooldown;
		context->stallCooldownUntilMs = 0;
	}

	const bool customInterpTime = interpolationTime > 0.0f && interpolationTime < 1.0f;
	// If native D3D12 WMMA degraded at runtime (late PSO/RS failure), activate the Vulkan WMMA bridge
	// on discrete RDNA 3 / RDNA 4; RDNA 3 iGPU skips the Vulkan bridge and stays on D3D12 DP4a/dot4.
	if (!vkd3dInterop && xefg_wmma::NativeWmmaDegraded() && !xefg_wmma::PrefersD3D12Dot4() && !D3D12VulkanWmma::Active() && device)
	{
		static std::once_flag sNativeDegradedBridgeInit;
		std::call_once(sNativeDegradedBridgeInit, [&]() {
			std::string vkWmmaReason;
			if (D3D12VulkanWmma::Install(device.Get(), vkWmmaReason))
			{
				Plugin::wmmaSupport.store(Plugin::WmmaSupport::Supported, std::memory_order_relaxed);
				const auto vkSt = D3D12VulkanWmma::Snapshot();
				Log::Warn("Native D3D12 WMMA failed at runtime; activated Vulkan WMMA bridge fallback ({}x{}x{} s8->s32, {} shaders)",
					vkSt.tileM, vkSt.tileN, vkSt.tileK, vkSt.coopLayers);
			}
			else
			{
				Log::Warn("Native D3D12 WMMA failed at runtime and Vulkan WMMA bridge fallback unavailable ({})",
					vkWmmaReason.empty() ? "unknown" : vkWmmaReason);
			}
		});
	}

	// Fractional FlipMeter TargetFps timestamps (DLSSG.InterpolationTime) evaluate one custom-t frame per call
	// through the patched XeFG::Execute step rather than the fixed-step multi-frame Vulkan batch path.
	if (!customInterpTime && frameIndex == 1 && UseWmmaBridge(settings.model, D3D12VulkanWmma::NeedsRecovery()) && !D3D12VulkanWmma::Active())
	{
		const D3D12VulkanWmma::ContextSettings vkSettings{
			settings.width, settings.height, settings.format, settings.initFlags, settings.uiMode, settings.model
		};
		D3D12VulkanWmma::TryRecoverAsync(vkSettings);
	}

	const bool needsPostHudComposite = hudTierPass.Available() &&
		(hudDecision.runHudDiffComposite || hudDecision.runStaticHudComposite);
	const bool needsSplitCompare = hudTierPass.Available() &&
		Plugin::options.hudSplitCompare.load(std::memory_order_relaxed);
	// WMMA bridge runs Vulkan + output copy AFTER the game's cmdList executes, which would overwrite any
	// post-HUD composite or split-screen pass recorded on cmdList; use native DX12 when either is active.
	const bool useVulkanWmma = !vkd3dInterop && !customInterpTime && !needsPostHudComposite && !needsSplitCompare &&
		UseWmmaBridge(settings.model, D3D12VulkanWmma::Active());

	// Multi-frame batch reuse (D3D12->Vulkan WMMA bridge only): when ScheduleBatch already generated 1..frameCount
	// at frameIndex == 1 to keep a single D3D12<->Vulkan fence bounce, subsequent calls copy the pre-generated output.
	if (useVulkanWmma && frameIndex > 1 && context->batchGeneratedThrough >= frameIndex &&
		outputDesc.Width == settings.width && outputDesc.Height == settings.height &&
		TypedFormat(outputDesc.Format) == settings.format &&
		context->outputs[frameIndex - 1] != nullptr)
	{
		Log::ScopedDredEvent dredCopyEvent(cmdList, L"dlssg-to-xefg: wmma-copy");
		if (useVulkanWmma &&
			D3D12VulkanWmma::AppendOutputCopy(cmdList, context->outputs[frameIndex - 1].Get(), output, OutputState))
		{
			context->directOutput = true;
			outputsLater = true;
		}
		else
		{
			context->directOutput = false;
		}
		return InterpolateResult::Interpolated;
	}

	static const bool envForceIntelNativeDirect = []() noexcept {
		wchar_t buf[16]{};
		const DWORD len = GetEnvironmentVariableW(L"XEFG_INTEL_NATIVE_DIRECT_OUTPUT", buf, static_cast<DWORD>(std::size(buf)));
		return len > 0 && len < std::size(buf) &&
			(buf[0] == L'1' || _wcsicmp(buf, L"true") == 0 || _wcsicmp(buf, L"on") == 0);
	}();
	// Zero-copy in-place UAV fast-path for 2x FG (frameCount == 1) when the game's output texture is directly UAV-compatible.
	// Disabled by default for Intel native XMX so CM output shaders write to our private UAV texture first.
	const D3D12_RESOURCE_DESC rawOutputDesc = outputDesc;
	const bool canWriteDirect = !useVulkanWmma &&
		VulkanPolicy::AllowDirectOutputForModel(settings.model, XeFGXmxModel, envForceIntelNativeDirect) &&
		frameCount == 1 && frameIndex == 1 && output != nullptr &&
		outputDesc.Format == settings.format &&
		(outputDesc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0 &&
		(!needsPostHudComposite || HudTierPass::IsUavCompatibleFormat(outputDesc.Format)) &&
		outputDesc.SampleDesc.Count == 1 &&
		outputDesc.Layout == D3D12_TEXTURE_LAYOUT_UNKNOWN;
	context->directOutput = canWriteDirect;

	const auto makeOutput = [&](uint32_t i) {
		if (!context->outputs[i])
			context->outputs[i] = CreateTexture(device.Get(), outputDesc, OutputState, L"dlssg-to-xefg output",
				"XeFG output", context->sharedTexturesMode || useVulkanWmma);
		return context->outputs[i] != nullptr;
	};
	if (!canWriteDirect)
	{
		outputDesc.Format = settings.format;
		outputDesc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
		// The game's output can live in a layout a committed UAV texture can't use
		outputDesc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;

		for (uint32_t i = VulkanPolicy::FirstOutputWaits(frameCount, frameIndex, useVulkanWmma, context->mfgDirectPair) ? 1u : 0u; i < frameCount; i++)
			if (!makeOutput(i))
				return InterpolateResult::Failed;
	}

	// Overlay substitution (v17r73): while in Tier 1 Native overlay, feed the captured backbuffer copy into XeFG's
	// HUDless slot (when extent, format, and resource state match) so XeFG interpolates moving full-screen effects
	// without flashing. RecordHudDiffGuard still measures raw frame.hudless.
	auto resolveHudless = [this](const Frame& frame, xefgd_resource_t& outHudlessSubrect) -> ID3D12Resource*
		{
			ID3D12Resource* effective = (hudDecision.runToneMapMatch && frame.matchedHudless)
				? frame.matchedHudless
				: cleanerUiFeeds && frame.adaptedHudless ? frame.adaptedHudless.Get() : frame.hudless.Get();
			if (hudDecision.useXeFgNativeUi && hudDecision.substituteBackbufferForHudless &&
				frame.backbuffer && effective)
			{
				const auto bbDesc = frame.backbuffer->GetDesc();
				const auto hlDesc = effective->GetDesc();
				const bool stateCompat =
					bbDesc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D &&
					hlDesc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D &&
					bbDesc.SampleDesc.Count == hlDesc.SampleDesc.Count &&
					bbDesc.MipLevels == hlDesc.MipLevels;
				if (HudTier::CanSubstituteBackbufferForHudless(
					true, static_cast<uint32_t>(bbDesc.Width), bbDesc.Height, static_cast<uint32_t>(bbDesc.Format),
					true, static_cast<uint32_t>(hlDesc.Width), hlDesc.Height, static_cast<uint32_t>(hlDesc.Format),
					stateCompat))
				{
					outHudlessSubrect = frame.data.backBuffer;
					return frame.backbuffer.Get();
				}
			}
			return effective;
		};

	auto fill = [&resolveHudless, this](const Frame& frame, xefgd_frame_t& out)
		{
			out = frame.data;
			// Tier 2 / Tier 4: interpolate the clean (or tone-matched) HUD-less scene in UI_MODE_AUTO, then composite HUD on top.
			ID3D12Resource* effectiveHudless = resolveHudless(frame, out.hudlessColor);
			const bool useHudlessScene = (hudDecision.useHudlessAsSceneSource || cleanerUiFeeds) && effectiveHudless != nullptr;
			out.backBuffer.pResource = useHudlessScene ? effectiveHudless : frame.backbuffer.Get();
			out.depth.pResource = frame.depth.Get();
			out.motionVectors.pResource = frame.mvecs.Get();
			out.hudlessColor.pResource = hudDecision.useXeFgNativeUi ? effectiveHudless : nullptr;
		};

	xefgd_exec_params_t params{};
	fill(context->frames[context->PrevIndex()], params.prev);
	fill(context->frames[context->current], params.next);
	if (const auto &older = context->frames[context->PrevIndex()].panels, &newer = context->frames[context->current].panels; newer.vectors && newer.depth)
	{
		params.next.motionVectors.pResource = newer.vectors.Get();
		params.next.depth.pResource = newer.depth.Get();
		if (older.vectors && older.depth)
		{
			params.prev.motionVectors.pResource = older.vectors.Get();
			params.prev.depth.pResource = older.depth.Get();
		}
	}
	auto depthMvMatched = [](const xefgd_frame_t& f) noexcept -> bool {
		if (!f.depth.pResource || !f.motionVectors.pResource)
			return true;
		// Subrect sizes only: the small-clamp path equalizes subrects while the resources may differ by padding
		// (1920x1088 depth vs 1920x1080 motion vectors), and XeFG accepts that.
		return f.depth.size.x == f.motionVectors.size.x && f.depth.size.y == f.motionVectors.size.y;
	};
	if (!depthMvMatched(params.prev) || !depthMvMatched(params.next))
	{
		static bool warnedBypass = false;
		if (!std::exchange(warnedBypass, true))
		{
			Log::Warn("Bypassing XeFG: depth ({}x{}) and motion vector ({}x{}) resolutions do not match",
				params.next.depth.size.x, params.next.depth.size.y,
				params.next.motionVectors.size.x, params.next.motionVectors.size.y);
		}
		return InterpolateResult::Cooldown;
	}

	// XeFG wants the same array for every frame of a pair
	static_assert(sizeof(ComPtr<ID3D12Resource>) == sizeof(ID3D12Resource*));
	ID3D12Resource* directOutputs[1]{ output };
	params.ppOutputs = canWriteDirect ? directOutputs : reinterpret_cast<ID3D12Resource* const*>(context->outputs);
	params.pOutputBases = context->outputBases;
	params.numInterpolatedFrames = (uint8_t)frameCount;
	params.uiCompositionEnabled = settings.uiMode != XEFGD_UI_MODE_AUTO;

	// Execute one interpolated frame per Evaluate call on native D3D12 so GPU work stays pipelined with
	// Streamline/V-Sync/XeLL presents and the game's next real frame, avoiding front-loaded batch stalls.
	params.firstFrameIndex = frameIndex - 1;
	params.frameCount = 1;
	params.networkScales = context->flowSize.For(params.firstFrameIndex, Plugin::options.fineFlow.load(std::memory_order_relaxed), settings.model);

	// When WMMA is selected and the D3D12->Vulkan VK_KHR_cooperative_matrix bridge is active, run the full XeFG
	// batch on Vulkan hardware WMMA (16x16x16 SINT8->SINT32) with 1 fence bounce instead of D3D12 cs_6_6 DP4a.
	if (useVulkanWmma && frameIndex == 1 && output != nullptr)
	{
		const Frame& prevFrame = context->frames[context->PrevIndex()];
		const Frame& nextFrame = context->frames[context->current];
		D3D12VulkanWmma::ContextSettings vkSettings{
			settings.width, settings.height, settings.format, settings.initFlags, settings.uiMode, settings.model
		};
		xefgd_frame_t vkPrevData = prevFrame.data;
		xefgd_frame_t vkNextData = nextFrame.data;
		ID3D12Resource* prevEffectiveHudless = resolveHudless(prevFrame, vkPrevData.hudlessColor);
		ID3D12Resource* nextEffectiveHudless = resolveHudless(nextFrame, vkNextData.hudlessColor);
		const bool useHudlessScene = hudDecision.useHudlessAsSceneSource && prevEffectiveHudless != nullptr && nextEffectiveHudless != nullptr;
		D3D12VulkanWmma::FrameInputs vkPrev{
			useHudlessScene ? prevEffectiveHudless : prevFrame.backbuffer.Get(),
			hudDecision.useXeFgNativeUi ? prevEffectiveHudless : nullptr,
			prevFrame.depth.Get(), prevFrame.mvecs.Get(), vkPrevData
		};
		D3D12VulkanWmma::FrameInputs vkNext{
			useHudlessScene ? nextEffectiveHudless : nextFrame.backbuffer.Get(),
			hudDecision.useXeFgNativeUi ? nextEffectiveHudless : nullptr,
			nextFrame.depth.Get(), nextFrame.mvecs.Get(), vkNextData,
			nextFrame.backbuffer.Get(), XeFGInputState
		};
		Log::ScopedDredEvent dredBatchEvent(cmdList, L"dlssg-to-xefg: wmma-batch");
		if (D3D12VulkanWmma::ScheduleBatch(cmdList, vkSettings, vkPrev, vkNext,
			reinterpret_cast<ID3D12Resource* const*>(context->outputs), context->outputBases, frameCount,
			output, OutputState, callerRecording))
		{
			if (frameCount > 1)
			{
				context->ClearMfgDirectPair();
				context->mfgDirectReason = "vk_wmma";
			}
			currentExecRoute = ActiveExecRoute::VulkanWmma;
			currentExecRouteReason = "hardware_wmma";
			context->batchGeneratedThrough = frameCount;
			context->directOutput = true;
			outputsLater = true;
			return InterpolateResult::Interpolated;
		}
		context->wmmaFallbackTouchedShared = true;
	}

	// Conditional DX12 command-list device-mismatch guard (ReShade 6.8 + RenoDX startup safety):
	// Fast path keeps matching command lists untouched; only unwraps when cmdList's device differs from context device.
	ID3D12GraphicsCommandList* execCmdList = cmdList;
	ComPtr<ID3D12GraphicsCommandList> unwrappedCmdList;
	if (cmdList && device)
	{
		ComPtr<ID3D12Device> listDevice;
		const bool gotDevice = SUCCEEDED(cmdList->GetDevice(IID_PPV_ARGS(&listDevice))) && listDevice;
		if (XeFgEnabler::ShouldAttemptCmdListUnwrap(true, true, gotDevice, listDevice.Get() == device.Get()))
		{
			ComPtr<ID3D12GraphicsCommandList> candidate;
			single_overlay::native::Unwrap<ID3D12GraphicsCommandList>(cmdList, candidate);
			ComPtr<ID3D12Device> unwrappedDevice;
			const bool gotUnwrappedDevice = candidate &&
				SUCCEEDED(candidate->GetDevice(IID_PPV_ARGS(&unwrappedDevice))) && unwrappedDevice;
			if (XeFgEnabler::ShouldUseUnwrappedCmdList(
					candidate != nullptr, gotUnwrappedDevice, unwrappedDevice.Get() == device.Get()))
			{
				unwrappedCmdList = std::move(candidate);
				execCmdList = unwrappedCmdList.Get();
				FrameGenerator::RecordOverlayUnwrapped("overlay");
				if (!context->loggedCmdListUnwrap)
				{
					context->loggedCmdListUnwrap = true;
					Log::Info("Unwrapped mismatched D3D12 command list to match XeFG context device (overlay/ReShade guard)");
				}
			}
			else if (!context->loggedCmdListUnwrap)
			{
				context->loggedCmdListUnwrap = true;
				Log::Warn("D3D12 command list device mismatch could not be unwrapped to XeFG context device; keeping original command list");
			}
		}
	}

	// Record the actual execution route for this frame so HUD composite / split-screen / fallback switches log truthfully.
	if (UseCuda(settings.model))
	{
		currentExecRoute = ActiveExecRoute::Cuda;
		currentExecRouteReason = "cuda";
	}
	else if (UseWmmaD3D12Override(settings.model))
	{
		// Unified WMMA D3D12 route: native hardware WMMA (RDNA 3/4 primary, CoopMat: YES) or DP4a/dot4 (RDNA 2 / iGPU, CoopMat: NO).
		currentExecRoute = ActiveExecRoute::D3D12Dot4;
		currentExecRouteReason = xefg_wmma::NativeWmmaActive() ? "d3d12_native_wmma" : "d3d12_dot4";
	}
	else if (UseWmma(settings.model))
	{
		// Fallback to stock D3D12 DXIL when Vulkan bridge fallback cannot run this frame
		// (e.g. post-HUD composite, split-compare, or custom fractional interpolation time).
		currentExecRoute = ActiveExecRoute::D3D12WmmaFallback;
		currentExecRouteReason = needsSplitCompare ? "hud_split_compare"
			: (needsPostHudComposite ? "hud_post_composite"
			: (customInterpTime ? "custom_interp_time" : "vk_bridge_fallback"));
	}
	else
	{
		currentExecRoute = ActiveExecRoute::D3D12Dxil;
		currentExecRouteReason = "d3d12_dxil";
	}

	const auto execCmdType = execCmdList ? execCmdList->GetType() : D3D12_COMMAND_LIST_TYPE_DIRECT;
	static const int envDirectQueueMode = []() noexcept {
		wchar_t buf[16]{};
		const DWORD len = GetEnvironmentVariableW(L"XEFG_INTEL_NATIVE_DIRECT_QUEUE", buf, static_cast<DWORD>(std::size(buf)));
		if (len == 0 || len >= std::size(buf))
			return 0; // auto
		if (buf[0] == L'0' || _wcsicmp(buf, L"false") == 0 || _wcsicmp(buf, L"off") == 0)
			return -1; // disabled
		if (buf[0] == L'1' || _wcsicmp(buf, L"true") == 0 || _wcsicmp(buf, L"on") == 0)
			return 1; // forced
		return 0;
	}();
	const bool useIntelDirectBridge = currentExecRoute == ActiveExecRoute::D3D12Dxil &&
		VulkanPolicy::ShouldUseIntelNativeDirectQueueBridge(
			settings.model, XeFGXmxModel, execCmdType == D3D12_COMMAND_LIST_TYPE_COMPUTE,
			needsPostHudComposite, needsSplitCompare, envDirectQueueMode < 0, envDirectQueueMode > 0);
	context->lastUsedIntelBridge = useIntelDirectBridge;

	// C1b (FakeMichau / Delta-FG): MFG direct-write to game output at frameIndex == 1. Decided once at frameIndex == 1 and held across the pair.
	// Off on Direct3D 12 (MfgDirectOutput, XEFG_MFG_DIRECT_OUTPUT=1 enables), as in Valarck's builds since 131: XeFG says nothing of whether it has
	// written the picture, and where it hasn't, an old one stays there. Over vkd3d-proton it stays on (XEFG_MFG_DIRECT_OUTPUT=0 disables).
	static const VulkanPolicy::MfgDirectEnvMode envMfgDirectMode = []() noexcept {
		char buf[16]{};
		const DWORD len = GetEnvironmentVariableA("XEFG_MFG_DIRECT_OUTPUT", buf, static_cast<DWORD>(std::size(buf)));
		if (len == 0 || len >= std::size(buf))
			return VulkanPolicy::MfgDirectEnvMode::Unset;
		return VulkanPolicy::ParseMfgDirectOutputEnv(std::string_view(buf, len));
	}();
	const auto usedOtherwise = [&](const ID3D12Resource* picture) {
		if (picture == backbuffer)
			return true;
		for (const Frame& frame : context->frames)
			if (picture == frame.hudless.Get() || picture == frame.matchedHudless)
				return true;
		return std::any_of(std::begin(context->outputs), std::end(context->outputs), [&](const auto& own) { return picture == own.Get(); });
	};
	const bool partOnly = context->hasOutputInterpolatedSubrect && VulkanPolicy::IsStrictSubrect(context->outputInterpolatedSubrect,
		static_cast<uint32_t>(rawOutputDesc.Width), rawOutputDesc.Height);
	if (frameCount > 1)
	{
		if (frameIndex == 1)
		{
			context->ClearMfgDirectPair();
			VulkanPolicy::MfgDirectInput mfgIn{};
			mfgIn.frameCount = frameCount;
			mfgIn.frameIndex = frameIndex;
			mfgIn.envMode = envMfgDirectMode;
			mfgIn.defaultEnabled = true; // over vkd3d-proton
			if (!vkd3dInterop)
				mfgIn.defaultEnabled = Plugin::options.mfgDirectOutput.load(std::memory_order_relaxed);
			mfgIn.allowDirectModel = VulkanPolicy::AllowDirectOutputForModel(settings.model, XeFGXmxModel, envForceIntelNativeDirect);
			mfgIn.useVulkanWmma = useVulkanWmma;
			mfgIn.customInterpTime = customInterpTime;
			mfgIn.useIntelDirectBridge = useIntelDirectBridge;
			mfgIn.hasOutput = (output != nullptr);
			mfgIn.outputHasUav = (rawOutputDesc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0;
			mfgIn.outputSampleCount1 = (rawOutputDesc.SampleDesc.Count == 1);
			mfgIn.outputLayoutUnknown = (rawOutputDesc.Layout == D3D12_TEXTURE_LAYOUT_UNKNOWN);
			mfgIn.formatMatches = (TypedFormat(rawOutputDesc.Format) == settings.format);
			mfgIn.hudUavCompat = (!needsPostHudComposite || HudTierPass::IsUavCompatibleFormat(rawOutputDesc.Format));
			if (context->outputs[1])
			{
				const auto slot1Desc = context->outputs[1]->GetDesc();
				mfgIn.sizeMatchesSlot1 = (rawOutputDesc.Width == slot1Desc.Width && rawOutputDesc.Height == slot1Desc.Height);
			}
			mfgIn.aliasesOutputReal = (output != nullptr && outputReal != nullptr && output == outputReal);
			mfgIn.aliasesOtherResource = output != nullptr && usedOtherwise(output);
			mfgIn.strictSubrect = partOnly;

			const auto mfgDec = VulkanPolicy::ShouldUseMfgDirectFirst(mfgIn);
			context->mfgDirectReason = envMfgDirectMode == VulkanPolicy::MfgDirectEnvMode::Unset && !mfgIn.defaultEnabled ? "off_in_menu" : mfgDec.reason;
			if (mfgDec.use)
			{
				context->mfgDirectOut0 = output;
				context->mfgDirectArray[0] = context->mfgDirectOut0.Get();
				for (uint32_t i = 1; i < frameCount && i < MaxFrames; ++i)
					context->mfgDirectArray[i] = context->outputs[i].Get();
				context->mfgDirectPair = true;
				context->directOutput = true;
				params.ppOutputs = context->mfgDirectArray;
			}
			else
			{
				context->directOutput = false;
				if (!makeOutput(0u))
					return InterpolateResult::Failed;
			}
		}
		else
		{
			context->directOutput = false;
			if (context->mfgDirectPair)
				params.ppOutputs = context->mfgDirectArray;
		}
	}
	else if (frameIndex == 1)
	{
		context->ClearMfgDirectPair();
		context->mfgDirectReason = "not_mfg_first";
	}

	// The mod's own composition may write the game's picture itself (OpticalD3d12), whatever XeFG was given
	xefg_mfg_outputs::GameOutput into;
	into.frameCount = frameCount;
	into.vulkan = vkd3dInterop;
	into.on = Plugin::options.composeIntoOutput.load(std::memory_order_relaxed);
	into.xefgWritesIt = context->directOutput;
	into.has = output != nullptr;
	into.uav = rawOutputDesc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && (rawOutputDesc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0 &&
		rawOutputDesc.SampleDesc.Count == 1 && rawOutputDesc.Layout == D3D12_TEXTURE_LAYOUT_UNKNOWN;
	into.sameFormat = rawOutputDesc.Format == settings.format && HudTierPass::IsUavCompatibleFormat(rawOutputDesc.Format);
	into.sameSize = rawOutputDesc.Width == settings.width && rawOutputDesc.Height == settings.height;
	into.isTheRealOne = output != nullptr && output == outputReal;
	into.isAnInput = output != nullptr && usedOtherwise(output);
	into.partOnly = partOnly;
	const char* const intoReason = xefg_mfg_outputs::CheckGameOutput(into);
	const bool offerOutput = std::strcmp(intoReason, "ok") == 0;
	if (frameIndex == frameCount) // with the old way the first one has another
		xefg_mfg_outputs::gReason.store(intoReason, std::memory_order_relaxed);

	// XeFG's XMX network: what of the mod's passes this frame gets
	XmxPasses::Frame passesFrame;
	if (context->passes)
	{
		if (frameIndex == 1 || context->passesPair == 0)
			++context->passesPair;
		const bool wanted = XmxPassesWanted();
		passesFrame = { context->passesPair, frameIndex, frameCount, customInterpTime ? interpolationTime : 0.0f,
			wanted && context->frames[context->current].padSplat, wanted && XeFG::SupportsInterpolationTime(),
			Plugin::options.shareFlows.load(std::memory_order_relaxed) };
		// Sharper motion has no lines of XeFG's and composes no interface
		passesFrame.sharp = wanted && Plugin::options.sharpMotion.load(std::memory_order_relaxed) && settings.uiMode == XEFGD_UI_MODE_AUTO &&
			!Plugin::options.debugLines.load(std::memory_order_relaxed);
		passesFrame.width = settings.width;
		passesFrame.height = settings.height;
		passesFrame.baseX = context->outputBases[frameIndex - 1].x;
		passesFrame.baseY = context->outputBases[frameIndex - 1].y;
	}

	if (useIntelDirectBridge)
	{
		const bool logFirst = !context->loggedFirstExecute;
		ID3D12Resource* srcOut = canWriteDirect ? output : context->outputs[frameIndex - 1].Get();
		if (IntelDirectBridge::Schedule(
				device.Get(), cmdList, unwrappedCmdList.Get(), context, context->handle,
				params, canWriteDirect ? 1u : frameCount, interpolationTime,
				srcOut, output, OutputState, logFirst, settings.model, context->activeModel,
				frameCount, context->maxInterpolatedFrames, static_cast<uint32_t>(rawOutputDesc.Flags), context->uploads.get(),
				context->passes.get(), passesFrame))
		{
			if (logFirst)
				context->loggedFirstExecute = true;
			context->directOutput = true;
			context->consecutiveExecuteFailures = 0;
			outputsLater = true;
			return InterpolateResult::Interpolated;
		}
	}

	if (!context->loggedFirstExecute)
	{
		context->loggedFirstExecute = true;
		const char* cmdTypeName = (execCmdType == D3D12_COMMAND_LIST_TYPE_DIRECT) ? "DIRECT"
			: (execCmdType == D3D12_COMMAND_LIST_TYPE_COMPUTE ? "COMPUTE" : "OTHER");
		const auto& curF = context->frames[context->current];
		const auto mvDesc = curF.mvecs ? curF.mvecs->GetDesc() : (curF.depth ? curF.depth->GetDesc() : D3D12_RESOURCE_DESC{});
		Log::Info("First XeFG::Execute: model={} (active={}), render={}x{}, output={}x{}, cmdList={} ({}), unwrapped={}, canWriteDirect={}, mfgDirectFirst={}, frameCount={}, initMaxFrames={}, outputFlags={:#x}",
			settings.model, context->activeModel, static_cast<uint32_t>(mvDesc.Width), static_cast<uint32_t>(mvDesc.Height),
			settings.width, settings.height, cmdTypeName, static_cast<int>(execCmdType),
			unwrappedCmdList != nullptr, canWriteDirect, context->mfgDirectPair, frameCount, context->maxInterpolatedFrames,
			static_cast<uint32_t>(rawOutputDesc.Flags));
	}

	// v17r38: native D3D12 wmma_gpu_bench (WmmaGpuBench / XEFG_WMMA_GPU_BENCH=1); never on the Vulkan bridge route.
	static const std::wstring envGpuBench = []() {
		wchar_t buf[16]{};
		const DWORD len = GetEnvironmentVariableW(L"XEFG_WMMA_GPU_BENCH", buf, static_cast<DWORD>(std::size(buf)));
		return (len > 0 && len < std::size(buf)) ? std::wstring(buf, len) : std::wstring();
	}();
	const uint32_t benchPair = frameIndex - 1u;
	const bool benchThis = !vkd3dInterop && !useVulkanWmma && execCmdList && benchPair < NativeExecBench::kMaxPairs &&
		VulkanPolicy::ShouldEnableWmmaGpuBench(envGpuBench, Plugin::options.wmmaGpuBench.load(std::memory_order_relaxed)) &&
		nativeExecBench.EnsureReady(device.Get(), execCmdType);
	if (benchThis)
	{
		if (frameIndex == 1)
		{
			const auto& benchF = context->frames[context->current];
			const auto benchMv = benchF.mvecs ? benchF.mvecs->GetDesc() : (benchF.depth ? benchF.depth->GetDesc() : D3D12_RESOURCE_DESC{});
			nativeExecBench.BeginBatch(frameCount, static_cast<uint32_t>(benchMv.Width), static_cast<uint32_t>(benchMv.Height),
				settings.width, settings.height);
		}
		nativeExecBench.Mark(execCmdList, benchPair, false);
	}

	bool usedDot4 = false;
	const char* dot4SkipReason = "d3d12_override_skipped";
	const bool tryDot4 = !vkd3dInterop && currentExecRoute == ActiveExecRoute::D3D12Dot4 &&
		settings.model == MfgKernels::MfgModel && xefg_wmma::UsesD3D12Dot4Override() &&
		!gAbForceBaselineDot4.load(std::memory_order_relaxed);
	const bool tryCuda = !vkd3dInterop && currentExecRoute == ActiveExecRoute::Cuda &&
		settings.model == MfgKernels::MfgModel && xefg_cuda::Installed();
	static const bool sFlowTimeHalfEnv = []() noexcept {
		wchar_t buf[16]{};
		const DWORD len = GetEnvironmentVariableW(L"XEFG_FLOW_TIME_HALF", buf, static_cast<DWORD>(std::size(buf)));
		return len > 0 && len < std::size(buf) && VulkanPolicy::IsOnWord(std::wstring_view(buf, len));
	}();
	// v17r56b: in-game A/B runner + zero-stall 16-real-frame GPU ring profiler.
	// Active ONLY when XEFG_GPU_PROFILER=1 or dlssg_to_xefg_ab.txt exists next to the DLL.
	if (!abConfigLoaded)
	{
		abConfigLoaded = true;
		const auto abPath = ThisModulePath().parent_path() / L"dlssg_to_xefg_ab.txt";
		std::error_code ec;
		if (std::filesystem::exists(abPath, ec))
		{
			std::ifstream f(abPath, std::ios::binary);
			if (f.is_open())
			{
				std::string txt((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
				abConfig = xefg_ab::ParseAbConfig(txt);
				for (const auto& w : abConfig.warnings)
					Log::Warn("In-game A/B config: {}", w);
				if (abConfig.valid)
				{
					abState.Init(abConfig);
					abSetStats.clear();
					for (const auto& s : abConfig.hotSets)
						abSetStats.push_back({ s.name, {}, {}, false, false, 0u });
					Log::Info("In-game A/B armed: {} hot sets (frames={}, warmup={}, delay={}, passes={})",
						abConfig.hotSets.size(), abConfig.frames, abConfig.warmup, abConfig.delay, abConfig.passes ? 1 : 0);
					if (abConfig.passes)
						Log::Info("In-game A/B pass timing active (max {} passes/exec via ExecuteDot4/CUDA; use passes=0 for total GPU ms comparisons)", xefg_ab::kMaxPassesPerExec);
				}
				else
				{
					Log::Warn("In-game A/B disabled: dlssg_to_xefg_ab.txt needs at least 2 valid hot-swappable sets");
				}
			}
		}
	}
	static const bool sGpuProfilerEnv = []() noexcept {
		wchar_t buf[16]{};
		const DWORD len = GetEnvironmentVariableW(L"XEFG_GPU_PROFILER", buf, static_cast<DWORD>(std::size(buf)));
		return len > 0 && len < std::size(buf) && VulkanPolicy::IsOnWord(std::wstring_view(buf, len));
	}();
	const bool abActive = abConfig.valid;
	xefg_measure::SetRouteAbActive(abActive);
	if (!vkd3dInterop && frameIndex == 1u && xefg_measure::WantsRealFrames())
	{
		xefg_ab::FeatureFrameInfo mInfo{};
		// EvaluateFeature may have opened this pair's profiler frame already
		mInfo.realFrameId = abProfilerBeganThisPair ? profilerRealFrameSeq : profilerRealFrameSeq + 1u;
		mInfo.mult = frameCount + 1u;
		mInfo.width = static_cast<uint32_t>(outputDesc.Width);
		mInfo.height = outputDesc.Height;
		mInfo.resetHistory = (params.next.resetHistory != 0u);
		mInfo.fgActive = true;
		xefg_measure::SessionMeta mMeta{};
		mMeta.gpu = xefg_wmma::Snapshot().gpuName;
		mMeta.driver = xefg_measure::DriverVersion(device.Get());
		mMeta.card = xefg_measure::CardOf(device.Get());
		mMeta.mult = frameCount + 1u;
		mMeta.width = static_cast<uint32_t>(outputDesc.Width);
		mMeta.height = outputDesc.Height;
		xefg_measure::OnRealFrame(xefg_measure::Route::DlssgD3D12, mInfo, mMeta);
	}
	const bool measureActive = !vkd3dInterop && !abActive && xefg_measure::IsMeasuringOnRoute(xefg_measure::Route::DlssgD3D12);
	const bool profileThis = !vkd3dInterop && (sGpuProfilerEnv || abActive || measureActive) && execCmdList &&
		(abProfiler.IsActive() || abProfiler.Initialize(device.Get(), nullptr, execCmdType));
	if (abActive)
	{
		if (frameIndex == 1u)
		{
			const uint32_t nextIdx = abState.schedule[abState.schedulePos];
			const auto& nextSet = abConfig.hotSets[nextIdx];
			bool unavail = false;
			const bool wantFlowScale = nextSet.flowTime && (frameCount >= FallbackFlowScale::kMinMultiGenFrames || customInterpTime);
			bool setReady = false;
			if (nextSet.route == xefg_ab::AbRoute::Cuda)
			{
				setReady = tryCuda;
				if (!setReady)
					unavail = true;
			}
			else
			{
				setReady = xefg_wmma::CheckAbSetReadiness(
					static_cast<uint8_t>(nextSet.route), nextSet.chain, unavail, wantFlowScale);
			}
			const auto step = xefg_ab::NextState(abState, abConfig, /*isPairStart=*/true, setReady);
			abLatchedSetIdx = step.activeSetIndex;
			abLatchedRoute = static_cast<uint8_t>(abConfig.hotSets[abLatchedSetIdx].route);
			abLatchedChain = abConfig.hotSets[abLatchedSetIdx].chain;
			abLatchedFlowTime = abConfig.hotSets[abLatchedSetIdx].flowTime;
			abLatchedCounting = step.counting;
			abLatchedW32Mask = abConfig.hotSets[abLatchedSetIdx].w32Mask;
			abLatchedW64Mask = abConfig.hotSets[abLatchedSetIdx].w64Mask;
			if (step.setNotReady && abLatchedSetIdx < abSetStats.size())
			{
				abSetStats[abLatchedSetIdx].notReady = true;
				if (unavail)
					abSetStats[abLatchedSetIdx].unavailable = true;
			}
			auto beginPassCb = [](void* user, ID3D12GraphicsCommandList* cl, const char* nm) noexcept {
				if (user) static_cast<xefg_ab::GpuProfiler*>(user)->BeginPass(cl, nm);
			};
			auto endPassCb = [](void* user, ID3D12GraphicsCommandList* cl) noexcept {
				if (user) static_cast<xefg_ab::GpuProfiler*>(user)->EndPass(cl);
			};
			xefg_wmma::SetAbPairState(true, abLatchedRoute, abLatchedChain,
				(profileThis && abConfig.passes) ? &abProfiler : nullptr,
				(profileThis && abConfig.passes) ? +beginPassCb : nullptr,
				(profileThis && abConfig.passes) ? +endPassCb : nullptr,
				abLatchedW32Mask, abLatchedW64Mask);
			xefg_cuda::SetAbPairState(tryCuda,
				abLatchedRoute == static_cast<uint8_t>(xefg_ab::AbRoute::Cuda),
				(profileThis && abConfig.passes && tryCuda) ? &abProfiler : nullptr,
				(profileThis && abConfig.passes && tryCuda) ? +beginPassCb : nullptr,
				(profileThis && abConfig.passes && tryCuda) ? +endPassCb : nullptr);

			if (step.flushCsv)
			{
				auto writeAtomic = [](const std::filesystem::path& dst, const std::string& content) {
					auto tmp = dst;
					tmp += L".tmp";
					std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
					if (f.is_open())
					{
						f.write(content.data(), static_cast<std::streamsize>(content.size()));
						f.flush();
						f.close();
						MoveFileExW(tmp.wstring().c_str(), dst.wstring().c_str(), MOVEFILE_REPLACE_EXISTING);
					}
				};
				const auto baseDir = ThisModulePath().parent_path();
				writeAtomic(baseDir / L"dlssg_to_xefg_ab.csv", xefg_ab::FormatAbSummaryCsv(abSetStats));
				if (abConfig.passes)
					writeAtomic(baseDir / L"dlssg_to_xefg_ab_passes.csv", xefg_ab::FormatAbPassesCsv(abPassStats));
				Log::Info("In-game A/B round {} flushed to dlssg_to_xefg_ab.csv", abState.roundIndex);
			}
		}
		else
		{
			// Frames 2..N of the same pair strictly keep the latched route & counting state.
			(void)xefg_ab::NextState(abState, abConfig, /*isPairStart=*/false, true);
		}
	}
	if (profileThis)
	{
		if (frameIndex == 1u)
		{
			if (abProfilerBeganThisPair)
			{
				abProfiler.UpdateRealFrameMeta(abActive ? abLatchedSetIdx : 0u, frameCount,
					abActive ? abLatchedCounting : measureActive);
			}
			else
			{
				abProfiler.BeginRealFrame(++profilerRealFrameSeq, abActive ? abLatchedSetIdx : 0u, frameCount,
					abActive ? abLatchedCounting : measureActive,
					[this, abActive](const xefg_ab::CompletedFrameSample& s) {
						if (!abActive && s.realFrameMs > 0.0)
							xefg_measure::OnGpuSample(xefg_measure::Route::DlssgD3D12, s.realFrameId, s.realFrameMs);
						if (!abActive || !s.counting || s.setId >= abSetStats.size())
							return;
						auto& dst = abSetStats[s.setId];
						dst.realFrameMs.push_back(s.realFrameMs);
						dst.passOverflow += s.passOverflow;
						for (uint32_t gi = 0; gi < s.genFrameCount; ++gi)
							dst.genFrameMs.push_back(s.genFrameMs[gi]);
						for (uint32_t pi = 0; pi < s.passCount; ++pi)
						{
							const char* pName = s.passes[pi].name ? s.passes[pi].name : "unnamed";
							const uint32_t pFrameIdx = s.passes[pi].frameIndex;
							auto it = std::find_if(abPassStats.begin(), abPassStats.end(),
								[&](const xefg_ab::AbPassStats& ps) {
									return ps.setName == dst.name && ps.frameIndex == pFrameIdx && ps.passName == pName;
								});
							if (it == abPassStats.end())
								abPassStats.push_back({ dst.name, pFrameIdx, pName, s.passes[pi].ms, 1u });
							else { it->sumMs += s.passes[pi].ms; ++it->calls; }
						}
					});
				abProfilerBeganThisPair = true;
			}
		}
		const bool passTimingHookActive = tryDot4 || tryCuda;
		static bool sPureExecPassNoteLogged = false;
		if (abActive && abConfig.passes && !passTimingHookActive && !sPureExecPassNoteLogged)
		{
			sPureExecPassNoteLogged = true;
			Log::Info("In-game A/B pass timing skipped on pure XeFG::Execute route (no dispatch hook; total GPU ms still recorded)");
		}
		abProfiler.BeginExecute(execCmdList, frameIndex - 1u, abActive && !measureActive && abConfig.passes && passTimingHookActive);
	}
	// Flow retiming requires the recognized flow PSOs. Model 16 captures so far share the field and do not match them.
	// 2x (frameCount == 1, no custom interpolationTime) stays 0.0f (unchanged).
	const bool forceFlowTimeHalf = abActive ? abLatchedFlowTime : sFlowTimeHalfEnv;
	const float model16FlowTime = (tryDot4 && forceFlowTimeHalf)
		? FallbackFlowScale::ComputeFlowTime(interpolationTime, frameIndex, frameCount, /*forceMultiGen=*/true)
		: 0.0f;
	const auto execEffPath = EffectiveD3D12Path(Plugin::xmxSupport.load(std::memory_order_relaxed) == Plugin::XmxSupport::Supported);
	const bool dp4aPerfDegraded = (execEffPath == Plugin::Path::Dp4aPerformance) && xefg_dp4a_perf::IsDegradedToFallback();
	const auto execRuntimePath = dp4aPerfDegraded ? Plugin::Path::Fallback : execEffPath;
	const auto execSplatOverride = xefg_splat_policy::ReadSplatPadOverride();
	const auto dp4aFeat = xefg_dp4a_perf::ResolveDp4aFeatures({
		static_cast<int32_t>(execRuntimePath),
		Plugin::options.shareFlows.load(std::memory_order_relaxed),
		Plugin::options.shareFlowsExplicit.load(std::memory_order_relaxed),
		static_cast<int8_t>(execSplatOverride),
		dp4aPerfDegraded,
		!context->frames[context->current].halved && xefg_optical_d3d12::WantsColumnSplat()
	});
	const bool useShareFlowsForDp4a = (settings.model == MfgKernels::Dp4aModel) && dp4aFeat.wantShareFlows && !context->passes;
	const bool wantDp4aFlowUp = (settings.model == MfgKernels::Dp4aModel) && dp4aFeat.wantFlowUp && !context->passes;
	if (!dp4aDotProbed)
	{
		dp4aDotProbed = true;
		const uint32_t vid = Plugin::gpuVendorId.load(std::memory_order_relaxed);
		if (!vkd3dInterop)
		{
			waveMatrixProbe = xefg_wave_matrix::Probe(device.Get(), vid, MfgKernels::ProgramsDirectory());
			const auto& dotDecision = waveMatrixProbe.dot;
			const auto wmmaSnap = xefg_wmma::Snapshot();
			if (wmmaSnap.arch != xefg_wmma::Arch::Unknown)
			{
				const bool dotIsRdna2 = dotDecision.archName && std::string_view(dotDecision.archName) == "rdna2";
				if (xefg_wmma::IsRdna2() != dotIsRdna2)
				{
					static std::atomic<bool> sArchMismatchLogged{ false };
					if (!sArchMismatchLogged.exchange(true, std::memory_order_relaxed))
					{
						Log::Warn("dot_port \"warning\":\"arch_mismatch\",\"adapter_arch\":\"{}\",\"wmma_rdna2\":{},\"device_hex\":\"0x{:04X}\"",
							dotDecision.archName ? dotDecision.archName : "other",
							xefg_wmma::IsRdna2() ? "true" : "false", dotDecision.deviceId & 0xFFFFu);
					}
				}
			}
		}
		else
		{
			waveMatrixProbe = {};
		}
	}
	const auto netPortPref = xefg_network_port::ClampBackendPref(
		Plugin::options.networkPortBackend.load(std::memory_order_relaxed));
	const bool model16UNet = settings.model == MfgKernels::MfgModel && Plugin::options.model16UNet.load(std::memory_order_relaxed);
	const auto netPortDecision = xefg_network_port::ResolveNetworkPortBackend({
		static_cast<int32_t>(execRuntimePath),
		settings.model,
		!vkd3dInterop && (currentExecRoute == ActiveExecRoute::D3D12Dxil || (currentExecRoute == ActiveExecRoute::D3D12Dot4 && settings.model == MfgKernels::MfgModel)),
		dp4aPerfDegraded,
		xefg_dp4a_perf::IsDisabledByEnv(),
		xefg_dp4a_perf::IsPortDisabledByEnv(),
		netPortPref,
		waveMatrixProbe.dot.level,
		waveMatrixProbe.dot.waveSize,
		waveMatrixProbe.hasLinAlgPrereqs,
		waveMatrixProbe.selfTestK16Passed,
		waveMatrixProbe.selfTestK32Passed,
		waveMatrixProbe.shapePref,
		waveMatrixProbe.linAlgRtx50,
		model16UNet,
		model16UNet && xefg_wmma::MatrixNetworksRun()
	});
	xefg_dp4a_port::SetTimed(netPortPref == xefg_network_port::NetworkPortBackendPref::Auto);
	if ((settings.model == MfgKernels::Dp4aModel || model16UNet) && !loggedNetworkPort)
	{
		loggedNetworkPort = true;
		Log::Info("network_port {}", xefg_network_port::FormatNetworkPortLog(netPortDecision, netPortPref));
	}
	const float fallbackFlowTime = (!tryDot4 && currentExecRoute == ActiveExecRoute::D3D12Dxil &&
		(wantDp4aFlowUp || (settings.model == MfgKernels::MfgModel && forceFlowTimeHalf)))
		? FallbackFlowScale::ComputeFlowTime(interpolationTime, frameIndex, frameCount,
			/*forceMultiGen=*/(settings.model == MfgKernels::MfgModel) || useShareFlowsForDp4a)
		: 0.0f;
	const auto result = [&]() {
		Log::ScopedDredEvent dredExecEvent(execCmdList, tryDot4 ? L"dlssg-to-xefg: execute-dot4" : L"dlssg-to-xefg: execute");
		ExecuteGuard::CallContext guardCtx{};
		guardCtx.model = static_cast<uint32_t>(settings.model);
		guardCtx.route = static_cast<uint32_t>(currentExecRoute);
		guardCtx.frameIndex = frameIndex;
		guardCtx.frameCount = frameCount;
		guardCtx.pairFirst = frameIndex;
		guardCtx.pairFrames = frameCount;
		guardCtx.flowTime = tryDot4 ? model16FlowTime : fallbackFlowTime;
		guardCtx.adoptCuda = !vkd3dInterop && (currentExecRoute == ActiveExecRoute::Cuda);
		guardCtx.tryDot4 = tryDot4;
		guardCtx.padSplat = !context->passes && context->frames[context->current].padSplat;
		if (vkd3dInterop)
			Vkd3dInterop::PadSplat(device.Get(), guardCtx.padSplat);
		const bool dp4aDotPortActive = (netPortDecision.backend != xefg_network_port::NetworkPortBackend::None);
		guardCtx.dp4aDotPort = dp4aDotPortActive;
		guardCtx.dp4aDotWaveSize = netPortDecision.dotWaveSize;
		guardCtx.dp4aPortBackend = static_cast<uint8_t>(netPortDecision.backend);
		guardCtx.dp4aLinAlgShape = static_cast<uint8_t>(netPortDecision.linAlgShape);
		guardCtx.dp4aLinAlgRtx50 = netPortDecision.linAlgRtx50;
		guardCtx.shareFlows = useShareFlowsForDp4a;
		guardCtx.shareFlowsMode = ExecuteGuard::SelectShareFlowsMode(/*isVulkan=*/false, /*isDx12Host=*/false);
		guardCtx.shareGeneration = context->shareFlowsGeneration;
		guardCtx.opticalD3d12 = !vkd3dInterop && xefg_optical_d3d12::IsEnabledOrProbe();
		guardCtx.realPair = cleanerUiRealPair;
		guardCtx.pairReset = (params.next.resetHistory != 0u);
		guardCtx.runCleanerUi = !vkd3dInterop && hudDecision.runCleanerUi && !cleanerUiWaits;
		if (const Frame &older = context->frames[context->PrevIndex()], &newer = context->frames[context->current];
			guardCtx.runCleanerUi && hudDecision.cleanerUiByImage && older.hudlessWhole && newer.hudlessWhole &&
			(older.adaptedHudless != nullptr) == (newer.adaptedHudless != nullptr))
		{
			guardCtx.cleanerUiPictures[0] = (older.adaptedHudless ? older.adaptedHudless : older.hudless).Get();
			guardCtx.cleanerUiPictures[1] = (newer.adaptedHudless ? newer.adaptedHudless : newer.hudless).Get();
			if (cleanerUiFeeds)
			{
				guardCtx.cleanerUiShown[0] = older.backbuffer.Get();
				guardCtx.cleanerUiShown[1] = newer.backbuffer.Get();
			}
		}
		else if (guardCtx.runCleanerUi && !hudDecision.cleanerUiByImage && context->pairValid && older.alphaHudless && newer.alphaHudless)
		{
			guardCtx.cleanerUiPictures[0] = older.alphaHudless.Get();
			guardCtx.cleanerUiPictures[1] = newer.alphaHudless.Get();
			guardCtx.cleanerUiPicturesByAlpha = true;
		}
		guardCtx.runCleanerUiProbe = !vkd3dInterop && hudDecision.runCleanerUiProbe;
		guardCtx.cleanerUiLayer = Plugin::options.cleanerUiLayer.load(std::memory_order_relaxed);
		const uint64_t composedBefore = cleanerUiFeeds ? xefg_optical_d3d12::GetStatus().committed : 0ull;
		const uint64_t cleanerCommitsBefore = guardCtx.runCleanerUi ? xefg_optical_d3d12::GetStatus().cleanerUiFrames : 0ull;
		guardCtx.dot4SkipReason = dot4SkipReason;
		guardCtx.gameOutput = offerOutput ? output : nullptr;
		ExecuteGuard::CallScope guardScope(guardCtx, context->handle, execCmdList, params);
		const auto res = [&]
			{
				const XmxUploads::Scope uploads(context->uploads.get(), execCmdList, params);
				XmxPasses::Scope passes(context->passes.get(), execCmdList, passesFrame);
				const auto executed = XeFG::Execute(context->handle, execCmdList, params, passes.Time(interpolationTime));
				passes.Finish(executed == XEFGD_RESULT_SUCCESS);
				return executed;
			}();
		if (res == XEFGD_RESULT_SUCCESS)
			xefg_cuda::NoteDeltaWarpD3d12Execute();
		guardScope.Finish(res);
		composedIntoOutput = guardCtx.wroteGameOutput && res == XEFGD_RESULT_SUCCESS;
		// XeFG's own composition has no interface then: it gets the newer frame's
		interfaceMissing = cleanerUiFeeds && xefg_optical_d3d12::GetStatus().committed <= composedBefore;
		if (guardCtx.runCleanerUi && !xefg_measure::IsMeasuringOnRoute(xefg_measure::Route::DlssgD3D12))
		{
			const bool committed = xefg_optical_d3d12::GetStatus().cleanerUiFrames > cleanerCommitsBefore;
			hudTierState.NotifyCleanerUiCommit(committed);
		}
		if (settings.model == MfgKernels::Dp4aModel)
		{
			const bool actualFlowUp = wantDp4aFlowUp && xefg_wmma::FallbackFlowUpReady();
			const bool actualShareFlows = useShareFlowsForDp4a && !xefg_wmma::ShareFlowsOff();
			const bool actualPaddedSplat = dp4aFeat.allowPaddedSplat && xefg_wmma::PaddedSplatReadyFor(settings.model);
			const bool dp4aPerfActive = (execRuntimePath == Plugin::Path::Dp4aPerformance);
			const uint32_t actualDotParts = dp4aDotPortActive ? xefg_dp4a_port::RunningParts() : 0u;
			const bool anyFeatureActive = actualShareFlows || actualFlowUp || actualPaddedSplat || dp4aDotPortActive;
			if (dp4aPerfActive || dp4aPerfDegraded)
				xefg_dp4a_perf::NoteExecuteOutcome(dp4aPerfActive, anyFeatureActive, res != XEFGD_RESULT_SUCCESS, guardCtx.guardException);
			if (res == XEFGD_RESULT_SUCCESS && !guardCtx.guardException)
			{
				if (dp4aPerfActive && !xefg_dp4a_perf::IsDegradedToFallback())
					xefg_dp4a_perf::RecordDp4aPerfRuntime(actualShareFlows, actualFlowUp, actualPaddedSplat,
						dp4aDotPortActive, actualDotParts);
				else if (execRuntimePath == Plugin::Path::Fallback)
					xefg_dp4a_perf::RecordFallbackRuntime(actualShareFlows, actualFlowUp, actualPaddedSplat, dp4aFeat.conservativeFallback);
			}
		}
		if (tryDot4)
		{
			usedDot4 = guardCtx.usedDot4;
			dot4SkipReason = guardCtx.dot4SkipReason;
		}
		return res;
	}();
	if (profileThis)
		abProfiler.EndExecute(execCmdList);
	if (benchThis)
	{
		nativeExecBench.Mark(execCmdList, benchPair, true);
		if (result == XEFGD_RESULT_SUCCESS)
			nativeExecBench.ResolvePair(execCmdList, benchPair,
				usedDot4 ? (xefg_wmma::NativeWmmaActive()
					? (static_cast<VulkanPolicy::D3D12NativeWmmaBackend>(xefg_wmma::NativeWmmaBackend()) == VulkanPolicy::D3D12NativeWmmaBackend::AmdDriverExt
						? "d3d12_wmma_amd_ext" : "d3d12_wmma_linalg")
					: "d3d12_dot4")
				: "d3d12_xefg");
	}
	if (usedDot4)
	{
		currentExecRoute = ActiveExecRoute::D3D12Dot4;
		if (xefg_wmma::NativeWmmaActive())
		{
			const auto backend = static_cast<VulkanPolicy::D3D12NativeWmmaBackend>(xefg_wmma::NativeWmmaBackend());
			const bool degraded = xefg_wmma::NativeWmmaDegraded();
			currentExecRouteReason = (backend == VulkanPolicy::D3D12NativeWmmaBackend::AmdDriverExt)
				? (degraded ? "d3d12_wmma_amd_ext_degraded" : "d3d12_wmma_amd_ext")
				: (degraded ? "d3d12_wmma_linalg_degraded" : "d3d12_wmma_linalg");
		}
		else if (xefg_wmma::Rdna2HybridActive())
		{
			currentExecRouteReason = "rdna2_hybrid";
		}
		else if (xefg_wmma::Rdna2DefaultStockActive())
		{
			currentExecRouteReason = "stock (rdna2_default; XEFG_RDNA2_DOT4=1 to enable dot4)";
		}
		else
		{
			currentExecRouteReason = xefg_wmma::Dot4SplitActive() ? "rdna2_dot4_split" : (xefg_wmma::Dot4Wave64Active() ? (xefg_wmma::IsRdna2() ? "rdna2_dot4_wave64" : "rdna3_dot4_wave64") : "rdna2_dot4");
		}
	}
	else if (tryDot4)
	{
		currentExecRoute = ActiveExecRoute::D3D12WmmaFallback;
		currentExecRouteReason = dot4SkipReason;
	}

	if (result == XEFGD_RESULT_SUCCESS)
	{
		context->consecutiveExecuteFailures = 0;
		if (const auto rec = execErrDedup.OnSuccess(); rec.hasPrevSummary)
			Log::Info("XeFG Execute recovered (previous error {} repeated {}x)", rec.prevCode, rec.prevSuppressed);
		if (const auto rec = execWarnDedup.OnSuccess(); rec.hasPrevSummary)
			Log::Debug("XeFG Execute warnings cleared (previous warning {} repeated {}x)", rec.prevCode, rec.prevSuppressed);
		if (composedIntoOutput)
			context->directOutput = true;
		return InterpolateResult::Interpolated;
	}

	++context->shareFlowsGeneration;
	xefg_wmma::InvalidateShareFlows(context->handle);

	if (result > 0)
	{
		// Warnings, like prev and next areas differing after a dynamic resolution change
		const auto d = execWarnDedup.Record(static_cast<int32_t>(result), evalInDiagWindow);
		if (d.hasPrevSummary)
			Log::Debug("XeFG Execute warning {} repeated {}x", d.prevCode, d.prevSuppressed);
		if (d.shouldLog)
			Log::Debug("XeFG Execute warning: {}, frame {}/{}", result, frameIndex, frameCount);
		return InterpolateResult::Warning;
	}

	// C1: errors only. A warning keeps the pair alive, and XeFG needs the same ppOutputs array for its later calls.
	context->ClearMfgDirectPair();
	const HRESULT removed = device ? device->GetDeviceRemovedReason() : S_OK;
	if (FAILED(removed))
	{
		Log::Error("XeFG Execute error: {}, frame {}/{} (D3D12 device removed: {} {:#010x}); latching pass-through until device recreation",
			result, frameIndex, frameCount, Log::DeviceRemovedName(static_cast<uint32_t>(removed)), static_cast<uint32_t>(removed));
		Log::DumpDred(device.Get());
		context->deviceLostLatched = true;
		context->pairValid = false;
		return InterpolateResult::Failed;
	}
	{
		const auto d = execErrDedup.Record(static_cast<int32_t>(result), evalInDiagWindow);
		if (d.hasPrevSummary)
			Log::Error("XeFG Execute error {} repeated {}x", d.prevCode, d.prevSuppressed);
		if (d.shouldLog)
			Log::Error("XeFG Execute error: {}, frame {}/{}", result, frameIndex, frameCount);
	}
	context->pairValid = false;
	if (++context->consecutiveExecuteFailures >= 3u)
	{
		context->stallCooldownEvaluations = 8u;
		context->stallCooldownUntilMs = GetTickCount64() + 300ull;
		context->consecutiveExecuteFailures = 0;
		Log::Warn("XeFG stalled after 3 consecutive Execute errors; bypassing interpolation for >=8 evaluations and >=300ms");
	}
	return InterpolateResult::Failed;
}

bool FrameGenerator::MfgCopiesVerifier::EnsureBuffers(
	ID3D12Device* dev, const D3D12_RESOURCE_DESC& srcDesc, uint32_t& outSrcX, uint32_t& outSrcY) noexcept
{
	if (!dev || srcDesc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D ||
		srcDesc.Width == 0u || srcDesc.Height == 0u || srcDesc.SampleDesc.Count > 1u)
		return false;

	const uint32_t w = static_cast<uint32_t>(std::min<uint64_t>(srcDesc.Width, xefg_mfg_copies::kVerifyTileSize));
	const uint32_t h = std::min<uint32_t>(srcDesc.Height, xefg_mfg_copies::kVerifyTileSize);
	outSrcX = static_cast<uint32_t>((srcDesc.Width - w) / 2u);
	outSrcY = (srcDesc.Height - h) / 2u;

	D3D12_RESOURCE_DESC tileDesc{};
	tileDesc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
	tileDesc.Width = w;
	tileDesc.Height = h;
	tileDesc.DepthOrArraySize = 1u;
	tileDesc.MipLevels = 1u;
	tileDesc.Format = TypedFormat(srcDesc.Format);
	tileDesc.SampleDesc.Count = 1u;
	tileDesc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;

	D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
	UINT numRows = 0u;
	UINT64 rowSizeBytes = 0u;
	UINT64 totalBytes = 0u;
	dev->GetCopyableFootprints(&tileDesc, 0u, 1u, 0u, &fp, &numRows, &rowSizeBytes, &totalBytes);
	if (totalBytes == 0u || totalBytes == UINT64_MAX || numRows == 0u || rowSizeBytes == 0u ||
		rowSizeBytes > fp.Footprint.RowPitch)
		return false;

	if (!tileBuf1 || !tileBuf2 || totalBytes > allocatedBytes)
	{
		tileBuf1.Reset();
		tileBuf2.Reset();
		D3D12_HEAP_PROPERTIES hp{};
		hp.Type = D3D12_HEAP_TYPE_READBACK;
		D3D12_RESOURCE_DESC bd{};
		bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
		bd.Width = totalBytes;
		bd.Height = 1u;
		bd.DepthOrArraySize = 1u;
		bd.MipLevels = 1u;
		bd.SampleDesc.Count = 1u;
		bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
		if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd,
				D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&tileBuf1))) || !tileBuf1 ||
			FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd,
				D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&tileBuf2))) || !tileBuf2)
		{
			tileBuf1.Reset();
			tileBuf2.Reset();
			allocatedBytes = 0u;
			return false;
		}
		allocatedBytes = totalBytes;
	}
	footprint = fp;
	tileW = w;
	tileH = numRows;
	rowBytes = static_cast<uint32_t>(rowSizeBytes);
	return true;
}

void FrameGenerator::MfgCopiesVerifier::RecordTileCopy(
	ID3D12GraphicsCommandList* cmdList, ID3D12Resource* src,
	D3D12_RESOURCE_STATES srcState, ID3D12Resource* dstBuf, uint32_t srcX, uint32_t srcY) noexcept
{
	if (!cmdList || !src || !dstBuf)
		return;
	if (srcState != D3D12_RESOURCE_STATE_COPY_SOURCE)
	{
		D3D12_RESOURCE_BARRIER b{};
		b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
		b.Transition.pResource = src;
		b.Transition.Subresource = 0u;
		b.Transition.StateBefore = srcState;
		b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
		cmdList->ResourceBarrier(1u, &b);
	}

	D3D12_TEXTURE_COPY_LOCATION dstLoc{};
	dstLoc.pResource = dstBuf;
	dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
	dstLoc.PlacedFootprint = footprint;

	D3D12_TEXTURE_COPY_LOCATION srcLoc{};
	srcLoc.pResource = src;
	srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
	srcLoc.SubresourceIndex = 0u;

	D3D12_BOX box{};
	box.left = srcX;
	box.top = srcY;
	box.front = 0u;
	box.right = srcX + tileW;
	box.bottom = srcY + tileH;
	box.back = 1u;
	cmdList->CopyTextureRegion(&dstLoc, 0u, 0u, 0u, &srcLoc, &box);

	if (srcState != D3D12_RESOURCE_STATE_COPY_SOURCE)
	{
		D3D12_RESOURCE_BARRIER b{};
		b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
		b.Transition.pResource = src;
		b.Transition.Subresource = 0u;
		b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
		b.Transition.StateAfter = srcState;
		cmdList->ResourceBarrier(1u, &b);
	}
}

bool FrameGenerator::MfgCopiesVerifier::CompareReadyTiles(bool& outIdentical) noexcept
{
	if (!tileBuf1 || !tileBuf2 || tileH == 0u || rowBytes == 0u)
		return false;
	D3D12_RANGE readRange{ 0u, static_cast<SIZE_T>(allocatedBytes) };
	D3D12_RANGE writeRange{ 0u, 0u };
	void* p1 = nullptr;
	void* p2 = nullptr;
	if (FAILED(tileBuf1->Map(0u, &readRange, &p1)) || !p1)
		return false;
	if (FAILED(tileBuf2->Map(0u, &readRange, &p2)) || !p2)
	{
		tileBuf1->Unmap(0u, &writeRange);
		return false;
	}
	outIdentical = xefg_mfg_copies::CompareTileRows(
		static_cast<const uint8_t*>(p1), static_cast<const uint8_t*>(p2),
		tileH, rowBytes, footprint.Footprint.RowPitch);
	tileBuf2->Unmap(0u, &writeRange);
	tileBuf1->Unmap(0u, &writeRange);
	return true;
}

void FrameGenerator::MfgCopiesVerifier::Retire(std::vector<std::shared_ptr<DeferredDestroy::FenceSignal>> signals) noexcept
{
	if (tileBuf1)
		DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(tileBuf1)), false, signals);
	if (tileBuf2)
		DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(tileBuf2)), false, std::move(signals));
	allocatedBytes = 0u;
	pendingIdx1 = false;
	pendingVerify = false;
	pendingCountdown = 0u;
}

bool FrameGenerator::HudPassProfiler::EnsureReady(ID3D12Device* dev, uint64_t clock) noexcept
{
	if (ready)
		return true;
	if (initAttempted || !dev)
		return false;
	initAttempted = true;

	freqHz = clock;
	if (freqHz == 0u)
	{
		D3D12_COMMAND_QUEUE_DESC qd{};
		qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
		ComPtr<ID3D12CommandQueue> tmpQueue;
		if (FAILED(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&tmpQueue))) || !tmpQueue)
			return false;
		if (FAILED(tmpQueue->GetTimestampFrequency(&freqHz)) || freqHz == 0)
			return false;
	}

	D3D12_QUERY_HEAP_DESC hd{};
	hd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
	hd.Count = kSlots * kQueriesPerSlot;
	if (FAILED(dev->CreateQueryHeap(&hd, IID_PPV_ARGS(&queryHeap))) || !queryHeap)
		return false;

	D3D12_HEAP_PROPERTIES rbHeap{ D3D12_HEAP_TYPE_READBACK };
	D3D12_RESOURCE_DESC rbDesc{};
	rbDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
	rbDesc.Width = static_cast<uint64_t>(kSlots) * kQueriesPerSlot * sizeof(uint64_t);
	rbDesc.Height = 1;
	rbDesc.DepthOrArraySize = 1;
	rbDesc.MipLevels = 1;
	rbDesc.SampleDesc.Count = 1;
	rbDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
	if (FAILED(dev->CreateCommittedResource(&rbHeap, D3D12_HEAP_FLAG_NONE, &rbDesc,
		D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&readback))) || !readback)
	{
		queryHeap.Reset();
		return false;
	}

	void* ptr = nullptr;
	if (FAILED(readback->Map(0, nullptr, &ptr)) || !ptr)
	{
		readback.Reset();
		queryHeap.Reset();
		return false;
	}
	mapped = static_cast<const uint64_t*>(ptr);
	ready = true;
	return true;
}

float FrameGenerator::HudPassProfiler::PollAndAdvance() noexcept
{
	float read = 0.0f;
	if (!ready || !mapped || freqHz == 0)
		return read;
	slot = (slot + 1u) % kSlots;
	if (framesRecorded >= kSlots && slotValid[slot])
	{
		const uint64_t* q = mapped + static_cast<size_t>(slot) * kQueriesPerSlot;
		// Verify the GPU actually finished resolving this 4-frame-old slot (new monotonic end timestamp > start)
		if (q[5] == 0 || q[5] == lastConsumedEnd[slot] || q[5] <= q[0])
			return read;
		lastConsumedEnd[slot] = q[5];
		const double tickToMs = 1000.0 / static_cast<double>(freqHz);
		auto spanMs = [tickToMs](uint64_t a, uint64_t b) noexcept -> float {
			return (b > a) ? static_cast<float>(static_cast<double>(b - a) * tickToMs) : 0.0f;
		};
		const float curTotal = spanMs(q[0], q[5]);
		const float curInterp = spanMs(q[2], q[3]);
		const float curHud = spanMs(q[0], q[1]) + spanMs(q[4], q[5]);
		if (curTotal > 0.0f && curTotal < 100.0f)
		{
			constexpr float kAlpha = 0.15f;
			read = curInterp;
			if (!hasReading)
			{
				totalMs = curTotal;
				interpMs = curInterp;
				hudMs = curHud;
				hasReading = true;
			}
			else
			{
				totalMs += kAlpha * (curTotal - totalMs);
				interpMs += kAlpha * (curInterp - interpMs);
				hudMs += kAlpha * (curHud - hudMs);
			}
		}
	}
	slotValid[slot] = false;
	return read;
}

void FrameGenerator::HudPassProfiler::Mark(ID3D12GraphicsCommandList* cmdList, uint32_t idx) noexcept
{
	if (!ready || !cmdList || idx >= kQueriesPerSlot)
		return;
	cmdList->EndQuery(queryHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, slot * kQueriesPerSlot + idx);
}

void FrameGenerator::HudPassProfiler::ResolveSlot(ID3D12GraphicsCommandList* cmdList) noexcept
{
	if (!ready || !cmdList)
		return;
	const uint32_t base = slot * kQueriesPerSlot;
	cmdList->ResolveQueryData(queryHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, base, kQueriesPerSlot,
		readback.Get(), static_cast<uint64_t>(base) * sizeof(uint64_t));
	slotValid[slot] = true;
	++framesRecorded;
}

bool FrameGenerator::CompletionStampDiag::EnsureReady(ID3D12Device* dev) noexcept
{
	if (ready)
		return true;
	if (initAttempted || !dev)
		return false;
	initAttempted = true;

	D3D12_HEAP_PROPERTIES rbHeap{ D3D12_HEAP_TYPE_READBACK };
	D3D12_RESOURCE_DESC rbDesc{};
	rbDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
	rbDesc.Width = 256u;
	rbDesc.Height = 1;
	rbDesc.DepthOrArraySize = 1;
	rbDesc.MipLevels = 1;
	rbDesc.SampleDesc.Count = 1;
	rbDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
	if (FAILED(dev->CreateCommittedResource(&rbHeap, D3D12_HEAP_FLAG_NONE, &rbDesc,
		D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&readback))) || !readback)
	{
		return false;
	}
	void* ptr = nullptr;
	if (FAILED(readback->Map(0, nullptr, &ptr)) || !ptr)
	{
		readback.Reset();
		return false;
	}
	mapped = static_cast<const uint32_t*>(ptr);
	ready = true;
	return true;
}

void FrameGenerator::CompletionStampDiag::RecordAndPoll(ID3D12Device* dev, ID3D12GraphicsCommandList* cmdList) noexcept
{
	if (!dev || !cmdList || cmdList->GetType() == D3D12_COMMAND_LIST_TYPE_COPY)
		return;
	if (!EnsureReady(dev) || !mapped || !readback)
		return;

	const uint32_t slot = ring.NextSlot();
	ring.ConsumeSlot(slot, mapped);

	ComPtr<ID3D12GraphicsCommandList2> cmdList2;
	const bool hasCmdList2 = SUCCEEDED(cmdList->QueryInterface(IID_PPV_ARGS(&cmdList2))) && cmdList2;
	const uint32_t stampVal = ring.PrepareStamp(slot, hasCmdList2);
	if (hasCmdList2 && stampVal != 0u)
	{
		D3D12_WRITEBUFFERIMMEDIATE_PARAMETER wp{};
		wp.Dest = readback->GetGPUVirtualAddress() + static_cast<uint64_t>(slot) * sizeof(uint32_t);
		wp.Value = stampVal;
		const D3D12_WRITEBUFFERIMMEDIATE_MODE mode = D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT;
		cmdList2->WriteBufferImmediate(1u, &wp, &mode);
	}
	else if (!hasCmdList2 && !loggedNoCmdList2)
	{
		loggedNoCmdList2 = true;
		Log::Info("completion_stamp [D3D12]: ID3D12GraphicsCommandList2 unavailable; skipping stamp (unknown)");
	}
}

void FrameGenerator::CompletionStampDiag::LogAndReset(const char* eventTag) noexcept
{
	// Periodic and context reset: counters only, stamps in flight stay in the ring. Release: classify what is left.
	const bool release = eventTag && std::string_view(eventTag) == "release";
	if (release)
		ring.FlushRemaining(mapped);
	if (ring.TotalSampled() > 0u)
		Log::Info("{}", ring.FormatSummary("D3D12", eventTag));
	if (release)
		ring.Reset(true);
	else
		ring.ResetCounters();
}

bool FrameGenerator::NativeExecBench::EnsureReady(ID3D12Device* dev, D3D12_COMMAND_LIST_TYPE type) noexcept
{
	if (ready)
		return true;
	if (initAttempted || !dev)
		return false;
	initAttempted = true;

	// Ticks per second of the queue type XeFG actually runs on (COMPUTE under Streamline), not a DIRECT queue's.
	D3D12_COMMAND_QUEUE_DESC qd{};
	qd.Type = (type == D3D12_COMMAND_LIST_TYPE_COMPUTE) ? D3D12_COMMAND_LIST_TYPE_COMPUTE : D3D12_COMMAND_LIST_TYPE_DIRECT;
	ComPtr<ID3D12CommandQueue> tmpQueue;
	if (FAILED(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&tmpQueue))) || !tmpQueue ||
		FAILED(tmpQueue->GetTimestampFrequency(&freqHz)) || freqHz == 0)
	{
		Log::Warn("wmma_gpu_bench (d3d12): no timestamp frequency for the {} queue, native bench off",
			qd.Type == D3D12_COMMAND_LIST_TYPE_COMPUTE ? "COMPUTE" : "DIRECT");
		return false;
	}
	queueType = qd.Type;

	D3D12_QUERY_HEAP_DESC hd{};
	hd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
	hd.Count = kSlots * kQueriesPerSlot;
	if (FAILED(dev->CreateQueryHeap(&hd, IID_PPV_ARGS(&queryHeap))) || !queryHeap)
		return false;

	D3D12_HEAP_PROPERTIES rbHeap{ D3D12_HEAP_TYPE_READBACK };
	D3D12_RESOURCE_DESC rbDesc{};
	rbDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
	rbDesc.Width = static_cast<uint64_t>(kSlots) * kQueriesPerSlot * sizeof(uint64_t);
	rbDesc.Height = 1;
	rbDesc.DepthOrArraySize = 1;
	rbDesc.MipLevels = 1;
	rbDesc.SampleDesc.Count = 1;
	rbDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
	if (FAILED(dev->CreateCommittedResource(&rbHeap, D3D12_HEAP_FLAG_NONE, &rbDesc,
		D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&readback))) || !readback)
	{
		queryHeap.Reset();
		return false;
	}
	void* ptr = nullptr;
	if (FAILED(readback->Map(0, nullptr, &ptr)) || !ptr)
	{
		readback.Reset();
		queryHeap.Reset();
		return false;
	}
	mapped = static_cast<const uint64_t*>(ptr);
	ready = true;
	Log::Info("wmma_gpu_bench (d3d12): native XeFG::Execute timing on, {} queue, {} ticks/s",
		queueType == D3D12_COMMAND_LIST_TYPE_COMPUTE ? "COMPUTE" : "DIRECT", freqHz);
	return true;
}

void FrameGenerator::NativeExecBench::BeginBatch(uint32_t genFrames, uint32_t renderW, uint32_t renderH, uint32_t outW, uint32_t outH) noexcept
{
	if (!ready || !mapped)
		return;
	slot = (slot + 1u) % kSlots;
	if (slotPairs[slot] > 0u)
	{
		const uint64_t* q = mapped + static_cast<size_t>(slot) * kQueriesPerSlot;
		const float ms = VulkanPolicy::SumNativeExecBenchSlotMs(q, slotPairs[slot], slotGen[slot], lastConsumedEnd[slot], freqHz);
		if (ms >= 0.0f)
		{
			lastConsumedEnd[slot] = q[2u * slotPairs[slot] - 1u];
			if (activeGen != slotGen[slot])
			{
				activeGen = slotGen[slot];
				window.Reset();
			}
			const auto rep = window.Sample(ms, slotGen[slot]);
			if (rep.ready)
			{
				// Same fields as the Vulkan bridge's wmma_gpu_bench; the batch is the sum of this real frame's
				// XeFG::Execute calls (one per generated frame on the D3D12 route), measured on the game's queue.
				Log::Info(
					"wmma_gpu_bench \"scope\":\"xefg_execute_only\",\"route\":\"{}\",\"queue\":\"{}\",\"render\":\"{}x{}\",\"output\":\"{}x{}\",\"stride\":\"d3d12\",\"batches\":{},\"gen_frames\":{},\"batch_avg_ms\":{:.3f},"
					"\"batch_p50_ms\":{:.3f},\"batch_p95_ms\":{:.3f},\"batch_min_ms\":{:.3f},"
					"\"batch_max_ms\":{:.3f},\"amortized_per_gen_frame_ms\":{:.3f}",
					slotRoute[slot] ? slotRoute[slot] : "d3d12", queueType == D3D12_COMMAND_LIST_TYPE_COMPUTE ? "compute" : "direct",
					renderW, renderH, outW, outH, rep.batches, rep.genFrames, rep.batchAvgMs, rep.batchP50Ms, rep.batchP95Ms,
					rep.batchMinMs, rep.batchMaxMs, rep.perGenFrameAvgMs);
			}
		}
	}
	slotPairs[slot] = 0u;
	slotGen[slot] = genFrames;
	slotRoute[slot] = nullptr;
}

void FrameGenerator::NativeExecBench::Mark(ID3D12GraphicsCommandList* cmdList, uint32_t pair, bool end) noexcept
{
	if (!ready || !cmdList || pair >= kMaxPairs)
		return;
	cmdList->EndQuery(queryHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, slot * kQueriesPerSlot + 2u * pair + (end ? 1u : 0u));
}

void FrameGenerator::NativeExecBench::ResolvePair(ID3D12GraphicsCommandList* cmdList, uint32_t pair, const char* route) noexcept
{
	if (!ready || !cmdList || pair >= kMaxPairs)
		return;
	// Pairs must arrive in order (frameIndex 1..N); an out-of-order pair leaves the slot short so it is skipped.
	if (pair != slotPairs[slot])
		return;
	const uint32_t base = slot * kQueriesPerSlot + 2u * pair;
	cmdList->ResolveQueryData(queryHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, base, 2u,
		readback.Get(), static_cast<uint64_t>(base) * sizeof(uint64_t));
	slotPairs[slot] = pair + 1u;
	slotRoute[slot] = route;
}

FrameGenerator::RealSourceRef FrameGenerator::RealSourceForLaterEval(
	uint32_t evalFrameIndex, ID3D12Resource* gameBackbuffer, bool capturedOnSeparateList) const noexcept
{
	if (context && context->frames[context->current].backbuffer &&
		(capturedOnSeparateList || (context->gameReadsDoneSet && evalFrameIndex > 1u)))
	{
		return { context->frames[context->current].backbuffer.Get(), XeFGInputState, true };
	}
	return { gameBackbuffer, BackbufferState, false };
}

void FrameGenerator::TellSkip(ID3D12GraphicsCommandList* list, ID3D12Resource* buffer, bool skip, bool cut) noexcept
{
	if (vkd3dInterop || !list || !skipMarks.Needs(buffer, skip || cut))
		return;
	const auto desc = buffer->GetDesc();
	D3D12_HEAP_PROPERTIES heap{};
	ComPtr<ID3D12GraphicsCommandList2> list2;
	if (desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || desc.Width < sizeof(uint32_t) || list->GetType() == D3D12_COMMAND_LIST_TYPE_COPY ||
		FAILED(buffer->GetHeapProperties(&heap, nullptr)) || heap.Type == D3D12_HEAP_TYPE_UPLOAD || FAILED(list->QueryInterface(IID_PPV_ARGS(&list2))))
	{
		if (!std::exchange(skipUnable, true))
			Log::Warn("skip_hint \"state\":\"unable\",\"dimension\":{},\"bytes\":{},\"heap\":{}", static_cast<int>(desc.Dimension), desc.Width, static_cast<int>(heap.Type));
		return;
	}
	// As the caller hands over its outputs. One that the CPU reads is always in COPY_DEST
	const bool stays = heap.Type == D3D12_HEAP_TYPE_READBACK;
	D3D12_RESOURCE_BARRIER b{};
	b.Transition = { buffer, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST };
	if (!stays)
		list->ResourceBarrier(1u, &b);
	if (!cut || !sceneCut.Tell(list, buffer))
	{
		const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER value{ buffer->GetGPUVirtualAddress(), skip ? 1u : 0u };
		list2->WriteBufferImmediate(1u, &value, nullptr);
	}
	std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
	if (!stays)
		list->ResourceBarrier(1u, &b);
	if (skip && !std::exchange(skipTold, true))
		Log::Info("skip_hint \"state\":\"told\",\"bytes\":{},\"heap\":{}", desc.Width, static_cast<int>(heap.Type));
}

// Streamline and OptiScaler name the queue that will run the list (DLSSG.CmdQueue, which DLSSNR-AMD's nr_asi_main.cpp goes by as well). The mod
// otherwise learns of queues from two that it makes itself. Those of an overlay, of ReShade or of Streamline itself can be of another kind, and then
// nothing tells when the GPU is done with this list: what it uses was only kept for some frames more, by counting
ID3D12CommandQueue* FrameGenerator::TakeSaidQueue(ID3D12GraphicsCommandList* cmdList, const NGXParameter& params) noexcept
{
	if (vkd3dInterop)
		return nullptr; // a queue of vkd3d-proton's, and the lists are xvk's
	auto* const queue = static_cast<ID3D12CommandQueue*>(params.GetOr<void*>("DLSSG.CmdQueue", nullptr));
	const auto at = reinterpret_cast<uintptr_t>(queue);
	if (at == saidQueue)
		return saidQueueClock != 0u ? queue : nullptr;
	saidQueue = at;
	saidQueueClock = 0u;
	if (!queue)
		return nullptr;
	const auto type = queue->GetDesc().Type;
	const bool fits = type == cmdList->GetType(); // otherwise it can't be the one that runs the list
	const auto watched = fits ? D3D12QueueFence::Watch(queue) : D3D12QueueFence::Watched::No;
	if (fits && (FAILED(queue->GetTimestampFrequency(&saidQueueClock)) || type == D3D12_COMMAND_LIST_TYPE_COPY))
		saidQueueClock = 0u;
	static std::atomic<uint32_t> sLines{ 0u };
	if (sLines.fetch_add(1u, std::memory_order_relaxed) < 12u)
		Log::Info("game_queue {{\"queue\":\"0x{:X}\",\"type\":\"{}\",\"runs_the_list\":{},\"ticks\":{},\"watched\":\"{}\"}}", at,
			type == D3D12_COMMAND_LIST_TYPE_DIRECT ? "direct" : type == D3D12_COMMAND_LIST_TYPE_COMPUTE ? "compute" : type == D3D12_COMMAND_LIST_TYPE_COPY ? "copy" : "other",
			fits, saidQueueClock, watched == D3D12QueueFence::Watched::Already ? "already" : watched == D3D12QueueFence::Watched::New ? "from_now" : "no");
	return saidQueueClock != 0u ? queue : nullptr;
}

NGXResult FrameGenerator::EvaluateFrame(ID3D12GraphicsCommandList* cmdList, const NGXParameter& params)
{
	find_hudless::Skip(cmdList);
	// On vkd3d the lists are xvk's, the mod records no shaders of its own there
	const bool lens = !vkd3dInterop && LensInputs::Needs(params);
	const bool convert = !vkd3dInterop && Hdr16::Needs(params.GetOr<ID3D12Resource*>("DLSSG.Backbuffer", nullptr));
	if (!lens && !lensInputs.Holds() && !convert && !hdr16.Holds())
		return Evaluate(cmdList, params);

	D3D12QueueFence::Install(device.Get());
	DeferredDestroy::ScopedCommandList deferredScope(cmdList);
	auto signals = ActiveGpuSignals();
	if (deferredScope.current && std::find(signals.begin(), signals.end(), deferredScope.current) == signals.end())
		signals.push_back(deferredScope.current);
	DeferredDestroy::ScopedSignals signalsScope(std::move(signals));

	// The depth and the motion vectors distorted like the game's picture, for all that reads them
	const NGXParameter* const distorted = lens ? lensInputs.Begin(device.Get(), cmdList, params) : nullptr;
	if (!lens)
		lensInputs.Drop();
	const NGXParameter& given = distorted ? *distorted : params;

	NGXResult result;
	if (!convert)
	{
		hdr16.Drop();
		result = Evaluate(cmdList, given);
	}
	else
	{
		const NGXParameter* const converted = hdr16.Begin(device.Get(), cmdList, given);
		result = Evaluate(cmdList, converted ? *converted : given);
		if (converted)
			hdr16.End(cmdList, result == NGX_SUCCESS);
	}
	if (distorted)
		lensInputs.End();
	return result;
}

NGXResult FrameGenerator::Evaluate(ID3D12GraphicsCommandList* cmdList, const NGXParameter& params)
{
	StallWatchdog::ScopedEvaluate stallEvaluateScope;
	if (!vkd3dInterop)
	{
		D3D12QueueFence::Install(device.Get());
		D3D12VulkanWmma::PollReap();
	}
	ID3D12CommandQueue* const said = TakeSaidQueue(cmdList, params);
	DeferredDestroy::ScopedCommandList deferredScope(cmdList);
	std::vector<std::shared_ptr<DeferredDestroy::FenceSignal>> evalSignals;
	if (deferredScope.current)
	{
		std::lock_guard lock(activeSignalsMutex);
		activeGpuSignals.erase(
			std::remove_if(activeGpuSignals.begin(), activeGpuSignals.end(),
				[](const std::shared_ptr<DeferredDestroy::FenceSignal>& s) noexcept {
					return !s || s->IsGpuComplete();
				}),
			activeGpuSignals.end());
		if (std::find(activeGpuSignals.begin(), activeGpuSignals.end(), deferredScope.current) == activeGpuSignals.end())
			activeGpuSignals.push_back(deferredScope.current);
		evalSignals = activeGpuSignals;
	}
	if (deferredScope.current)
		AppendWmmaBridgeSignal(evalSignals);
	else
		evalSignals = ActiveGpuSignals(); // Includes the bridge signal already.
	// Bind ALL in-flight queue signals + active Vulkan WMMA bridge fence to every DeferredDestroy::Add inside Evaluate
	// so neither a faster Compute queue nor D3D12->Vulkan overlap frees a texture still read on the GPU.
	DeferredDestroy::ScopedSignals deferredSignalsScope(std::move(evalSignals));

	auto backbuffer = params.GetOr<ID3D12Resource*>("DLSSG.Backbuffer", nullptr);
	auto output = params.GetOr<ID3D12Resource*>("DLSSG.OutputInterpolated", nullptr);
	auto outputReal = params.GetOr<ID3D12Resource*>("DLSSG.OutputReal", nullptr);

	const xefg_time::Lookup interpLookup = XeFG::SupportsInterpolationTime()
		? xefg_time::ResolveDetailed([&params](const char* key, float& value) {
			return params.Get(key, &value) == NGX_SUCCESS;
		}) : xefg_time::Lookup{};
	if (interpLookup.source == xefg_time::Source::Current)
		++interpTimeStats.fiKey;
	else if (interpLookup.source == xefg_time::Source::Legacy)
		++interpTimeStats.dlssgKey;
	if (interpLookup.explicitZero)
		++interpTimeStats.explicitZero;
	if (interpLookup.value > 0.0f && interpLookup.value < 1.0f)
		++interpTimeStats.fractionalT;
	const float interpolationTime = interpLookup.value;

	auto setInputsCapturedParam = [&](uint32_t val) noexcept {
		// NGX param map is writable; upstream writes InputsCaptured the same way
		const_cast<NGXParameter&>(params).Set("OptiScaler.DLSSG.InputsCaptured", val);
	};
	auto setCaptureListUsedParam = [&](uint32_t val) noexcept {
		const_cast<NGXParameter&>(params).Set("OptiScaler.DLSSG.CaptureListUsed", val);
	};
	setInputsCapturedParam(0u);
	setCaptureListUsedParam(0u);
	auto* rawCaptureList = static_cast<ID3D12GraphicsCommandList*>(
		params.GetOr<void*>("OptiScaler.DLSSG.CaptureList", nullptr));
	// On vkd3d interop the mod records through xvk's lists, and OptiScaler's capture list belongs to
	// vkd3d-proton's device: never record into it there (CaptureListUsed stays 0, OptiScaler falls back).
	ID3D12GraphicsCommandList* captureList = (!vkd3dInterop && game_reads_done::ShouldUseCaptureList(
		rawCaptureList != nullptr,
		rawCaptureList != nullptr && rawCaptureList->GetType() == D3D12_COMMAND_LIST_TYPE_COPY))
		? rawCaptureList : nullptr;

	auto recordGameReadsDone = [&](const game_reads_done::Decision& dec, bool recordSet) noexcept {
		if (lastGameReadsDoneReason == nullptr || std::strcmp(lastGameReadsDoneReason, dec.reason) != 0)
		{
			lastGameReadsDoneReason = dec.reason;
			Log::Info("{}", game_reads_done::FormatDecisionJson(dec));
		}
		if (recordSet)
			gameReadsDoneTracker.RecordSet(dec);
	};

	// A real frame that isn't captured: the next one's motion vectors go back to it, so there's no pair of that one and the last that was
	const auto missedRealFrame = [&]() {
		if (!context || params.GetOr<uint32_t>("DLSSG.MultiFrameIndex", 1u) > 1u)
			return;
		for (auto& f : context->frames)
			f.valid = false;
		context->pairValid = false;
		context->ClearMfgDirectPair();
		context->resumeReset = true;
	};

	if (!backbuffer || (!output && interpolationTime == 0.0f))
	{
		missedRealFrame();
		Log::Error("Missing backbuffer or output");
		return NGX_FAIL_INVALID_PARAMETER;
	}

	const uint32_t rawMultiCount = params.GetOr<uint32_t>("DLSSG.MultiFrameCount", 1u);
	const uint32_t rawMultiIndex = params.GetOr<uint32_t>("DLSSG.MultiFrameIndex", 1u);
	const uint32_t earlyCount = std::clamp(rawMultiCount, 1u, MaxFrames);
	const uint32_t earlyIndex = std::clamp(rawMultiIndex, 1u, earlyCount);

	static const bool sMfgCopiesVerifyEnv = []() noexcept {
		wchar_t buf[16]{};
		const DWORD len = GetEnvironmentVariableW(L"XEFG_MFG_COPIES_VERIFY", buf, static_cast<DWORD>(std::size(buf)));
		return len > 0 && len < std::size(buf) && VulkanPolicy::IsOnWord(std::wstring_view(buf, len));
	}();
	static const bool sEvalGpuProfilerEnv = []() noexcept {
		wchar_t buf[16]{};
		const DWORD len = GetEnvironmentVariableW(L"XEFG_GPU_PROFILER", buf, static_cast<DWORD>(std::size(buf)));
		return len > 0 && len < std::size(buf) && VulkanPolicy::IsOnWord(std::wstring_view(buf, len));
	}();
	mfgCopiesTracker.SetVerifyEnabled(sMfgCopiesVerifyEnv);
	const auto logOutput = [&](xefg_mfg_outputs::How how) {
		if (std::string line; outputsLog.Frame(reinterpret_cast<uintptr_t>(output), reinterpret_cast<uintptr_t>(outputReal), earlyIndex, earlyCount, how, line))
			Log::Info("{}", line);
	};

	const uint64_t evalNowMs = GetTickCount64();
	const auto skipHint = skip_hint::Of<ID3D12Resource>(params);
	const bool interpAsked = params.GetOr<uint32_t>("DLSSG.EnableInterp", 1u) != 0u && !skipHint.off;
	// The game shows a menu or a film (GamePause.h)
	const bool wasPaused = gamePause.paused;
	if (earlyIndex == 1u)
		game_pause::First(gamePause, Plugin::options.pauseInMenus.load(std::memory_order_relaxed),
			params.GetOr<uint32_t>("DLSSG.NotRenderingGameFrames", 0u) != 0u, [](const char* line) { Log::Info("{}", line); });
	const bool earlyInterpEnabled = interpAsked && !gamePause.paused;
	if (!vkd3dInterop && interpAsked && gamePause.paused)
	{
		// Overlap isn't turned off for it, as it would stay off: only the pair that is under way goes without
		if (!wasPaused)
			QueueHooks::NotifyOverlapSkipPair();
	}
	else if (!vkd3dInterop)
	{
		if (lastOverlapInterpEnabled && !earlyInterpEnabled)
			QueueHooks::NotifyOverlapDisarm("interp_disabled");
		else if (earlyInterpEnabled && lastOverlapMultiCount != 0u && earlyCount != lastOverlapMultiCount)
			QueueHooks::NotifyOverlapDisarm("factor_changed");
		lastOverlapInterpEnabled = earlyInterpEnabled;
		lastOverlapMultiCount = earlyInterpEnabled ? earlyCount : 0u;
	}

	if (!vkd3dInterop && captureList != nullptr)
		QueueHooks::NotifyOptiScalerCaptureList();
	const bool queueProbeActive = earlyInterpEnabled && !vkd3dInterop && QueueHooks::IsProbeOrOverlapActive(/*isHost=*/false);
	ComPtr<ID3D12GraphicsCommandList> probeUnwrappedCmdList;
	if (queueProbeActive)
		single_overlay::native::Unwrap<ID3D12GraphicsCommandList>(cmdList, probeUnwrappedCmdList);
	QueueHooks::ScopedEvalProbe queueProbeScope(
		cmdList, probeUnwrappedCmdList.Get(), earlyIndex, earlyCount, /*isHost=*/false, queueProbeActive,
		/*inputsCaptured=*/false);
	if (earlyIndex == 1u)
	{
		abProfilerBeganThisPair = false;
		// Only open a profiler frame when this pair interpolates: the FG-off path returns before
		// EndEvalStages, so a frame begun there would never get its completion stamp.
		const bool wantEarlyProf = earlyInterpEnabled &&
			(abProfiler.IsActive() || (sEvalGpuProfilerEnv && cmdList->GetType() != D3D12_COMMAND_LIST_TYPE_COPY));
		if (wantEarlyProf && (abProfiler.IsActive() || abProfiler.Initialize(device.Get(), said, cmdList->GetType())))
		{
			const bool abActiveNow = abConfig.valid;
			abProfiler.BeginRealFrame(++profilerRealFrameSeq, 0u, earlyCount, false,
				[this, abActiveNow](const xefg_ab::CompletedFrameSample& s) {
					if (!abActiveNow && s.realFrameMs > 0.0)
						xefg_measure::OnGpuSample(xefg_measure::Route::DlssgD3D12, s.realFrameId, s.realFrameMs);
					if (!abActiveNow || !s.counting || s.setId >= abSetStats.size())
						return;
					auto& dst = abSetStats[s.setId];
					dst.realFrameMs.push_back(s.realFrameMs);
					dst.passOverflow += s.passOverflow;
					for (uint32_t gi = 0; gi < s.genFrameCount; ++gi)
						dst.genFrameMs.push_back(s.genFrameMs[gi]);
					for (uint32_t pi = 0; pi < s.passCount; ++pi)
					{
						const char* pName = s.passes[pi].name ? s.passes[pi].name : "unnamed";
						const uint32_t pFrameIdx = s.passes[pi].frameIndex;
						auto it = std::find_if(abPassStats.begin(), abPassStats.end(),
							[&](const xefg_ab::AbPassStats& ps) {
								return ps.setName == dst.name && ps.frameIndex == pFrameIdx && ps.passName == pName;
							});
						if (it == abPassStats.end())
							abPassStats.push_back({ dst.name, pFrameIdx, pName, s.passes[pi].ms, 1u });
						else { it->sumMs += s.passes[pi].ms; ++it->calls; }
					}
				});
			abProfilerBeganThisPair = true;
		}
		if (sMfgCopiesVerifyEnv && mfgCopiesVerifier.pendingVerify)
		{
			if (mfgCopiesVerifier.pendingCountdown > 0u)
			{
				--mfgCopiesVerifier.pendingCountdown;
			}
			else
			{
				bool same = false;
				if (mfgCopiesVerifier.CompareReadyTiles(same))
					mfgCopiesTracker.RecordVerifyResult(same);
				else
					mfgCopiesTracker.RecordVerifySkipped();
				mfgCopiesVerifier.pendingVerify = false;
			}
		}
		mfgCopiesVerifier.pendingIdx1 = false;
	}

	if (sMfgCopiesVerifyEnv && earlyIndex == 2u && outputReal && mfgCopiesVerifier.pendingIdx1 && !mfgCopiesVerifier.pendingVerify)
	{
		if (mfgCopiesTracker.PairOutputRealMatches(reinterpret_cast<uintptr_t>(outputReal), reinterpret_cast<uintptr_t>(backbuffer)))
		{
			mfgCopiesVerifier.RecordTileCopy(cmdList, outputReal, OutputState,
				mfgCopiesVerifier.tileBuf2.Get(), mfgVerifySrcX, mfgVerifySrcY);
			mfgCopiesVerifier.pendingVerify = true;
			mfgCopiesVerifier.pendingCountdown = 4u;
		}
		else
		{
			mfgCopiesTracker.RecordVerifySkipped();
		}
		mfgCopiesVerifier.pendingIdx1 = false;
	}

	if (earlyIndex == 1u)
	{
		pairGameReadsDoneSet = false;
		pairGameReadsDoneGen = 0u;
		pairGameReadsDoneDroppedLogged = false;
	}
	else if (pairGameReadsDoneSet)
	{
		game_reads_done::LaterEvalInput leIn{};
		leIn.frameIndex = earlyIndex;
		leIn.pairDoneSet = pairGameReadsDoneSet;
		leIn.pairDoneGen = pairGameReadsDoneGen;
		leIn.hasContext = (context != nullptr);
		leIn.contextGen = context ? context->gameReadsDoneGen : 0u;
		leIn.pairValid = context ? context->pairValid : false;
		leIn.hasCapturedBackbuffer = (context != nullptr && context->frames[context->current].backbuffer != nullptr);
		setInputsCapturedParam(1u);
		if (game_reads_done::ResolveLaterEval(leIn) == game_reads_done::LaterEvalAction::DropLeaveOutput)
		{
			if (queueProbeActive)
				QueueHooks::SetEvalInputsCaptured(cmdList, false);
			// There's no pair to generate them of, and the game may have taken its picture back. The copy of it is here: without that the output would
			// keep what was there before, an old picture between the new ones, only from 3x on
			const Frame* const shown = context && context->gameReadsDoneGen == pairGameReadsDoneGen ? &context->frames[context->current] : nullptr;
			const auto show = [&](ID3D12Resource* to) {
				if (!to || !shown || !shown->valid || !shown->backbuffer || to == shown->backbuffer.Get())
					return false;
				const auto from = shown->backbuffer->GetDesc(), into = to->GetDesc();
				if (from.Width != into.Width || from.Height != into.Height || from.SampleDesc.Count != into.SampleDesc.Count ||
					TypedFormat(from.Format) != TypedFormat(into.Format))
					return false;
				Copy(cmdList, to, OutputState, shown->backbuffer.Get(), XeFGInputState);
				return true;
			};
			if (outputReal != output)
				show(outputReal);
			if (output)
				logOutput(show(output) ? xefg_mfg_outputs::How::Real : xefg_mfg_outputs::How::Left);
			if (earlyInterpEnabled)
				TellSkip(cmdList, skipHint.buffer, /*skip=*/true, /*cut=*/false);
			if (!pairGameReadsDoneDroppedLogged)
			{
				pairGameReadsDoneDroppedLogged = true;
				gameReadsDoneTracker.RecordSetDropped();
				lastGameReadsDoneReason = "set_dropped";
				Log::Info("{}", "game_reads_done {\"inputs_captured\":1,\"overlap_eligible\":false,\"reason\":\"set_dropped\"}");
			}
			game_reads_done::SummaryWindow grdSummary{};
			if (gameReadsDoneTracker.MaybeFlush(evalNowMs, grdSummary))
				Log::Info("{}", game_reads_done::FormatSummaryJson(grdSummary));
			return NGX_SUCCESS;
		}
		if (queueProbeActive && context && context->pairValid)
		{
			const Frame& cf = context->frames[context->current];
			const Frame& pf = context->frames[context->PrevIndex()];
			const bool allCopiesReady = cf.valid && pf.valid &&
				cf.backbuffer != nullptr && cf.depth != nullptr && cf.mvecs != nullptr &&
				pf.backbuffer != nullptr && pf.depth != nullptr && pf.mvecs != nullptr &&
				(pf.hudless == nullptr || cf.hudless != nullptr || cf.matchedHudless != nullptr);
			QueueHooks::SetEvalInputsCaptured(cmdList, allCopiesReady);
		}
	}

	bool didOutputRealCopy = false;
	bool didCaptureCopy = false;
	bool didGeneratedCopy = false;
	auto recordMfgCopiesVerifyTile1 = [&]() noexcept {
		if (sMfgCopiesVerifyEnv && outputReal && earlyIndex == 1u && earlyCount > 1u && !mfgCopiesVerifier.pendingVerify &&
			(mfgCopiesVerifier.lastSampleMs == 0u || (evalNowMs >= mfgCopiesVerifier.lastSampleMs &&
				(evalNowMs - mfgCopiesVerifier.lastSampleMs) >= xefg_mfg_copies::kLogIntervalMs)))
		{
			const auto realDesc = outputReal->GetDesc();
			if (mfgCopiesVerifier.EnsureBuffers(device.Get(), realDesc, mfgVerifySrcX, mfgVerifySrcY))
			{
				mfgCopiesVerifier.RecordTileCopy(cmdList, outputReal, OutputState,
					mfgCopiesVerifier.tileBuf1.Get(), mfgVerifySrcX, mfgVerifySrcY);
				mfgCopiesVerifier.pendingIdx1 = true;
				mfgCopiesVerifier.lastSampleMs = evalNowMs;
			}
			else
			{
				mfgCopiesTracker.RecordVerifySkipped();
				mfgCopiesVerifier.lastSampleMs = evalNowMs;
			}
		}
	};
	auto recordOutputRealCopy = [&](bool capturedOnSeparateList) noexcept {
		if (!outputReal || didOutputRealCopy)
			return;
		if (earlyInterpEnabled && abProfiler.IsActive())
			abProfiler.BeginStage(cmdList, earlyIndex - 1u, xefg_ab::StageSpan::OutputRealCopy);
		const auto realSrc = RealSourceForLaterEval(earlyIndex, backbuffer, capturedOnSeparateList);
		Copy(cmdList, outputReal, OutputState, realSrc.resource, realSrc.state);
		if (realSrc.redirected)
			gameReadsDoneTracker.RecordRedirectedReal();
		if (earlyInterpEnabled && abProfiler.IsActive())
			abProfiler.EndStage(cmdList, earlyIndex - 1u, xefg_ab::StageSpan::OutputRealCopy);
		didOutputRealCopy = true;
		recordMfgCopiesVerifyTile1();
	};
	const bool hasDepthAndMvecsEarly =
		params.GetOr<ID3D12Resource*>("DLSSG.Depth", nullptr) != nullptr &&
		params.GetOr<ID3D12Resource*>("DLSSG.MVecs", nullptr) != nullptr;
	const bool deferOutputRealForCaptureList =
		(outputReal != nullptr) && (earlyIndex == 1u) && earlyInterpEnabled && (captureList != nullptr) && hasDepthAndMvecsEarly;
	const bool batchOutputRealInCapture =
		VulkanPolicy::ShouldBatchOutputRealWithCapture(outputReal != nullptr, outputReal == backbuffer,
			earlyIndex, earlyInterpEnabled, captureList != nullptr, hasDepthAndMvecsEarly);
	if (outputReal && !deferOutputRealForCaptureList && !batchOutputRealInCapture)
		recordOutputRealCopy(/*capturedOnSeparateList=*/false);
	const bool enableInterpFlag = interpAsked && !gamePause.paused;
	const bool resetFlag = params.GetOr<uint32_t>("DLSSG.Reset", 0u) != 0u;
	const auto evalStartEv = evalDiag.OnEvalStart(GetTickCount64(), std::clamp(rawMultiCount, 1u, MaxFrames), enableInterpFlag, resetFlag);
	evalInDiagWindow = evalStartEv.inDiagWindow;
	if (evalStartEv.gapDetected)
		Log::Info("eval_gap [D3D12] resumed after {} ms", evalStartEv.gapMs);

	if (!enableInterpFlag)
	{
		if (!vkd3dInterop && !interpAsked)
			QueueHooks::NotifyOverlapDisarm("interp_disabled");
		if (context)
		{
			for (auto& f : context->frames)
				f.valid = false;
			context->pairValid = false;
			context->ClearMfgDirectPair();
			context->gameReadsDoneSet = false;
			context->gameReadsDoneReason = "interp_off";
			context->resumeReset = true;
			++context->shareFlowsGeneration;
			if (warp_probe::IsEnabled())
				warp_probe::NotifyReset();
			context->consecutiveExecuteFailures = 0;
			context->stallCooldownEvaluations = 0;
			context->stallCooldownUntilMs = 0;
			context->uiTransitionCooldown = 0;
		}

		idleOffFrames = VulkanPolicy::NextIdleOffFrames(idleOffFrames, /*interpEnabled=*/false, /*recordedFg=*/false);
		bool hasReclaimable = hudTierPass.HasTransientScratch();
		if (context && !hasReclaimable)
		{
			for (uint32_t i = 0; i < MaxFrames; ++i)
			{
				if (context->outputs[i])
				{
					hasReclaimable = true;
					break;
				}
			}
		}
		if (VulkanPolicy::ShouldReclaimIdleOutputs(idleOffFrames, hasReclaimable))
		{
			uint32_t reclaimedCount = 0;
			if (context)
			{
				for (uint32_t i = 0; i < MaxFrames; ++i)
				{
					if (context->outputs[i])
					{
						D3D12VulkanWmma::ForgetResource(context->outputs[i].Get());
						DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(context->outputs[i])),
							/*heavy=*/false, ActiveGpuSignals());
						++reclaimedCount;
					}
				}
			}
			if (hudTierPass.ReleaseTransientScratch())
				++reclaimedCount;
			if (reclaimedCount > 0u)
				Log::Info("DX12: reclaimed {} idle FG output/scratch buffer(s) after {} paused frames", reclaimedCount, idleOffFrames);
		}

		if (output)
			Copy(cmdList, output, OutputState, backbuffer, BackbufferState);
		if (evalStartEv.inDiagWindow)
			Log::Info("eval_diag [D3D12] ({}) raw_count={} raw_idx={} interp=0 reset={} -> disabled",
				evalStartEv.transitionReason, rawMultiCount, rawMultiIndex, resetFlag ? 1 : 0);
		if (evalDiag.RecordOutcome(EvalDiag::EvalOutcome::Disabled, rawMultiIndex <= 1u))
		{
			Log::Info("{}", evalDiag.FormatSummary("D3D12"));
			completionStamp.LogAndReset("periodic");
		}
		{
			game_reads_done::Inputs grdOff{};
			grdOff.hasContext = (context != nullptr);
			grdOff.hasXefgHandle = (context != nullptr && context->handle != nullptr);
			grdOff.interpEnabled = false;
			recordGameReadsDone(game_reads_done::Decide(grdOff), earlyIndex == 1u);
			game_reads_done::SummaryWindow grdSummary{};
			if (gameReadsDoneTracker.MaybeFlush(evalNowMs, grdSummary))
				Log::Info("{}", game_reads_done::FormatSummaryJson(grdSummary));
		}
		return NGX_SUCCESS;
	}
	idleOffFrames = 0u;

	if (!params.GetOr<ID3D12Resource*>("DLSSG.Depth", nullptr) ||
		!params.GetOr<ID3D12Resource*>("DLSSG.MVecs", nullptr))
	{
		game_reads_done::Inputs grdMiss{};
		grdMiss.hasContext = (context != nullptr);
		grdMiss.hasXefgHandle = (context != nullptr && context->handle != nullptr);
		grdMiss.interpEnabled = true;
		grdMiss.hasAllInputs = false;
		recordGameReadsDone(game_reads_done::Decide(grdMiss), earlyIndex == 1u);
		missedRealFrame();
		TellSkip(cmdList, skipHint.buffer, /*skip=*/true, /*cut=*/false);
		Log::Error("Missing depth or motion vectors");
		return NGX_FAIL_INVALID_PARAMETER;
	}

	// 1 based index of the generated frame and the number of generated frames between two real frames
	const uint32_t requestedCount = std::clamp(params.GetOr<uint32_t>("DLSSG.MultiFrameCount", 1), 1u, MaxFrames);
	const uint32_t frameIndex = std::clamp(params.GetOr<uint32_t>("DLSSG.MultiFrameIndex", 1), 1u, requestedCount);

	const bool hudTimingWanted = Plugin::HudTimingWanted() ||
		Plugin::options.frameTimingLog.load(std::memory_order_relaxed);
	const bool driverWatched = frameIndex == 1 && DriverOptimizes();
	const bool profileThisFrame = (frameIndex == 1) && (driverWatched || (hudTimingWanted &&
		Plugin::options.gpuProfiler.load(std::memory_order_relaxed))) && hudPassProfiler.EnsureReady(device.Get(), saidQueueClock);
	if (profileThisFrame)
	{
		const double changed = driverOptimizeTime.Add(driverWatched ? hudPassProfiler.PollAndAdvance() : (hudPassProfiler.PollAndAdvance(), 0.0f));
		if (changed > 0.0)
			Log::Info("Driver optimization: {:.2f} ms of the graphics card for the first generated frame of a pair", changed);
		hudPassProfiler.Mark(cmdList, 0);
	}

	bool vramGuarded = vramGuard.active;
	bool usedCaptureList = false;
	if (frameIndex == 1)
	{
		HangWatchdog::Beat("DX12::CaptureRealFrame", true);
		vramGuarded = PollVramGuard(requestedCount);
		WatchMemory();
		if (abProfiler.IsActive())
			abProfiler.BeginStage(cmdList, frameIndex - 1u, xefg_ab::StageSpan::Capture);
		bool batchedOutputRealDone = false;
		usedCaptureList = CaptureRealFrame(cmdList, params, captureList,
			batchOutputRealInCapture ? outputReal : nullptr, &batchedOutputRealDone);
		if (abProfiler.IsActive())
			abProfiler.EndStage(cmdList, frameIndex - 1u, xefg_ab::StageSpan::Capture);
		didCaptureCopy = true;
		if (batchedOutputRealDone)
		{
			didOutputRealCopy = true;
			recordMfgCopiesVerifyTile1();
		}
		else if (deferOutputRealForCaptureList || batchOutputRealInCapture)
		{
			recordOutputRealCopy(usedCaptureList);
		}
	}
	else
	{
		HangWatchdog::Beat("DX12::Interpolate");
	}
	if (profileThisFrame)
		hudPassProfiler.Mark(cmdList, 1);

	const uint32_t contextMaxFrames = (context && context->maxInterpolatedFrames > 0u) ? context->maxInterpolatedFrames : MaxFrames;
	const uint32_t vramEffectiveCount = vramGuarded ? vramGuard.EffectiveCount(requestedCount) : requestedCount;
	const auto countDecision = VulkanPolicy::ResolveEffectiveFrameCount(requestedCount, vramEffectiveCount, contextMaxFrames);
	const uint32_t effectiveCount = countDecision.effectiveCount;
	const bool vramClamped = countDecision.vramClamped;
	if (frameIndex == 1)
	{
		vramClampHoldFrames = vramClamped ? (vramClampHoldFrames + 1u) : 0u;
		if (context && VulkanPolicy::ShouldReclaimClampedOutputs(vramClamped, vramClampHoldFrames))
		{
			bool reclaimedAny = false;
			for (uint32_t i = effectiveCount; i < MaxFrames; ++i)
			{
				if (context->outputs[i])
				{
					D3D12VulkanWmma::ForgetResource(context->outputs[i].Get());
					DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(context->outputs[i])),
						/*heavy=*/false, ActiveGpuSignals());
					reclaimedAny = true;
				}
			}
			if (reclaimedAny)
			{
				context->pairValid = false;
				context->ClearMfgDirectPair();
			}
		}
	}

	if (frameIndex == 1)
	{
		// Opt-in live A/B hotkey (XEFG_AB_TOGGLE_KEY=F9, XEFG_AB_TOGGLE_TARGET=route|upskip|flow_lds; 0% overhead when unset)
		static const uint32_t abToggleVk = []() noexcept {
			wchar_t buf[32]{};
			const DWORD len = GetEnvironmentVariableW(L"XEFG_AB_TOGGLE_KEY", buf, static_cast<DWORD>(std::size(buf)));
			return (len > 0 && len < std::size(buf)) ? VulkanPolicy::ParseVirtualKeyCode(std::wstring_view(buf, len)) : 0u;
		}();
		static const VulkanPolicy::AbToggleTarget abToggleTarget = []() noexcept {
			wchar_t buf[32]{};
			const DWORD len = GetEnvironmentVariableW(L"XEFG_AB_TOGGLE_TARGET", buf, static_cast<DWORD>(std::size(buf)));
			return (len > 0 && len < std::size(buf)) ? VulkanPolicy::ParseAbToggleTarget(std::wstring_view(buf, len)) : VulkanPolicy::AbToggleTarget::Route;
		}();
		static bool abKeyWasDown = false;
		static bool abBaselineActive = false;
		static Plugin::Path abSavedAccelPath = Plugin::Path::Wmma;
		static Plugin::Path abAppliedBaselinePath = Plugin::Path::XmxPort;
		static uint64_t asyncTimerFrameSeq = 0;
		static uint64_t asyncTimerStartNs = 0;
		static uint64_t asyncTimerPrevNs = 0;

		if (abToggleVk != 0u)
		{
			bool keyDown = false;
			DWORD fgPid = 0;
			const HWND fgWnd = GetForegroundWindow();
			if (fgWnd)
				GetWindowThreadProcessId(fgWnd, &fgPid);
			if (fgPid == GetCurrentProcessId())
				keyDown = (GetAsyncKeyState(static_cast<int>(abToggleVk)) & 0x8000) != 0;
			if (keyDown && !abKeyWasDown)
			{
				abBaselineActive = !abBaselineActive;
				if (abToggleTarget == VulkanPolicy::AbToggleTarget::UpSkipCache)
				{
					const bool nextUp = !Plugin::options.coopUpSkipCache.load(std::memory_order_relaxed);
					Plugin::options.coopUpSkipCache.store(nextUp, std::memory_order_relaxed);
					VulkanPolicy::SetUpSkipCacheEnabled(nextUp);
				}
				else if (abToggleTarget == VulkanPolicy::AbToggleTarget::FlowLds)
				{
					const int32_t nextFlow = abBaselineActive ? 3 : 0; // SingleBoth (3) vs Double/Auto (0)
					Plugin::options.coopFlowLdsMode.store(nextFlow, std::memory_order_relaxed);
					VulkanPolicy::SetFlowLdsMode(static_cast<VulkanPolicy::FlowLdsMode>(nextFlow));
				}
				else
				{
					if (UseWmmaD3D12Override(settings.model))
					{
						// Instant frame-boundary A/B between D3D12 Wave64 dot4 / Native WMMA and stock DXIL
						gAbForceBaselineDot4.store(abBaselineActive, std::memory_order_relaxed);
					}
					else
					{
						const auto cur = Plugin::options.path.load(std::memory_order_relaxed);
						if (abBaselineActive)
						{
							if (cur == Plugin::Path::Wmma || cur == Plugin::Path::Cuda)
								abSavedAccelPath = cur;
							abAppliedBaselinePath = Plugin::Path::XmxPort;
							Plugin::options.path.store(abAppliedBaselinePath, std::memory_order_relaxed);
						}
						else
						{
							if (cur == abAppliedBaselinePath)
							{
								Plugin::options.path.store(abSavedAccelPath, std::memory_order_relaxed);
							}
							else
							{
								Log::Info("ab_toggle: preserved manual menu path ({}) instead of restoring saved path ({})",
									static_cast<int>(cur), static_cast<int>(abSavedAccelPath));
							}
						}
					}
				}
				cadenceTracker.Reset();
				Log::Info("ab_toggle \"target\":\"{}\",\"state\":\"{}\",\"frame\":{}",
					VulkanPolicy::AbToggleTargetName(abToggleTarget),
					abBaselineActive ? "B_baseline" : "A_accel",
					asyncTimerFrameSeq);
			}
			abKeyWasDown = keyDown;
		}

		// Sync opt-in async frame-timing background thread (0% overhead when OFF)
		static const bool envFrameTiming = AsyncFrameTimer::IsRequestedByEnvironment();
		const bool wantFrameTiming = envFrameTiming || Plugin::options.frameTimingLog.load(std::memory_order_relaxed);
		if (wantFrameTiming != AsyncFrameTimer::Enabled())
			AsyncFrameTimer::SetEnabled(wantFrameTiming);

		const uint64_t nowNs = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
			std::chrono::steady_clock::now().time_since_epoch()).count());
		const uint64_t waitNsForSample = lastDownstreamWaitNs;
		CadenceDiagnostics::LogReport cadenceRep{};
		cadenceTracker.Observe(nowNs, lastDownstreamWaitNs, &cadenceRep);
		lastDownstreamWaitNs = 0;
		if (currentExecRoute == ActiveExecRoute::D3D12WmmaFallback && currentExecRouteReason)
		{
			if (std::strcmp(currentExecRouteReason, "custom_interp_time") == 0)
				++interpTimeStats.wmmaCustomT;
			else if (std::strcmp(currentExecRouteReason, "vk_bridge_fallback") == 0)
				++interpTimeStats.wmmaVkFallback;
		}
		if (interpTimeStats.prevFrameNs > 0 && nowNs > interpTimeStats.prevFrameNs)
		{
			const float frameDtMs = static_cast<float>(static_cast<double>(nowNs - interpTimeStats.prevFrameNs) * 1e-6);
			if (frameDtMs > 0.0f && frameDtMs < 5000.0f && interpTimeStats.dtSampleCount < interpTimeStats.dtMsSamples.size())
				interpTimeStats.dtMsSamples[interpTimeStats.dtSampleCount++] = frameDtMs;
		}
		interpTimeStats.prevFrameNs = nowNs;
		if (cadenceRep.ready)
		{
			D3D12VulkanWmma::UpdateCadenceBaseMs(cadenceRep.baseMs);
			const float outputFps = cadenceRep.fps * static_cast<float>(effectiveCount + 1u);
			Log::Info("cadence \"frames\":{},\"gen_frames\":{},\"base_ms\":{:.3f},\"fps\":{:.1f},\"output_fps\":{:.1f},\"wait_avg_ms\":{:.3f},\"reanchors\":{}",
				cadenceRep.frames, effectiveCount, cadenceRep.baseMs, cadenceRep.fps, outputFps,
				cadenceRep.waitAvgMs, cadenceRep.reanchors);
			float p99BaseMs = 0.0f;
			if (interpTimeStats.dtSampleCount > 0)
			{
				std::sort(interpTimeStats.dtMsSamples.begin(),
					interpTimeStats.dtMsSamples.begin() + static_cast<std::ptrdiff_t>(interpTimeStats.dtSampleCount));
				const size_t p99Idx = std::min(interpTimeStats.dtSampleCount - 1u,
					(interpTimeStats.dtSampleCount * 99u) / 100u);
				p99BaseMs = interpTimeStats.dtMsSamples[p99Idx];
			}
			const float low1OutFps = (p99BaseMs > 0.001f)
				? (1000.0f / p99BaseMs) * static_cast<float>(effectiveCount + 1u)
				: 0.0f;
			const char* routeName = (currentExecRouteReason && currentExecRouteReason[0] != '\0')
				? currentExecRouteReason : "none";
			Log::Info("interp_time_stats \"frames\":{},\"fi_key\":{},\"dlssg_key\":{},\"explicit_zero\":{},\"fractional_t\":{},\"wmma_custom_t\":{},\"wmma_vk_fallback\":{},\"p99_base_ms\":{:.3f},\"low1_out_fps\":{:.1f},\"last_route\":\"{}\"",
				cadenceRep.frames, interpTimeStats.fiKey, interpTimeStats.dlssgKey,
				interpTimeStats.explicitZero, interpTimeStats.fractionalT,
				interpTimeStats.wmmaCustomT, interpTimeStats.wmmaVkFallback,
				p99BaseMs, low1OutFps, routeName);
			interpTimeStats.ResetWindow();
		}
		if (wantFrameTiming)
		{
			if (asyncTimerStartNs == 0)
				asyncTimerStartNs = nowNs;
			const float dtMs = (asyncTimerPrevNs > 0 && nowNs > asyncTimerPrevNs)
				? static_cast<float>(static_cast<double>(nowNs - asyncTimerPrevNs) * 1e-6)
				: 0.0f;
			asyncTimerPrevNs = nowNs;
			AsyncFrameTimer::Sample sample{};
			sample.frameIndex = ++asyncTimerFrameSeq;
			sample.elapsedMs = static_cast<double>(nowNs - asyncTimerStartNs) * 1e-6;
			sample.dtMs = dtMs;
			sample.genFrames = effectiveCount;
			sample.route = currentExecRouteReason ? currentExecRouteReason : "none";
			sample.abBaseline = abBaselineActive;
			sample.waitMs = static_cast<float>(static_cast<double>(waitNsForSample) * 1e-6);
			sample.submitMs = hudPassProfiler.hasReading ? hudPassProfiler.totalMs : 0.0f;
			sample.flags = (vramClamped ? 1u : 0u);
			AsyncFrameTimer::Push(sample);
		}

		const bool profOn = Plugin::options.gpuProfiler.load(std::memory_order_relaxed) && hudPassProfiler.hasReading;
		Plugin::Report({ settings.width, settings.height, effectiveCount,
			hudDecision.activeTier != HudTier::ActiveTier::Interpolated,
			static_cast<int32_t>(hudDecision.activeTier),
			CurrentNetwork(settings.model), context == nullptr, settings.format == DXGI_FORMAT_R16G16B16A16_FLOAT,
			requestedCount, vramClamped, vramUsageMiB, vramBudgetMiB,
			hudDecision.runToneMapMatch ? hudTierPass.ActiveToneMapMode() : 0,
			profOn, hudPassProfiler.totalMs, hudPassProfiler.interpMs, hudPassProfiler.hudMs,
			cadenceTracker.HasReading(), cadenceTracker.BaseFrameMs(), cadenceTracker.BaseFps() });
	}

	const auto targetDesc = (output ? output : backbuffer)->GetDesc();

	if (profileThisFrame)
		hudPassProfiler.Mark(cmdList, 2);

	// OptiScaler FlipMeter sets DLSSG.IsRecording=1 when recording generated frames on the present thread;
	// skip the bridge's 50ms CPU paceWait there so FlipMeter's _averageFrameQpc pacing stays undistorted.
	const bool callerRecording = params.GetOr<uint32_t>("DLSSG.IsRecording", 0u) != 0u;

	// C1b (Delta-FG build 31): invalidate the active pair on mid-pair reset, multiplier change, or out-of-order frameIndex
	if (frameIndex == 1u && context)
		context->mfgPairStartReset = resetFlag;
	const bool midPairReset = resetFlag && context && !context->mfgPairStartReset &&
		!Plugin::options.ignoreGameReset.load(std::memory_order_relaxed);
	if (frameIndex > 1u && context && VulkanPolicy::ShouldInterruptMfgPair(frameIndex, effectiveCount,
		context->mfgPublishedCount, context->mfgNextIndex, midPairReset))
	{
		context->pairValid = false;
		context->ClearMfgDirectPair();
	}

	// When VRAM guard steps down 3x-6x or during two-phase WMMA exit wait, skip XeFG::Execute and show the real frame
	const auto interpWallStart = (frameIndex == 1) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
	const auto result = (!wmmaExitPending && frameIndex <= effectiveCount)
		? Interpolate(cmdList, output, targetDesc, frameIndex, effectiveCount, interpolationTime, callerRecording, outputReal, backbuffer)
		: InterpolateResult::Cooldown;
	if (context)
	{
		if (result == InterpolateResult::Interpolated && context->pairValid && effectiveCount > 1u)
		{
			if (frameIndex == 1u)
			{
				context->mfgPublishedCount = effectiveCount;
				context->mfgNextIndex = 2u;
			}
			else
			{
				context->mfgNextIndex = (frameIndex < effectiveCount) ? (frameIndex + 1u) : 0u;
			}
		}
		else
		{
			context->mfgPublishedCount = 0u;
			context->mfgNextIndex = 0u;
		}
	}
	if (frameIndex == 1u)
	{
		game_reads_done::Inputs grdIn{};
		grdIn.hasContext = (context != nullptr);
		grdIn.hasXefgHandle = (context != nullptr && context->handle != nullptr);
		grdIn.interpEnabled = enableInterpFlag;
		grdIn.hasAllInputs = true;
		ID3D12Resource* capturedBb = (context != nullptr) ? context->frames[context->current].backbuffer.Get() : nullptr;
		grdIn.captureOk = (context != nullptr && context->frames[context->current].valid && capturedBb != nullptr);
		const auto bbDesc = backbuffer->GetDesc();
		// Upstream keeps 0 only for a 16-bit float backbuffer *without* a context; an HDR game with a
		// live context must not be blocked here (that would report 0 for every scRGB title).
		grdIn.fp16NoContext = (context == nullptr) &&
			((TypedFormat(bbDesc.Format) == DXGI_FORMAT_R16G16B16A16_FLOAT) ||
			 (settings.format == DXGI_FORMAT_R16G16B16A16_FLOAT));
		bool copyMatches = (capturedBb != nullptr);
		if (copyMatches)
		{
			const auto capDesc = capturedBb->GetDesc();
			if (output)
			{
				const auto outDescCheck = output->GetDesc();
				copyMatches &= (capDesc.Width == outDescCheck.Width && capDesc.Height == outDescCheck.Height &&
					TypedFormat(capDesc.Format) == TypedFormat(outDescCheck.Format));
			}
			if (outputReal)
			{
				const auto realDescCheck = outputReal->GetDesc();
				copyMatches &= (capDesc.Width == realDescCheck.Width && capDesc.Height == realDescCheck.Height &&
					TypedFormat(capDesc.Format) == TypedFormat(realDescCheck.Format));
			}
		}
		grdIn.copyMatchesOutput = copyMatches;
		if (context && output && context->hasOutputInterpolatedSubrect)
		{
			const auto outDescCheck = output->GetDesc();
			if (VulkanPolicy::IsStrictSubrect(context->outputInterpolatedSubrect,
				static_cast<uint32_t>(outDescCheck.Width), outDescCheck.Height))
			{
				grdIn.strictSubrectMismatch = !copyMatches ||
					(bbDesc.Width != outDescCheck.Width || bbDesc.Height != outDescCheck.Height ||
					 TypedFormat(bbDesc.Format) != TypedFormat(outDescCheck.Format));
			}
		}
		grdIn.verifyOn = sMfgCopiesVerifyEnv;
		grdIn.mfgDirectPair = (context != nullptr && context->mfgDirectPair);
		grdIn.intelBridge = (context != nullptr && context->lastUsedIntelBridge);
		grdIn.vkWmmaBridge = (currentExecRoute == ActiveExecRoute::VulkanWmma);
		grdIn.vkd3d = vkd3dInterop;

		const auto grdDec = game_reads_done::Decide(grdIn);
		const bool inputsCapturedOk = usedCaptureList || grdDec.done;
		if (context)
		{
			context->gameReadsDoneSet = inputsCapturedOk;
			context->gameReadsDoneReason = usedCaptureList ? "capture_list" : grdDec.reason;
		}
		pairGameReadsDoneSet = inputsCapturedOk;
		pairGameReadsDoneGen = context ? context->gameReadsDoneGen : 0u;
		setInputsCapturedParam(inputsCapturedOk ? 1u : 0u);
		setCaptureListUsedParam(usedCaptureList ? 1u : 0u);
		recordGameReadsDone(grdDec, /*recordSet=*/true);
		if (queueProbeActive)
		{
			bool allCopiesReady = grdDec.done && result == InterpolateResult::Interpolated &&
				context != nullptr && context->pairValid;
			if (allCopiesReady)
			{
				const Frame& cf = context->frames[context->current];
				const Frame& pf = context->frames[context->PrevIndex()];
				allCopiesReady = cf.valid && pf.valid &&
					cf.backbuffer != nullptr && cf.depth != nullptr && cf.mvecs != nullptr &&
					pf.backbuffer != nullptr && pf.depth != nullptr && pf.mvecs != nullptr &&
					(pf.hudless == nullptr || cf.hudless != nullptr || cf.matchedHudless != nullptr);
			}
			QueueHooks::SetEvalInputsCaptured(cmdList, allCopiesReady);
		}
	}
	{
		auto toDiagOutcome = [](InterpolateResult r) noexcept {
			switch (r)
			{
			case InterpolateResult::Interpolated: return EvalDiag::EvalOutcome::Interpolated;
			case InterpolateResult::NoContext:    return EvalDiag::EvalOutcome::NoContext;
			case InterpolateResult::MissingPair:  return EvalDiag::EvalOutcome::MissingPair;
			case InterpolateResult::Warning:      return EvalDiag::EvalOutcome::Warning;
			case InterpolateResult::Cooldown:     return EvalDiag::EvalOutcome::Cooldown;
			case InterpolateResult::Failed:       return EvalDiag::EvalOutcome::Failed;
			default:                              return EvalDiag::EvalOutcome::Failed;
			}
		};
		const auto diagOutcome = toDiagOutcome(result);
		if (evalStartEv.inDiagWindow)
		{
			Log::Info("eval_diag [D3D12] ({}) raw_count={} raw_idx={} eff={} interp=1 reset={} -> {}",
				evalStartEv.transitionReason, rawMultiCount, rawMultiIndex, effectiveCount,
				resetFlag ? 1 : 0, EvalDiag::EvalOutcomeName(diagOutcome));
		}
		if (evalDiag.RecordOutcome(diagOutcome, frameIndex == 1u))
		{
			const uint64_t maskedStock = xefg_wmma::MaskedStockDispatches();
			if (maskedStock > 0u)
				Log::Info("{} masked_stock={}", evalDiag.FormatSummary("D3D12"), maskedStock);
			else
				Log::Info("{}", evalDiag.FormatSummary("D3D12"));
			completionStamp.LogAndReset("periodic");
		}
	}
	if (frameIndex == 1 && wmmaExitDiagRemaining > 0u)
	{
		--wmmaExitDiagRemaining;
		D3D12VulkanWmma::QuiescentDiag diag{};
		D3D12VulkanWmma::IsQuiescent(&diag);
		const char* phase = wmmaExitPending ? "exit_wait" : (!context && createDelayFrames > 0u ? "create_delay" : (context ? "active" : "no_context"));
		Log::Info("wmma_exit_trace \"rem\":{},\"phase\":\"{}\",\"exit_wait\":{},\"create_delay\":{},\"has_ctx\":{},\"res\":{},\"d3d12_completed\":{},\"last_signaled\":{},\"pending\":{},\"busy_rings\":{},\"retired_imp\":{},\"retired_ctx\":{},\"stale_fb\":{}",
			wmmaExitDiagRemaining, phase, exitWaitFrames, createDelayFrames,
			context ? "true" : "false", static_cast<int>(result),
			diag.d3d12Completed, diag.lastSignaledBridgeFence, diag.pendingCount,
			diag.busyRingSlots + diag.busyParkedAllocs, diag.retiredImports, diag.retiredContexts,
			diag.staleFallbackBatches);
		if (diag.pendingCount > 0u || wmmaExitDiagRemaining >= VulkanPolicy::kWmmaExitDiagTraceFrames - 2u)
			D3D12VulkanWmma::LogPendingBatches(phase);
	}
	if (frameIndex == 1)
	{
		const uint64_t interpWallNs = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
			std::chrono::steady_clock::now() - interpWallStart).count());
		// Only treat >= 0.5 ms blocking bridge/fence stalls as downstream wait (normal async recording is < 0.2 ms).
		if (interpWallNs >= 500'000ull)
			lastDownstreamWaitNs = interpWallNs;
	}
	if (frameIndex == 1 && currentExecRoute == ActiveExecRoute::D3D12WmmaFallback && D3D12VulkanWmma::NeedsRecovery())
	{
		if (result == InterpolateResult::Interpolated)
			D3D12VulkanWmma::RecordCleanFallbackFrame();
		else if (result == InterpolateResult::Failed)
			D3D12VulkanWmma::ResetCleanFallbackFrames();
	}
	HangWatchdog::EndFrame();

	if (profileThisFrame)
	{
		hudPassProfiler.Mark(cmdList, 3);
		hudPassProfiler.Mark(cmdList, 4);
	}

	// A few frames after the path or context changed, say whether the hardware matrix route is actually the one running
	if (result == InterpolateResult::Interpolated && !routeReported && ++routeFrames >= 8)
	{
		if (UseCuda(settings.model))
		{
			routeReported = true;
			const auto route = xefg_cuda::Snapshot();

			if (route.launches > routeLaunches)
				Log::Info("CUDA route: {} tensor-core kernels launched ({} layer binds, {} layers recognized)",
					route.launches - routeLaunches, route.binds, route.layers);
			else
				Log::Warn("CUDA route: no tensor-core kernel launched ({} layer binds, {} layers recognized), the DXIL port is running",
					route.binds, route.layers);
		}
		else if (UseWmma(settings.model))
		{
			routeReported = true;
			const auto vkWmma = D3D12VulkanWmma::Snapshot();

			if (currentExecRoute == ActiveExecRoute::D3D12Dot4)
			{
				if (xefg_wmma::NativeWmmaActive())
				{
					const auto backend = static_cast<VulkanPolicy::D3D12NativeWmmaBackend>(xefg_wmma::NativeWmmaBackend());
					Log::Info("WMMA route (D3D12 native primary, cooperative matrix cores: YES): backend={}, unet_chain={}",
						VulkanPolicy::D3D12NativeWmmaBackendName(backend),
						xefg_wmma::UNetChainActive() ? "active" : "off");
				}
				else if (xefg_wmma::Rdna2DefaultStockActive())
				{
					Log::Info("WMMA route (stock, cooperative matrix cores: NO): mode={}",
						currentExecRouteReason);
				}
				else
				{
					Log::Info("WMMA route (D3D12 DP4a / dot4, cooperative matrix cores: NO): mode={}",
						currentExecRouteReason);
				}
			}
			else if (currentExecRoute == ActiveExecRoute::VulkanWmma)
				Log::Info("WMMA route (Vulkan bridge fallback, cooperative matrix cores: YES): {} Vulkan VK_KHR_cooperative_matrix ({}x{}x{}) batches executed ({} hardware WMMA shaders, {} fallbacks, paceWait {:.2f} ms, slotWait {:.2f} ms, skipPace={})",
					vkWmma.batches, vkWmma.tileM, vkWmma.tileN, vkWmma.tileK, vkWmma.coopLayers, vkWmma.fallbacks,
					vkWmma.avgCpuWaitMs, vkWmma.avgSlotWaitMs, vkWmma.lastSkipCpuPaceWait ? "true" : "false");
			else
				Log::Info("WMMA D3D12 fallback ({}): running stock D3D12 DXIL", currentExecRouteReason);
		}
	}

	// Log whenever the actual per-frame execution route changes (e.g. Vulkan WMMA <-> D3D12 fallback when HUD composite toggles).
	if (result == InterpolateResult::Interpolated && frameIndex == 1 && currentExecRoute != ActiveExecRoute::None &&
		currentExecRoute != lastExecRoute)
	{
		if (lastExecRoute != ActiveExecRoute::None)
		{
			auto routeLabel = [](ActiveExecRoute r) -> const char* {
				switch (r)
				{
				case ActiveExecRoute::VulkanWmma: return "Vulkan hardware WMMA";
				case ActiveExecRoute::D3D12WmmaFallback: return "D3D12 DXIL fallback";
				case ActiveExecRoute::D3D12Dot4: return xefg_wmma::NativeWmmaActive() ? (xefg_wmma::NativeWmmaDegraded() ? "AMD D3D12 native WMMA (degraded)" : (xefg_wmma::UNetChainActive() ? "AMD D3D12 amd_ext + U-Net chain" : "AMD D3D12 native WMMA")) : (xefg_wmma::Rdna2DefaultStockActive() ? "RDNA 2 stock (rdna2_default)" : (xefg_wmma::IsRdna2() ? "RDNA 2 D3D12 dot4" : "AMD D3D12 dot4"));
				case ActiveExecRoute::D3D12Dxil: return "D3D12 DXIL";
				case ActiveExecRoute::Cuda: return "CUDA tensor cores";
				default: return "none";
				}
			};
			Log::Info("Active FG execution route changed: {} -> {} (reason: {})",
				routeLabel(lastExecRoute), routeLabel(currentExecRoute), currentExecRouteReason);
		}
		lastExecRoute = currentExecRoute;
	}

	// Without a usable pair (first frame, reset) the real frame is shown again, that's not an error
	if (output)
	{
		if (result == InterpolateResult::Interpolated)
		{
			if (abProfiler.IsActive())
				abProfiler.BeginStage(cmdList, frameIndex - 1u, xefg_ab::StageSpan::Hud);
			// A crosshair, which XeFG tears while a panel slides. The Vulkan bridge, which writes its frames later than this, has no panels
			if (context->frames[context->current].panels.vectors)
				hudPanels.Stamp(cmdList, context->directOutput || !context->outputs[frameIndex - 1] ? output : context->outputs[frameIndex - 1].Get(),
					interpolationTime > 0.0f && interpolationTime < 1.0f ? interpolationTime : static_cast<float>(frameIndex) / static_cast<float>(effectiveCount + 1u));

			// What XeFG blended of both real frames where only one of them has it
			if (context->frames[context->current].trails)
				cleanTrails.Fill(cmdList, context->directOutput || !context->outputs[frameIndex - 1] ? output : context->outputs[frameIndex - 1].Get(),
					interpolationTime > 0.0f && interpolationTime < 1.0f ? interpolationTime : static_cast<float>(frameIndex) / static_cast<float>(effectiveCount + 1u));

			// Tier 2 (HUD-Diff Composite) or Tier 3 (Temporal Static-HUD Mask) post-interpolation composite pass.
			const bool runTier2 = hudTierPass.Available() && (hudDecision.runHudDiffComposite || interfaceMissing);
			const bool runTier3 = hudTierPass.Available() && hudDecision.runStaticHudComposite;
			if (runTier2 || runTier3)
			{
				Log::ScopedDredEvent dredHudEvent(cmdList, L"dlssg-to-xefg: hud-composite");
				const Frame& curFrame = context->frames[context->current];
				const bool debugMagenta = Plugin::options.hudDebugMagenta.load(std::memory_order_relaxed);
				// When directOutput is active, XeFG wrote directly into `output` — composite in-place (zero extra CopyResource).
				ID3D12Resource* compositeTarget = context->directOutput
					? (HudTierPass::IsUavCompatibleFormat(output->GetDesc().Format) ? output : nullptr)
					: (context->outputs[frameIndex - 1] != nullptr
						? context->outputs[frameIndex - 1].Get()
						: (HudTierPass::IsUavCompatibleFormat(output->GetDesc().Format) ? output : nullptr));
				if (compositeTarget && curFrame.backbuffer)
				{
					const auto fedHudless = [&](const Frame& f) { return (cleanerUiFeeds && f.adaptedHudless ? f.adaptedHudless : f.hudless).Get(); };
					ID3D12Resource* compositeHudless = (hudDecision.runToneMapMatch && curFrame.matchedHudless)
						? curFrame.matchedHudless : fedHudless(curFrame);
					const bool updateDiffCounter = (frameIndex == 1) && !curFrame.rawHudRecheckRecorded;
					if (runTier2 && runTier3 && compositeHudless && hudTierPass.HasHybridComposite())
					{
						// Single fused compute pass for Tier 3 Hybrid (1/2 VRAM bandwidth, 0 intermediate UAV barrier).
						hudTierPass.RecordHybridHudComposite(cmdList, curFrame.backbuffer.Get(), XeFGInputState,
							compositeHudless, XeFGInputState, compositeTarget, OutputState,
							updateDiffCounter, debugMagenta, hudDecision.runToneMapMatch && curFrame.matchedHudless != nullptr);
					}
					else
					{
						if (runTier2 && compositeHudless)
						{
							const bool useHudAlpha = Plugin::options.hudAlphaComposite.load(std::memory_order_relaxed);
							const bool debugAlphaGray = Plugin::options.hudDebugAlphaGray.load(std::memory_order_relaxed);
							const Frame& prevFrame = context->frames[context->PrevIndex()];
							hudTierPass.RecordHudDiffComposite(cmdList, curFrame.backbuffer.Get(), XeFGInputState,
								compositeHudless, XeFGInputState, compositeTarget, OutputState,
								updateDiffCounter, debugMagenta, hudDecision.runToneMapMatch && curFrame.matchedHudless != nullptr,
								useHudAlpha, debugAlphaGray,
								prevFrame.valid ? prevFrame.backbuffer.Get() : nullptr, prevFrame.valid ? fedHudless(prevFrame) : nullptr);
						}
						// In Tier 3 Hybrid, Static HUD Mask runs alongside Tone-Map Match to lock fixed UI (crosshairs/text)
						// sharp, and takes over completely when HUDLess is missing or Tone-Map Match is unavailable.
						if (runTier3)
						{
							hudTierPass.RecordStaticHudComposite(cmdList, curFrame.backbuffer.Get(), XeFGInputState,
								compositeTarget, OutputState, debugMagenta);
						}
					}
					if (compositeTarget != output)
						context->directOutput = false;
				}
			}

			// Nothing that XeFG and what follows it make of two scenes is of any use: the new one's real frame
			if (context->frames[context->current].cutLooked)
				sceneCut.Stamp(cmdList, context->directOutput || !context->outputs[frameIndex - 1] ? output : context->outputs[frameIndex - 1].Get());

			// Opt-in split-screen debug comparison (0% overhead when disabled)
			if (Plugin::options.hudSplitCompare.load(std::memory_order_relaxed) && hudTierPass.Available() && context)
			{
				const Frame& curFrame = context->frames[context->current];
				ID3D12Resource* splitTarget = context->directOutput
					? (HudTierPass::IsUavCompatibleFormat(output->GetDesc().Format) ? output : nullptr)
					: (context->outputs[frameIndex - 1] != nullptr
						? context->outputs[frameIndex - 1].Get()
						: (HudTierPass::IsUavCompatibleFormat(output->GetDesc().Format) ? output : nullptr));
				if (splitTarget && curFrame.backbuffer)
				{
					hudTierPass.RecordSplitCompare(cmdList, curFrame.backbuffer.Get(), XeFGInputState,
						splitTarget, OutputState, Plugin::options.hudSplitPos.load(std::memory_order_relaxed));
					if (splitTarget != output)
						context->directOutput = false;
				}
			}

			if (abProfiler.IsActive())
				abProfiler.EndStage(cmdList, frameIndex - 1u, xefg_ab::StageSpan::Hud);

			if (!context->directOutput && context->outputs[frameIndex - 1])
			{
				if (abProfiler.IsActive())
					abProfiler.BeginStage(cmdList, frameIndex - 1u, xefg_ab::StageSpan::GeneratedCopy);
				didGeneratedCopy = true;
				const auto outDesc = output->GetDesc();
				const uint32_t outW = static_cast<uint32_t>(outDesc.Width);
				const uint32_t outH = outDesc.Height;
				if (context->hasOutputInterpolatedSubrect &&
					VulkanPolicy::IsStrictSubrect(context->outputInterpolatedSubrect, outW, outH))
				{
					const auto borderSrc = RealSourceForLaterEval(frameIndex, backbuffer, usedCaptureList);
					if (borderSrc.resource && output != borderSrc.resource)
					{
						const auto bbDesc = borderSrc.resource->GetDesc();
						if (bbDesc.Width == outDesc.Width && bbDesc.Height == outDesc.Height &&
							TypedFormat(bbDesc.Format) == TypedFormat(outDesc.Format))
						{
							Copy(cmdList, output, OutputState, borderSrc.resource, borderSrc.state);
							if (borderSrc.redirected)
								gameReadsDoneTracker.RecordRedirectedBorder();
						}
						else
						{
							static bool warnedBorderCopySkip = false;
							if (!std::exchange(warnedBorderCopySkip, true))
								Log::Warn("DX12: skipping border CopyResource from backbuffer ({}x{}, {}) to mismatched output ({}x{}, {})",
									static_cast<uint64_t>(bbDesc.Width), bbDesc.Height, FormatName(TypedFormat(bbDesc.Format)),
									static_cast<uint64_t>(outDesc.Width), outDesc.Height, FormatName(TypedFormat(outDesc.Format)));
						}
					}
					CopySubrect(cmdList, output, OutputState, context->outputs[frameIndex - 1].Get(), OutputState,
						context->outputInterpolatedSubrect.baseX, context->outputInterpolatedSubrect.baseY,
						context->outputInterpolatedSubrect.width, context->outputInterpolatedSubrect.height);
				}
				else
				{
					Copy(cmdList, output, OutputState, context->outputs[frameIndex - 1].Get(), OutputState);
				}
				if (abProfiler.IsActive())
					abProfiler.EndStage(cmdList, frameIndex - 1u, xefg_ab::StageSpan::GeneratedCopy);
			}

			// How far the picture went in each of the steps, for the log. What the WMMA bridge makes is only there after the list
			if (frameIndex == 1u)
				stepWatch.Next();
			if (const Frame &older = context->frames[context->PrevIndex()], &newer = context->frames[context->current];
				stepWatch.Wants() && context->pairValid && older.valid && newer.valid && currentExecRoute != ActiveExecRoute::VulkanWmma)
				stepWatch.Frame(device.Get(), cmdList, frameIndex, effectiveCount, output, older.backbuffer.Get(), newer.backbuffer.Get());
		}
		else
		{
			Log::ScopedDredEvent dredSkipCopy(cmdList, L"dlssg-to-xefg: skip-copy");
			const auto skipSrc = RealSourceForLaterEval(frameIndex, backbuffer, usedCaptureList);
			Copy(cmdList, output, OutputState, skipSrc.resource, skipSrc.state);
			if (skipSrc.redirected)
				gameReadsDoneTracker.RecordRedirectedSkip();
		}
	}

	if (output)
	{
		using xefg_mfg_outputs::How;
		logOutput(result != InterpolateResult::Interpolated ? How::Real :
			currentExecRoute == ActiveExecRoute::VulkanWmma || context->lastUsedIntelBridge ? How::Later :
			!context->directOutput ? How::Copied : composedIntoOutput ? How::Own : How::Xefg);
		TellSkip(cmdList, skipHint.buffer, result != InterpolateResult::Interpolated,
			result == InterpolateResult::Interpolated && context->frames[context->current].cutLooked);
	}

	if (profileThisFrame)
	{
		hudPassProfiler.Mark(cmdList, 5);
		hudPassProfiler.ResolveSlot(cmdList);
	}

	if (abProfiler.IsActive())
		abProfiler.EndEvalStages(cmdList, frameIndex - 1u);

	{
		xefg_mfg_copies::EvalSample copySample{};
		copySample.frameIndex = frameIndex;
		copySample.frameCount = effectiveCount;
		copySample.hasOutputReal = (outputReal != nullptr);
		copySample.outputRealPtr = reinterpret_cast<uintptr_t>(outputReal);
		copySample.backbufferPtr = reinterpret_cast<uintptr_t>(backbuffer);
		copySample.hasOutput = (output != nullptr);
		if (output)
		{
			const auto od = output->GetDesc();
			copySample.outputHasUav = (od.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0;
			copySample.outputFormat = static_cast<uint32_t>(TypedFormat(od.Format));
		}
		if (outputReal)
		{
			const auto rd = outputReal->GetDesc();
			copySample.outputRealHasUav = (rd.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0;
			copySample.outputRealFormat = static_cast<uint32_t>(TypedFormat(rd.Format));
		}
		copySample.didOutputRealCopy = didOutputRealCopy;
		copySample.didCaptureCopy = didCaptureCopy;
		copySample.didGeneratedCopy = didGeneratedCopy;
		copySample.outputPtr = reinterpret_cast<uintptr_t>(output);
		copySample.didDirectFirst = (context != nullptr && frameIndex == 1 && effectiveCount > 1 &&
			context->mfgDirectPair && context->directOutput && result == InterpolateResult::Interpolated);
		copySample.directFirstReason = (context != nullptr && context->mfgDirectReason) ? context->mfgDirectReason : "none";
		copySample.didCompose = result == InterpolateResult::Interpolated && composedIntoOutput && context->directOutput;
		copySample.gameReadsDoneReason = (lastGameReadsDoneReason && lastGameReadsDoneReason[0] != '\0')
			? lastGameReadsDoneReason : "none";
		xefg_mfg_copies::WindowSummary copySummary{};
		if (mfgCopiesTracker.RecordEval(copySample, evalNowMs, copySummary))
		{
			const char* outFmt = copySummary.outTotalCount > 0u
				? FormatName(static_cast<DXGI_FORMAT>(copySummary.lastOutFormat))
				: "none";
			const char* realFmt = copySummary.outRealTotalCount > 0u
				? FormatName(static_cast<DXGI_FORMAT>(copySummary.lastOutRealFormat))
				: "none";
			Log::Info("{}", xefg_mfg_copies::FormatSummaryJson(copySummary, outFmt, realFmt));
		}
		game_reads_done::SummaryWindow grdSummary{};
		if (gameReadsDoneTracker.MaybeFlush(evalNowMs, grdSummary))
			Log::Info("{}", game_reads_done::FormatSummaryJson(grdSummary));
	}

	completionStamp.RecordAndPoll(device.Get(), cmdList);

	return result == InterpolateResult::Failed ? NGX_FAIL : NGX_SUCCESS;
}
