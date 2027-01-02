#include "Plugin.h"
// The nvngx_dlssg exports for DX12. XeFG has no Vulkan API, the Vulkan exports are in ExportsVulkan.cpp and hand
// the calls to MFG-Unlocker's provider
#include "D3D12QueueFence.h"
#include "FrameGenerator.h"
#include "InterpolationTimePolicy.h"
#include "BridgeFaultTest.h"
#include "QueueHooks.h"
#include "HangWatchdog.h"
#include "LongFrames.h"
#include "AsyncFrameTimer.h"
#include "DisableSentinel.h"
#include "Log.h"
#include "MfgPort/Cuda/cuda_route.h"
#include "StackRoom.h"
#include "Util.h"
#include "hudless/FindHudless.h"
#include "vulkan/Vkd3dInterop.h"
#include "vulkan/xvk.h"
#include "recording/Recording.h"

#include <dxgi.h>

#include <atomic>
#include <chrono>
#include <format>
#include <mutex>
#include <string>

#define NGX_EXPORT extern "C" __declspec(dllexport)

// The handle given out is ours, the caller hands it back untouched
struct FeatureHandle : NGXHandle
{
	ComPtr<ID3D12Device> d3dDevice;
	std::shared_ptr<FrameGenerator> generator;
	bool onVulkan = false;
};

// v17r63: Background reaper for heavy DeferredDestroy entries added by ReleaseFeature when FG is toggled off
// (and EvaluateFeature stops being called). Uses a 100 ms threadpool timer with a 2 s timeout, only reaps
// entries whose GPU fences have all completed, and serializes against EvaluateFeature via gEvalReapMutex.
namespace
{
	std::mutex gEvalReapMutex;
	std::unique_ptr<Vkd3dInterop::Runtime> gVkd3dRuntime;
	ID3D12Device* gVkd3dInitFailedDevice = nullptr;   // compared only, never dereferenced (guarded by gEvalReapMutex)

	// Must be called with gEvalReapMutex held.
	bool WantVkd3dVulkanLocked(ID3D12Device* d3dDevice) noexcept
	{
		if (!Vkd3dInterop::kRuntimeRoutingEnabled || !d3dDevice)
			return false;
		int32_t effPath = 0;
		int32_t model = 0;
		FrameGenerator::QueryCurrentD3D12PathAndModel(effPath, model);
		if (effPath != Vkd3dInteropPolicy::kPathWmma || model != Vkd3dInteropPolicy::kMfgModel)
			return false;
		if (gVkd3dRuntime && gVkd3dRuntime->D3DDevice() == d3dDevice)
			return gVkd3dRuntime->IsAvailable();
		// One attempt per device: a failed Initialize (no port, coopmat install, allocator) must not be retried on
		// every Evaluate, and the WMMA path it left without a backend gets the legacy bridge instead.
		if (gVkd3dInitFailedDevice == d3dDevice)
			return false;
		auto rt = std::make_unique<Vkd3dInterop::Runtime>();
		if (!rt->Initialize(d3dDevice, effPath, model))
		{
			gVkd3dInitFailedDevice = d3dDevice;
			FrameGenerator::EnsureLegacyWmmaBridgeFallback(d3dDevice);
			return false;
		}
		gVkd3dRuntime = std::move(rt);
		return gVkd3dRuntime->IsAvailable();
	}

	void ArmDeferredReaper() noexcept;

	void RetireGeneratorLocked(FeatureHandle& feature) noexcept
	{
		if (!feature.generator)
			return;
		if (feature.onVulkan)
		{
			if (gVkd3dRuntime && gVkd3dRuntime->XvkDevice())
				xvk::WaitRecordedIdle(gVkd3dRuntime->XvkDevice(), 500'000'000ull);
			DeferredDestroy::Add(std::move(feature.generator), /*heavy=*/true);
			return;
		}
		auto signals = feature.generator->ActiveGpuSignals();
		const bool parked = feature.generator->TryParkContext();
		const bool hasSignals = !signals.empty();
		DeferredDestroy::Add(std::move(feature.generator), /*heavy=*/true, std::move(signals));
		if (hasSignals || parked)
			ArmDeferredReaper();
	}

	void SwitchFeatureSideLocked(FeatureHandle& feature, bool toVulkan)
	{
		RetireGeneratorLocked(feature);
		if (toVulkan && gVkd3dRuntime && gVkd3dRuntime->IsAvailable() && gVkd3dRuntime->XvkDevice())
		{
			feature.generator = std::make_shared<FrameGenerator>(gVkd3dRuntime->XvkDevice(), /*vkd3dInterop=*/true);
			feature.onVulkan = true;
		}
		else
		{
			feature.generator = std::make_shared<FrameGenerator>(feature.d3dDevice.Get(), /*vkd3dInterop=*/false);
			feature.onVulkan = false;
		}
		Log::Info("vkd3d {}", Vkd3dInteropPolicy::FormatMovedLog(feature.onVulkan));
	}
	std::mutex gReaperTimerMutex;
	PTP_TIMER gReaperTimer = nullptr;
	std::atomic<uint64_t> gReaperStartMs{ 0 };
	std::atomic<uint64_t> gReaperGeneration{ 0 };
	std::atomic<bool> gReaperArmed{ false };
	constexpr DWORD kReaperPeriodMs = 100;
	constexpr uint64_t kReaperTimeoutMs = 2000;

	void DisarmDeferredReaperLocked(uint64_t expectedGen) noexcept
	{
		if (gReaperGeneration.load(std::memory_order_acquire) != expectedGen)
			return;
		if (gReaperTimer)
			SetThreadpoolTimer(gReaperTimer, nullptr, 0, 0);
		gReaperArmed.store(false, std::memory_order_release);
	}

	VOID CALLBACK DeferredReaperCallback(PTP_CALLBACK_INSTANCE, PVOID, PTP_TIMER) noexcept
	{
		if (Log::IsProcessShuttingDown() || !gReaperArmed.load(std::memory_order_acquire))
			return;

		std::unique_lock evalLock(gEvalReapMutex, std::try_to_lock);
		if (!evalLock.owns_lock())
			return;

		const uint64_t gen = gReaperGeneration.load(std::memory_order_acquire);
		const uint64_t nowMs = GetTickCount64();
		const uint64_t startMs = gReaperStartMs.load(std::memory_order_acquire);
		const uint64_t elapsedMs = (nowMs >= startMs) ? (nowMs - startMs) : 0;

		FrameGenerator::SweepParkedContext(nowMs);
		const auto res = DeferredDestroy::CollectFenceReady();
		if (res.freedHeavyCount > 0)
		{
			Log::Info("deferred_release \"freed_ms\":{},\"freed_heavy\":{},\"freed_total\":{}",
				elapsedMs, res.freedHeavyCount, res.freedCount);
		}

		const bool hasParked = FrameGenerator::HasParkedContext();
		if (res.remainingFencePendingHeavyCount == 0 && !hasParked)
		{
			std::scoped_lock tlock(gReaperTimerMutex);
			DisarmDeferredReaperLocked(gen);
			return;
		}

		const uint64_t timeoutMs = hasParked ? (kParkedContextMaxAgeMs + 1000) : kReaperTimeoutMs;
		if (elapsedMs >= timeoutMs)
		{
			if (hasParked)
				FrameGenerator::DropParkedContext("expired");
			Log::Info("deferred_release \"state\":\"timeout\",\"elapsed_ms\":{},\"pending_heavy\":{}",
				elapsedMs, res.remainingFencePendingHeavyCount);
			std::scoped_lock tlock(gReaperTimerMutex);
			DisarmDeferredReaperLocked(gen);
		}
	}

	void ArmDeferredReaper() noexcept
	{
		if (Log::IsProcessShuttingDown())
			return;
		std::scoped_lock lock(gReaperTimerMutex);
		if (!gReaperTimer)
			gReaperTimer = CreateThreadpoolTimer(&DeferredReaperCallback, nullptr, nullptr);
		if (!gReaperTimer)
			return;
		gReaperGeneration.fetch_add(1, std::memory_order_acq_rel);
		gReaperStartMs.store(GetTickCount64(), std::memory_order_release);
		gReaperArmed.store(true, std::memory_order_release);
		ULARGE_INTEGER due{};
		due.QuadPart = static_cast<ULONGLONG>(-static_cast<LONGLONG>(kReaperPeriodMs) * 10000LL);
		FILETIME ft{};
		ft.dwLowDateTime = due.LowPart;
		ft.dwHighDateTime = due.HighPart;
		SetThreadpoolTimer(gReaperTimer, &ft, kReaperPeriodMs, 25);
	}

	void ShutdownDeferredReaper() noexcept
	{
		PTP_TIMER timer = nullptr;
		{
			std::scoped_lock lock(gReaperTimerMutex);
			gReaperArmed.store(false, std::memory_order_release);
			timer = gReaperTimer;
			gReaperTimer = nullptr;
			if (timer)
				SetThreadpoolTimer(timer, nullptr, 0, 0);
		}
		if (timer)
		{
			WaitForThreadpoolTimerCallbacks(timer, TRUE);
			CloseThreadpoolTimer(timer);
		}
	}
} // namespace

static NGXResult InitHere(ID3D12Device* device)
{
	if (DisableSentinel::IsDisabled())
	{
		static std::atomic<bool> sLogged{ false };
		if (!sLogged.exchange(true, std::memory_order_relaxed))
			Log::Info("dlssg_to_xefg.disabled detected beside DLL; D3D12 NGX init skipped");
		return NGX_FAIL_FEATURE_NOT_SUPPORTED;
	}
	static const bool logged = []
		{
			Log::Info("dlssg-to-xefg, XeFG replacing DLSS Frame Generation. Free software under GPLv3, if you paid for "
				"it you've been scammed");
			return true;
		}();

	static std::once_flag sEnvOnce;
	std::call_once(sEnvOnce, [] { Plugin::ApplyEnvOverrides(); });

	{
		LARGE_INTEGER qpcStart{}, qpcEnd{};
		QueryPerformanceCounter(&qpcStart);
		const bool loaded = XeFG::Load();
		QueryPerformanceCounter(&qpcEnd);
		if (qpcEnd.QuadPart > qpcStart.QuadPart)
			FrameGenerator::RecordXeFgLoadTicks(qpcEnd.QuadPart - qpcStart.QuadPart);
		if (!loaded)
			return NGX_FAIL_FEATURE_NOT_SUPPORTED;
	}

	Log::NotifyDlssgIdleInit();

	// What the game makes from here on is seen. Nothing while the option is off
	find_hudless::Watch(device);

	// Probe XMX (native) and CUDA support now, so the menu can disable paths that would fail before the first FG
	// context. The device is the earliest reliable one, and a null one leaves the probe to CreateContext.
	FrameGenerator::ProbeSupport(device);

	return NGX_SUCCESS;
}

// Loading XeFG and trying the card's ways to run its networks takes more of the stack than some games' threads have
static NGXResult Init(ID3D12Device* device)
{
	return stack_room::Do("the mod's start", [device] { return InitHere(device); });
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_Init(unsigned long long, const wchar_t*, ID3D12Device* device, const void*,
	uint32_t)
{
	return Init(device);
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_Init_Ext(unsigned long long, const wchar_t*, ID3D12Device* device, uint32_t,
	const void*)
{
	return Init(device);
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_Shutdown()
{
	// Skip blocking GPU fence waits and D3D12/XeFG COM teardown while the OS loader is shutting down the process
	// (avoids loader-lock deadlocks and late driver-detach aborts such as amdxc64.dll 0xC0000409 / 0x40000015).
	if (Log::IsProcessShuttingDown())
		return NGX_SUCCESS;
	Log::ShutdownDlssgIdleTimer();
	BridgeFaultTest::Shutdown(/*waitCallbacks=*/true);
	QueueHooks::ShutdownOverlap(/*waitThread=*/true);
	ShutdownDeferredReaper();
	FrameGenerator::DropParkedContext("shutdown");
	FrameGenerator::LogOverlayExit();
	AsyncFrameTimer::Shutdown();
	HangWatchdog::Shutdown();
	D3D12QueueFence::WaitAllPending(1000);
	{
		std::scoped_lock lock(gEvalReapMutex);
		gVkd3dInitFailedDevice = nullptr;
		if (gVkd3dRuntime)
		{
			gVkd3dRuntime->Shutdown();
			gVkd3dRuntime.reset();
		}
	}
	DeferredDestroy::Collect(true);
	xefg_cuda::FlushBlobCache();
	return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_Shutdown1(ID3D12Device*) { return NVSDK_NGX_D3D12_Shutdown(); }

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_GetScratchBufferSize(uint32_t, const NGXParameter*, size_t* size)
{
	if (!size)
		return NGX_FAIL_INVALID_PARAMETER;

	*size = 0;
	return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_GetFeatureRequirements(IDXGIAdapter*, const void*,
	NGXFeatureRequirement* requirement)
{
	if (!requirement)
		return NGX_FAIL_INVALID_PARAMETER;

	requirement->FeatureSupported = 0;
	requirement->MinHWArchitecture = 0;
	strcpy_s(requirement->MinOSVersion, "10.0.0");

	return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_CreateFeature(ID3D12GraphicsCommandList* cmdList, uint32_t feature,
	NGXParameter* params, NGXHandle** handle)
{
	if (!cmdList || !params || !handle)
		return NGX_FAIL_INVALID_PARAMETER;

	if (feature != NGX_FEATURE_FRAME_GENERATION)
		return NGX_FAIL_FEATURE_NOT_SUPPORTED;

	ComPtr<ID3D12Device> device;
	if (FAILED(cmdList->GetDevice(IID_PPV_ARGS(&device))))
		return NGX_FAIL_PLATFORM_ERROR;

	if (Init(device.Get()) != NGX_SUCCESS)
		return NGX_FAIL_FEATURE_NOT_SUPPORTED;

	Plugin::activeApi.store(Plugin::ActiveApi::D3D12, std::memory_order_release);
	Log::WarnForeignFgMods(false, false, Plugin::gpuVendorId.load(std::memory_order_relaxed));

	// The XeFG context is created on the first evaluation, once the resources are known. Api distinguishes D3D12 from
	// Vulkan handles while both share a single 1-based counter strictly below 1,000,000.
	// Serialized with the deferred reaper: an old generator may be destroyed on the threadpool while this one registers.
	std::scoped_lock reapLock(gEvalReapMutex);
	const bool startOnVulkan = WantVkd3dVulkanLocked(device.Get()) && gVkd3dRuntime && gVkd3dRuntime->XvkDevice();
	auto* fh = new FeatureHandle{};
	fh->Id = AllocateSharedNGXHandleId();
	fh->Api = NGXHandleApi::D3D12;
	fh->d3dDevice = device;
	if (startOnVulkan)
	{
		fh->generator = std::make_shared<FrameGenerator>(gVkd3dRuntime->XvkDevice(), /*vkd3dInterop=*/true);
		fh->onVulkan = true;
		Log::Info("vkd3d {}", Vkd3dInteropPolicy::FormatMovedLog(true));
	}
	else
	{
		fh->generator = std::make_shared<FrameGenerator>(device.Get(), /*vkd3dInterop=*/false);
		fh->onVulkan = false;
	}
	*handle = fh;
	Log::NotifyDlssgIdleFeatureCreated();

	return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_ReleaseFeature(NGXHandle* handle)
{
	if (!handle)
		return NGX_FAIL_INVALID_PARAMETER;

	// A Vulkan feature isn't ours to read as a D3D12 one
	if (IsVulkanHandle(handle))
		return NGX_FAIL_FEATURE_NOT_FOUND;

	auto feature = static_cast<FeatureHandle*>(handle);
	{
		std::scoped_lock reapLock(gEvalReapMutex);
		RetireGeneratorLocked(*feature);
	}
	delete feature;

	return NGX_SUCCESS;
}

// Around a call for a generated frame, under gEvalReapMutex: says when one of the game's frames took far longer than usual, and how much of it was in here
class EvaluateClock
{
public:
	explicit EvaluateClock(uint32_t index) noexcept : first(index <= 1u), from(xefg_card::Sensors::Now()) {}
	~EvaluateClock()
	{
		static LongFrames frames;
		if (const auto l = frames.Call(first, from, xefg_card::Sensors::Now()); l.is)
		{
			// The memory watch asks on a thread of its own. If long frames keep coming together with that, it is what holds them up
			const double asking = xefg_card::Sensors::Asking(from - l.tookMs, from);
			Log::Info("A long frame: {:.0f} ms instead of {:.1f}. {:.1f} ms of it were in this mod's calls, the rest is the game's, the driver's or Windows'{}{}", l.tookMs, l.usualMs, l.ownMs,
				asking > 0.0 ? std::format(". In {:.1f} ms of it another thread of this mod asked how full the memory is", asking) : std::string{},
				l.others ? std::format(". {} more since the last one that is told of here", l.others) : std::string{});
		}
	}
	EvaluateClock(const EvaluateClock&) = delete;
	EvaluateClock& operator=(const EvaluateClock&) = delete;

private:
	const bool first;
	const double from;
};

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_EvaluateFeature(ID3D12GraphicsCommandList* cmdList, const NGXHandle* handle,
	NGXParameter* params, void*)
{
	if (!cmdList || !handle || !params)
		return NGX_FAIL_INVALID_PARAMETER;

	if (IsVulkanHandle(handle))
		return NGX_FAIL_FEATURE_NOT_FOUND;

	std::unique_lock evalLock(gEvalReapMutex);
	const uint32_t multiFrameIndex = params->GetOr<uint32_t>("DLSSG.MultiFrameIndex", 1u);
	const EvaluateClock clock(multiFrameIndex);
	DeferredDestroy::Collect();

	auto* feature = const_cast<FeatureHandle*>(static_cast<const FeatureHandle*>(handle));
	const bool wantVulkan = WantVkd3dVulkanLocked(feature->d3dDevice.Get());
	const auto sw = Vkd3dInteropPolicy::EvaluateSideSwitch({ feature->onVulkan, wantVulkan, multiFrameIndex });
	if (sw.shouldSwitch)
		SwitchFeatureSideLocked(*feature, sw.targetOnVulkan);
	recording::Evaluate(cmdList, *params);

	if (feature->onVulkan && gVkd3dRuntime && gVkd3dRuntime->IsAvailable())
	{
		bool fellBack = false;
		bool recordedOnCmdList = false;
		const NGXResult res = gVkd3dRuntime->Evaluate(
			cmdList,
			*params,
			[&](ID3D12GraphicsCommandList* xvkList, const NGXParameter& wrappedParams) {
				return feature->generator->EvaluateFrame(xvkList, wrappedParams);
			},
			fellBack,
			recordedOnCmdList);
		if (fellBack)
		{
			FrameGenerator::EnsureLegacyWmmaBridgeFallback(feature->d3dDevice.Get());
			if (!recordedOnCmdList)
			{
				SwitchFeatureSideLocked(*feature, /*toVulkan=*/false);
				return feature->generator->EvaluateFrame(cmdList, *params);
			}
		}
		return res;
	}

	const NGXResult res = feature->generator->EvaluateFrame(cmdList, *params);
	// OptiScaler can draw over the frame on the same list (its reprojection, the interface). It would be written over where the frame comes after that list,
	// so it is told, and can wait with it. It sets 0 before; one that doesn't know the name isn't bothered
	const bool later = feature->generator->TakeOutputsLater();
	if (params->GetOr<uint32_t>("OptiScaler.DLSSG.OutputsWrittenLater", 2u) != 2u)
		params->Set("OptiScaler.DLSSG.OutputsWrittenLater", later ? 1u : 0u);
	return res;
}

static NGXResult GetCurrentSettingsCallback(NGXHandle* handle, NGXParameter* params)
{
	if (!handle || !params)
		return NGX_FAIL_INVALID_PARAMETER;

	params->Set("DLSSG.MustCallEval", 1);
	params->Set("DLSSG.BurstCaptureRunning", 0);

	return NGX_SUCCESS;
}

static NGXResult EstimateVRAMCallback(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
	uint32_t, size_t* estimatedSize)
{
	// A guess, same as dlssg-to-fsr3
	if (estimatedSize)
		*estimatedSize = 300 * 1024 * 1024;

	return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_PopulateParameters_Impl(NGXParameter* params)
{
	if (!params)
		return NGX_FAIL_INVALID_PARAMETER;

	params->Set("DLSSG.GetCurrentSettingsCallback", reinterpret_cast<void*>(&GetCurrentSettingsCallback));
	params->Set("DLSSG.EstimateVRAMCallback", reinterpret_cast<void*>(&EstimateVRAMCallback));
	params->Set("DLSSG.MultiFrameCountMax", (int)FrameGenerator::MaxFrames);
	params->Set("OptiScaler.DLSSG.SupportsCaptureList", 1);
	static std::atomic<uint32_t> sPopulateProbeLogs{ 0 };
	const uint32_t callIndex = sPopulateProbeLogs.fetch_add(1, std::memory_order_relaxed) + 1u;
	const bool preInit = (XeFG::Module() == nullptr);
	const bool disabled = DisableSentinel::IsDisabled();
	const auto probeStart = std::chrono::steady_clock::now();
	const bool supported = !disabled && stack_room::Do("the look at XeFG's library", [] { return XeFG::ProbeInterpolationTime(); });
	const double probeMs = std::chrono::duration<double, std::milli>(
		std::chrono::steady_clock::now() - probeStart).count();
	xefg_time::Publish(*params, supported);
	if (callIndex <= 3u)
	{
		int currentVal = -1;
		int legacyVal = -1;
		params->Get("FrameInterpolation.SupportsInterpolationTime", &currentVal);
		params->Get("DLSSG.SupportsInterpolationTime", &legacyVal);
		Log::Info("interp_time_probe \"call\":{},\"pre_init\":{},\"disabled\":{},\"supported\":{},\"current\":{},\"legacy\":{},\"ms\":{:.3f},\"xefg_loaded_after\":{}",
			callIndex, preInit ? 1 : 0, disabled ? 1 : 0, supported ? 1 : 0,
			currentVal, legacyVal, probeMs, XeFG::Module() != nullptr ? 1 : 0);
	}

	return NGX_SUCCESS;
}
