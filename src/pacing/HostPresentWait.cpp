// Adapted from Coldwood1026/OptiScaler (@70676c5, XeFGPacing.h, GPL-3.0)
// and Magpie Experimental 0.7.1 (SAOG0721, XeSSFGPacing.h / XeSSFGCompatibility.h, GPL-3.0).
// NVIDIA NvAPI_D3D12_SetFlipConfig interface ID and V2 struct layout from MFG-Unlocker 1.7.3 (MIT).

#include "HostPresentWait.h"
#include "HostPresentWaitPolicy.h"
#include "../QueueHooks.h"
#include "../Timing/FeatureMeasure.h"
#include "PacingPolicy.h"

#include "../Log.h"
#include "../host/XeFgHost.h"
#include "../Plugin.h"
#include "../warp/HostWarp.h"
#ifndef _WIN32
#ifndef XEFG_LINUX_SYNTAX_CHECK
#define XEFG_LINUX_SYNTAX_CHECK 1
#endif
#endif
#include "../host/XeFgPatchTransaction.h"
#include <span>

#include <d3d12.h>
#include <wrl/client.h>

#ifdef _MSC_VER
#include <intrin.h>
#define XEFG_RETURN_ADDRESS() _ReturnAddress()
#else
#define XEFG_RETURN_ADDRESS() __builtin_return_address(0)
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>

#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002u
#endif
#ifndef TIMER_ALL_ACCESS
#define TIMER_ALL_ACCESS 0x1F0003u
#endif

namespace Pacing::HostPresentWait
{
namespace
{
using PresentFn = int64_t (*)(void*, uint32_t, uint32_t, uint64_t, void*, void*, uint64_t);
using SchedFn = bool (*)(void*, void*, uint8_t, void*, uint32_t);
using RingSnapshotFn = void* (*)(void*, void*);
using TimestampFn = void* (*)(void*, int64_t*, void*, void*, uint32_t, uint32_t);

using NvApiQueryInterfaceFn = void* (__cdecl*)(uint32_t id);
using NvApiSetFlipConfigFn = int (__cdecl*)(IUnknown* queue, UINT vidPnSourceId, void* config);

constexpr uint32_t kNvApiSetFlipConfigId = 0xF3148C42u;
constexpr uint32_t kNvFlipConfigVersion2 = 0x20018u;

struct NvFlipConfigV2
{
	uint32_t version = kNvFlipConfigVersion2;
	uint32_t nFramesPerBatch = 0u;
	uint32_t flipConfigFeedbackMask = 0u;
	uint32_t nPresentedFramesPerBatch = 1u;
	float timePerBatchMs = -1.0f;
	float minControlFrameTimeMs = 0.0f;
};
static_assert(sizeof(NvFlipConfigV2) == 0x18u);

struct CallbackScope
{
	std::atomic<uint32_t>& counter;
	explicit CallbackScope(std::atomic<uint32_t>& c) noexcept : counter(c)
	{
		counter.fetch_add(1u, std::memory_order_acq_rel);
	}
	~CallbackScope()
	{
		counter.fetch_sub(1u, std::memory_order_release);
	}
};

struct HighResWaitableTimer
{
	HANDLE handle = nullptr;
	HighResWaitableTimer() noexcept
	{
		using CreateWaitableTimerExWFn = HANDLE (WINAPI*)(void*, LPCWSTR, DWORD, DWORD);
		if (HMODULE k32 = GetModuleHandleW(L"kernel32.dll"))
		{
			if (auto fn = reinterpret_cast<CreateWaitableTimerExWFn>(GetProcAddress(k32, "CreateWaitableTimerExW")))
			{
				handle = fn(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
				if (!handle)
					handle = fn(nullptr, nullptr, 0u, TIMER_ALL_ACCESS);
			}
		}
	}
	~HighResWaitableTimer()
	{
		if (handle)
			CloseHandle(handle);
	}
	HighResWaitableTimer(const HighResWaitableTimer&) = delete;
	HighResWaitableTimer& operator=(const HighResWaitableTimer&) = delete;
};

struct RuntimeState
{
	std::mutex mutex;
	HMODULE fgModule = nullptr;
	uint8_t* fgBase = nullptr;
	size_t fgImageSize = 0;
	const HostPresentWaitLayout* layout = nullptr;

	std::array<XeFgHost::Patch, 3> thunkPatches{};
	bool thunksInstalled = false;
	bool poisoned = false;

	PresentFn nativePresent = nullptr;
	SchedFn nativeSched = nullptr;
	RingSnapshotFn nativeRingSnapshot = nullptr;
	TimestampFn nativeTimestamp = nullptr;

	ID3D12CommandQueue* presentQueue = nullptr;
	std::atomic<ID3D12CommandQueue*> presentQueueAtomic{ nullptr };
	NvApiSetFlipConfigFn nvSetFlipConfig = nullptr;
	std::mutex flipMutex;
	bool nvFlipConfigActive = false;
	// SetFlipConfig may be exported but refused (e.g. GPUs without flip metering): frames after the first are only
	// left to the driver once a call has succeeded, and a refusal stops further calls for the session.
	std::atomic<bool> nvFlipOk{ false };
	std::atomic<bool> nvFlipFailed{ false };

	// HoldBack. The fence passes n when the graphics card is through with everything that the game gave it for its nth picture
	std::mutex pictureMutex;
	Microsoft::WRL::ComPtr<ID3D12Fence> pictureFence;
	ID3D12CommandQueue* pictureQueue = nullptr; // that it belongs to
	uint64_t pictures = 0u; // so far
	HoldBack holdBack;
	std::atomic<int64_t> lastShownQpc{ 0 }; // when the last frame before a picture had been handed over
	std::atomic<double> stepShare{ 1.0 };

	uint32_t vendorId = 0u;
	uint32_t fgFactor = 2u;
	bool vsync = false;
	bool fgEnabled = false;
	PacingMode activeMode = PacingMode::XefgNative;
	bool nvMetered = false;
	std::string state = "inactive";

	LARGE_INTEGER qpcFreq{};
	std::atomic<uint32_t> activeCallbacks{ 0u };
	std::atomic<bool> pacingEnabled{ false };
	std::atomic<bool> nvMeteredAtomic{ false };
	std::atomic<uint64_t> resetEpoch{ 1u };

	std::atomic<uint64_t> lateFrames{ 0u };
	std::atomic<uint64_t> outputCalls{ 0u };
	std::atomic<uint64_t> totalPresents{ 0u };
	std::atomic<int64_t> lastPeriodNs{ 0 };
	std::atomic<int64_t> lastStepNs{ 0 };
	std::atomic<int64_t> lastLogQpc{ 0 };
	std::atomic<int64_t> lastStuckCheckQpc{ 0 };
	std::atomic<bool> fgEnabledAtomic{ false };
	std::atomic<uint32_t> fgFactorAtomic{ 2u };

	std::mutex stuckLock;
	uint64_t prevStuckPresents = 0u;
	uint64_t prevStuckExecutes = 0u;
	StuckWatch stuckWatch{};

	std::mutex outputLock;
	std::array<int64_t, 512> outputTimestampsNs{};
	size_t outputPos = 0;
	size_t outputCount = 0;

	bool csvEnabled = false;
	std::mutex csvLock;
	std::ofstream csvFile;
};

RuntimeState& State() noexcept
{
	static RuntimeState s;
	return s;
}

int64_t NsFromQpc(int64_t qpcDelta, int64_t freq) noexcept
{
	if (freq <= 0)
		return 0;
	return (qpcDelta / freq) * 1000000000LL + ((qpcDelta % freq) * 1000000000LL) / freq;
}

int64_t QpcFromNs(int64_t ns, int64_t freq) noexcept
{
	if (freq <= 0 || ns <= 0)
		return 0;
	return (ns / 1000000000LL) * freq + ((ns % 1000000000LL) * freq) / 1000000000LL;
}

int64_t NowQpc() noexcept
{
	LARGE_INTEGER now{};
	QueryPerformanceCounter(&now);
	return now.QuadPart;
}

void WaitUntilQpc(int64_t targetQpc, int64_t freq) noexcept
{
	int64_t now = NowQpc();
	if (now >= targetQpc)
		return;

	const int64_t spinMarginQpc = QpcFromNs(HostWaitScheduler::kSpinMarginNs, freq);
	if ((targetQpc - now) > spinMarginQpc)
	{
		thread_local HighResWaitableTimer timer;
		if (timer.handle != nullptr)
		{
			const int64_t sleep100ns = NsFromQpc((targetQpc - now) - spinMarginQpc, freq) / 100;
			if (sleep100ns > 0)
			{
				LARGE_INTEGER due{};
				due.QuadPart = -sleep100ns;
				if (SetWaitableTimer(timer.handle, &due, 0, nullptr, nullptr, FALSE))
				{
					WaitForSingleObject(timer.handle, HostWaitScheduler::ComputeBoundedTimerWaitMs(sleep100ns));
					now = NowQpc();
				}
			}
		}
	}

	while (now < targetQpc)
	{
		if ((targetQpc - now) > spinMarginQpc)
			Sleep(0);
		else
			YieldProcessor();
		now = NowQpc();
	}
}

int CallNvSetFlipConfigSafe(NvApiSetFlipConfigFn fn, IUnknown* queue, NvFlipConfigV2* cfg) noexcept
{
	if (!fn || !queue || !cfg)
		return -1;
#ifdef _MSC_VER
	__try
	{
		return fn(queue, 0u, cfg);
	}
	__except (EXCEPTION_EXECUTE_HANDLER)
	{
		return -9999;
	}
#else
	return fn(queue, 0u, cfg);
#endif
}

NvApiSetFlipConfigFn ResolveRealNvApiSetFlipConfig() noexcept
{
	// Resolve directly from nvapi64.dll (real NVIDIA driver DLL), never from fakenvapi.
	HMODULE nvapi = GetModuleHandleW(L"nvapi64.dll");
	if (!nvapi)
		return nullptr;

	auto query = reinterpret_cast<NvApiQueryInterfaceFn>(GetProcAddress(nvapi, "nvapi_QueryInterface"));
	if (!query)
		return nullptr;

	return reinterpret_cast<NvApiSetFlipConfigFn>(query(kNvApiSetFlipConfigId));
}

void ApplyNvFlipConfig(RuntimeState& s, uint32_t framesPerBatch, int64_t batchPeriodNs) noexcept
{
	std::lock_guard lock(s.flipMutex);
	if (!s.nvSetFlipConfig || !s.presentQueue)
		return;
	if (framesPerBatch == 0u && !s.nvFlipConfigActive)
		return;

	NvFlipConfigV2 cfg{};
	cfg.version = kNvFlipConfigVersion2;
	cfg.nFramesPerBatch = framesPerBatch;
	cfg.flipConfigFeedbackMask = 0u;
	cfg.nPresentedFramesPerBatch = (framesPerBatch > 0u) ? framesPerBatch : 1u;
	cfg.timePerBatchMs = (framesPerBatch > 0u && batchPeriodNs > 0)
		? static_cast<float>(static_cast<double>(batchPeriodNs) / 1e6)
		: -1.0f;
	cfg.minControlFrameTimeMs = 0.0f;

	const int status = CallNvSetFlipConfigSafe(s.nvSetFlipConfig, s.presentQueue, &cfg);
	s.nvFlipConfigActive = (framesPerBatch > 0u && status == 0);
	if (framesPerBatch > 0u)
	{
		s.nvFlipOk.store(status == 0, std::memory_order_release);
		if (status != 0 && !s.nvFlipFailed.exchange(true, std::memory_order_acq_rel))
			Log::Warn("host_pacing \"nv_flip_config\":\"failed\",\"status\":{}", status);
	}
	else
	{
		s.nvFlipOk.store(false, std::memory_order_release);
	}
}

void RecordOutputTimestamp(RuntimeState& s, int64_t nowNs, uint64_t index, uint64_t multiplier,
	int64_t waitNs, bool late, bool metered) noexcept
{
	int64_t prevNs = 0;
	if (s.outputLock.try_lock())
	{
		if (s.outputCount > 0)
		{
			const size_t prevIdx = (s.outputPos + s.outputTimestampsNs.size() - 1) % s.outputTimestampsNs.size();
			prevNs = s.outputTimestampsNs[prevIdx];
		}
		s.outputTimestampsNs[s.outputPos] = nowNs;
		s.outputPos = (s.outputPos + 1) % s.outputTimestampsNs.size();
		if (s.outputCount < s.outputTimestampsNs.size())
			++s.outputCount;
		s.outputLock.unlock();
	}

	if (s.csvEnabled && s.csvLock.try_lock())
	{
		if (s.csvFile.is_open())
		{
			const double intervalMs = (prevNs > 0 && nowNs > prevNs) ? static_cast<double>(nowNs - prevNs) / 1e6 : 0.0;
			const double waitUs = static_cast<double>(waitNs) / 1e3;
			s.csvFile << nowNs << ',' << index << ',' << multiplier << ','
				<< waitUs << ',' << intervalMs << ',' << (late ? 1 : 0) << ',' << (metered ? 1 : 0) << '\n';
		}
		s.csvLock.unlock();
	}
}

void MaybeLogPeriodicStats(RuntimeState& s, int64_t nowQpc) noexcept
{
	const int64_t freq = s.qpcFreq.QuadPart;
	if (freq <= 0)
		return;
	const int64_t prevLog = s.lastLogQpc.load(std::memory_order_relaxed);
	if (prevLog != 0 && (nowQpc - prevLog) < freq * 5)
		return;
	int64_t expected = prevLog;
	if (!s.lastLogQpc.compare_exchange_strong(expected, nowQpc, std::memory_order_acq_rel))
		return;

	OutputIntervalStats stats{};
	{
		std::array<int64_t, 512> copy{};
		size_t n = 0;
		if (s.outputLock.try_lock())
		{
			n = s.outputCount;
			for (size_t i = 0; i < n; ++i)
				copy[i] = s.outputTimestampsNs[i];
			s.outputLock.unlock();
		}
		stats = ComputeOutputIntervalStats(copy.data(), n);
	}

	const double rateMs = static_cast<double>(s.lastPeriodNs.load(std::memory_order_relaxed)) / 1e6;
	const uint64_t late = s.lateFrames.load(std::memory_order_relaxed);
	const bool metered = s.nvMeteredAtomic.load(std::memory_order_relaxed);

	Log::Info(
		"host_pacing \"mode\":\"{}\",\"rate_ms\":{:.2f},\"late\":{},\"metered\":{},\"p50_ms\":{:.2f},\"p95_ms\":{:.2f},\"p99_ms\":{:.2f},\"step_share\":{:.2f}",
		PacingModeName(s.activeMode), rateMs, late, metered ? "true" : "false",
		stats.p50Ms, stats.p95Ms, stats.p99Ms, s.stepShare.load(std::memory_order_relaxed));
}

void MaybeCheckHostFgStuck(RuntimeState& s, int64_t nowQpc) noexcept
{
	const int64_t freq = s.qpcFreq.QuadPart;
	if (freq <= 0)
		return;

	const int64_t prevQpc = s.lastStuckCheckQpc.load(std::memory_order_relaxed);
	if (prevQpc != 0 && (nowQpc - prevQpc) < freq * 5)
		return;

	int64_t expected = prevQpc;
	if (!s.lastStuckCheckQpc.compare_exchange_strong(expected, nowQpc, std::memory_order_acq_rel))
		return;

	std::unique_lock lock(s.stuckLock, std::try_to_lock);
	if (!lock.owns_lock())
		return;

	const uint64_t curPresents = s.totalPresents.load(std::memory_order_relaxed);
	const uint64_t curExecutes = XeFgHost::GetHostExecuteCount();
	if (prevQpc == 0)
	{
		s.prevStuckPresents = curPresents;
		s.prevStuckExecutes = curExecutes;
		return;
	}

	const uint64_t presentDelta = (curPresents >= s.prevStuckPresents) ? (curPresents - s.prevStuckPresents) : 0u;
	const uint64_t executeDelta = (curExecutes >= s.prevStuckExecutes) ? (curExecutes - s.prevStuckExecutes) : 0u;
	s.prevStuckPresents = curPresents;
	s.prevStuckExecutes = curExecutes;

	const bool fgEnabled = s.fgEnabledAtomic.load(std::memory_order_relaxed);
	const uint32_t fgFactor = s.fgFactorAtomic.load(std::memory_order_relaxed);
	const uint32_t interp = (fgFactor > 1u) ? (fgFactor - 1u) : 0u;
	const StuckWatchEvent ev = s.stuckWatch.Feed(fgEnabled, interp, presentDelta, executeDelta);
	if (ev == StuckWatchEvent::Stuck)
	{
		Log::Warn("host_fg_stuck \"windows\":{},\"presents\":{},\"interp\":{}",
			StuckWatch::kStuckWindowsThreshold, presentDelta, interp);
	}
	else if (ev == StuckWatchEvent::Recovered)
	{
		Log::Info("host_fg_stuck \"state\":\"recovered\"");
	}
}

bool WantsNoHoldBack(const RuntimeState& s) noexcept
{
	return Plugin::options.hostPacingYields.load(std::memory_order_relaxed) && s.pacingEnabled.load(std::memory_order_acquire) &&
		!(s.nvMeteredAtomic.load(std::memory_order_relaxed) && s.nvFlipOk.load(std::memory_order_acquire)); // then it's the driver that spaces them
}

// The first frame that leads to a picture is shown from inside the game's own call, and that call waits for the last frame before. If it goes on
// right after that one and the graphics card has nothing left to do for the picture, the game was held back
void FollowPicture(RuntimeState& s) noexcept
{
	const std::lock_guard lock(s.pictureMutex);
	if (!WantsNoHoldBack(s))
		s.holdBack = {};
	else if (s.pictureFence)
	{
		const int64_t shown = s.lastShownQpc.load(std::memory_order_acquire), since = NowQpc() - shown;
		const uint64_t done = s.pictureFence->GetCompletedValue();
		s.holdBack.Next(shown != 0 && since * 1000 < s.qpcFreq.QuadPart * 3 / 2 && done >= s.pictures && done != UINT64_MAX);
	}
	s.stepShare.store(s.holdBack.Share(), std::memory_order_relaxed);
}

// Per-presenter-thread scheduler state.
thread_local HostWaitScheduler t_scheduler;
thread_local uint64_t t_epoch = 0;
thread_local void* t_ctx = nullptr;
thread_local uint8_t* t_ring = nullptr;

void EnterWorkerContext(RuntimeState& s, void* ctx) noexcept
{
	const uint64_t epoch = s.resetEpoch.load(std::memory_order_acquire);
	if (t_epoch != epoch || t_ctx != ctx)
	{
		t_scheduler.Reset();
		t_epoch = epoch;
		t_ctx = ctx;
	}
	t_scheduler.SetShare(s.stepShare.load(std::memory_order_relaxed));
	if (s.layout && ctx)
		t_ring = static_cast<uint8_t*>(ctx) + s.layout->ringOffset;
}

bool SchedulerUsable(const RuntimeState& s, void* ctx) noexcept
{
	if (!s.layout || !ctx)
		return false;
	const auto* bytes = static_cast<const uint8_t*>(ctx);
	return bytes[s.layout->limiterEnabledOffset] == 0u && bytes[s.layout->schedEnableOffset] != 0u;
}

bool ProviderPacesLastFrame(const RuntimeState& s, void* ctx, const uint8_t* burst, uint64_t count) noexcept
{
	if (!s.layout || count <= 2u || !ctx || !burst)
		return false;
	const auto* bytes = static_cast<const uint8_t*>(ctx);
	uint32_t limiterField = 0u;
	std::memcpy(&limiterField, burst + s.layout->burstLimiterField, sizeof(limiterField));
	return bytes[s.layout->limiterEnabledOffset] != 0u && limiterField == 0u;
}

// Which generated frame a Present of XeFG's pacing loop is for: index from 1 to count, the burst's generated frames. isLast: from
// the call site of the last one.
bool ReadBurstPlace(void* arg5, void* arg6, uint64_t arg7, bool isLast, uint64_t& index, uint64_t& count) noexcept
{
	const uint8_t flag = static_cast<uint8_t>(arg7);
	if (!arg5 || flag != (isLast ? 0u : 1u))
		return false;

	auto* burst = static_cast<uint8_t*>(arg5) - 0x38;
	std::memcpy(&count, burst + 8, sizeof(count));
	if (count < 2u || count > 5u) // 3x..6x; 2x (count==1) lets XeFG pace natively.
		return false;

	index = count;
	if (!isLast)
	{
		uint8_t* frames = nullptr;
		std::memcpy(&frames, burst, sizeof(frames));
		if (!frames || static_cast<uint8_t*>(arg6) < frames)
			return false;
		const uint64_t offset = static_cast<uint64_t>(static_cast<uint8_t*>(arg6) - frames);
		if ((offset % 8u) != 0u)
			return false;
		index = offset / 8u;
		if (index < 1u || index >= count)
			return false;
	}
	return true;
}

void TryPacePresent(RuntimeState& s, void* ctx, void* arg5, void* arg6, uint64_t arg7, bool isLast,
	uint64_t& outIndex, uint64_t& outMult, int64_t& outWaitNs, bool& outLate) noexcept
{
	outIndex = 0;
	outMult = 0;
	outWaitNs = 0;
	outLate = false;

	uint64_t count = 0u;
	uint64_t index = 0u;
	if (!s.layout || !ReadBurstPlace(arg5, arg6, arg7, isLast, index, count))
		return;
	auto* burst = static_cast<uint8_t*>(arg5) - 0x38;

	outIndex = index;
	outMult = count + 1u;

	if (s.nativeSched && s.nativeRingSnapshot && SchedulerUsable(s, ctx))
	{
		if (!isLast)
		{
			alignas(16) uint8_t timing[0x20]{};
			s.nativeRingSnapshot(static_cast<uint8_t*>(ctx) + s.layout->ringOffset, timing);
			const uint8_t gate = burst[s.layout->burstGateOffset] & 1u;
			const int64_t nowNs = NsFromQpc(NowQpc(), s.qpcFreq.QuadPart);
			t_scheduler.NoteFrame(index, count, nowNs, false);
			s.lastPeriodNs.store(t_scheduler.PeriodNs(), std::memory_order_relaxed);
			s.lastStepNs.store(t_scheduler.StepNs(), std::memory_order_relaxed);
			(void)s.nativeSched(ctx, burst, gate, timing, static_cast<uint32_t>(index));
		}
		return;
	}

	if (isLast && ProviderPacesLastFrame(s, ctx, burst, count))
		return;

	const int64_t freq = s.qpcFreq.QuadPart;
	const int64_t startQpc = NowQpc();
	const int64_t startNs = NsFromQpc(startQpc, freq);
	const bool metered = s.nvMeteredAtomic.load(std::memory_order_relaxed) &&
		!s.nvFlipFailed.load(std::memory_order_relaxed);

	// Frames after the first are skipped only while the driver accepted the flip config.
	const WaitPlan plan = t_scheduler.PlanWait(index, count, startNs,
		metered && s.nvFlipOk.load(std::memory_order_acquire));
	s.lastPeriodNs.store(plan.periodNs, std::memory_order_relaxed);
	s.lastStepNs.store(plan.stepNs, std::memory_order_relaxed);

	if (metered && index == 1u && plan.periodNs > 0)
		ApplyNvFlipConfig(s, static_cast<uint32_t>(count + 1u), plan.periodNs);

	if (!plan.active)
		return;

	if (plan.late)
	{
		outLate = true;
		s.lateFrames.fetch_add(1u, std::memory_order_relaxed);
		return;
	}

	if (plan.waitNs > 0)
	{
		const int64_t targetQpc = startQpc + QpcFromNs(plan.waitNs, freq);
		WaitUntilQpc(targetQpc, freq);
		outWaitNs = NsFromQpc(NowQpc() - startQpc, freq);
	}
}

int64_t PresentDetour(void* ctx, uint32_t a2, uint32_t a3, uint64_t a4, void* arg5, void* arg6, uint64_t arg7) noexcept
{
	auto& s = State();
	CallbackScope cb(s.activeCallbacks);

	const bool enabled = s.pacingEnabled.load(std::memory_order_acquire);
	uint64_t index = 0;
	uint64_t mult = 0;
	int64_t waitNs = 0;
	bool late = false;

	if (enabled && s.layout && s.fgBase)
	{
		EnterWorkerContext(s, ctx);
		auto* caller = static_cast<uint8_t*>(XEFG_RETURN_ADDRESS());
		if (caller == s.fgBase + s.layout->pacedCallerRva)
			TryPacePresent(s, ctx, arg5, arg6, arg7, false, index, mult, waitNs, late);
		else if (caller == s.fgBase + s.layout->lastFrameCallerRva)
			TryPacePresent(s, ctx, arg5, arg6, arg7, true, index, mult, waitNs, late);
		else
			FollowPicture(s);
	}

	if (QueueHooks::IsProbeEnabled())
		QueueHooks::OnPresent(s.presentQueueAtomic.load(std::memory_order_acquire));
	if (xemfg_warp::host::Active() && s.layout && s.fgBase)
	{
		auto* caller = static_cast<uint8_t*>(XEFG_RETURN_ADDRESS());
		uint64_t place = 0u;
		uint64_t count = 0u;
		if (caller == s.fgBase + s.layout->lastFrameCallerRva)
			xemfg_warp::host::BeforePresent(xemfg_warp::From::Last, 0u);
		else if (caller != s.fgBase + s.layout->pacedCallerRva)
			xemfg_warp::host::BeforePresent(xemfg_warp::From::Opens, 0u);
		else if (ReadBurstPlace(arg5, arg6, arg7, false, place, count))
			xemfg_warp::host::BeforePresent(xemfg_warp::From::Paced, place);
	}
	const int64_t beforeQpc = NowQpc();
	// M1-C sees every Present, with our pacing or without it. XeFG's third call site is the frame that opens the burst: place 0.
	if (xefg_measure::WantsPresents(xefg_measure::Route::Host))
	{
		xefg_cadence::Present p{};
		p.tNs = static_cast<uint64_t>(NsFromQpc(beforeQpc, s.qpcFreq.QuadPart));
		p.mult = s.fgFactorAtomic.load(std::memory_order_relaxed);
		p.metered = s.nvMeteredAtomic.load(std::memory_order_relaxed) && s.nvFlipOk.load(std::memory_order_acquire);
		if (s.layout && s.fgBase && p.mult > 2u)
		{
			auto* caller = static_cast<uint8_t*>(XEFG_RETURN_ADDRESS());
			const bool isLast = caller == s.fgBase + s.layout->lastFrameCallerRva;
			uint64_t place = 0u;
			uint64_t count = 0u;
			if (!isLast && caller != s.fgBase + s.layout->pacedCallerRva)
				p.index = 0;
			else if (ReadBurstPlace(arg5, arg6, arg7, isLast, place, count))
				p.index = static_cast<int32_t>(place);
		}
		xefg_measure::OnPresent(xefg_measure::Route::Host, p);
	}
	const int64_t res = s.nativePresent(ctx, a2, a3, a4, arg5, arg6, arg7);
	if (enabled && s.fgBase && static_cast<uint8_t*>(XEFG_RETURN_ADDRESS()) == s.fgBase + s.layout->lastFrameCallerRva)
		s.lastShownQpc.store(NowQpc(), std::memory_order_release);

	s.totalPresents.fetch_add(1u, std::memory_order_relaxed);
	MaybeCheckHostFgStuck(s, beforeQpc);

	if (enabled)
	{
		s.outputCalls.fetch_add(1u, std::memory_order_relaxed);
		const int64_t nowNs = NsFromQpc(beforeQpc, s.qpcFreq.QuadPart);
		RecordOutputTimestamp(s, nowNs, index, mult, waitNs, late, s.nvMeteredAtomic.load(std::memory_order_relaxed));
		MaybeLogPeriodicStats(s, beforeQpc);
	}
	return res;
}

bool SchedForwarder(void* ctx, void* burst, uint8_t gate, void* timing, uint32_t index) noexcept
{
	auto& s = State();
	CallbackScope cb(s.activeCallbacks);
	EnterWorkerContext(s, ctx);
	return s.nativeSched != nullptr && s.nativeSched(ctx, burst, gate, timing, index);
}

void* TimestampDetour(void* a1, int64_t* out, void* lookup, void* timing, uint32_t index, uint32_t countPlus1) noexcept
{
	auto& s = State();
	CallbackScope cb(s.activeCallbacks);

	void* const result = s.nativeTimestamp(a1, out, lookup, timing, index, countPlus1);
	if (!s.pacingEnabled.load(std::memory_order_acquire) || !out || !timing || !s.layout)
		return result;

	int64_t median = 0;
	std::memcpy(&median, static_cast<const uint8_t*>(timing) + 8, sizeof(median));

	float ringMeasuredMs = 0.0f;
	if (t_ring)
		std::memcpy(&ringMeasuredMs, t_ring + s.layout->ringMeasuredOffset, sizeof(ringMeasuredMs));

	t_scheduler.SetShare(s.stepShare.load(std::memory_order_relaxed));
	*out = t_scheduler.ComputeTimestampDeadline(*out, median, ringMeasuredMs, index, countPlus1);
	return result;
}

bool VerifyNativePrologues(uint8_t* base, size_t imageSize, const HostPresentWaitLayout& layout) noexcept
{
	const std::array<uint32_t, 4> rvas = {
		layout.nativePresentRva,
		layout.schedFnRva,
		layout.timestampFnRva,
		layout.ringSnapshotFnRva,
	};

	for (size_t i = 0; i < rvas.size(); ++i)
	{
		if (rvas[i] >= imageSize || imageSize - rvas[i] < 16u)
			return false;
		uint8_t* addr = base + rvas[i];
		MEMORY_BASIC_INFORMATION mbi{};
		if (!VirtualQuery(addr, &mbi, sizeof(mbi)) ||
			mbi.AllocationBase != base ||
			mbi.State != MEM_COMMIT ||
			(mbi.Protect & (PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE)) == 0u)
			return false;
		if (std::memcmp(addr, layout.nativePrologues[i].data(), 16u) != 0)
			return false;
	}
	return true;
}

UserSettings ReadCurrentUserSettings() noexcept
{
	UserSettings us{};
	const int32_t pm = Plugin::options.hostPacingMode.load(std::memory_order_relaxed);
	us.mode = (pm == 1) ? PacingUserMode::Xefg : PacingUserMode::Auto;

	const int32_t fm = Plugin::options.nvFlipMeteringMode.load(std::memory_order_relaxed);
	if (fm == 1)
		us.flipMetering = FlipMeteringUserMode::On;
	else if (fm == 2)
		us.flipMetering = FlipMeteringUserMode::Off;
	else
		us.flipMetering = FlipMeteringUserMode::Auto;

	return us;
}

void UpdatePolicyLocked(RuntimeState& s) noexcept
{
	DriverCaps caps{};
	caps.nvFlipMetering = (s.nvSetFlipConfig != nullptr);

	const UserSettings us = ReadCurrentUserSettings();
	const PacingMode mode = SelectPacingMode(
		PacingRoute::XeFgHostDx12,
		s.vendorId,
		GpuArch::Unknown,
		s.fgFactor,
		s.vsync,
		caps,
		us);

	s.activeMode = mode;
	const bool enableWait = s.thunksInstalled && !s.poisoned && s.fgEnabled && UsesHostPresentWait(mode);
	const bool useNvMeter = enableWait && ShouldUseNvFlipMetering(mode, s.vendorId, s.vsync, caps, us);

	s.nvMetered = useNvMeter;
	s.fgEnabledAtomic.store(s.fgEnabled, std::memory_order_relaxed);
	s.fgFactorAtomic.store(s.fgFactor, std::memory_order_relaxed);
	s.pacingEnabled.store(enableWait, std::memory_order_release);
	s.nvMeteredAtomic.store(useNvMeter, std::memory_order_release);

	if (!useNvMeter && s.nvFlipConfigActive)
		ApplyNvFlipConfig(s, 0u, 0);

	if (s.poisoned)
		s.state = "poisoned";
	else if (!s.thunksInstalled)
		s.state = (s.layout == nullptr) ? "unsupported_build" : "inactive";
	else if (enableWait)
		s.state = useNvMeter ? "active_nv_metered" : "active";
	else if (s.fgFactor <= 2u)
		s.state = "xefg_native_2x";
	else
		s.state = PacingModeName(mode);
}

void OpenDiagnosticCsvIfRequested(RuntimeState& s) noexcept
{
	wchar_t envBuf[16]{};
	if (GetEnvironmentVariableW(L"XEFG_HOST_PACING_CSV", envBuf, 16) == 0)
		return;
	if (!(envBuf[0] == L'1' || _wcsicmp(envBuf, L"on") == 0 || _wcsicmp(envBuf, L"true") == 0))
		return;

	std::lock_guard lock(s.csvLock);
	if (s.csvFile.is_open())
		return;
	s.csvFile.open("dlssg-to-xefg_host_pacing.csv", std::ios::out | std::ios::trunc);
	if (s.csvFile.is_open())
	{
		s.csvFile << "timestamp_ns,index,multiplier,wait_us,output_interval_ms,late,metered\n";
		s.csvEnabled = true;
	}
}
} // namespace

bool Attach(
	HMODULE fgModule,
	ID3D12CommandQueue* presentQueue,
	uint32_t vendorId,
	uint32_t fgFactor,
	bool vsync) noexcept
{
	auto& s = State();
	std::lock_guard lock(s.mutex);

	s.presentQueue = presentQueue;
	s.presentQueueAtomic.store(presentQueue, std::memory_order_release);
	{
		// Another swap chain: the queue may be another one at the same address
		const std::lock_guard pictureLock(s.pictureMutex);
		s.pictureFence.Reset();
		s.pictureQueue = nullptr;
		s.holdBack = {};
		s.stepShare.store(1.0, std::memory_order_relaxed);
	}
	s.vendorId = vendorId;
	s.fgFactor = std::max(2u, fgFactor);
	s.vsync = vsync;

	if (s.poisoned)
	{
		UpdatePolicyLocked(s);
		return false;
	}

	if (!s.nvSetFlipConfig && vendorId == kVendorNvidia)
		s.nvSetFlipConfig = ResolveRealNvApiSetFlipConfig();

	if (s.thunksInstalled && s.fgModule == fgModule)
	{
		s.resetEpoch.fetch_add(1u, std::memory_order_release);
		UpdatePolicyLocked(s);
		return true;
	}

	if (!fgModule)
	{
		UpdatePolicyLocked(s);
		return false;
	}

	auto* base = reinterpret_cast<uint8_t*>(fgModule);
	IMAGE_DOS_HEADER dos{};
	SIZE_T read = 0;
	if (!ReadProcessMemory(GetCurrentProcess(), base, &dos, sizeof(dos), &read) ||
		read != sizeof(dos) || dos.e_magic != IMAGE_DOS_SIGNATURE || dos.e_lfanew <= 0 || dos.e_lfanew > 4096)
	{
		s.state = "pe_invalid";
		return false;
	}

	IMAGE_NT_HEADERS64 nt{};
	if (!ReadProcessMemory(GetCurrentProcess(), base + dos.e_lfanew, &nt, sizeof(nt), &read) ||
		read != sizeof(nt) || nt.Signature != IMAGE_NT_SIGNATURE ||
		nt.FileHeader.Machine != IMAGE_FILE_MACHINE_AMD64 ||
		nt.OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC)
	{
		s.state = "pe_invalid";
		return false;
	}

	const HostPresentWaitLayout* layout =
		FindHostPresentWaitLayout(nt.FileHeader.TimeDateStamp, nt.OptionalHeader.SizeOfImage);
	s.layout = layout;
	if (!layout)
	{
		s.state = "unsupported_build";
		Log::Info("host_pacing \"state\":\"unsupported_build\",\"timestamp\":\"0x{:08X}\",\"size\":\"0x{:X}\"",
			nt.FileHeader.TimeDateStamp, nt.OptionalHeader.SizeOfImage);
		UpdatePolicyLocked(s);
		return false;
	}

	const size_t imageSize = nt.OptionalHeader.SizeOfImage;
	if (!VerifyNativePrologues(base, imageSize, *layout))
	{
		s.state = "prologue_mismatch";
		Log::Warn("host_pacing \"state\":\"prologue_mismatch\" (native targets did not match expected 16-byte prologues)");
		return false;
	}

	if (!QueryPerformanceFrequency(&s.qpcFreq) || s.qpcFreq.QuadPart <= 0)
	{
		s.state = "qpc_failed";
		return false;
	}

	s.fgModule = fgModule;
	s.fgBase = base;
	s.fgImageSize = imageSize;
	s.nativePresent = reinterpret_cast<PresentFn>(base + layout->nativePresentRva);
	s.nativeSched = reinterpret_cast<SchedFn>(base + layout->schedFnRva);
	s.nativeRingSnapshot = reinterpret_cast<RingSnapshotFn>(base + layout->ringSnapshotFnRva);
	s.nativeTimestamp = reinterpret_cast<TimestampFn>(base + layout->timestampFnRva);

	const std::array<uint32_t, 3> thunkRvas = {
		layout->presentThunkRva,
		layout->schedThunkRva,
		layout->timestampThunkRva,
	};
	const std::array<const std::array<uint8_t, 16>*, 3> expectedThunks = {
		&layout->presentThunkExpected,
		&layout->schedThunkExpected,
		&layout->timestampThunkExpected,
	};
	const std::array<uintptr_t, 3> detourTargets = {
		reinterpret_cast<uintptr_t>(&PresentDetour),
		reinterpret_cast<uintptr_t>(&SchedForwarder),
		reinterpret_cast<uintptr_t>(&TimestampDetour),
	};

	for (size_t i = 0; i < 3; ++i)
	{
		auto& site = s.thunkPatches[i];
		site.rva = thunkRvas[i];
		site.size = 16u;
		std::memcpy(site.original.data(), expectedThunks[i]->data(), 16u);
		const auto jmpBytes = BuildAbsoluteJump16(detourTargets[i]);
		std::memcpy(site.replacement.data(), jmpBytes.data(), 16u);
	}

	XeFgHost::Win32ImageBackend backend{ base, static_cast<uint32_t>(imageSize) };
	const XeFgHost::PatchResult status = XeFgHost::InstallPatches(std::span<XeFgHost::Patch>(s.thunkPatches), backend);
	if (status != XeFgHost::PatchResult::Success)
	{
		if (status == XeFgHost::PatchResult::Poisoned)
			s.poisoned = true;
		s.state = (status == XeFgHost::PatchResult::Poisoned) ? "poisoned" : "thunk_mismatch";
		Log::Warn("host_pacing \"state\":\"{}\"", s.state);
		return false;
	}

	s.thunksInstalled = true;
	s.resetEpoch.fetch_add(1u, std::memory_order_release);
	s.lateFrames.store(0u, std::memory_order_relaxed);
	s.outputCalls.store(0u, std::memory_order_relaxed);
	s.totalPresents.store(0u, std::memory_order_relaxed);
	s.lastLogQpc.store(0, std::memory_order_relaxed);
	s.lastStuckCheckQpc.store(0, std::memory_order_relaxed);
	{
		std::lock_guard stuckGuard(s.stuckLock);
		s.prevStuckPresents = 0u;
		s.prevStuckExecutes = XeFgHost::GetHostExecuteCount();
		s.stuckWatch = {};
	}
	{
		std::lock_guard outLock(s.outputLock);
		s.outputPos = 0;
		s.outputCount = 0;
	}

	OpenDiagnosticCsvIfRequested(s);
	UpdatePolicyLocked(s);

	Log::Info("host_pacing \"state\":\"{}\",\"mode\":\"{}\",\"fg_factor\":{},\"metered\":{}",
		s.state, PacingModeName(s.activeMode), s.fgFactor, s.nvMetered ? "true" : "false");
	return true;
}

void OnGamePicture() noexcept
{
	auto& s = State();
	if (!WantsNoHoldBack(s))
		return;
	ID3D12CommandQueue* const queue = s.presentQueueAtomic.load(std::memory_order_acquire);
	if (!queue)
		return;
	const std::lock_guard lock(s.pictureMutex);
	if (s.pictureQueue != queue || !s.pictureFence)
	{
		Microsoft::WRL::ComPtr<ID3D12Device> device;
		s.pictureFence.Reset();
		if (FAILED(queue->GetDevice(IID_PPV_ARGS(&device))) || FAILED(device->CreateFence(s.pictures, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&s.pictureFence))))
			return;
		s.pictureQueue = queue;
	}
	if (SUCCEEDED(queue->Signal(s.pictureFence.Get(), s.pictures + 1u)))
		++s.pictures;
}

void SetFgFactor(uint32_t fgFactor) noexcept
{
	auto& s = State();
	std::lock_guard lock(s.mutex);
	s.fgFactor = std::max(2u, fgFactor);
	// Do NOT reset cadence history on multiplier changes (N2 / Dynamic MFG rule).
	UpdatePolicyLocked(s);
}

void SetFgEnabled(bool enabled) noexcept
{
	auto& s = State();
	std::lock_guard lock(s.mutex);
	s.fgEnabled = enabled;
	if (!enabled)
		ApplyNvFlipConfig(s, 0u, 0);
	else
		s.resetEpoch.fetch_add(1u, std::memory_order_release);
	UpdatePolicyLocked(s);
}

void RefreshPolicy() noexcept
{
	auto& s = State();
	std::lock_guard lock(s.mutex);
	UpdatePolicyLocked(s);
}

bool Detach(bool workersStopped) noexcept
{
	auto& s = State();
	std::lock_guard lock(s.mutex);

	s.pacingEnabled.store(false, std::memory_order_release);
	s.nvMeteredAtomic.store(false, std::memory_order_release);
	ApplyNvFlipConfig(s, 0u, 0);
	s.presentQueue = nullptr;

	if (!s.thunksInstalled)
	{
		s.state = s.poisoned ? "poisoned" : "inactive";
		return !s.poisoned;
	}

	const bool safeToRestore = workersStopped && (s.activeCallbacks.load(std::memory_order_acquire) == 0u);
	if (!safeToRestore)
	{
		s.poisoned = true;
		s.state = "poisoned";
		Log::Warn("host_pacing \"state\":\"poisoned\",\"reason\":\"unsafe_detach\"");
		return false;
	}

	XeFgHost::Win32ImageBackend backend{ s.fgBase, static_cast<uint32_t>(s.fgImageSize) };
	if (!XeFgHost::RestorePatches(std::span<const XeFgHost::Patch>(s.thunkPatches), backend))
	{
		s.poisoned = true;
		s.state = "poisoned";
		Log::Warn("host_pacing \"state\":\"poisoned\",\"reason\":\"restore_failed\"");
		return false;
	}

	s.presentQueue = nullptr;
	s.presentQueueAtomic.store(nullptr, std::memory_order_release);
	s.thunksInstalled = false;
	s.fgModule = nullptr;
	s.fgBase = nullptr;
	s.fgImageSize = 0;
	s.state = "inactive";

	{
		std::lock_guard csvLock(s.csvLock);
		if (s.csvFile.is_open())
			s.csvFile.close();
		s.csvEnabled = false;
	}
	return true;
}

StatusSnapshot GetStatusSnapshot() noexcept
{
	auto& s = State();
	StatusSnapshot snap{};
	std::lock_guard lock(s.mutex);
	snap.installed = s.thunksInstalled;
	snap.active = s.pacingEnabled.load(std::memory_order_acquire);
	snap.poisoned = s.poisoned;
	snap.nvMetered = s.nvMeteredAtomic.load(std::memory_order_acquire);
	snap.mode = s.activeMode;
	snap.fgFactor = s.fgFactor;
	snap.lateFrames = s.lateFrames.load(std::memory_order_relaxed);
	snap.stepShare = s.stepShare.load(std::memory_order_relaxed);
	snap.rateMs = static_cast<double>(s.lastPeriodNs.load(std::memory_order_relaxed)) / 1e6;
	snap.state = s.state;

	std::array<int64_t, 512> copy{};
	size_t n = 0;
	if (s.outputLock.try_lock())
	{
		n = s.outputCount;
		for (size_t i = 0; i < n; ++i)
			copy[i] = s.outputTimestampsNs[i];
		s.outputLock.unlock();
	}
	const auto stats = ComputeOutputIntervalStats(copy.data(), n);
	snap.p50Ms = stats.p50Ms;
	snap.p95Ms = stats.p95Ms;
	snap.p99Ms = stats.p99Ms;
	return snap;
}

bool Paces() noexcept
{
	return State().pacingEnabled.load(std::memory_order_acquire);
}
} // namespace Pacing::HostPresentWait
