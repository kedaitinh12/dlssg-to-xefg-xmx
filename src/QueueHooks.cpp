#include "QueueHooks.h"
#include "QueueProbePolicy.h"
#include "OverlapPolicy.h"
#include "OverlapPacerPolicy.h"
#include "Plugin.h"
#include "StallWatchdog.h"
#include "WineCompat.h"
#include "Log.h"
#include "Timing/FeatureMeasure.h"
#include "MfgPort/Cuda/OverlayNative.h"
#include "vulkan/VulkanPolicy.h"

#include <Windows.h>
#include <dxgi1_4.h>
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
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace QueueHooks
{
namespace
{
	constexpr size_t kQueueExecuteSlot = 10;
	constexpr size_t kQueueSignalSlot = 14;
	constexpr size_t kQueueWaitSlot = 15;
	constexpr size_t kFenceSetEventSlot = 9;
	constexpr size_t kFenceSignalSlot = 10;

	using QueueSignalFn = HRESULT (STDMETHODCALLTYPE*)(ID3D12CommandQueue*, ID3D12Fence*, UINT64);
	using QueueWaitFn = HRESULT (STDMETHODCALLTYPE*)(ID3D12CommandQueue*, ID3D12Fence*, UINT64);
	using FenceSetEventFn = HRESULT (STDMETHODCALLTYPE*)(ID3D12Fence*, UINT64, HANDLE);
	using FenceSignalFn = HRESULT (STDMETHODCALLTYPE*)(ID3D12Fence*, UINT64);

	void PinModuleOnce() noexcept
	{
		static std::atomic<bool> pinned{ false };
		if (pinned.exchange(true, std::memory_order_acq_rel))
			return;
		HMODULE mod = nullptr;
		GetModuleHandleExW(
			GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
			reinterpret_cast<LPCWSTR>(&PinModuleOnce), &mod);
	}

	template <typename Fn>
	struct VtableHookEntry
	{
		void** vtable = nullptr;
		Fn original = nullptr;
		bool patched = false;
	};

	template <typename Fn, size_t Slot, size_t Capacity = 16>
	class VtableSlotHook
	{
	public:
		bool Patch(void* obj, Fn detour) noexcept
		{
			if (!obj || !detour)
				return false;
			void** vt = *reinterpret_cast<void***>(obj);
			if (!vt || !vt[Slot])
				return false;

			std::lock_guard lock(m_mutex);
			const size_t n = m_count.load(std::memory_order_relaxed);
			for (size_t i = 0; i < n; ++i)
			{
				if (m_entries[i].vtable == vt)
				{
					if (m_entries[i].patched)
						return true;
					if (!WriteSlot(&vt[Slot], reinterpret_cast<void*>(detour)))
						return false;
					m_entries[i].patched = true;
					return true;
				}
			}
			if (n >= Capacity)
				return false;

			void* orig = vt[Slot];
			if (orig == reinterpret_cast<void*>(detour))
				return true;

			PinModuleOnce();
			m_entries[n] = { vt, reinterpret_cast<Fn>(orig), true };
			m_count.store(n + 1, std::memory_order_release);

			if (!WriteSlot(&vt[Slot], reinterpret_cast<void*>(detour)))
			{
				m_entries[n].patched = false;
				m_count.store(n, std::memory_order_release);
				return false;
			}
			return true;
		}

		void UnpatchAll(Fn detour) noexcept
		{
			std::lock_guard lock(m_mutex);
			const size_t n = m_count.load(std::memory_order_relaxed);
			for (size_t i = 0; i < n; ++i)
			{
				if (!m_entries[i].patched || !m_entries[i].vtable || !m_entries[i].original)
					continue;
				void** slotPtr = &m_entries[i].vtable[Slot];
				if (*slotPtr == reinterpret_cast<void*>(detour))
					WriteSlot(slotPtr, reinterpret_cast<void*>(m_entries[i].original));
				m_entries[i].patched = false;
			}
		}

		Fn Resolve(void* obj) const noexcept
		{
			void** vt = obj ? *reinterpret_cast<void***>(obj) : nullptr;
			const size_t n = m_count.load(std::memory_order_acquire);
			const auto res = VulkanPolicy::ResolveQueueHookOriginal(m_entries.data(), n, vt);
			return res.fn;
		}

	private:
		static bool WriteSlot(void** slotPtr, void* value) noexcept
		{
			DWORD oldProtect = 0;
			if (!VirtualProtect(slotPtr, sizeof(void*), PAGE_EXECUTE_READWRITE, &oldProtect))
				return false;
			InterlockedExchangePointer(slotPtr, value);
			DWORD ignored = 0;
			VirtualProtect(slotPtr, sizeof(void*), oldProtect, &ignored);
			return true;
		}

		std::mutex m_mutex;
		std::array<VtableHookEntry<Fn>, Capacity> m_entries{};
		std::atomic<size_t> m_count{ 0 };
	};

	struct EvalCmdEntry
	{
		ID3D12CommandList* cmdList = nullptr;
		ID3D12CommandList* unwrappedCmdList = nullptr;
		uint32_t frameIndex = 0;
		uint32_t frameCount = 0;
		bool inputsCaptured = false;
		bool pending = false;
	};

	struct KnownQueueEntry
	{
		uint64_t ptr = 0;
		QueueProbePolicy::QueueType type = QueueProbePolicy::QueueType::Unknown;
		int32_t priority = 0;
		uint32_t nodeMask = 0;
		bool described = false;
	};

	struct OverlapRuntime
	{
		std::mutex mutex;
		std::atomic<bool> mirrorActive{ false };
		std::atomic<bool> armed{ false };
		bool armedHost = true;
		bool firstWaitRewrittenLogged = false;
		// Highest value of a game Wait that was redirected to F: shutdown releases F up to here so no
		// queued Wait(F, v) can outlive the mirror
		uint64_t maxRewrittenWait = 0u;
		// Set by a device-removed or stall disarm: a clean shutdown then keeps the crash latch armed
		bool hazardDisarm = false;

		uint64_t gameQ = 0u;
		uint64_t fgQ = 0u;
		uint64_t fenceAPtr = 0u;
		uint64_t fenceBPtr = 0u;

		ComPtr<ID3D12Device> nativeDevice;
		ComPtr<ID3D12Fence> fenceB;
		ComPtr<ID3D12Fence> fenceF;
		HANDLE fenceEvent = nullptr;
		HANDLE stopEvent = nullptr;
		std::thread mirrorThread;

		xefg_crash_latch::CrashLatchSession latch{};
		std::atomic<const char*> latchHint{ nullptr };
		OverlapPolicy::StateMachine sm{};

		// Early releases whose crash latch is on disk: O1b goes by them
		std::atomic<uint64_t> earlyReleases{ 0u };
		// Why it isn't armed, always a string literal. For the menu and the log.
		std::atomic<const char*> offReason{ nullptr };
	};

	// O1b, OverlapPacerPolicy.h
	struct PacerRuntime
	{
		std::mutex mutex;
		OverlapPacerPolicy::Pacer pacer;
		ComPtr<ID3D12Fence> fence; // P, on the game queue's device. Kept until the overlap ends
		bool fenceFailed = false;
		uint64_t seenReleases = 0u;
		uint32_t stateLogs = 0u;

		// Copies of what is under the mutex, for a submit that has nothing to do with it
		std::atomic<bool> on{ false };
		std::atomic<bool> watching{ false };
		std::atomic<uint64_t> gameQ{ 0u };

		void Publish() noexcept
		{
			on.store(pacer.On(), std::memory_order_release);
			watching.store(pacer.Watching(), std::memory_order_release);
		}
	};

	struct RuntimeState
	{
		VtableSlotHook<ExecuteCommandListsFn, kQueueExecuteSlot> execHook;
		VtableSlotHook<QueueSignalFn, kQueueSignalSlot> queueSignalHook;
		VtableSlotHook<QueueWaitFn, kQueueWaitSlot> queueWaitHook;
		VtableSlotHook<FenceSetEventFn, kFenceSetEventSlot> fenceSetEventHook;
		VtableSlotHook<FenceSignalFn, kFenceSignalSlot> fenceSignalHook;

		std::atomic<ExecuteBridgeHandlerFn> bridgeHandler{ nullptr };
		std::atomic<bool> bridgeActive{ false };
		std::atomic<ExecuteObserverFn> executeObserver{ nullptr };

		std::atomic<bool> probeInstalled{ false };
		std::atomic<bool> probeRecording{ false };
		std::atomic<bool> probeDone{ false };
		std::atomic<bool> probeVerbose{ false };
		std::atomic<HostProbeSummaryCallbackFn> hostSummaryCallback{ nullptr };
		std::atomic<bool> isHostMode{ false };
		std::atomic<bool> hasPresent{ false };
		std::atomic<bool> optiScalerCaptureListSeen{ false };
		std::atomic<bool> optiScalerYieldLogged{ false };
		// The window closed at 2x, where there is nothing to overlap. The hooks stay, and more frames start another one (OnEvalStart)
		std::atomic<bool> relearnAt3x{ false };
		std::atomic<uint64_t> knownGameQueue{ 0 };

		std::mutex probeMutex;
		ComPtr<ID3D12Device> probeNativeDevice;
		QueueProbePolicy::WindowState window;
		int64_t qpcFreq = 0;
		int64_t windowStartQpc = 0;
		std::vector<QueueProbePolicy::ProbeEvent> events;
		std::array<EvalCmdEntry, 64> evalCmds{};
		size_t evalCmdCursor = 0;
		std::array<KnownQueueEntry, 64> seenQueues{};
		size_t seenQueueCount = 0;
		std::array<ID3D12Fence*, 64> seenFences{};
		size_t seenFenceCount = 0;

		OverlapRuntime overlap;
		PacerRuntime pacer;
	};

	// Kept alive for process lifetime so DLL unload never destroys mutexes/tables while a vtable detour may still run.
	RuntimeState& State() noexcept
	{
		static RuntimeState* s = new RuntimeState();
		return *s;
	}

	thread_local bool tInsideHook = false;

	struct ScopedInside
	{
		bool prev = false;
		ScopedInside() noexcept : prev(tInsideHook) { tInsideHook = true; }
		~ScopedInside() { tInsideHook = prev; }
	};

	// ---- O1a crash latch helpers (reusing xefg_crash_latch::*, same pattern as DP4A Performance) ----

	std::filesystem::path OverlapCrashLatchPath() noexcept
	{
		try
		{
			wchar_t localAppData[MAX_PATH]{};
			const DWORD len = GetEnvironmentVariableW(L"LOCALAPPDATA", localAppData, MAX_PATH);
			if (len == 0 || len >= MAX_PATH)
				return {};
			std::filesystem::path dir = std::filesystem::path(localAppData) / L"dlssg-to-xefg";
			std::error_code ec;
			std::filesystem::create_directories(dir, ec);
			return dir / L"overlap_crash_latch.txt";
		}
		catch (...)
		{
			return {};
		}
	}

	xefg_crash_latch::CrashLatchKey BuildOverlapLatchKey(ID3D12Device* nativeDev) noexcept
	{
		xefg_crash_latch::CrashLatchKey key{};
		key.build = std::string(__DATE__) + " " + std::string(__TIME__);
		if (!nativeDev)
			return key;
		try
		{
			const LUID luid = nativeDev->GetAdapterLuid();
			ComPtr<IDXGIFactory4> factory;
			if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) && factory)
			{
				ComPtr<IDXGIAdapter1> adapter;
				if (SUCCEEDED(factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter))) && adapter)
				{
					DXGI_ADAPTER_DESC1 desc{};
					if (SUCCEEDED(adapter->GetDesc1(&desc)))
						key.deviceId = desc.DeviceId;
					LARGE_INTEGER umd{};
					if (SUCCEEDED(adapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &umd)))
						key.driverVersion = xefg_crash_latch::FormatDriverVersion(static_cast<uint64_t>(umd.QuadPart));
				}
			}
		}
		catch (...)
		{
		}
		if (key.driverVersion.empty())
			key.driverVersion = "unknown";
		return key;
	}

	void ReadOverlapLatch(xefg_crash_latch::CrashLatchSession& session, const xefg_crash_latch::CrashLatchKey& curKey) noexcept
	{
		try
		{
			wchar_t forceBuf[32]{};
			const DWORD forceLen = GetEnvironmentVariableW(
				L"XEFG_OVERLAP_FORCE", forceBuf, static_cast<DWORD>(std::size(forceBuf)));
			const bool forceOverride = (forceLen > 0 && forceLen < std::size(forceBuf)) &&
				xefg_crash_latch::IsForceOverrideEnvValue(std::wstring_view(forceBuf, forceLen));

			xefg_crash_latch::CrashLatchRecord stored{};
			const auto path = OverlapCrashLatchPath();
			if (!path.empty())
			{
				std::ifstream in(path);
				if (in.is_open())
				{
					std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
					stored = xefg_crash_latch::ParseCrashLatchRecord(content);
				}
			}
			session.Begin(stored, curKey, forceOverride);
		}
		catch (...)
		{
			session = {};
		}
	}

	void WriteOverlapCrashLatch(const xefg_crash_latch::CrashLatchRecord& record) noexcept
	{
		if (!record.key.Valid())
			return;
		try
		{
			const auto path = OverlapCrashLatchPath();
			if (path.empty())
				return;
			std::ofstream out(path, std::ios::trunc);
			if (out.is_open())
			{
				const std::string body = xefg_crash_latch::FormatCrashLatchRecord(record);
				out.write(body.data(), static_cast<std::streamsize>(body.size()));
				out.flush();
			}
		}
		catch (...)
		{
		}
	}

	void DeleteOverlapCrashLatch() noexcept
	{
		try
		{
			const auto path = OverlapCrashLatchPath();
			if (!path.empty())
				DeleteFileW(path.c_str());
		}
		catch (...)
		{
		}
	}

	int64_t NowQpc() noexcept
	{
		LARGE_INTEGER li{};
		QueryPerformanceCounter(&li);
		return li.QuadPart;
	}

	uint64_t ElapsedUsLocked(const RuntimeState& s) noexcept
	{
		if (s.qpcFreq <= 0 || s.windowStartQpc <= 0)
			return 0;
		const int64_t now = NowQpc();
		if (now <= s.windowStartQpc)
			return 0;
		const int64_t delta = now - s.windowStartQpc;
		return static_cast<uint64_t>((delta * 1000000LL) / s.qpcFreq);
	}

	void STDMETHODCALLTYPE HookExecuteCommandLists(
		ID3D12CommandQueue* self, UINT numCommandLists, ID3D12CommandList* const* ppCommandLists);
	HRESULT STDMETHODCALLTYPE HookQueueSignal(
		ID3D12CommandQueue* self, ID3D12Fence* pFence, UINT64 value);
	HRESULT STDMETHODCALLTYPE HookQueueWait(
		ID3D12CommandQueue* self, ID3D12Fence* pFence, UINT64 value);
	HRESULT STDMETHODCALLTYPE HookFenceSetEventOnCompletion(
		ID3D12Fence* self, UINT64 value, HANDLE hEvent);
	HRESULT STDMETHODCALLTYPE HookFenceSignal(
		ID3D12Fence* self, UINT64 value);

	void CallOrigFenceSignal(ID3D12Fence* fence, UINT64 value) noexcept
	{
		if (!fence)
			return;
		auto& s = State();
		ScopedInside insideGuard;
		if (const auto orig = s.fenceSignalHook.Resolve(fence))
			orig(fence, value);
		else
			fence->Signal(value);
	}

	HRESULT CallOrigQueueSignal(ID3D12CommandQueue* queue, ID3D12Fence* fence, UINT64 value) noexcept
	{
		if (!queue || !fence)
			return E_INVALIDARG;
		auto& s = State();
		ScopedInside insideGuard;
		if (const auto orig = s.queueSignalHook.Resolve(queue))
			return orig(queue, fence, value);
		return queue->Signal(fence, value);
	}

	// ---- O1b: even frames with the overlap (OverlapPacerPolicy.h has the rule) ----

	std::wstring CallerModulePath(void* address) noexcept
	{
		HMODULE module = nullptr;
		if (!address || !GetModuleHandleExW(
			GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
			reinterpret_cast<LPCWSTR>(address), &module) || !module)
			return {};
		try
		{
			wchar_t path[1024]{};
			const DWORD n = GetModuleFileNameW(module, path, static_cast<DWORD>(std::size(path)));
			return std::wstring(path, std::min<size_t>(n, std::size(path) - 1u));
		}
		catch (...)
		{
			return {};
		}
	}

	// Asked once per call site: GetModuleHandleEx takes the loader's lock, which isn't for every frame
	bool IsInternalCaller(void* address) noexcept
	{
		constexpr uint64_t kInternal = 1ull << 63;
		static std::array<std::atomic<uint64_t>, 64> sSites{};
		static std::atomic<uint32_t> sNext{ 0u };
		const uint64_t site = reinterpret_cast<uintptr_t>(address);
		for (const auto& entry : sSites)
		{
			const uint64_t v = entry.load(std::memory_order_acquire);
			if (v == 0u)
				break;
			if ((v & ~kInternal) == site)
				return (v & kInternal) != 0u;
		}

		HMODULE module = nullptr;
		HMODULE self = nullptr;
		constexpr DWORD flags = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
		GetModuleHandleExW(flags, reinterpret_cast<LPCWSTR>(address), &module);
		GetModuleHandleExW(flags, reinterpret_cast<LPCWSTR>(&PinModuleOnce), &self);
		const bool internal = module && (module == self || OverlapPacerPolicy::IsInternalModule(CallerModulePath(address)));
		const uint32_t at = sNext.load(std::memory_order_relaxed) < sSites.size() ? sNext.fetch_add(1u, std::memory_order_relaxed) : ~0u;
		if (at < sSites.size())
			sSites[at].store(site | (internal ? kInternal : 0u), std::memory_order_release);
		return internal;
	}

	void CopyCallerModuleName(void* address, std::array<char, 24>& out) noexcept
	{
		const std::wstring path = CallerModulePath(address);
		const size_t slash = path.find_last_of(L"\\/");
		size_t n = 0u;
		for (size_t i = slash == std::wstring::npos ? 0u : slash + 1u; i < path.size() && n + 1u < out.size(); ++i)
		{
			const wchar_t c = path[i];
			out[n++] = (c >= L' ' && c < 127 && c != L'"' && c != L'\\') ? static_cast<char>(c) : '_';
		}
		out[n] = '\0';
	}

	void LogPacerState(const std::string& line) noexcept
	{
		// M1 turns the overlap on and off some thirty times
		constexpr uint32_t kMaxStateLogs = 16u;
		auto& pc = State().pacer;
		{
			std::lock_guard lock(pc.mutex);
			if (pc.stateLogs >= kMaxStateLogs)
				return;
			++pc.stateLogs;
		}
		Log::Info("{}", line);
	}

	// Right after the game's redirected Wait, with no lock held. Signals and never waits.
	void PacerMark(ID3D12CommandQueue* gameQueue) noexcept
	{
		auto& s = State();
		auto& pc = s.pacer;
		const bool enabled = IsOverlapPacingEnabled();
		if (!enabled && !pc.on.load(std::memory_order_acquire))
			return;

		const uint64_t releases = s.overlap.earlyReleases.load(std::memory_order_acquire);
		bool wantsFence = false;
		{
			std::lock_guard lock(pc.mutex);
			wantsFence = !pc.fence && !pc.fenceFailed && pc.pacer.WantsFence(enabled, releases != pc.seenReleases);
		}
		ComPtr<ID3D12Fence> made;
		if (wantsFence)
		{
			ComPtr<ID3D12Device> device;
			{
				std::lock_guard lock(s.overlap.mutex);
				device = s.overlap.nativeDevice;
			}
			if (device && FAILED(device->CreateFence(0u, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&made))))
				made.Reset();
		}

		ComPtr<ID3D12Fence> fence;
		OverlapPacerPolicy::MarkResult mark{};
		{
			std::lock_guard lock(pc.mutex);
			if (wantsFence && !pc.fence)
			{
				pc.fence = made;
				pc.fenceFailed = !made;
			}
			OverlapPacerPolicy::MarkInput in{};
			in.tid = GetCurrentThreadId();
			in.enabled = enabled && pc.fence;
			in.releasedEarly = releases != pc.seenReleases;
			in.holdOff = xefg_measure::IsOverlapSuspended() || xefg_measure::IsOverlapPacingSuspended();
			pc.seenReleases = releases;
			mark = pc.pacer.OnMark(in);
			pc.gameQ.store(reinterpret_cast<uintptr_t>(gameQueue), std::memory_order_relaxed);
			pc.Publish();
			fence = pc.fence;
		}
		if (mark.signal && FAILED(CallOrigQueueSignal(gameQueue, fence.Get(), mark.value)))
		{
			{
				std::lock_guard lock(pc.mutex);
				pc.pacer.Stop();
				pc.Publish();
			}
			mark.turnedOn = false;
			mark.turnedOff = "signal_failed";
		}
		if (mark.turnedOn)
			LogPacerState(OverlapPacerPolicy::FormatOnJson(reinterpret_cast<uintptr_t>(gameQueue)));
		else if (mark.turnedOff)
			LogPacerState(OverlapPacerPolicy::FormatStateJson("off", mark.turnedOff));
	}

	struct ThreadEvent
	{
		HANDLE handle = CreateEventW(nullptr, FALSE, FALSE, nullptr);
		~ThreadEvent()
		{
			if (handle)
				CloseHandle(handle);
		}
	};

	// False when it gave up after kWaitTimeoutMs. No lock may be held.
	bool WaitForPacerFence(ID3D12Fence* fence, uint64_t value, double& waitedMs) noexcept
	{
		thread_local ThreadEvent event;
		static const double sTicksPerMs = []() noexcept {
			LARGE_INTEGER freq{};
			return QueryPerformanceFrequency(&freq) && freq.QuadPart > 0 ? static_cast<double>(freq.QuadPart) / 1000.0 : 1.0;
		}();
		const int64_t begin = NowQpc();
		const auto elapsedMs = [&]() noexcept { return static_cast<double>(NowQpc() - begin) / sTicksPerMs; };
		const auto setEvent = State().fenceSetEventHook.Resolve(fence);

		// UINT64_MAX once the device is removed. The event resets itself: a late completion of an earlier wait only takes the loop
		// round once more.
		bool reached = true;
		while (fence->GetCompletedValue() < value)
		{
			const double left = static_cast<double>(OverlapPacerPolicy::kWaitTimeoutMs) - elapsedMs();
			if (left <= 0.0)
			{
				reached = false;
				break;
			}
			if (!event.handle || FAILED(setEvent ? setEvent(fence, value, event.handle) : fence->SetEventOnCompletion(value, event.handle)))
				break;
			WaitForSingleObject(event.handle, static_cast<DWORD>(left) + 1u);
		}
		waitedMs = elapsedMs();
		return reached;
	}

	// Before a submit on the game's queue goes on. Waits for the game's frame before the last at most, and only on the game's own thread.
	void PacerBeforeSubmit(bool isEval, void* caller) noexcept
	{
		auto& pc = State().pacer;
		const bool internalCaller = IsInternalCaller(caller);
		ComPtr<ID3D12Fence> fence;
		OverlapPacerPolicy::SubmitResult submit{};
		OverlapPacerPolicy::Stats stats{};
		bool logStats = false;
		{
			std::lock_guard lock(pc.mutex);
			if (!pc.fence)
				return;
			submit = pc.pacer.OnSubmit(GetCurrentThreadId(), internalCaller, isEval,
				[&]() noexcept { return pc.fence->GetCompletedValue(); });
			if (submit.action == OverlapPacerPolicy::SubmitAction::Wait)
				fence = pc.fence;
			else
				logStats = pc.pacer.TakeStats(stats);
			pc.Publish();
		}
		if (submit.action == OverlapPacerPolicy::SubmitAction::Wait)
		{
			double ms = 0.0;
			const bool reached = WaitForPacerFence(fence.Get(), submit.value, ms);
			auto outcome = OverlapPacerPolicy::WaitOutcome::Counted;
			{
				std::lock_guard lock(pc.mutex);
				outcome = pc.pacer.OnWaitDone(ms, reached, submit.generation);
				logStats = pc.pacer.TakeStats(stats);
				pc.Publish();
			}
			if (outcome == OverlapPacerPolicy::WaitOutcome::Paused)
				LogPacerState(OverlapPacerPolicy::FormatStateJson("paused", "timeouts"));
		}
		if (logStats)
			Log::Info("{}", OverlapPacerPolicy::FormatStatsJson(stats));
	}

	void PacerStop() noexcept
	{
		auto& pc = State().pacer;
		std::lock_guard lock(pc.mutex);
		pc.pacer.Stop();
		pc.Publish();
	}

	uint32_t OverlapReleaseLater() noexcept
	{
		static const uint32_t sLater = []() noexcept -> uint32_t {
			wchar_t buf[8]{};
			const DWORD len = GetEnvironmentVariableW(L"XEFG_OVERLAP_RELEASE", buf, static_cast<DWORD>(std::size(buf)));
			return len == 1u && buf[0] >= L'1' && buf[0] <= L'3' ? static_cast<uint32_t>(buf[0] - L'0') : 0u;
		}();
		return sLater;
	}

	void OnOverlapStallNotify() noexcept
	{
		NotifyOverlapDisarm("stall");
	}

	// Dedicated lifetime B->F CPU mirror thread: uses SetEventOnCompletion with 500 ms TDR poll timeout.
	void OverlapMirrorThreadMain(
		ComPtr<ID3D12Device> nativeDev,
		ComPtr<ID3D12Fence> fenceB,
		ComPtr<ID3D12Fence> fenceF,
		HANDLE fenceEvent,
		HANDLE stopEvent) noexcept
	{
		auto& ov = State().overlap;
		HANDLE waits[2] = { stopEvent, fenceEvent };
		UINT64 registeredTarget = 0u;
		while (WaitForSingleObject(stopEvent, 0) == WAIT_TIMEOUT)
		{
			const UINT64 bDone = fenceB->GetCompletedValue();
			if (bDone == UINT64_MAX)
			{
				NotifyOverlapDisarm("device_removed");
				break;
			}

			OverlapPolicy::MirrorResult mr{};
			{
				std::lock_guard lock(ov.mutex);
				mr = ov.sm.OnMirrorCpuComplete(bDone);
			}
			if (mr.shouldSignalF)
				CallOrigFenceSignal(fenceF.Get(), mr.signalValue);

			const UINT64 nextTarget = bDone + 1u;
			// A registration stays pending until B reaches it: re-register only when the target moves, so a
			// long pause (no FG) does not pile up one registration per 500 ms timeout
			if (nextTarget != registeredTarget)
			{
				registeredTarget = nextTarget;
				ScopedInside insideGuard;
				HRESULT hr = E_FAIL;
				if (const auto origSet = State().fenceSetEventHook.Resolve(fenceB.Get()))
					hr = origSet(fenceB.Get(), nextTarget, fenceEvent);
				else
					hr = fenceB->SetEventOnCompletion(nextTarget, fenceEvent);
				if (FAILED(hr))
				{
					NotifyOverlapDisarm("device_removed");
					break;
				}
			}

			const DWORD w = WaitForMultipleObjects(2u, waits, FALSE, OverlapPolicy::kMirrorWaitTimeoutMs);
			if (w == WAIT_OBJECT_0)
				break;
			if (w == WAIT_TIMEOUT)
			{
				if (nativeDev && FAILED(nativeDev->GetDeviceRemovedReason()))
				{
					NotifyOverlapDisarm("device_removed");
					break;
				}
			}
		}
	}

	bool TryArmOverlapFromWindow(
		const QueueProbePolicy::Summary& summary,
		const std::vector<QueueProbePolicy::ProbeEvent>& captured,
		bool isHost) noexcept
	{
		auto& s = State();
		auto& ov = s.overlap;

		if (!isHost && s.optiScalerCaptureListSeen.load(std::memory_order_acquire))
		{
			ov.offReason.store("optiscaler_overlap", std::memory_order_release);
			if (!s.optiScalerYieldLogged.exchange(true, std::memory_order_acq_rel))
				Log::Info("{}", OverlapPolicy::FormatOffJson("optiscaler_overlap", /*isHost=*/false));
			return false;
		}

		ComPtr<ID3D12Device> nativeDev;
		ID3D12Fence* rawFenceB = nullptr;
		{
			std::lock_guard lock(s.probeMutex);
			nativeDev = s.probeNativeDevice;
			if (summary.fenceB != 0u)
			{
				for (size_t i = 0; i < s.seenFenceCount; ++i)
				{
					if (reinterpret_cast<uintptr_t>(s.seenFences[i]) == summary.fenceB)
					{
						rawFenceB = s.seenFences[i];
						break;
					}
				}
			}
		}

		const auto latchKey = BuildOverlapLatchKey(nativeDev.Get());
		using xefg_crash_latch::CrashLatchDecision;
		bool latchedOff = false;
		std::string fields;
		{
			std::lock_guard lock(ov.mutex);
			if (!ov.latch.record.key.Valid() || !(ov.latch.record.key == latchKey))
				ReadOverlapLatch(ov.latch, latchKey);
			latchedOff = ov.latch.decision == CrashLatchDecision::LatchedOff;
			if (latchedOff || ov.latch.decision == CrashLatchDecision::AutoRetry)
				fields = ov.latch.Fields();
			if (latchedOff)
			{
				ov.latchHint.store(ov.latch.Hard() ? "Overlap paused (crashed again, press Retry)"
					: "Overlap paused (retrying after 2 sessions)", std::memory_order_release);
				for (const auto& event : captured)
				{
					if (event.kind == QueueProbePolicy::EventKind::Exec && event.fgIndexCount)
					{
						ov.latch.CountFallback(WriteOverlapCrashLatch);
						break;
					}
				}
			}
			else
				ov.latchHint.store(nullptr, std::memory_order_release);
		}
		const auto dec = OverlapPolicy::DecideArm(summary, captured.data(), captured.size(), latchedOff, OverlapReleaseLater());
		if (!dec.shouldArm)
		{
			ov.offReason.store(dec.reason, std::memory_order_release);
			auto off = OverlapPolicy::FormatOffJson(dec.reason, isHost);
			if (latchedOff && !off.empty())
				off.insert(off.size() - 1, fields);
			Log::Info("{}", off);
			return false;
		}
		if (!nativeDev || !rawFenceB)
		{
			ov.offReason.store("no_fences", std::memory_order_release);
			Log::Info("{}", OverlapPolicy::FormatOffJson("no_fences", isHost));
			return false;
		}

		// Create fence F on the unwrapped native device initialized to B->GetCompletedValue()
		// so any Wait(B, v) already completed or mid-pair never stalls.
		const UINT64 initVal = rawFenceB->GetCompletedValue();
		if (initVal == UINT64_MAX)
		{
			ov.offReason.store("device_removed", std::memory_order_release);
			Log::Info("{}", OverlapPolicy::FormatOffJson("device_removed", isHost));
			return false;
		}

		ComPtr<ID3D12Fence> fenceF;
		if (FAILED(nativeDev->CreateFence(initVal, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fenceF))) || !fenceF)
		{
			ov.offReason.store("no_fences", std::memory_order_release);
			Log::Info("{}", OverlapPolicy::FormatOffJson("no_fences", isHost));
			return false;
		}

		HANDLE fenceEv = CreateEventW(nullptr, FALSE, FALSE, nullptr);
		HANDLE stopEv = CreateEventW(nullptr, TRUE, FALSE, nullptr);
		if (!fenceEv || !stopEv)
		{
			if (fenceEv) CloseHandle(fenceEv);
			if (stopEv) CloseHandle(stopEv);
			ov.offReason.store("no_fences", std::memory_order_release);
			Log::Info("{}", OverlapPolicy::FormatOffJson("no_fences", isHost));
			return false;
		}

		ComPtr<ID3D12Fence> fenceBRef = rawFenceB;
		{
			std::lock_guard lock(ov.mutex);
			ov.armedHost = isHost;
			ov.gameQ = summary.gameQ;
			ov.fgQ = summary.fgQ;
			ov.fenceAPtr = summary.fenceA;
			ov.fenceBPtr = summary.fenceB;
			ov.nativeDevice = nativeDev;
			ov.fenceB = fenceBRef;
			ov.fenceF = fenceF;
			ov.fenceEvent = fenceEv;
			ov.stopEvent = stopEv;
			ov.firstWaitRewrittenLogged = false;
			ov.sm.releaseLater = OverlapReleaseLater();
			ov.sm.Arm(initVal);
			ov.offReason.store(nullptr, std::memory_order_release);
			ov.mirrorActive.store(true, std::memory_order_release);
			ov.armed.store(true, std::memory_order_release);
			ov.mirrorThread = std::thread(
				&OverlapMirrorThreadMain, nativeDev, fenceBRef, fenceF, fenceEv, stopEv);
		}

		if (!fields.empty())
			Log::Info("overlap {{\"state\":\"auto_retry\",\"host\":{}{}}}", isHost, fields);
		StallWatchdog::SetStallNotifyCallback(&OnOverlapStallNotify);
		Log::Info("{}", OverlapPolicy::FormatArmedJson(
			summary.gameQ, summary.fgQ, summary.fenceA, summary.fenceB, dec.k, isHost));
		return true;
	}

	void UninstallProbeHooks(bool keepForOverlap) noexcept
	{
		auto& s = State();
		s.probeRecording.store(false, std::memory_order_release);
		s.probeDone.store(true, std::memory_order_release);
		if (keepForOverlap)
			return;
		s.queueSignalHook.UnpatchAll(&HookQueueSignal);
		s.queueWaitHook.UnpatchAll(&HookQueueWait);
		s.fenceSetEventHook.UnpatchAll(&HookFenceSetEventOnCompletion);
		s.fenceSignalHook.UnpatchAll(&HookFenceSignal);
		// Keep ExecuteCommandLists hooked if the Intel DIRECT bridge is using it, or somebody is told of the lists.
		if (!s.bridgeActive.load(std::memory_order_acquire) && !s.executeObserver.load(std::memory_order_acquire))
			s.execHook.UnpatchAll(&HookExecuteCommandLists);
	}

	void FinishWindowAndLog(
		uint32_t linesEmitted, uint32_t frames, bool isHost, bool hasPresent,
		std::vector<QueueProbePolicy::ProbeEvent>&& captured) noexcept
	{
		auto summary = QueueProbePolicy::Classify(
			captured.data(), captured.size(), frames, isHost, hasPresent);
		summary.knownGameQ = State().knownGameQueue.load(std::memory_order_acquire);

		bool overlapArmed = false;
		bool relearn = false;
		if (IsOverlapEnabled(isHost) && !WineCompat::IsWineOrProton())
		{
			overlapArmed = TryArmOverlapFromWindow(summary, captured, isHost);
			const char* const why = State().overlap.offReason.load(std::memory_order_acquire);
			relearn = !overlapArmed && why && std::strcmp(why, "2x") == 0;
		}

		UninstallProbeHooks(/*keepForOverlap=*/overlapArmed || relearn);
		State().relearnAt3x.store(relearn, std::memory_order_release);

		if (State().probeVerbose.load(std::memory_order_acquire))
		{
			Log::Info("{}", QueueProbePolicy::FormatDoneJson(linesEmitted));
			std::string tagValidityJson;
			std::string hostReadsDoneLine;
			if (isHost)
			{
				if (const auto cb = State().hostSummaryCallback.load(std::memory_order_acquire))
					cb(tagValidityJson, hostReadsDoneLine);
			}
			Log::Info("{}", QueueProbePolicy::FormatSummaryJson(
				summary, tagValidityJson.empty() ? nullptr : tagValidityJson.c_str()));
			if (!hostReadsDoneLine.empty())
				Log::Info("{}", hostReadsDoneLine);
		}
	}

	void RememberFenceLocked(RuntimeState& s, ID3D12Fence* fence) noexcept
	{
		if (!fence)
			return;
		for (size_t i = 0; i < s.seenFenceCount; ++i)
		{
			if (s.seenFences[i] == fence)
				return;
		}
		if (s.seenFenceCount < s.seenFences.size())
			s.seenFences[s.seenFenceCount++] = fence;
	}

	QueueProbePolicy::QueueType DescribeQueueIfNewLocked(
		RuntimeState& s, ID3D12CommandQueue* queue, std::string& outDescLine, bool& outHitCap) noexcept
	{
		outDescLine.clear();
		outHitCap = false;
		if (!queue)
			return QueueProbePolicy::QueueType::Unknown;

		const uint64_t qPtr = reinterpret_cast<uintptr_t>(queue);
		for (size_t i = 0; i < s.seenQueueCount; ++i)
		{
			if (s.seenQueues[i].ptr == qPtr)
				return s.seenQueues[i].type;
		}

		const D3D12_COMMAND_QUEUE_DESC desc = queue->GetDesc();
		const auto qt = QueueProbePolicy::QueueTypeFromD3D12(static_cast<int>(desc.Type));
		const uint64_t knownGame = s.knownGameQueue.load(std::memory_order_acquire);
		const bool isGame = (knownGame != 0) ? (qPtr == knownGame) : (qt == QueueProbePolicy::QueueType::Direct);

		if (s.seenQueueCount < s.seenQueues.size())
		{
			s.seenQueues[s.seenQueueCount++] = {
				qPtr, qt, static_cast<int32_t>(desc.Priority), desc.NodeMask, true
			};
		}

		if (s.window.TryConsumeLine(outHitCap) && s.probeVerbose.load(std::memory_order_relaxed))
		{
			outDescLine = QueueProbePolicy::FormatQueueDescJson(
				ElapsedUsLocked(s), qPtr, qt, static_cast<int32_t>(desc.Priority), desc.NodeMask, isGame);
		}
		return qt;
	}

	void RecordEventAndEmit(
		ID3D12CommandQueue* queueObj, QueueProbePolicy::ProbeEvent ev, ID3D12Fence* fenceObj = nullptr) noexcept
	{
		auto& s = State();
		if (!s.probeRecording.load(std::memory_order_acquire))
			return;

		std::string descLine;
		std::string evLine;
		bool finishNow = false;
		uint32_t doneLines = 0;
		uint32_t doneFrames = 0;
		bool isHost = false;
		bool hasPresent = false;
		std::vector<QueueProbePolicy::ProbeEvent> captured;

		{
			std::lock_guard lock(s.probeMutex);
			if (!s.window.active || s.window.done)
				return;

			if (fenceObj)
				RememberFenceLocked(s, fenceObj);

			bool hitCapDesc = false;
			if (queueObj)
			{
				ev.queue = reinterpret_cast<uintptr_t>(queueObj);
				ev.queueType = DescribeQueueIfNewLocked(s, queueObj, descLine, hitCapDesc);
			}

			bool hitCapEv = false;
			if (!hitCapDesc && s.window.TryConsumeLine(hitCapEv))
			{
				ev.tUs = ElapsedUsLocked(s);
				s.events.push_back(ev);
				if (s.probeVerbose.load(std::memory_order_relaxed))
					evLine = QueueProbePolicy::FormatEventJson(ev);
			}

			if (hitCapDesc || hitCapEv)
			{
				finishNow = true;
				doneLines = s.window.linesEmitted;
				doneFrames = s.window.capturedFrames;
				isHost = s.isHostMode.load(std::memory_order_acquire);
				hasPresent = s.hasPresent.load(std::memory_order_acquire);
				captured = std::move(s.events);
				s.probeRecording.store(false, std::memory_order_release);
			}
		}

		if (!descLine.empty())
			Log::Info("{}", descLine);
		if (!evLine.empty())
			Log::Info("{}", evLine);
		if (finishNow)
			FinishWindowAndLog(doneLines, doneFrames, isHost, hasPresent, std::move(captured));
	}

	void EnsureFenceHooked(ID3D12Fence* fence) noexcept
	{
		if (!fence)
			return;
		auto& s = State();
		if (!s.probeInstalled.load(std::memory_order_acquire))
			return;
		if (s.probeDone.load(std::memory_order_acquire) && !s.overlap.mirrorActive.load(std::memory_order_acquire))
			return;
		s.fenceSetEventHook.Patch(fence, &HookFenceSetEventOnCompletion);
		s.fenceSignalHook.Patch(fence, &HookFenceSignal);
	}

	void STDMETHODCALLTYPE HookExecuteCommandLists(
		ID3D12CommandQueue* self, UINT numCommandLists, ID3D12CommandList* const* ppCommandLists)
	{
		auto& s = State();
		ExecuteCommandListsFn orig = s.execHook.Resolve(self);
		if (!orig)
			return;
		if (tInsideHook)
		{
			orig(self, numCommandLists, ppCommandLists);
			return;
		}
		ScopedInside insideGuard;
		void* const caller = XEFG_RETURN_ADDRESS();
		if (const auto observer = s.executeObserver.load(std::memory_order_acquire); observer && ppCommandLists)
			observer(self, numCommandLists, ppCommandLists);

		const bool recording = s.probeRecording.load(std::memory_order_acquire);
		const bool ovArmed = s.overlap.armed.load(std::memory_order_acquire);

		uint32_t matchedEvalIdx = 0u;
		uint32_t matchedEvalCount = 0u;
		bool matchedInputsCaptured = false;
		bool matchedAnyEval = false;

		if ((recording || ovArmed) && self)
		{
			QueueProbePolicy::ProbeEvent ev{};
			ev.kind = QueueProbePolicy::EventKind::Exec;
			ev.listCount = numCommandLists;
			if (numCommandLists > 0 && ppCommandLists)
			{
				std::lock_guard lock(s.probeMutex);
				for (UINT i = 0; i < numCommandLists; ++i)
				{
					ID3D12CommandList* cl = ppCommandLists[i];
					if (!cl)
						continue;
					for (auto& entry : s.evalCmds)
					{
						if (!entry.pending || !entry.cmdList)
							continue;
						if (cl == entry.cmdList || (entry.unwrappedCmdList && cl == entry.unwrappedCmdList))
						{
							if (ev.fgIndexCount < ev.fgIndices.size())
								ev.fgIndices[ev.fgIndexCount++] = entry.frameIndex;
							matchedAnyEval = true;
							matchedEvalIdx = entry.frameIndex;
							matchedEvalCount = entry.frameCount;
							matchedInputsCaptured = entry.inputsCaptured;
							entry.pending = false;
							break;
						}
					}
				}
			}
			if (recording)
			{
				if (s.probeVerbose.load(std::memory_order_acquire)) // Not for the overlap's own learning: this takes the loader's lock
				{
					ev.tid = GetCurrentThreadId();
					CopyCallerModuleName(caller, ev.module);
				}
				RecordEventAndEmit(self, ev);
			}
		}

		// O1b: the game's first submit after its frame's mark waits until the GPU is done with the frame before the last
		if (ovArmed && self && s.pacer.watching.load(std::memory_order_acquire) &&
			s.pacer.gameQ.load(std::memory_order_relaxed) == reinterpret_cast<uintptr_t>(self))
			PacerBeforeSubmit(matchedAnyEval, caller);

		bool forwardedByBridge = false;
		if (const auto bridge = s.bridgeHandler.load(std::memory_order_acquire))
			forwardedByBridge = bridge(self, numCommandLists, ppCommandLists, orig);
		if (!forwardedByBridge)
			orig(self, numCommandLists, ppCommandLists);

		// O1a: after fgQ executes eval K, signal F = pendingN if armed, InputsCaptured is true, and monotonic guard passes.
		if (ovArmed && matchedAnyEval && self)
		{
			auto& ov = s.overlap;
			const uint64_t qPtr = reinterpret_cast<uintptr_t>(self);
			ComPtr<ID3D12Fence> fenceF;
			OverlapPolicy::SubmitResult sr{};
			xefg_crash_latch::CrashLatchRecord latchCopy{};
			OverlapPolicy::Stats statsCopy{};
			bool deviceRemoved = false;
			bool armedHostCopy = true;

			{
				std::lock_guard lock(ov.mutex);
				armedHostCopy = ov.armedHost;
				if (ov.sm.armed && qPtr == ov.fgQ && ov.fenceB && ov.fenceF)
				{
					const UINT64 bDone = ov.fenceB->GetCompletedValue();
					if (bDone == UINT64_MAX)
					{
						ov.hazardDisarm = true;
						if (ov.sm.Disarm("device_removed"))
						{
							ov.armed.store(false, std::memory_order_release);
							ov.offReason.store("device_removed", std::memory_order_release);
							deviceRemoved = true;
						}
					}
					else
					{
						sr = ov.sm.OnEvalSubmit(matchedEvalIdx, matchedEvalCount, matchedInputsCaptured, bDone);
						if (sr.disarmedNow)
						{
							ov.armed.store(false, std::memory_order_release);
							ov.offReason.store(sr.disarmReason, std::memory_order_release);
						}
						if (sr.shouldSignalF)
							fenceF = ov.fenceF;
						if (sr.armCrashLatchNow)
							latchCopy = ov.latch.Arm();
						else if (sr.clearCrashLatchNow)
							ov.latch.Reset();
						if (sr.shouldLogStats)
							statsCopy = ov.sm.stats;
					}
				}
			}

			if (deviceRemoved)
				Log::Info("{}", OverlapPolicy::FormatDisarmJson("device_removed", armedHostCopy));
			else if (sr.disarmedNow && sr.disarmReason)
				Log::Info("{}", OverlapPolicy::FormatDisarmJson(sr.disarmReason, armedHostCopy));

			if (sr.shouldSignalF && fenceF)
				CallOrigQueueSignal(self, fenceF.Get(), sr.signalValue);

			if (sr.armCrashLatchNow)
				WriteOverlapCrashLatch(latchCopy);
			else if (sr.clearCrashLatchNow)
				DeleteOverlapCrashLatch();
			if (sr.shouldSignalF && fenceF)
				ov.earlyReleases.fetch_add(1u, std::memory_order_release); // Only now: O1b starts after the latch is on disk

			if (sr.shouldLogStats)
				Log::Info("{}", OverlapPolicy::FormatStatsJson(statsCopy, armedHostCopy));
		}
	}

	HRESULT STDMETHODCALLTYPE HookQueueSignal(
		ID3D12CommandQueue* self, ID3D12Fence* pFence, UINT64 value)
	{
		auto& s = State();
		QueueSignalFn orig = s.queueSignalHook.Resolve(self);
		if (!orig)
			return E_FAIL;
		if (tInsideHook)
			return orig(self, pFence, value);
		ScopedInside insideGuard;

		if (pFence && !s.probeDone.load(std::memory_order_acquire))
			EnsureFenceHooked(pFence);

		if (s.probeRecording.load(std::memory_order_acquire) && self)
		{
			QueueProbePolicy::ProbeEvent ev{};
			ev.kind = QueueProbePolicy::EventKind::Signal;
			ev.fence = reinterpret_cast<uintptr_t>(pFence);
			ev.value = value;
			RecordEventAndEmit(self, ev, pFence);
		}

		const HRESULT hr = orig(self, pFence, value);

		// O1a lifetime mirror: mirror every GPU Signal(B, v) onto F immediately (even after disarm).
		if (SUCCEEDED(hr) && self && pFence && s.overlap.mirrorActive.load(std::memory_order_acquire))
		{
			auto& ov = s.overlap;
			const uint64_t fPtr = reinterpret_cast<uintptr_t>(pFence);
			const uint64_t qPtr = reinterpret_cast<uintptr_t>(self);
			ComPtr<ID3D12Fence> fenceF;
			OverlapPolicy::MirrorResult mr{};
			bool armedHostCopy = true;
			{
				std::lock_guard lock(ov.mutex);
				armedHostCopy = ov.armedHost;
				if (ov.sm.mirrorActive && fPtr == ov.fenceBPtr && ov.fenceF)
				{
					mr = ov.sm.OnBSignalObserved(qPtr, ov.fgQ, /*isCpuSignal=*/false, value);
					if (mr.disarmedNow)
					{
						ov.armed.store(false, std::memory_order_release);
						ov.offReason.store(mr.disarmReason, std::memory_order_release);
					}
					if (mr.shouldSignalF)
						fenceF = ov.fenceF;
				}
			}
			if (mr.disarmedNow && mr.disarmReason)
				Log::Info("{}", OverlapPolicy::FormatDisarmJson(mr.disarmReason, armedHostCopy));
			if (mr.shouldSignalF && fenceF)
				CallOrigQueueSignal(self, fenceF.Get(), mr.signalValue);
		}
		return hr;
	}

	HRESULT STDMETHODCALLTYPE HookQueueWait(
		ID3D12CommandQueue* self, ID3D12Fence* pFence, UINT64 value)
	{
		auto& s = State();
		QueueWaitFn orig = s.queueWaitHook.Resolve(self);
		if (!orig)
			return E_FAIL;
		if (tInsideHook)
			return orig(self, pFence, value);
		ScopedInside insideGuard;

		if (pFence && !s.probeDone.load(std::memory_order_acquire))
			EnsureFenceHooked(pFence);

		if (s.probeRecording.load(std::memory_order_acquire) && self)
		{
			QueueProbePolicy::ProbeEvent ev{};
			ev.kind = QueueProbePolicy::EventKind::Wait;
			ev.fence = reinterpret_cast<uintptr_t>(pFence);
			ev.value = value;
			RecordEventAndEmit(self, ev, pFence);
		}

		// O1a: track fgQ Wait(A, N) and rewrite gameQ Wait(B, N) -> Wait(F, N) ONLY when armed.
		ID3D12Fence* waitFence = pFence;
		ComPtr<ID3D12Fence> fenceFKeepAlive;
		bool logFirstRewrite = false;
		if (self && pFence && s.overlap.armed.load(std::memory_order_acquire))
		{
			auto& ov = s.overlap;
			const uint64_t qPtr = reinterpret_cast<uintptr_t>(self);
			const uint64_t fPtr = reinterpret_cast<uintptr_t>(pFence);
			std::lock_guard lock(ov.mutex);
			if (ov.sm.armed)
			{
				if (qPtr == ov.fgQ && fPtr == ov.fenceAPtr)
				{
					ov.sm.OnFgWaitA(value);
				}
				else if (ov.sm.ShouldRewriteGameWaitB() && qPtr == ov.gameQ && fPtr == ov.fenceBPtr && ov.fenceF)
				{
					fenceFKeepAlive = ov.fenceF;
					waitFence = fenceFKeepAlive.Get();
					if (value > ov.maxRewrittenWait)
						ov.maxRewrittenWait = value;
					if (!ov.firstWaitRewrittenLogged)
					{
						ov.firstWaitRewrittenLogged = true;
						logFirstRewrite = true;
					}
				}
			}
		}
		if (logFirstRewrite)
			Log::Info("overlap {{\"state\":\"active\",\"first_wait_rewritten\":{}}}", value);

		const HRESULT hr = orig(self, waitFence, value);
		if (fenceFKeepAlive && SUCCEEDED(hr))
			PacerMark(self);
		return hr;
	}

	HRESULT STDMETHODCALLTYPE HookFenceSetEventOnCompletion(
		ID3D12Fence* self, UINT64 value, HANDLE hEvent)
	{
		auto& s = State();
		FenceSetEventFn orig = s.fenceSetEventHook.Resolve(self);
		if (!orig)
			return E_FAIL;
		if (tInsideHook)
			return orig(self, value, hEvent);
		ScopedInside insideGuard;

		if (s.probeRecording.load(std::memory_order_acquire) && self)
		{
			QueueProbePolicy::ProbeEvent ev{};
			ev.kind = QueueProbePolicy::EventKind::CpuWait;
			ev.queue = 0;
			ev.queueType = QueueProbePolicy::QueueType::Cpu;
			ev.fence = reinterpret_cast<uintptr_t>(self);
			ev.value = value;
			ev.completedValue = self->GetCompletedValue();
			RecordEventAndEmit(nullptr, ev, self);
		}
		return orig(self, value, hEvent);
	}

	HRESULT STDMETHODCALLTYPE HookFenceSignal(ID3D12Fence* self, UINT64 value)
	{
		auto& s = State();
		FenceSignalFn orig = s.fenceSignalHook.Resolve(self);
		if (!orig)
			return E_FAIL;
		if (tInsideHook)
			return orig(self, value);
		ScopedInside insideGuard;

		if (s.probeRecording.load(std::memory_order_acquire) && self)
		{
			QueueProbePolicy::ProbeEvent ev{};
			ev.kind = QueueProbePolicy::EventKind::CpuSignal;
			ev.queue = 0;
			ev.queueType = QueueProbePolicy::QueueType::Cpu;
			ev.fence = reinterpret_cast<uintptr_t>(self);
			ev.value = value;
			RecordEventAndEmit(nullptr, ev, self);
		}

		const HRESULT hr = orig(self, value);

		// O1a lifetime mirror: mirror CPU Signal(B, v) onto F and disarm if armed (b_not_on_fgq).
		if (SUCCEEDED(hr) && self && s.overlap.mirrorActive.load(std::memory_order_acquire))
		{
			auto& ov = s.overlap;
			const uint64_t fPtr = reinterpret_cast<uintptr_t>(self);
			ComPtr<ID3D12Fence> fenceF;
			OverlapPolicy::MirrorResult mr{};
			bool armedHostCopy = true;
			{
				std::lock_guard lock(ov.mutex);
				armedHostCopy = ov.armedHost;
				if (ov.sm.mirrorActive && fPtr == ov.fenceBPtr && ov.fenceF)
				{
					mr = ov.sm.OnBSignalObserved(0u, ov.fgQ, /*isCpuSignal=*/true, value);
					if (mr.disarmedNow)
					{
						ov.armed.store(false, std::memory_order_release);
						ov.offReason.store(mr.disarmReason, std::memory_order_release);
					}
					if (mr.shouldSignalF)
						fenceF = ov.fenceF;
				}
			}
			if (mr.disarmedNow && mr.disarmReason)
				Log::Info("{}", OverlapPolicy::FormatDisarmJson(mr.disarmReason, armedHostCopy));
			if (mr.shouldSignalF && fenceF)
				CallOrigFenceSignal(fenceF.Get(), mr.signalValue);
		}
		return hr;
	}

	bool PatchAllQueueSlots(ID3D12CommandQueue* queue) noexcept
	{
		if (!queue)
			return false;
		auto& s = State();
		bool ok = false;
		ok |= s.execHook.Patch(queue, &HookExecuteCommandLists);
		ok |= s.queueSignalHook.Patch(queue, &HookQueueSignal);
		ok |= s.queueWaitHook.Patch(queue, &HookQueueWait);
		return ok;
	}
} // namespace

void SetExecuteBridgeHandler(ExecuteBridgeHandlerFn handler) noexcept
{
	auto& s = State();
	s.bridgeHandler.store(handler, std::memory_order_release);
	s.bridgeActive.store(handler != nullptr, std::memory_order_release);
}

bool HookQueueExecuteForBridge(ID3D12CommandQueue* queue) noexcept
{
	if (!queue)
		return false;
	return State().execHook.Patch(queue, &HookExecuteCommandLists);
}

bool ObserveExecute(ID3D12CommandQueue* queue, ExecuteObserverFn observer) noexcept
{
	if (!queue || !observer)
		return false;
	State().executeObserver.store(observer, std::memory_order_release);
	return State().execHook.Patch(queue, &HookExecuteCommandLists);
}

bool IsOverlapEnabled(bool isHost) noexcept
{
	int mode = Plugin::options.overlapModeInUse.load(std::memory_order_relaxed);
	{
		wchar_t buf[32]{};
		const DWORD len = GetEnvironmentVariableW(
			L"XEFG_OVERLAP", buf, static_cast<DWORD>(std::size(buf)));
		if (len > 0 && len < std::size(buf))
		{
			const int parsed = OverlapPolicy::ParseOverlapEnv(std::wstring_view(buf, len));
			if (parsed >= 0)
				mode = parsed;
		}
	}
	int dlssgOverride = Plugin::options.overlapDlssgOverride.load(std::memory_order_relaxed);
	if (!isHost)
	{
		wchar_t buf[32]{};
		const DWORD len = GetEnvironmentVariableW(
			L"XEFG_OVERLAP_DLSSG", buf, static_cast<DWORD>(std::size(buf)));
		if (len > 0 && len < std::size(buf))
		{
			const int parsed = OverlapPolicy::ParseOverlapEnv(std::wstring_view(buf, len));
			if (parsed >= 0)
				dlssgOverride = (parsed != 0) ? 1 : 0;
		}
	}
	const bool yieldedToOptiScaler = !isHost && State().optiScalerCaptureListSeen.load(std::memory_order_acquire);
	return OverlapPolicy::IsOverlapEnabledForRoute(mode, dlssgOverride, isHost, yieldedToOptiScaler);
}

bool IsOverlapRuntimeAvailable(bool isHost, std::string& reason) noexcept
{
	if (WineCompat::IsWineOrProton())
	{
		reason = "wine_or_proton";
		return false;
	}
	if (!IsOverlapEnabled(isHost))
	{
		reason = "overlap_off";
		return false;
	}
	const auto& s = State();
	if (s.overlap.armed.load(std::memory_order_acquire))
		return true;
	const char* const why = s.overlap.offReason.load(std::memory_order_acquire);
	reason = why ? why : "not_armed";
	return false;
}

bool IsOverlapPacingEnabled() noexcept
{
	static const int sEnv = []() noexcept {
		wchar_t buf[16]{};
		const DWORD len = GetEnvironmentVariableW(L"XEFG_OVERLAP_PACING", buf, static_cast<DWORD>(std::size(buf)));
		return len > 0 && len < std::size(buf) ? OverlapPacerPolicy::ParsePacingEnv(std::wstring_view(buf, len)) : -1;
	}();
	return sEnv >= 0 ? sEnv != 0 : Plugin::options.overlapPacing.load(std::memory_order_relaxed);
}

OverlapPacingStatus GetOverlapPacingStatus() noexcept
{
	OverlapPacingStatus st{};
	auto& s = State();
	const char* overlapReason = nullptr;
	if (!s.overlap.armed.load(std::memory_order_acquire))
	{
		if (WineCompat::IsWineOrProton())
			overlapReason = "wine_or_proton";
		else if (!IsOverlapEnabled(/*isHost=*/true) && !IsOverlapEnabled(/*isHost=*/false))
			overlapReason = s.optiScalerCaptureListSeen.load(std::memory_order_acquire) ? "optiscaler_overlap" : "overlap_off";
		else if (const char* why = s.overlap.offReason.load(std::memory_order_acquire))
			overlapReason = why;
		else
			overlapReason = "overlap_not_armed";
	}
	std::lock_guard lock(s.pacer.mutex);
	const char* reason = s.pacer.fenceFailed ? "no_fence"
		: OverlapPacerPolicy::StatusReason(IsOverlapPacingEnabled(), overlapReason, s.pacer.pacer);
	st.active = reason == nullptr;
	st.reason = reason ? reason : "";
	return st;
}

bool IsProbeOrOverlapActive(bool isHost) noexcept
{
	const auto& s = State();
	if (IsProbeEnabled() && !s.probeDone.load(std::memory_order_acquire))
		return true;
	if (IsOverlapEnabled(isHost) && !WineCompat::IsWineOrProton())
		return !s.probeDone.load(std::memory_order_acquire) || s.overlap.armed.load(std::memory_order_acquire) ||
			s.relearnAt3x.load(std::memory_order_acquire);
	return false;
}

void SetEvalInputsCaptured(ID3D12GraphicsCommandList* cmdList, bool inputsCaptured) noexcept
{
	if (!cmdList)
		return;
	auto& s = State();
	if (!s.probeInstalled.load(std::memory_order_acquire))
		return;
	std::lock_guard lock(s.probeMutex);
	for (auto& entry : s.evalCmds)
	{
		if (entry.pending && entry.cmdList == cmdList)
		{
			entry.inputsCaptured = inputsCaptured;
			break;
		}
	}
}

void NotifyOverlapSkipPair() noexcept
{
	auto& ov = State().overlap;
	if (!ov.armed.load(std::memory_order_acquire))
		return;
	{
		std::lock_guard lock(ov.mutex);
		ov.sm.SkipPair();
	}
	auto& pc = State().pacer;
	if (!pc.on.load(std::memory_order_acquire))
		return;
	std::lock_guard lock(pc.mutex);
	pc.pacer.SkipPair();
	pc.Publish();
}

void NotifyOverlapDisarm(const char* reason) noexcept
{
	auto& ov = State().overlap;
	const bool hazard = reason && (std::strcmp(reason, "device_removed") == 0 || std::strcmp(reason, "stall") == 0);
	if (hazard)
	{
		std::lock_guard lock(ov.mutex);
		ov.hazardDisarm = true;
	}
	if (!ov.armed.load(std::memory_order_acquire))
		return;
	bool didDisarm = false;
	bool armedHostCopy = true;
	{
		std::lock_guard lock(ov.mutex);
		armedHostCopy = ov.armedHost;
		didDisarm = ov.sm.Disarm(reason);
		if (didDisarm)
		{
			ov.armed.store(false, std::memory_order_release);
			ov.offReason.store(reason, std::memory_order_release);
		}
	}
	if (didDisarm)
	{
		PacerStop();
		Log::Info("{}", OverlapPolicy::FormatDisarmJson(reason, armedHostCopy));
	}
}

void NotifyOptiScalerCaptureList() noexcept
{
	auto& s = State();
	if (s.optiScalerCaptureListSeen.load(std::memory_order_acquire))
		return;
	const bool dlssgWasEnabled = IsOverlapEnabled(/*isHost=*/false) && !WineCompat::IsWineOrProton();
	s.optiScalerCaptureListSeen.store(true, std::memory_order_release);
	auto& ov = s.overlap;
	bool didDisarmDlssg = false;
	if (ov.armed.load(std::memory_order_acquire))
	{
		std::lock_guard lock(ov.mutex);
		if (!ov.armedHost && ov.sm.armed)
		{
			didDisarmDlssg = ov.sm.Disarm("optiscaler_overlap");
			if (didDisarmDlssg)
			{
				ov.armed.store(false, std::memory_order_release);
				ov.offReason.store("optiscaler_overlap", std::memory_order_release);
			}
		}
	}
	if (didDisarmDlssg)
		PacerStop();
	if (didDisarmDlssg)
	{
		s.optiScalerYieldLogged.store(true, std::memory_order_release);
		Log::Info("{}", OverlapPolicy::FormatOffJson("optiscaler_overlap", /*isHost=*/false));
	}
	else if (dlssgWasEnabled && !s.isHostMode.load(std::memory_order_acquire) &&
	         !s.optiScalerYieldLogged.exchange(true, std::memory_order_acq_rel))
	{
		Log::Info("{}", OverlapPolicy::FormatOffJson("optiscaler_overlap", /*isHost=*/false));
	}
}

const char* OverlapLatchHint() noexcept
{
	return State().overlap.latchHint.load(std::memory_order_acquire);
}

void RetryOverlapNextLaunch() noexcept
{
	auto& ov = State().overlap;
	std::lock_guard lock(ov.mutex);
	if (!ov.latchHint.exchange(nullptr, std::memory_order_acq_rel))
		return;
	DeleteOverlapCrashLatch();
	ov.latch.Reset();
}

void ShutdownOverlap(bool waitThread) noexcept
{
	auto& ov = State().overlap;
	StallWatchdog::SetStallNotifyCallback(nullptr);

	// O1b first: nobody may start a wait for P now, and one that is on its way is let go below (or ends by itself in
	// kWaitTimeoutMs). P is kept, a Signal of it may still be queued.
	ComPtr<ID3D12Fence> pacerFence;
	uint64_t pacerValue = 0u;
	{
		auto& pc = State().pacer;
		std::lock_guard lock(pc.mutex);
		pc.pacer.Stop();
		pc.Publish();
		pacerFence = std::move(pc.fence);
		pacerValue = pc.pacer.LastValue();
		pc.fenceFailed = false;
	}

	HANDLE stopEv = nullptr;
	HANDLE fenceEv = nullptr;
	std::thread threadToStop;
	ComPtr<ID3D12Device> dev;
	ComPtr<ID3D12Fence> bRef;
	ComPtr<ID3D12Fence> fRef;
	uint64_t releaseTo = 0u;
	bool clearLatch = false;

	{
		std::lock_guard lock(ov.mutex);
		releaseTo = std::max<uint64_t>(ov.maxRewrittenWait, ov.sm.lastSignaledF);
		clearLatch = ov.sm.crashLatchArmed && !ov.hazardDisarm;
		ov.sm.Disarm("shutdown");
		ov.armed.store(false, std::memory_order_release);
		ov.mirrorActive.store(false, std::memory_order_release);
		stopEv = ov.stopEvent;
		fenceEv = ov.fenceEvent;
		ov.stopEvent = nullptr;
		ov.fenceEvent = nullptr;
		threadToStop = std::move(ov.mirrorThread);
		dev = std::move(ov.nativeDevice);
		bRef = std::move(ov.fenceB);
		fRef = std::move(ov.fenceF);
	}

	if (stopEv)
		SetEvent(stopEv);

	// A clean shutdown (no device-removed or stall disarm) is not a crash: drop the latch so a short session
	// does not turn overlap off for the next one. Only a file delete, allowed on the exit path too.
	if (clearLatch)
		DeleteOverlapCrashLatch();

	if (!waitThread)
	{
		// v17r123 exit / DllMain rule: never join threads or Release D3D12 objects during process exit.
		if (threadToStop.joinable())
			threadToStop.detach();
		if (dev)
			new ComPtr<ID3D12Device>(std::move(dev));
		if (bRef)
			new ComPtr<ID3D12Fence>(std::move(bRef));
		if (fRef)
			new ComPtr<ID3D12Fence>(std::move(fRef));
		if (pacerFence)
			new ComPtr<ID3D12Fence>(std::move(pacerFence));
		return;
	}
	if (pacerFence)
	{
		if (pacerFence->GetCompletedValue() < pacerValue)
			CallOrigFenceSignal(pacerFence.Get(), pacerValue);
		new ComPtr<ID3D12Fence>(std::move(pacerFence));
	}

	// Normal shutdown (NVSDK_NGX_D3D12_Shutdown / context destroy). The mirror stops here, so first release
	// every game Wait already redirected to F (the game may have queued Wait(F, N) for a pair whose eval K
	// and B never come after this destroy). F stays alive on purpose: a queued Wait may still reference it.
	if (fRef && releaseTo > 0u && fRef->GetCompletedValue() != UINT64_MAX && fRef->GetCompletedValue() < releaseTo)
		CallOrigFenceSignal(fRef.Get(), releaseTo);
	if (fRef)
		new ComPtr<ID3D12Fence>(std::move(fRef));
	if (threadToStop.joinable())
	{
		const HANDLE hThread = reinterpret_cast<HANDLE>(threadToStop.native_handle());
		if (hThread && WaitForSingleObject(hThread, OverlapPolicy::kMirrorJoinTimeoutMs) == WAIT_OBJECT_0)
		{
			threadToStop.join();
			if (fenceEv) CloseHandle(fenceEv);
			if (stopEv) CloseHandle(stopEv);
		}
		else
		{
			threadToStop.detach();
			if (dev) new ComPtr<ID3D12Device>(std::move(dev));
			if (bRef) new ComPtr<ID3D12Fence>(std::move(bRef));
			if (fRef) new ComPtr<ID3D12Fence>(std::move(fRef));
		}
	}
	else
	{
		if (fenceEv) CloseHandle(fenceEv);
		if (stopEv) CloseHandle(stopEv);
	}
}

bool IsProbeCapturing() noexcept
{
	if (!IsProbeEnabled())
		return false;
	const auto& s = State();
	return !s.probeDone.load(std::memory_order_acquire);
}

void SetHostProbeSummaryCallback(HostProbeSummaryCallbackFn cb) noexcept
{
	State().hostSummaryCallback.store(cb, std::memory_order_release);
}

bool IsProbeEnabled() noexcept
{
	static const bool sEnabled = []() noexcept {
		wchar_t buf[32]{};
		const DWORD len = GetEnvironmentVariableW(
			L"XEFG_QUEUE_PROBE", buf, static_cast<DWORD>(std::size(buf)));
		if (len == 0 || len >= std::size(buf))
			return false;
		return QueueProbePolicy::ParseProbeEnabledEnv(std::wstring_view(buf, len));
	}();
	return sEnabled;
}

bool EnsureProbeInstalled(
	ID3D12Device* device, bool isHost, ID3D12CommandQueue* knownGameQueue) noexcept
{
	const bool probeOn = IsProbeEnabled();
	const bool overlapOn = IsOverlapEnabled(isHost) && !WineCompat::IsWineOrProton();
	if ((!probeOn && !overlapOn) || !device)
		return false;
	auto& s = State();
	if (s.probeDone.load(std::memory_order_acquire))
		return false;
	if (knownGameQueue)
		s.knownGameQueue.store(reinterpret_cast<uintptr_t>(knownGameQueue), std::memory_order_release);
	if (isHost)
		s.isHostMode.store(true, std::memory_order_release);
	if (probeOn)
		s.probeVerbose.store(true, std::memory_order_release);

	if (s.probeInstalled.load(std::memory_order_acquire))
	{
		if (knownGameQueue)
			PatchAllQueueSlots(knownGameQueue);
		return true;
	}

	std::lock_guard lock(s.probeMutex);
	if (s.probeDone.load(std::memory_order_relaxed))
		return false;
	if (s.probeInstalled.load(std::memory_order_relaxed))
		return true;

	LARGE_INTEGER freq{};
	QueryPerformanceFrequency(&freq);
	s.qpcFreq = freq.QuadPart;

	uint32_t targetFrames = QueueProbePolicy::kDefaultProbeRealFrames;
	if (probeOn)
	{
		wchar_t buf[32]{};
		const DWORD len = GetEnvironmentVariableW(
			L"XEFG_QUEUE_PROBE_FRAMES", buf, static_cast<DWORD>(std::size(buf)));
		if (len > 0 && len < std::size(buf))
			targetFrames = QueueProbePolicy::ParseProbeFramesEnv(std::wstring_view(buf, len));
	}
	s.window.Configure(targetFrames, QueueProbePolicy::kDefaultWarmupRealFrames, QueueProbePolicy::kMaxProbeLines);

	bool hooked = false;
	if (knownGameQueue)
		hooked |= PatchAllQueueSlots(knownGameQueue);

	auto tryPatchDevice = [&](ID3D12Device* d) noexcept -> bool {
		if (!d)
			return false;
		bool any = false;
		constexpr D3D12_COMMAND_LIST_TYPE kTypes[] = {
			D3D12_COMMAND_LIST_TYPE_DIRECT,
			D3D12_COMMAND_LIST_TYPE_COMPUTE,
			D3D12_COMMAND_LIST_TYPE_COPY,
		};
		for (D3D12_COMMAND_LIST_TYPE ty : kTypes)
		{
			D3D12_COMMAND_QUEUE_DESC desc{};
			desc.Type = ty;
			ComPtr<ID3D12CommandQueue> probeQ;
			HRESULT hr = E_FAIL;
			{
				StallWatchdog::ScopedQueueProbeInstall stallGuard(
					[](const std::string& json) noexcept { Log::Warn("stalled {}", json); });
				hr = d->CreateCommandQueue(&desc, IID_PPV_ARGS(&probeQ));
			}
			if (SUCCEEDED(hr) && probeQ)
				any |= PatchAllQueueSlots(probeQ.Get());
		}
		return any;
	};

	ComPtr<ID3D12Device> nativeDev;
	hooked |= QueueProbePolicy::RunProbeDeviceInstall(
		device,
		[&](ID3D12Device* inDev) noexcept -> ID3D12Device* {
			single_overlay::native::Unwrap<ID3D12Device>(inDev, nativeDev);
			return nativeDev.Get();
		},
		[&](bool unwrappedNative) noexcept {
			if (probeOn)
				Log::Info("{}", QueueProbePolicy::FormatInstallingJson(unwrappedNative));
		},
		tryPatchDevice);

	if (nativeDev)
		s.probeNativeDevice = nativeDev;

	if (hooked)
	{
		s.probeInstalled.store(true, std::memory_order_release);
		if (probeOn)
		{
			Log::Info("queue_probe {{\"state\":\"armed\",\"warmup\":{},\"frames\":{},\"host\":{}}}",
				s.window.warmupTarget, s.window.captureFrames, isHost ? "true" : "false");
		}
	}
	return hooked;
}

void OnEvalStart(
	ID3D12GraphicsCommandList* cmdList, ID3D12GraphicsCommandList* unwrappedCmdList,
	uint32_t frameIndex, uint32_t frameCount, bool isHost, bool inputsCaptured) noexcept
{
	if (!IsProbeOrOverlapActive(isHost))
		return;
	auto& s = State();
	if (!s.probeInstalled.load(std::memory_order_acquire))
		return;

	if (frameCount >= 2u && s.relearnAt3x.load(std::memory_order_acquire) &&
		s.relearnAt3x.exchange(false, std::memory_order_acq_rel))
	{
		std::lock_guard lock(s.probeMutex);
		s.window.Restart();
		s.events.clear();
		s.seenQueueCount = 0;
		s.seenFenceCount = 0;
		for (auto& entry : s.evalCmds)
			entry.pending = false;
		s.overlap.offReason.store(nullptr, std::memory_order_release);
		s.probeDone.store(false, std::memory_order_release);
	}

	bool finishNow = false;
	uint32_t doneLines = 0;
	uint32_t doneFrames = 0;
	bool summaryHost = isHost;
	bool summaryPresent = false;
	std::vector<QueueProbePolicy::ProbeEvent> captured;

	{
		std::lock_guard lock(s.probeMutex);
		if (isHost)
			s.isHostMode.store(true, std::memory_order_relaxed);
		if (cmdList)
		{
			bool updated = false;
			for (auto& entry : s.evalCmds)
			{
				if (entry.cmdList == cmdList)
				{
					entry.unwrappedCmdList = unwrappedCmdList;
					entry.frameIndex = frameIndex;
					entry.frameCount = frameCount;
					entry.inputsCaptured = inputsCaptured;
					entry.pending = true;
					updated = true;
					break;
				}
			}
			if (!updated)
			{
				s.evalCmds[s.evalCmdCursor] = {
					cmdList, unwrappedCmdList, frameIndex, frameCount, inputsCaptured, true
				};
				s.evalCmdCursor = (s.evalCmdCursor + 1u) % s.evalCmds.size();
			}
		}
		if (!s.probeDone.load(std::memory_order_acquire) && frameIndex <= 1u)
		{
			const auto tr = s.window.OnRealFrameStart();
			if (tr == QueueProbePolicy::WindowState::Transition::Started)
			{
				s.windowStartQpc = NowQpc();
				s.events.clear();
				s.events.reserve(512);
				s.probeRecording.store(true, std::memory_order_release);
			}
			else if (tr == QueueProbePolicy::WindowState::Transition::Finished)
			{
				finishNow = true;
				doneLines = s.window.linesEmitted;
				doneFrames = s.window.capturedFrames;
				summaryHost = s.isHostMode.load(std::memory_order_acquire);
				summaryPresent = s.hasPresent.load(std::memory_order_acquire);
				captured = std::move(s.events);
				s.probeRecording.store(false, std::memory_order_release);
			}
		}
	}

	if (finishNow)
	{
		FinishWindowAndLog(doneLines, doneFrames, summaryHost, summaryPresent, std::move(captured));
		return;
	}

	if (s.probeRecording.load(std::memory_order_acquire))
	{
		QueueProbePolicy::ProbeEvent ev{};
		ev.kind = QueueProbePolicy::EventKind::EvalStart;
		ev.queue = 0;
		ev.queueType = QueueProbePolicy::QueueType::Cpu;
		ev.evalIndex = frameIndex;
		ev.evalCount = frameCount;
		ev.cmdListType = cmdList
			? QueueProbePolicy::QueueTypeFromD3D12(static_cast<int>(cmdList->GetType()))
			: QueueProbePolicy::QueueType::Unknown;
		RecordEventAndEmit(nullptr, ev);
	}
}

void OnEvalEnd(
	ID3D12GraphicsCommandList* cmdList, uint32_t frameIndex, uint32_t frameCount) noexcept
{
	if (!IsProbeEnabled())
		return;
	auto& s = State();
	if (!s.probeRecording.load(std::memory_order_acquire))
		return;

	QueueProbePolicy::ProbeEvent ev{};
	ev.kind = QueueProbePolicy::EventKind::EvalEnd;
	ev.queue = 0;
	ev.queueType = QueueProbePolicy::QueueType::Cpu;
	ev.evalIndex = frameIndex;
	ev.evalCount = frameCount;
	ev.cmdListType = cmdList
		? QueueProbePolicy::QueueTypeFromD3D12(static_cast<int>(cmdList->GetType()))
		: QueueProbePolicy::QueueType::Unknown;
	RecordEventAndEmit(nullptr, ev);
}

void OnPresent(ID3D12CommandQueue* queue) noexcept
{
	if (!IsProbeEnabled())
		return;
	auto& s = State();
	if (s.probeDone.load(std::memory_order_acquire))
		return;
	s.hasPresent.store(true, std::memory_order_release);
	if (!s.probeRecording.load(std::memory_order_acquire))
		return;

	QueueProbePolicy::ProbeEvent ev{};
	ev.kind = QueueProbePolicy::EventKind::Present;
	if (!queue)
	{
		ev.queue = 0;
		ev.queueType = QueueProbePolicy::QueueType::Cpu;
	}
	RecordEventAndEmit(queue, ev);
}
} // namespace QueueHooks
