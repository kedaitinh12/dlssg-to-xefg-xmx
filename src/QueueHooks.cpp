#include "QueueHooks.h"
#include "QueueProbePolicy.h"
#include "StallWatchdog.h"
#include "Log.h"
#include "MfgPort/Cuda/OverlayNative.h"
#include "vulkan/VulkanPolicy.h"

#include <Windows.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <mutex>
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

	struct RuntimeState
	{
		VtableSlotHook<ExecuteCommandListsFn, kQueueExecuteSlot> execHook;
		VtableSlotHook<QueueSignalFn, kQueueSignalSlot> queueSignalHook;
		VtableSlotHook<QueueWaitFn, kQueueWaitSlot> queueWaitHook;
		VtableSlotHook<FenceSetEventFn, kFenceSetEventSlot> fenceSetEventHook;
		VtableSlotHook<FenceSignalFn, kFenceSignalSlot> fenceSignalHook;

		std::atomic<ExecuteBridgeHandlerFn> bridgeHandler{ nullptr };
		std::atomic<bool> bridgeActive{ false };

		std::atomic<bool> probeInstalled{ false };
		std::atomic<bool> probeRecording{ false };
		std::atomic<bool> probeDone{ false };
		std::atomic<HostProbeSummaryCallbackFn> hostSummaryCallback{ nullptr };
		std::atomic<bool> isHostMode{ false };
		std::atomic<bool> hasPresent{ false };
		std::atomic<uint64_t> knownGameQueue{ 0 };

		std::mutex probeMutex;
		QueueProbePolicy::WindowState window;
		int64_t qpcFreq = 0;
		int64_t windowStartQpc = 0;
		std::vector<QueueProbePolicy::ProbeEvent> events;
		std::array<EvalCmdEntry, 64> evalCmds{};
		size_t evalCmdCursor = 0;
		std::array<KnownQueueEntry, 64> seenQueues{};
		size_t seenQueueCount = 0;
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

	void UninstallProbeHooks() noexcept
	{
		auto& s = State();
		s.probeRecording.store(false, std::memory_order_release);
		s.probeDone.store(true, std::memory_order_release);
		s.queueSignalHook.UnpatchAll(&HookQueueSignal);
		s.queueWaitHook.UnpatchAll(&HookQueueWait);
		s.fenceSetEventHook.UnpatchAll(&HookFenceSetEventOnCompletion);
		s.fenceSignalHook.UnpatchAll(&HookFenceSignal);
		// Keep ExecuteCommandLists hooked if the Intel DIRECT bridge is using it.
		if (!s.bridgeActive.load(std::memory_order_acquire))
			s.execHook.UnpatchAll(&HookExecuteCommandLists);
	}

	void FinishWindowAndLog(
		uint32_t linesEmitted, uint32_t frames, bool isHost, bool hasPresent,
		std::vector<QueueProbePolicy::ProbeEvent>&& captured) noexcept
	{
		UninstallProbeHooks();
		Log::Info("{}", QueueProbePolicy::FormatDoneJson(linesEmitted));
		const auto summary = QueueProbePolicy::Classify(
			captured.data(), captured.size(), frames, isHost, hasPresent);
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

		if (s.window.TryConsumeLine(outHitCap))
		{
			outDescLine = QueueProbePolicy::FormatQueueDescJson(
				ElapsedUsLocked(s), qPtr, qt, static_cast<int32_t>(desc.Priority), desc.NodeMask, isGame);
		}
		return qt;
	}

	void RecordEventAndEmit(
		ID3D12CommandQueue* queueObj, QueueProbePolicy::ProbeEvent ev) noexcept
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
		if (!s.probeInstalled.load(std::memory_order_acquire) || s.probeDone.load(std::memory_order_acquire))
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

		if (s.probeRecording.load(std::memory_order_acquire) && self)
		{
			QueueProbePolicy::ProbeEvent ev{};
			ev.kind = QueueProbePolicy::EventKind::Exec;
			ev.listCount = numCommandLists;
			if (numCommandLists > 0 && ppCommandLists)
			{
				std::lock_guard lock(s.probeMutex);
				for (UINT i = 0; i < numCommandLists && ev.fgIndexCount < ev.fgIndices.size(); ++i)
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
							ev.fgIndices[ev.fgIndexCount++] = entry.frameIndex;
							entry.pending = false;
							break;
						}
					}
				}
			}
			RecordEventAndEmit(self, ev);
		}

		if (const auto bridge = s.bridgeHandler.load(std::memory_order_acquire))
		{
			if (bridge(self, numCommandLists, ppCommandLists, orig))
				return;
		}
		orig(self, numCommandLists, ppCommandLists);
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
			RecordEventAndEmit(self, ev);
		}
		return orig(self, pFence, value);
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
			RecordEventAndEmit(self, ev);
		}
		return orig(self, pFence, value);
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
			RecordEventAndEmit(nullptr, ev);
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
			RecordEventAndEmit(nullptr, ev);
		}
		return orig(self, value);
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
	if (!IsProbeEnabled() || !device)
		return false;
	auto& s = State();
	if (s.probeDone.load(std::memory_order_acquire))
		return false;
	if (knownGameQueue)
		s.knownGameQueue.store(reinterpret_cast<uintptr_t>(knownGameQueue), std::memory_order_release);
	if (isHost)
		s.isHostMode.store(true, std::memory_order_release);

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
		[](bool unwrappedNative) noexcept {
			Log::Info("{}", QueueProbePolicy::FormatInstallingJson(unwrappedNative));
		},
		tryPatchDevice);

	if (hooked)
	{
		s.probeInstalled.store(true, std::memory_order_release);
		Log::Info("queue_probe {{\"state\":\"armed\",\"warmup\":{},\"frames\":{},\"host\":{}}}",
			s.window.warmupTarget, s.window.captureFrames, isHost ? "true" : "false");
	}
	return hooked;
}

void OnEvalStart(
	ID3D12GraphicsCommandList* cmdList, ID3D12GraphicsCommandList* unwrappedCmdList,
	uint32_t frameIndex, uint32_t frameCount, bool isHost) noexcept
{
	if (!IsProbeEnabled())
		return;
	auto& s = State();
	if (s.probeDone.load(std::memory_order_acquire) || !s.probeInstalled.load(std::memory_order_acquire))
		return;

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
					entry.pending = true;
					updated = true;
					break;
				}
			}
			if (!updated)
			{
				s.evalCmds[s.evalCmdCursor] = { cmdList, unwrappedCmdList, frameIndex, true };
				s.evalCmdCursor = (s.evalCmdCursor + 1u) % s.evalCmds.size();
			}
		}
		if (frameIndex <= 1u)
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
