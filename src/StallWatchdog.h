#pragma once

#include "FenceStatus.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
#include <array>
#include <condition_variable>
#include <cstring>
#include <d3d12.h>
#include <mutex>
#include <thread>
#include <windows.h>
#include <wrl/client.h>
#endif

namespace ThreadStacks
{
	// Has the watchdog put what the threads do in a stall into the log, with the option FreezeStacks (ThreadStacks.cpp)
	void WatchStalls() noexcept;
}

namespace StallWatchdog
{
	enum class Stage : uint8_t
	{
		Idle = 0,
		Evaluate = 1,
		Execute = 2,
		QueueProbeInstall = 3
	};

	inline constexpr uint64_t kPollIntervalMs = 500u;
	inline constexpr uint64_t kInCallStallMs = 2000u;
	inline constexpr uint64_t kQueueProbeInstallStallMs = 1000u;
	inline constexpr uint64_t kPostEvalStallMs = 3000u;
	inline constexpr uint64_t kMaxTestFenceStallMs = 60000u;
	inline constexpr size_t kMaxTrackedGpuWaits = 8u;

	struct PendingWaitInfo
	{
		std::string site;
		uint64_t target = 0u;
		uint64_t completed = 0u;
	};

	struct StallSnapshot
	{
		Stage activeStage = Stage::Idle;
		uint64_t stageEnterMs = 0u;
		uint64_t lastEvalActivityMs = 0u;
		bool hasModFence = false;
		bool modFenceDone = true;
		bool modFenceDeviceRemoved = false;
		bool hasPendingGpuWait = false;
		uint64_t nowMs = 0u;
		bool alreadyLoggedThisStall = false;
	};

	struct StallDecision
	{
		bool shouldLog = false;
		const char* stage = "idle";
		uint64_t elapsedMs = 0u;
	};

	inline uint64_t ParseTestFenceStallMs(std::string_view raw) noexcept
	{
		while (!raw.empty() && (raw.front() == ' ' || raw.front() == '\t' || raw.front() == '\r' || raw.front() == '\n'))
			raw.remove_prefix(1u);
		while (!raw.empty() && (raw.back() == ' ' || raw.back() == '\t' || raw.back() == '\r' || raw.back() == '\n'))
			raw.remove_suffix(1u);
		if (raw.empty())
			return 0u;
		uint64_t val = 0u;
		for (const char ch : raw)
		{
			if (ch < '0' || ch > '9')
				return 0u;
			const uint64_t d = static_cast<uint64_t>(ch - '0');
			if (val > (kMaxTestFenceStallMs - d) / 10u)
				return kMaxTestFenceStallMs;
			val = val * 10u + d;
		}
		return val > kMaxTestFenceStallMs ? kMaxTestFenceStallMs : val;
	}

	inline StallDecision EvaluateStall(const StallSnapshot& s) noexcept
	{
		if (s.alreadyLoggedThisStall)
			return {};

		if (s.activeStage == Stage::Evaluate && s.nowMs >= s.stageEnterMs)
		{
			const uint64_t elapsed = s.nowMs - s.stageEnterMs;
			if (elapsed >= kInCallStallMs)
				return { true, "evaluate", elapsed };
			return {};
		}

		if (s.activeStage == Stage::Execute && s.nowMs >= s.stageEnterMs)
		{
			const uint64_t elapsed = s.nowMs - s.stageEnterMs;
			if (elapsed >= kInCallStallMs)
				return { true, "execute", elapsed };
			return {};
		}

		if (s.activeStage == Stage::QueueProbeInstall && s.nowMs >= s.stageEnterMs)
		{
			const uint64_t elapsed = s.nowMs - s.stageEnterMs;
			if (elapsed >= kQueueProbeInstallStallMs)
				return { true, "queue_probe_install", elapsed };
			return {};
		}

		const bool gpuPending = (s.hasModFence && !s.modFenceDone) || s.hasPendingGpuWait;
		if (s.activeStage == Stage::Idle && s.lastEvalActivityMs > 0u &&
			gpuPending && s.nowMs >= s.lastEvalActivityMs)
		{
			const uint64_t elapsed = s.nowMs - s.lastEvalActivityMs;
			if (elapsed >= kPostEvalStallMs)
				return { true, "post_evaluate", elapsed };
		}

		// No Evaluate for kPostEvalStallMs with the mod's GPU work done: still logged once, as "no_evaluate", so a freeze
		// below the mod (Streamline, an overlay, the driver) leaves a line too; a pause or loading screen logs it once
		if (s.activeStage == Stage::Idle && s.lastEvalActivityMs > 0u && !gpuPending && s.nowMs >= s.lastEvalActivityMs &&
			s.nowMs - s.lastEvalActivityMs >= kPostEvalStallMs)
			return { true, "no_evaluate", s.nowMs - s.lastEvalActivityMs };

		return {};
	}

	inline std::string SanitizeJsonField(std::string_view raw)
	{
		std::string out;
		out.reserve(raw.size());
		for (const unsigned char ch : raw)
		{
			if (ch >= 0x20u && ch < 0x7Fu && ch != '"' && ch != '\\')
				out.push_back(static_cast<char>(ch));
			else
				out.push_back('?');
		}
		return out;
	}

	inline std::string SanitizeWrappedOwner(std::string_view raw)
	{
		while (!raw.empty() && (raw.front() == ' ' || raw.front() == '\t'))
			raw.remove_prefix(1u);
		while (!raw.empty() && (raw.back() == ' ' || raw.back() == '\t'))
			raw.remove_suffix(1u);
		if (raw.empty())
			return "none";
		const size_t plus = raw.find('+');
		if (plus != std::string_view::npos)
			raw = raw.substr(0u, plus);
		const size_t space = raw.find(' ');
		if (space != std::string_view::npos)
			raw = raw.substr(0u, space);
		if (raw.empty())
			return "none";
		return SanitizeJsonField(raw);
	}

	inline std::string FormatStallLogJson(
		const char* stage,
		uint64_t ms,
		bool modFenceDone,
		const std::vector<PendingWaitInfo>& pendingWaits,
		const char* route,
		std::string_view wrapped,
		bool modFenceDeviceRemoved = false)
	{
		std::string out;
		out.reserve(288u);
		out += "{\"stage\":\"";
		out += SanitizeJsonField(stage ? stage : "unknown");
		out += "\",\"ms\":";
		out += std::to_string(ms);
		out += ",\"mod_fence_done\":";
		out += modFenceDone ? "true" : "false";
		if (modFenceDeviceRemoved)
			out += ",\"mod_fence_device_removed\":true";
		out += ",\"pending_waits\":[";
		for (size_t i = 0; i < pendingWaits.size(); ++i)
		{
			if (i > 0u)
				out += ',';
			out += "{\"site\":\"";
			out += SanitizeJsonField(pendingWaits[i].site);
			out += "\",\"target\":";
			out += std::to_string(pendingWaits[i].target);
			out += ",\"completed\":";
			out += std::to_string(pendingWaits[i].completed);
			out += '}';
		}
		out += "],\"route\":\"";
		out += SanitizeJsonField(route ? route : "dxil");
		out += "\",\"wrapped\":\"";
		out += SanitizeWrappedOwner(wrapped);
		out += "\"}";
		return out;
	}

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
	using LogFn = void (*)(const std::string& jsonFields) noexcept;
	using StallNotifyFn = void (*)() noexcept;
	using StacksFn = bool (*)(const char* stage) noexcept;
	using LookFn = uint32_t (*)(uint64_t nowMs, uint64_t lastFrameMs) noexcept;
	using RouteFn = const char* (*)() noexcept;
	using WrappedFn = std::string (*)();

	namespace detail
	{
		inline uint64_t SteadyNowMs() noexcept
		{
			return static_cast<uint64_t>(
				std::chrono::duration_cast<std::chrono::milliseconds>(
					std::chrono::steady_clock::now().time_since_epoch()).count());
		}

		struct TrackedGpuWaitSlot
		{
			const char* site = nullptr;
			Microsoft::WRL::ComPtr<ID3D12Fence> fence;
			uint64_t target = 0u;
		};

		struct Runtime
		{
			std::atomic<uint8_t> activeStage{ static_cast<uint8_t>(Stage::Idle) };
			std::atomic<uint64_t> stageEnterMs{ 0u };
			std::atomic<uint64_t> lastEvalActivityMs{ 0u };
			std::atomic<bool> contextActive{ false };
			std::atomic<bool> loggedThisStall{ false };
			std::atomic<bool> hasModFence{ false };
			std::atomic<uint64_t> testStallMs{ 0u };
			std::atomic<uint64_t> testStallArmedAtMs{ 0u };

			std::mutex fenceMutex;
			Microsoft::WRL::ComPtr<ID3D12Fence> lastFence;
			uint64_t lastFenceValue = 0u;
			std::array<TrackedGpuWaitSlot, kMaxTrackedGpuWaits> gpuWaits{};

			std::mutex cbMutex;
			LogFn logFn = nullptr;
			RouteFn routeFn = nullptr;
			WrappedFn wrappedFn = nullptr;
			std::atomic<StallNotifyFn> stallNotifyFn{ nullptr };
			std::atomic<StallNotifyFn> pollFn{ nullptr };
			std::atomic<StacksFn> stacksFn{ nullptr };
			std::atomic<LookFn> lookFn{ nullptr };

			std::mutex threadMutex;
			std::condition_variable cv;
			bool threadStarted = false;
			std::thread worker;
		};

		// Intentionally immortal heap singleton to avoid static-destructor ordering races on DLL unload.
		inline Runtime& State() noexcept
		{
			static Runtime* const s = new Runtime();
			return *s;
		}

		inline uint64_t ReadTestStallEnvMs() noexcept
		{
			char buf[32]{};
			const DWORD len = GetEnvironmentVariableA("XEFG_TEST_FENCE_STALL_MS", buf, static_cast<DWORD>(sizeof(buf)));
			if (len == 0u || len >= sizeof(buf))
				return 0u;
			return ParseTestFenceStallMs(std::string_view(buf, len));
		}

		inline void CollectFenceState(
			Runtime& s,
			uint64_t nowMs,
			bool& outModFenceDone,
			bool& outModFenceDeviceRemoved,
			std::vector<PendingWaitInfo>& outPendingWaits)
		{
			outModFenceDone = true;
			outModFenceDeviceRemoved = false;
			outPendingWaits.clear();

			Microsoft::WRL::ComPtr<ID3D12Fence> modFence;
			uint64_t modTarget = 0u;
			std::array<TrackedGpuWaitSlot, kMaxTrackedGpuWaits> waitsCopy{};
			{
				std::lock_guard lock(s.fenceMutex);
				modFence = s.lastFence;
				modTarget = s.lastFenceValue;
				waitsCopy = s.gpuWaits;
			}

			if (modFence && modTarget > 0u)
			{
				const uint64_t done = modFence->GetCompletedValue();
				const auto st = xefg_fence::ClassifyFenceDone(done, modTarget);
				outModFenceDone = (st == xefg_fence::FenceState::Completed);
				outModFenceDeviceRemoved = (st == xefg_fence::FenceState::DeviceRemoved);
			}

			for (const auto& slot : waitsCopy)
			{
				if (!slot.site || !slot.fence || slot.target == 0u)
					continue;
				const uint64_t done = slot.fence->GetCompletedValue();
				if (done == UINT64_MAX || done < slot.target)
				{
					PendingWaitInfo info{};
					info.site = slot.site;
					info.target = slot.target;
					info.completed = done;
					outPendingWaits.push_back(std::move(info));
				}
			}

			const uint64_t injectMs = s.testStallMs.load(std::memory_order_acquire);
			const uint64_t armedAt = s.testStallArmedAtMs.load(std::memory_order_acquire);
			if (injectMs > 0u && armedAt > 0u && nowMs >= armedAt && (nowMs - armedAt) < injectMs)
			{
				PendingWaitInfo info{};
				info.site = "test_injected_wait";
				info.target = 1u;
				info.completed = 0u;
				outPendingWaits.push_back(std::move(info));
				outModFenceDone = false;
			}
		}

		inline void WorkerLoop() noexcept
		{
			Runtime& s = State();
			std::vector<PendingWaitInfo> pendingWaits;
			const char* standing = nullptr; // the stall that is in the log, and what the threads do in it isn't yet
			for (;;)
			{
				for (uint64_t left = kPollIntervalMs; left != 0u;)
				{
					const auto lookFn = s.lookFn.load(std::memory_order_acquire);
					const uint64_t wanted = lookFn ? lookFn(SteadyNowMs(), s.contextActive.load(std::memory_order_acquire) ? s.lastEvalActivityMs.load(std::memory_order_acquire) : 0u) : 0u;
					const uint64_t wait = wanted != 0u && wanted < left ? wanted : left;
					std::unique_lock lock(s.threadMutex);
					s.cv.wait_for(lock, std::chrono::milliseconds(wait));
					left -= wait;
				}
				if (const auto pollFn = s.pollFn.load(std::memory_order_acquire))
					pollFn();

				const Stage activeStageNow = static_cast<Stage>(s.activeStage.load(std::memory_order_acquire));
				if (!s.contextActive.load(std::memory_order_acquire) && activeStageNow != Stage::QueueProbeInstall)
					continue;

				if (standing && !s.loggedThisStall.load(std::memory_order_acquire))
					standing = nullptr; // it goes on
				if (const auto stacksFn = s.stacksFn.load(std::memory_order_acquire); standing && stacksFn && stacksFn(standing))
					standing = nullptr;

				const uint64_t nowMs = SteadyNowMs();
				bool modFenceDone = true;
				bool modFenceDeviceRemoved = false;
				try
				{
					CollectFenceState(s, nowMs, modFenceDone, modFenceDeviceRemoved, pendingWaits);
				}
				catch (...)
				{
					continue;
				}

				StallSnapshot snap{};
				snap.activeStage = static_cast<Stage>(s.activeStage.load(std::memory_order_acquire));
				snap.stageEnterMs = s.stageEnterMs.load(std::memory_order_acquire);
				snap.lastEvalActivityMs = s.lastEvalActivityMs.load(std::memory_order_acquire);
				snap.hasModFence = s.hasModFence.load(std::memory_order_acquire);
				snap.modFenceDone = modFenceDone;
				snap.modFenceDeviceRemoved = modFenceDeviceRemoved;
				snap.hasPendingGpuWait = !pendingWaits.empty();
				snap.nowMs = nowMs;
				snap.alreadyLoggedThisStall = s.loggedThisStall.load(std::memory_order_acquire);

				const StallDecision dec = EvaluateStall(snap);
				if (!dec.shouldLog)
					continue;

				if (s.loggedThisStall.exchange(true, std::memory_order_acq_rel))
					continue;
				standing = dec.stage;

				LogFn logFn = nullptr;
				RouteFn routeFn = nullptr;
				WrappedFn wrappedFn = nullptr;
				{
					std::lock_guard lock(s.cbMutex);
					logFn = s.logFn;
					routeFn = s.routeFn;
					wrappedFn = s.wrappedFn;
				}
				if (!logFn)
					continue;

				if (const auto notifyFn = s.stallNotifyFn.load(std::memory_order_acquire))
					notifyFn();
				try
				{
					const char* route = routeFn ? routeFn() : "dxil";
					const std::string wrapped = wrappedFn ? wrappedFn() : std::string("none");
					logFn(FormatStallLogJson(dec.stage, dec.elapsedMs, snap.modFenceDone, pendingWaits, route, wrapped, snap.modFenceDeviceRemoved));
				}
				catch (...)
				{
				}
			}
		}
	} // namespace detail

	inline void SetStallNotifyCallback(StallNotifyFn fn) noexcept
	{
		detail::State().stallNotifyFn.store(fn, std::memory_order_release);
	}

	// Called each time the watchdog looks, also while there is no context: for what has to end when no frames come any more
	inline void SetPollCallback(StallNotifyFn fn) noexcept
	{
		detail::State().pollFn.store(fn, std::memory_order_release);
	}

	// Called at every look during a stall that is in the log, until it says that it needn't be any more: what the threads do (ThreadStacks.h)
	inline void SetStacksCallback(StacksFn fn) noexcept
	{
		detail::State().stacksFn.store(fn, std::memory_order_release);
	}

	// Called between two looks, with when the game last had a frame made, 0 for never: for what is over before the watchdog minds it (ShortFreeze.h). It says
	// in how many ms it wants to be called again, 0: with the watchdog's next look
	inline void SetLookCallback(LookFn fn) noexcept
	{
		detail::State().lookFn.store(fn, std::memory_order_release);
	}

	inline void OnContextReady(LogFn logFn, RouteFn routeFn, WrappedFn wrappedFn) noexcept
	{
		detail::Runtime& s = detail::State();
		{
			std::lock_guard lock(s.cbMutex);
			s.logFn = logFn;
			s.routeFn = routeFn;
			s.wrappedFn = wrappedFn;
		}
		{
			std::lock_guard lock(s.fenceMutex);
			s.lastFence.Reset();
			s.lastFenceValue = 0u;
			for (auto& slot : s.gpuWaits)
			{
				slot.site = nullptr;
				slot.fence.Reset();
				slot.target = 0u;
			}
		}
		const uint64_t injectMs = detail::ReadTestStallEnvMs();
		s.testStallMs.store(injectMs, std::memory_order_release);
		s.testStallArmedAtMs.store(injectMs > 0u ? detail::SteadyNowMs() : 0u, std::memory_order_release);
		s.hasModFence.store(false, std::memory_order_release);
		s.lastEvalActivityMs.store(injectMs > 0u ? detail::SteadyNowMs() : 0u, std::memory_order_release);
		s.loggedThisStall.store(false, std::memory_order_release);
		s.contextActive.store(true, std::memory_order_release);

		std::lock_guard lock(s.threadMutex);
		if (!s.threadStarted)
		{
			s.threadStarted = true;
			try
			{
				s.worker = std::thread(&detail::WorkerLoop);
				s.worker.detach();
			}
			catch (...)
			{
				s.threadStarted = false;
			}
		}
	}

	inline void OnContextInactive() noexcept
	{
		detail::Runtime& s = detail::State();
		s.contextActive.store(false, std::memory_order_release);
		s.activeStage.store(static_cast<uint8_t>(Stage::Idle), std::memory_order_release);
		s.stageEnterMs.store(0u, std::memory_order_release);
		s.lastEvalActivityMs.store(0u, std::memory_order_release);
		s.loggedThisStall.store(false, std::memory_order_release);
		s.hasModFence.store(false, std::memory_order_release);
		s.testStallArmedAtMs.store(0u, std::memory_order_release);
		std::lock_guard lock(s.fenceMutex);
		s.lastFence.Reset();
		s.lastFenceValue = 0u;
		for (auto& slot : s.gpuWaits)
		{
			slot.site = nullptr;
			slot.fence.Reset();
			slot.target = 0u;
		}
	}

	inline void RecordModFence(ID3D12Fence* fence, uint64_t value) noexcept
	{
		if (!fence || value == 0u)
			return;
		detail::Runtime& s = detail::State();
		{
			std::lock_guard lock(s.fenceMutex);
			s.lastFence = fence;
			s.lastFenceValue = value;
		}
		s.hasModFence.store(true, std::memory_order_release);
		s.loggedThisStall.store(false, std::memory_order_release);
	}

	inline void RecordGpuWait(const char* site, ID3D12Fence* fence, uint64_t target) noexcept
	{
		if (!site || !fence || target == 0u)
			return;
		detail::Runtime& s = detail::State();
		{
			std::lock_guard lock(s.fenceMutex);
			detail::TrackedGpuWaitSlot* emptySlot = nullptr;
			for (auto& slot : s.gpuWaits)
			{
				if (slot.site && (slot.site == site || std::strcmp(slot.site, site) == 0))
				{
					slot.fence = fence;
					slot.target = target;
					emptySlot = nullptr;
					break;
				}
				if (!slot.site && !emptySlot)
					emptySlot = &slot;
			}
			if (emptySlot)
			{
				emptySlot->site = site;
				emptySlot->fence = fence;
				emptySlot->target = target;
			}
		}
		s.loggedThisStall.store(false, std::memory_order_release);
	}

	// RecordGpuWait keeps one slot per site, so a later wait on the same site overwrites it. With fence/target given,
	// the slot is cleared only while it still holds that wait, so one thread finishing does not drop another's.
	inline void ClearGpuWait(const char* site, ID3D12Fence* fence = nullptr, uint64_t target = 0u) noexcept
	{
		if (!site)
			return;
		detail::Runtime& s = detail::State();
		std::lock_guard lock(s.fenceMutex);
		for (auto& slot : s.gpuWaits)
		{
			if (slot.site && (slot.site == site || std::strcmp(slot.site, site) == 0))
			{
				if (fence && (slot.fence.Get() != fence || slot.target != target))
					break;
				slot.site = nullptr;
				slot.fence.Reset();
				slot.target = 0u;
				break;
			}
		}
	}

	struct ScopedEvaluate
	{
		ScopedEvaluate() noexcept
		{
			detail::Runtime& s = detail::State();
			const uint64_t now = detail::SteadyNowMs();
			s.stageEnterMs.store(now, std::memory_order_release);
			s.lastEvalActivityMs.store(now, std::memory_order_release);
			s.activeStage.store(static_cast<uint8_t>(Stage::Evaluate), std::memory_order_release);
			s.loggedThisStall.store(false, std::memory_order_release);
		}
		~ScopedEvaluate() noexcept
		{
			detail::Runtime& s = detail::State();
			const uint64_t now = detail::SteadyNowMs();
			s.activeStage.store(static_cast<uint8_t>(Stage::Idle), std::memory_order_release);
			s.stageEnterMs.store(0u, std::memory_order_release);
			s.lastEvalActivityMs.store(now, std::memory_order_release);
			s.loggedThisStall.store(false, std::memory_order_release);
		}
		ScopedEvaluate(const ScopedEvaluate&) = delete;
		ScopedEvaluate& operator=(const ScopedEvaluate&) = delete;
	};

	struct ScopedExecute
	{
		uint8_t prevStage = static_cast<uint8_t>(Stage::Idle);
		uint64_t prevEnterMs = 0u;

		ScopedExecute() noexcept
		{
			detail::Runtime& s = detail::State();
			const uint64_t now = detail::SteadyNowMs();
			prevStage = s.activeStage.load(std::memory_order_acquire);
			prevEnterMs = s.stageEnterMs.load(std::memory_order_acquire);
			s.stageEnterMs.store(now, std::memory_order_release);
			s.lastEvalActivityMs.store(now, std::memory_order_release);
			s.activeStage.store(static_cast<uint8_t>(Stage::Execute), std::memory_order_release);
			s.loggedThisStall.store(false, std::memory_order_release);
		}
		~ScopedExecute() noexcept
		{
			detail::Runtime& s = detail::State();
			const uint64_t now = detail::SteadyNowMs();
			s.stageEnterMs.store(prevEnterMs, std::memory_order_release);
			s.activeStage.store(prevStage, std::memory_order_release);
			s.lastEvalActivityMs.store(now, std::memory_order_release);
			s.loggedThisStall.store(false, std::memory_order_release);
		}
		ScopedExecute(const ScopedExecute&) = delete;
		ScopedExecute& operator=(const ScopedExecute&) = delete;
	};

	struct ScopedQueueProbeInstall
	{
		uint8_t prevStage = static_cast<uint8_t>(Stage::Idle);
		uint64_t prevEnterMs = 0u;
		bool prevLogged = false;

		explicit ScopedQueueProbeInstall(LogFn fallbackLogFn = nullptr) noexcept
		{
			detail::Runtime& s = detail::State();
			if (fallbackLogFn)
			{
				std::lock_guard lock(s.cbMutex);
				if (!s.logFn)
					s.logFn = fallbackLogFn;
			}
			{
				std::lock_guard lock(s.threadMutex);
				if (!s.threadStarted)
				{
					s.threadStarted = true;
					try
					{
						s.worker = std::thread(&detail::WorkerLoop);
						s.worker.detach();
					}
					catch (...)
					{
						s.threadStarted = false;
					}
				}
			}
			const uint64_t now = detail::SteadyNowMs();
			prevStage = s.activeStage.load(std::memory_order_acquire);
			prevEnterMs = s.stageEnterMs.load(std::memory_order_acquire);
			prevLogged = s.loggedThisStall.load(std::memory_order_acquire);
			s.stageEnterMs.store(now, std::memory_order_release);
			s.activeStage.store(static_cast<uint8_t>(Stage::QueueProbeInstall), std::memory_order_release);
			s.loggedThisStall.store(false, std::memory_order_release);
		}
		~ScopedQueueProbeInstall() noexcept
		{
			detail::Runtime& s = detail::State();
			s.stageEnterMs.store(prevEnterMs, std::memory_order_release);
			s.activeStage.store(prevStage, std::memory_order_release);
			s.loggedThisStall.store(prevLogged, std::memory_order_release);
		}
		ScopedQueueProbeInstall(const ScopedQueueProbeInstall&) = delete;
		ScopedQueueProbeInstall& operator=(const ScopedQueueProbeInstall&) = delete;
	};
#endif
} // namespace StallWatchdog
