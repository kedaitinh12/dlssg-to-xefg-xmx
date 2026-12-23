#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// O1b: even frames while the game's queue is released early (O1a, OverlapPolicy.h).
//
// The early release lets the game's CPU queue a whole frame ahead of the GPU. The rule, the bounds and the states are those of
// FGOverlapPacer of OptiScaler (framegen/overlap/FGOverlapPacer.cpp, commit 8dd0d6c, FakeMichau, GPL-3.0): before the game submits
// frame N + 1, the GPU has to be done with the game's frame N - 1. Not with N: that would put a GPU frame between the input and the
// next frame, about 10 ms in that project's tests. With something that keeps the queue empty (Reflex, Anti-Lag 2, XeLL, an FPS cap)
// N - 1 is long done and nothing waits.
//
// OptiScaler waits at the end of the game's Present. The DLSS-G route of this mod sees no Present, so the work is split over two
// calls of the game on its own queue (QueueHooks.cpp):
//   mark    right after the game's redirected Wait(F, N): Signal(P, ++p) on that queue. Never waits there, since Streamline or XeFG
//           may hold a lock that its present thread needs.
//   submit  the first ExecuteCommandLists on that queue from the same thread that isn't Streamline's, XeFG's or the runtime's:
//           waits until P >= p - 1, for kWaitTimeoutMs at most and with no lock held.
//
// No Windows or D3D12 types, so tests/vulkan_runtime/overlap_pacer_test.cpp runs it as it is.

#include <algorithm>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>

namespace OverlapPacerPolicy
{
	inline constexpr uint32_t kWaitTimeoutMs = 100u;     // Past it the game goes on as without the pacing
	inline constexpr uint32_t kTimeoutsToPause = 3u;     // In a row: then no waits until the GPU has caught up
	inline constexpr uint32_t kDisarmAfterMarks = 8u;    // Marks without an early release
	inline constexpr uint32_t kNoSubmitMarks = 60u;      // Marks in a row that found no submit to wait at: the menu says so
	inline constexpr uint32_t kMaxLooks = 32u;           // Submits looked at after the game's own for the first generated frame's
	inline constexpr uint64_t kStatsFrames = 600u;
	inline constexpr uint64_t kDeviceRemoved = UINT64_MAX; // GetCompletedValue of a fence whose device is gone

	struct Stats
	{
		uint64_t frames = 0;         // Marks that a submit of the game came to
		uint64_t waits = 0;          // Of them, the ones where the GPU wasn't done with N - 1
		uint64_t timeouts = 0;
		uint64_t skippedCaller = 0;  // Submits on the marking thread that weren't the game's
		uint64_t noSubmit = 0;       // Marks that no submit came to before the next one
		uint64_t gen1Seen = 0;       // Marks after which another thread's submit of Streamline or XeFG was seen on the game's queue
		uint64_t gen1BehindGame = 0; // Of them, the ones where the game's own submit came first
		double totalMs = 0.0;
		double maxMs = 0.0;
	};

	struct MarkInput
	{
		uint32_t tid = 0;
		bool enabled = false;       // The option
		bool releasedEarly = false; // The queue was released early since the mark before
		bool holdOff = false;       // M1 has the overlap or the pacing switched off: signal, but don't wait
	};

	struct MarkResult
	{
		bool signal = false;
		uint64_t value = 0;
		bool turnedOn = false;
		const char* turnedOff = nullptr;
	};

	enum class SubmitAction : uint8_t
	{
		None = 0,
		Wait = 1,
		SkipCaller = 2,
	};

	struct SubmitResult
	{
		SubmitAction action = SubmitAction::None;
		uint64_t value = 0;
		uint32_t generation = 0;
	};

	enum class WaitOutcome : uint8_t
	{
		Counted = 0,
		Paused = 1,
		Stale = 2, // Stop() came while it waited
	};

	class Pacer
	{
	public:
		// The runtime makes P before the first mark that needs it
		bool WantsFence(bool enabled, bool releasedEarly) const noexcept
		{
			return enabled && releasedEarly && !m_on;
		}

		MarkResult OnMark(const MarkInput& in) noexcept
		{
			MarkResult r{};
			if (!in.enabled)
			{
				if (m_on)
				{
					Stop();
					r.turnedOff = "off";
				}
				return r;
			}
			if (in.releasedEarly)
			{
				m_marksWithoutRelease = 0;
				if (!m_on)
				{
					m_on = true;
					++m_generation;
					m_signalledLast = false;
					m_timeoutsInRow = 0;
					m_noSubmitInRow = 0;
					r.turnedOn = true;
				}
			}
			else if (m_on && ++m_marksWithoutRelease > kDisarmAfterMarks)
			{
				Stop();
				r.turnedOff = "no_early_release";
				return r;
			}
			if (!m_on)
				return r;

			if (m_pending)
			{
				++m_stats.noSubmit;
				if (m_noSubmitInRow < kNoSubmitMarks)
					++m_noSubmitInRow;
			}

			++m_value;
			r.signal = true;
			r.value = m_value;

			// The first mark after turning on only signals: there is no frame of ours before it
			m_pending = m_signalledLast && !in.holdOff;
			m_target = m_value - 1u;
			m_markTid = in.tid;
			m_signalledLast = true;
			m_gameSubmitted = false;
			m_gen1Submitted = false;
			m_looks = 0;
			return r;
		}

		// Every submit on the game's queue while Watching(). completed() gives P's completed value, and is only asked when it matters.
		template <typename Completed>
		SubmitResult OnSubmit(uint32_t tid, bool internalCaller, bool isEval, Completed&& completed) noexcept
		{
			SubmitResult r{};
			if (!m_on || isEval)
				return r;
			// Only for the count: a present thread that can't be told from the game's would have every submit looked at
			if (m_gameSubmitted && !m_gen1Submitted && ++m_looks > kMaxLooks)
				m_gen1Submitted = true;

			if (tid != m_markTid)
			{
				if (internalCaller && !m_gen1Submitted)
				{
					m_gen1Submitted = true;
					++m_stats.gen1Seen;
					if (m_gameSubmitted)
						++m_stats.gen1BehindGame;
				}
				return r;
			}
			if (internalCaller)
			{
				if (m_pending)
				{
					++m_stats.skippedCaller;
					r.action = SubmitAction::SkipCaller;
				}
				return r;
			}
			m_gameSubmitted = true;
			if (!m_pending)
				return r;

			m_pending = false;
			m_noSubmitInRow = 0;
			++m_stats.frames;

			const uint64_t done = completed();
			if (done == kDeviceRemoved)
				return r;
			if (done >= m_target)
			{
				m_timeoutsInRow = 0;
				return r;
			}
			if (m_timeoutsInRow >= kTimeoutsToPause)
				return r;

			r.action = SubmitAction::Wait;
			r.value = m_target;
			r.generation = m_generation;
			return r;
		}

		WaitOutcome OnWaitDone(double ms, bool reached, uint32_t generation) noexcept
		{
			if (!m_on || generation != m_generation)
				return WaitOutcome::Stale;
			++m_stats.waits;
			m_stats.totalMs += ms;
			m_stats.maxMs = std::max(m_stats.maxMs, ms);
			if (reached)
			{
				m_timeoutsInRow = 0;
				return WaitOutcome::Counted;
			}
			++m_stats.timeouts;
			return ++m_timeoutsInRow == kTimeoutsToPause ? WaitOutcome::Paused : WaitOutcome::Counted;
		}

		// The pair in flight doesn't get an early release (camera cut, M1): what is pending must not hold the game up
		void SkipPair() noexcept { m_pending = false; }

		// P's value goes on counting: a Signal of before may still be queued, and P must not go back
		void Stop() noexcept
		{
			if (m_on)
				++m_generation;
			m_on = false;
			m_pending = false;
			m_signalledLast = false;
			m_marksWithoutRelease = 0;
			m_timeoutsInRow = 0;
			m_noSubmitInRow = 0;
			m_gameSubmitted = true;
			m_gen1Submitted = true;
		}

		// Whether submits on the game's queue still have something to tell before the next mark
		bool Watching() const noexcept { return m_on && (m_pending || !m_gameSubmitted || !m_gen1Submitted); }
		bool On() const noexcept { return m_on; }
		bool Pending() const noexcept { return m_pending; }
		bool PausedByTimeouts() const noexcept { return m_timeoutsInRow >= kTimeoutsToPause; }
		bool NoSubmitFound() const noexcept { return m_noSubmitInRow >= kNoSubmitMarks; }
		uint64_t LastValue() const noexcept { return m_value; }
		const Stats& CurrentStats() const noexcept { return m_stats; }

		bool TakeStats(Stats& out) noexcept
		{
			if (m_stats.frames + m_stats.noSubmit < kStatsFrames)
				return false;
			out = m_stats;
			m_stats = {};
			return true;
		}

	private:
		Stats m_stats{};
		uint64_t m_value = 0;  // Last signalled
		uint64_t m_target = 0; // What the pending submit waits for: the value of the mark before
		uint32_t m_markTid = 0;
		uint32_t m_generation = 0;
		uint32_t m_marksWithoutRelease = 0;
		uint32_t m_timeoutsInRow = 0;
		uint32_t m_noSubmitInRow = 0;
		uint32_t m_looks = 0;
		bool m_on = false;
		bool m_pending = false;
		bool m_signalledLast = false;
		bool m_gameSubmitted = true;
		bool m_gen1Submitted = true;
	};

	// What the menu and M1 say when nothing waits. overlapReason: why the overlap itself isn't running, nullptr if it is.
	inline const char* StatusReason(bool enabled, const char* overlapReason, const Pacer& p) noexcept
	{
		if (!enabled)
			return "off";
		if (overlapReason)
			return overlapReason;
		if (!p.On())
			return "no_early_release";
		if (p.NoSubmitFound())
			return "no_submit";
		if (p.PausedByTimeouts())
			return "paused_timeouts";
		return nullptr;
	}

	// Submits of Streamline's plugins, NVIDIA's NGX, XeFG and the D3D12 runtime aren't the game's. sl.interposer.dll does count as the
	// game: its queue object wraps the game's, so in games that link to it every submit of theirs comes through it, while the plugins
	// (sl.common, sl.dlss_g) use the real queue. In the same way dxgi.dll and d3d12.dll are only internal in the system folder: next to
	// a game they are a mod that wraps the queue (ReShade, OptiScaler).
	inline bool IsInternalModule(std::wstring_view path) noexcept
	{
		const auto lower = [](wchar_t c) noexcept { return (c >= L'A' && c <= L'Z') ? static_cast<wchar_t>(c + 32) : (c == L'/' ? L'\\' : c); };
		const auto endsWith = [&](std::wstring_view s, std::wstring_view tail) noexcept {
			if (s.size() < tail.size())
				return false;
			for (size_t i = 0; i < tail.size(); ++i)
				if (lower(s[s.size() - tail.size() + i]) != tail[i])
					return false;
			return true;
		};
		size_t slash = std::wstring_view::npos;
		for (size_t i = path.size(); i-- > 0;)
			if (lower(path[i]) == L'\\')
			{
				slash = i;
				break;
			}
		const std::wstring_view name = slash == std::wstring_view::npos ? path : path.substr(slash + 1);
		const std::wstring_view dir = slash == std::wstring_view::npos ? std::wstring_view{} : path.substr(0, slash);
		const auto is = [&](std::wstring_view s) noexcept { return name.size() == s.size() && endsWith(name, s); };
		const auto starts = [&](std::wstring_view s) noexcept { return name.size() >= s.size() && endsWith(name.substr(0, s.size()), s); };

		if (is(L"sl.interposer.dll"))
			return false;
		if (starts(L"sl.") || starts(L"nvngx") || starts(L"_nvngx") || starts(L"libxess") || is(L"d3d12core.dll") || is(L"d3d12sdklayers.dll"))
			return true;
		if (is(L"dxgi.dll") || is(L"d3d12.dll"))
			return endsWith(dir, L"\\system32") || endsWith(dir, L"\\syswow64");
		return false;
	}

	// XEFG_OVERLAP_PACING: -1 = unset or not understood, 0 = off, 1 = on
	inline constexpr int ParsePacingEnv(std::wstring_view v) noexcept
	{
		if (v == L"0" || v == L"off" || v == L"OFF" || v == L"false" || v == L"FALSE")
			return 0;
		if (v == L"1" || v == L"on" || v == L"ON" || v == L"true" || v == L"TRUE")
			return 1;
		return -1;
	}

	inline std::string FormatOnJson(uint64_t gameQueue)
	{
		char buf[128]{};
		std::snprintf(buf, sizeof(buf), "overlap_pacing {\"state\":\"on\",\"gameQ\":\"0x%" PRIx64 "\"}", gameQueue);
		return buf;
	}

	inline std::string FormatStateJson(const char* state, const char* reason)
	{
		char buf[128]{};
		std::snprintf(buf, sizeof(buf), "overlap_pacing {\"state\":\"%s\",\"reason\":\"%s\"}", state, reason ? reason : "unknown");
		return buf;
	}

	inline std::string FormatStatsJson(const Stats& s)
	{
		char buf[384]{};
		std::snprintf(buf, sizeof(buf),
			"overlap_pacing_stats {\"frames\":%" PRIu64 ",\"waits\":%" PRIu64 ",\"avg_ms\":%.2f,\"max_ms\":%.2f,\"timeouts\":%" PRIu64
			",\"skipped_caller\":%" PRIu64 ",\"no_submit\":%" PRIu64 ",\"gen1_seen\":%" PRIu64 ",\"gen1_behind_game\":%" PRIu64 "}",
			s.frames, s.waits, s.waits ? s.totalMs / static_cast<double>(s.waits) : 0.0, s.maxMs, s.timeouts,
			s.skippedCaller, s.noSubmit, s.gen1Seen, s.gen1BehindGame);
		return buf;
	}
} // namespace OverlapPacerPolicy
