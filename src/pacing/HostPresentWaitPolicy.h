#pragma once
// Adapted from Coldwood1026/OptiScaler (@70676c5, XeFGPacing.h, GPL-3.0)
// and Magpie Experimental 0.7.1 (SAOG0721, XeSSFGPacing.h / XeSSFGCompatibility.h, GPL-3.0).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace Pacing
{
struct HostPresentWaitLayout
{
	uint32_t timeDateStamp = 0u;
	uint32_t sizeOfImage = 0u;

	uint32_t presentThunkRva = 0u;
	uint32_t nativePresentRva = 0u;
	uint32_t pacedCallerRva = 0u;
	uint32_t lastFrameCallerRva = 0u;

	uint32_t schedThunkRva = 0u;
	uint32_t schedFnRva = 0u;
	uint32_t ringSnapshotFnRva = 0u;

	uint32_t timestampThunkRva = 0u;
	uint32_t timestampFnRva = 0u;

	uint32_t limiterEnabledOffset = 0u;
	uint32_t schedEnableOffset = 0u;
	uint32_t burstLimiterField = 0u;
	uint32_t burstGateOffset = 0u;
	uint32_t ringOffset = 0u;
	uint32_t ringMeasuredOffset = 0u;

	std::array<uint8_t, 16> presentThunkExpected{};
	std::array<uint8_t, 16> schedThunkExpected{};
	std::array<uint8_t, 16> timestampThunkExpected{};

	std::array<std::array<uint8_t, 16>, 4> nativePrologues{};
};

// Pinned libxess_fg.dll 1.3.1.78 (XeSS SDK 3.0.2) thunk and native function table.
inline constexpr HostPresentWaitLayout kLayoutFg13178 = {
	0x69CB0F4Du, // TimeDateStamp
	0x015ED000u, // SizeOfImage

	0x25C0u,     // presentThunkRva
	0x21F730u,   // nativePresentRva
	0x2202EDu,   // pacedCallerRva
	0x220467u,   // lastFrameCallerRva

	0x3100u,     // schedThunkRva
	0x21EE30u,   // schedFnRva
	0x224CF0u,   // ringSnapshotFnRva

	0x3430u,     // timestampThunkRva
	0x224B30u,   // timestampFnRva

	0x340u,      // limiterEnabledOffset
	0x341u,      // schedEnableOffset
	0x28u,       // burstLimiterField
	0xC0u,       // burstGateOffset
	0x168u,      // ringOffset
	0x1B8u,      // ringMeasuredOffset

	// Present thunk (0x25C0): jmp +0x21D16B; int3 x11
	{ 0xE9, 0x6B, 0xD1, 0x21, 0x00, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC },
	// Sched thunk (0x3100): jmp +0x21BD2B; int3 x11
	{ 0xE9, 0x2B, 0xBD, 0x21, 0x00, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC },
	// Timestamp thunk (0x3430): jmp +0x2216FB; int3 x11
	{ 0xE9, 0xFB, 0x16, 0x22, 0x00, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC },

	// Expected first 16 bytes of: NativePresent, SchedFn, TimestampFn, RingSnapshotFn
	{ {
		{ 0x4C, 0x89, 0x4C, 0x24, 0x20, 0x55, 0x53, 0x56, 0x57, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41 },
		{ 0x48, 0x89, 0x5C, 0x24, 0x08, 0x48, 0x89, 0x6C, 0x24, 0x18, 0x48, 0x89, 0x74, 0x24, 0x20, 0x57 },
		{ 0x48, 0x89, 0x5C, 0x24, 0x08, 0x48, 0x89, 0x7C, 0x24, 0x10, 0x41, 0x56, 0x48, 0x83, 0xEC, 0x20 },
		{ 0x48, 0x89, 0x5C, 0x24, 0x08, 0x48, 0x89, 0x6C, 0x24, 0x18, 0x56, 0x57, 0x41, 0x54, 0x41, 0x56 },
	} },
};

// Pinned libxess_fg.dll 1.3.4.95 thunk and native function table. Verified by disassembly: each thunk is the only
// 16-byte jmp to its native function in .text, the four native prologues are byte-identical to 1.3.1.78, and every
// context / burst offset is unchanged (0x340/0x341 limiter and scheduler flags read by the helper at 0x21C060,
// ring at +0x168 with its measured float at +0x1B8 read by 0x222010, burst = arg5 - 0x38, count at +8, limiter
// field at +0x28, gate at +0xC0). The paced and last-frame callers return to 0x21D616 / 0x21D798.
inline constexpr HostPresentWaitLayout kLayoutFg13495 = {
	0x6A95ED0Fu, // TimeDateStamp
	0x015D7000u, // SizeOfImage

	0x2600u,     // presentThunkRva
	0x21CA50u,   // nativePresentRva
	0x21D616u,   // pacedCallerRva
	0x21D798u,   // lastFrameCallerRva

	0x3160u,     // schedThunkRva
	0x21C150u,   // schedFnRva
	0x222040u,   // ringSnapshotFnRva

	0x34B0u,     // timestampThunkRva
	0x221E80u,   // timestampFnRva

	0x340u,      // limiterEnabledOffset
	0x341u,      // schedEnableOffset
	0x28u,       // burstLimiterField
	0xC0u,       // burstGateOffset
	0x168u,      // ringOffset
	0x1B8u,      // ringMeasuredOffset

	// Present thunk (0x2600): jmp +0x21A44B; int3 x11
	{ 0xE9, 0x4B, 0xA4, 0x21, 0x00, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC },
	// Sched thunk (0x3160): jmp +0x218FEB; int3 x11
	{ 0xE9, 0xEB, 0x8F, 0x21, 0x00, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC },
	// Timestamp thunk (0x34B0): jmp +0x21E9CB; int3 x11
	{ 0xE9, 0xCB, 0xE9, 0x21, 0x00, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC },

	// Expected first 16 bytes of: NativePresent, SchedFn, TimestampFn, RingSnapshotFn (same as 1.3.1.78)
	kLayoutFg13178.nativePrologues,
};

inline constexpr const HostPresentWaitLayout* FindHostPresentWaitLayout(
	uint32_t timeDateStamp, uint32_t sizeOfImage) noexcept
{
	if (timeDateStamp == kLayoutFg13178.timeDateStamp && sizeOfImage == kLayoutFg13178.sizeOfImage)
		return &kLayoutFg13178;
	if (timeDateStamp == kLayoutFg13495.timeDateStamp && sizeOfImage == kLayoutFg13495.sizeOfImage)
		return &kLayoutFg13495;
	return nullptr;
}

// Encodes a 16-byte x64 absolute indirect jump:
//   FF 25 00 00 00 00  jmp qword ptr [rip+0]
//   <8-byte target>
//   CC CC
inline std::array<uint8_t, 16> BuildAbsoluteJump16(uintptr_t target) noexcept
{
	std::array<uint8_t, 16> bytes{};
	bytes.fill(0xCCu);
	bytes[0] = 0xFFu;
	bytes[1] = 0x25u;
	bytes[2] = 0x00u;
	bytes[3] = 0x00u;
	bytes[4] = 0x00u;
	bytes[5] = 0x00u;
	const uint64_t addr = static_cast<uint64_t>(target);
	std::memcpy(bytes.data() + 6, &addr, sizeof(addr));
	return bytes;
}

struct WaitPlan
{
	int64_t targetNs = 0;
	int64_t waitNs = 0;
	int64_t stepNs = 0;
	int64_t periodNs = 0;
	bool active = false;
	bool late = false;
	bool meteredSkip = false;
};

struct OutputIntervalStats
{
	size_t count = 0;
	double p50Ms = 0.0;
	double p95Ms = 0.0;
	double p99Ms = 0.0;
	double stdDevMs = 0.0;
};

// XeFG makes the frames after a picture only once the last frame before it was shown. Where making the first of them takes longer than one
// frame's share of the time, an even pace therefore holds the game back: its picture waits for that last frame, comes later, and the pace, which
// goes by the time between the pictures, gets slower with it, down to that time for every single frame. (On a software renderer 4x went from 290
// ms a picture to 760.) So the frames follow each other a little quicker as long as the game's next picture is ready before the last of them was
// shown. That leaves a longer gap before the next picture's first frame, which is there anyway.
class HoldBack
{
public:
	// The first frame that leads to a picture is shown. held: the picture had been waiting for the last frame before it
	void Next(bool held) noexcept { share = held ? std::max(share * kQuicker, kLeast) : std::min(share + kSlower, 1.0); }
	double Share() const noexcept { return share; } // of the even step from one frame to the next

private:
	static constexpr double kQuicker = 0.97, kSlower = 0.002; // held back now and then, for one picture in fifteen
	static constexpr double kLeast = 0.5;
	double share = 1.0;
};

// Pure, thread-owned scheduler core for HostPresentWait (unit-testable without Win32).
class HostWaitScheduler
{
public:
	static constexpr int32_t kSampleCount = 15;
	static constexpr int64_t kSpinMarginNs = 400000;        // 400 us final spin window
	static constexpr uint32_t kTimerWaitSafetyMarginMs = 250u;
	static constexpr uint32_t kTimerWaitMinMs = 50u;
	static constexpr uint32_t kTimerWaitMaxMs = 5000u;

	static uint32_t ComputeBoundedTimerWaitMs(int64_t sleep100ns) noexcept
	{
		if (sleep100ns <= 0)
			return kTimerWaitMinMs;
		const uint64_t sleepMs = static_cast<uint64_t>((sleep100ns + 9999) / 10000);
		const uint64_t bounded = sleepMs + kTimerWaitSafetyMarginMs;
		if (bounded < kTimerWaitMinMs)
			return kTimerWaitMinMs;
		if (bounded > kTimerWaitMaxMs)
			return kTimerWaitMaxMs;
		return static_cast<uint32_t>(bounded);
	}
	static constexpr int64_t kIdleResetNs = 500000000;      // 500 ms gap resets state
	static constexpr int64_t kMaxValidPeriodNs = 500000000; // ignore > 500 ms stalls
	static constexpr uint32_t kMaxCatchupSlots = 3u;

	void Reset() noexcept
	{
		m_lastBurstNs = 0;
		m_periodNs = 0;
		m_stepNs = 0;
		m_targetNs = 0;
		m_samples.fill(0);
		m_sampleCount = 0;
		m_samplePos = 0;
		m_burstCatchupCount = 0;
		m_lastTsDeadlineNs = 0;
		m_burstTsStepNs = 0;
		m_lastTsIndex = 0;
		m_lastTsCountPlus1 = 0;
	}

	void PushPeriod(int64_t periodNs) noexcept
	{
		if (periodNs <= 0 || periodNs > kMaxValidPeriodNs)
			return;

		m_samples[static_cast<size_t>(m_samplePos)] = periodNs;
		m_samplePos = (m_samplePos + 1) % kSampleCount;
		if (m_sampleCount < kSampleCount)
			++m_sampleCount;

		std::array<int64_t, kSampleCount> sorted{};
		for (int32_t i = 0; i < m_sampleCount; ++i)
			sorted[static_cast<size_t>(i)] = m_samples[static_cast<size_t>(i)];

		for (int32_t i = 1; i < m_sampleCount; ++i)
		{
			const int64_t key = sorted[static_cast<size_t>(i)];
			int32_t j = i - 1;
			while (j >= 0 && sorted[static_cast<size_t>(j)] > key)
			{
				sorted[static_cast<size_t>(j + 1)] = sorted[static_cast<size_t>(j)];
				--j;
			}
			sorted[static_cast<size_t>(j + 1)] = key;
		}
		m_periodNs = sorted[static_cast<size_t>(m_sampleCount / 2)];
	}

	// Records input burst arrival at index <= 1. Late/slept frames must pass skipPeriodSample=true
	// so our own pacing wait or stall never pollutes the period median.
	void NoteFrame(uint64_t index, uint64_t count, int64_t nowNs, bool skipPeriodSample = false) noexcept
	{
		if (index > 1)
			return;

		if (m_lastBurstNs > 0 && nowNs > m_lastBurstNs && !skipPeriodSample)
		{
			const int64_t deltaNs = nowNs - m_lastBurstNs;
			if (deltaNs >= kIdleResetNs)
				Reset();
			else
				PushPeriod(deltaNs);
		}
		m_lastBurstNs = nowNs;

		if (m_periodNs > 0 && count > 0)
			m_stepNs = Shared(m_periodNs / static_cast<int64_t>(count + 1));
	}

	// HoldBack's share of the even step
	void SetShare(double share) noexcept { m_share = share; }

	// Computes the wait plan for frame `index` (1..count) of a burst with `count` generated frames
	// (multiplier = count + 1).
	WaitPlan PlanWait(uint64_t index, uint64_t count, int64_t nowNs, bool nvMetered) noexcept
	{
		WaitPlan plan{};
		const int64_t multiplier = static_cast<int64_t>(count) + 1;
		if (multiplier <= 2)
			return plan; // 2x lets XeFG pace natively.

		NoteFrame(index, count, nowNs, false);

		plan.periodNs = m_periodNs;
		plan.stepNs = m_stepNs;
		if (m_periodNs <= 0 || m_stepNs <= 0)
			return plan;

		plan.active = true;

		// When NVIDIA driver flip metering is active, only gate the first frame of the batch
		// and let display hardware time all remaining flips in the batch.
		if (nvMetered && index > 1)
		{
			plan.meteredSkip = true;
			plan.targetNs = nowNs;
			plan.waitNs = 0;
			return plan;
		}

		if (index <= 1)
		{
			// Re-anchor every burst on native arrival: no carried timing debt from previous burst.
			m_targetNs = nowNs + m_stepNs;
			m_burstCatchupCount = 0u;
		}
		else
		{
			m_targetNs += m_stepNs;
		}

		const int64_t latestNs = nowNs + m_periodNs;
		if (m_targetNs > latestNs)
			m_targetNs = latestNs;

		plan.targetNs = m_targetNs;
		if (m_targetNs <= nowNs)
		{
			// Expired slot: do not roll debt forward; cap catch-up to at most 3 late slots.
			plan.late = true;
			plan.waitNs = 0;
			if (m_burstCatchupCount < kMaxCatchupSlots)
				++m_burstCatchupCount;
			else
				m_targetNs = nowNs;
			return plan;
		}

		plan.waitNs = m_targetNs - nowNs;
		return plan;
	}

	// Restores median step in XeFG's SDK timestamp domain for 3x..6x (countPlus1 in [3, 6]).
	// Returns the adjusted deadline, or `nativeOutNs` unchanged if parameters are out of range.
	int64_t ComputeTimestampDeadline(
		int64_t nativeOutNs,
		int64_t medianNs,
		float ringMeasuredMs,
		uint32_t index,
		uint32_t countPlus1) noexcept
	{
		if (index == 0u || countPlus1 < 3u || countPlus1 > 6u || index >= countPlus1)
			return nativeOutNs;

		const int64_t even = medianNs / static_cast<int64_t>(countPlus1), unit = Shared(even);
		if (unit <= 0)
			return nativeOutNs;

		const bool fresh =
			(m_lastTsIndex == 0u) ||
			(index == 1u) ||
			(index <= m_lastTsIndex) ||
			(countPlus1 != m_lastTsCountPlus1);

		if (fresh)
		{
			int64_t nativeUnit = even;
			if (ringMeasuredMs > 0.0f)
			{
				float clampedMs = ringMeasuredMs;
				if (!(clampedMs >= 0.125f) || clampedMs > 500.0f)
					clampedMs = 500.0f;
				const int64_t clampedUnit =
					static_cast<int64_t>(static_cast<double>(clampedMs) * 1000000.0) / static_cast<int64_t>(countPlus1);
				if (clampedUnit < nativeUnit)
					nativeUnit = clampedUnit;
			}
			m_lastTsDeadlineNs = nativeOutNs + static_cast<int64_t>(index) * (unit - nativeUnit);
			m_burstTsStepNs = unit;
		}
		else
		{
			m_lastTsDeadlineNs += static_cast<int64_t>(index - m_lastTsIndex) * m_burstTsStepNs;
		}

		m_lastTsIndex = index;
		m_lastTsCountPlus1 = countPlus1;
		return m_lastTsDeadlineNs;
	}

	int64_t PeriodNs() const noexcept { return m_periodNs; }
	int64_t StepNs() const noexcept { return m_stepNs; }
	uint32_t BurstCatchupCount() const noexcept { return m_burstCatchupCount; }

private:
	int64_t Shared(int64_t step) const noexcept { return m_share >= 1.0 ? step : static_cast<int64_t>(static_cast<double>(step) * m_share); }

	double m_share = 1.0;
	int64_t m_lastBurstNs = 0;
	int64_t m_periodNs = 0;
	int64_t m_stepNs = 0;
	int64_t m_targetNs = 0;
	std::array<int64_t, kSampleCount> m_samples{};
	int32_t m_sampleCount = 0;
	int32_t m_samplePos = 0;
	uint32_t m_burstCatchupCount = 0;

	int64_t m_lastTsDeadlineNs = 0;
	int64_t m_burstTsStepNs = 0;
	uint32_t m_lastTsIndex = 0;
	uint32_t m_lastTsCountPlus1 = 0;
};

// Computes p50/p95/p99 and standard deviation in milliseconds from sorted or unsorted nanosecond timestamps.
inline OutputIntervalStats ComputeOutputIntervalStats(const int64_t* timestampsNs, size_t count) noexcept
{
	OutputIntervalStats stats{};
	if (!timestampsNs || count < 2)
		return stats;

	constexpr size_t kMaxSamples = 512;
	const size_t n = std::min(count, kMaxSamples);
	std::array<int64_t, kMaxSamples> sorted{};
	for (size_t i = 0; i < n; ++i)
		sorted[i] = timestampsNs[i];
	std::sort(sorted.begin(), sorted.begin() + static_cast<ptrdiff_t>(n));

	const size_t intervalCount = n - 1;
	std::array<double, kMaxSamples> intervalsMs{};
	double sum = 0.0;
	for (size_t i = 0; i < intervalCount; ++i)
	{
		const double ms = static_cast<double>(sorted[i + 1] - sorted[i]) / 1e6;
		intervalsMs[i] = ms;
		sum += ms;
	}
	const double mean = sum / static_cast<double>(intervalCount);
	double sqSum = 0.0;
	for (size_t i = 0; i < intervalCount; ++i)
	{
		const double d = intervalsMs[i] - mean;
		sqSum += d * d;
	}
	std::sort(intervalsMs.begin(), intervalsMs.begin() + static_cast<ptrdiff_t>(intervalCount));
	const auto pct = [&](size_t p) noexcept -> double {
		const size_t idx = ((intervalCount - 1) * p) / 100;
		return intervalsMs[idx];
	};

	stats.count = intervalCount;
	stats.p50Ms = pct(50);
	stats.p95Ms = pct(95);
	stats.p99Ms = pct(99);
	stats.stdDevMs = std::sqrt(sqSum / static_cast<double>(intervalCount));
	return stats;
}

enum class StuckWatchEvent : uint8_t
{
	None = 0,
	Stuck = 1,
	Recovered = 2,
};

struct StuckWatch
{
	static constexpr uint32_t kMinPresentsPerWindow = 60u;
	static constexpr uint32_t kStuckWindowsThreshold = 3u;

	uint32_t consecutiveStuckWindows = 0u;
	bool stuckActive = false;

	StuckWatchEvent Feed(bool fgEnabled, uint32_t numInterpolated, uint64_t presentDelta, uint64_t executeDelta) noexcept
	{
		if (!fgEnabled || numInterpolated < 1u)
		{
			consecutiveStuckWindows = 0u;
			stuckActive = false;
			return StuckWatchEvent::None;
		}
		if (executeDelta > 0u)
		{
			consecutiveStuckWindows = 0u;
			if (stuckActive)
			{
				stuckActive = false;
				return StuckWatchEvent::Recovered;
			}
			return StuckWatchEvent::None;
		}
		if (presentDelta >= kMinPresentsPerWindow)
		{
			if (consecutiveStuckWindows < kStuckWindowsThreshold)
				++consecutiveStuckWindows;
			if (!stuckActive && consecutiveStuckWindows >= kStuckWindowsThreshold)
			{
				stuckActive = true;
				return StuckWatchEvent::Stuck;
			}
		}
		return StuckWatchEvent::None;
	}
};
} // namespace Pacing
