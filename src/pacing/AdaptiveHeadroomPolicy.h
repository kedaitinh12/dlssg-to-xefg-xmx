#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
// pure C++20 per-K zero-mean baseline compensation and asymmetric slew-rate
// queue-headroom controller for adaptive multi-frame generation (K = 2..6).
//
// No Win32, DXGI, or vendor SDK dependencies so it compiles and tests cleanly
// on both Windows and Linux.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace Pacing
{
enum class HeadroomMode : uint8_t
{
	Off = 0,
	Auto = 1,
	Conservative = 2,
	Aggressive = 3,
};

struct HeadroomSample
{
	// Measured proxy/queue latency before adding controller sleep (ms).
	double origProxyMs = 0.0;
	// Base (uninterpolated) frame interval (ms); <= 0 when unavailable.
	double baseDtMs = 0.0;
	// Active FG multiplier (2..6 for adaptive MFG, 0/1 if fixed/unknown).
	int adaptK = 0;
	// True when GPU utilization telemetry is trusted and fresh.
	bool gpuTrusted = false;
	// GPU utilization percentage in [0, 100], meaningful only when gpuTrusted is true.
	float gpuUtilPct = 0.0f;
	// CPU jitter estimate (ms) added proportionally to the target headroom.
	double cpuJitterMs = 0.0;
	// True when a native driver limiter (e.g. Anti-Lag 2 / Reflex) owns latency pacing.
	bool nativeLimiterActive = false;
};

struct HeadroomDecision
{
	// Recommended post-Present sleep duration (ms). Always 0.0 when Off or yielded.
	double sleepMs = 0.0;
	// Per-K centered effective proxy latency (ms) used for control.
	double effProxyMs = 0.0;
	// Current target proxy headroom (ms).
	double targetProxyMs = 0.0;
	// True when the controller yielded cleanly to a native limiter.
	bool yieldedToNative = false;
	// True when this sample was rejected as a loading/PSO stall outlier.
	bool outlierDecayed = false;
	// True when GPU starvation or repeated underflow triggered fast backoff.
	bool backoffTriggered = false;
};

class AdaptiveHeadroomController
{
public:
	static constexpr int kMinAdaptK = 2;
	static constexpr int kMaxAdaptK = 6;
	static constexpr uint64_t kStaleResetTicks = 60u;
	static constexpr uint64_t kRecencyWindowFrames = 24u;
	static constexpr double kMaxValidProxyMs = 45.0;
	static constexpr double kMaxValidBaseDtMs = 80.0;
	static constexpr double kHardStallMs = 80.0;
	static constexpr double kKDeltaClampMs = 1.50;
	static constexpr double kMaxSleepMs = 12.0;

	void Reset() noexcept
	{
		m_emaByK.fill(0.0);
		m_seenTickByK.fill(0u);
		m_adaptTick = 0u;
		m_autoBaseMs = 2.20;
		m_autoTightenScore = 0;
		m_stableFrames = 0;
		m_underflowStreak = 0;
		m_sleepMs = 0.0;
		m_emaPeriodMs = 0.0;
		m_targetProxyMs = 2.20;
	}

	void SetMode(HeadroomMode mode) noexcept
	{
		if (m_mode != mode)
		{
			m_mode = mode;
			if (mode == HeadroomMode::Off)
			{
				m_sleepMs = 0.0;
				m_stableFrames = 0;
				m_underflowStreak = 0;
			}
		}
	}

	HeadroomMode Mode() const noexcept { return m_mode; }
	double SleepMs() const noexcept { return m_sleepMs; }
	double TargetProxyMs() const noexcept { return m_targetProxyMs; }
	double AutoBaseMs() const noexcept { return m_autoBaseMs; }
	int AutoTightenScore() const noexcept { return m_autoTightenScore; }
	int UnderflowStreak() const noexcept { return m_underflowStreak; }
	uint64_t AdaptTick() const noexcept { return m_adaptTick; }

	// Returns the current recency-weighted centered proxy latency for `adaptK`
	// without mutating state (for diagnostics/telemetry).
	double PeekCenteredProxyMs(double origProxyMs, int adaptK) const noexcept
	{
		if (!std::isfinite(origProxyMs) || adaptK < kMinAdaptK || adaptK > kMaxAdaptK)
			return origProxyMs;
		double weightedSum = 0.0;
		double weightTotal = 0.0;
		int activeCount = 0;
		for (int k = kMinAdaptK; k <= kMaxAdaptK; ++k)
		{
			const size_t idx = static_cast<size_t>(k);
			if (m_seenTickByK[idx] == 0u || m_seenTickByK[idx] > m_adaptTick)
				continue;
			const uint64_t age = m_adaptTick - m_seenTickByK[idx];
			if (age <= kRecencyWindowFrames)
			{
				const double w = static_cast<double>(kRecencyWindowFrames + 1u - age) /
					static_cast<double>(kRecencyWindowFrames + 1u);
				weightedSum += m_emaByK[idx] * w;
				weightTotal += w;
				++activeCount;
			}
		}
		if (activeCount < 2 || weightTotal <= 0.0)
			return origProxyMs;
		const double meanActiveK = weightedSum / weightTotal;
		const double kDeltaMs = std::clamp(m_emaByK[static_cast<size_t>(adaptK)] - meanActiveK,
			-kKDeltaClampMs, kKDeltaClampMs);
		return std::clamp(origProxyMs - kDeltaMs, 0.0, kMaxValidProxyMs);
	}

	HeadroomDecision Update(const HeadroomSample& sample) noexcept
	{
		HeadroomDecision out{};
		if (m_mode == HeadroomMode::Off)
		{
			m_sleepMs = 0.0;
			out.targetProxyMs = m_targetProxyMs;
			return out;
		}

		if (sample.nativeLimiterActive)
		{
			// Yield cleanly whenever a native driver limiter owns latency pacing.
			m_sleepMs = 0.0;
			m_stableFrames = 0;
			m_underflowStreak = 0;
			out.yieldedToNative = true;
			out.effProxyMs = sample.origProxyMs;
			out.targetProxyMs = m_targetProxyMs;
			return out;
		}

		const double origProxyMs = std::isfinite(sample.origProxyMs) ? sample.origProxyMs : -1.0;
		const double baseDtMs = std::isfinite(sample.baseDtMs) ? sample.baseDtMs : -1.0;
		const double cpuJitterMs = (std::isfinite(sample.cpuJitterMs) && sample.cpuJitterMs > 0.0)
			? sample.cpuJitterMs : 0.0;

		const bool gpuStarving = sample.gpuTrusted &&
			(sample.gpuUtilPct < ((m_mode == HeadroomMode::Auto) ? 82.0f : 80.0f));
		const bool gpuHasRoom = sample.gpuTrusted &&
			(sample.gpuUtilPct < ((m_mode == HeadroomMode::Auto) ? 88.0f : 86.0f));
		const bool validSample =
			(origProxyMs >= 0.0 && origProxyMs <= kMaxValidProxyMs) &&
			(baseDtMs <= 0.0 || baseDtMs <= kMaxValidBaseDtMs);

		// Per-K zero-mean baseline compensation for adaptive MFG (K = 2..6).
		const bool isAdaptK = (sample.adaptK >= kMinAdaptK && sample.adaptK <= kMaxAdaptK);
		double effProxyMs = origProxyMs;
		if (isAdaptK && validSample)
		{
			const uint64_t tick = ++m_adaptTick;
			const size_t idx = static_cast<size_t>(sample.adaptK);
			if (m_seenTickByK[idx] == 0u || (tick - m_seenTickByK[idx]) > kStaleResetTicks)
				m_emaByK[idx] = origProxyMs;
			else
				m_emaByK[idx] = m_emaByK[idx] * 0.85 + origProxyMs * 0.15;
			m_seenTickByK[idx] = tick;

			effProxyMs = PeekCenteredProxyMs(origProxyMs, sample.adaptK);
		}

		// Target headroom selection.
		if (m_mode == HeadroomMode::Conservative)
		{
			m_targetProxyMs = std::clamp(2.10 + 0.75 * cpuJitterMs, 2.10, 4.00);
		}
		else if (m_mode == HeadroomMode::Aggressive)
		{
			m_targetProxyMs = std::clamp(1.20 + 0.60 * cpuJitterMs, 1.20, 3.20);
		}
		else
		{
			const bool autoUnderflow = isAdaptK
				? (origProxyMs < 0.50 || m_underflowStreak >= 2)
				: (origProxyMs < 1.00);
			if (!validSample)
			{
				m_autoTightenScore = 0;
			}
			else if (autoUnderflow || gpuStarving)
			{
				m_autoTightenScore = 0;
				m_autoBaseMs = std::min(3.50, m_autoBaseMs + 0.35);
			}
			else if (!gpuHasRoom && effProxyMs >= m_autoBaseMs + 0.30 && origProxyMs <= kMaxValidProxyMs)
			{
				if (m_autoTightenScore < 60)
					++m_autoTightenScore;
				if (m_autoTightenScore >= 24)
					m_autoBaseMs = std::max(1.75, m_autoBaseMs - 0.025);
			}
			m_targetProxyMs = std::clamp(m_autoBaseMs + 0.85 * cpuJitterMs, 1.75, 4.50);
		}

		// Asymmetric slew-rate PI update with stall and underflow guards.
		if (!validSample)
		{
			m_stableFrames = 0;
			m_underflowStreak = 0;
			m_sleepMs = (baseDtMs > kHardStallMs || origProxyMs > kHardStallMs)
				? 0.0
				: (m_sleepMs * 0.50);
			out.outlierDecayed = true;
		}
		else
		{
			if (m_stableFrames < 30)
				++m_stableFrames;
			const bool warmupDone = (m_mode != HeadroomMode::Auto) || (m_stableFrames >= 6);
			const double deadband = (m_mode == HeadroomMode::Auto) ? 0.20 : 0.15;
			const double errMs = effProxyMs - m_targetProxyMs;

			if (origProxyMs < 0.50)
			{
				if (m_underflowStreak < 10)
					++m_underflowStreak;
			}
			else
			{
				m_underflowStreak = 0;
			}

			if (gpuStarving)
			{
				out.backoffTriggered = (m_sleepMs > 0.50);
				const double dropMs = std::max(1.50, (84.0 - static_cast<double>(sample.gpuUtilPct)) * 0.28);
				m_sleepMs = std::max(0.0, m_sleepMs - dropMs);
			}
			else if (m_underflowStreak >= 2)
			{
				out.backoffTriggered = (m_sleepMs > 0.50);
				m_sleepMs = std::max(0.0, m_sleepMs * 0.50 - 1.50);
			}
			else if ((!isAdaptK && origProxyMs < 0.85) || (isAdaptK && origProxyMs < 0.50))
			{
				out.backoffTriggered = (m_sleepMs > 0.50);
				const double dropMs = std::max(1.25, (m_targetProxyMs - origProxyMs) * 1.50);
				m_sleepMs = std::max(0.0, m_sleepMs - dropMs);
			}
			else if (m_mode != HeadroomMode::Aggressive && m_emaPeriodMs >= 4.0 && baseDtMs > m_emaPeriodMs * 1.35)
			{
				m_sleepMs *= 0.75;
			}
			else if (errMs < -deadband)
			{
				m_sleepMs = std::max(0.0, m_sleepMs + std::max(errMs * 0.85, -3.00));
			}
			else if (warmupDone && errMs > deadband && !gpuHasRoom)
			{
				const double maxUp = (m_mode == HeadroomMode::Aggressive) ? 0.85
					: ((m_mode == HeadroomMode::Auto) ? 0.55 : 0.45);
				m_sleepMs += std::min(errMs * 0.22, maxUp);
			}

			if (baseDtMs > 0.0)
			{
				const double maxFrac = (m_mode == HeadroomMode::Aggressive) ? 0.72
					: ((m_mode == HeadroomMode::Auto) ? 0.62 : 0.54);
				m_sleepMs = std::min(m_sleepMs, baseDtMs * maxFrac);
				m_emaPeriodMs = (m_emaPeriodMs <= 0.0)
					? baseDtMs
					: (m_emaPeriodMs * 0.90 + baseDtMs * 0.10);
			}
			m_sleepMs = std::clamp(m_sleepMs, 0.0, kMaxSleepMs);
		}

		out.sleepMs = m_sleepMs;
		out.effProxyMs = effProxyMs;
		out.targetProxyMs = m_targetProxyMs;
		return out;
	}

private:
	HeadroomMode m_mode = HeadroomMode::Auto;
	std::array<double, kMaxAdaptK + 1> m_emaByK{};
	std::array<uint64_t, kMaxAdaptK + 1> m_seenTickByK{};
	uint64_t m_adaptTick = 0u;
	double m_autoBaseMs = 2.20;
	int m_autoTightenScore = 0;
	int m_stableFrames = 0;
	int m_underflowStreak = 0;
	double m_sleepMs = 0.0;
	double m_emaPeriodMs = 0.0;
	double m_targetProxyMs = 2.20;
};
} // namespace Pacing
