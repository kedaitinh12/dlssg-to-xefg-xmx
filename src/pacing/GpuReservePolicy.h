#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
// stutter-gated GPU-reserve FPS cap governor.
//
// Unlike naive load-only caps (which cost ~10% FPS even when frames are smooth),
// this governor never acts on GPU utilization alone. It steps the on-screen FPS
// cap down only when the GPU is saturated (>= 95%) AND real-frame times are
// actively spiking (>= 3% spikes), then steps back up with exponential backoff
// if raising the cap brings the stutter back.
//
// Pure C++20, no Win32/PDH dependencies, unit-testable on Windows and Linux.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace Pacing
{
struct GpuReserveInput
{
	double seconds = 0.0;      // steady clock in seconds
	float loadPct = -1.0f;     // busiest GPU engine utilization [0..100], < 0 if unavailable
	float spikeShare = 0.0f;   // fraction [0..1] of recent real frames that spiked
	bool generating = false;   // frame generation is actively producing frames
	bool hold = false;         // freeze decisions (e.g. menu/overlay open)
	float outFps = 0.0f;       // current on-screen FPS (real + generated)
	uint32_t multiplier = 1u;  // on-screen frames per real frame
	uint32_t userCap = 0u;     // player's own on-screen FPS cap (0 = uncapped)
	bool enabled = true;       // governor enabled
};

// Fraction of valid real-frame times that are spikes: strictly above both
// (median * 1.5) and (median + 4.0 ms). Returns 0 if fewer than 10 valid samples.
inline float ComputeSpikeShare(const float* frameMs, size_t count)
{
	constexpr float kSpikeRatio = 1.5f;
	constexpr float kSpikeMs = 4.0f;
	if (!frameMs || count < 10u)
		return 0.0f;

	std::vector<float> valid;
	valid.reserve(count);
	for (size_t i = 0; i < count; ++i)
	{
		if (std::isfinite(frameMs[i]) && frameMs[i] > 0.0f)
			valid.push_back(frameMs[i]);
	}
	if (valid.size() < 10u)
		return 0.0f;

	const size_t n = valid.size();
	std::vector<float> scratch = valid;
	std::nth_element(scratch.begin(), scratch.begin() + static_cast<ptrdiff_t>(n / 2u), scratch.end());
	const float median = scratch[n / 2u];

	size_t spikes = 0u;
	for (float ms : valid)
	{
		if (ms > median * kSpikeRatio && ms > median + kSpikeMs)
			++spikes;
	}
	return static_cast<float>(spikes) / static_cast<float>(n);
}

class GpuReserveGovernor
{
public:
	static constexpr double kSettleS = 5.0;      // settle time after start, multiplier, or userCap change
	static constexpr float kFullLoadPct = 95.0f; // GPU counts as saturated from this load
	static constexpr float kStutterShare = 0.03f;// >= 3% spiking real frames counts as stutter
	static constexpr double kBadS = 3.0;         // saturated + stuttering duration before stepping down
	static constexpr double kUpS = 10.0;         // initial clean duration before stepping up
	static constexpr double kUpMaxS = 80.0;      // exponential backoff ceiling for step-up wait
	static constexpr float kDownFactor = 0.95f;  // -5% per step down
	static constexpr float kUpFactor = 1.03f;    // +3% per normal step up
	static constexpr float kRoomLoadPct = 90.0f; // clear GPU headroom threshold
	static constexpr float kRoomUpMax = 1.10f;   // up to +10% per step when clear headroom exists
	static constexpr float kRoomWaitScale = 0.4f;// faster recovery wait with clear GPU headroom
	static constexpr uint32_t kBaseFloorFps = 30u; // never push base real FPS below this

	// Feeds one telemetry reading (typically ~1 Hz). Returns true if Cap() changed.
	bool Update(const GpuReserveInput& in) noexcept
	{
		const uint32_t before = m_cap;
		const double dt = (m_lastSeconds > 0.0 && std::isfinite(in.seconds))
			? std::clamp(in.seconds - m_lastSeconds, 0.0, 2.0)
			: 0.0;
		if (std::isfinite(in.seconds))
			m_lastSeconds = in.seconds;
		m_loadPct = in.loadPct;
		m_spikeShare = in.spikeShare;

		// Require two consecutive non-generating ticks before releasing so a 1-tick scene cut doesn't clear state.
		if (!in.enabled || in.multiplier < 2u)
			m_stoppedTicks = 2u;
		else if (!in.generating)
			++m_stoppedTicks;
		else
			m_stoppedTicks = 0u;

		if (m_stoppedTicks >= 2u)
		{
			Clear();
			return m_cap != before;
		}

		if (in.multiplier != m_multiplier || in.userCap != m_userCap)
		{
			// An on-screen cap found at one multiplier is invalid at another (e.g. 120 FPS at 2x vs 6x).
			if (in.multiplier != m_multiplier)
			{
				m_cap = 0u;
				m_atFloor = false;
				m_upWaitS = kUpS;
			}
			m_multiplier = in.multiplier;
			m_userCap = in.userCap;
			m_settleUntilS = in.seconds + kSettleS;
			m_badS = 0.0;
			m_goodS = 0.0;
			if (m_cap != 0u && m_userCap != 0u && m_cap >= m_userCap)
				m_cap = 0u;
		}

		if (!in.generating || in.hold || in.seconds < m_settleUntilS)
			return m_cap != before;

		const uint32_t floorCap = kBaseFloorFps * in.multiplier;
		const bool starving = (in.loadPct >= kFullLoadPct) && (in.spikeShare >= kStutterShare);
		if (starving)
		{
			m_badS += dt;
			m_goodS = 0.0;
			if (m_badS >= kBadS)
			{
				m_badS = 0.0;
				if (m_raised)
					m_upWaitS = std::min(m_upWaitS * 2.0, kUpMaxS);
				m_raised = false;

				float from = static_cast<float>(m_cap != 0u ? m_cap : m_userCap);
				if (in.outFps > 1.0f && (from == 0.0f || in.outFps < from))
					from = in.outFps;
				if (from > 0.0f)
				{
					const uint32_t next = static_cast<uint32_t>(std::floor(from * kDownFactor));
					m_atFloor = (next < floorCap);
					if (!m_atFloor || m_cap == 0u || m_cap > floorCap)
						m_cap = std::max(next, floorCap);
					if (m_userCap != 0u && m_cap >= m_userCap)
						m_cap = 0u;
				}
			}
		}
		else if (in.spikeShare < kStutterShare * 0.5f)
		{
			m_goodS += dt;
			m_badS = 0.0;
			m_atFloor = false;
			const bool hasRoom = (in.loadPct > 0.0f && in.loadPct < kRoomLoadPct);
			const double neededGoodS = hasRoom ? (m_upWaitS * kRoomWaitScale) : m_upWaitS;
			if (m_cap != 0u && m_goodS >= neededGoodS)
			{
				m_goodS = 0.0;
				m_raised = true;
				const float factor = hasRoom
					? std::clamp(kFullLoadPct / in.loadPct, kUpFactor, kRoomUpMax)
					: kUpFactor;
				const uint32_t next = std::max(
					m_cap + 1u,
					static_cast<uint32_t>(std::ceil(static_cast<float>(m_cap) * factor)));
				if ((m_userCap != 0u && next >= m_userCap) ||
					(m_userCap == 0u && in.outFps > 1.0f && in.outFps < static_cast<float>(m_cap) * 0.9f))
				{
					m_cap = 0u;
				}
				else
				{
					m_cap = next;
				}
			}
			if (m_cap == 0u)
				m_upWaitS = kUpS;
		}
		else
		{
			m_badS = 0.0;
			m_goodS = 0.0;
		}

		if (m_cap != before)
			++m_changes;
		return m_cap != before;
	}

	// Active reserve cap (on-screen FPS); 0 means governor is not limiting.
	uint32_t Cap() const noexcept { return m_cap; }
	// Effective cap combining the governor's cap with the user's own cap.
	uint32_t InForce(uint32_t userCap) const noexcept
	{
		return (m_cap != 0u && (userCap == 0u || m_cap < userCap)) ? m_cap : userCap;
	}
	bool AtFloor() const noexcept { return m_atFloor; }
	float LoadPct() const noexcept { return m_loadPct; }
	float SpikeShare() const noexcept { return m_spikeShare; }
	double UpWaitSeconds() const noexcept { return m_upWaitS; }
	uint32_t Changes() const noexcept { return m_changes; }

	void Clear() noexcept
	{
		m_cap = 0u;
		m_atFloor = false;
		m_raised = false;
		m_badS = 0.0;
		m_goodS = 0.0;
		m_upWaitS = kUpS;
		m_multiplier = 0u;
	}

private:
	uint32_t m_cap = 0u;
	uint32_t m_multiplier = 0u;
	uint32_t m_userCap = 0u;
	uint32_t m_changes = 0u;
	uint32_t m_stoppedTicks = 0u;
	double m_lastSeconds = 0.0;
	double m_settleUntilS = 0.0;
	double m_badS = 0.0;
	double m_goodS = 0.0;
	double m_upWaitS = kUpS;
	float m_loadPct = -1.0f;
	float m_spikeShare = 0.0f;
	bool m_atFloor = false;
	bool m_raised = false;
};
} // namespace Pacing
