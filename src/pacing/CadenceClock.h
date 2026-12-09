#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace Pacing
{
class CadenceClock
{
public:
	static constexpr double kAsymmetricRatio = 1.3;
	static constexpr uint32_t kSlowRaiseStreak = 2u;
	static constexpr uint32_t kFastLowerStreak = 3u;
	static constexpr double kEmaAlpha = 0.15;
	static constexpr uint32_t kMinStableSamples = 8u;
	static constexpr double kMinFrameMs = 0.5;
	static constexpr double kMaxFrameMs = 250.0;

	void Reset() noexcept
	{
		m_avgFrameMs = 0.0;
		m_targetFrameMs = 0.0;
		m_prevSlowCandidateMs = 0.0;
		m_prevFastCandidateMs = 0.0;
		m_slowStreak = 0u;
		m_fastStreak = 0u;
		m_samples = 0u;
		m_ignoredSamples = 0u;
	}

	void SetFgFactor(uint32_t fgFactor) noexcept
	{
		m_fgFactor = std::max(1u, fgFactor);
	}

	uint32_t FgFactor() const noexcept { return m_fgFactor; }

	// Observes one source-frame duration in milliseconds.
	// Batches that were held or slept by our own pacer must pass batchHeldOrSlept=true
	// so the clock never learns from its own holds.
	void ObserveSourceFrame(double frameTimeMs, bool batchHeldOrSlept = false) noexcept
	{
		if (batchHeldOrSlept || !std::isfinite(frameTimeMs) || frameTimeMs < kMinFrameMs || frameTimeMs > kMaxFrameMs)
		{
			++m_ignoredSamples;
			return;
		}

		if (m_samples == 0u)
		{
			m_avgFrameMs = frameTimeMs;
			m_targetFrameMs = frameTimeMs;
			m_samples = 1u;
			m_slowStreak = 0u;
			m_fastStreak = 0u;
			return;
		}

		const double slowThreshold = m_avgFrameMs * kAsymmetricRatio;
		const double fastThreshold = m_avgFrameMs / kAsymmetricRatio;

		if (frameTimeMs > slowThreshold)
		{
			m_fastStreak = 0u;
			if (m_slowStreak == 0u)
			{
				// First slow frame: hold off updating avg/target to ignore isolated spikes.
				m_prevSlowCandidateMs = frameTimeMs;
				m_slowStreak = 1u;
				return;
			}
			// 2+ consecutive slow frames: raise target immediately to match slower scene.
			++m_slowStreak;
			const double snapped = 0.5 * (m_prevSlowCandidateMs + frameTimeMs);
			m_avgFrameMs = snapped;
			m_targetFrameMs = std::max(m_targetFrameMs, snapped);
			m_prevSlowCandidateMs = frameTimeMs;
			++m_samples;
			return;
		}

		if (frameTimeMs < fastThreshold)
		{
			m_slowStreak = 0u;
			if (m_fastStreak == 0u)
			{
				// First fast frame: hold off updating avg/target to ignore isolated spikes.
				m_prevFastCandidateMs = frameTimeMs;
				m_fastStreak = 1u;
				return;
			}
			if (m_fastStreak == 1u)
			{
				m_prevFastCandidateMs = 0.5 * (m_prevFastCandidateMs + frameTimeMs);
				m_fastStreak = 2u;
				return;
			}
			// 3+ consecutive fast frames: lower target to match faster scene.
			++m_fastStreak;
			const double snapped = (2.0 * m_prevFastCandidateMs + frameTimeMs) / 3.0;
			m_avgFrameMs = snapped;
			m_targetFrameMs = snapped;
			m_prevFastCandidateMs = frameTimeMs;
			++m_samples;
			return;
		}

		// Normal in-band frame: if cancelling a mild 1-frame deviation (e.g. bimodal pair, within 1.8x),
		// pair-average it so bimodal cadences stay centered instead of drifting toward one peak.
		double sampleMs = frameTimeMs;
		if (m_slowStreak == 1u && m_prevSlowCandidateMs <= m_avgFrameMs * 1.8)
			sampleMs = 0.5 * (m_prevSlowCandidateMs + frameTimeMs);
		else if (m_fastStreak == 1u && m_prevFastCandidateMs >= m_avgFrameMs / 1.8)
			sampleMs = 0.5 * (m_prevFastCandidateMs + frameTimeMs);

		m_slowStreak = 0u;
		m_fastStreak = 0u;
		m_avgFrameMs = m_avgFrameMs + kEmaAlpha * (sampleMs - m_avgFrameMs);
		m_targetFrameMs = m_targetFrameMs + kEmaAlpha * (sampleMs - m_targetFrameMs);
		++m_samples;
	}

	double AverageFrameMs() const noexcept { return m_avgFrameMs; }
	double TargetFrameMs() const noexcept { return m_targetFrameMs; }
	double OutputIntervalMs() const noexcept
	{
		return (m_targetFrameMs > 0.0) ? (m_targetFrameMs / static_cast<double>(m_fgFactor)) : 0.0;
	}
	uint32_t SampleCount() const noexcept { return m_samples; }
	uint32_t IgnoredSampleCount() const noexcept { return m_ignoredSamples; }
	bool IsStable() const noexcept
	{
		return m_samples >= kMinStableSamples && m_slowStreak == 0u && m_fastStreak == 0u;
	}

private:
	double m_avgFrameMs = 0.0;
	double m_targetFrameMs = 0.0;
	double m_prevSlowCandidateMs = 0.0;
	double m_prevFastCandidateMs = 0.0;
	uint32_t m_fgFactor = 2u;
	uint32_t m_slowStreak = 0u;
	uint32_t m_fastStreak = 0u;
	uint32_t m_samples = 0u;
	uint32_t m_ignoredSamples = 0u;
};
} // namespace Pacing
