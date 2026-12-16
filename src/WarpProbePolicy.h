#pragma once

// Frame Warp D0 (v17r104) log-only calibration & lag probe policy.
// Pure C++20 header (no Windows headers) so Linux unit tests and syntax checks cover all math and state transitions.
// AxisCalibrator ported from skuza-oss/vodka (crates/larp-gpu/src/framewarp.rs, GPL-3.0, originally
// chasmlol/reflex2-framewarp-reshade).

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>

namespace warp_probe
{

constexpr std::size_t kCalWindow = 15;
constexpr std::size_t kCalMinSamples = 8;
constexpr int kTrustMost = 24;
constexpr int kTrustOn = 10;
constexpr int kTrustCut = 3;

constexpr double kCameraJumpThresholdRad = 0.61;     // ~35 deg/frame (matches Vodka framewarp.rs)
constexpr double kAutoTurnAngleThresholdRad = 0.01;  // ~0.57 deg/frame with zero mouse input

constexpr std::size_t kLagHistory = 32;
constexpr int kLagMaxFrames = 6;
constexpr std::size_t kLagMinPairs = 8;
constexpr double kLagMinCorrelation = 0.35;

constexpr uint64_t kDefaultLogIntervalMs = 5000ull;

inline bool ParseBoolEnv(std::string_view raw) noexcept
{
	std::size_t first = 0;
	while (first < raw.size() && std::isspace(static_cast<unsigned char>(raw[first])))
		++first;
	std::size_t last = raw.size();
	while (last > first && std::isspace(static_cast<unsigned char>(raw[last - 1])))
		--last;
	const std::string_view trimmed = raw.substr(first, last - first);
	if (trimmed.empty())
		return false;

	auto eqIgnoreCase = [&](std::string_view target) noexcept -> bool {
		if (trimmed.size() != target.size())
			return false;
		for (std::size_t i = 0; i < trimmed.size(); ++i)
		{
			if (std::tolower(static_cast<unsigned char>(trimmed[i])) !=
				std::tolower(static_cast<unsigned char>(target[i])))
				return false;
		}
		return true;
	};

	return trimmed == "1" || eqIgnoreCase("true") || eqIgnoreCase("yes") || eqIgnoreCase("on");
}

// Median-window online axis calibrator with trust gate and smoothstep weight easing.
// Learns signed radians per input unit (automatically captures axis sign & Y-invert).
class AxisCalibrator
{
public:
	explicit AxisCalibrator(double minDelta = 6.0, double maxDelta = 4000.0, double minAbsPerUnit = 2e-5) noexcept
		: m_minDelta(minDelta)
		, m_maxDelta(maxDelta)
		, m_minAbsPerUnit(minAbsPerUnit)
	{
	}

	bool IsTrusted() const noexcept { return m_known && m_trust >= kTrustOn; }
	bool IsKnown() const noexcept { return m_known; }
	double PerUnit() const noexcept { return IsTrusted() ? m_perUnit : 0.0; }
	double RawPerUnit() const noexcept { return m_known ? m_perUnit : 0.0; }
	int Trust() const noexcept { return m_trust; }
	double Eased() const noexcept { return m_eased; }
	std::size_t WindowCount() const noexcept { return m_count; }
	uint64_t TotalSamples() const noexcept { return m_totalSamples; }
	uint64_t AutoTurns() const noexcept { return m_autoTurns; }

	double WeightedScale() const noexcept
	{
		if (!m_known)
			return 0.0;
		return m_perUnit * m_eased;
	}

	void Reset() noexcept
	{
		m_perUnit = 0.0;
		m_known = false;
		m_window.fill(0.0);
		m_count = 0;
		m_next = 0;
		m_trust = 0;
		m_eased = 0.0;
	}

	void ObserveMouse(double delta, double angle, double scale, double oldScale) noexcept
	{
		if ((delta != 0.0 || m_known) && std::isfinite(scale) && std::abs(scale) >= m_minAbsPerUnit &&
			(!m_known || std::abs(scale - oldScale) > 0.04 * std::abs(oldScale)))
		{
			Reset();
			m_perUnit = scale;
			m_known = true;
			m_trust = 5;
		}
		Measure(delta, angle);
	}

	// Updates calibration from one observed frame transition (`delta` input units
	// produced `angle` radians of camera rotation), then eases weight toward the
	// trust's smoothstep: halfway down, 35% up per frame.
	void Measure(double delta, double angle) noexcept
	{
		if (!std::isfinite(delta) || !std::isfinite(angle))
			return;
		Judge(delta, angle);
		const double clamped = std::clamp(static_cast<double>(m_trust) / static_cast<double>(kTrustOn), 0.0, 1.0);
		const double weight = clamped * clamped * (3.0 - 2.0 * clamped);
		const double rate = (weight < m_eased) ? 0.5 : 0.35;
		m_eased += (weight - m_eased) * rate;
	}

private:
	void Judge(double delta, double angle) noexcept
	{
		if (std::abs(delta) < 1e-9)
		{
			// Camera turned on its own (cutscene, auto-center, vehicle, smoothing tail).
			if (std::abs(angle) > kAutoTurnAngleThresholdRad)
			{
				m_trust = std::max(0, m_trust - kTrustCut);
				++m_autoTurns;
			}
			return;
		}

		if (m_known)
		{
			const double told = m_perUnit * delta;
			const double off = std::abs(angle - told);
			// Tolerance: up to 1.5 units (capped at 0.0025 rad) + 20% of predicted turn.
			const double tol = std::min(1.5 * std::abs(m_perUnit), 0.0025) + 0.20 * std::abs(told);
			if (off <= tol)
				m_trust = std::min(kTrustMost, m_trust + 1);
			else
				m_trust = std::max(0, m_trust - kTrustCut);
		}

		const double absDelta = std::abs(delta);
		if (absDelta < m_minDelta || absDelta > m_maxDelta)
			return;

		m_window[m_next] = angle / delta;
		m_next = (m_next + 1) % kCalWindow;
		if (m_count < kCalWindow)
			++m_count;
		++m_totalSamples;

		if (m_count < kCalMinSamples)
			return;

		std::array<double, kCalWindow> sorted = m_window;
		std::sort(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(m_count));
		const double middle = sorted[m_count / 2];
		std::size_t agree = 0;
		const double band = 0.15 * std::abs(middle);
		for (std::size_t i = 0; i < m_count; ++i)
		{
			if (std::abs(sorted[i] - middle) <= band)
				++agree;
		}

		if (std::abs(middle) >= m_minAbsPerUnit && agree * 10 >= m_count * 6)
		{
			// A smoothed camera can lag input by several frames. Do not let that
			// transient reverse a known mouse axis or amplify it wildly.
			if (m_known && m_minDelta >= 1.0)
			{
				const double ratio = middle / m_perUnit;
				if (!(ratio >= 0.15 && ratio <= 3.0))
					return;
			}
			m_perUnit = middle;
			m_known = true;
		}
	}

	double m_perUnit = 0.0;
	bool m_known = false;
	std::array<double, kCalWindow> m_window{};
	std::size_t m_count = 0;
	std::size_t m_next = 0;
	int m_trust = 0;
	double m_eased = 0.0;
	double m_minDelta = 6.0;
	double m_maxDelta = 4000.0;
	double m_minAbsPerUnit = 2e-5;
	uint64_t m_totalSamples = 0;
	uint64_t m_autoTurns = 0;
};

enum class MatrixLayout : uint8_t
{
	Auto = 0,
	RowMajor = 1,
	ColumnMajor = 2,
};

struct CameraDelta
{
	double dyaw = 0.0;
	double dpitch = 0.0;
	bool valid = false;
	bool isJump = false;
	MatrixLayout detectedLayout = MatrixLayout::RowMajor;
};

inline bool IsValidViewMatrix(const float m[16]) noexcept
{
	if (!m)
		return false;
	for (int i = 0; i < 16; ++i)
	{
		if (!std::isfinite(m[i]))
			return false;
	}
	// Upper-left 3x3 must be a non-degenerate rotation basis (check row and column norms).
	for (int i = 0; i < 3; ++i)
	{
		const double rowSq =
			static_cast<double>(m[i * 4 + 0]) * m[i * 4 + 0] +
			static_cast<double>(m[i * 4 + 1]) * m[i * 4 + 1] +
			static_cast<double>(m[i * 4 + 2]) * m[i * 4 + 2];
		const double colSq =
			static_cast<double>(m[0 * 4 + i]) * m[0 * 4 + i] +
			static_cast<double>(m[1 * 4 + i]) * m[1 * 4 + i] +
			static_cast<double>(m[2 * 4 + i]) * m[2 * 4 + i];
		if (rowSq < 0.25 || rowSq > 4.0 || colSq < 0.25 || colSq > 4.0)
			return false;
	}
	return true;
}

inline MatrixLayout DetectMatrixLayout(const float m[16]) noexcept
{
	const double colTrans =
		std::abs(static_cast<double>(m[3])) +
		std::abs(static_cast<double>(m[7])) +
		std::abs(static_cast<double>(m[11]));
	const double rowTrans =
		std::abs(static_cast<double>(m[12])) +
		std::abs(static_cast<double>(m[13])) +
		std::abs(static_cast<double>(m[14]));
	if (colTrans > 1e-4 && rowTrans <= 1e-4)
		return MatrixLayout::ColumnMajor;
	return MatrixLayout::RowMajor;
}

// Extracts camera-local (dyaw, dpitch) in radians between consecutive 4x4 view matrices.
// Projects the new camera forward vector into the previous camera's (right, up, forward)
// basis, making it invariant to world up axis (Y-up vs Z-up) and handedness.
inline CameraDelta ExtractCameraDeltaFromViewMatrix(
	const float prev[16], const float cur[16], MatrixLayout layout = MatrixLayout::Auto) noexcept
{
	CameraDelta out{};
	if (!IsValidViewMatrix(prev) || !IsValidViewMatrix(cur))
		return out;

	MatrixLayout resolved = layout;
	if (resolved == MatrixLayout::Auto)
	{
		resolved = DetectMatrixLayout(cur);
		if (resolved == MatrixLayout::RowMajor && DetectMatrixLayout(prev) == MatrixLayout::ColumnMajor)
			resolved = MatrixLayout::ColumnMajor;
	}
	out.detectedLayout = resolved;

	auto loadBasis = [&](const float m[16], std::array<double, 3>& r, std::array<double, 3>& u,
		std::array<double, 3>& f) noexcept -> bool {
		if (resolved == MatrixLayout::RowMajor)
		{
			// D3D12 row-major view matrix (v_cam = v_world * V): columns are right, up, forward.
			r = { m[0], m[4], m[8] };
			u = { m[1], m[5], m[9] };
			f = { m[2], m[6], m[10] };
		}
		else
		{
			// Column-major view matrix (v_cam = V * v_world): rows are right, up, forward.
			r = { m[0], m[1], m[2] };
			u = { m[4], m[5], m[6] };
			f = { m[8], m[9], m[10] };
		}

		auto normalize = [](std::array<double, 3>& v) noexcept -> bool {
			const double len = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
			if (!(len > 1e-6))
				return false;
			v[0] /= len;
			v[1] /= len;
			v[2] /= len;
			return true;
		};
		return normalize(r) && normalize(u) && normalize(f);
	};

	std::array<double, 3> r0{}, u0{}, f0{};
	std::array<double, 3> r1{}, u1{}, f1{};
	if (!loadBasis(prev, r0, u0, f0) || !loadBasis(cur, r1, u1, f1))
		return out;

	auto dot = [](const std::array<double, 3>& a, const std::array<double, 3>& b) noexcept -> double {
		return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
	};

	const double cf = dot(f1, f0);
	const double cr = dot(f1, r0);
	const double cu = dot(f1, u0);

	out.dyaw = std::atan2(cr, cf);
	out.dpitch = std::atan2(cu, std::hypot(cf, cr));
	out.valid = std::isfinite(out.dyaw) && std::isfinite(out.dpitch);
	out.isJump = out.valid && (std::hypot(out.dyaw, out.dpitch) > kCameraJumpThresholdRad);
	return out;
}

// Estimates input-to-camera lag in frames (0..6) by finding the lag k that maximizes
// |correlation(dx[t - k], yaw[t])| over the recent frame history.
class LagEstimator
{
public:
	void Reset() noexcept
	{
		m_dx.fill(0.0);
		m_yaw.fill(0.0);
		m_count = 0;
		m_head = 0;
	}

	void Push(double dx, double yaw) noexcept
	{
		if (!std::isfinite(dx) || !std::isfinite(yaw))
			return;
		m_dx[m_head] = dx;
		m_yaw[m_head] = yaw;
		m_head = (m_head + 1) % kLagHistory;
		if (m_count < kLagHistory)
			++m_count;
	}

	// Returns best lag in [0, kLagMaxFrames], or -1 if insufficient motion / samples.
	int EstimateLagFrames() const noexcept
	{
		if (m_count < kLagMinPairs)
			return -1;

		int bestLag = -1;
		double bestAbsCorr = 0.0;

		for (int lag = 0; lag <= kLagMaxFrames; ++lag)
		{
			const std::size_t lagSz = static_cast<std::size_t>(lag);
			if (m_count < lagSz + kLagMinPairs)
				continue;

			const std::size_t pairs = std::min<std::size_t>(m_count - lagSz, 24);
			double sumXY = 0.0;
			double sumX2 = 0.0;
			double sumY2 = 0.0;

			for (std::size_t i = 0; i < pairs; ++i)
			{
				// Index 0 is the newest sample: (m_head + kLagHistory - 1 - i) % kLagHistory.
				const std::size_t idxY = (m_head + kLagHistory - 1 - i) % kLagHistory;
				const std::size_t idxX = (m_head + kLagHistory - 1 - i - lagSz) % kLagHistory;
				const double x = m_dx[idxX];
				const double y = m_yaw[idxY];
				sumXY += x * y;
				sumX2 += x * x;
				sumY2 += y * y;
			}

			if (sumX2 < 100.0 || sumY2 < 1e-8)
				continue;

			const double corr = std::abs(sumXY) / std::sqrt(sumX2 * sumY2);
			if (corr >= kLagMinCorrelation && corr > bestAbsCorr + 1e-4)
			{
				bestAbsCorr = corr;
				bestLag = lag;
			}
		}

		return bestLag;
	}

	std::size_t Count() const noexcept { return m_count; }

private:
	std::array<double, kLagHistory> m_dx{};
	std::array<double, kLagHistory> m_yaw{};
	std::size_t m_count = 0;
	std::size_t m_head = 0;
};

class WarpProbeSession
{
public:
	void OnReset() noexcept
	{
		m_hasPrevView = false;
		m_yawCal.Reset();
		m_pitchCal.Reset();
		m_lagEstimator.Reset();
		++m_resets;
	}

	void ObserveFrame(
		const float viewMatrix[16], int64_t dx, int64_t dy, bool resetHistory, uint64_t nowTickMs) noexcept
	{
		(void)nowTickMs;
		if (resetHistory)
			OnReset();

		if (!viewMatrix || !IsValidViewMatrix(viewMatrix))
		{
			m_hasPrevView = false;
			return;
		}

		if (m_hasPrevView)
		{
			const CameraDelta delta = ExtractCameraDeltaFromViewMatrix(m_prevView.data(), viewMatrix);
			if (!delta.valid || delta.isJump)
			{
				OnReset();
				std::memcpy(m_prevView.data(), viewMatrix, sizeof(m_prevView));
				m_hasPrevView = true;
				return;
			}

			++m_validFrames;
			m_yawCal.Measure(static_cast<double>(dx), delta.dyaw);
			m_pitchCal.Measure(static_cast<double>(dy), delta.dpitch);
			m_lagEstimator.Push(static_cast<double>(dx), delta.dyaw);
		}

		std::memcpy(m_prevView.data(), viewMatrix, sizeof(m_prevView));
		m_hasPrevView = true;
	}

	bool ShouldEmitLog(uint64_t nowTickMs, uint64_t intervalMs = kDefaultLogIntervalMs) noexcept
	{
		if (m_lastLogTickMs == 0)
		{
			m_lastLogTickMs = nowTickMs;
			return false;
		}
		if (nowTickMs >= m_lastLogTickMs && (nowTickMs - m_lastLogTickMs) >= intervalMs)
		{
			m_lastLogTickMs = nowTickMs;
			return true;
		}
		return false;
	}

	std::string FormatJson() const
	{
		const double yawPerUnit = m_yawCal.RawPerUnit();
		const double pitchPerUnit = m_pitchCal.RawPerUnit();
		const int trustYaw = m_yawCal.Trust();
		const int trustPitch = m_pitchCal.Trust();
		const bool trusted = m_yawCal.IsTrusted() && m_pitchCal.IsTrusted();
		const int lagFrames = m_lagEstimator.EstimateLagFrames();
		const unsigned long long samples =
			static_cast<unsigned long long>(m_yawCal.TotalSamples() + m_pitchCal.TotalSamples());
		const unsigned long long autoTurn =
			static_cast<unsigned long long>(m_yawCal.AutoTurns() + m_pitchCal.AutoTurns());

		char buf[320]{};
		std::snprintf(buf, sizeof(buf),
			"{\"yaw_per_unit\":%.7f,\"pitch_per_unit\":%.7f,\"trust_yaw\":%d,\"trust_pitch\":%d,"
			"\"trusted\":%s,\"lag_frames\":%d,\"samples\":%llu,\"auto_turn\":%llu}",
			yawPerUnit, pitchPerUnit, trustYaw, trustPitch, trusted ? "true" : "false", lagFrames, samples, autoTurn);
		return std::string(buf);
	}

	const AxisCalibrator& YawCal() const noexcept { return m_yawCal; }
	const AxisCalibrator& PitchCal() const noexcept { return m_pitchCal; }
	const LagEstimator& Lag() const noexcept { return m_lagEstimator; }
	uint64_t ValidFrames() const noexcept { return m_validFrames; }
	uint64_t Resets() const noexcept { return m_resets; }

private:
	AxisCalibrator m_yawCal{ 6.0, 4000.0, 2e-5 };
	AxisCalibrator m_pitchCal{ 6.0, 4000.0, 2e-5 };
	LagEstimator m_lagEstimator{};
	std::array<float, 16> m_prevView{};
	bool m_hasPrevView = false;
	uint64_t m_lastLogTickMs = 0;
	uint64_t m_validFrames = 0;
	uint64_t m_resets = 0;
};

} // namespace warp_probe
