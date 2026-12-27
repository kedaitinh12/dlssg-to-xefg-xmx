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
constexpr uint64_t kReacquireFreezeMs = 3000;
constexpr int kTrustMost = 24;
constexpr int kTrustOn = 10;
constexpr int kTrustCut = 3;
constexpr int kSoftResetTrustCap = 5;
constexpr uint64_t kFrameGapMs = 100ull;

constexpr double kModeMatchBand = 0.15;      // ±15% around other mode's scale
constexpr std::size_t kModeMatchSamples = 3; // >= 3/4 recent samples match
constexpr double kModeMinGap = 0.25;         // 2 scales must differ by >25% to open 2nd slot
constexpr int kModeSwitchTrust = 5;          // trust cap right after switching mode

constexpr uint64_t kLatchMaxFreezeMs = 2000ull;
constexpr double kWarpLatchMaxRad = 0.035;   // ~2.0 deg per-axis latch clamp

constexpr double kCameraJumpThresholdRad = 0.61;     // ~35 deg/frame (matches Vodka framewarp.rs)
constexpr double kAutoTurnAngleThresholdRad = 0.01;  // ~0.57 deg/frame with zero mouse input

constexpr std::size_t kInputRingSize = 8;
constexpr std::size_t kLagHistory = 32;
constexpr int kLagMaxFrames = 6;
constexpr std::size_t kLagMinPairs = 8;
constexpr double kLagMinCorrelation = 0.35;
constexpr std::size_t kLagModeWindows = 5;
constexpr int kLagSwitchStreak = 2;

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

enum class AxisMode : uint8_t
{
	Normal = 0,
	Aim = 1,
};

struct AxisLatchInputs
{
	bool trusted = false;
	uint64_t freezeMs = 0;
	bool modeJustSwitched = false;
	double perUnit = 0.0;
	double predictedRad = 0.0;
};

struct AxisLatchResult
{
	bool allowed = false;
	double warpRad = 0.0;
	const char* reason = "untrusted";
};

inline AxisLatchResult EvaluateAxisLatch(const AxisLatchInputs& in) noexcept
{
	if (!in.trusted || !std::isfinite(in.perUnit) || !std::isfinite(in.predictedRad))
		return AxisLatchResult{ false, 0.0, "untrusted" };
	if (in.freezeMs > kLatchMaxFreezeMs)
		return AxisLatchResult{ false, 0.0, "frozen" };
	if (in.modeJustSwitched)
		return AxisLatchResult{ false, 0.0, "mode_switch" };
	if (std::abs(in.predictedRad) > kWarpLatchMaxRad)
	{
		const double clamped = (in.predictedRad > 0.0) ? kWarpLatchMaxRad : -kWarpLatchMaxRad;
		return AxisLatchResult{ true, clamped, "clamped" };
	}
	return AxisLatchResult{ true, in.predictedRad, "ok" };
}

// Median-window online axis calibrator with 2-slot (Normal/Aim) scales, trust gate, and smoothstep weight easing.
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
	AxisMode Mode() const noexcept { return m_mode; }
	const char* ModeName() const noexcept { return (m_mode == AxisMode::Aim) ? "aim" : "normal"; }
	double Scale(AxisMode mode) const noexcept
	{
		const auto idx = static_cast<std::size_t>(mode);
		return m_scaleKnown[idx] ? m_scale[idx] : 0.0;
	}
	bool IsScaleKnown(AxisMode mode) const noexcept { return m_scaleKnown[static_cast<std::size_t>(mode)]; }
	uint32_t Reacquires() const noexcept { return m_reacquires; }
	uint32_t ModeSwitches() const noexcept { return m_modeSwitches; }
	bool ModeJustSwitched() const noexcept { return m_modeJustSwitched; }
	std::size_t RecentCount() const noexcept { return m_recentCount; }

	uint64_t PerUnitFreezeMs(uint64_t nowTickMs) const noexcept
	{
		if (!m_known || m_lastPerUnitUpdateTickMs == 0 || nowTickMs < m_lastPerUnitUpdateTickMs)
			return 0;
		return nowTickMs - m_lastPerUnitUpdateTickMs;
	}

	// Empties the 4-sample recent-ratio buffer on inter-frame gaps (> kFrameGapMs) without touching scale or trust.
	void NoteGap() noexcept
	{
		m_samplesAtGap = m_totalSamples;
		m_recent.fill(0.0);
		m_recentCount = 0;
		m_recentNext = 0;
	}

	double WeightedScale() const noexcept
	{
		if (!m_known)
			return 0.0;
		return m_perUnit * m_eased;
	}

	// Whether a turn is what the scale says. Tolerance: up to 1.5 units (capped at 0.0025 rad) + 20% of predicted turn.
	bool Fits(double delta, double angle) const noexcept
	{
		const double told = m_perUnit * delta;
		return std::abs(angle - told) <= std::min(1.5 * std::abs(m_perUnit), 0.0025) + 0.20 * std::abs(told);
	}

	void Reset() noexcept
	{
		m_perUnit = 0.0;
		m_known = false;
		m_scale[0] = 0.0;
		m_scale[1] = 0.0;
		m_scaleKnown[0] = false;
		m_scaleKnown[1] = false;
		m_mode = AxisMode::Normal;
		m_modeSwitches = 0;
		m_reacquires = 0;
		m_modeJustSwitched = false;
		m_window.fill(0.0);
		m_count = 0;
		m_next = 0;
		m_trust = 0;
		m_eased = 0.0;
		NoteGap();
		m_lastPerUnitUpdateTickMs = 0;
	}

	// Soft reset for camera cuts / fg_reset: keeps learned scales & active mode, caps trust at kSoftResetTrustCap.
	void SoftReset() noexcept
	{
		if (m_trust > kSoftResetTrustCap)
			m_trust = kSoftResetTrustCap;
		const double clamped = std::clamp(static_cast<double>(m_trust) / static_cast<double>(kTrustOn), 0.0, 1.0);
		m_eased = clamped * clamped * (3.0 - 2.0 * clamped);
		NoteGap();
	}

	// Updates calibration from one observed frame transition (`delta` input units
	// produced `angle` radians of camera rotation), then eases weight toward the
	// trust's smoothstep: halfway down, 35% up per frame.
	void Measure(double delta, double angle, bool allowAutoTurn = true, uint64_t nowTickMs = 0) noexcept
	{
		if (!std::isfinite(delta) || !std::isfinite(angle))
			return;
		Judge(delta, angle, allowAutoTurn, nowTickMs);
		const double clamped = std::clamp(static_cast<double>(m_trust) / static_cast<double>(kTrustOn), 0.0, 1.0);
		const double weight = clamped * clamped * (3.0 - 2.0 * clamped);
		const double rate = (weight < m_eased) ? 0.5 : 0.35;
		m_eased += (weight - m_eased) * rate;
	}

private:
	bool PassesRatioGuard(double candidate, double reference) const noexcept
	{
		if (m_minDelta < 1.0)
			return true;
		if (std::abs(reference) < m_minAbsPerUnit)
			return false;
		const double ratio = candidate / reference;
		return ratio >= 0.15 && ratio <= 3.0;
	}

	// A bad bootstrap can put both stored scales outside the ratio guard forever.
	// Require a fresh, strongly supported window and a matching tail after a gap.
	void TryReacquire(double middle, std::size_t agree, uint64_t nowTickMs) noexcept
	{
		if (m_trust != 0 || PerUnitFreezeMs(nowTickMs) < kReacquireFreezeMs ||
			m_totalSamples - m_samplesAtGap < kCalWindow || m_count != kCalWindow ||
			agree * 5 < kCalWindow * 4 || m_recentCount != m_recent.size() ||
			!std::isfinite(middle) || std::signbit(middle) != std::signbit(m_perUnit))
			return;
		for (double ratio : m_recent)
			if (std::abs(ratio / middle - 1.0) > kModeMatchBand)
				return;
		// Preserve diagnostics. Require normal trust buildup before allowing a latch.
		m_mode = AxisMode::Normal;
		m_perUnit = m_scale[0] = middle;
		m_scaleKnown[0] = true;
		m_scale[1] = 0.0;
		m_scaleKnown[1] = false;
		m_modeJustSwitched = true;
		m_eased = 0.0;
		m_count = m_next = 0;
		NoteGap();
		m_lastPerUnitUpdateTickMs = nowTickMs;
		++m_reacquires;
	}

	void SwitchMode(AxisMode target, uint64_t nowTickMs) noexcept
	{
		m_mode = target;
		m_perUnit = m_scale[static_cast<std::size_t>(target)];
		if (m_trust > kModeSwitchTrust)
			m_trust = kModeSwitchTrust;
		m_count = 0;
		m_next = 0;
		++m_modeSwitches;
		m_modeJustSwitched = true;
		m_lastPerUnitUpdateTickMs = nowTickMs;
	}

	void Judge(double delta, double angle, bool allowAutoTurn, uint64_t nowTickMs) noexcept
	{
		if (std::abs(delta) < 1e-9)
		{
			// Camera turned on its own (cutscene, auto-center, vehicle, smoothing tail).
			// Only count auto_turn when no mouse input occurred within the caller's quiet window.
			if (allowAutoTurn && std::abs(angle) > kAutoTurnAngleThresholdRad)
			{
				m_trust = std::max(0, m_trust - kTrustCut);
				++m_autoTurns;
			}
			return;
		}

		const double absDelta = std::abs(delta);
		const bool inRange = (absDelta >= m_minDelta && absDelta <= m_maxDelta);
		const double sampleRatio = inRange ? (angle / delta) : 0.0;

		// 1. Push recent ratio sample for fast 2-mode detection.
		if (inRange)
		{
			m_recent[m_recentNext] = sampleRatio;
			m_recentNext = (m_recentNext + 1u) % m_recent.size();
			if (m_recentCount < m_recent.size())
				++m_recentCount;

			// 2. Fast switch to the already-learned other mode when >= 3/4 recent samples match it
			//    and deviate > ±15% from the active scale.
			const AxisMode otherMode = (m_mode == AxisMode::Normal) ? AxisMode::Aim : AxisMode::Normal;
			const std::size_t otherIdx = static_cast<std::size_t>(otherMode);
			if (m_known && m_recentCount >= m_recent.size() && m_scaleKnown[otherIdx] &&
				std::abs(m_scale[otherIdx]) >= m_minAbsPerUnit && std::abs(m_perUnit) >= m_minAbsPerUnit)
			{
				std::size_t matches = 0;
				for (std::size_t i = 0; i < m_recent.size(); ++i)
				{
					const double r = m_recent[i];
					if (std::abs(r / m_scale[otherIdx] - 1.0) <= kModeMatchBand &&
						std::abs(r / m_perUnit - 1.0) > kModeMatchBand)
					{
						++matches;
					}
				}
				if (matches >= kModeMatchSamples)
				{
					SwitchMode(otherMode, nowTickMs);
					return;
				}
			}
		}

		// 3. Per-frame trust scoring against active m_perUnit.
		if (m_known)
		{
			if (Fits(delta, angle))
				m_trust = std::min(kTrustMost, m_trust + 1);
			else
				m_trust = std::max(0, m_trust - kTrustCut);
			if (m_trust >= kTrustOn)
				m_modeJustSwitched = false;
		}

		if (!inRange)
			return;

		// 4. Median-window consensus (>= 60% within ±15%).
		m_window[m_next] = sampleRatio;
		m_next = (m_next + 1u) % kCalWindow;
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
			if (!m_known)
			{
				m_mode = AxisMode::Normal;
				m_scale[0] = middle;
				m_scaleKnown[0] = true;
				m_perUnit = middle;
				m_known = true;
				m_lastPerUnitUpdateTickMs = nowTickMs;
				return;
			}

			const std::size_t curIdx = static_cast<std::size_t>(m_mode);
			const AxisMode otherMode = (m_mode == AxisMode::Normal) ? AxisMode::Aim : AxisMode::Normal;
			const std::size_t otherIdx = static_cast<std::size_t>(otherMode);
			const double relDiff = std::abs(middle / m_perUnit - 1.0);

			if (relDiff <= kModeMinGap)
			{
				if (!PassesRatioGuard(middle, m_perUnit))
					return;
				m_scale[curIdx] = middle;
				m_scaleKnown[curIdx] = true;
				m_perUnit = middle;
				m_lastPerUnitUpdateTickMs = nowTickMs;
				return;
			}

			if (!m_scaleKnown[otherIdx])
			{
				if (!PassesRatioGuard(middle, m_perUnit))
				{
					TryReacquire(middle, agree, nowTickMs);
					return;
				}
				const AxisMode target = (std::abs(m_perUnit) > std::abs(middle)) ? AxisMode::Aim : AxisMode::Normal;
				if (target == m_mode)
				{
					m_scale[otherIdx] = m_perUnit;
					m_scaleKnown[otherIdx] = true;
				}
				const std::size_t targetIdx = static_cast<std::size_t>(target);
				m_scale[targetIdx] = middle;
				m_scaleKnown[targetIdx] = true;
				SwitchMode(target, nowTickMs);
				return;
			}

			const double distCur = std::abs(middle / m_scale[curIdx] - 1.0);
			const double distOther = std::abs(middle / m_scale[otherIdx] - 1.0);
			const std::size_t closerIdx = (distOther < distCur) ? otherIdx : curIdx;
			if (!PassesRatioGuard(middle, m_scale[closerIdx]))
			{
				if (!PassesRatioGuard(middle, m_scale[1u - closerIdx]))
					TryReacquire(middle, agree, nowTickMs);
				return;
			}
			m_scale[closerIdx] = middle;
			if (closerIdx == curIdx)
				m_perUnit = middle;
			m_lastPerUnitUpdateTickMs = nowTickMs;
		}
	}

	double m_perUnit = 0.0;
	bool m_known = false;
	double m_scale[2] = { 0.0, 0.0 };
	bool m_scaleKnown[2] = { false, false };
	AxisMode m_mode = AxisMode::Normal;
	uint32_t m_modeSwitches = 0;
	bool m_modeJustSwitched = false;
	std::array<double, 4> m_recent{};
	std::size_t m_recentCount = 0;
	std::size_t m_recentNext = 0;
	std::array<double, kCalWindow> m_window{};
	std::size_t m_count = 0;
	std::size_t m_next = 0;
	int m_trust = 0;
	double m_eased = 0.0;
	double m_minDelta = 6.0;
	double m_maxDelta = 4000.0;
	double m_minAbsPerUnit = 2e-5;
	uint64_t m_totalSamples = 0;
	uint64_t m_samplesAtGap = 0;
	uint32_t m_reacquires = 0;
	uint64_t m_autoTurns = 0;
	uint64_t m_lastPerUnitUpdateTickMs = 0;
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
// |corr(dx[t-k], dyaw[t])| over a sliding window, smoothed by the mode of the last 5 windows
// with 2-consecutive-window hysteresis before switching values.
class LagEstimator
{
public:
	void ClearSamples() noexcept
	{
		m_dx.fill(0.0);
		m_dyaw.fill(0.0);
		m_head = 0;
		m_count = 0;
		m_lastRawLag = -1;
	}

	void Reset() noexcept
	{
		ClearSamples();
		m_windowLags.fill(-1);
		m_windowHead = 0;
		m_windowCount = 0;
		m_smoothedLag = -1;
		m_candidateLag = -1;
		m_candidateStreak = 0;
	}

	void Push(double dx, double yaw) noexcept
	{
		if (!std::isfinite(dx) || !std::isfinite(yaw))
			return;
		m_dx[m_head] = dx;
		m_dyaw[m_head] = yaw;
		m_head = (m_head + 1u) % kLagHistory;
		if (m_count < kLagHistory)
			++m_count;

		const int rawLag = ComputeRawLagFrames();
		m_lastRawLag = rawLag;
		if (rawLag >= 0)
			UpdateSmoothedLag(rawLag);
	}

	// Raw single-window lag estimate in [0, kLagMaxFrames], or -1 if insufficient motion / samples.
	int EstimateRawLagFrames() const noexcept { return m_lastRawLag; }

	// Smoothed lag estimate (mode of last 5 windows, switching only after 2 consecutive wins), or -1 if unknown.
	int EstimateLagFrames() const noexcept { return m_smoothedLag; }

	std::size_t Count() const noexcept { return m_count; }

private:
	int ComputeRawLagFrames() const noexcept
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
			double meanX = 0.0;
			double meanY = 0.0;
			for (std::size_t i = 0; i < pairs; ++i)
			{
				// Most recent sample is at (m_head - 1), walking backwards.
				const std::size_t idxY = (m_head + kLagHistory - 1u - i) % kLagHistory;
				const std::size_t idxX = (m_head + kLagHistory - 1u - i - lagSz) % kLagHistory;
				meanX += m_dx[idxX];
				meanY += m_dyaw[idxY];
			}
			meanX /= static_cast<double>(pairs);
			meanY /= static_cast<double>(pairs);

			double sumXY = 0.0;
			double sumX2 = 0.0;
			double sumY2 = 0.0;
			for (std::size_t i = 0; i < pairs; ++i)
			{
				const std::size_t idxY = (m_head + kLagHistory - 1u - i) % kLagHistory;
				const std::size_t idxX = (m_head + kLagHistory - 1u - i - lagSz) % kLagHistory;
				const double x = m_dx[idxX] - meanX;
				const double y = m_dyaw[idxY] - meanY;
				sumXY += x * y;
				sumX2 += x * x;
				sumY2 += y * y;
			}

			// Require meaningful variance on both mouse input and camera rotation (flat constant pans carry no lag info).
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

	int ComputeWindowMode() const noexcept
	{
		if (m_windowCount == 0)
			return -1;

		std::array<int, static_cast<std::size_t>(kLagMaxFrames) + 1u> freq{};
		int maxCount = 0;
		for (std::size_t i = 0; i < m_windowCount; ++i)
		{
			const int v = m_windowLags[i];
			if (v >= 0 && v <= kLagMaxFrames)
			{
				const int c = ++freq[static_cast<std::size_t>(v)];
				if (c > maxCount)
					maxCount = c;
			}
		}
		if (maxCount == 0)
			return -1;

		// On ties, prefer the current smoothed lag for stability; otherwise pick the most recent tied lag.
		if (m_smoothedLag >= 0 && m_smoothedLag <= kLagMaxFrames &&
			freq[static_cast<std::size_t>(m_smoothedLag)] == maxCount)
		{
			return m_smoothedLag;
		}

		for (std::size_t back = 0; back < m_windowCount; ++back)
		{
			const std::size_t idx = (m_windowHead + kLagModeWindows - 1u - back) % kLagModeWindows;
			const int v = m_windowLags[idx];
			if (v >= 0 && v <= kLagMaxFrames && freq[static_cast<std::size_t>(v)] == maxCount)
				return v;
		}
		return -1;
	}

	void UpdateSmoothedLag(int rawLag) noexcept
	{
		m_windowLags[m_windowHead] = rawLag;
		m_windowHead = (m_windowHead + 1u) % kLagModeWindows;
		if (m_windowCount < kLagModeWindows)
			++m_windowCount;

		const int modeLag = ComputeWindowMode();
		if (modeLag < 0)
			return;

		if (m_smoothedLag < 0)
		{
			m_smoothedLag = modeLag;
			m_candidateLag = -1;
			m_candidateStreak = 0;
			return;
		}

		if (modeLag == m_smoothedLag)
		{
			m_candidateLag = -1;
			m_candidateStreak = 0;
			return;
		}

		if (modeLag == m_candidateLag)
			++m_candidateStreak;
		else
		{
			m_candidateLag = modeLag;
			m_candidateStreak = 1;
		}

		if (m_candidateStreak >= kLagSwitchStreak)
		{
			m_smoothedLag = modeLag;
			m_candidateLag = -1;
			m_candidateStreak = 0;
		}
	}

	std::array<double, kLagHistory> m_dx{};
	std::array<double, kLagHistory> m_dyaw{};
	std::size_t m_head = 0;
	std::size_t m_count = 0;

	std::array<int, kLagModeWindows> m_windowLags{ -1, -1, -1, -1, -1 };
	std::size_t m_windowHead = 0;
	std::size_t m_windowCount = 0;
	int m_lastRawLag = -1;
	int m_smoothedLag = -1;
	int m_candidateLag = -1;
	int m_candidateStreak = 0;
};

// Pure stateful session combining view-matrix tracking, 8-entry input delay ring,
// lag-aligned 2-slot axis calibrators, per-axis latch evaluation, soft/hard resets,
// lag smoothing, and 5s log throttling.
class WarpProbeSession
{
public:
	// Soft reset for camera cuts, isJump, and fg_reset: drops previous view and caps trust <= 5,
	// preserving learned scales, active mode, and smoothed lag.
	void SoftReset() noexcept
	{
		m_hasPrevView = false;
		m_yawCal.SoftReset();
		m_pitchCal.SoftReset();
		m_lagEstimator.ClearSamples();
		ClearInputRing();
		++m_softResets;
		++m_resets;
	}

	// Hard reset for game/device teardown: clears learned scales, trust, lag, latch counters, and input history.
	void HardReset() noexcept
	{
		m_hasPrevView = false;
		m_yawCal.Reset();
		m_pitchCal.Reset();
		m_lagEstimator.Reset();
		ClearInputRing();
		m_yawLatch = {};
		m_pitchLatch = {};
		m_lastFrameTickMs = 0;
		m_lastTickMs = 0;
		++m_hardResets;
		++m_resets;
	}

	void OnReset() noexcept { SoftReset(); }

	void ObserveFrame(
		const float viewMatrix[16], int64_t dx, int64_t dy, bool resetHistory, uint64_t nowTickMs) noexcept
	{
		m_lastTickMs = nowTickMs;
		if (m_lastFrameTickMs != 0 && nowTickMs > m_lastFrameTickMs &&
			(nowTickMs - m_lastFrameTickMs) > kFrameGapMs)
		{
			m_yawCal.NoteGap();
			m_pitchCal.NoteGap();
		}
		m_lastFrameTickMs = nowTickMs;

		if (resetHistory)
			SoftReset();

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
				SoftReset();
				std::memcpy(m_prevView.data(), viewMatrix, sizeof(m_prevView));
				m_hasPrevView = true;
				return;
			}

			++m_validFrames;
			PushInput(dx, dy);
			m_lagEstimator.Push(static_cast<double>(dx), delta.dyaw);

			const int lag = m_lagEstimator.EstimateLagFrames();
			if (lag >= 0 && static_cast<std::size_t>(lag) < m_inputCount)
			{
				const InputSample& delayed = GetInputAtOffset(static_cast<std::size_t>(lag));
				const std::size_t quietWindow =
					std::min<std::size_t>(static_cast<std::size_t>(lag) + 2u, kInputRingSize);
				const bool allowAutoTurn = (m_inputCount >= quietWindow) && !HasRecentMouseInput(quietWindow);
				m_yawCal.Measure(static_cast<double>(delayed.dx), delta.dyaw, allowAutoTurn, nowTickMs);
				m_pitchCal.Measure(static_cast<double>(delayed.dy), delta.dpitch, allowAutoTurn, nowTickMs);
			}

			double unrefDx = 0.0;
			double unrefDy = 0.0;
			if (lag > 0)
			{
				const std::size_t unrefCount = std::min<std::size_t>(static_cast<std::size_t>(lag), m_inputCount);
				for (std::size_t i = 0; i < unrefCount; ++i)
				{
					const InputSample& s = GetInputAtOffset(i);
					unrefDx += static_cast<double>(s.dx);
					unrefDy += static_cast<double>(s.dy);
				}
			}

			const double yawPerUnit = m_yawCal.RawPerUnit();
			const double pitchPerUnit = m_pitchCal.RawPerUnit();
			// Count only frames with input the camera has not shown yet: idle frames would read as "ok"
			if (unrefDx != 0.0)
				RecordLatch(m_yawLatch, EvaluateAxisLatch(AxisLatchInputs{
				m_yawCal.IsTrusted(),
				m_yawCal.PerUnitFreezeMs(nowTickMs),
				m_yawCal.ModeJustSwitched(),
				yawPerUnit,
				yawPerUnit * unrefDx,
			}));
			if (unrefDy != 0.0)
				RecordLatch(m_pitchLatch, EvaluateAxisLatch(AxisLatchInputs{
				m_pitchCal.IsTrusted(),
				m_pitchCal.PerUnitFreezeMs(nowTickMs),
				m_pitchCal.ModeJustSwitched(),
				pitchPerUnit,
				pitchPerUnit * unrefDy,
			}));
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

	std::string FormatJson(uint64_t nowTickMs = 0)
	{
		const uint64_t tick = (nowTickMs != 0) ? nowTickMs : m_lastTickMs;
		const double yawPerUnit = m_yawCal.RawPerUnit();
		const double pitchPerUnit = m_pitchCal.RawPerUnit();
		const int trustYaw = m_yawCal.Trust();
		const int trustPitch = m_pitchCal.Trust();
		const bool trustedYaw = m_yawCal.IsTrusted();
		const bool trustedPitch = m_pitchCal.IsTrusted();
		const bool trusted = trustedYaw && trustedPitch;
		const unsigned long long freezeYaw = static_cast<unsigned long long>(m_yawCal.PerUnitFreezeMs(tick));
		const unsigned long long freezePitch = static_cast<unsigned long long>(m_pitchCal.PerUnitFreezeMs(tick));
		const uint32_t modeSwitches = m_yawCal.ModeSwitches() + m_pitchCal.ModeSwitches();
		const int lagFrames = m_lagEstimator.EstimateLagFrames();
		const int lagRaw = m_lagEstimator.EstimateRawLagFrames();
		const unsigned long long samples =
			static_cast<unsigned long long>(m_yawCal.TotalSamples() + m_pitchCal.TotalSamples());
		const unsigned long long autoTurn =
			static_cast<unsigned long long>(m_yawCal.AutoTurns() + m_pitchCal.AutoTurns());

		const LatchCounters yawLatch = m_yawLatch;
		const LatchCounters pitchLatch = m_pitchLatch;
		m_yawLatch = {};
		m_pitchLatch = {};

		char buf[1024]{};
		const int written = std::snprintf(buf, sizeof(buf),
			"{\"yaw_per_unit\":%.7f,\"pitch_per_unit\":%.7f,\"trust_yaw\":%d,\"trust_pitch\":%d,"
			"\"trusted_yaw\":%s,\"trusted_pitch\":%s,\"trusted\":%s,"
			"\"perunit_freeze_ms_yaw\":%llu,\"perunit_freeze_ms_pitch\":%llu,"
			"\"mode_yaw\":\"%s\",\"mode_pitch\":\"%s\","
			"\"scale_yaw_normal\":%.7f,\"scale_yaw_aim\":%.7f,"
			"\"scale_pitch_normal\":%.7f,\"scale_pitch_aim\":%.7f,"
			"\"mode_switches\":%u,\"reacquire_yaw\":%u,\"reacquire_pitch\":%u,"
			"\"latch_yaw_ok\":%u,\"latch_yaw_clamped\":%u,\"latch_yaw_untrusted\":%u,"
			"\"latch_yaw_frozen\":%u,\"latch_yaw_mode\":%u,"
			"\"latch_pitch_ok\":%u,\"latch_pitch_clamped\":%u,\"latch_pitch_untrusted\":%u,"
			"\"latch_pitch_frozen\":%u,\"latch_pitch_mode\":%u,"
			"\"lag_frames\":%d,\"lag_raw\":%d,\"samples\":%llu,\"auto_turn\":%llu}",
			yawPerUnit, pitchPerUnit, trustYaw, trustPitch,
			trustedYaw ? "true" : "false", trustedPitch ? "true" : "false", trusted ? "true" : "false",
			freezeYaw, freezePitch,
			m_yawCal.ModeName(), m_pitchCal.ModeName(),
			m_yawCal.Scale(AxisMode::Normal), m_yawCal.Scale(AxisMode::Aim),
			m_pitchCal.Scale(AxisMode::Normal), m_pitchCal.Scale(AxisMode::Aim),
			modeSwitches, m_yawCal.Reacquires(), m_pitchCal.Reacquires(),
			yawLatch.ok, yawLatch.clamped, yawLatch.untrusted, yawLatch.frozen, yawLatch.mode,
			pitchLatch.ok, pitchLatch.clamped, pitchLatch.untrusted, pitchLatch.frozen, pitchLatch.mode,
			lagFrames, lagRaw, samples, autoTurn);

		if (written < 0 || static_cast<std::size_t>(written) >= sizeof(buf))
		{
			static constexpr std::string_view kTruncSuffix = ",\"truncated\":true}";
			std::string out(buf, sizeof(buf) - 1u);
			const std::size_t maxPrefix = (sizeof(buf) - 1u > kTruncSuffix.size())
				? (sizeof(buf) - 1u - kTruncSuffix.size()) : 0u;
			const std::size_t cut = out.rfind(',', maxPrefix);
			if (cut != std::string::npos)
			{
				out.resize(cut);
				out.append(kTruncSuffix);
				return out;
			}
			return "{\"truncated\":true}";
		}
		return std::string(buf, static_cast<std::size_t>(written));
	}

	const AxisCalibrator& YawCal() const noexcept { return m_yawCal; }
	const AxisCalibrator& PitchCal() const noexcept { return m_pitchCal; }
	const LagEstimator& Lag() const noexcept { return m_lagEstimator; }
	uint64_t ValidFrames() const noexcept { return m_validFrames; }
	uint64_t Resets() const noexcept { return m_resets; }
	uint64_t SoftResets() const noexcept { return m_softResets; }
	uint64_t HardResets() const noexcept { return m_hardResets; }

private:
	struct InputSample
	{
		int64_t dx = 0;
		int64_t dy = 0;
	};

	struct LatchCounters
	{
		uint32_t ok = 0;
		uint32_t clamped = 0;
		uint32_t untrusted = 0;
		uint32_t frozen = 0;
		uint32_t mode = 0;
	};

	static void RecordLatch(LatchCounters& c, const AxisLatchResult& r) noexcept
	{
		if (std::strcmp(r.reason, "ok") == 0)
			++c.ok;
		else if (std::strcmp(r.reason, "clamped") == 0)
			++c.clamped;
		else if (std::strcmp(r.reason, "frozen") == 0)
			++c.frozen;
		else if (std::strcmp(r.reason, "mode_switch") == 0)
			++c.mode;
		else
			++c.untrusted;
	}

	void ClearInputRing() noexcept
	{
		m_inputRing.fill(InputSample{});
		m_inputHead = 0;
		m_inputCount = 0;
	}

	void PushInput(int64_t dx, int64_t dy) noexcept
	{
		m_inputRing[m_inputHead] = InputSample{ dx, dy };
		m_inputHead = (m_inputHead + 1u) % kInputRingSize;
		if (m_inputCount < kInputRingSize)
			++m_inputCount;
	}

	const InputSample& GetInputAtOffset(std::size_t offset) const noexcept
	{
		const std::size_t idx = (m_inputHead + kInputRingSize - 1u - offset) % kInputRingSize;
		return m_inputRing[idx];
	}

	bool HasRecentMouseInput(std::size_t window) const noexcept
	{
		const std::size_t n = std::min(window, m_inputCount);
		for (std::size_t i = 0; i < n; ++i)
		{
			const InputSample& s = GetInputAtOffset(i);
			if (s.dx != 0 || s.dy != 0)
				return true;
		}
		return false;
	}

	AxisCalibrator m_yawCal{};
	AxisCalibrator m_pitchCal{};
	LagEstimator m_lagEstimator{};
	std::array<InputSample, kInputRingSize> m_inputRing{};
	std::size_t m_inputHead = 0;
	std::size_t m_inputCount = 0;
	std::array<float, 16> m_prevView{};
	bool m_hasPrevView = false;
	LatchCounters m_yawLatch{};
	LatchCounters m_pitchLatch{};
	uint64_t m_lastLogTickMs = 0;
	uint64_t m_lastFrameTickMs = 0;
	uint64_t m_lastTickMs = 0;
	uint64_t m_validFrames = 0;
	uint64_t m_resets = 0;
	uint64_t m_softResets = 0;
	uint64_t m_hardResets = 0;
};

} // namespace warp_probe
