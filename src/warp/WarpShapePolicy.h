#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
// screen-space vignette estimator (EdgeShade) and self-discovering horizontal
// field-of-view estimator (ViewShape) from small (256 x 144) sqrt-luma grids.
//
// Pure C++20, no Win32/D3D/SSE dependencies, unit-testable on Windows and Linux.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace xemfg_warp
{
inline constexpr uint32_t kTurnGridWidth = 256u;
inline constexpr uint32_t kTurnGridHeight = 144u;
inline constexpr uint32_t kTurnGridBytes = kTurnGridWidth * kTurnGridHeight;

// Estimates radial screen-space edge darkening (vignette) of the form:
//   brightness(q) = exp(-(a * q + b * q^2)),  q = x^2 + y^2 / aspect^2
// from pairs of sqrt-luma grids linked by a camera turn mapping (u, v) -> (px, py).
// Allows Frame Warp to divide out screen-space vignette before warping and re-apply it after.
class EdgeShade
{
public:
	float A() const noexcept { return m_a; }
	float B() const noexcept { return m_b; }
	static float Dark(float a, float b, float q) noexcept { return a * q + b * q * q; }

	void Reset() noexcept { *this = EdgeShade{}; }

	template <class MapPrevFn>
	void Add(const uint8_t* oldGrid, const uint8_t* nowGrid, float aspect, MapPrevFn&& mapPrev) noexcept
	{
		if (!oldGrid || !nowGrid || !(aspect > 0.1f))
			return;

		double n = 0.0, s1 = 0.0, s2 = 0.0, sd = 0.0;
		double s11 = 0.0, s12 = 0.0, s22 = 0.0, s1d = 0.0, s2d = 0.0, sdd = 0.0;
		const float invAspect2 = 1.0f / (aspect * aspect);
		constexpr int kW = static_cast<int>(kTurnGridWidth);
		constexpr int kH = static_cast<int>(kTurnGridHeight);

		for (int r = 14; r < kH - 2; r += 3)
		{
			const float v = (static_cast<float>(r) + 0.5f) * (2.0f / static_cast<float>(kH)) - 1.0f;
			for (int c = 2; c < kW - 2; c += 3)
			{
				const float u = (static_cast<float>(c) + 0.5f) * (2.0f / static_cast<float>(kW)) - 1.0f;
				float px = 0.0f, py = 0.0f;
				if (!mapPrev(u, v, px, py) ||
					!(px >= 1.0f && py >= 1.0f && px < static_cast<float>(kW - 2) && py < static_cast<float>(kH - 2)))
					continue;

				const int ix = static_cast<int>(px);
				const int iy = static_cast<int>(py);
				const uint8_t* p = oldGrid + iy * kW + ix;
				const uint8_t* g = nowGrid + r * kW + c;

				// Smooth patches only: half-cell errors near sharp edges dominate brightness deltas.
				if (g[0] < 16u || p[0] < 16u)
					continue;
				if (std::abs(int(p[1]) - int(p[-1])) + std::abs(int(p[kW]) - int(p[-kW])) > 5)
					continue;
				if (std::abs(int(g[1]) - int(g[-1])) + std::abs(int(g[kW]) - int(g[-kW])) > 5)
					continue;

				const float fx = px - static_cast<float>(ix);
				const float fy = py - static_cast<float>(iy);
				const float was =
					(static_cast<float>(p[0]) * (1.0f - fx) + static_cast<float>(p[1]) * fx) * (1.0f - fy) +
					(static_cast<float>(p[kW]) * (1.0f - fx) + static_cast<float>(p[kW + 1]) * fx) * fy;
				if (!(was > 1.0f))
					continue;

				const double cur = (g[0] * 4.0 + g[1] + g[-1] + g[kW] + g[-kW]) / 8.0;
				const double d = 2.0 * std::log(cur / static_cast<double>(was)); // grids hold sqrt-luma

				const float ou = (px + 0.5f) * (2.0f / static_cast<float>(kW)) - 1.0f;
				const float ov = (py + 0.5f) * (2.0f / static_cast<float>(kH)) - 1.0f;
				const float q0 = ou * ou + ov * ov * invAspect2;
				const float q1 = u * u + v * v * invAspect2;
				const double f1 = static_cast<double>(q0 - q1);
				const double f2 = static_cast<double>(q0 * q0 - q1 * q1);

				if (std::fabs(d - (m_a * f1 + m_b * f2)) > 0.22)
					continue;

				n += 1.0;
				s1 += f1;
				s2 += f2;
				sd += d;
				s11 += f1 * f1;
				s12 += f1 * f2;
				s22 += f2 * f2;
				s1d += f1 * d;
				s2d += f2 * d;
				sdd += d * d;
			}
		}

		if (n < 150.0)
			return;

		// Remove global per-frame exposure shift before accumulating normal equations.
		m_t[0] += s11 - s1 * s1 / n;
		m_t[1] += s12 - s1 * s2 / n;
		m_t[2] += s22 - s2 * s2 / n;
		m_t[3] += s1d - s1 * sd / n;
		m_t[4] += s2d - s2 * sd / n;
		m_t[5] += sdd - sd * sd / n;

		if (++m_looks < 12 || (m_looks % 4) != 0)
			return;
		for (double& t : m_t)
			t *= 0.97;

		const double k = m_t[2] * 0.15 + 1e-9;
		const double det = (m_t[0] + 1e-9) * (m_t[2] + k) - m_t[1] * m_t[1];
		if (!(std::fabs(det) > 1e-18))
			return;

		double a = (m_t[3] * (m_t[2] + k) - m_t[4] * m_t[1]) / det;
		double b = ((m_t[0] + 1e-9) * m_t[4] - m_t[1] * m_t[3]) / det;
		if (a < 0.0)
		{
			a = 0.0;
			b = m_t[4] / (m_t[2] + k);
		}
		const double most = 1.0 + static_cast<double>(invAspect2);
		b = std::clamp(b, -a / (2.0 * most), 2.0);

		const double explained = a * m_t[3] + b * m_t[4];
		const double full = a * most + b * most * most;
		if (!(explained > m_t[5] * 0.06) || full < 0.12)
		{
			if (m_a != 0.0f || m_b != 0.0f)
			{
				if (++m_less >= 5)
				{
					m_a = 0.0f;
					m_b = 0.0f;
					m_less = 0;
				}
			}
			return;
		}

		m_less = 0;
		if (full > 1.8)
		{
			a *= 1.8 / full;
			b *= 1.8 / full;
		}
		const double wasEdge = Dark(m_a, m_b, 1.0f);
		const double isEdge = Dark(static_cast<float>(a), static_cast<float>(b), 1.0f);
		if (std::fabs(isEdge - wasEdge) < 0.03 &&
			std::fabs(a * 0.5 + b * 0.25 - Dark(m_a, m_b, 0.5f)) < 0.02)
			return;

		const double blend = (m_a == 0.0f && m_b == 0.0f) ? 1.0 : 0.5;
		m_a += static_cast<float>((a - m_a) * blend);
		m_b += static_cast<float>((b - m_b) * blend);
	}

private:
	float m_a = 0.0f;
	float m_b = 0.0f;
	std::array<double, 6> m_t{};
	int m_looks = 0;
	int m_less = 0;
};

// Self-discovers horizontal FOV (45..130 deg) for games that do not expose projection
// matrices, by comparing photometric error on the outer rim of the picture across three
// candidate FOVs (current - 10, current, current + 10) over accumulated camera turns.
class ViewShape
{
public:
	static constexpr float kUsualDeg = 90.0f;
	static constexpr float kStepDeg = 10.0f;
	static constexpr float kNarrowDeg = 45.0f;
	static constexpr float kWideDeg = 130.0f;

	// Center-of-screen displacement in half-width / half-height units and roll (rad)
	// measured under each of the 3 candidate FOVs.
	struct TurnTriple
	{
		double x[3]{};
		double y[3]{};
		double roll[3]{};
	};

	float Degrees() const noexcept { return m_deg; }
	float Focal() const noexcept { return 1.0f / TanHalf(m_deg); }
	bool Moved() const noexcept { return m_deg != kUsualDeg; }
	bool Fixed() const noexcept { return m_fixed; }
	const EdgeShade& Shade() const noexcept { return m_shade; }

	void Reset() noexcept
	{
		m_deg = kUsualDeg;
		m_round = kFirstRound;
		m_fixed = false;
		m_shade.Reset();
		ClearAccum();
		Break();
	}

	void FixFocal(float focal) noexcept
	{
		const float deg = 2.0f * std::atan(1.0f / std::max(focal, 0.05f)) * (180.0f / 3.14159265f);
		if (!m_fixed || std::fabs(deg - m_deg) > 0.01f)
		{
			m_deg = deg;
			m_fixed = true;
			ClearAccum();
			Break();
		}
	}

	void RecallDegrees(float deg) noexcept
	{
		Reset();
		if (deg >= kNarrowDeg && deg <= kWideDeg)
			m_deg = deg;
	}

	void Break() noexcept { m_kept = false; }
	void ResetShade() noexcept
	{
		m_shade.Reset();
		Break();
	}

	float CandidateDeg(int i) const noexcept
	{
		return std::clamp(m_deg + static_cast<float>(i - 1) * kStepDeg, kNarrowDeg - kStepDeg, kWideDeg + kStepDeg);
	}

	float CandidateFocal(int i) const noexcept { return 1.0f / TanHalf(CandidateDeg(i)); }

	// Accumulates small frame-to-frame turns until the center moved >= 6 grid cells,
	// then evaluates outer-rim alignment. Returns true when a round finishes.
	bool Step(const uint8_t* oldGrid, const uint8_t* nowGrid, const TurnTriple& t, float aspect) noexcept
	{
		if (!oldGrid || !nowGrid || !(aspect > 0.1f))
			return false;
		if (!m_kept)
		{
			std::memcpy(m_ref.data(), oldGrid, kTurnGridBytes);
			m_kept = true;
			m_way = {};
			m_steps = 0;
		}
		for (int i = 0; i < 3; ++i)
		{
			m_way.x[i] += t.x[i];
			m_way.y[i] += t.y[i];
			m_way.roll[i] += t.roll[i];
		}
		++m_steps;
		const double cells = std::fabs(m_way.x[1]) * static_cast<double>(kTurnGridWidth) * 0.5;
		const bool enough = (cells >= 6.0);
		if (!enough && m_steps < 14)
			return false;

		const bool finishedRound =
			enough &&
			cells <= 50.0 &&
			(std::fabs(m_way.y[1]) * static_cast<double>(kTurnGridHeight) * 0.5 <= 30.0) &&
			Look(m_ref.data(), nowGrid, m_way, aspect);

		std::memcpy(m_ref.data(), nowGrid, kTurnGridBytes);
		m_way = {};
		m_steps = 0;
		return finishedRound;
	}

	bool Look(const uint8_t* oldGrid, const uint8_t* nowGrid, const TurnTriple& t, float aspect) noexcept
	{
		if (!oldGrid || !nowGrid || !(aspect > 0.1f))
			return false;

		{
			const float f = TanHalf(CandidateDeg(1));
			const float g = f / aspect;
			const float a = static_cast<float>(t.x[1]) * f;
			const float b = static_cast<float>(t.y[1]) * g;
			const float ca = std::cos(a), sa = std::sin(a);
			const float cb = std::cos(b), sb = std::sin(b);
			const float ro = static_cast<float>(t.roll[1]);

			m_shade.Add(oldGrid, nowGrid, aspect, [&](float u, float v, float& px, float& py) noexcept {
				const float X = u * f + v * g * ro;
				const float Y = v * g - u * f * ro;
				const float x1 = X * ca - sa;
				const float z1 = X * sa + ca;
				const float y2 = Y * cb - z1 * sb;
				const float z2 = Y * sb + z1 * cb;
				if (z2 < 0.05f)
					return false;
				px = x1 / z2 / f * (static_cast<float>(kTurnGridWidth) * 0.5f) + (static_cast<float>(kTurnGridWidth) * 0.5f - 0.5f);
				py = y2 / z2 / g * (static_cast<float>(kTurnGridHeight) * 0.5f) + (static_cast<float>(kTurnGridHeight) * 0.5f - 0.5f);
				return true;
			});
		}

		float cost[3]{};
		if (m_fixed || !Differ(oldGrid, nowGrid, t, aspect, cost))
			return false;
		for (int i = 0; i < 3; ++i)
			m_sum[i] += static_cast<double>(cost[i]);
		if (++m_n < m_round)
			return false;

		const double says = (m_sum[0] - 2.0 * m_sum[1] + m_sum[2]) /
			(2.0 * kStepDeg * kStepDeg * std::max(m_sum[1], 1e-9));
		const double weight = 5e-5 * (says > 2.5e-4 ? (2.5e-4 / says) : 1.0);
		const auto pull = [&](int i) noexcept -> double {
			const double o = std::fabs(static_cast<double>(CandidateDeg(i)) - static_cast<double>(kUsualDeg));
			const double huber = (o < 15.0) ? (o * o) : (30.0 * o - 225.0);
			return m_sum[i] + m_sum[1] * weight * huber;
		};

		const double a = pull(0);
		const double b = pull(1);
		const double d = pull(2);
		const double bend = a - 2.0 * b + d;
		const double go = (bend > 1e-9)
			? std::clamp(0.5 * (a - d) / bend, -2.0, 2.0)
			: (a < d ? -1.0 : 1.0);
		const double left = b + 0.5 * go * (d - a) + 0.5 * go * go * bend;
		const float next = std::clamp(m_deg + static_cast<float>(go) * kStepDeg, kNarrowDeg, kWideDeg);

		const double clear = (m_round <= kFirstRound) ? 0.03
			: (m_round <= 2 * kFirstRound) ? 0.012
			: (m_round <= 4 * kFirstRound) ? 0.005
			: 0.002;
		const bool move = (b > 0.0) && (left < b * (1.0 - clear)) && (std::fabs(next - m_deg) >= 1.0f);
		m_round = (move && std::fabs(go) > 0.7) ? kFirstRound : std::min(m_round * 2, kLongRound);
		if (move)
		{
			m_deg = next;
			Break();
		}
		ClearAccum();
		return true;
	}

private:
	static constexpr int kFirstRound = 30;
	static constexpr int kLongRound = 240;

	static float TanHalf(float deg) noexcept { return std::tan(deg * (3.14159265f / 360.0f)); }
	void ClearAccum() noexcept
	{
		m_sum = {};
		m_n = 0;
	}

	bool Differ(const uint8_t* oldGrid, const uint8_t* nowGrid, const TurnTriple& turn, float aspect, float out[3]) const noexcept
	{
		struct View
		{
			float t, ty, ca, sa, cb, sb, kx, ky, ro;
		};
		View w[3]{};
		for (int i = 0; i < 3; ++i)
		{
			const float t = TanHalf(CandidateDeg(i));
			const float a = static_cast<float>(turn.x[i]) * t;
			const float b = static_cast<float>(turn.y[i]) * t / aspect;
			w[i] = {
				t,
				t / aspect,
				std::cos(a),
				std::sin(a),
				std::cos(b),
				std::sin(b),
				static_cast<float>(kTurnGridWidth) * 0.5f / t,
				static_cast<float>(kTurnGridHeight) * 0.5f * aspect / t,
				static_cast<float>(turn.roll[i]),
			};
		}

		constexpr int kW = static_cast<int>(kTurnGridWidth);
		constexpr int kH = static_cast<int>(kTurnGridHeight);
		int sum[3]{};
		int n = 0;

		for (int r = 1; r < kH; r += 3)
		{
			const float v = (static_cast<float>(r) + 0.5f) * (2.0f / static_cast<float>(kH)) - 1.0f;
			const bool rim = (std::fabs(v) > 0.5f);
			for (int c = 1; c < kW; c += 3)
			{
				if (!rim && c > kW / 4 && c < kW * 3 / 4)
					c += kW / 2;
				if (c >= kW)
					break;

				const float u = (static_cast<float>(c) + 0.5f) * (2.0f / static_cast<float>(kW)) - 1.0f;
				int d[3]{};
				int i = 0;
				for (; i < 3; ++i)
				{
					const View& k = w[i];
					const float X = u * k.t + v * k.ty * k.ro;
					const float Y = v * k.ty - u * k.t * k.ro;
					const float x1 = X * k.ca - k.sa;
					const float z1 = X * k.sa + k.ca;
					const float y2 = Y * k.cb - z1 * k.sb;
					const float z2 = Y * k.sb + z1 * k.cb;
					if (!(z2 > 0.05f))
						break;
					const float one = 1.0f / z2;
					const float px = x1 * one * k.kx + (static_cast<float>(kW) * 0.5f - 0.5f);
					const float py = y2 * one * k.ky + (static_cast<float>(kH) * 0.5f - 0.5f);
					if (!(px >= 0.0f && py >= 0.0f && px < static_cast<float>(kW - 1) && py < static_cast<float>(kH - 1)))
						break;

					const int ix = static_cast<int>(px);
					const int iy = static_cast<int>(py);
					const int fx = static_cast<int>((px - static_cast<float>(ix)) * 32.0f);
					const int fy = static_cast<int>((py - static_cast<float>(iy)) * 32.0f);
					const uint8_t* p = oldGrid + iy * kW + ix;
					const int s =
						((p[0] * (32 - fx) + p[1] * fx) * (32 - fy) +
						 (p[kW] * (32 - fx) + p[kW + 1] * fx) * fy);
					d[i] = std::min(std::abs(s - (int(nowGrid[r * kW + c]) << 10)), 24 << 10) >> 5;
				}
				if (i < 3)
					continue;
				for (int j = 0; j < 3; ++j)
					sum[j] += d[j];
				++n;
			}
		}

		if (n < 600)
			return false;
		for (int i = 0; i < 3; ++i)
			out[i] = static_cast<float>(sum[i]) / static_cast<float>(n) / 32.0f;
		return true;
	}

	float m_deg = kUsualDeg;
	std::array<double, 3> m_sum{};
	int m_n = 0;
	int m_round = kFirstRound;
	std::array<uint8_t, kTurnGridBytes> m_ref{};
	bool m_kept = false;
	bool m_fixed = false;
	TurnTriple m_way{};
	int m_steps = 0;
	EdgeShade m_shade{};
};
} // namespace xemfg_warp
