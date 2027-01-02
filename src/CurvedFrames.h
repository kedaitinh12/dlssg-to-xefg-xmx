// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>

// XeFG moves every pixel in a straight line from one real frame to the next one. While the camera turns, the scene goes along curves: at 90 degrees
// of view and 6 degrees a frame it's 2 pixels beside the line in the middle between the frame's edge and its middle. The rewritten warp and the
// compositions that go by its motion map (DeltaTurn.glsl, DeltaTurn.hlsli) take that into account by the camera's turn, which goes to them in a
// word: 0 for none, and then nobody does anything else than before.
namespace CurvedFrames
{
	inline constexpr double kLeast = 0.0017, kMost = 0.4; // radians: a tenth of a degree is nothing to see, and 23 aren't a turn from one frame to the next

	// Around the camera's axes to the right, down and ahead
	struct Turn
	{
		double right = 0.0, down = 0.0, ahead = 0.0;
		bool known = false;
	};

	// How the view turned between two view matrices, whose first three columns are the camera's axes to the right, up and ahead. All zeros, as from
	// a game that doesn't give its camera, or anything that isn't one: not known
	inline Turn TurnOf(const float before[16], const float now[16]) noexcept
	{
		double m[3][3]; // of the camera now, along the ones of the camera before
		for (int i = 0; i < 3; ++i)
			for (int j = 0; j < 3; ++j)
			{
				double sum = 0.0, own = 0.0, other = 0.0;
				for (int k = 0; k < 3; ++k)
				{
					sum += static_cast<double>(now[k * 4 + i]) * before[k * 4 + j];
					own += static_cast<double>(now[k * 4 + i]) * now[k * 4 + j];
					other += static_cast<double>(before[k * 4 + i]) * before[k * 4 + j];
				}
				const double want = i == j ? 1.0 : 0.0;
				if (!(std::fabs(own - want) < 0.02) || !(std::fabs(other - want) < 0.02))
					return {};
				m[i][j] = (i == 1) == (j == 1) ? sum : -sum; // down instead of up
			}
		const double x = m[2][1] - m[1][2], y = m[0][2] - m[2][0], z = m[1][0] - m[0][1];
		const double sine = 0.5 * std::sqrt(x * x + y * y + z * z), angle = std::atan2(sine, 0.5 * (m[0][0] + m[1][1] + m[2][2] - 1.0));
		const double to = sine > 1e-9 ? 0.5 * angle / sine : 0.5;
		return { x * to, y * to, z * to, true };
	}

	// What the shaders take apart again: 10 bits each around the axes to the right and down, 6 around the one ahead, and 6 for how far the picture is
	// from the eye in its heights. projection: a perspective one, or there is no turn
	inline uint32_t TurnWord(const Turn& turn, const float projection[16]) noexcept
	{
		const double angle = std::sqrt(turn.right * turn.right + turn.down * turn.down + turn.ahead * turn.ahead), away = 0.5 * std::fabs(static_cast<double>(projection[5]));
		if (!turn.known || !(angle >= kLeast && angle <= kMost) || projection[15] != 0.0f || !(away > 0.1 && away < 6.0))
			return 0u;
		const auto part = [](double value, double step, int most) { return std::clamp(static_cast<int>(std::lround(value / step)), -most, most); };
		constexpr double step = kMost / 511.0;
		const uint32_t turns = (static_cast<uint32_t>(part(turn.right, step, 511)) & 1023u) | (static_cast<uint32_t>(part(turn.down, step, 511)) & 1023u) << 10u |
			(static_cast<uint32_t>(part(turn.ahead, 16.0 * step, 31)) & 63u) << 20u;
		return turns == 0u ? 0u : turns | static_cast<uint32_t>(std::clamp(static_cast<int>(std::lround(std::log2(away / 0.25) * (63.0 / 4.5))), 0, 63)) << 26u;
	}

	enum class Camera : uint8_t
	{
		Unknown, // no frame yet
		None,    // the game doesn't give it
		Known,
	};

	inline std::atomic_bool gOn{ false };        // CurvedFrames of the ini and the menu
	inline std::atomic_bool gSuspended{ false }; // the A/B measurement's side without it
	inline std::atomic<Camera> gCamera{ Camera::Unknown };
	inline std::atomic_bool gWrong{ false };     // the game's camera turns otherwise than its picture (CameraFit.h)
	inline std::atomic_uint64_t gFrames{ 0u };   // generated frames that went along a turn
	inline thread_local uint32_t tWord = 0u;     // of the frames that XeFG is making right now, on the thread that asked it to

	// While XeFG is asked for frames between these two real ones
	inline void Begin(const float before[16], const float now[16], const float projection[16], bool reset) noexcept
	{
		tWord = 0u;
		if (!gOn.load(std::memory_order_relaxed) || reset)
			return;
		const Turn turn = TurnOf(before, now);
		gCamera.store(turn.known ? Camera::Known : Camera::None, std::memory_order_relaxed);
		if (!gSuspended.load(std::memory_order_relaxed))
			tWord = TurnWord(turn, projection);
	}

	inline void End() noexcept
	{
		tWord = 0u;
	}

	// For a pass's constants
	inline uint32_t Word() noexcept
	{
		return tWord;
	}

	// A composition of a generated frame is on its way
	inline void Count() noexcept
	{
		if (tWord != 0u)
			gFrames.fetch_add(1u, std::memory_order_relaxed);
	}
}
