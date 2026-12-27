#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// For the tests of Frame Warp: a round tower with a pattern on its wall, a panel of the interface, and a hand that looks around in there with the
// mouse. Its counts go in with SendInput, as from a real one. For look_game.h and tests/end_to_end/swapchain.h.

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

constexpr double kLookAge = 45.0;        // ms, of the mouse in a picture when it is shown
constexpr double kLookPerCount = 0.001;  // radians
constexpr float kLookPanel[4] = { 24.0f, 120.0f, 120.0f, 176.0f };

inline double LookNow() // ms
{
	LARGE_INTEGER t{}, f{};
	QueryPerformanceCounter(&t);
	QueryPerformanceFrequency(&f);
	return static_cast<double>(t.QuadPart) * 1000.0 / static_cast<double>(f.QuadPart);
}

// The pattern: how bright the wall is at a place of the picture, 0 to 1
inline float LookPattern(double x, double y)
{
	const auto hash = [](uint32_t a, uint32_t b) { uint32_t h = a * 374761393u + b * 668265263u; h = (h ^ (h >> 13)) * 1274126177u; return static_cast<float>((h ^ (h >> 16)) & 255u) / 255.0f; };
	const auto cx = static_cast<uint32_t>(x), cy = static_cast<uint32_t>(y);
	const auto ease = [](double f) { return static_cast<float>(f * f * (3.0 - 2.0 * f)); };
	const float fx = ease(x - cx), fy = ease(y - cy);
	const float a = hash(cx, cy) + (hash(cx + 1u, cy) - hash(cx, cy)) * fx, b = hash(cx, cy + 1u) + (hash(cx + 1u, cy + 1u) - hash(cx, cy + 1u)) * fx;
	return a + (b - a) * fy;
}
inline double LookFocal(double height) { return height * 0.5 / std::tan(1.03 * 0.5); }
inline float LookWall(double x, double y, double w, double h, double yaw)
{
	const double f = LookFocal(h), px = x + 0.5 - w * 0.5, py = y + 0.5 - h * 0.5;
	return LookPattern((std::atan(px / f) + yaw + 40.0) * f / 8.0, (py / std::hypot(px, f) + 8.0) * f / 8.0);
}

// The hand: looks around for as long as it lives, and stops and turns back all the time, as hands do. The mouse in a picture can only be told
// to be 45 ms old by such changes: an even movement looks the same at every age, and Frame Warp doesn't guess then (MouseLook::FitAge). At
// WARP's few pictures a second even a quick swing back and forth is that even from one to the next
class Hand
{
public:
	explicit Hand(double fastest) : fastest(fastest), thread([this] { Move(); }) {} // counts a millisecond
	~Hand()
	{
		quit = true;
		thread.join();
	}
	// Where the mouse was at a time, in counts
	double At(double ms) const
	{
		std::scoped_lock lock(mutex);
		const auto after = std::upper_bound(moves.begin(), moves.end(), ms, [](double t, const Step& s) { return t < s.at; });
		return after == moves.begin() ? 0.0 : static_cast<double>((after - 1)->sum);
	}

	// How old the last move is at any time, on average, in ms. The game has the mouse where that one left it, and Frame Warp, that takes it to
	// go evenly from one move to the next, finds it so much older
	double Late() const
	{
		std::scoped_lock lock(mutex);
		double sum = 0.0, squares = 0.0;
		for (size_t i = 1; i < moves.size(); ++i)
		{
			const double between = moves[i].at - moves[i - 1].at;
			sum += between;
			squares += between * between;
		}
		return sum > 0.0 ? 0.5 * squares / sum : 0.0;
	}

private:
	struct Step
	{
		double at;
		int sum;
	};
	void Move()
	{
		SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
		uint32_t random = 1u;
		const auto any = [&] {
			random = random * 1664525u + 1013904223u;
			return static_cast<double>((random >> 16) & 1023u) / 1023.0;
		};
		int sum = 0;
		double at = 0.0, speed = 0.0, wanted = 0.0, last = LookNow(), change = last;
		while (!quit)
		{
			Sleep(1);
			const double now = LookNow();
			if (now >= change)
			{
				change = now + 40.0 + 80.0 * any();
				const bool left = any() < 0.5 + std::clamp(at * kLookPerCount, -0.4, 0.4); // it doesn't get away from where it began
				wanted = (left ? -1.0 : 1.0) * fastest * (0.4 + 0.6 * any());
			}
			speed += (wanted - speed) * (1.0 - std::exp((last - now) / 25.0));
			at += speed * (now - last);
			last = now;
			const int want = static_cast<int>(std::lround(at));
			if (want == sum)
				continue;
			INPUT i{};
			i.type = INPUT_MOUSE;
			i.mi.dwFlags = MOUSEEVENTF_MOVE;
			i.mi.dx = want - sum;
			if (SendInput(1, &i, sizeof(i)) != 1u)
				continue;
			sum = want;
			std::scoped_lock lock(mutex);
			moves.push_back({ LookNow(), sum });
		}
	}
	double fastest;
	mutable std::mutex mutex;
	std::vector<Step> moves;
	std::atomic<bool> quit{ false };
	std::thread thread;
};
