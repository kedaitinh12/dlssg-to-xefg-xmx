#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Frame Warp: every frame, the game's own and the generated ones, is turned just before it is shown to where the mouse points by then. This
// is the arithmetic of it, without Windows or Direct3D (tests/standalone/warp_test.cpp).
//
// Nothing of a game is known beforehand. What is seen is when it showed its pictures, how the view turned from one to the next (from the
// motion between them) and what the mouse did. From that come two things: how far a count of the mouse turns the view, and how old the
// mouse is that a picture shows, which is all of the game's own delay. A frame then lacks what the mouse moved since that moment, and that
// is what it is turned by.
//
// Angles are in radians, to the right and down, which is where a mouse's counts go too. How counts are measured against turns follows
// chasmlol's reflex2-framewarp-reshade (MIT) by way of WarpProbePolicy.h. Taking the delay from the same data in time instead of whole frames,
// and all else here, is this mod's own.

#include "../WarpProbePolicy.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace xemfg_warp
{

struct Counts
{
	double x = 0.0, y = 0.0;
};
inline Counts operator-(Counts a, Counts b) noexcept { return { a.x - b.x, a.y - b.y }; }
inline Counts operator+(Counts a, Counts b) noexcept { return { a.x + b.x, a.y + b.y }; }
inline Counts operator*(Counts a, double s) noexcept { return { a.x * s, a.y * s }; }

// Some games let the camera glide after the hand: it goes on for a while when the hand stops, and what it lacks shrinks by the same share in each moment.
// So a track has where such a camera is as well, by how long it takes: the first one doesn't glide. What is told by a track as `glide` is one of these
struct Glides
{
	static constexpr std::array<double, 5> kSeconds{ 0.0, 0.025, 0.05, 0.09, 0.15 };
	std::array<Counts, kSeconds.size() - 1u> lacks{};

	// For how long the hand went by `each` a second
	void Go(Counts each, double seconds) noexcept
	{
		for (size_t g = 1u; g < kSeconds.size(); ++g)
			lacks[g - 1u] = After(lacks[g - 1u], each, seconds, g);
	}
	static Counts After(Counts lacked, Counts each, double seconds, size_t g) noexcept
	{
		const Counts even = each * kSeconds[g];
		return even + (lacked - even) * std::exp(-seconds / kSeconds[g]);
	}
	// What the camera lacks of `sum` some time later
	Counts Of(Counts sum, Counts each, double seconds, size_t g) const noexcept { return g == 0u ? sum : sum - After(lacks[g - 1u], each, seconds, g); }
};

template <class Track, size_t N>
void Backwards(const Track& track, int64_t at, int64_t each, size_t glide, std::array<Counts, N>& out) noexcept
{
	out = {};
	if (track.count == 0u)
		return;
	size_t after = track.After(at);
	const size_t first = track.First();
	for (size_t i = 0u; i < N; ++i, at -= each)
	{
		while (after > first && track.events[(after - 1u) % Track::kKept].at > at)
			--after;
		out[i] = track.From(after, at, glide);
	}
}

// Where the mouse was, as the sum of its counts, for the last second or so. Windows 11 hands them to a program in the background in steps
// of some 8 ms, so between two steps it is taken to have moved evenly
class MouseTrack
{
public:
	explicit MouseTrack(int64_t ticksPerSecond) noexcept : step(ticksPerSecond / 80), second(ticksPerSecond) {}

	void Add(int64_t at, double dx, double dy) noexcept
	{
		if (count != 0u && at < Last().at)
			at = Last().at;
		if (count != 0u && at - Last().at <= step)
			apart += (static_cast<double>(at - Last().at) - apart) * 0.05;
		const Counts sum = count != 0u ? Last().sum + Counts{ dx, dy } : Counts{ dx, dy };
		if (count == 0u)
			events[count++ % kKept] = { at - step, {}, {} };
		Glides glides = Last().glides;
		const int64_t from = (std::max)(Last().at, at - step);
		glides.Go({}, Seconds(from - Last().at));
		if (at > from)
			glides.Go((sum - Last().sum) * (1.0 / Seconds(at - from)), Seconds(at - from));
		else
			for (Counts& c : glides.lacks)
				c = c + (sum - Last().sum);
		events[count++ % kKept] = { at, sum, glides };
	}

	Counts At(int64_t at, size_t glide = 0u) const noexcept { return count == 0u ? Counts{} : From(After(at), at, glide); }

	// The same at `at` and at each step before it
	template <size_t N>
	void Back(int64_t at, int64_t each, size_t glide, std::array<Counts, N>& out) const noexcept { Backwards(*this, at, each, glide, out); }

private:
	template <class Track, size_t N>
	friend void Backwards(const Track& track, int64_t at, int64_t each, size_t glide, std::array<Counts, N>& out) noexcept;

	size_t First() const noexcept { return count - (std::min)(count, kKept); }
	// The first event after `at`, or count
	size_t After(int64_t at) const noexcept
	{
		size_t low = First(), high = count;
		while (low < high)
		{
			const size_t middle = (low + high) / 2u;
			if (events[middle % kKept].at <= at)
				low = middle + 1u;
			else
				high = middle;
		}
		return low;
	}
	Counts From(size_t low, int64_t at, size_t glide) const noexcept
	{
		if (low == count)
			return Last().glides.Of(Last().sum, {}, Seconds(at - Last().at), glide);
		const Event& after = events[low % kKept];
		if (low == First())
			return after.glides.Of(after.sum, {}, 0.0, glide);
		const Event& before = events[(low - 1u) % kKept];
		const int64_t from = (std::max)(before.at, after.at - step);
		if (at <= from)
			return before.glides.Of(before.sum, {}, Seconds(at - before.at), glide);
		const Counts is = before.sum + (after.sum - before.sum) * (static_cast<double>(at - from) / static_cast<double>(after.at - from));
		if (glide == 0u)
			return is;
		const Counts lacked = Glides::After(before.glides.lacks[glide - 1u], {}, Seconds(from - before.at), glide);
		return is - Glides::After(lacked, (after.sum - before.sum) * (1.0 / Seconds(after.at - from)), Seconds(at - from), glide);
	}

public:
	bool Empty() const noexcept { return count == 0u; }
	int64_t Moved() const noexcept { return count != 0u ? Last().at : 0; } // when it did last

	// Where the mouse is by now. The last counts that came are up to a step old, and going by them would be a step forward and none in turn. So
	// it is read where everything has come, a little more than a step ago, and moved on from there by a part of what it did in the step before
	Counts Now(int64_t now, size_t glide = 0u) const noexcept
	{
		const auto behind = static_cast<int64_t>(apart * 1.2 + static_cast<double>(second) * 0.0005);
		const Counts known = At(now - behind, glide), before = At(now - 2 * behind, glide);
		return known + (known - before) * (glide == 0u ? kAhead : kAheadGliding);
	}

private:
	static constexpr size_t kKept = 2048u;
	static constexpr double kAhead = 0.5, kAheadGliding = 0.9; // more of it is quicker, and overshoots where the hand stops
	struct Event
	{
		int64_t at;
		Counts sum;
		Glides glides;
	};
	double Seconds(int64_t ticks) const noexcept { return static_cast<double>(ticks) / static_cast<double>(second); }
	const Event& Last() const noexcept { return events[(count - 1u) % kKept]; }
	std::array<Event, kKept> events{};
	size_t count = 0u;
	int64_t step, second;
	double apart = 0.0; // two steps, while it moves
};

// ---- How the view turned from one picture to the next --------------------------------------------------------------------------------------

// Of the camera about its own axes: down about the one across, then to the right about the upright one, then over about the one that it looks along,
// from upright to the right. A camera that looks down on its hero and turns about the world's upright axis goes over as well
struct Turn
{
	double right = 0.0, down = 0.0;
	bool known = false;
	double over = 0.0;
};

// Where the place p of a picture, from its middle, is for a view that is turned by t. focal: the distance of the picture's plane, in the
// same unit. This is what a frame is turned with as well (src/standalone/shaders/WarpTurn.hlsli)
struct Place
{
	double x, y;
};
struct Axes
{
	double cr, sr, cd, sd, co, so;
	explicit Axes(const Turn& t) noexcept : cr(std::cos(t.right)), sr(std::sin(t.right)), cd(std::cos(t.down)), sd(std::sin(t.down)), co(std::cos(t.over)), so(std::sin(t.over)) {}
	Place Of(Place p, double focal) const noexcept
	{
		const double z = cd * focal - sd * p.y, y = sd * focal + cd * p.y; // down first, about the axis across
		const double x = cr * p.x + sr * z, ahead = cr * z - sr * p.x;     // then right, about the upright one
		return ahead > focal * 0.05 ? Place{ (co * x - so * y) * focal / ahead, (so * x + co * y) * focal / ahead } : p;
	}
};
inline Place Turned(Place p, const Turn& t, double focal) noexcept { return Axes(t).Of(p, focal); }
inline Place Turned(Place p, double right, double down, double focal) noexcept { return Turned(p, Turn{ right, down, true }, focal); }
inline Turn Back(const Turn& t, double share) noexcept { return { -t.right * share, -t.down * share, t.known, -t.over * share }; }

// The motion at a place of the picture: both from its middle, in pixels. The motion is to where it was in the picture before
struct MotionSample
{
	float x, y, vx, vy;
};

// Three unknowns, or fewer where they can't be told apart. a: the upper half of each row and what it equals. False: nothing is known
template <size_t N>
bool Solve(std::array<std::array<double, N + 1u>, N>& a) noexcept
{
	for (size_t i = 0u; i < N; ++i)
		for (size_t j = 0u; j < i; ++j)
			a[i][j] = a[j][i];
	for (size_t i = 0u; i < N; ++i)
	{
		size_t most = i;
		for (size_t j = i + 1u; j < N; ++j)
			if (std::fabs(a[j][i]) > std::fabs(a[most][i]))
				most = j;
		std::swap(a[i], a[most]);
		if (!(std::fabs(a[i][i]) > 1e-12))
			return false;
		for (size_t j = 0u; j < N; ++j)
			if (j != i)
				for (size_t k = N + 1u; k-- > i;)
					a[j][k] -= a[j][i] / a[i][i] * a[i][k];
	}
	for (size_t i = 0u; i < N; ++i)
		a[i][N] /= a[i][i];
	return true;
}

// What a turn of 1 does at a place: to the right, down and over, for x and for y
struct Moves
{
	double x[3], y[3];
	Moves(double px, double py, double focal) noexcept : x{ focal + px * px / focal, px * py / focal, -py }, y{ px * py / focal, focal + py * py / focal, px } {}
};

struct Agreed
{
	Turn turn;
	size_t agree = 0u, moving = 0u, resting = 0u;
	bool roughly = false;
	double Share() const noexcept { return moving != 0u ? static_cast<double>(agree) / static_cast<double>(moving) : 0.0; } // of what moves
};

// Most of a picture turns with the view, some of it stands still on the screen (the interface, a weapon, the car around the driver, the hero
// seen from behind) and some goes its own way. So it is what the largest part that moves agrees on. focals: how far away the picture's plane may be.
// The first of them is what it is taken for, and it's the one that fits best where that one doesn't fit. rough: from how many pixels in the middle on
// it's enough that they agree more or less, 0: never. A hero who walks brings what is near past the camera
template <size_t N, size_t M>
Agreed AgreedOf(const std::array<MotionSample, N>& samples, size_t count, const std::array<double, M>& focals, size_t tries, double rough, double& focal) noexcept
{
	Agreed found;
	focal = focals[0];
	count = (std::min)(count, N);
	std::array<uint16_t, N> moving{};
	static_assert(N < 65536u);
	size_t n = 0u;
	for (size_t i = 0u; i < count; ++i)
	{
		const MotionSample& s = samples[i];
		if (!std::isfinite(s.vx) || !std::isfinite(s.vy))
			continue;
		if (std::fabs(s.vx) + std::fabs(s.vy) < 0.5f)
			++found.resting;
		else
			moving[n++] = static_cast<uint16_t>(i);
	}
	found.moving = n;
	if (n + found.resting < 24u)
		return found;
	const auto off = [](const MotionSample& s, const Axes& t, double f) {
		const Place at = t.Of({ s.x, s.y }, f);
		return Place{ s.x + static_cast<double>(s.vx) - at.x, s.y + static_cast<double>(s.vy) - at.y };
	};
	double loose = 1.0;
	const auto within = [&](const Turn& t, double f) { return (std::max)(1.0, 0.06 * loose * f * std::hypot(t.right, t.down)); };
	const auto agrees = [&](const MotionSample& s, const Axes& t, double f, double reach) {
		const Place d = off(s, t, f);
		return d.x * d.x + d.y * d.y <= reach * reach;
	};

	// What two places say that are far from each other, tried on the others
	Turn best;
	size_t most = 0u;
	const auto look = [&](size_t planes) {
		best = {};
		most = 0u;
		focal = focals[0];
		const size_t step = (std::max)(n / 48u, size_t{ 1u }), check = (std::max)(n / 192u, size_t{ 1u });
		const auto tryAll = [&](double f) {
			for (size_t c = 0u; c < n; c += step)
			{
				std::array<std::array<double, 4u>, 3u> a{};
				for (const size_t i : { c, (c + n / 2u + step * (c / step % 5u)) % n })
				{
					// In the middle of its way, where it goes as far as a small turn takes it
					const MotionSample& s = samples[moving[i]];
					const Moves m(s.x + s.vx * 0.5, s.y + s.vy * 0.5, f);
					for (size_t r = 0u; r < 3u; ++r)
					{
						for (size_t k = r; k < 3u; ++k)
							a[r][k] += m.x[r] * m.x[k] + m.y[r] * m.y[k];
						a[r][3] += m.x[r] * static_cast<double>(s.vx) + m.y[r] * static_cast<double>(s.vy);
					}
				}
				if (!Solve<3u>(a))
					continue;
				const Turn t{ a[0][3], a[1][3], true, a[2][3] };
				if (!(std::fabs(t.right) < 1.0 && std::fabs(t.down) < 1.0 && std::fabs(t.over) < 1.0))
					continue;
				size_t agree = 0u;
				const double reach = within(t, f) * 1.5;
				const Axes axes(t);
				for (size_t i = 0u; i < n; i += check)
					agree += agrees(samples[moving[i]], axes, f, reach);
				if (agree > most)
				{
					most = agree;
					best = t;
					focal = f;
				}
			}
		};
		tryAll(focals[0]);
		for (size_t i = 1u; i < (std::min)(planes, M); ++i)
			if (most * check * 10u < n * 7u)
				tryAll(focals[i]);
		// Then all that agree together, some times
		for (int round = 0; most != 0u && round < 3; ++round)
		{
			std::array<std::array<double, 4u>, 3u> a{};
			const double reach = within(best, focal) * (round == 0 ? 1.5 : 1.0);
			const Axes axes(best);
			size_t agree = 0u;
			for (size_t i = 0u; i < n; ++i)
			{
				const MotionSample& s = samples[moving[i]];
				if (!agrees(s, axes, focal, reach))
					continue;
				++agree;
				const Place d = off(s, axes, focal);
				const Moves m(s.x + s.vx, s.y + s.vy, focal);
				for (size_t r = 0u; r < 3u; ++r)
				{
					for (size_t k = r; k < 3u; ++k)
						a[r][k] += m.x[r] * m.x[k] + m.y[r] * m.y[k];
					a[r][3] += m.x[r] * d.x + m.y[r] * d.y;
				}
			}
			found.agree = agree;
			if (agree < 8u || !Solve<3u>(a))
				break;
			best.right += a[0][3];
			best.down += a[1][3];
			best.over += a[2][3];
		}
		return found.agree >= 8u && found.agree * 10u >= (n + found.resting) * 3u;
	};
	bool agreed = look(tries);
	if (!agreed && rough > 0.0)
	{
		loose = 3.0;
		found.roughly = agreed = look(1u) && std::hypot(best.right, best.down) * focal > rough;
	}
	if (agreed)
		found.turn = { best.right, best.down, true, best.over };
	else
	{
		found.agree = 0u;
		found.turn.known = found.resting * 2u > n + found.resting; // nothing agrees: known only if that is because everything stands still
	}
	return found;
}

template <size_t N>
Turn TurnOf(const std::array<MotionSample, N>& samples, size_t count, double focal) noexcept
{
	double same = 0.0;
	return AgreedOf(samples, count, std::array<double, 1u>{ focal }, 1u, 0.0, same).turn;
}


inline double Focal(double height, double verticalFov) noexcept
{
	return height * 0.5 / std::tan(std::clamp(verticalFov, 0.2, 2.6) * 0.5);
}

// ---- How wide the view is, and how far down the camera looks ---------------------------------------------------------------------------------

// The angle from top to bottom that a game most likely has, in radians: 59 degrees, 90 from left to right at 16:9
inline constexpr double kUsualFov = 1.03;

// Both are seen in the motion between the pictures while the view turns. A wide view goes much further at its edges than in the middle, and one that
// looks down goes over as it turns, for a player turns about the world's upright axis and not the camera's. Without the first a wide view is turned too
// little at its edges, or no turn is found that fits, and without the second none is found from some ten degrees down on. That it can be seen is an idea
// of ReflexWarp and HSF; the way is this mod's own
class Lens
{
public:
	// How the view turned, about the camera's own axes. told: the angle from top to bottom that the game says, 0 where it doesn't
	template <size_t N>
	Turn Observe(const std::array<MotionSample, N>& samples, size_t count, double height, double told) noexcept
	{
		says = told > 0.1 && told < 2.8 ? Focal(1.0, told) : 0.0;
		Choose();
		std::array<double, 8u> focals{ used * height, other * height, 0.89 * height, 0.68 * height, 1.16 * height, 0.51 * height, 1.54 * height, 2.15 * height };
		double focal = 0.0;
		const double rough = 0.006 * height;
		const Agreed is = AgreedOf(samples, count, focals, (known ? lost % 8u == 4u : lost % 4u == 0u) ? focals.size() : lost != 0u ? 2u : 1u, rough, focal);
		lost = is.turn.known && !is.roughly && focal == focals[0] ? 0u : lost + 1u;
		if (!is.turn.known)
			return {};
		if (focal != used * height)
			other = focal / height; // it's probably that one in the next picture, too
		const double moves = std::hypot(is.turn.right, is.turn.down) * focal;
		if (moves > 2.0)
			++turned;
		if (!is.roughly && moves > 0.005 * height && is.agree >= 64u && is.Share() > 0.6)
			Measure(samples, count, height, focal, is.turn);
		Lean(is.turn, focal, is.roughly);
		// By the plane that everything else goes by, too
		if (focal == used * height)
			return is.turn;
		return AgreedOf(samples, count, std::array<double, 1u>{ used * height }, 1u, rough, focal).turn;
	}

	double Away(double height) const noexcept { return used * height; }
	double Fov() const noexcept { return 2.0 * std::atan(0.5 / used); }
	bool Known() const noexcept { return known; }
	// How wide it is isn't about to be found out: what a turn is worth stays as it is
	bool Settled() const noexcept { return known || says > 0.0 || turned >= kEnough; }
	bool Leans() const noexcept { return unsure < kSure * kSure; }
	double Down() const noexcept { return Leans() ? down : 0.0; } // radians, 0 while it isn't known

	// What the hand did, from what the view did: about the world's upright axis
	Turn OfHand(const Turn& t) const noexcept { return { t.right / (std::max)(std::cos(Down()), 0.2), t.down, t.known }; }
	// And back. share: where the frame is between the last two pictures, between: how the view turned from one to the other
	Turn OfView(const Turn& hand, const Turn& between, double share) const noexcept
	{
		const double from = Down() - (Leans() ? between.down * (1.0 - share) : 0.0);
		return from == 0.0 ? hand : About(from, hand);
	}
	static Turn About(double from, const Turn& hand) noexcept
	{
		const double cr = std::cos(hand.right), sr = std::sin(hand.right), cb = std::cos(from), sb = std::sin(from), ca = std::cos(from + hand.down), sa = std::sin(from + hand.down);
		// Rows and columns: to the right, down, ahead
		const double m[3][3] = { { cr, -sr * sa, sr * ca }, { sr * sb, cb * ca + sb * cr * sa, cb * sa - sb * cr * ca }, { -sr * cb, sb * ca - cb * cr * sa, sb * sa + cb * cr * ca } };
		return OfMatrix(m, hand.known);
	}
	// From how the axes of the newer view lie in the older one
	static Turn OfMatrix(const double (&m)[3][3], bool isKnown) noexcept
	{
		return { std::asin(std::clamp(-m[2][0], -1.0, 1.0)), std::atan2(-m[2][1], m[2][2]), isKnown, std::atan2(m[1][0], m[0][0]) };
	}

private:
	static constexpr size_t kKept = 24u, kLeast = 8u, kChanged = 6u;
	static constexpr uint32_t kEnough = 40u;      // pictures of a view that turns
	static constexpr double kApart = 0.06, kOther = 0.1; // of the logarithm
	static constexpr double kSure = 0.12;         // radians

	// Where the picture's plane is, by how much further its edges go than its middle: x = a + p x^2 + q x y - c y and y = b + q y^2 + p x y + c x, where
	// p = a / focal^2 and q = b / focal^2. In heights of the picture
	template <size_t N>
	void Measure(const std::array<MotionSample, N>& samples, size_t count, double height, double focal, const Turn& turn) noexcept
	{
		using Five = std::array<std::array<double, 6u>, 5u>;
		std::array<double, 5u> is{};
		Five sums{};
		double rest = 0.0;
		size_t n = 0u;
		const double reach = (std::max)(1.0, 0.06 * focal * std::hypot(turn.right, turn.down));
		for (int round = 0; round < 4; ++round)
		{
			sums = {};
			rest = 0.0;
			n = 0u;
			for (size_t i = 0u; i < (std::min)(count, N); ++i)
			{
				const MotionSample& s = samples[i];
				if (!std::isfinite(s.vx) || !std::isfinite(s.vy) || std::fabs(s.vx) + std::fabs(s.vy) < 0.5f)
					continue;
				const double x = (s.x + s.vx * 0.5) / height, y = (s.y + s.vy * 0.5) / height;
				const double rows[2][5] = { { 1.0, 0.0, x * x, x * y, -y }, { 0.0, 1.0, x * y, y * y, x } };
				double dx = s.vx, dy = s.vy;
				if (round == 0)
				{
					const Place at = Turned({ s.x, s.y }, turn, focal);
					dx = s.x + dx - at.x;
					dy = s.y + dy - at.y;
				}
				else
					for (size_t k = 0u; k < 5u; ++k)
					{
						dx -= rows[0][k] * is[k];
						dy -= rows[1][k] * is[k];
					}
				if (dx * dx + dy * dy > reach * reach * (round < 2 ? 2.25 : 1.0))
					continue;
				++n;
				rest += dx * dx + dy * dy;
				for (int r = 0; r < 2; ++r)
					for (size_t j = 0u; j < 5u; ++j)
					{
						for (size_t k = j; k < 5u; ++k)
							sums[j][k] += rows[r][j] * rows[r][k];
						sums[j][5] += rows[r][j] * static_cast<double>(r == 0 ? s.vx : s.vy);
					}
			}
			Five a = sums;
			if (n < 48u || !Solve<5u>(a))
				return;
			for (size_t k = 0u; k < 5u; ++k)
				is[k] = a[k][5];
		}
		const double all = is[0] * is[0] + is[1] * is[1];
		if (!(all > 0.0))
			return;
		const double k = (is[0] * is[2] + is[1] * is[3]) / all;
		if (!(k > 0.1 && k < 6.0))
			return;
		// How far off that may be
		const std::array<double, 5u> by{ (is[2] - 2.0 * is[0] * k) / all, (is[3] - 2.0 * is[1] * k) / all, is[0] / all, is[1] / all, 0.0 };
		for (size_t j = 0u; j < 5u; ++j)
			sums[j][5] = by[j];
		if (!Solve<5u>(sums))
			return;
		double off = 0.0;
		for (size_t j = 0u; j < 5u; ++j)
			off += by[j] * sums[j][5];
		off = std::sqrt((std::max)(off * (std::max)(rest / static_cast<double>(2u * n - 5u), 0.0025), 0.0)) * 0.5 / k;
		if (!(off < 0.05))
			return;
		last[seen++ % kKept] = -0.5 * std::log(k);
		Judge();
	}

	void Judge() noexcept
	{
		size_t n = (std::min)(seen, kKept);
		if (known && n >= kChanged)
		{
			// Aiming down the sights, or a cutscene is over
			bool wider = true, narrower = true;
			std::array<double, kKept> newest{};
			for (size_t i = 0u; i < kChanged; ++i)
			{
				newest[i] = last[(seen - 1u - i) % kKept];
				wider = wider && newest[i] < middle - kOther;
				narrower = narrower && newest[i] > middle + kOther;
			}
			if (wider || narrower)
			{
				last = newest;
				seen = n = kChanged;
			}
		}
		if (n < (known ? kChanged : kLeast))
			return;
		const auto middleOf = [n](std::array<double, kKept> of) {
			std::nth_element(of.begin(), of.begin() + static_cast<ptrdiff_t>(n / 2u), of.begin() + static_cast<ptrdiff_t>(n));
			return of[n / 2u];
		};
		const double is = middleOf(last);
		std::array<double, kKept> apart{};
		for (size_t i = 0u; i < n; ++i)
			apart[i] = std::fabs(last[i] - is);
		if (middleOf(apart) > kApart)
			return;
		middle = !known || std::fabs(is - middle) > kOther * 0.5 ? is : middle + (is - middle) * 0.1; // no shiver
		known = true;
	}

	void Choose() noexcept
	{
		static const double usual = Focal(1.0, kUsualFov);
		used = !known ? (says > 0.0 ? says : usual) : says > 0.0 && std::fabs(std::log(says) - middle) < kOther ? says : std::exp(middle);
	}

	// Over against right is how far down it looks. In between it goes on by how far it turned down
	void Lean(const Turn& t, double focal, bool roughly) noexcept
	{
		down += t.down;
		unsure = (std::min)(unsure + 4e-6 + t.down * t.down * 4e-4, 1.0);
		const double by = std::hypot(t.right, t.over);
		if (by * focal > 3.0)
		{
			const double is = std::atan2(t.right < 0.0 ? -t.over : t.over, std::fabs(t.right)), noise = (roughly ? 1e-5 : 2.5e-7) / (by * by) + 4e-4, all = unsure + noise;
			if (std::fabs(is - down) > 3.0 * std::sqrt(all) + 0.1 && ++missed < 4u)
				return;
			if (missed >= 4u)
				unsure = 1.0;
			missed = 0u;
			const double share = unsure / (unsure + noise);
			down += (is - down) * share;
			unsure *= 1.0 - share;
		}
		down = std::clamp(down, -1.5, 1.5);
	}

	std::array<double, kKept> last{}; // logarithms of how far away the plane is, in heights of the picture
	size_t seen = 0u;
	double middle = 0.0, used = Focal(1.0, kUsualFov), other = 1.16, says = 0.0;
	uint32_t turned = 0u, lost = 0u, missed = 0u;
	bool known = false;
	double down = 0.0, unsure = 1.0; // radians, and their square
};


// ---- What the game's own pictures have beyond a frame's edges -------------------------------------------------------------------------------

// A frame that was made lies between two pictures of the game. Their views are turned from its own, so past one of its edges they often have what the
// frame lacks when it is turned. In pixels, all along the edge
struct Beyond
{
	double left = 0.0, top = 0.0, right = 0.0, bottom = 0.0;
};

// The last pixels at each edge of a picture that aren't looked at. A game's outlines and sharpening often leave a line there, which would come into the
// screen when the view turns. The same in src/standalone/shaders/WarpTurn.hlsli
inline constexpr double kRim = 2.0;

// Of a picture whose view is turned by `by` from the frame's
inline Beyond BeyondOf(double width, double height, const Turn& by, double focal) noexcept
{
	const double x = width * 0.5, y = height * 0.5;
	Beyond b{ 1e9, 1e9, 1e9, 1e9 };
	for (const double along : { -1.0, 0.0, 1.0 })
	{
		b.left = (std::min)(b.left, -x - Turned({ -x, y * along }, by, focal).x);
		b.right = (std::min)(b.right, Turned({ x, y * along }, by, focal).x - x);
		b.top = (std::min)(b.top, -y - Turned({ x * along, -y }, by, focal).y);
		b.bottom = (std::min)(b.bottom, Turned({ x * along, y }, by, focal).y - y);
	}
	for (double* side : { &b.left, &b.top, &b.right, &b.bottom })
		*side = (std::max)(*side - 1.0 - kRim, 0.0); // and the last pixel that is has no neighbour to be sampled with
	return b;
}

inline Beyond Most(const Beyond& a, const Beyond& b) noexcept
{
	return { (std::max)(a.left, b.left), (std::max)(a.top, b.top), (std::max)(a.right, b.right), (std::max)(a.bottom, b.bottom) };
}

// How the views of the two pictures are turned from that of a frame between them. seen: from the older one to the newer, share: where the frame is
inline Turn ToNewer(const Turn& seen, double share) noexcept { return Back(seen, share - 1.0); }
inline Turn ToOlder(const Turn& seen, double share) noexcept { return Back(seen, share); }

// ---- What was seen in the last second -------------------------------------------------------------------------------------------------------

// Where a direction is for another view: Turned() without the picture's plane, and so for all around
struct Rotation
{
	double m[3][3] = { { 1.0, 0.0, 0.0 }, { 0.0, 1.0, 0.0 }, { 0.0, 0.0, 1.0 } }; // rows: to the right, down, ahead
	Rotation() = default;
	explicit Rotation(const Turn& t) noexcept
	{
		const Axes a(t);
		const double across[3] = { a.cr, -a.sr * a.sd, a.sr * a.cd }, upright[3] = { 0.0, a.cd, a.sd };
		for (int i = 0; i < 3; ++i)
		{
			m[0][i] = a.co * across[i] - a.so * upright[i];
			m[1][i] = a.so * across[i] + a.co * upright[i];
		}
		m[2][0] = -a.sr, m[2][1] = -a.cr * a.sd, m[2][2] = a.cr * a.cd;
	}
	std::array<double, 3> Of(const std::array<double, 3>& v) const noexcept
	{
		std::array<double, 3> to{};
		for (int i = 0; i < 3; ++i)
			to[i] = m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2];
		return to;
	}
};
// b first
inline Rotation operator*(const Rotation& a, const Rotation& b) noexcept
{
	Rotation c;
	for (int i = 0; i < 3; ++i)
		for (int j = 0; j < 3; ++j)
			c.m[i][j] = a.m[i][0] * b.m[0][j] + a.m[i][1] * b.m[1][j] + a.m[i][2] * b.m[2][j];
	return c;
}
inline Rotation Inverse(const Rotation& r) noexcept
{
	Rotation t;
	for (int i = 0; i < 3; ++i)
		for (int j = 0; j < 3; ++j)
			t.m[i][j] = r.m[j][i];
	return t;
}

// A camera that goes around something instead of standing still (Orbit below)

// What the camera moves by, in the axes of the view that it comes to
struct Way
{
	double x = 0.0, y = 0.0, z = 0.0;
	bool Any() const noexcept { return x != 0.0 || y != 0.0 || z != 0.0; }
	Way operator*(double s) const noexcept { return { x * s, y * s, z * s }; }
};

// Of a camera that turns about a point which stays where it is on the screen: to the right, down and ahead of the camera
inline Way WayOf(const Rotation& by, const Way& about) noexcept
{
	const auto to = by.Of({ about.x, about.y, about.z });
	return { about.x - to[0], about.y - to[1], about.z - to[2] };
}

// Turned() for such a camera. near: 1 / how far away the place is
inline Place Turned(Place p, const Turn& t, double focal, const Way& way, double near_) noexcept
{
	const auto v = Rotation(t).Of({ p.x, p.y, focal });
	const double part = near_ * focal, ahead = v[2] + way.z * part;
	return ahead > focal * 0.05 ? Place{ (v[0] + way.x * part) * focal / ahead, (v[1] + way.y * part) * focal / ahead } : p;
}

// BeyondOf() for a picture that can be turned far away from the frame. byIts: from its view to the frame's. already: what others have, as it may only
// begin where they end. A picture that is higher or lower than the frame has only a part of what is to its side, and isn't counted there
inline Beyond BeyondOf(double width, double height, const Rotation& byIts, double focal, const Beyond& already) noexcept
{
	const double half[2] = { width * 0.5, height * 0.5 }, has[4] = { already.left, already.top, already.right, already.bottom };
	const auto middle = byIts.Of({ 0.0, 0.0, 1.0 });
	const double off[2] = { std::fabs(std::atan2(middle[0], middle[2])), std::fabs(std::asin((std::clamp)(middle[1], -1.0, 1.0))) };
	double b[4]{};
	for (int side = 0; side < 4; ++side)
	{
		const int across = side % 2;
		const double way = side < 2 ? -1.0 : 1.0;
		if (off[1 - across] > half[1 - across] * 0.3 / focal)
			continue;
		double to = 1e9, from = -1e9; // how far it reaches past the edge at least, and where it begins at most
		for (const double end : { -1.0, 1.0 })
			for (const double along : { -1.0, 0.0, 1.0 })
			{
				const auto v = byIts.Of({ half[0] * (across == 0 ? end : along), half[1] * (across == 0 ? along : end), focal });
				const double p = v[2] > focal * 0.35 ? way * v[across] / v[2] * focal - half[across] : way * v[across] > 0.0 ? focal * 2.7 : -1e9; // more than 70 degrees away
				(end == way ? to : from) = end == way ? (std::min)(to, p) : (std::max)(from, p);
			}
		if (from < has[side])
			b[side] = (std::max)(to - 1.0 - kRim, 0.0);
	}
	return { b[0], b[1], b[2], b[3] };
}

// The scene by direction, all around, in a square: an octahedron that is folded open. HostWarpKeep.hlsl writes the game's pictures into it, and where a
// frame has nothing at an edge that it turns towards, nor the two pictures around it, it's taken from there. So a view that turns back finds what it
// had left behind. What is older than a second isn't used: a player who walks sees it from elsewhere by then
class SeenBefore
{
public:
	static constexpr uint32_t kSide = 2048u, kTile = 128u, kTiles = kSide / kTile; // texels: 1.7 thousandths of a radian each in the mean
	static constexpr int32_t kStamps = 2047; // a picture's number is in 16 bits of a float there, from -kStamps to it. 0: nothing

	// Where in the square a direction is, 0 to 1, and back
	static Place Square(const std::array<double, 3>& v) noexcept
	{
		const double sum = std::fabs(v[0]) + std::fabs(v[1]) + std::fabs(v[2]);
		double x = v[0] / sum, y = v[1] / sum;
		if (v[2] < 0.0)
		{
			const double was = x;
			x = (1.0 - std::fabs(y)) * (x < 0.0 ? -1.0 : 1.0);
			y = (1.0 - std::fabs(was)) * (y < 0.0 ? -1.0 : 1.0);
		}
		return { x * 0.5 + 0.5, y * 0.5 + 0.5 };
	}
	static std::array<double, 3> Direction(Place at) noexcept
	{
		double x = at.x * 2.0 - 1.0, y = at.y * 2.0 - 1.0;
		const double z = 1.0 - std::fabs(x) - std::fabs(y);
		if (z < 0.0)
		{
			const double was = x;
			x = (1.0 - std::fabs(y)) * (x < 0.0 ? -1.0 : 1.0);
			y = (1.0 - std::fabs(was)) * (y < 0.0 ? -1.0 : 1.0);
		}
		return { x, y, z };
	}

	// The game's next picture. pair: its number, turn: from the one before to it. ticks: when it was shown, second: how many there are to one
	void Next(uint64_t pair, bool follows, const Turn& turn, int64_t ticks, int64_t second) noexcept
	{
		if (pair <= newest)
			return;
		if (!follows || !turn.known || pair != newest + 1u)
			count = 0u; // from here on nothing is known of what was before
		view = count != 0u ? view * Rotation(turn) : Rotation();
		newest = pair;
		if (++stamp > kStamps)
		{
			stamp = -kStamps;
			fresh = true;
			count = 0u;
		}
		stamp += stamp == 0;
		kept[pair % kKept] = { view, ticks, stamp, false };
		count = (std::min)(count + 1u, kKept);
		while (count > 1u && ticks - kept[(newest - count + 1u) % kKept].at > second)
			--count;
	}
	void Forget() noexcept { count = 0u; }

	// Whether that picture is the newest, and isn't in there yet. The square has to be emptied first where Empties() says so
	bool Wants(uint64_t pair) const noexcept { return count != 0u && pair == newest && !kept[pair % kKept].in; }
	bool Empties() const noexcept { return fresh; }
	void Took() noexcept { kept[newest % kKept].in = true, fresh = false; }
	const Rotation& View() const noexcept { return view; }
	int32_t Stamp() const noexcept { return kept[newest % kKept].stamp; }

	struct Has
	{
		Rotation view;           // from the frame's to the square's
		int32_t from = 0, to = 0; // the stamps that count. 0: there is nothing
		Beyond beyond;
	};
	// For a frame between two pictures, whose view is turned by toNewer from that of the newer one, `pair`. already: what the two have past its edges
	Has Of(uint64_t pair, const Turn& toNewer, double width, double height, double focal, const Beyond& already) const noexcept
	{
		Has has;
		if (count == 0u || pair > newest || pair + count <= newest)
			return has;
		has.view = kept[pair % kKept].view * Rotation(toNewer);
		has.beyond = already;
		const Rotation back = Inverse(has.view);
		for (uint32_t i = 0u; i < count; ++i)
		{
			const Kept& k = kept[(newest - i) % kKept];
			if (!k.in)
				continue;
			has.to = has.to == 0 ? k.stamp : has.to;
			has.from = k.stamp;
			has.beyond = Most(has.beyond, BeyondOf(width, height, back * k.view, focal, has.beyond));
		}
		return has;
	}

	// Which of the square's tiles a picture falls into. A bit for each
	std::array<uint32_t, kTiles> Tiles(double width, double height, double focal) const noexcept
	{
		std::array<uint32_t, kTiles> rows{};
		const double right = width * 0.5 / focal + 0.12, down = height * 0.5 / focal + 0.12; // the places that are tried are less than that apart
		const Rotation to = Inverse(view);
		constexpr int kEach = 8;
		for (uint32_t y = 0u; y < kTiles; ++y)
			for (uint32_t x = 0u; x < kTiles; ++x)
				for (int i = 0; i < (kEach + 1) * (kEach + 1) && (rows[y] >> x & 1u) == 0u; ++i)
				{
					const auto v = to.Of(Direction({ (x + static_cast<double>(i % (kEach + 1)) / kEach) / kTiles, (y + static_cast<double>(i / (kEach + 1)) / kEach) / kTiles }));
					if (v[2] > 0.0 && std::fabs(v[0]) <= right * v[2] && std::fabs(v[1]) <= down * v[2])
						rows[y] |= 1u << x;
				}
		return rows;
	}

private:
	static constexpr uint32_t kKept = 128u; // of the game's pictures: a second of them, or less where there are more than that
	struct Kept
	{
		Rotation view; // from the picture's to the square's
		int64_t at = 0;
		int32_t stamp = 0;
		bool in = false;
	};
	std::array<Kept, kKept> kept{};
	Rotation view;
	uint64_t newest = 0u;
	uint32_t count = 0u;
	int32_t stamp = -kStamps - 1;
	bool fresh = true;
};

// As the shaders take it, WarpTurn.hlsli: the sines
inline void Turning(const Turn& t, float (&out)[4]) noexcept
{
	out[0] = static_cast<float>(std::sin(t.right));
	out[1] = static_cast<float>(std::sin(t.down));
	out[2] = static_cast<float>(std::sin(t.over));
	out[3] = 0.0f;
}

// What src/standalone/shaders/WarpPicture.hlsli goes by
struct PictureConstants
{
	float size[2], real[2];
	float turn[4];
	float focal, rim[3];
	float toNewer[4], toOlder[4], beyond[4];
};
static_assert(sizeof(PictureConstants) == 96u);
// And with REMEMBERS: rows of SeenBefore::Has::view. Behind the first two are the stamps that count
struct RecallConstants
{
	PictureConstants picture;
	float view[3][4];
};
static_assert(sizeof(RecallConstants) == 144u);

// And with ORBITS
struct OrbitConstants
{
	PictureConstants picture;
	float look[3][4];
	float way[3], nearest;
	float wayNewer[3], middle;
	float wayOlder[3], unused;
};
static_assert(sizeof(OrbitConstants) == 192u);

// turn: what the frame is turned by, seen and share: as above. newer, older: 0 if that picture isn't there, 2 if it has no interface, 1 otherwise
inline PictureConstants ConstantsOf(uint32_t width, uint32_t height, double focal, const Turn& turn, const Turn& seen, double share, int newer, int older) noexcept
{
	PictureConstants c{};
	c.size[0] = static_cast<float>(width);
	c.size[1] = static_cast<float>(height);
	c.focal = static_cast<float>(focal);
	Turning(turn, c.turn);
	// A place of the frame is found in one of the pictures by the turn from that picture's view to the frame's
	const Turn toNewer = ToNewer(seen, share), toOlder = ToOlder(seen, share);
	Turning(Back(toNewer, 1.0), c.toNewer);
	Turning(Back(toOlder, 1.0), c.toOlder);
	Beyond past;
	if (seen.known && newer != 0)
	{
		c.real[0] = static_cast<float>(newer);
		past = BeyondOf(width, height, toNewer, focal);
	}
	if (seen.known && older != 0)
	{
		c.real[1] = static_cast<float>(older);
		past = Most(past, BeyondOf(width, height, toOlder, focal));
	}
	c.beyond[0] = static_cast<float>(past.left);
	c.beyond[1] = static_cast<float>(past.top);
	c.beyond[2] = static_cast<float>(past.right);
	c.beyond[3] = static_cast<float>(past.bottom);
	return c;
}

// about: what the camera goes around, in parts of where the picture begins, as NearAt() has it
inline OrbitConstants OrbitOf(const PictureConstants& c, const Turn& turn, const Turn& seen, double share, const Way& about) noexcept
{
	OrbitConstants o{};
	o.picture = c;
	const Rotation toFrame(turn), toNewer(Back(ToNewer(seen, share), 1.0)), toOlder(Back(ToOlder(seen, share), 1.0)), whole = toNewer * toFrame;
	const auto put = [](const Way& way, float (&to)[3]) { to[0] = static_cast<float>(way.x), to[1] = static_cast<float>(way.y), to[2] = static_cast<float>(way.z); };
	const Way way = WayOf(whole, about);
	const double at[3] = { way.x, way.y, way.z };
	for (int i = 0; i < 3; ++i)
	{
		for (int j = 0; j < 3; ++j)
			o.look[i][j] = static_cast<float>(whole.m[i][j]);
		o.look[i][3] = static_cast<float>(at[i]);
	}
	put(WayOf(toFrame, about), o.way);
	put(WayOf(toNewer, about), o.wayNewer);
	put(WayOf(toOlder, about), o.wayOlder);
	o.nearest = static_cast<float>((std::min)(2.5 / about.z, 1.0));
	o.middle = static_cast<float>(about.z);
	return o;
}

// ---- The picture's dark rim -----------------------------------------------------------------------------------------------------------------

// How light a place of the picture is, and the place that its motion goes to in the picture before
struct Light
{
	float now = 0.0f, before = 0.0f;
};

// Many games darken their picture towards the corners. That is done to the picture and not to the scene, so it stays where it is while the view turns,
// and a frame that is turned would take it along. What a place of the scene loses on its way outwards says how much it is: the logarithm of the light
// falls by first * r + second * r^2 + third * r^3, where r is the square of how far from the middle it is, 1 in the corners. The third is for a rim that
// begins late and falls fast then
class Rim
{
public:
	template <size_t N>
	void Observe(const std::array<MotionSample, N>& samples, const std::array<Light, N>& light, const Turn& turn, double width, double height, double focal,
		const float* nearness = nullptr, const Way& way = {}) noexcept
	{
		if (!turn.known || !(std::hypot(turn.right, turn.down) * focal > 3.0))
			return;
		const double all = 4.0 / (width * width + height * height);
		std::array<Row, N> falls;
		size_t n = 0u;
		Row mean{};
		const Axes axes(turn);
		for (size_t i = 0u; i < N; ++i)
		{
			const MotionSample& s = samples[i];
			const double x = s.x + static_cast<double>(s.vx), y = s.y + static_cast<double>(s.vy);
			if (!(light[i].now > 0.02f) || !(light[i].before > 0.02f) || !std::isfinite(x) || !std::isfinite(y) || std::fabs(x) > width * 0.5 - 8.0 || std::fabs(y) > height * 0.5 - 8.0)
				continue;
			const Place was = nearness && way.Any() ? Turned({ s.x, s.y }, turn, focal, way, (std::max)(nearness[i], 0.0f)) : axes.Of({ s.x, s.y }, focal);
			if (std::hypot(was.x - x, was.y - y) > 1.0 + 0.1 * std::hypot(s.vx, s.vy))
				continue; // it stands still, or goes its own way
			const double r = (s.x * static_cast<double>(s.x) + s.y * static_cast<double>(s.y)) * all, before = (x * x + y * y) * all;
			const Row f{ r - before, r * r - before * before, r * r * r - before * before * before, std::log(static_cast<double>(light[i].before) / light[i].now) };
			if (std::fabs(f[3]) > 0.4)
				continue;
			falls[n++] = f;
			for (size_t k = 0u; k < 4u; ++k)
				mean[k] += f[k];
		}
		if (n < 96u)
			return;
		for (double& k : mean) // the whole picture may get lighter
			k /= static_cast<double>(n);
		for (Row& row : sums)
			for (double& sum : row)
				sum *= kKept;
		for (size_t i = 0u; i < n; ++i)
			for (size_t k = 0u; k < 4u; ++k)
				for (size_t j = 0u; j < 4u; ++j)
					sums[k][j] += (falls[i][k] - mean[k]) * (falls[i][j] - mean[j]);
		many = many * kKept + static_cast<double>(n);
		if (many < 2000.0)
			return;
		// The three are much alike, so that by themselves the readings' noise would throw them about. How large the third may be is known beforehand, about
		// 2, and that counts as one more reading: the noisier the others are, the more. And where the three make no sense, there is no third
		std::array<double, 3> is{};
		double rest = sums[3][3] / many, off = 1.0;
		bool plain = false;
		for (const double known : { 1.0, 1.0, 1e30 })
		{
			if (plain && known > 1.0)
				break;
			if (!Solve(known > 1.0 ? known : rest / 4.0, is, rest, off))
				return;
			const auto at = [&is](double r) { return (is[0] + (is[1] + is[2] * r) * r) * r; };
			const double corner = at(1.0);
			// In the corners it has to be plain, and nowhere may it get lighter outwards by much
			plain = off < 0.05 && corner > (std::max)(0.05, 4.0 * off) && corner < 4.0 && at(0.25) > -0.2 * corner && at(0.5) > at(0.25) && at(0.75) > at(0.5) && corner > at(0.75) * 0.95 &&
				(known == 1.0 || is[0] > -0.3 * corner);
		}
		for (size_t k = 0u; k < 3u; ++k)
			falling[k] += ((plain ? is[k] : 0.0) - falling[k]) * 0.1;
	}
	double First() const noexcept { return Of(0u); }
	double Second() const noexcept { return Of(1u); }
	double Third() const noexcept { return Of(2u); }
	double Corner() const noexcept { return 1.0 - std::exp(-First() - Second() - Third()); } // how much of the light is gone there

private:
	using Row = std::array<double, 4>; // what goes with the first, the second and the third, and the light

	double Of(size_t k) const noexcept { return std::fabs(falling[0] + falling[1] + falling[2]) < 0.01 ? 0.0 : falling[k]; }

	// rest: what the readings are off by, squared. off: how sure the light in the corners is
	bool Solve(double known, std::array<double, 3>& is, double& rest, double& off) const noexcept
	{
		// The last two columns: the light, and what the light in the corners is made of
		double m[3][5];
		for (size_t k = 0u; k < 3u; ++k)
		{
			for (size_t j = 0u; j < 4u; ++j)
				m[k][j] = sums[k][j] + (k == 2u && j == 2u ? known : 0.0);
			m[k][4] = 1.0;
		}
		for (size_t k = 0u; k < 3u; ++k)
		{
			if (!(m[k][k] > 1e-9 * sums[k][k]) || !(sums[k][k] > 0.0))
				return false;
			for (size_t row = 0u; row < 3u; ++row)
				if (row != k)
					for (size_t j = 5u; j-- > k;)
						m[row][j] -= m[k][j] * m[row][k] / m[k][k];
		}
		double left = sums[3][3], spread = 0.0;
		for (size_t k = 0u; k < 3u; ++k)
		{
			is[k] = m[k][3] / m[k][k];
			left -= is[k] * sums[k][3];
			spread += m[k][4] / m[k][k];
		}
		rest = (std::max)(left, 0.0) / many;
		off = std::sqrt((std::max)(rest * spread, 0.0));
		return true;
	}

	static constexpr double kKept = 0.99; // of what the pictures before said
	std::array<Row, 4> sums{};
	double many = 0.0;
	std::array<double, 3> falling{};
};

// ---- The hero seen from behind --------------------------------------------------------------------------------------------------------------

// What stands still in the middle of the screen while the view turns is mostly one thing: a hero seen from behind, a weapon, a wheel. Its arms and its
// cloak move, so by its motion only a part of it stands still, and held in patches it is torn. So it is held as a whole or not at all, by how much of it
// stands still. The motion at kX times kY places says where it is: what stood still there belongs to it until the scene behind it is seen in its place
class Figure
{
public:
	static constexpr uint32_t kX = 32u, kY = 18u, kCells = kX * kY;
	enum class Cell : uint8_t
	{
		AsItIs,  // each pixel by itself
		Held,
		Dropped,
		Edge     // of what is held: by itself, but sooner
	};

	// shown: how much of each place stands still by the pictures, below 0 where they can't tell. Null: nothing is known of that
	// nearness, way: of a camera that goes around the hero, Turned() for it. What is as near as the hero says nothing then, it hardly moves anyway
	void Learn(const std::array<MotionSample, kCells>& samples, const float* shown, const Turn& turn, double focal, const float* nearness = nullptr, const Way& way = {}) noexcept
	{
		if (!turn.known)
			return;
		if (Unsure(samples, turn, focal))
			return;
		for (uint32_t i = 0u; i < kCells; ++i)
		{
			const MotionSample& s = samples[i];
			const Place at = nearness && way.Any() ? Turned({ s.x, s.y }, turn, focal, way, (std::max)(nearness[i], 0.0f)) : Turned({ s.x, s.y }, turn, focal);
			const double moves = std::hypot(at.x - s.x, at.y - s.y); // if it turned with the view
			if (!(moves > 1.5) || !std::isfinite(s.vx) || !std::isfinite(s.vy))
				continue;
			const bool now = (std::min)(std::hypot(double{ s.vx }, double{ s.vy }), std::hypot(s.vx - sways.x, s.vy - sways.y)) < moves * 0.35 || (shown && shown[i] > 0.5f), turned = !now && std::hypot(at.x - s.x - s.vx, at.y - s.y - s.vy) < moves * 0.35;
			const auto to = [&](float& what, bool on, float rate) { what += ((on ? 1.0f : 0.0f) - what) * rate * static_cast<float>((std::min)(moves / 4.0, 1.0)); };
			to(still[i], now, now ? 0.2f : 0.3f);
			if (now || turned)
				to(belongs[i], now, now ? 0.2f : 0.1f);
		}
		Find();
	}

	Cell At(uint32_t x, uint32_t y) const noexcept { return cells[y * kX + x]; }
	Place Sway() const noexcept { return sways; } // how what is held moves by itself, in pixels to the picture before. 0, 0: it stands still
	// Two bits for each, for WarpHold.hlsl
	std::array<uint32_t, kCells / 16u> Packed() const noexcept
	{
		std::array<uint32_t, kCells / 16u> bits{};
		for (uint32_t i = 0u; i < kCells; ++i)
			bits[i / 16u] |= static_cast<uint32_t>(cells[i]) << (i % 16u * 2u);
		return bits;
	}

private:
	using Mask = std::array<bool, kCells>;

	// A weapon sways after the view. Where a turn begins and ends that is a good part of how the view moves, or more, and taken for something that
	// doesn't stand still the weapon would be let go with the scene. All of it moves alike, though: as the middle one of its places. True: for a
	// moment it goes as the scene does, as when the view turns back. Whether it is the scene by now is seen in one of the next pictures
	bool Unsure(const std::array<MotionSample, kCells>& samples, const Turn& turn, double focal) noexcept
	{
		const Place last = sways;
		sways = {};
		const double slow = focal * 0.02; // 12 pixels with 720 lines, for the usual view
		std::array<double, kCells> x, y;
		size_t n = 0u, on = 0u;
		Place goesOn{}; // of the places that go on as the weapon did: of a small one that is only some of them, once it has moved
		for (uint32_t i = 0u; whole && i < kCells; ++i)
			if (belongs[i] > 0.4f && (cells[i] == Cell::Held || cells[i] == Cell::Edge) && std::isfinite(samples[i].vx) && std::isfinite(samples[i].vy))
			{
				x[n] = samples[i].vx;
				y[n++] = samples[i].vy;
				if (std::hypot(x[n - 1u] - last.x, y[n - 1u] - last.y) < slow * 0.2)
				{
					goesOn.x += x[n - 1u];
					goesOn.y += y[n - 1u];
					++on;
				}
			}
		if (n < 4u)
			return false;
		const auto middle = [n](std::array<double, kCells>& of) {
			std::nth_element(of.begin(), of.begin() + static_cast<ptrdiff_t>(n / 2u), of.begin() + static_cast<ptrdiff_t>(n));
			return of[n / 2u];
		};
		const Place by = on * 3u >= n ? Place{ goesOn.x / static_cast<double>(on), goesOn.y / static_cast<double>(on) } : Place{ middle(x), middle(y) };
		const Place view = Turned({ 0.0, 0.0 }, turn, focal);
		const double moves = std::hypot(view.x, view.y);
		if (std::hypot(by.x - view.x, by.y - view.y) > moves * 0.35)
		{
			sways = by;
			unsure = 0u;
			return false;
		}
		// The scene would be seen where it was from one picture to the next, with a jump in how its places move
		if (moves < slow && std::hypot(by.x - last.x, by.y - last.y) < slow * 0.2 && unsure < 8u)
		{
			sways = by;
			++unsure;
			return true;
		}
		return false;
	}
	// Whether it is so for the place and its four neighbours, or for one of them. outside: what there is beyond the screen, next to each place
	static Mask Around(const Mask& m, bool all, const Mask& outside) noexcept
	{
		Mask out{};
		for (uint32_t y = 0u; y < kY; ++y)
			for (uint32_t x = 0u; x < kX; ++x)
			{
				const uint32_t i = y * kX + x;
				const bool own = m[i], left = x ? m[i - 1u] : outside[i], right = x + 1u < kX ? m[i + 1u] : outside[i], up = y ? m[i - kX] : outside[i],
					down = y + 1u < kY ? m[i + kX] : outside[i];
				out[i] = all ? own && left && right && up && down : own || left || right || up || down;
			}
		return out;
	}

	void Find() noexcept
	{
		cells = {};
		Mask some{};
		for (uint32_t i = 0u; i < kCells; ++i)
			some[i] = belongs[i] > 0.4f;
		some = Around(Around(some, false, some), true, some); // the gaps of one place belong to it

		// The largest one that comes into the middle, or below it
		Mask seen{}, best{};
		uint32_t most = 0u;
		std::array<uint16_t, kCells> open;
		for (uint32_t from = 0u; from < kCells; ++from)
		{
			if (!some[from] || seen[from])
				continue;
			Mask one{};
			uint32_t left = 0u, count = 0u;
			bool middle = false;
			open[left++] = static_cast<uint16_t>(from);
			seen[from] = true;
			while (left != 0u)
			{
				const uint32_t i = open[--left], x = i % kX, y = i / kX;
				one[i] = true;
				++count;
				middle |= x >= 11u && x < 21u && y >= 6u;
				const auto go = [&](uint32_t to) {
					if (some[to] && !seen[to])
					{
						seen[to] = true;
						open[left++] = static_cast<uint16_t>(to);
					}
				};
				if (x) go(i - 1u);
				if (x + 1u < kX) go(i + 1u);
				if (y) go(i - kX);
				if (y + 1u < kY) go(i + kX);
			}
			if (middle && count > most)
			{
				most = count;
				best = one;
			}
		}
		if (most < 6u || most * 10u > kCells * 6u) // a crosshair, or a menu
		{
			whole = false;
			return;
		}
		uint32_t stands = 0u;
		for (uint32_t i = 0u; i < kCells; ++i)
			stands += best[i] && still[i] > 0.5f;
		whole = stands * 100u > most * (whole ? 40u : 55u);
		const Mask inside = Around(best, true, best);
		for (uint32_t i = 0u; i < kCells; ++i)
			if (best[i])
				cells[i] = !whole ? Cell::Dropped : inside[i] ? Cell::Held : Cell::Edge;
	}

	std::array<float, kCells> still{}, belongs{};
	std::array<Cell, kCells> cells{};
	Place sways{};
	uint32_t unsure = 0u; // pictures in a row
	bool whole = false;
};

// ---- How old what a picture shows of the hand is ---------------------------------------------------------------------------------------------

// From the last pictures and how the view turned between them, against what the hand did. Input: MouseTrack or StickTrack
class InputAge
{
public:
	explicit InputAge(int64_t ticksPerSecond) noexcept : second(static_cast<double>(ticksPerSecond)) {}

	template <class Track>
	void Add(const Track& input, int64_t before, int64_t at, const Turn& turn) noexcept
	{
		seen[count % kSeen] = { before, at, turn.right, turn.down };
		++count;
		if (count % (known ? 12u : 4u) == 0u)
			Fit(input);
	}
	bool Follows(int64_t before) const noexcept { return count != 0u && seen[(count - 1u) % kSeen].at == before; }
	void Break() noexcept { count = 0u; }
	bool Known() const noexcept { return known; }
	double Seconds() const noexcept { return age; }
	double Uneven() const noexcept { return uneven; } // by how much it differs from picture to picture, in seconds
	size_t Glide() const noexcept { return glide; }   // how the camera goes after the hand, one of Glides

	// Against the last pictures, this one among them: far over the middle one by how far they are from it otherwise
	bool Late(int64_t took) const noexcept
	{
		std::array<int64_t, 9> last{};
		if (count < last.size())
			return false;
		for (size_t i = 0u; i < last.size(); ++i)
		{
			const Seen& s = seen[(count - 1u - i) % kSeen];
			last[i] = s.at - s.before;
		}
		std::sort(last.begin(), last.end());
		const int64_t usual = last[4];
		for (int64_t& t : last)
			t = t > usual ? t - usual : usual - t;
		std::sort(last.begin(), last.end());
		return static_cast<double>(took - usual) > (std::max)(static_cast<double>(last[4]) * kLate, static_cast<double>(usual) * kLateLeast);
	}

private:
	static constexpr size_t kSeen = 48u;
	static constexpr double kAgeStep = 0.002, kAgeMost = 0.16;
	static constexpr double kExplained = 0.8;   // of what the view turned, by the hand
	static constexpr double kLate = 3.0, kLateLeast = 0.08; // times how far the last pictures are from the middle one, and of what that one took
	static constexpr double kGlides = 0.6, kGlidesLeast = 0.004, kGlidesBeside = 0.9; // of what isn't explained, for another way to go after the hand
	static constexpr int kVotes = 3;
	static constexpr double kUnevenMost = 0.015; // that it's taken to be, by how well one age fits all pictures

	struct Seen
	{
		int64_t before, at;
		double right, down;
	};

	int64_t Ticks(double seconds) const noexcept { return static_cast<int64_t>(seconds * second); }

	static constexpr size_t kSteps = static_cast<size_t>(kAgeMost / kAgeStep) + 1u;
	using Costs = std::array<double, kSteps>;

	// The share of the turns that the hand doesn't explain when it is so and so old in every picture, for each age
	template <class Track>
	Costs CostsOf(const Track& input, size_t gliding, size_t n) const noexcept
	{
		struct Sums { double xx = 0.0, xr = 0.0, yy = 0.0, yd = 0.0; };
		std::array<Sums, kSteps> sums{};
		std::array<Counts, kSteps> ends[2];
		double rr = 0.0, dd = 0.0;
		for (size_t i = count - n; i < count; ++i)
		{
			const Seen& s = seen[i % kSeen];
			if (i == count - n || seen[(i - 1u) % kSeen].at != s.before)
				input.Back(s.before, Ticks(kAgeStep), gliding, ends[i & 1u]);
			input.Back(s.at, Ticks(kAgeStep), gliding, ends[~i & 1u]);
			for (size_t a = 0u; a < kSteps; ++a)
			{
				const Counts moved = ends[~i & 1u][a] - ends[i & 1u][a];
				sums[a].xx += moved.x * moved.x;
				sums[a].xr += moved.x * s.right;
				sums[a].yy += moved.y * moved.y;
				sums[a].yd += moved.y * s.down;
			}
			rr += s.right * s.right;
			dd += s.down * s.down;
		}
		Costs cost;
		for (size_t a = 0u; a < kSteps; ++a)
		{
			const Sums& m = sums[a];
			cost[a] = m.xx < 400.0 || rr + dd <= 0.0 ? 1.0 :
				(std::max)((rr - m.xr * m.xr / m.xx) + (m.yy > 100.0 ? dd - m.yd * m.yd / m.yy : dd), 0.0) / (rr + dd);
		}
		return cost;
	}

	template <class Track>
	void Fit(const Track& input) noexcept
	{
		const size_t n = (std::min)(count, kSeen);
		if (n < 16u || input.Empty())
			return;
		double turned = 0.0;
		for (size_t i = count - n; i < count; ++i)
			turned += std::hypot(seen[i % kSeen].right, seen[i % kSeen].down);
		if (turned < 0.05)
			return; // three degrees: nothing to go by
		const auto leastOf = [](const Costs& c) { return static_cast<int>(std::min_element(c.begin(), c.end()) - c.begin()); };
		Costs cost = CostsOf(input, glide, n);
		int best = leastOf(cost);
		// One other way to go after the hand each time, once it glides one beside it. To glide at all has to tell clearly more
		constexpr size_t kAll = Glides::kSeconds.size();
		other = glide == 0u ? other % (kAll - 1u) + 1u : other == glide - 1u && glide + 1u < kAll ? glide + 1u : glide - 1u;
		{
			const Costs others = CostsOf(input, other, n);
			const double is = cost[static_cast<size_t>(best)], would = others[static_cast<size_t>(leastOf(others))];
			int& vote = votes[other];
			vote = (glide == 0u ? would < is * kGlides && is - would > kGlidesLeast : other == 0u ? would < is * 1.05 : would < is * kGlidesBeside) ? vote + 1 : 0;
			if (vote >= kVotes)
			{
				votes = {};
				glide = other;
				cost = others;
				best = leastOf(cost);
				fits = 0u;
			}
		}
		const double least = cost[static_cast<size_t>(best)];
		// What is left of the turns at the best age is a hand's speed times how far a picture's input is off that age, at both of its ends
		const double period = static_cast<double>(seen[(count - 1u) % kSeen].at - seen[(count - n) % kSeen].before) / second / static_cast<double>(n);
		uneven = (std::min)(std::sqrt(least * 0.5) * period, kUnevenMost);
		if (least > 1.0 - kExplained || best == 0 || best == static_cast<int>(kSteps) - 1)
			return;
		// An even movement fits every age alike: a wrong one has to be clearly worse
		const auto beside = [&](int off) { return cost[static_cast<size_t>(std::clamp(best + off, 0, static_cast<int>(kSteps) - 1))]; };
		if ((std::min)(beside(-10), beside(10)) < least + (glide == 0u ? 0.03 : 0.012))
			return;
		const double bend = beside(-1) - 2.0 * least + beside(1);
		const double fine = bend > 1e-12 ? std::clamp(0.5 * (beside(-1) - beside(1)) / bend, -0.5, 0.5) : 0.0;
		ages[fits++ % ages.size()] = (best + fine) * kAgeStep;
		if (fits < 3u)
			return;
		std::array<double, 7> sorted = ages;
		const size_t kept = (std::min)(fits, ages.size());
		std::sort(sorted.begin(), sorted.begin() + static_cast<ptrdiff_t>(kept));
		const double middle = sorted[kept / 2u];
		age = !known || std::fabs(middle - age) > 0.02 ? middle : age + (middle - age) * 0.2;
		known = true;
	}

	double second;
	std::array<Seen, kSeen> seen{};
	size_t count = 0u, fits = 0u;
	std::array<double, 7> ages{};
	double age = 0.0, uneven = 0.0; // seconds
	bool known = false;
	size_t glide = 0u, other = 0u;
	std::array<int, Glides::kSeconds.size()> votes{};
};

// ---- What the mouse does to the view -------------------------------------------------------------------------------------------------------

class MouseLook
{
public:
	explicit MouseLook(int64_t ticksPerSecond) noexcept : second(static_cast<double>(ticksPerSecond)), age(ticksPerSecond) {}

	// The game showed a picture at `at` and the one before it at `before`, and the view turned by `turn` between them
	void Observe(const MouseTrack& mouse, int64_t before, int64_t at, const Turn& turn) noexcept
	{
		hadBefore = hadNow;
		hadNow = mouse.At(at - Ticks(age.Seconds()), age.Glide());
		offBefore = offNow;
		if (!turn.known || at <= before || static_cast<double>(at - before) > second * 0.25 || std::hypot(turn.right, turn.down) > kCut)
		{
			Break();
			return;
		}
		if (!age.Follows(before))
		{
			spanFrom = 0;
			hadBefore = mouse.At(before - Ticks(age.Seconds()), age.Glide());
			offBefore = {};
		}
		age.Add(mouse, before, at, turn);
		Follow(static_cast<double>(at - before) / second, turn);

		// Turns against counts, over spans that are long against the steps that the counts come in. A picture that the game was late with has an
		// older mouse than the others, by as much as nobody can tell: no span begins or ends there
		const bool wasLate = late;
		late = age.Late(at - before);
		if (late)
		{
			spanFrom = 0;
			return;
		}
		if (spanFrom == 0)
		{
			BeginSpan(wasLate ? at : before);
			if (wasLate)
				return;
		}
		spanRight += turn.right;
		spanDown += turn.down;
		++spanPictures;
		const double lasts = static_cast<double>(at - spanFrom) / second;
		if (!age.Known() || lasts < kSpan)
			return;
		const Counts moved = mouse.At(at - Ticks(age.Seconds()), age.Glide()) - mouse.At(spanFrom - Ticks(age.Seconds()), age.Glide());
		// And against how unevenly old the mouse in the game's pictures is: the counts at the two ends can be this span's or the next one's. Where
		// that is much of them, a longer one tells more
		const auto either = [&](int64_t end) {
			const Counts c = mouse.At(end - Ticks(age.Seconds() - age.Uneven()), age.Glide()) - mouse.At(end - Ticks(age.Seconds() + age.Uneven()), age.Glide());
			return std::hypot(c.x, c.y) * 0.5;
		};
		if ((lasts < kSpanMost || spanPictures < kSpanPictures) && std::hypot(either(at), either(spanFrom)) > kUnsure * std::hypot(moved.x, moved.y))
			return;
		// One picture that is much later than the others has an older mouse than that, and is on time again in the next one. A miss counts when that
		// one misses as well
		const auto misses = [](double turned, double counts, const warp_probe::AxisCalibrator& axis) {
			return axis.IsKnown() && std::fabs(counts) >= 0.5 && !axis.Fits(counts, turned);
		};
		if (!missed && (misses(spanRight, moved.x, right) || misses(spanDown, moved.y, down)))
		{
			missed = true;
			return;
		}
		const auto ms = static_cast<uint64_t>(static_cast<double>(at) * 1000.0 / second);
		// Counts next to the span's ends say whether the view can still be following the mouse
		const Counts around = mouse.At(at) - mouse.At(spanFrom - Ticks(2.0 * age.Seconds() + 0.05));
		const bool quiet = std::fabs(around.x) + std::fabs(around.y) < 1.0;
		right.Measure(std::fabs(moved.x) < 0.5 ? 0.0 : moved.x, spanRight, quiet, ms);
		down.Measure(std::fabs(moved.y) < 0.5 ? 0.0 : moved.y, spanDown, quiet, ms);
		BeginSpan(at);
		ready = right.IsTrusted() || (ready && right.Trust() >= kLetGo);
	}

	// The game's next picture doesn't follow from its last: a cut, a pause
	void Break() noexcept
	{
		age.Break();
		spanFrom = 0;
		late = false;
	}

	double AgeSeconds() const noexcept { return age.Known() ? age.Seconds() : 0.0; }
	bool Ready() const noexcept { return age.Known() && ready; }
	double GlideSeconds() const noexcept { return Glides::kSeconds[age.Glide()]; }
	double PerCount() const noexcept { return right.PerUnit(); }
	int Trust() const noexcept { return right.Trust(); }

	// Where the view that follows the mouse would be by now, for what comes next
	Counts Now(const MouseTrack& mouse, int64_t now) const noexcept { return mouse.Now(now, age.Glide()); }

	// What a frame between the last two pictures has to turn by for the mouse to be where it is now. share: 1 is the newer picture
	Turn Missing(double share, Counts now) const noexcept
	{
		if (!age.Known())
			return {};
		const Counts moved = now - (hadBefore + (hadNow - hadBefore) * share);
		const Counts off = offBefore + (offNow - offBefore) * share;
		return { moved.x * right.WeightedScale() - off.x, moved.y * down.WeightedScale() - off.y, true };
	}

	// The same for the pictures after those, which the game showed at `before` and `at`. The graphics card is still at the motion between them, so
	// how far the view did turn isn't known yet, and it is taken to have followed the mouse. before = 0: the newer one doesn't follow from the other
	Turn Ahead(const MouseTrack& mouse, int64_t before, int64_t at, double share, Counts now) const noexcept
	{
		if (!age.Known())
			return {};
		const Counts has = mouse.At(at - Ticks(age.Seconds()), age.Glide()), had = before != 0 ? mouse.At(before - Ticks(age.Seconds()), age.Glide()) : has;
		const Counts moved = now - (had + (has - had) * share);
		const Counts off = before != 0 ? offNow * (1.0 - share * (1.0 - kOffKept)) : Counts{};
		return { moved.x * right.WeightedScale() - off.x, moved.y * down.WeightedScale() - off.y, true };
	}

private:
	static constexpr double kCut = 0.6;         // radians in one picture: a cut, a map
	static constexpr double kSpan = 0.04, kSpanMost = 0.2; // seconds
	static constexpr int kSpanPictures = 3;     // or as many, where the game shows few
	static constexpr double kUnsure = 0.12;     // of a span's counts
	static constexpr int kLetGo = 4;            // of the calibration's trust, which begins at 10 and loses 3 with a span that doesn't fit
	static constexpr double kUneven = 0.006;    // seconds that the mouse in a picture may be older or younger than usual
	static constexpr double kOffKept = 0.8;     // of what a picture was off, in the next one

	int64_t Ticks(double seconds) const noexcept { return static_cast<int64_t>(seconds * second); }

	void BeginSpan(int64_t from) noexcept
	{
		spanFrom = from;
		spanRight = spanDown = 0.0;
		spanPictures = 0;
		missed = false;
	}

	// The mouse in a picture isn't always equally old. A few milliseconds are pixels in a quick turn, and would be seen as a shiver: how far the
	// view did turn says where it is against where it would be. Only as far as that explains it, though: a recoil isn't to be taken back
	void Follow(double seconds, const Turn& turn) noexcept
	{
		const Counts moved = hadNow - hadBefore;
		const auto one = [&](double off, double turned, double counts, const warp_probe::AxisCalibrator& axis) {
			const double told = counts * axis.PerUnit(), most = std::fabs(told) / seconds * kUneven;
			return axis.IsTrusted() ? std::clamp(off * kOffKept + turned - told, -most, most) : 0.0;
		};
		offNow = { one(offBefore.x, turn.right, moved.x, right), one(offBefore.y, turn.down, moved.y, down) };
	}

	double second;
	InputAge age;
	bool ready = false;
	int64_t spanFrom = 0;
	double spanRight = 0.0, spanDown = 0.0;
	int spanPictures = 0;
	bool missed = false; // the picture before didn't fit
	bool late = false; // the last picture was
	Counts hadBefore, hadNow; // the mouse in the last two pictures
	Counts offBefore, offNow; // and how far the views were off that, in radians
	warp_probe::AxisCalibrator right, down;
};

// ---- What a gamepad's right stick does to it ------------------------------------------------------------------------------------------------

// A stick says how quickly to turn and not how far. So what is kept is how far it was pushed, over time: in thousandths of a second of a stick that is
// pushed all the way. To the right and down
class StickTrack
{
public:
	explicit StickTrack(int64_t ticksPerSecond) noexcept : longest(ticksPerSecond / 20), second(static_cast<double>(ticksPerSecond)) {}

	// Where the stick is now, each way from -1 to 1
	void Add(int64_t at, double x, double y) noexcept
	{
		if (count != 0u && at < Last().at)
			at = Last().at;
		const Counts is = Pushed(x, y);
		if (is.x != 0.0 || is.y != 0.0)
			moved = at;
		const Counts sum = count != 0u ? Since(Last(), at, 0u) : Counts{};
		Glides glides;
		if (count != 0u)
		{
			glides = Last().glides;
			const double seconds = static_cast<double>(at - Last().at) / second, pushed = (std::min)(seconds, static_cast<double>(longest) / second);
			glides.Go(Last().pushed * 1000.0, pushed);
			glides.Go({}, seconds - pushed);
		}
		events[count++ % kKept] = { at, sum, is, glides };
	}

	Counts At(int64_t at, size_t glide = 0u) const noexcept { return count == 0u ? Counts{} : From(After(at), at, glide); }
	template <size_t N>
	void Back(int64_t at, int64_t each, size_t glide, std::array<Counts, N>& out) const noexcept { Backwards(*this, at, each, glide, out); }

private:
	template <class Track, size_t N>
	friend void Backwards(const Track& track, int64_t at, int64_t each, size_t glide, std::array<Counts, N>& out) noexcept;

	size_t First() const noexcept { return count - (std::min)(count, kKept); }
	size_t After(int64_t at) const noexcept // as MouseTrack's
	{
		size_t low = First(), high = count;
		while (low < high)
		{
			const size_t middle = (low + high) / 2u;
			if (events[middle % kKept].at <= at)
				low = middle + 1u;
			else
				high = middle;
		}
		return low;
	}
	Counts From(size_t low, int64_t at, size_t glide) const noexcept
	{
		return low == First() ? events[low % kKept].glides.Of(events[low % kKept].sum, {}, 0.0, glide) : Since(events[(low - 1u) % kKept], at, glide);
	}

public:
	Counts Now(int64_t now, size_t glide = 0u) const noexcept { return At(now, glide); }
	bool Empty() const noexcept { return count == 0u; }
	int64_t Moved() const noexcept { return moved; } // when it was pushed last

	// How far it is pushed, without the middle, where a stick rests and never quite the same, and gently at first, as most games have it. After Darner's
	// framewarp/predict.rs (GPL-3.0)
	static Counts Pushed(double x, double y) noexcept
	{
		constexpr double kDead = 0.12;
		const double all = std::hypot(x, y);
		if (!(all > kDead) || !std::isfinite(all))
			return {};
		const double push = (std::min)((all - kDead) / (1.0 - kDead), 1.0);
		return Counts{ x, y } * (push * (0.45 + 0.55 * push) / all);
	}

private:
	static constexpr size_t kKept = 1024u;
	struct Event
	{
		int64_t at;
		Counts sum, pushed;
		Glides glides;
	};
	const Event& Last() const noexcept { return events[(count - 1u) % kKept]; }
	// It is asked every few milliseconds while it is pushed. Longer than a twentieth of a second is a gamepad that went away
	Counts Since(const Event& e, int64_t at, size_t glide) const noexcept
	{
		const double all = static_cast<double>(at - e.at) / second, seconds = static_cast<double>((std::min)(at - e.at, longest)) / second;
		const Counts each = e.pushed * 1000.0, sum = e.sum + each * seconds;
		return glide == 0u ? sum : sum - Glides::After(Glides::After(e.glides.lacks[glide - 1u], each, seconds, glide), {}, all - seconds, glide);
	}
	std::array<Event, kKept> events{};
	size_t count = 0u;
	int64_t longest, moved = 0;
	double second;
};

// As MouseLook, for a stick. Each game turns by it in its own way: gently or quickly at first, gathering speed, more to the side than up. So what it does
// to the view isn't one number that is learned once but what it did in the last tenth of a second, and at the beginning of a push what it did at the
// beginning of others. It goes by that only as long as the view follows
class StickLook
{
public:
	explicit StickLook(int64_t ticksPerSecond) noexcept : second(static_cast<double>(ticksPerSecond)), age(ticksPerSecond) {}

	void Observe(const StickTrack& stick, int64_t before, int64_t at, const Turn& turn) noexcept
	{
		hadBefore = hadNow;
		hadNow = stick.At(at - Ticks(age.Seconds()), age.Glide());
		offBefore = offNow;
		if (!turn.known || at <= before || static_cast<double>(at - before) > second * 0.25 || std::hypot(turn.right, turn.down) > kCut)
		{
			Break();
			return;
		}
		if (!age.Follows(before))
		{
			hadBefore = stick.At(before - Ticks(age.Seconds()), age.Glide());
			offBefore = {};
		}
		age.Add(stick, before, at, turn);
		if (!age.Known())
			return;
		const double seconds = static_cast<double>(at - before) / second;
		const Counts pushed = hadNow - hadBefore;
		offNow = { right.Observe(pushed.x, turn.right, seconds, offBefore.x), down.Observe(pushed.y, turn.down, seconds, offBefore.y) };
	}

	void Break() noexcept
	{
		age.Break();
		right.Break();
		down.Break();
		offNow = {};
	}

	double AgeSeconds() const noexcept { return age.Known() ? age.Seconds() : 0.0; }
	bool Ready() const noexcept { return age.Known() && right.Ready(); }
	double GlideSeconds() const noexcept { return Glides::kSeconds[age.Glide()]; }
	double PerCount() const noexcept { return right.Usual(); }
	int Trust() const noexcept { return right.Trust(); }

	Counts Now(const StickTrack& stick, int64_t now) const noexcept { return stick.Now(now, age.Glide()); }

	Turn Missing(double share, Counts now) const noexcept
	{
		if (!age.Known())
			return {};
		return Of(now - (hadBefore + (hadNow - hadBefore) * share), offBefore + (offNow - offBefore) * share);
	}

	Turn Ahead(const StickTrack& stick, int64_t before, int64_t at, double share, Counts now) const noexcept
	{
		if (!age.Known())
			return {};
		const Counts has = stick.At(at - Ticks(age.Seconds()), age.Glide()), had = before != 0 ? stick.At(before - Ticks(age.Seconds()), age.Glide()) : has;
		return Of(now - (had + (has - had) * share), before != 0 ? offNow * (1.0 - share * (1.0 - kOffKept)) : Counts{});
	}

private:
	static constexpr double kCut = 0.6, kOffKept = 0.8, kUneven = 0.006; // as in MouseLook

	class Axis
	{
	public:
		// pushed: by how much the stick was, in the time between the two pictures. Returns by how much the newer one is off
		double Observe(double pushed, double turned, double seconds, double off) noexcept
		{
			const double told = Per() * pushed, most = std::fabs(told) / seconds * kUneven;
			spanPushed += pushed;
			spanTurned += turned;
			span += seconds;
			if (span >= kSpan)
				Judge();
			return ready ? std::clamp(off * kOffKept + turned - told, -most, most) : 0.0;
		}
		void Break() noexcept
		{
			spanPushed = spanTurned = span = 0.0;
			missed = false;
		}
		double Per() const noexcept { return own > 0.0 ? both / own : 0.0; }
		double Usual() const noexcept { return begins; }
		bool Ready() const noexcept { return ready; }
		int Trust() const noexcept { return trust; }

	private:
		void Judge() noexcept
		{
			const double pushed = spanPushed, turned = spanTurned, seconds = span;
			if (std::fabs(pushed) < seconds * 1000.0 * kLeast)
			{
				rests += seconds;
				Break();
				return;
			}
			if (rests > kRest || (last > 0.0) != (pushed > 0.0))
			{
				// Another push: what is known is how others began
				both = begins * kPrior;
				own = begins != 0.0 ? kPrior : 0.0;
				beginBoth = beginOwn = since = 0.0;
			}
			rests = 0.0;
			last = pushed;
			const double told = Per() * pushed;
			if (own > 0.0)
			{
				const bool fits = std::fabs(turned - told) <= kFits * std::fabs(told) + kFitsLeast;
				if (!fits && !missed)
				{
					missed = true; // a picture that is late has an older stick, and the next one makes up for it
					return;
				}
				trust = fits ? (std::min)(trust + 1, kMost) : (std::max)(trust - kCut, 0);
			}
			ready = trust >= kOn || (ready && trust >= kLetGo);
			const double keep = std::exp(-seconds / kMemory);
			both = both * keep + turned * pushed;
			own = own * keep + pushed * pushed;
			if (since < kBegins)
			{
				beginBoth += turned * pushed;
				beginOwn += pushed * pushed;
				since += seconds;
				if (since >= kBegins && beginOwn > 0.0)
					begins += (beginBoth / beginOwn - begins) * (begins == 0.0 ? 1.0 : 0.3);
			}
			Break();
		}

		static constexpr double kLeast = 0.03;           // of a stick that is pushed all the way
		static constexpr double kSpan = 0.015;           // seconds that are judged at once, or a picture that takes longer
		static constexpr double kRest = 0.1, kBegins = 0.15, kMemory = 0.1; // seconds
		static constexpr double kPrior = 400.0;          // a stick that is pushed half the way for 40 ms
		static constexpr double kFits = 0.35, kFitsLeast = 0.0025;
		static constexpr int kMost = 24, kOn = 10, kLetGo = 4, kCut = 3; // as warp_probe::AxisCalibrator
		double both = 0.0, own = 0.0, begins = 0.0, beginBoth = 0.0, beginOwn = 0.0, since = 1.0, rests = 1.0, last = 0.0;
		double spanPushed = 0.0, spanTurned = 0.0, span = 0.0;
		int trust = 0;
		bool ready = false, missed = false;
	};

	Turn Of(Counts pushed, Counts off) const noexcept
	{
		return { pushed.x * right.Per() - off.x, down.Ready() ? pushed.y * down.Per() - off.y : 0.0, true };
	}
	int64_t Ticks(double seconds) const noexcept { return static_cast<int64_t>(seconds * second); }

	double second;
	InputAge age;
	Counts hadBefore, hadNow, offBefore, offNow;
	Axis right, down;
};

// ---- The one of them that is used ----------------------------------------------------------------------------------------------------------

class InputLook
{
public:
	explicit InputLook(int64_t ticksPerSecond) noexcept : mouse(ticksPerSecond), stick(ticksPerSecond), hand(ticksPerSecond), thumb(ticksPerSecond), rest(ticksPerSecond * 3 / 10) {}

	MouseTrack mouse;
	StickTrack stick;

	void Observe(int64_t before, int64_t at, const Turn& turn) noexcept
	{
		// The one that moved last, once the other has rested for a while: a hand on the mouse trembles
		if (byStick ? mouse.Moved() - stick.Moved() > rest : stick.Moved() - mouse.Moved() > rest)
		{
			byStick = !byStick;
			hand.Break();
			thumb.Break();
		}
		if (byStick)
			thumb.Observe(stick, before, at, turn);
		else
			hand.Observe(mouse, before, at, turn);
	}
	void Break() noexcept
	{
		hand.Break();
		thumb.Break();
	}

	bool ByStick() const noexcept { return byStick; }
	bool Ready() const noexcept { return byStick ? thumb.Ready() : hand.Ready(); }
	double AgeSeconds() const noexcept { return byStick ? thumb.AgeSeconds() : hand.AgeSeconds(); }
	double GlideSeconds() const noexcept { return byStick ? thumb.GlideSeconds() : hand.GlideSeconds(); }
	// Radians for a count of the mouse, or a second of a stick that is pushed all the way
	double PerCount() const noexcept { return byStick ? thumb.PerCount() * 1000.0 : hand.PerCount(); }

	Turn Missing(double share, int64_t now) const noexcept { return byStick ? thumb.Missing(share, thumb.Now(stick, now)) : hand.Missing(share, hand.Now(mouse, now)); }
	Turn Ahead(int64_t before, int64_t at, double share, int64_t now) const noexcept
	{
		return byStick ? thumb.Ahead(stick, before, at, share, thumb.Now(stick, now)) : hand.Ahead(mouse, before, at, share, hand.Now(mouse, now));
	}

private:
	MouseLook hand;
	StickLook thumb;
	int64_t rest;
	bool byStick = false;
};

// ---- What a frame is drawn with ------------------------------------------------------------------------------------------------------------

// The furthest that a frame is turned, in degrees. Past the usual one more and more of what comes in at an edge is in none of the game's pictures.
// The settings begin with kFirstTurn. A made-up hand on a mouse, a game at 60 frames per second and 45 ms, 2x: in quick turns the view is behind the
// hand by 9.6 degrees without Frame Warp, by 4.0 with 7, 1.6 with 15 and 0.9 with 25, and 8.0, 11.3 and 12.1 % of the width is stretched
inline constexpr int kLeastTurn = 3, kUsualTurn = 7, kFirstTurn = 15, kFurthestTurn = 25;
inline constexpr int ClampedTurn(int degrees) noexcept { return degrees < kLeastTurn ? kLeastTurn : degrees > kFurthestTurn ? kFurthestTurn : degrees; }
inline constexpr double Radians(double degrees) noexcept { return degrees * 0.017453292519943295; }

struct WarpLimits
{
	double most = Radians(kUsualTurn);
	double strength = 1.0;
};

// The most for a turn that goes the way of t. A narrow view (a scope) crosses the whole picture in a few degrees, so the middle of the picture never
// goes further than a share of the width either: 0.16 with the usual limit, up to 0.4 with the furthest one. Down it is never more than 0.4 of the
// height. WarpPicture.hlsli can't stretch what is left over more than that
inline double MostOf(const Turn& t, int degrees, double width, double height, double focal) noexcept
{
	const double limit = ClampedTurn(degrees), all = std::hypot(t.right, t.down), least = 1e-9;
	const double across = (0.16 + 0.24 * (std::max)(limit - kUsualTurn, 0.0) / (kFurthestTurn - kUsualTurn)) * width, down = 0.4 * height;
	const double pixels = all > least ? (std::min)(across, down * all / (std::max)(std::fabs(t.down), least)) : across;
	return (std::min)(Radians(limit), std::atan(pixels / (std::max)(focal, 1.0)));
}

inline Turn Limited(Turn t, const WarpLimits& limits) noexcept
{
	if (!t.known || !std::isfinite(t.right) || !std::isfinite(t.down))
		return {};
	t.right *= limits.strength;
	t.down *= limits.strength;
	// Gently: past six tenths of the most it follows less and less, and never gets there. Stopping at once is seen, as a view that sticks and
	// then jumps on
	const double all = std::hypot(t.right, t.down), gentle = limits.most * 0.6;
	if (all > gentle)
	{
		const double by = gentle > 0.0 ? (gentle + (limits.most - gentle) * std::tanh((all - gentle) / (limits.most - gentle))) / all : 0.0;
		t.right *= by;
		t.down *= by;
	}
	return t;
}

// Lets the warp in and out over some frames, so that a menu or a lost calibration isn't seen as a jump
class Fade
{
public:
	double Next(bool on, double ms) noexcept
	{
		const double rate = std::clamp(ms / (on ? 250.0 : 80.0), 0.0, 1.0);
		share = on ? (std::min)(share + rate, 1.0) : (std::max)(share - rate, 0.0);
		return share * share * (3.0 - 2.0 * share);
	}
	void Reset() noexcept { share = 0.0; }

private:
	double share = 0.0;
};

// What is nearer than a limit stays where it is on the screen: a weapon or a hand also while it sways, which the pictures don't tell from the scene.
// 1 / distance is a straight line over the depth, so two numbers say it: depth * scale + base is above 1 for what is nearer. Both 0: nothing is
struct Nearer
{
	float scale = 0.0f, base = 0.0f;
};

// The limits that the menus have, in hundredths of the game's unit. Most engines count in meters, Unreal Engine in centimeters. 0: off
inline constexpr std::array<int, 16u> kNearLimits{ 0, 25, 50, 75, 100, 150, 200, 300, 500, 1000, 2500, 5000, 7500, 10000, 20000, 50000 };
inline constexpr int ClampedNear(int hundredths) noexcept { return hundredths < 0 ? 0 : hundredths > kNearLimits.back() ? kNearLimits.back() : hundredths; }

// Where the picture begins and ends, as the camera has it. end: infinity where it doesn't. begin = 0: it isn't known
struct Planes
{
	double begin = 0.0, end = 0.0;
};

// Games hand the two over in either order, and infinity as itself or as the largest number that there is
inline Planes PlanesOf(double one, double other) noexcept
{
	const double begin = (std::min)(one, other), end = (std::max)(one, other);
	return begin > 0.0 && end > begin && std::isfinite(begin) ? Planes{ begin, end } : Planes{};
}

// Of a projection for row vectors, row major, that looks along either direction of z
inline Planes PlanesOf(const float (&m)[16]) noexcept
{
	const double along = m[11], scale = m[10], base = m[14];
	if (!(std::abs(std::abs(along) - 1.0) < 1e-3) || !(std::abs(m[15]) < 1e-6) || !std::isfinite(scale) || !std::isfinite(base) || base == 0.0)
		return {};
	double zero = -scale / base, one = (along - scale) / base; // 1 / distance where the depth is 0 and 1
	if (zero + one < 0.0)
		zero = -zero, one = -one;
	const double least = (std::min)(zero, one), most = (std::max)(zero, one);
	if (!(most > 0.0) || least < -1e-6 * most)
		return {};
	return { 1.0 / most, least > 1e-9 * most ? 1.0 / least : std::numeric_limits<double>::infinity() };
}

// reversed: the depth is 1 where the picture begins
inline Nearer NearerThan(double limit, const Planes& planes, bool reversed) noexcept
{
	if (!(planes.begin > 0.0) || !(limit > planes.begin))
		return {};
	const double begin = limit / planes.begin, end = limit / planes.end;
	return { static_cast<float>(reversed ? begin - end : end - begin), static_cast<float>(reversed ? end : begin) };
}

// 1 / distance at a depth, in parts of what it is where the picture begins: 1 there, 0 endlessly far away. Below 0: it isn't known
inline double NearAt(double depth, const Planes& planes, bool reversed) noexcept
{
	if (!(planes.begin > 0.0) || !std::isfinite(depth))
		return -1.0;
	const double least = planes.begin / planes.end, share = (std::clamp)(reversed ? depth : 1.0 - depth, 0.0, 1.0);
	return least + (1.0 - least) * share;
}

// NearAt() as two numbers: depth * scale + base
inline Nearer NearnessOf(const Planes& planes, bool reversed) noexcept
{
	if (!(planes.begin > 0.0))
		return {};
	const double least = planes.begin / planes.end;
	return { static_cast<float>(reversed ? 1.0 - least : least - 1.0), static_cast<float>(reversed ? least : 1.0) };
}

// Where the weapon ends, for the limit above, so that nobody has to try numbers. While the view turns, a weapon or hands go along with the screen and
// the scene doesn't. So the distances of what stands still, or nearly, are counted apart from those of the scene. If something that stands still is the
// nearest of all, and there is room between it and the scene, the limit is in there. It takes a while and changes slowly. While the view rests
// nothing can be told, and while a wall is as near as the weapon it stays what it was
class Weapon
{
public:
	static constexpr size_t kEach = 8u, kBins = 96u; // of the distance, for each time that it doubles, from where the picture begins on

	// nearness: NearAt() for each place, below 0 where it's the interface's. shown: how much of a place stands still by the pictures, or null
	template <size_t N>
	void Observe(const std::array<MotionSample, N>& samples, const std::array<float, N>& nearness, const float* shown, const Turn& turn, Place sway, double focal) noexcept
	{
		if (!turn.known)
			return;
		const Place middle = Turned({ 0.0, 0.0 }, turn, focal);
		const double speed = std::hypot(middle.x, middle.y);
		if (!(speed > 3.0))
			return;
		std::array<float, kBins> now[2]{};
		float all = 0.0f;
		for (size_t i = 0u; i < N; ++i)
		{
			const MotionSample& s = samples[i];
			const Place at = Turned({ s.x, s.y }, turn, focal);
			const double moves = std::hypot(at.x - s.x, at.y - s.y); // if it turned with the view
			if (!(nearness[i] >= 0.0f) || !(moves > 2.0) || !std::isfinite(s.vx) || !std::isfinite(s.vy))
				continue;
			const double times = nearness[i] < 1.0f ? -std::log2((std::max)(static_cast<double>(nearness[i]), 1e-9)) : 0.0;
			const size_t bin = (std::min)(static_cast<size_t>(times * static_cast<double>(kEach)), kBins - 1u);
			const bool still = (std::min)(std::hypot(double{ s.vx }, double{ s.vy }), std::hypot(s.vx - sway.x, s.vy - sway.y)) < moves * 0.35 || (shown && shown[i] > 0.5f);
			const bool turned = !still && std::hypot(at.x - s.x - s.vx, at.y - s.y - s.vy) < moves * 0.35;
			now[still ? 0u : 1u][bin] += still || turned ? 1.0f : 0.5f; // or it goes its own way: mostly something of the scene, but an arm can too
			all += 1.0f;
		}
		if (all < 64.0f)
			return;
		const float part = 0.04f * static_cast<float>((std::min)(speed / 8.0, 1.0));
		for (size_t of = 0u; of < 2u; ++of)
			for (size_t b = 0u; b < kBins; ++b)
				share[of][b] += (now[of][b] / all - share[of][b]) * part;
		seen = (std::min)(seen + part, 1.0f);
		if (seen < 0.5f)
			return;
		Find();
	}

	double Limit() const noexcept { return known ? std::exp2(limit) : 0.0; } // in times where the picture begins. 0: there is none

private:
	static constexpr size_t kGap = 2u;     // the room that there has to be: a fifth as far again
	static constexpr float kLeast = 0.02f; // of the picture, that the weapon takes at least
	static constexpr double kSlow = 0.05;  // how much of a doubling the limit goes in one picture

	void Find() noexcept
	{
		const auto& stands = share[0];
		const auto& goes = share[1];
		// Up to where there is the most of what stands still for the least of the scene: a place of the scene counts as four. The interface stands still
		// too, but among the scene's distances, where that doesn't make up for it
		float still = 0.0f, scene = 0.0f, best = 0.0f, weapon = 0.0f;
		size_t last = kBins;
		for (size_t b = 0u; b < kBins; ++b)
		{
			still += stands[b];
			scene += goes[b];
			if (still - 4.0f * scene > best && stands[b] > 0.001f)
			{
				best = still - 4.0f * scene;
				weapon = still;
				last = b;
			}
		}
		double end = -1.0;
		if (last < kBins && weapon >= kLeast && best > weapon * 0.6f)
		{
			// And then room, or it's only a part of the weapon, with a wall as near as the rest of it
			const float little = (std::max)(0.001f, weapon * 0.02f);
			size_t to = last + 1u;
			while (to < kBins && stands[to] + goes[to] < little)
				++to;
			if (to - last - 1u >= kGap)
				end = (static_cast<double>(last) + 1.0 + (std::min)(static_cast<double>(to - last - 1u) * 0.5, 0.32 * kEach)) / kEach;
		}
		if (end >= 0.0)
		{
			if (known)
				limit += (std::clamp)(end - limit, -kSlow, kSlow);
			else
			{
				const bool again = agreed != 0u && std::fabs(end - limit) < 0.5;
				agreed = again ? agreed + 1u : 1u;
				limit = again ? limit + (end - limit) * 0.2 : end;
				known = agreed >= 12u;
			}
			missed = 0u;
			return;
		}
		agreed = known ? agreed : 0u;
		if (!known)
			return;
		// It has been put away, or it's another view by now. A wall that is as near for a while is neither
		still = scene = 0.0f;
		for (size_t b = 0u; b < kBins && static_cast<double>(b) < limit * kEach; ++b)
		{
			still += stands[b];
			scene += goes[b];
		}
		missed = still < 0.004f || scene > still ? missed + (still < 0.004f ? 3u : 1u) : 0u;
		if (missed > 300u)
		{
			known = false;
			agreed = missed = 0u;
		}
	}

	std::array<float, kBins> share[2]{}; // of the picture that stands still, and that goes
	float seen = 0.0f;
	double limit = 0.0; // log2
	uint32_t agreed = 0u, missed = 0u;
	bool known = false;
};

// ---- A camera that goes around the hero -----------------------------------------------------------------------------------------------------

// In a game that shows its hero from behind, the hand doesn't turn the camera where it is: the camera goes around the hero. So what is behind the hero
// moves less than the far away, by 1 - (how far the hero is) / (how far it is), and what is in front of the hero goes the other way. With only a turn all
// of it would go as far as the sky. That it is so for these games is in the arithmetic of any such camera; how it is found out here is this mod's own

// The turn and the way are found together from the motion and how near its places are. A hero who walks brings a way of its own, which goes on alike from
// picture to picture whatever the hand does. So the point that the camera goes around is what the changes of the turn and of the way agree on
class Orbit
{
public:
	// nearness: 1 / distance in any unit that stays, below 0 where it isn't known. turn: what was found without it. Gives the turn by itself, or that one
	// where this one doesn't say more. scale: from pixels of a picture with 1080 lines
	template <size_t N>
	Turn Observe(const std::array<MotionSample, N>& samples, const std::array<float, N>& nearness, const Turn& turn, double focal, double scale) noexcept
	{
		// As a rule almost all agrees within a third of a pixel
		const double close = (std::max)(scale, 0.5) * 1.5;
		size_t all = 0u, only = 0u;
		double nearest = 0.0;
		const Axes axes(turn);
		for (size_t i = 0u; i < N; ++i)
		{
			const MotionSample& s = samples[i];
			if (!(nearness[i] >= 0.0f) || !std::isfinite(s.vx) || !std::isfinite(s.vy))
				continue;
			++all;
			nearest = (std::max)(nearest, static_cast<double>(nearness[i]));
			const Place at = axes.Of({ s.x, s.y }, focal);
			only += turn.known && std::hypot(s.x + s.vx - at.x, s.y + s.vy - at.y) < close;
		}
		if (all < N / 4u || !(nearest > 0.0))
			return turn;
		Fit best;
		for (const bool given : { true, false })
			if (Fit is; (!given || turn.known) && best.agree * 10u < all * 8u && Find(samples, nearness, given ? turn : Turn{ 0.0, 0.0, true }, focal, close, nearest, given, is) && is.agree > best.agree)
				best = is;
		if (best.agree * 2u < all)
			return turn;
		Learn(best);
		return best.agree > only + all / 20u ? best.turn : turn;
	}

	// The point that the camera goes around: to the right, down and ahead of it, in the unit that 1 / distance was in. All 0: it only turns
	Way About() const noexcept { return share > 0.0 ? at * share : Way{}; }
	bool Known() const noexcept { return known; }

private:
	static constexpr double kKept = 0.97; // of what was seen, from picture to picture

	struct Fit
	{
		Turn turn;
		Way way;
		size_t agree = 0u;
		double worth = 0.0; // the square of how many pixels a way of 1 is
	};

	template <size_t N>
	static bool Find(const std::array<MotionSample, N>& samples, const std::array<float, N>& nearness, const Turn& from, double focal, double close, double nearest, bool given, Fit& is) noexcept
	{
		is.turn = from;
		double reach = close * (given ? 8.0 : 1e4);
		for (int round = 0; round < 8; ++round)
		{
			std::array<std::array<double, 7u>, 6u> a{};
			is.agree = 0u;
			is.worth = 0.0;
			const Rotation by(is.turn);
			for (size_t i = 0u; i < N; ++i)
			{
				const MotionSample& s = samples[i];
				if (!(nearness[i] >= 0.0f) || !std::isfinite(s.vx) || !std::isfinite(s.vy))
					continue;
				const double n = nearness[i] / nearest, part = n * focal; // the way in parts of the nearest distance
				const auto v = by.Of({ s.x, s.y, focal });
				const double ahead = v[2] + is.way.z * part;
				if (!(ahead > focal * 0.05))
					continue;
				const double x = (v[0] + is.way.x * part) * focal / ahead, y = (v[1] + is.way.y * part) * focal / ahead, dx = s.x + s.vx - x, dy = s.y + s.vy - y, off = dx * dx + dy * dy;
				if (off < close * close)
				{
					++is.agree;
					is.worth += part * part;
				}
				const double less = 1.0 / (1.0 + off / (reach * reach)), weight = less * less;
				const Moves m(x, y, focal);
				const double across[6] = { m.x[0], m.x[1], m.x[2], part, 0.0, -x * n }, down[6] = { m.y[0], m.y[1], m.y[2], 0.0, part, -y * n };
				for (size_t r = 0u; r < 6u; ++r)
				{
					for (size_t k = r; k < 6u; ++k)
						a[r][k] += weight * (across[r] * across[k] + down[r] * down[k]);
					a[r][6] += weight * (across[r] * dx + down[r] * dy);
				}
			}
			const double little = (a[3][3] + a[4][4] + a[5][5]) * 1e-4 + 1e-6;
			for (size_t k = 3u; k < 6u; ++k)
				a[k][k] += little;
			if (!Solve<6u>(a))
				return false;
			is.turn.right += a[0][6];
			is.turn.down += a[1][6];
			is.turn.over += a[2][6];
			is.way.x += a[3][6];
			is.way.y += a[4][6];
			is.way.z += a[5][6];
			if (!(std::fabs(is.turn.right) < 1.0 && std::fabs(is.turn.down) < 1.0 && std::fabs(is.turn.over) < 1.0))
				return false;
			reach = (std::max)(close, close * (given ? 8.0 : 20.0) * std::pow(0.55, round));
		}
		is.turn.known = true;
		is.way = is.way * (1.0 / nearest);
		is.worth *= nearest * nearest / static_cast<double>((std::max)(is.agree, size_t{ 1u }));
		return true;
	}

	void Learn(const Fit& is) noexcept
	{
		// What a point 1 to the right, down and ahead would have for a way, and what the way is
		const Rotation by(is.turn);
		const Way each[3] = { WayOf(by, { 1.0, 0.0, 0.0 }), WayOf(by, { 0.0, 1.0, 0.0 }), WayOf(by, { 0.0, 0.0, 1.0 }) };
		const double rows[3][4] = { { each[0].x, each[1].x, each[2].x, is.way.x }, { each[0].y, each[1].y, each[2].y, is.way.y }, { each[0].z, each[1].z, each[2].z, is.way.z } };
		many = many * kKept + 1.0;
		worth += (is.worth - worth) / many;
		for (auto& row : sums)
			for (double& sum : row)
				sum *= kKept;
		for (size_t r = 0u; r < 3u; ++r)
		{
			double off[4];
			for (size_t k = 0u; k < 4u; ++k)
			{
				off[k] = rows[r][k] - mean[r][k];
				mean[r][k] += off[k] / many;
			}
			for (size_t i = 0u; i < 4u; ++i)
				for (size_t k = i; k < 4u; ++k)
					sums[i][k] += off[i] * off[k] * (1.0 - 1.0 / many);
		}
		std::array<std::array<double, 4u>, 3u> a{};
		const double little = (sums[0][0] + sums[1][1] + sums[2][2]) * 1e-3 + 1e-9;
		for (size_t i = 0u; i < 3u; ++i)
		{
			for (size_t k = i; k < 4u; ++k)
				a[i][k] = sums[i][k];
			a[i][i] += little;
		}
		bool good = false;
		Way to;
		if (Solve<3u>(a))
		{
			to = { a[0][3], a[1][3], a[2][3] };
			// It has to say most of how the way changes, and that has to be more than what the motion is off by: a pixel, for as near as things are
			const double said = to.x * sums[0][3] + to.y * sums[1][3] + to.z * sums[2][3];
			good = to.z > 0.0 && std::hypot(to.x, to.y) < to.z && said > sums[3][3] * (known ? 0.4 : 0.7) && said / many * worth > (known ? 0.04 : 0.25);
		}
		// While the view rests it stays what it was
		if (sums[0][0] + sums[1][1] + sums[2][2] < 2e-5)
			return;
		agreed = good ? (std::min)(agreed + 1, 40) : (std::max)(agreed - 1, 0);
		known = known ? agreed > 0 : agreed >= 10;
		if (good)
			at = to;
		share = (std::clamp)(share + (known ? 0.1 : -0.1), 0.0, 1.0);
	}

	std::array<std::array<double, 4u>, 4u> sums{};
	double mean[3][4]{}, many = 0.0, worth = 0.0, share = 0.0;
	Way at;
	int agreed = 0;
	bool known = false;
};

// Some times in ms of the last ones: what it usually is, and what it is at least one time in ten
class WaitTimes
{
public:
	void Add(double ms) noexcept { last[count++ % kKept] = (std::max)(ms, 0.0); }
	double Usual() const noexcept { return At(0.5); } // below 0 while there are too few
	double Most() const noexcept { return At(0.9); }

private:
	static constexpr size_t kKept = 128u, kLeast = 16u;
	double At(double share) const noexcept
	{
		const size_t n = (std::min)(count, kKept);
		if (n < kLeast)
			return -1.0;
		std::array<double, kKept> sorted = last;
		const auto at = sorted.begin() + static_cast<ptrdiff_t>(share * static_cast<double>(n - 1u) + 0.5);
		std::nth_element(sorted.begin(), at, sorted.begin() + static_cast<ptrdiff_t>(n));
		return *at;
	}
	std::array<double, kKept> last{};
	size_t count = 0u;
};

} // namespace xemfg_warp
