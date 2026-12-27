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

namespace xemfg_warp
{

struct Counts
{
	double x = 0.0, y = 0.0;
};
inline Counts operator-(Counts a, Counts b) noexcept { return { a.x - b.x, a.y - b.y }; }
inline Counts operator+(Counts a, Counts b) noexcept { return { a.x + b.x, a.y + b.y }; }
inline Counts operator*(Counts a, double s) noexcept { return { a.x * s, a.y * s }; }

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
			events[count++ % kKept] = { at - step, {} };
		events[count++ % kKept] = { at, sum };
	}

	Counts At(int64_t at) const noexcept
	{
		if (count == 0u)
			return {};
		const size_t kept = (std::min)(count, kKept);
		size_t low = count - kept, high = count; // the first event after `at` is in [low, high]
		while (low < high)
		{
			const size_t middle = (low + high) / 2u;
			if (events[middle % kKept].at <= at)
				low = middle + 1u;
			else
				high = middle;
		}
		if (low == count)
			return Last().sum;
		const Event& after = events[low % kKept];
		if (low == count - kept)
			return after.sum;
		const Event& before = events[(low - 1u) % kKept];
		const int64_t from = (std::max)(before.at, after.at - step);
		if (at <= from)
			return before.sum;
		return before.sum + (after.sum - before.sum) * (static_cast<double>(at - from) / static_cast<double>(after.at - from));
	}

	bool Empty() const noexcept { return count == 0u; }

	// Where the mouse is by now. The last counts that came are up to a step old, and going by them would be a step forward and none in turn. So
	// it is read where everything has come, a little more than a step ago, and moved on from there by a part of what it did in the step before
	Counts Now(int64_t now) const noexcept
	{
		const auto behind = static_cast<int64_t>(apart * 1.2 + static_cast<double>(second) * 0.0005);
		const Counts known = At(now - behind), before = At(now - 2 * behind);
		return known + (known - before) * kAhead;
	}

private:
	static constexpr size_t kKept = 2048u;
	static constexpr double kAhead = 0.5; // more of it is quicker, and overshoots where the hand stops
	struct Event
	{
		int64_t at;
		Counts sum;
	};
	const Event& Last() const noexcept { return events[(count - 1u) % kKept]; }
	std::array<Event, kKept> events{};
	size_t count = 0u;
	int64_t step, second;
	double apart = 0.0; // two steps, while it moves
};

// ---- How the view turned from one picture to the next --------------------------------------------------------------------------------------

struct Turn
{
	double right = 0.0, down = 0.0;
	bool known = false;
};

// Where the place p of a picture, from its middle, is for a view that is turned by t. focal: the distance of the picture's plane, in the
// same unit. This is what a frame is turned with as well (src/standalone/shaders/WarpTurn.hlsli)
struct Place
{
	double x, y;
};
inline Place Turned(Place p, double right, double down, double focal) noexcept
{
	const double cr = std::cos(right), sr = std::sin(right), cd = std::cos(down), sd = std::sin(down);
	const double z = cd * focal - sd * p.y, y = sd * focal + cd * p.y; // down first, about the axis across
	const double x = cr * p.x + sr * z, ahead = cr * z - sr * p.x;     // then right, about the upright one
	return ahead > focal * 0.05 ? Place{ x * focal / ahead, y * focal / ahead } : p;
}

// The motion at a place of the picture: both from its middle, in pixels. The motion is to where it was in the picture before
struct MotionSample
{
	float x, y, vx, vy;
};

// Most of a picture turns with the view, some of it stands still on the screen (the interface, a weapon, the car around the driver, the hero
// seen from behind) and some goes its own way. So it is what the largest part that moves agrees on
template <size_t N>
Turn TurnOf(const std::array<MotionSample, N>& samples, size_t count, double focal) noexcept
{
	count = (std::min)(count, N);
	size_t n = 0u, resting = 0u;
	std::array<uint16_t, N> moving{};
	static_assert(N < 65536u);
	for (size_t i = 0u; i < count; ++i)
	{
		const MotionSample& s = samples[i];
		if (!std::isfinite(s.vx) || !std::isfinite(s.vy))
			continue;
		if (std::fabs(s.vx) + std::fabs(s.vy) < 0.5f)
			++resting;
		else
			moving[n++] = static_cast<uint16_t>(i);
	}
	if (n + resting < 24u)
		return {};
	const auto off = [&](const MotionSample& s, double right, double down) {
		const Place at = Turned({ s.x, s.y }, right, down, focal);
		return Place{ s.x + static_cast<double>(s.vx) - at.x, s.y + static_cast<double>(s.vy) - at.y };
	};
	const auto agrees = [&](const MotionSample& s, double right, double down, double within) {
		const Place d = off(s, right, down);
		return d.x * d.x + d.y * d.y <= within * within;
	};
	const auto within = [&](double right, double down) { return (std::max)(1.0, 0.06 * focal * std::hypot(right, down)); };

	// What one place says, tried on the others
	double right = 0.0, down = 0.0;
	size_t most = 0u;
	const size_t step = (std::max)(n / 48u, size_t{ 1u }), check = (std::max)(n / 192u, size_t{ 1u });
	for (size_t c = 0u; c < n; c += step)
	{
		const MotionSample& s = samples[moving[c]];
		const double r = std::atan2(static_cast<double>(s.x) + s.vx, focal) - std::atan2(static_cast<double>(s.x), focal);
		const double d = std::atan2(static_cast<double>(s.y) + s.vy, focal) - std::atan2(static_cast<double>(s.y), focal);
		size_t agree = 0u;
		for (size_t i = 0u; i < n; i += check)
			agree += agrees(samples[moving[i]], r, d, within(r, d) * 1.5);
		if (agree > most)
		{
			most = agree;
			right = r;
			down = d;
		}
	}
	// Then all that agree together, twice
	size_t agree = 0u;
	for (int round = 0; most != 0u && round < 3; ++round)
	{
		double xx = 0.0, xy = 0.0, yy = 0.0, x = 0.0, y = 0.0;
		const double reach = within(right, down) * (round == 0 ? 1.5 : 1.0);
		agree = 0u;
		for (size_t i = 0u; i < n; ++i)
		{
			const MotionSample& s = samples[moving[i]];
			if (!agrees(s, right, down, reach))
				continue;
			++agree;
			const Place d = off(s, right, down);
			const double ax = focal + s.x * static_cast<double>(s.x) / focal, both = s.x * static_cast<double>(s.y) / focal,
				ay = focal + s.y * static_cast<double>(s.y) / focal;
			xx += ax * ax + both * both;
			xy += ax * both + both * ay;
			yy += both * both + ay * ay;
			x += ax * d.x + both * d.y;
			y += both * d.x + ay * d.y;
		}
		const double det = xx * yy - xy * xy;
		if (agree < 8u || !(det > 0.0))
			break;
		right += (x * yy - y * xy) / det;
		down += (y * xx - x * xy) / det;
	}
	if (agree >= 8u && agree * 10u >= (n + resting) * 3u)
		return { right, down, true };
	return { 0.0, 0.0, resting * 2u > n + resting }; // nothing agrees: known only if that is because everything stands still
}

inline double Focal(double height, double verticalFov) noexcept
{
	return height * 0.5 / std::tan(std::clamp(verticalFov, 0.2, 2.6) * 0.5);
}

// ---- What the game's own pictures have beyond a frame's edges -------------------------------------------------------------------------------

// A frame that was made lies between two pictures of the game. Their views are turned from its own, so past one of its edges they often have what the
// frame lacks when it is turned. In pixels, all along the edge
struct Beyond
{
	double left = 0.0, top = 0.0, right = 0.0, bottom = 0.0;
};

// Of a picture whose view is turned by `by` from the frame's
inline Beyond BeyondOf(double width, double height, const Turn& by, double focal) noexcept
{
	const double x = width * 0.5, y = height * 0.5;
	Beyond b{ 1e9, 1e9, 1e9, 1e9 };
	for (const double along : { -1.0, 0.0, 1.0 })
	{
		b.left = (std::min)(b.left, -x - Turned({ -x, y * along }, by.right, by.down, focal).x);
		b.right = (std::min)(b.right, Turned({ x, y * along }, by.right, by.down, focal).x - x);
		b.top = (std::min)(b.top, -y - Turned({ x * along, -y }, by.right, by.down, focal).y);
		b.bottom = (std::min)(b.bottom, Turned({ x * along, y }, by.right, by.down, focal).y - y);
	}
	for (double* side : { &b.left, &b.top, &b.right, &b.bottom })
		*side = (std::max)(*side - 1.0, 0.0); // the last pixel has no neighbour to be sampled with
	return b;
}

inline Beyond Most(const Beyond& a, const Beyond& b) noexcept
{
	return { (std::max)(a.left, b.left), (std::max)(a.top, b.top), (std::max)(a.right, b.right), (std::max)(a.bottom, b.bottom) };
}

// How the views of the two pictures are turned from that of a frame between them. seen: from the older one to the newer, share: where the frame is
inline Turn ToNewer(const Turn& seen, double share) noexcept { return { seen.right * (1.0 - share), seen.down * (1.0 - share), seen.known }; }
inline Turn ToOlder(const Turn& seen, double share) noexcept { return { -seen.right * share, -seen.down * share, seen.known }; }

// What src/standalone/shaders/WarpPicture.hlsli goes by
struct PictureConstants
{
	float size[2], real[2];
	float turn[4];
	float focal, unused[3];
	float toNewer[4], toOlder[4], beyond[4];
};
static_assert(sizeof(PictureConstants) == 96u);

// turn: what the frame is turned by, seen and share: as above. newer, older: 0 if that picture isn't there, 2 if it has no interface, 1 otherwise
inline PictureConstants ConstantsOf(uint32_t width, uint32_t height, double focal, const Turn& turn, const Turn& seen, double share, int newer, int older) noexcept
{
	PictureConstants c{};
	const auto way = [](double right, double down, float (&out)[4]) {
		out[0] = static_cast<float>(std::sin(right));
		out[1] = static_cast<float>(std::cos(right));
		out[2] = static_cast<float>(std::sin(down));
		out[3] = static_cast<float>(std::cos(down));
	};
	c.size[0] = static_cast<float>(width);
	c.size[1] = static_cast<float>(height);
	c.focal = static_cast<float>(focal);
	way(turn.right, turn.down, c.turn);
	// A place of the frame is found in one of the pictures by the turn from that picture's view to the frame's
	const Turn toNewer = ToNewer(seen, share), toOlder = ToOlder(seen, share);
	way(-toNewer.right, -toNewer.down, c.toNewer);
	way(-toOlder.right, -toOlder.down, c.toOlder);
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
	void Learn(const std::array<MotionSample, kCells>& samples, const float* shown, const Turn& turn, double focal) noexcept
	{
		if (!turn.known)
			return;
		for (uint32_t i = 0u; i < kCells; ++i)
		{
			const MotionSample& s = samples[i];
			const Place at = Turned({ s.x, s.y }, turn.right, turn.down, focal);
			const double moves = std::hypot(at.x - s.x, at.y - s.y); // if it turned with the view
			if (!(moves > 1.5) || !std::isfinite(s.vx) || !std::isfinite(s.vy))
				continue;
			const bool now = std::hypot(s.vx, s.vy) < moves * 0.35 || (shown && shown[i] > 0.5f), turned = !now && std::hypot(at.x - s.x - s.vx, at.y - s.y - s.vy) < moves * 0.35;
			const auto to = [&](float& what, bool on, float rate) { what += ((on ? 1.0f : 0.0f) - what) * rate * static_cast<float>((std::min)(moves / 4.0, 1.0)); };
			to(still[i], now, now ? 0.2f : 0.3f);
			if (now || turned)
				to(belongs[i], now, now ? 0.2f : 0.1f);
		}
		Find();
	}

	Cell At(uint32_t x, uint32_t y) const noexcept { return cells[y * kX + x]; }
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
	bool whole = false;
};

// ---- What the mouse does to the view -------------------------------------------------------------------------------------------------------

class MouseLook
{
public:
	explicit MouseLook(int64_t ticksPerSecond) noexcept : second(static_cast<double>(ticksPerSecond)) {}

	// The game showed a picture at `at` and the one before it at `before`, and the view turned by `turn` between them
	void Observe(const MouseTrack& mouse, int64_t before, int64_t at, const Turn& turn) noexcept
	{
		hadBefore = hadNow;
		hadNow = mouse.At(at - Ticks(age));
		offBefore = offNow;
		if (!turn.known || at <= before || static_cast<double>(at - before) > second * 0.25 || std::hypot(turn.right, turn.down) > kCut)
		{
			Break();
			return;
		}
		if (count == 0u || seen[(count - 1u) % kSeen].at != before)
		{
			spanFrom = 0;
			hadBefore = mouse.At(before - Ticks(age));
			offBefore = {};
		}
		seen[count % kSeen] = { before, at, turn.right, turn.down };
		++count;
		if (count % (ageKnown ? 12u : 4u) == 0u)
			FitAge(mouse);
		Follow(static_cast<double>(at - before) / second, turn);

		// Turns against counts, over spans that are long against the steps that the counts come in. A picture that the game was late with has an
		// older mouse than the others, by as much as nobody can tell: no span begins or ends there
		const bool wasLate = late;
		late = Late(at - before);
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
		if (!ageKnown || lasts < kSpan)
			return;
		const Counts moved = mouse.At(at - Ticks(age)) - mouse.At(spanFrom - Ticks(age));
		// And against how unevenly old the mouse in the game's pictures is: the counts at the two ends can be this span's or the next one's. Where
		// that is much of them, a longer one tells more
		const auto either = [&](int64_t end) {
			const Counts c = mouse.At(end - Ticks(age - uneven)) - mouse.At(end - Ticks(age + uneven));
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
		const Counts around = mouse.At(at) - mouse.At(spanFrom - Ticks(2.0 * age + 0.05));
		const bool quiet = std::fabs(around.x) + std::fabs(around.y) < 1.0;
		right.Measure(std::fabs(moved.x) < 0.5 ? 0.0 : moved.x, spanRight, quiet, ms);
		down.Measure(std::fabs(moved.y) < 0.5 ? 0.0 : moved.y, spanDown, quiet, ms);
		BeginSpan(at);
		ready = right.IsTrusted() || (ready && right.Trust() >= kLetGo);
	}

	// The game's next picture doesn't follow from its last: a cut, a pause
	void Break() noexcept
	{
		count = 0u;
		spanFrom = 0;
		late = false;
	}

	double AgeSeconds() const noexcept { return ageKnown ? age : 0.0; }
	bool Ready() const noexcept { return ageKnown && ready; }
	double PerCount() const noexcept { return right.PerUnit(); }
	int Trust() const noexcept { return right.Trust(); }

	// What a frame between the last two pictures has to turn by for the mouse to be where it is now. share: 1 is the newer picture
	Turn Missing(double share, Counts now) const noexcept
	{
		if (!ageKnown)
			return {};
		const Counts moved = now - (hadBefore + (hadNow - hadBefore) * share);
		const Counts off = offBefore + (offNow - offBefore) * share;
		return { moved.x * right.WeightedScale() - off.x, moved.y * down.WeightedScale() - off.y, true };
	}

	// The same for the pictures after those, which the game showed at `before` and `at`. The graphics card is still at the motion between them, so
	// how far the view did turn isn't known yet, and it is taken to have followed the mouse. before = 0: the newer one doesn't follow from the other
	Turn Ahead(const MouseTrack& mouse, int64_t before, int64_t at, double share, Counts now) const noexcept
	{
		if (!ageKnown)
			return {};
		const Counts has = mouse.At(at - Ticks(age)), had = before != 0 ? mouse.At(before - Ticks(age)) : has;
		const Counts moved = now - (had + (has - had) * share);
		const Counts off = before != 0 ? offNow * (1.0 - share * (1.0 - kOffKept)) : Counts{};
		return { moved.x * right.WeightedScale() - off.x, moved.y * down.WeightedScale() - off.y, true };
	}

private:
	static constexpr size_t kSeen = 48u;
	static constexpr double kCut = 0.6;         // radians in one picture: a cut, a map
	static constexpr double kSpan = 0.04, kSpanMost = 0.2; // seconds
	static constexpr int kSpanPictures = 3;     // or as many, where the game shows few
	static constexpr double kUnsure = 0.12;     // of a span's counts
	static constexpr int kLetGo = 4;            // of the calibration's trust, which begins at 10 and loses 3 with a span that doesn't fit
	static constexpr double kAgeStep = 0.002, kAgeMost = 0.16;
	static constexpr double kExplained = 0.8;   // of what the view turned, by the mouse
	static constexpr double kUneven = 0.006;    // seconds that the mouse in a picture may be older or younger than usual
	static constexpr double kOffKept = 0.8;     // of what a picture was off, in the next one
	static constexpr double kLate = 3.0, kLateLeast = 0.08; // times how far the last pictures are from the middle one, and of what that one took
	static constexpr double kUnevenMost = 0.015; // and that it's taken to be, by how well one age fits all pictures

	struct Seen
	{
		int64_t before, at;
		double right, down;
	};

	int64_t Ticks(double seconds) const noexcept { return static_cast<int64_t>(seconds * second); }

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

	// The share of the turns that the mouse doesn't explain when it is `candidate` seconds old in every picture
	double Unexplained(const MouseTrack& mouse, double candidate, size_t n) const noexcept
	{
		const int64_t old = Ticks(candidate);
		double xx = 0.0, xr = 0.0, rr = 0.0, yy = 0.0, yd = 0.0, dd = 0.0;
		for (size_t i = count - n; i < count; ++i)
		{
			const Seen& s = seen[i % kSeen];
			const Counts moved = mouse.At(s.at - old) - mouse.At(s.before - old);
			xx += moved.x * moved.x;
			xr += moved.x * s.right;
			rr += s.right * s.right;
			yy += moved.y * moved.y;
			yd += moved.y * s.down;
			dd += s.down * s.down;
		}
		if (xx < 400.0 || rr + dd <= 0.0)
			return 1.0;
		const double left = (rr - xr * xr / xx) + (yy > 100.0 ? dd - yd * yd / yy : dd);
		return (std::max)(left, 0.0) / (rr + dd);
	}

	void FitAge(const MouseTrack& mouse) noexcept
	{
		const size_t n = (std::min)(count, kSeen);
		if (n < 16u || mouse.Empty())
			return;
		double turned = 0.0;
		for (size_t i = count - n; i < count; ++i)
			turned += std::hypot(seen[i % kSeen].right, seen[i % kSeen].down);
		if (turned < 0.05)
			return; // three degrees: nothing to go by
		constexpr int kSteps = static_cast<int>(kAgeMost / kAgeStep) + 1;
		std::array<double, kSteps> cost{};
		int best = 0;
		for (int i = 0; i < kSteps; ++i)
		{
			cost[static_cast<size_t>(i)] = Unexplained(mouse, i * kAgeStep, n);
			if (cost[static_cast<size_t>(i)] < cost[static_cast<size_t>(best)])
				best = i;
		}
		const double least = cost[static_cast<size_t>(best)];
		// What is left of the turns at the best age is a hand's speed times how far a picture's mouse is off that age, at both of its ends
		const double period = static_cast<double>(seen[(count - 1u) % kSeen].at - seen[(count - n) % kSeen].before) / second / static_cast<double>(n);
		uneven = (std::min)(std::sqrt(least * 0.5) * period, kUnevenMost);
		if (least > 1.0 - kExplained || best == 0 || best == kSteps - 1)
			return;
		// An even movement fits every age alike: a wrong one has to be clearly worse
		const auto beside = [&](int off) { return cost[static_cast<size_t>(std::clamp(best + off, 0, kSteps - 1))]; };
		if ((std::min)(beside(-10), beside(10)) < least + 0.03)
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
		age = !ageKnown || std::fabs(middle - age) > 0.02 ? middle : age + (middle - age) * 0.2;
		ageKnown = true;
	}

	double second;
	std::array<Seen, kSeen> seen{};
	size_t count = 0u, fits = 0u;
	std::array<double, 7> ages{};
	double age = 0.0;
	double uneven = 0.0; // seconds
	bool ageKnown = false, ready = false;
	int64_t spanFrom = 0;
	double spanRight = 0.0, spanDown = 0.0;
	int spanPictures = 0;
	bool missed = false; // the picture before didn't fit
	bool late = false; // the last picture was
	Counts hadBefore, hadNow; // the mouse in the last two pictures
	Counts offBefore, offNow; // and how far the views were off that, in radians
	warp_probe::AxisCalibrator right, down;
};

// ---- What a frame is drawn with ------------------------------------------------------------------------------------------------------------

struct WarpLimits
{
	double most = 0.12; // radians. More than that hasn't been drawn by anyone
	double strength = 1.0;
};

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
