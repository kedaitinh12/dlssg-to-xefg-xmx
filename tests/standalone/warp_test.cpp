// SPDX-License-Identifier: GPL-3.0-or-later
//
// Frame Warp's arithmetic (src/warp/WarpPolicy.h, HostWarpPolicy.h) on made-up players and games: whether it finds out how far the mouse turns the view and how
// old the mouse in a picture is, how far a frame is still off after it was turned, and that it stays away from what isn't mouse look.
// Build: g++ -std=c++20 -O2 -I ../../src warp_test.cpp
#include "warp/HostWarpPolicy.h"
#include "warp/WarpPolicy.h"
#include "orbit_scene.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <functional>
#include <memory>
#include <random>
#include <vector>

using namespace xemfg_warp;

namespace
{
int gChecks = 0, gFailed = 0;
#define CHECK(c) do { ++gChecks; if (!(c)) { ++gFailed; std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); } } while (0)

constexpr int64_t kSecond = 10'000'000; // as QueryPerformanceCounter has it
int64_t Ticks(double seconds) { return static_cast<int64_t>(seconds * kSecond); }

// A hand on a mouse, a thousand times a second: slow sweeps, quick flicks, pauses
struct Hand
{
	std::vector<Counts> sum; // at each millisecond
	Hand(double seconds, uint32_t seed, double fast)
	{
		std::mt19937 rng(seed);
		std::normal_distribution<double> noise(0.0, 1.0);
		std::uniform_real_distribution<double> any(0.0, 1.0);
		double vx = 0.0, vy = 0.0, wantX = 0.0, wantY = 0.0, x = 0.0, y = 0.0, left = 0.0;
		for (int ms = 0; ms < static_cast<int>(seconds * 1000.0); ++ms)
		{
			if (--left <= 0.0)
			{
				const double kind = any(rng);
				const double speed = kind < 0.2 ? 0.0 : kind < 0.8 ? 1.2 : 6.0; // counts a millisecond
				wantX = noise(rng) * speed;
				wantY = noise(rng) * speed * 0.35;
				left = 60.0 + any(rng) * 350.0;
			}
			vx += (wantX * fast - vx) * 0.04;
			vy += (wantY * fast - vy) * 0.04;
			x += vx;
			y += vy;
			sum.push_back({ std::floor(x), std::floor(y) });
		}
	}
	bool Still(double from, double to) const
	{
		const Counts is = At(static_cast<int64_t>(to * 1000.0));
		for (auto ms = static_cast<int64_t>(from * 1000.0); ms < static_cast<int64_t>(to * 1000.0); ++ms)
			if (const Counts d = At(ms) - is; d.x != 0.0 || d.y != 0.0)
				return false;
		return true;
	}
	Counts At(int64_t ms) const { return sum[static_cast<size_t>(std::clamp(ms, int64_t{ 0 }, static_cast<int64_t>(sum.size()) - 1))]; }
};

struct Game
{
	double fps = 60.0, jitter = 0.08;
	double age = 0.045, ageJitter = 0.002;        // of the mouse in a picture when it is shown
	double perCount = 0.0006, ratio = 1.0;        // radians, and up and down against that
	double noise = 0.0003;                        // radians, of what is measured in the pictures
	int handedOver = 8;                           // Windows' steps, in ms
	double drift = 0.0;                           // radians a second that the view turns by itself
	double recoil = 0.0;                          // radians up at once, twice a second, and back in a fifth of one
	std::function<double(double)> scale;          // of perCount, over time: aiming down the sights
	int frames = 2;
	bool driven = true;                           // by the mouse at all
	double late = 0.0;                            // seconds that some of the pictures come later than their mouse has them, on average. 30 ms at most
	double held = 0.0;                            // the share of the pictures that come 5 to 35 ms later than their mouse has them
	double stutter = 0.0;                         // the share of the pictures that the game shows 30 to 70 ms late, long after it had their mouse
	int unread = 0;                               // frames that are shown before the graphics card has the turn of their picture
	double glide = 0.0;                           // seconds that the camera goes on for after the mouse
	double takenAt = 1e9;                         // seconds after which the view goes its own way, with the hand still on the mouse
};

struct Outcome
{
	bool ready = false;
	double readyAfter = 0.0;  // seconds
	double age = 0.0, perCount = 0.0, glide = 0.0;
	double before = 0.0, after = 0.0; // how far a frame is off, on average, in radians: as it is and turned
	double turned = 0.0;              // by how much it was turned, on average
	double steps = 0.0;               // of the shown view from frame to frame against the hand's own, on average, as a share
	double still = 0.0;               // the most that a frame was turned by while the hand lay still
	int trust = 0;
	int lost = 0;                     // how often it didn't know any more
	double known = 0.0;               // the share of the pictures that it knew in, once it did
	double weak = 0.0;                // and that it turned by less than 0.85 of what was missing
	double wrong = 0.0;               // seconds that it went on for after the view was taken from the mouse
};

Outcome Play(const Game& g, double seconds, uint32_t seed)
{
	const Hand hand(seconds + 1.0, seed, 0.0006 / g.perCount);
	std::mt19937 rng(seed + 77u);
	std::normal_distribution<double> noise(0.0, 1.0);
	auto mouse = std::make_unique<MouseTrack>(kSecond);
	MouseLook look(kSecond);
	Outcome o{};
	const auto scale = [&](double t) { return g.perCount * (g.scale ? g.scale(t) : 1.0); };
	// Where the view of a game points that has handled the mouse up to `t`
	std::vector<double> yaw(static_cast<size_t>((seconds + 1.0) * 1000.0)), pitch(yaw.size());
	for (size_t i = 1u; i < yaw.size(); ++i)
	{
		const double t = static_cast<double>(i) / 1000.0;
		const Counts d = hand.At(static_cast<int64_t>(i)) - hand.At(static_cast<int64_t>(i) - 1);
		yaw[i] = yaw[i - 1u] + (g.driven && t < g.takenAt ? d.x * scale(t) : 0.0) + (t < g.takenAt ? g.drift : 0.4 * std::sin(t * 1.7)) * 0.001;
		pitch[i] = pitch[i - 1u] + (g.driven && t < g.takenAt ? d.y * scale(t) * g.ratio : 0.0);
	}
	if (g.glide > 0.0)
		for (std::vector<double>* const v : { &yaw, &pitch })
			for (size_t i = 1u; i < v->size(); ++i)
				(*v)[i] = (*v)[i - 1u] + ((*v)[i] - (*v)[i - 1u]) * (1.0 - std::exp(-0.001 / g.glide));
	const auto kicked = [&](double t) { return -g.recoil * (std::max)(0.0, 1.0 - std::fmod(t, 0.5) * 5.0); };
	const auto view = [&](const std::vector<double>& v, double t) { return v[static_cast<size_t>(std::clamp(t * 1000.0, 0.0, static_cast<double>(v.size() - 1u)))]; };

	double at = 0.2, before = 0.0, hasBefore = 0.0;
	int64_t handed = 0;
	bool any = false;
	size_t n = 0u, seenSince = 0u;
	double lastShown = 0.0, lastHand = 0.0, stepOff = 0.0, stepAll = 0.0;
	const auto handOver = [&](double now) {
		for (; static_cast<double>(handed + g.handedOver) <= now * 1000.0; handed += g.handedOver)
		{
			const Counts d = hand.At(handed + g.handedOver) - hand.At(handed);
			if (d.x != 0.0 || d.y != 0.0)
				mouse->Add(Ticks(static_cast<double>(handed + g.handedOver) / 1000.0), d.x, d.y);
		}
	};
	while (at < seconds)
	{
		const double period = 1.0 / g.fps;
		double stuck = 0.0;
		if (std::uniform_real_distribution<double> one(0.0, 1.0); g.stutter > 0.0 && one(rng) < g.stutter)
			stuck = 0.03 + 0.04 * one(rng);
		at += stuck;
		const double next = at + period * (1.0 + std::clamp(noise(rng), -2.5, 2.5) * g.jitter);
		double has = at - stuck - g.age - noise(rng) * g.ageJitter; // the moment of the mouse in this picture
		if (g.late > 0.0)
			has -= (std::min)(-g.late * std::log(1.0 - std::uniform_real_distribution<double>(0.0, 1.0)(rng)), 0.03);
		if (std::uniform_real_distribution<double> one(0.0, 1.0); g.held > 0.0 && one(rng) < g.held)
			has -= 0.005 + 0.03 * one(rng);
		handOver(at + 0.004);
		if (any)
		{
			Turn t{ view(yaw, has) - view(yaw, hasBefore) + noise(rng) * g.noise, view(pitch, has) + kicked(at) - view(pitch, hasBefore) - kicked(before) + noise(rng) * g.noise, true };
			const auto observe = [&] {
				const bool knew = look.Ready();
				look.Observe(*mouse, Ticks(before), Ticks(at), t);
				o.lost += knew && !look.Ready();
				o.known += look.Ready();
				o.weak += o.ready && look.Missing(1.0, { 1.0, 0.0 }).right - look.Missing(1.0, {}).right < 0.85 * g.perCount;
				seenSince += knew || look.Ready() || o.ready;
				if (at > g.takenAt && look.Ready())
					o.wrong = at - g.takenAt;
			};
			if (g.unread == 0)
				observe();
			// The frames of this group, from the picture before to this one, each shown a part of a period later
			for (int i = 1; i <= g.frames; ++i)
			{
				const double share = static_cast<double>(i) / g.frames;
				const double shown = at + 0.004 + period * (i - 1) / g.frames;
				handOver(shown);
				if (g.unread != 0 && i == g.unread + 1)
					observe();
				const Counts now = look.Now(*mouse, Ticks(shown));
				const Turn w = Limited(i <= g.unread ? look.Ahead(*mouse, Ticks(before), Ticks(at), share, now) : look.Missing(share, now), WarpLimits{});
				if (hand.Still(shown - 0.25, shown))
					o.still = (std::max)(o.still, std::hypot(w.right, w.down));
				const double drawn = view(yaw, hasBefore) + (view(yaw, has) - view(yaw, hasBefore)) * share;
				const double want = view(yaw, shown);
				if (look.Ready() && !o.ready)
				{
					o.ready = true;
					o.readyAfter = at;
				}
				// A flick asks for more than there is picture for: it is turned as far as it goes, which the end of this test is about
				if (at > seconds * 0.5 && std::fabs(want - drawn) > 0.1)
					lastShown = 0.0;
				else if (at > seconds * 0.5)
				{
					++n;
					o.before += std::fabs(want - drawn);
					o.after += std::fabs(want - drawn - w.right);
					o.turned += std::hypot(w.right, w.down);
					const double is = drawn + w.right, hands = view(yaw, shown - 0.01);
					if (lastShown != 0.0)
					{
						stepOff += std::fabs((is - lastShown) - (hands - lastHand));
						stepAll += std::fabs(hands - lastHand);
					}
					lastShown = is;
					lastHand = hands;
				}
			}
		}
		any = true;
		before = at;
		hasBefore = has;
		at = next;
	}
	if (n != 0u)
	{
		o.before /= static_cast<double>(n);
		o.after /= static_cast<double>(n);
		o.turned /= static_cast<double>(n);
	}
	o.steps = stepAll > 0.0 ? stepOff / stepAll : 0.0;
	o.known = seenSince != 0u ? o.known / static_cast<double>(seenSince) : 0.0;
	o.weak = seenSince != 0u ? o.weak / static_cast<double>(seenSince) : 0.0;
	o.age = look.AgeSeconds();
	o.glide = look.GlideSeconds();
	o.perCount = look.PerCount();
	o.trust = look.Trust();
	return o;
}

// A thumb on a gamepad's right stick, a thousand times a second: it is pushed to a side for a while, all the way or not, let go, thrown over
struct Thumb
{
	std::vector<Counts> is; // from -1 to 1
	Thumb(double seconds, uint32_t seed)
	{
		std::mt19937 rng(seed);
		std::uniform_real_distribution<double> any(0.0, 1.0);
		std::normal_distribution<double> noise(0.0, 1.0);
		Counts at, want, shake;
		double left = 0.0, quick = 0.05;
		for (int ms = 0; ms < static_cast<int>(seconds * 1000.0); ++ms)
		{
			if (--left <= 0.0)
			{
				const double kind = any(rng), push = kind < 0.3 ? 0.0 : kind < 0.6 ? 1.0 : 0.3 + 0.6 * any(rng), way = (any(rng) < 0.5 ? 0.0 : 3.14159265) + noise(rng) * 0.35;
				want = { std::cos(way) * push, std::sin(way) * push };
				left = 120.0 + any(rng) * 900.0;
				quick = 1.0 / (10.0 + any(rng) * 25.0);
			}
			shake = shake + (Counts{ noise(rng) * 0.05, noise(rng) * 0.05 } - shake) * 0.02;
			at = at + (want + shake * (want.x != 0.0 ? 1.0 : 0.0) - at) * quick;
			is.push_back(at * (1.0 / (std::max)(1.0, std::hypot(at.x, at.y))));
		}
	}
	Counts At(double t) const { return is[static_cast<size_t>(std::clamp(t * 1000.0, 0.0, static_cast<double>(is.size() - 1u)))]; }
};

// What a game makes of it
struct StickGame
{
	double fps = 60.0, age = 0.05;
	double dead = 0.2, curve = 1.0, most = 3.0;   // of the stick, the power of what is left, radians a second
	double glide = 0.0, gathers = 0.0;            // seconds; how much quicker it gets by half a second of a stick that is pushed all the way
	int frames = 2;
	double held = 0.0;                            // as in Game
	bool driven = true;
};

Outcome Play(const StickGame& g, double seconds, uint32_t seed)
{
	const Thumb thumb(seconds + 1.0, seed);
	std::mt19937 rng(seed + 5u);
	std::normal_distribution<double> noise(0.0, 1.0);
	std::uniform_real_distribution<double> one(0.0, 1.0);
	std::vector<double> yaw(static_cast<size_t>((seconds + 1.0) * 1000.0)), pitch(yaw.size());
	double full = 0.0;
	Counts turns;
	for (size_t i = 1u; i < yaw.size(); ++i)
	{
		const Counts p = thumb.At(static_cast<double>(i) / 1000.0);
		const double all = std::hypot(p.x, p.y), left = std::clamp((all - g.dead) / (1.0 - g.dead), 0.0, 1.0);
		full = left > 0.95 ? full + 0.001 : 0.0;
		const double each = all > 0.0 ? std::pow(left, g.curve) * g.most / all * (1.0 + g.gathers * std::clamp((full - 0.2) / 0.3, 0.0, 1.0)) : 0.0;
		turns = turns + (Counts{ p.x * each, p.y * each * 0.6 } - turns) * (g.glide > 0.0 ? 0.001 / g.glide : 1.0);
		yaw[i] = yaw[i - 1u] + (g.driven ? turns.x : 1.2 * std::sin(static_cast<double>(i) * 0.0017)) * 0.001;
		pitch[i] = pitch[i - 1u] + (g.driven ? turns.y : 0.0) * 0.001;
	}
	const auto view = [&](const std::vector<double>& v, double t) { return v[static_cast<size_t>(std::clamp(t * 1000.0, 0.0, static_cast<double>(v.size() - 1u)))]; };
	auto look = std::make_unique<InputLook>(kSecond);
	Outcome o{};
	double at = 0.2, before = 0.0, hasBefore = 0.0, polled = 0.0;
	size_t n = 0u, since = 0u;
	const auto poll = [&](double now) {
		for (; polled + 0.001 <= now; polled += 0.004)
			look->stick.Add(Ticks(polled + 0.0005), thumb.At(polled).x, thumb.At(polled).y);
	};
	while (at < seconds)
	{
		const double period = 1.0 / g.fps;
		double has = at - g.age - noise(rng) * 0.002;
		if (g.held > 0.0 && one(rng) < g.held)
			has -= 0.005 + 0.03 * one(rng);
		poll(at + 0.004);
		if (before != 0.0)
		{
			const bool knew = look->Ready();
			look->Observe(Ticks(before), Ticks(at), { view(yaw, has) - view(yaw, hasBefore) + noise(rng) * 0.0003, view(pitch, has) - view(pitch, hasBefore) + noise(rng) * 0.0003, true });
			o.lost += knew && !look->Ready();
			since += o.ready;
			o.known += o.ready && look->Ready();
			if (!o.ready && look->Ready())
			{
				o.ready = true;
				o.readyAfter = at;
			}
			for (int i = 1; i <= g.frames; ++i)
			{
				const double share = static_cast<double>(i) / g.frames, shown = at + 0.004 + period * (i - 1) / g.frames;
				poll(shown);
				const Turn w = look->Ready() ? Limited(look->Missing(share, Ticks(shown)), WarpLimits{}) : Turn{};
				bool rests = true;
				for (double b = 0.0; b < 0.35 + 4.0 * g.glide && rests; b += 0.01)
					rests = std::hypot(thumb.At(shown - b).x, thumb.At(shown - b).y) < 0.1;
				if (rests)
					o.still = (std::max)(o.still, std::hypot(w.right, w.down));
				const double drawn = view(yaw, hasBefore) + (view(yaw, has) - view(yaw, hasBefore)) * share, want = view(yaw, shown);
				if (at > seconds * 0.5 && std::fabs(want - drawn) < 0.1)
				{
					++n;
					o.before += std::fabs(want - drawn);
					o.after += std::fabs(want - drawn - w.right);
				}
			}
		}
		before = at;
		hasBefore = has;
		at += period * (1.0 + std::clamp(noise(rng), -2.5, 2.5) * 0.08);
	}
	if (n != 0u)
	{
		o.before /= static_cast<double>(n);
		o.after /= static_cast<double>(n);
	}
	o.known = since != 0u ? o.known / static_cast<double>(since) : 0.0;
	o.age = look->AgeSeconds();
	o.glide = look->GlideSeconds();
	o.perCount = look->PerCount();
	return o;
}

void Print(const char* name, const Outcome& o)
{
	std::printf("%-34s ready %d after %4.1f s, age %5.1f ms, per count %8.6f, off %.4f -> %.4f rad, turned %.4f, steps off %.0f %%, still %.4f, trust %d, known %.0f %%, lost %d times, glides %.0f ms\n", name, o.ready, o.readyAfter,
		o.age * 1000.0, o.perCount, o.before, o.after, o.turned, o.steps * 100.0, o.still, o.trust, o.known * 100.0, o.lost, o.glide * 1000.0);
}
} // namespace

// A walk through a hall with three pillars, in a view that looks around, at the 32 x 18 places that are read back: how each moves, how far away it is, and
// what the pictures say of it. In front of it a weapon that comes from the lower right and sways, an interface over it, or a hero who is seen from behind
struct Hall
{
	static constexpr size_t N = Figure::kCells;
	double half = 8.0, room = 1.2; // from the middle to a wall, and how near the player gets to one
	double tip = 0.9, wide = 1.0;  // how far away the weapon's end is, and how wide it is. 0: there is none
	double lag = 0.15;             // of the turn, that it stays behind
	bool own = true;               // its motion is its own, and not the scene's behind it
	bool hero = false, rests = false, reversed = true;
	double unit = 1.0; // of the depth, in a meter
	Planes planes{ 0.1, 1000.0 };

	explicit Hall(unsigned seed) : dice(seed) {}

	struct Limits
	{
		int since = -1, gone = -1;
		double least = 1e9, most = 0.0, last = 0.0;
		void Add(int n, double limit)
		{
			last = limit;
			if (limit > 0.0)
			{
				since = since < 0 ? n : since;
				least = (std::min)(least, limit), most = (std::max)(most, limit);
			}
			else if (since >= 0 && gone < 0)
				gone = n;
		}
	};

	void Step(Weapon& weapon)
	{
		planes = { 0.1 * unit, 1000.0 * unit };
		std::normal_distribution<double> bell(0.0, 1.0);
		const double before[4] = { x, z, yaw, pitch };
		rate += ((rests ? 0.0 : 5.0 * bell(dice)) - rate) * 0.15;
		up += ((rests ? 0.0 : 2.0 * bell(dice)) - up) * 0.15;
		if (std::fabs(x + 1.5 * std::sin(yaw)) > half - room || std::fabs(z + 1.5 * std::cos(yaw)) > kLong - room) // back to the middle
			rate += std::remainder(std::atan2(-x, -z) - yaw, 6.283185307) > 0.0 ? 0.25 : -0.25;
		if (!rests)
		{
			yaw += rate / 57.29578;
			pitch = std::clamp(pitch + up / 57.29578, -0.5, 0.5);
			x = std::clamp(x + 0.05 * std::sin(yaw), room - half, half - room);
			z = std::clamp(z + 0.05 * std::cos(yaw), room - kLong, kLong - room);
		}
		const double focal = Focal(1080, 1.03);
		std::array<MotionSample, N> samples{};
		std::array<float, N> nearness{}, looks{};
		for (size_t i = 0; i < N; ++i)
		{
			const double px = (i % 32 + 0.5) * 60.0 - 960.0, py = (static_cast<double>(i / 32) + 0.5) * 60.0 - 540.0;
			// To the world and back into the view before. Down is up there: y goes up
			const double c = std::cos(pitch), s = std::sin(pitch), dx = px / focal, dy = py / focal, ahead = c - dy * s;
			const double way[3] = { dx * std::cos(yaw) + ahead * std::sin(yaw), -(dy * c + s), -dx * std::sin(yaw) + ahead * std::cos(yaw) };
			double away = Away(way);
			const double rx = x + away * way[0] - before[0], rz = z + away * way[2] - before[1], ry = away * way[1];
			const double cx = rx * std::cos(before[2]) - rz * std::sin(before[2]), cz = rx * std::sin(before[2]) + rz * std::cos(before[2]);
			const double deep = cz * std::cos(before[3]) - ry * std::sin(before[3]), down = -ry * std::cos(before[3]) - cz * std::sin(before[3]);
			double vx = cx / deep * focal - px + 0.2 * bell(dice), vy = down / deep * focal - py + 0.2 * bell(dice);
			if (!(deep > 0.05))
				vx = vy = std::nan("");
			looks[i] = -1.0f;
			const double u = px / 1920.0, v = py / 1080.0, k = (v - 0.06) / 0.44;
			if (hero ? std::fabs(u + 0.02) < 0.07 && v > -0.12 && v < 0.42 : k >= 0.0 && k <= 1.0 && wide > 0.0 && std::fabs(u - 0.02 - 0.2 * k) <= 0.02 + 0.1 * k * wide)
			{
				away = hero ? 3.2 : 0.28 + (tip - 0.28) * (1.0 - k);
				if (own || hero)
				{
					vx = lag * vx + (hero ? 1.5 : 0.4) * bell(dice);
					vy = lag * vy + (hero ? 1.5 : 0.4) * bell(dice);
				}
				else
					looks[i] = 1.0f;
			}
			else if ((i * 2654435761u >> 16) % 25u == 0u) // the interface, where the game gives no picture without it
				looks[i] = 1.0f;
			samples[i] = { static_cast<float>(px), static_cast<float>(py), static_cast<float>(vx), static_cast<float>(vy) };
			const double depth = (1.0 / (away * unit) - 1.0 / planes.end) / (1.0 / planes.begin - 1.0 / planes.end);
			nearness[i] = static_cast<float>(NearAt(static_cast<float>(reversed ? depth : 1.0 - depth), planes, reversed));
		}
		const Turn turn = lens.Observe(samples, N, 1080, 1.03);
		weapon.Observe(samples, nearness, looks.data(), turn, Place{ 0.0, 0.0 }, lens.Away(1080));
	}

private:
	static constexpr double kLong = 10.0;
	double Away(const double (&way)[3]) const
	{
		double t = 1e9;
		const auto wall = [&](double from, double along, double at) {
			if (const double k = (at - from) / along; std::isfinite(k) && k > 1e-6)
				t = (std::min)(t, k);
		};
		wall(0.0, way[1], way[1] < 0.0 ? -1.7 : 1.6);
		for (const double side : { -1.0, 1.0 })
			wall(x, way[0], half * side), wall(z, way[2], kLong * side);
		for (int i = 0; i < 3; ++i)
		{
			const double ox = x + 4.0 - 4.0 * i, oz = z - 3.0 + 2.0 * i, a = way[0] * way[0] + way[2] * way[2], b = ox * way[0] + oz * way[2], d = b * b - a * (ox * ox + oz * oz - 0.16);
			if (d > 0.0 && -b - std::sqrt(d) > 1e-6)
				t = (std::min)(t, (-b - std::sqrt(d)) / a);
		}
		return t;
	}

	std::mt19937 dice;
	Lens lens;
	double x = 0.0, z = 0.0, yaw = 0.0, pitch = 0.0, rate = 0.0, up = 0.0;
};

int main(int argc, char**)
{
	const bool print = argc > 1;

	// The track: even between two steps, and the end is the end
	{
		MouseTrack m(kSecond);
		CHECK(m.Empty() && m.At(5).x == 0.0);
		m.Add(Ticks(1.000), 10.0, -4.0);
		m.Add(Ticks(1.008), 20.0, 0.0);
		CHECK(m.At(Ticks(0.5)).x == 0.0);
		CHECK(std::fabs(m.At(Ticks(1.004)).x - 20.0) < 0.01);
		CHECK(m.At(Ticks(1.008)).x == 30.0 && m.At(Ticks(9.0)).x == 30.0 && m.At(Ticks(9.0)).y == -4.0);
		m.Add(Ticks(2.0), 8.0, 0.0); // after a rest it moved just before, not all the time
		CHECK(m.At(Ticks(1.5)).x == 30.0 && m.At(Ticks(2.0)).x == 38.0);
		for (int i = 0; i < 5000; ++i)
			m.Add(Ticks(2.0 + i * 0.001), 1.0, 0.0);
		CHECK(m.At(Ticks(9.0)).x == 5038.0 && std::fabs(m.At(Ticks(6.5)).x - 4538.0) < 1.5);
	}

	// The turn that most of a picture agrees on
	{
		const double focal = Focal(1080.0, 1.03);
		std::mt19937 rng(3);
		std::normal_distribution<float> noise(0.0f, 0.15f);
		for (const double angle : { 0.002, 0.02, 0.1, -0.05 })
			for (const double still : { 0.0, 0.3, 0.55 }) // interface, a weapon, a car's inside
			{
				std::array<MotionSample, 576> s{};
				for (size_t i = 0u; i < s.size(); ++i)
				{
					const double x = (static_cast<double>(i % 32u) + 0.5) * 60.0 - 960.0, y = (static_cast<double>(i / 32u) + 0.5) * 60.0 - 540.0;
					const bool stands = static_cast<double>(i % 97u) < still * 97.0, other = i % 11u == 5u;
					const Place was = Turned({ x, y }, angle, -0.4 * angle, focal);
					s[i] = { static_cast<float>(x), static_cast<float>(y), stands ? 0.0f : static_cast<float>(was.x - x) + noise(rng) + (other ? 40.0f : 0.0f),
						stands ? 0.0f : static_cast<float>(was.y - y) + noise(rng) };
				}
				const Turn t = TurnOf(s, s.size(), focal);
				CHECK(t.known && std::fabs(t.right - angle) < 0.0001 && std::fabs(t.down + 0.4 * angle) < 0.0001);
			}
		std::array<MotionSample, 576> s{};
		CHECK(TurnOf(s, s.size(), focal).known && TurnOf(s, s.size(), focal).right == 0.0); // nothing moves
		std::uniform_real_distribution<float> any(-60.0f, 60.0f);
		for (auto& p : s)
			p = { any(rng) * 16.0f, any(rng) * 9.0f, any(rng), any(rng) };
		CHECK(!TurnOf(s, s.size(), focal).known); // everything goes its own way
	}

	// How wide the view is and how far down the camera looks, by the motion while it turns. The motion is that of a scene in space: what is on the
	// ground is near, the rest 8 to 45 m away, a fifth stands still on the screen and a tenth goes its own way
	{
		struct Axis { double x, y, z; }; // to the right, down, ahead
		const auto pitched = [](Axis v, double a) { return Axis{ v.x, std::cos(a) * v.y + std::sin(a) * v.z, std::cos(a) * v.z - std::sin(a) * v.y }; };
		const auto yawed = [](Axis v, double a) { return Axis{ std::cos(a) * v.x + std::sin(a) * v.z, v.y, std::cos(a) * v.z - std::sin(a) * v.x }; };
		std::mt19937 rng(11);
		std::normal_distribution<float> noise(0.0f, 0.3f);
		// where: how far the camera went between the two pictures
		const auto picture = [&](double focal, double yaw, double down, double yawNow, double downNow, Axis where) {
			std::array<MotionSample, 576> s{};
			for (size_t i = 0u; i < s.size(); ++i)
			{
				const double x = (static_cast<double>(i % 32u) + 0.5) * 60.0 - 960.0, y = (static_cast<double>(i / 32u) + 0.5) * 60.0 - 540.0;
				const Axis way = yawed(pitched({ x, y, focal }, downNow), yawNow);
				const double all = std::sqrt(way.x * way.x + way.y * way.y + way.z * way.z), away = 8.0 + static_cast<double>(i * 7919u % 37u);
				const double to = way.y > 0.0 ? (std::min)(away, 1.7 * all / way.y) / all : away / all;
				const Axis was = pitched(yawed({ way.x * to + where.x, way.y * to + where.y, way.z * to + where.z }, -yaw), -down);
				const bool stands = i % 97u < 19u, own = i % 11u == 5u;
				s[i] = { static_cast<float>(x), static_cast<float>(y), stands ? 0.0f : static_cast<float>(was.x / was.z * focal - x) + noise(rng) + (own ? 40.0f : 0.0f),
					stands ? 0.0f : static_cast<float>(was.y / was.z * focal - y) + noise(rng) };
			}
			return s;
		};
		const auto across = [](double fov) { return 2.0 * std::atan(std::tan(fov * 0.5) * 16.0 / 9.0) * 57.29578; };
		// How far off a frame's outer part is that is turned by half of what the view turned: against where the scene is seen from there. In the middle half
		// of the width it isn't looked at
		const auto off = [&](const Turn& by, double focal, double yaw, double down, double yawTo, double downTo, double real) {
			double sum = 0.0;
			int n = 0;
			for (double y = -500.0; y <= 500.0; y += 100.0)
				for (double x = -940.0; x <= 940.0; x += 94.0)
				{
					if (std::fabs(x) < 480.0)
						continue;
					const Axis to = pitched(yawed(yawed(pitched({ x, y, real }, downTo), yawTo), -yaw), -down);
					const Place is = Turned({ x, y }, by, focal);
					sum += std::hypot(is.x - to.x / to.z * real, is.y - to.y / to.z * real);
					++n;
				}
			return sum / n;
		};
		for (const double wide : { 60.0, 75.0, 90.0, 105.0, 120.0 })
			for (const double degrees : { 0.0, 10.0, 25.0, 45.0, 60.0, -30.0 })
			{
				const double focal = 960.0 / std::tan(wide * 0.5 / 57.29578);
				Lens lens;
				double yaw = 0.0, down = degrees / 57.29578, worst = 0.0;
				int found = 0, before = 0, late = 0;
				for (int n = 0; n < 60; ++n)
				{
					const double by = 0.012 * (1.0 + n % 7 / 3.0) * (n / 20 % 2 ? -1.0 : 1.0), dips = 0.002 * std::sin(n * 0.3);
					const auto s = picture(focal, yaw, down, yaw + by, down + dips, {});
					const Turn t = lens.Observe(s, s.size(), 1080.0, 0.0);
					before += TurnOf(s, s.size(), Focal(1080.0, kUsualFov)).right != 0.0;
					yaw += by;
					down += dips;
					late += !lens.Known();
					if (n < 30)
						continue;
					found += t.known;
					worst = (std::max)(worst, std::fabs(lens.OfHand(t).right / by - 1.0));
				}
				CHECK(found == 30 && late <= 20 && worst < 0.02);
				CHECK(std::fabs(across(lens.Fov()) - wide) < 1.0 && std::fabs(lens.Down() - down) < 0.01 && lens.Leans() && lens.Settled());
				// A frame that is turned by the hand: as the view would
				const Turn hand{ 0.05, 0.01, true }, usual = hand;
				const double is = off(lens.OfView(hand, {}, 1.0), lens.Away(1080.0), yaw, down, yaw + hand.right, down + hand.down, focal),
					was = off(usual, Focal(1080.0, kUsualFov), yaw, down, yaw + hand.right, down + hand.down, focal);
				CHECK(is < 1.5);
				if (print)
					std::printf("%3.0f degrees across, looks down %3.0f: seen as %5.1f and %5.1f after %2d pictures, a turn is found in %2d of 30, by the usual view in %2d of 60, a frame's outer part is %4.1f pixels off, by the usual view %5.1f\n",
						wide, down * 57.29578, across(lens.Fov()), lens.Down() * 57.29578, late, found, before, is, was);
			}
		// Turned by nothing it stays, and what the camera's axes do is taken apart as it was put together
		const Turn put = Lens::About(0.7, { 0.1, -0.03, true });
		CHECK(std::fabs(Lens::About(0.7, { 0.0, 0.0, true }).right) + std::fabs(Lens::About(0.7, { 0.0, 0.0, true }).over) < 1e-12 && std::fabs(Lens::About(0.0, { 0.1, -0.03, true }).down + 0.03) < 1e-12);
		CHECK(put.over > 0.05 && put.right > 0.07 && put.right < 0.08);

		// The game says how wide it is. That is taken where it is seen as well, and not where it's plainly another one
		for (const double says : { 1.0, 1.7 })
		{
			const double focal = Focal(1080.0, 1.0);
			Lens lens;
			double yaw = 0.0;
			for (int n = 0; n < 40; ++n)
			{
				const auto s = picture(focal, yaw, 0.2, yaw + 0.02, 0.2, {});
				lens.Observe(s, s.size(), 1080.0, says);
				CHECK(lens.Settled());
				yaw += 0.02;
			}
			CHECK(says == 1.0 ? lens.Fov() == 1.0 || std::fabs(lens.Fov() - 1.0) < 1e-9 : std::fabs(lens.Fov() - 1.0) < 0.02);
		}
		// Aiming down the sights and back. And the hero runs, 5 m a second: what is near goes past, and a turn is still seen
		{
			Lens lens;
			double yaw = 0.0;
			for (int n = 0; n < 160; ++n)
			{
				const double fov = n < 40 || n >= 100 ? 1.03 : 0.5, by = fov * 0.02;
				const auto s = picture(Focal(1080.0, fov), yaw, 0.1, yaw + by, 0.1, {});
				lens.Observe(s, s.size(), 1080.0, 0.0);
				yaw += by;
				if ((n > 60 && n < 100) || n > 120)
					CHECK(std::fabs(lens.Fov() / fov - 1.0) < 0.03);
			}
			int found = 0, before = 0;
			double wrong = 0.0;
			for (int n = 0; n < 60; ++n)
			{
				const auto s = picture(Focal(1080.0, 1.03), yaw, 0.0, yaw + 0.02, 0.0, { std::sin(yaw) * 0.083, 0.0, std::cos(yaw) * 0.083 });
				const Turn t = lens.Observe(s, s.size(), 1080.0, 0.0);
				yaw += 0.02;
				found += t.right != 0.0;
				wrong += t.right != 0.0 ? std::fabs(lens.OfHand(t).right / 0.02 - 1.0) : 0.0;
				before += TurnOf(s, s.size(), Focal(1080.0, 1.03)).right != 0.0;
			}
			if (print)
				std::printf("a hero who runs: a turn is found in %d of 60 pictures, %.1f %% off, without the second look in %d\n", found, wrong / (std::max)(found, 1) * 100.0, before);
			CHECK(found >= 30 && wrong / (std::max)(found, 1) < 0.06 && std::fabs(lens.Fov() / 1.03 - 1.0) < 0.05);
			// Who runs and doesn't turn doesn't turn
			for (const Axis where : { Axis{ 0.0, 0.0, 0.083 }, Axis{ 0.083, 0.0, 0.0 } })
			{
				const auto s = picture(Focal(1080.0, 1.03), 0.0, 0.0, 0.0, 0.0, where);
				CHECK(!lens.Observe(s, s.size(), 1080.0, 0.0).known);
			}
		}
	}

	// The dark rim of a picture is the picture's and not the scene's: how dark it is, by what places lose on their way outwards. The scene's light differs from
	// place to place, and each reading is some percent off. A quarter of the picture stands still
	{
		const double focal = Focal(1080.0, 1.03);
		const auto rim = [](int kind, double x, double y) {
			const double r = (x * x + y * y) / (960.0 * 960.0 + 540.0 * 540.0), e = std::clamp((std::sqrt(r) - 0.45) / 0.65, 0.0, 1.0);
			return kind == 0 ? 1.0 : kind == 1 ? 1.0 - 0.35 * r : 1.0 - 0.7 * e * e * (3.0 - 2.0 * e);
		};
		for (const int kind : { 0, 1, 2 })
			for (const bool brightens : { false, true }) // and the game's exposure with it
			{
				std::mt19937 rng(17);
				std::normal_distribution<double> noise(0.0, 0.06);
				Rim found;
				double yaw = 0.0;
				int after = 0;
				for (int n = 0; n < 400; ++n)
				{
					const double by = 0.02 * std::sin(n * 0.05) + 0.004;
					const Turn turn = Lens::About(0.2, { by, 0.003 * std::sin(n * 0.11), true });
					std::array<MotionSample, 576> s{};
					std::array<Light, 576> light{};
					for (size_t i = 0u; i < s.size(); ++i)
					{
						const double x = (static_cast<double>(i % 32u) + 0.5) * 60.0 - 960.0, y = (static_cast<double>(i / 32u) + 0.5) * 60.0 - 540.0;
						const Place was = Turned({ x, y }, turn, focal);
						const bool stands = i % 4u == 1u;
						s[i] = { static_cast<float>(x), static_cast<float>(y), stands ? 0.0f : static_cast<float>(was.x - x), stands ? 0.0f : static_cast<float>(was.y - y) };
						const double scene = 0.3 + 0.2 * std::sin((std::atan(x / focal) + yaw) * 9.0) + 0.05 * std::sin(y / 70.0);
						light[i] = { static_cast<float>(scene * rim(kind, x, y) * std::exp(noise(rng)) * (brightens ? 1.03 : 1.0)), static_cast<float>(scene * (stands ? rim(kind, x, y) : rim(kind, was.x, was.y)) * std::exp(noise(rng))) };
					}
					yaw += by;
					found.Observe(s, light, turn, 1920.0, 1080.0, focal);
					after += found.First() == 0.0 && found.Second() == 0.0 && found.Third() == 0.0;
				}
				// A frame that is turned by 40 pixels, in the outer third of its width
				double before = 0.0, left = 0.0;
				int places = 0;
				for (double y = -480.0; y <= 480.0; y += 80.0)
					for (double x = 640.0; x <= 900.0; x += 20.0)
					{
						const auto took = [&](double px) { const double r = (px * px + y * y) / (960.0 * 960.0 + 540.0 * 540.0); return (found.First() + (found.Second() + found.Third() * r) * r) * r; };
						const double is = rim(kind, x + 40.0, y) / rim(kind, x, y);
						before += std::fabs(is - 1.0);
						left += std::fabs(is * std::exp(took(x + 40.0) - took(x)) - 1.0);
						++places;
					}
				if (print)
					std::printf("a dark rim, kind %d%s: seen after %3d pictures, %.0f %% in the corners. A frame turned by 40 pixels has %.1f %% too little light at its side, %.1f %% with it\n", kind, brightens ? ", brightens" : "",
						after, found.Corner() * 100.0, before / places * 100.0, left / places * 100.0);
				CHECK(kind == 0 ? after == 400 : after < 200 && left < before * (kind == 1 ? 0.4 : 0.06)); // it was 0.12 for the late one, with two terms
			}
	}

	// What the pictures before and behind a frame have beyond its edges
	{
		const double focal = Focal(1080.0, 1.03);
		const Turn seen{ 0.04, -0.01, true };
		const Beyond newer = BeyondOf(1920.0, 1080.0, ToNewer(seen, 0.25), focal), older = BeyondOf(1920.0, 1080.0, ToOlder(seen, 0.25), focal);
		CHECK(newer.right > 45.0 && newer.left == 0.0 && newer.bottom == 0.0);
		CHECK(older.left > 12.0 && older.left < 20.0 && older.right == 0.0 && older.top == 0.0);
		const Beyond up = BeyondOf(1920.0, 1080.0, { 0.0, -0.01, true }, focal);
		CHECK(up.top > 9.0 && up.bottom == 0.0 && up.left == 0.0 && up.right == 0.0);
		CHECK(BeyondOf(1920.0, 1080.0, ToNewer(seen, 1.0), focal).right == 0.0); // the newer one itself
		const Beyond both = Most(newer, older);
		CHECK(both.right == newer.right && both.left == older.left);
		// A place within that is in the picture: turned by as much the other way
		for (const double y : { -500.0, 0.0, 500.0 })
		{
			const Turn by = ToNewer(seen, 0.25);
			const Place in = Turned({ 960.0 + newer.right, y }, -by.right, -by.down, focal);
			CHECK(in.x < 960.0 && in.x > 900.0);
		}
	}

	// A hero seen from behind is held whole or not at all, and what is small or at the side is each pixel's own
	{
		const double focal = Focal(1080.0, 1.03);
		std::mt19937 rng(5);
		const Turn turn{ 0.02, 0.0, true };
		const auto picture = [&](auto&& stands) {
			std::array<MotionSample, Figure::kCells> s{};
			for (uint32_t i = 0u; i < Figure::kCells; ++i)
			{
				const double x = (i % 32u + 0.5) * 60.0 - 960.0, y = (static_cast<double>(i / 32u) + 0.5) * 60.0 - 540.0;
				const Place was = Turned({ x, y }, turn.right, turn.down, focal);
				const int does = stands(i % 32u, i / 32u); // 0: turns with the view, 1: stands still, 2: goes its own way
				const float vx = does == 1 ? 0.0f : static_cast<float>(was.x - x), vy = does == 1 ? 0.0f : static_cast<float>(was.y - y);
				// An arm goes one way and a leg another
				const float own = 12.0f + 4.0f * static_cast<float>(i % 5u), around = 2.4f * static_cast<float>(i % 7u);
				s[i] = { static_cast<float>(x), static_cast<float>(y), does == 2 ? vx * 0.4f + own * std::cos(around) : vx, does == 2 ? vy + own * std::sin(around) : vy };
			}
			return s;
		};
		const auto hero = [](uint32_t x, uint32_t y) { return x >= 13u && x < 19u && y >= 6u && y < 17u; };
		std::uniform_real_distribution<double> chance(0.0, 1.0);
		const auto counts = [&](const Figure& f) {
			std::array<int, 4> n{}, out{};
			for (uint32_t i = 0u; i < Figure::kCells; ++i)
				++(hero(i % 32u, i / 32u) ? n : out)[static_cast<size_t>(f.At(i % 32u, i / 32u))];
			return std::pair{ n, out };
		};
		{
			// Four fifths of it stand still in each picture, other ones each time, and three places never do
			Figure f;
			for (int n = 0; n < 40; ++n)
				f.Learn(picture([&](uint32_t x, uint32_t y) { return !hero(x, y) ? 0 : chance(rng) < 0.85 && !(y == 10u && x >= 14u && x < 17u) ? 1 : 2; }), nullptr, turn, focal);
			const auto [in, out] = counts(f);
			CHECK(in[static_cast<size_t>(Figure::Cell::Held)] >= 30 && in[static_cast<size_t>(Figure::Cell::AsItIs)] + in[static_cast<size_t>(Figure::Cell::Dropped)] <= 4);
			CHECK(out[static_cast<size_t>(Figure::Cell::Held)] == 0 && out[static_cast<size_t>(Figure::Cell::Dropped)] == 0);
			CHECK(f.At(15u, 10u) == Figure::Cell::Held); // a gap in it
			const auto packed = f.Packed();
			CHECK((packed[(10u * 32u + 15u) / 16u] >> ((10u * 32u + 15u) % 16u * 2u) & 3u) == static_cast<uint32_t>(Figure::Cell::Held));
			// It runs now, and little of it matches
			for (int n = 0; n < 40; ++n)
				f.Learn(picture([&](uint32_t x, uint32_t y) { return !hero(x, y) ? 0 : y < 9u || chance(rng) < 0.3 ? 1 : 2; }), nullptr, turn, focal);
			const auto [less, others] = counts(f);
			CHECK(less[static_cast<size_t>(Figure::Cell::Held)] == 0 && less[static_cast<size_t>(Figure::Cell::Edge)] == 0 && less[static_cast<size_t>(Figure::Cell::Dropped)] >= 24);
			CHECK(others[static_cast<size_t>(Figure::Cell::Held)] == 0);
			// And it is gone: the scene is seen where it was
			for (int n = 0; n < 40; ++n)
				f.Learn(picture([](uint32_t, uint32_t) { return 0; }), nullptr, turn, focal);
			CHECK(f.At(15u, 10u) == Figure::Cell::AsItIs && f.At(15u, 7u) == Figure::Cell::AsItIs);
		}
		Figure none, small, menu, car;
		for (int n = 0; n < 40; ++n)
		{
			none.Learn(picture([](uint32_t, uint32_t) { return 0; }), nullptr, turn, focal);
			small.Learn(picture([](uint32_t x, uint32_t y) { return (x == 15u || x == 16u) && y == 8u ? 1 : 0; }), nullptr, turn, focal); // a crosshair
			menu.Learn(picture([](uint32_t, uint32_t y) { return y < 15u ? 1 : 0; }), nullptr, turn, focal);
			car.Learn(picture([](uint32_t x, uint32_t y) { return y < 2u || y >= 12u || x < 2u || x >= 30u ? 1 : 0; }), nullptr, turn, focal);
		}
		const auto all = [](const Figure& f, Figure::Cell what) {
			uint32_t n = 0u;
			for (uint32_t i = 0u; i < Figure::kCells; ++i)
				n += f.At(i % 32u, i / 32u) == what;
			return n;
		};
		CHECK(all(none, Figure::Cell::AsItIs) == Figure::kCells && all(small, Figure::Cell::AsItIs) == Figure::kCells && all(menu, Figure::Cell::AsItIs) == Figure::kCells);
		CHECK(car.At(16u, 15u) == Figure::Cell::Held && car.At(16u, 7u) == Figure::Cell::AsItIs); // the wheel, and not what is seen through the window
		// What the pictures say counts where the motion has nothing of it
		Figure shown;
		std::array<float, Figure::kCells> pictures{};
		for (uint32_t i = 0u; i < Figure::kCells; ++i)
			pictures[i] = hero(i % 32u, i / 32u) ? 1.0f : -1.0f;
		for (int n = 0; n < 40; ++n)
			shown.Learn(picture([](uint32_t, uint32_t) { return 0; }), pictures.data(), turn, focal);
		CHECK(shown.At(16u, 12u) == Figure::Cell::Held);

		// A weapon that sways after a view that swings from side to side, by a fifth of what the view does. It stays held where the view turns back and
		// both move alike for a moment. And once it is put away, the scene in its place is let go
		for (const float more : { 0.0f, 3.0f })
		{
			Figure held;
			const auto swing = [&](int n, bool there) {
				const auto by = [&](double at) { return 0.03 * std::sin(at * 0.21); };
				const Turn t{ by(n), 0.0, true };
				std::array<MotionSample, Figure::kCells> s{};
				for (uint32_t i = 0u; i < Figure::kCells; ++i)
				{
					const double x = (i % 32u + 0.5) * 60.0 - 960.0, y = (static_cast<double>(i / 32u) + 0.5) * 60.0 - 540.0;
					const Place was = Turned({ x, y }, t.right, t.down, focal);
					const bool weapon = there && hero(i % 32u, i / 32u);
					const auto sway = static_cast<float>(-0.2 * focal * by(n - 3.0)) - more * static_cast<float>(std::cos((n - 3.0) * 0.21));
					s[i] = { static_cast<float>(x), static_cast<float>(y), weapon ? sway : static_cast<float>(was.x - x), weapon ? 0.0f : static_cast<float>(was.y - y) };
				}
				held.Learn(s, nullptr, t, focal);
			};
			bool always = true;
			for (int n = 0; n < 150; ++n)
			{
				swing(n, true);
				always = always && (n < 12 || held.At(16u, 12u) == Figure::Cell::Held);
			}
			CHECK(always);
			int gone = 0;
			for (int n = 150; n < 180 && held.At(16u, 12u) != Figure::Cell::AsItIs; ++n, ++gone)
				swing(n, false);
			CHECK(gone < 25);
		}
	}

	// Players and games
	struct Case
	{
		const char* name;
		Game game;
	};
	Game slow, fast, inverted, small, quick, windows10, shooting;
	slow.fps = 30.0;
	slow.age = 0.09;
	fast.fps = 120.0;
	fast.age = 0.02;
	fast.frames = 4;
	inverted.ratio = -1.0;
	small.perCount = 0.00015; // a mouse with many counts
	quick.perCount = 0.002;
	windows10.handedOver = 1;
	shooting.recoil = 0.03;
	const Case cases[] = { { "60 fps, 45 ms old", Game{} }, { "30 fps, 90 ms old", slow }, { "120 fps, 20 ms old, 4x", fast }, { "up and down inverted", inverted },
		{ "many counts", small }, { "few counts", quick }, { "every millisecond", windows10 }, { "with recoil", shooting } };
	for (const Case& c : cases)
		for (uint32_t seed = 1u; seed <= 4u; ++seed)
		{
			const Outcome o = Play(c.game, 24.0, seed);
			if (print && seed == 1u)
				Print(c.name, o);
			CHECK(o.ready && o.readyAfter < 8.0);
			CHECK(std::fabs(o.age - c.game.age) < 0.006);
			CHECK(std::fabs(o.perCount / c.game.perCount - 1.0) < 0.06);
			CHECK(o.after < o.before * 0.25);
			CHECK(o.steps < 0.35);
			CHECK(o.still < 0.0005);
		}

	// Behind OptiScaler's XeFG output the first frames are on their way before the graphics card has the motion between their pictures
	Game first2x, first4x, firstLate;
	first2x.unread = 1;
	first4x = fast;
	first4x.unread = 1;
	firstLate.unread = 1;
	firstLate.ageJitter = 0.004;
	for (const Case& c : { Case{ "2x, the first frame ahead", first2x }, Case{ "4x at 120 fps, the first ahead", first4x }, Case{ "2x, ahead, unevenly old", firstLate } })
		for (uint32_t seed = 1u; seed <= 4u; ++seed)
		{
			const Outcome o = Play(c.game, 24.0, seed);
			if (print && seed == 1u)
				Print(c.name, o);
			CHECK(o.ready && o.readyAfter < 8.0);
			CHECK(std::fabs(o.age - c.game.age) < 0.006);
			CHECK(o.after < o.before * 0.25);
			CHECK(o.steps < 0.5); // a frame that is ahead lacks what its picture's mouse is off
			CHECK(o.still < 0.0005);
		}

	// A game that stutters: a picture that comes late has an older mouse than the others, which says nothing against what is known
	Game stutters, stuttersSlowly;
	stutters.stutter = 0.05;
	stuttersSlowly = slow;
	stuttersSlowly.stutter = 0.08;
	{
		int lost = 0;
		double known = 0.0;
		for (const Case& c : { Case{ "60 fps with stutters", stutters }, Case{ "30 fps with stutters", stuttersSlowly } })
			for (uint32_t seed = 1u; seed <= 8u; ++seed)
			{
				const Outcome o = Play(c.game, 40.0, seed);
				if (print && seed == 1u)
					Print(c.name, o);
				CHECK(o.ready && o.after < o.before * 0.35);
				lost += o.lost;
				known += o.known / 16.0;
			}
		if (print)
			std::printf("with stutters: lost %d times in 16 games, known in %.1f %% of the pictures\n", lost, known * 100.0);
		CHECK(lost <= 2 && known > 0.98);
	}

	// A machine that is behind: a quarter of the pictures come 5 to 35 ms later than their mouse. One at the end of a span is no miss of the calibration
	{
		int lost = 0;
		double weak = 0.0, most = 0.0;
		for (const double fps : { 17.0, 25.0, 40.0 })
			for (uint32_t seed = 1u; seed <= 16u; ++seed)
			{
				Game g;
				g.fps = fps;
				g.held = 0.25;
				const Outcome o = Play(g, 40.0, seed);
				if (print && seed == 1u)
					Print("a quarter 5 to 35 ms late", o);
				lost += o.lost;
				weak += o.weak / 48.0;
				most = (std::max)(most, o.weak);
			}
		if (print)
			std::printf("a quarter late: lost %d times in 48 games, turned by too little in %.1f %% of the pictures, %.1f %% at most\n", lost, weak * 100.0, most * 100.0);
		CHECK(lost <= 2 && weak < 0.01 && most < 0.06);
	}

	// Games whose camera glides after the mouse. By a fixed turn for each count a frame would be turned too far and come back
	{
		double worst = 0.0;
		for (const double glide : { 0.05, 0.1 })
			for (uint32_t seed = 1u; seed <= 8u; ++seed)
			{
				Game g;
				g.glide = glide;
				const Outcome o = Play(g, 40.0, seed);
				if (print && seed == 1u)
					Print("the camera glides", o);
				CHECK(o.ready && std::fabs(o.glide - glide) < 0.03);
				CHECK(std::fabs(o.perCount / g.perCount - 1.0) < 0.15);
				CHECK(o.steps < 0.35);
				worst = (std::max)(worst, o.after / o.before);
			}
		if (print)
			std::printf("gliding cameras: %.0f %% of what was off is left at most\n", worst * 100.0);
		CHECK(worst < 0.4);
	}

	// A gamepad's right stick, in games that make different things of it
	{
		StickGame linear, gentle, glides, gathers, fast, late, other;
		gentle.curve = 2.0;
		glides.glide = 0.08;
		gathers.gathers = 0.8;
		fast.fps = 120.0;
		fast.age = 0.025;
		fast.frames = 4;
		late.held = 0.25;
		other.driven = false;
		const struct { const char* name; StickGame game; double most, soon; } sticks[] = { { "a stick", linear, 0.2, 6.0 }, { "gently at first", gentle, 0.3, 6.0 }, { "the camera glides", glides, 0.35, 15.0 },
			{ "it gathers speed", gathers, 0.3, 6.0 }, { "120 fps, 25 ms old, 4x", fast, 0.2, 6.0 }, { "a quarter 5 to 35 ms late", late, 0.9, 40.0 } };
		for (const auto& s : sticks)
			for (uint32_t seed = 1u; seed <= 6u; ++seed)
			{
				const Outcome o = Play(s.game, 40.0, seed);
				if (print && seed == 1u)
					Print(s.name, o);
				CHECK(o.ready && o.readyAfter < s.soon);
				CHECK(o.after < o.before * s.most);
				CHECK(o.known > 0.9 && o.lost <= 1);
				CHECK(o.still < 0.002);
			}
		for (uint32_t seed = 1u; seed <= 6u; ++seed)
			CHECK(!Play(other, 40.0, seed).ready); // the view goes its own way

		// The one that is used
		InputLook look(kSecond);
		look.mouse.Add(Ticks(1.0), 5.0, 0.0);
		look.Observe(Ticks(1.0), Ticks(1.01), { 0.0, 0.0, true });
		CHECK(!look.ByStick());
		look.stick.Add(Ticks(1.2), 1.0, 0.0);
		look.Observe(Ticks(1.19), Ticks(1.2), { 0.0, 0.0, true });
		CHECK(!look.ByStick()); // the hand has just left the mouse
		look.stick.Add(Ticks(1.4), 1.0, 0.0);
		look.Observe(Ticks(1.39), Ticks(1.4), { 0.0, 0.0, true });
		CHECK(look.ByStick());
		look.mouse.Add(Ticks(1.5), 1.0, 0.0);
		look.Observe(Ticks(1.49), Ticks(1.5), { 0.0, 0.0, true });
		CHECK(look.ByStick());
		look.mouse.Add(Ticks(1.8), 1.0, 0.0);
		look.Observe(Ticks(1.79), Ticks(1.8), { 0.0, 0.0, true });
		CHECK(!look.ByStick());

		// The stick's track: nothing in the middle, all of it at the end, no longer than it is asked
		CHECK(StickTrack::Pushed(0.1, 0.0).x == 0.0 && std::fabs(StickTrack::Pushed(1.0, 0.0).x - 1.0) < 1e-9 && StickTrack::Pushed(-0.5, 0.0).x < 0.0);
		StickTrack track(kSecond);
		track.Add(Ticks(1.0), 1.0, 0.0);
		CHECK(std::fabs(track.At(Ticks(1.02)).x - 20.0) < 1e-6 && std::fabs(track.At(Ticks(2.0)).x - 50.0) < 1e-6);
		track.Add(Ticks(1.02), 0.0, 0.0);
		CHECK(std::fabs(track.At(Ticks(2.0)).x - 20.0) < 1e-6 && track.At(Ticks(0.5)).x == 0.0);
		CHECK(std::fabs(track.At(Ticks(3.0), 4u).x - 20.0) < 1e-3 && track.At(Ticks(1.05), 4u).x < 5.0); // the gliding camera gets there as well, later
	}

	// The game's camera, as OptiScaler hands it on: the axes in the columns
	{
		const auto camera = [](double yaw, double pitch, float out[16]) { // to the right and up
			const double c = std::cos(yaw), s = std::sin(yaw), cp = std::cos(pitch), sp = std::sin(pitch);
			const double right[3] = { c, 0.0, -s }, up[3] = { -s * sp, cp, -c * sp }, ahead[3] = { s * cp, sp, c * cp };
			for (int i = 0; i < 3; ++i)
			{
				out[i * 4] = static_cast<float>(right[i]);
				out[i * 4 + 1] = static_cast<float>(up[i]);
				out[i * 4 + 2] = static_cast<float>(ahead[i]);
				out[i * 4 + 3] = 0.0f;
			}
			out[12] = 500.0f;
			out[13] = out[14] = 7.0f;
			out[15] = 1.0f;
		};
		float a[16], b[16];
		for (const double yaw : { -2.0, 0.0, 0.7, 3.1 })
			for (const double by : { 0.0, 0.004, -0.09 })
			{
				camera(yaw, 0.1, a);
				camera(yaw + by, 0.1 - by * 0.5, b);
				const Turn t = TurnOf(a, b);
				// Where the camera before saw what the one now has in its middle: that place of its picture is what a frame's middle is taken from
				const double ahead[3] = { b[2], b[6], b[10] };
				const auto along = [&](int axis) { return ahead[0] * a[axis] + ahead[1] * a[4 + axis] + ahead[2] * a[8 + axis]; };
				const Place from = Turned({ 0.0, 0.0 }, t, 900.0); // t.over is part of it: a camera that looks up or down goes over as it turns
				CHECK(t.known && std::fabs(from.x - along(0) / along(2) * 900.0) < 0.01 && std::fabs(from.y + along(1) / along(2) * 900.0) < 0.01);
				CHECK(std::fabs(t.right - by) < 0.002 && std::fabs(t.down - by * 0.5) < 0.002);
			}
		const float nothing[16]{};
		CHECK(!TurnOf(nothing, b).known && !TurnOf(a, nothing).known);
		CameraTrust trust;
		for (int i = 0; i < 7; ++i)
			trust.Compare({ 0.0201, 0.0, true }, { 0.02, 0.0, true });
		CHECK(!trust.Trusted());
		for (int i = 0; i < 50; ++i)
			trust.Compare({ 0.0, 0.0, true }, { 0.0001, 0.0, true }); // nobody turns: that says nothing
		CHECK(!trust.Trusted());
		trust.Compare({ -0.0201, 0.004, true }, { -0.02, 0.0041, true });
		CHECK(trust.Trusted());
		trust.Compare({ 0.0, 0.0, true }, { 0.05, 0.0, true }); // a camera that stands while the picture turns
		trust.Compare({ 0.0, 0.0, true }, { 0.05, 0.0, true });
		CHECK(!trust.Trusted());
		for (int i = 0; i < 100; ++i)
			trust.Compare({ -0.02, 0.0, true }, { 0.02, 0.0, true }); // or that has left and right the other way round
		CHECK(!trust.Trusted());
	}

	// Which pictures a frame of XeFG's lies between. The order is the one that was seen from outside, with one made frame and with three
	{
		Pairs p;
		CHECK(!p.Show(From::Opens, 0u, 100).pair); // the first picture has nothing before it
		Pair* one = p.Begin(200, 1u, false, 0u);
		CHECK(one && one->before == 100 && one->at == 200 && !p.Readable(0u));
		Pairs::Frame f = p.Show(From::Opens, 0u, 201);
		CHECK(f.pair == one && f.share == 0.5);
		p.Signalled(1u);
		CHECK(!p.Readable(0u) && p.Readable(1u) == one);
		Pair* two = p.Begin(300, 1u, false, 0u); // the next Present is on before the picture itself was shown
		CHECK(two && two != one && two->before == 200);
		f = p.Show(From::Last, 0u, 301);
		CHECK(f.pair == one && f.share == 1.0);
		p.Signalled(2u);
		CHECK(one->through == 1u && two->through == 0u);
		one->read = true;
		CHECK(!p.Readable(2u));
		f = p.Show(From::Opens, 0u, 302);
		CHECK(f.pair == two && f.share == 0.5);
		p.Signalled(3u);
		CHECK(p.Show(From::Last, 0u, 350).pair == two);

		Pair* three = p.Begin(400, 3u, false, 0u);
		CHECK(three && p.Show(From::Opens, 0u, 401).share == 0.25);
		p.Signalled(4u);
		CHECK(!p.Begin(500, 3u, false, 0u)); // the graphics card isn't even done with the first pair
		CHECK(p.Show(From::Paced, 1u, 402).share == 0.5 && p.Show(From::Paced, 2u, 403).share == 0.75 && p.Show(From::Last, 0u, 404).share == 1.0);
		CHECK(!p.Show(From::Paced, 0u, 405).pair && !p.Show(From::Paced, 3u, 405).pair);
		CHECK(!p.Show(From::Opens, 0u, 501).pair && !p.Show(From::Paced, 1u, 502).pair); // so nothing is known about its frames
		p.Signalled(5u);
		Pair* five = p.Begin(600, 1u, false, 5u);
		CHECK(five && five->before == 500 && !five->read && p.Slot(*five) == p.Slot(*two) && five == two);
		CHECK(p.Readable(4u) == three);

		// A cut, and a picture without frames
		CHECK(p.Show(From::Opens, 0u, 601).pair == five);
		p.Signalled(6u);
		Pair* cut = p.Begin(700, 1u, true, 6u);
		CHECK(cut && cut->before == 0 && p.Show(From::Opens, 0u, 701).pair == cut);
		p.Signalled(7u);
		CHECK(!p.Show(From::Opens, 0u, 800).pair && !p.Show(From::Last, 0u, 801).pair);
		Pair* after = p.Begin(900, 1u, false, 7u);
		CHECK(after && after->before == 800);
		p.Break();
		CHECK((after = p.Begin(1000, 1u, false, 7u)) != nullptr && after->before == 0); // made and never shown: the next one that is takes both along
		CHECK(p.Show(From::Opens, 0u, 1001).pair == after);
		p.Signalled(8u);
		CHECK(p.Begin(1100, 1u, false, 8u) && p.Begin(1200, 1u, false, 8u) && p.Begin(1300, 1u, false, 8u) && !p.Begin(1400, 1u, false, 8u));
		CHECK(!p.Show(From::Opens, 0u, 1401).pair);
		p.Signalled(9u);
		CHECK(!p.Begin(1500, 1u, false, 8u) && p.Begin(1600, 1u, false, 9u));
	}

	// A game that is behind now and then, so that the mouse in its pictures isn't equally old: it knows how the view follows all the same
	for (const double fps : { 60.0, 40.0, 17.0 })
	{
		Game g;
		g.fps = fps;
		g.jitter = 0.2;
		g.late = 0.008;
		int lost = 0;
		double known = 0.0;
		for (uint32_t seed = 1u; seed <= 8u; ++seed)
		{
			const Outcome o = Play(g, 40.0, seed);
			if (print && seed == 1u)
				Print(fps == 60.0 ? "60 fps, 0 to 30 ms late" : fps == 40.0 ? "40 fps, 0 to 30 ms late" : "17 fps, 0 to 30 ms late", o);
			CHECK(o.ready && o.after < o.before * 0.3);
			lost += o.lost;
			known += o.known / 8.0;
		}
		CHECK(lost <= 4 && known > 0.97);
	}

	// A vehicle, a cut scene: the hand is still on the mouse, and the view doesn't follow any more
	for (uint32_t seed = 1u; seed <= 8u; ++seed)
	{
		Game g;
		g.takenAt = 20.0;
		g.late = seed % 2u == 0u ? 0.008 : 0.0;
		const Outcome o = Play(g, 40.0, seed);
		if (print && seed <= 2u)
			std::printf("the view is taken from the mouse: goes on for %.2f s\n", o.wrong);
		CHECK(o.ready && o.wrong < 2.0);
	}

	// Aiming down the sights halves it, every three seconds
	{
		Game g;
		g.scale = [](double t) { return std::fmod(t, 6.0) < 3.0 ? 1.0 : 0.5; };
		for (uint32_t seed = 1u; seed <= 4u; ++seed)
		{
			const Outcome o = Play(g, 40.0, seed);
			if (print && seed == 1u)
				Print("aiming now and then", o);
			CHECK(o.ready && o.after < o.before * 0.6);
		}
	}

	// A gamepad: the mouse lies still, or is moved while the view does something else
	{
		Game g;
		g.driven = false;
		g.drift = 0.4;
		for (uint32_t seed = 1u; seed <= 4u; ++seed)
		{
			const Outcome o = Play(g, 24.0, seed);
			if (print && seed == 1u)
				Print("the view turns by itself", o);
			CHECK(!o.ready && o.turned < 0.0005);
		}
	}

	// The usual time and the long ones, of the last 128
	{
		WaitTimes t;
		for (int i = 0; i < 15; ++i) t.Add(1.0);
		CHECK(t.Usual() < 0.0 && t.Most() < 0.0);
		t.Add(1.0);
		CHECK(t.Usual() == 1.0 && t.Most() == 1.0);
		for (int i = 0; i < 128; ++i) t.Add(i % 8 == 0 ? 5.0 : 0.25);
		CHECK(t.Usual() == 0.25 && t.Most() == 5.0);
		for (int i = 0; i < 128; ++i) t.Add(-0.01); // the two clocks are only so exact
		CHECK(t.Usual() == 0.0 && t.Most() == 0.0);
	}

	// What is drawn stays within what can be
	{
		// As it is up to six tenths of the most, then less and less of it, without a corner anywhere and never as much as that
		const double most = WarpLimits{}.most;
		CHECK(std::fabs(most - 0.1222) < 1e-4);
		const Turn t = Limited({ 0.3, 0.4, true }, WarpLimits{});
		CHECK(std::hypot(t.right, t.down) < most && std::hypot(t.right, t.down) > most - 1e-4 && std::fabs(t.down / t.right - 4.0 / 3.0) < 1e-9);
		double before = 0.0, slope = 1.0;
		for (int i = 1; i <= 300; ++i)
		{
			const double asked = i * 0.001, is = Limited({ asked, 0.0, true }, WarpLimits{}).right, now = (is - before) / 0.001;
			CHECK(is <= most && is >= before && now <= slope + 1e-9 && now > slope - 0.03);
			CHECK(i > 73 || std::fabs(is - asked) < 1e-12);
			before = is;
			slope = now;
		}
		CHECK(Limited({ 0.1, 0.0, true }, WarpLimits{ 0.0, 1.0 }).right == 0.0);
		CHECK(!Limited({ NAN, 0.0, true }, WarpLimits{}).known);
		// The setting: 7 degrees at first, 25 at most, and less where that would be too much of the picture
		CHECK(ClampedTurn(0) == 3 && ClampedTurn(7) == 7 && ClampedTurn(90) == 25);
		const double wide = Focal(1080.0, 1.03), scope = Focal(1080.0, 0.2); // 90 degrees across, and 20
		const Turn right{ 0.5, 0.0, true }, down{ 0.0, -0.5, true }, both{ 0.3, 0.3, true };
		CHECK(std::fabs(MostOf(right, 7, 1920.0, 1080.0, wide) - most) < 1e-12 && std::fabs(MostOf(right, 25, 1920.0, 1080.0, wide) - 0.4363) < 1e-4);
		CHECK(std::fabs(std::tan(MostOf(right, 7, 1920.0, 1080.0, scope)) * scope - 0.16 * 1920.0) < 1e-6 && std::fabs(std::tan(MostOf(right, 25, 1920.0, 1080.0, scope)) * scope - 0.4 * 1920.0) < 1e-6);
		CHECK(std::fabs(std::tan(MostOf(down, 25, 1920.0, 1080.0, scope)) * scope - 0.4 * 1080.0) < 1e-6 && std::fabs(std::tan(MostOf(both, 25, 1920.0, 1080.0, scope)) * scope - 0.4 * 1080.0 * std::sqrt(2.0)) < 1e-6);
		for (int degrees = 4; degrees <= 25; ++degrees)
			for (const Turn& way : { right, down, both, Turn{} })
				CHECK(MostOf(way, degrees, 1920.0, 1080.0, wide) >= MostOf(way, degrees - 1, 1920.0, 1080.0, wide) && MostOf(way, degrees, 1920.0, 1080.0, scope) >= MostOf(way, degrees - 1, 1920.0, 1080.0, scope));
		Fade f;
		double share = 0.0;
		for (int i = 0; i < 40; ++i)
			share = f.Next(true, 8.0);
		CHECK(share == 1.0);
		for (int i = 0; i < 12; ++i)
			share = f.Next(false, 8.0);
		CHECK(share == 0.0);
	}

	// What is near: the limit over the distance, from the depth that the camera's matrix makes of it, for every way that games have the depth
	{
		const auto matrix = [](double one, double other, double along) { // the distances where the depth is 0 and 1
			const double a = std::isinf(other) ? 1.0 : std::isinf(one) ? 0.0 : other / (other - one), b = std::isinf(other) ? -one : std::isinf(one) ? other : -one * a;
			std::array<float, 16u> m{};
			m[0] = 1.0f;
			m[5] = 1.8f;
			m[10] = static_cast<float>(a * along);
			m[11] = static_cast<float>(along);
			m[14] = static_cast<float>(b);
			return m;
		};
		const auto of = [](const std::array<float, 16u>& m) {
			float all[16];
			std::copy(m.begin(), m.end(), all);
			return PlanesOf(all);
		};
		constexpr double kFar = std::numeric_limits<double>::infinity();
		for (const double along : { 1.0, -1.0 })
			for (const auto& [one, other] : { std::pair{ 0.1, 1000.0 }, { 1000.0, 0.1 }, { 0.1, kFar }, { kFar, 0.1 }, { 10.0, kFar }, { 5000000.0, 10.0 } })
			{
				const auto m = matrix(one, other, along);
				const Planes planes = of(m);
				const double begin = (std::min)(one, other);
				CHECK(std::fabs(planes.begin / begin - 1.0) < 1e-3 && planes.end > begin * 1000.0);
				const double limit = begin * 7.5;
				const Nearer n = NearerThan(limit, planes, one > other);
				for (const double away : { 1.0, 2.0, 7.0, 7.5, 8.0, 30.0, 5000.0 })
				{
					const double z = begin * away * along, depth = (z * m[10] + m[14]) / (z * m[11]);
					CHECK(std::fabs(depth * n.scale + n.base - 7.5 / away) < 0.004 * 7.5 / away + 2e-4);
				}
				CHECK(NearerThan(begin * 0.9, planes, one > other).scale == 0.0f && NearerThan(0.0, planes, one > other).scale == 0.0f);
			}
		CHECK(of({}).begin == 0.0); // no camera
		auto broken = matrix(0.1, 1000.0, 1.0);
		broken[14] = NAN;
		CHECK(of(broken).begin == 0.0);
		CHECK(of({ 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.01f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f }).begin == 0.0); // nothing gets smaller with the distance
		CHECK(PlanesOf(0.0, 1000.0).begin == 0.0 && PlanesOf(1000.0, 0.1).begin == 0.1 && PlanesOf(3.4028234663852886e38, 0.1).begin == 0.1 && PlanesOf(0.1, 0.1).begin == 0.0);
		CHECK(NearerThan(1.0, Planes{}, true).scale == 0.0f);
		CHECK(ClampedNear(-5) == 0 && ClampedNear(75) == 75 && ClampedNear(1000000) == kNearLimits.back() && std::is_sorted(kNearLimits.begin(), kNearLimits.end()));
	}

	// What was seen before: directions in a square, and what of them a frame's edges can have
	{
		constexpr double kPi = 3.14159265358979323846;
		const double focal = Focal(1080, 1.03);
		double worst = 0.0;
		for (const double right : { -0.6, 0.02, 0.4 })
			for (const double down : { -0.3, 0.0, 0.2 })
				for (const double over : { 0.0, 0.1 })
					for (const Place p : { Place{ -900.0, 500.0 }, { 0.0, 0.0 }, { 700.0, -300.0 } })
					{
						const Turn t{ right, down, true, over };
						const Place is = Turned(p, t, focal);
						const auto v = Rotation(t).Of({ p.x, p.y, focal }), back = Inverse(Rotation(t)).Of(v);
						worst = (std::max)({ worst, std::fabs(v[0] / v[2] * focal - is.x), std::fabs(v[1] / v[2] * focal - is.y), std::fabs(back[0] - p.x), std::fabs(back[1] - p.y) });
					}
		CHECK(worst < 1e-6);
		worst = 0.0;
		for (double x = 0.003; x < 1.0; x += 0.031)
			for (double y = 0.007; y < 1.0; y += 0.029)
			{
				const Place is = SeenBefore::Square(SeenBefore::Direction({ x, y }));
				worst = (std::max)({ worst, std::fabs(is.x - x), std::fabs(is.y - y) });
			}
		CHECK(worst < 1e-9);

		// A view that goes to the right by 2 degrees a picture and comes back. 60 pictures a second
		SeenBefore seen;
		const double step = 2.0 * kPi / 180.0, width = 1920.0, height = 1080.0;
		const auto of = [&](uint64_t pair, double lead) { return seen.Of(pair, Turn{ lead, 0.0, true }, width, height, focal, {}); };
		CHECK(of(0u, 0.0).to == 0);
		uint64_t pair = 0u;
		const auto next = [&](double right, bool follows = true, bool known = true) {
			++pair;
			seen.Next(pair, follows, Turn{ right, 0.0, known }, static_cast<int64_t>(pair), 60);
			CHECK(seen.Wants(pair) && !seen.Wants(pair - 1u));
			seen.Took();
			CHECK(!seen.Wants(pair) && !seen.Empties());
		};
		CHECK(seen.Empties());
		for (int i = 0; i < 20; ++i)
			next(step);
		// All that it has is to the left: 38 degrees
		const auto last = of(pair, 0.0);
		CHECK(last.to != 0 && last.to - last.from == 19 && last.beyond.right == 0.0 && last.beyond.top == 0.0 && last.beyond.bottom == 0.0);
		CHECK(last.beyond.left > width); // the first picture's edge is 81 degrees away
		// A frame whose view is ahead of the newest picture lacks what is on its right, and has more on its left
		CHECK(of(pair, 0.1).beyond.right == 0.0 && of(pair, -0.1).beyond.left > 300.0 && of(pair, -0.1).beyond.right > 80.0);
		for (int i = 0; i < 5; ++i)
			next(-step);
		const auto back = of(pair, 0.0);
		const double wanted = Turned({ width * 0.5, 0.0 }, step * 5.0, 0.0, focal).x - width * 0.5;
		CHECK(std::fabs(back.beyond.right - wanted) < 60.0 && back.beyond.right > 200.0 && back.beyond.left > 500.0);
		// Its directions are those of the first picture's square, whichever way it went there
		const auto ahead = back.view.Of({ 0.0, 0.0, 1.0 });
		CHECK(std::fabs(std::atan2(ahead[0], ahead[2]) - step * 14.0) < 1e-9);
		// The tiles have everything that the picture falls into, and not much more
		const auto tiles = seen.Tiles(width, height, focal);
		bool all = true;
		for (double x = -959.0; x < 960.0; x += 14.0)
			for (double y = -539.0; y < 540.0; y += 14.0)
			{
				const Place p = SeenBefore::Square(seen.View().Of({ x, y, focal }));
				all = all && (tiles[static_cast<size_t>(p.y * SeenBefore::kTiles)] >> static_cast<uint32_t>(p.x * SeenBefore::kTiles) & 1u) != 0u;
			}
		int many = 0;
		for (const uint32_t row : tiles)
			many += std::popcount(row);
		CHECK(all && many < 80); // of 256
		// After a second it's forgotten, and so it is at a cut, or when nobody knows how the view turned
		for (int i = 0; i < 61; ++i)
			next(0.0);
		CHECK(of(pair, 0.0).beyond.left == 0.0 && of(pair, 0.0).beyond.right == 0.0 && of(pair, 0.0).to - of(pair, 0.0).from == 60);
		for (int kind = 0; kind < 2; ++kind)
		{
			next(step), next(step);
			CHECK(of(pair, 0.0).beyond.left > 60.0);
			next(step, kind != 0, kind != 1);
			CHECK(of(pair, 0.0).beyond.left == 0.0 && of(pair, 0.0).from == of(pair, 0.0).to && of(pair - 1u, 0.0).to == 0 && of(pair + 1u, 0.0).to == 0);
		}
		// A view that looked up is higher than what is to a level one's side
		for (int i = 0; i < 20; ++i)
			next(step);
		++pair;
		seen.Next(pair, true, Turn{ 0.0, 0.5, true }, static_cast<int64_t>(pair), 60);
		seen.Took();
		CHECK(of(pair, 0.0).beyond.left == 0.0);
		// The stamps go round, the square is emptied then, and none is ever 0
		bool good = true;
		int emptied = 0;
		for (int i = 0; i < 9000; ++i)
		{
			++pair;
			seen.Next(pair, true, Turn{ 0.0, 0.0, true }, static_cast<int64_t>(pair), 60);
			emptied += seen.Empties();
			good = good && seen.Stamp() != 0 && std::abs(seen.Stamp()) <= SeenBefore::kStamps && static_cast<float>(seen.Stamp()) == std::round(static_cast<float>(seen.Stamp()));
			seen.Took();
			const auto h = of(pair, 0.0);
			good = good && h.to == seen.Stamp() && h.from <= h.to && h.to - h.from <= 61;
		}
		CHECK(good && emptied == 2);
	}

	// Where a weapon ends, by a walk through a hall with pillars that is known: what stands still while the view turns, and how near everything is
	{
		CHECK(std::fabs(NearAt(1.0, { 0.1, 1000.0 }, true) - 1.0) < 1e-12 && std::fabs(NearAt(0.0, { 0.1, 1000.0 }, true) - 1e-4) < 1e-12 && std::fabs(NearAt(0.0, { 0.1, 1000.0 }, false) - 1.0) < 1e-12);
		CHECK(NearAt(0.5, Planes{}, true) == -1.0 && NearAt(std::nan(""), { 0.1, 1000.0 }, true) == -1.0);
		for (const unsigned seed : { 7u, 3u })
		{
			const auto walk = [seed](auto&& change) {
				Hall hall(seed);
				Weapon weapon;
				Hall::Limits l;
				for (int n = 0; n < 1300; ++n)
				{
					hall.rests = false;
					change(hall, n);
					hall.Step(weapon);
					l.Add(n, weapon.Limit() * hall.planes.begin);
				}
				return l;
			};
			const auto within = [](const Hall::Limits& l, double least, double most) { return l.since >= 0 && l.since < 260 && l.gone < 0 && l.least > least && l.most < most; };
			const auto rifle = walk([](Hall&, int) {}), pistol = walk([](Hall& h, int) { h.tip = 0.55; h.wide = 0.6; }), swaying = walk([](Hall& h, int) { h.lag = 0.3; });
			CHECK(within(rifle, 0.9, 1.25) && within(pistol, 0.55, 0.95) && within(swaying, 0.9, 1.25));
			// The game says of it what it says of the scene: the pictures tell
			CHECK(within(walk([](Hall& h, int) { h.own = false; }), 0.9, 1.25));
			// Counted from the other end, or in centimeters
			CHECK(within(walk([](Hall& h, int) { h.reversed = false; }), 0.9, 1.25));
			const auto centimeters = walk([](Hall& h, int) { h.unit = 100.0; });
			CHECK(within(centimeters, 90.0, 125.0));
			// There is none, or it's the hero from behind, with the ground nearer than that
			CHECK(walk([](Hall& h, int) { h.wide = 0.0; }).since < 0 && walk([](Hall& h, int) { h.hero = true; }).since < 0);
			// Walls that are nearer than it can't be told from it: not at first, and later on it stays as it was
			CHECK(walk([](Hall& h, int) { h.half = 1.0, h.room = 0.6; }).since < 0);
			CHECK(within(walk([](Hall& h, int n) { h.half = n >= 600 && n < 900 ? 0.9 : 8.0, h.room = 0.5; }), 0.8, 1.25));
			CHECK(within(walk([](Hall& h, int n) { h.rests = n > 300; }), 0.9, 1.25));
			// Another weapon, and none any more
			const auto other = walk([](Hall& h, int n) { h.tip = n < 600 ? 0.5 : 0.95, h.wide = n < 600 ? 0.6 : 1.0; }), away = walk([](Hall& h, int n) { h.wide = n < 500 ? 1.0 : 0.0; });
			CHECK(within(other, 0.5, 1.35) && other.last > 0.98);
			CHECK(away.since >= 0 && away.since < 500 && away.gone > 500 && away.last == 0.0);
		}
	}

	// A camera that goes around the hero: from how the places move and how near they are it's found out what it goes around, also while the hero walks and
	// with an interface over some of it. One that turns where it is goes around nothing. And the turn is right for both, whatever is near
	{
		const double focal = Focal(1080.0, 1.03);
		std::mt19937 random(11);
		std::normal_distribution<double> noise(0.0, 0.2);
		struct Walked
		{
			int since = -1;
			Way about;
			double off = 0.0, without = 0.0; // of the turn, in parts of it, with and without it
		};
		const auto walk = [&](double distance, double speed, double unit) {
			Orbit orbit;
			Lens lens;
			Walked is;
			orbit_scene::V3 hero{ 0.0, 0.0, 0.0 };
			double yaw = 0.0, pitch = 0.12;
			for (int n = 0; n < 90; ++n)
			{
				const orbit_scene::V3 from = hero;
				const double by = 0.021 * std::sin(n * 0.19) + 0.008 * std::sin(n * 0.06), down = 0.004 * std::sin(n * 0.13);
				const orbit_scene::Camera before = orbit_scene::Behind(hero, yaw, pitch, distance);
				yaw += by;
				pitch += down;
				hero = hero + orbit_scene::V3{ std::sin(yaw) * speed / 60.0, 0.0, std::cos(yaw) * speed / 60.0 };
				const orbit_scene::Camera now = orbit_scene::Behind(hero, yaw, pitch, distance);
				std::array<MotionSample, 576u> samples{};
				std::array<float, 576u> nearness{};
				for (int i = 0; i < 576; ++i)
				{
					const double x = ((i % 32) * 2 + 1) * 30.0 - 960.0, y = ((i / 32) * 2 + 1) * 30.0 - 540.0;
					const orbit_scene::Seen seen = orbit_scene::Look(now, x / focal, y / focal, hero, distance > 0.0);
					orbit_scene::V3 place = now.at + (now.ahead + now.right * (x / focal) + now.down * (y / focal)) * seen.far_;
					if (seen.hero)
						place = place - hero + from;
					const orbit_scene::V3 was = orbit_scene::Of(before, place);
					const bool interface_ = i / 32 >= 15 && i % 32 < 7;
					samples[i] = { static_cast<float>(x), static_cast<float>(y), interface_ ? 0.0f : static_cast<float>(was.x * focal - x + noise(random)), interface_ ? 0.0f : static_cast<float>(was.y * focal - y + noise(random)) };
					nearness[i] = seen.far_ < 1e8 ? static_cast<float>(1.0 / (seen.far_ * unit)) : 0.0f;
				}
				const Turn plain = lens.Observe(samples, 576u, 1080.0, 1.03), turn = orbit.Observe(samples, nearness, plain, focal, 1.0);
				if (orbit.Known() && is.since < 0)
					is.since = n;
				// By the far away: a place endlessly far ahead
				const orbit_scene::V3 far_ = orbit_scene::Of(before, before.at + now.ahead * 1e7);
				const Place middle = Turned({ 0.0, 0.0 }, turn, focal), rough = Turned({ 0.0, 0.0 }, plain, focal);
				if (const double moves = std::hypot(far_.x, far_.y) * focal; n >= 30 && moves > 6.0)
				{
					is.off = (std::max)(is.off, std::hypot(middle.x - far_.x * focal, middle.y - far_.y * focal) / moves);
					is.without = (std::max)(is.without, std::hypot(rough.x - far_.x * focal, rough.y - far_.y * focal) / moves);
				}
			}
			is.about = orbit.About();
			return is;
		};
		for (const double unit : { 1.0, 100.0 }) // meters and centimeters
			for (const double speed : { 0.0, 4.0 })
			{
				const Walked behind = walk(3.5, speed, unit), first = walk(0.0, speed, unit);
				CHECK(behind.since >= 0 && behind.since < 30);
				CHECK(std::fabs(behind.about.z / unit - 3.5) < 0.2 && std::fabs(behind.about.x / unit) < 0.2 && std::fabs(behind.about.y / unit) < 0.5);
				CHECK(behind.off < 0.05);
				CHECK(first.since < 0 && !first.about.Any() && first.off < 0.05);
				if (argc > 1)
					std::printf("around the hero, %.0f a meter, walks %.0f: since %d, %.2f %.2f %.2f ahead, turn off %.1f %% (without %.1f %%); first person: turn off %.1f %% (without %.1f %%)\n", unit, speed, behind.since,
						behind.about.x / unit, behind.about.y / unit, behind.about.z / unit, behind.off * 100.0, behind.without * 100.0, first.off * 100.0, first.without * 100.0);
			}
		// A depth that nothing is known of changes nothing
		std::array<MotionSample, 576u> samples{};
		std::array<float, 576u> nothing{};
		nothing.fill(-1.0f);
		Orbit orbit;
		const Turn given{ 0.01, 0.002, true };
		const Turn same = orbit.Observe(samples, nothing, given, focal, 1.0);
		CHECK(same.right == given.right && same.down == given.down && !orbit.Known());

		// Where a frame between two pictures has a place, and where the newer one has it: right for every distance
		const orbit_scene::Camera older = orbit_scene::Behind({}, 0.0, 0.0, 3.5), newer = orbit_scene::Behind({}, 0.04, 0.0, 3.5), frame = orbit_scene::Behind({}, 0.02, 0.0, 3.5), shown = orbit_scene::Behind({}, 0.05, 0.0, 3.5);
		const Way about{ 0.0, 0.0, 3.5 };
		const auto turnOf = [&](const orbit_scene::Camera& from, const orbit_scene::Camera& to) {
			const orbit_scene::V3 at = orbit_scene::Of(to, to.at + from.ahead * 1e7);
			return Turn{ std::atan(at.x), 0.0, true };
		};
		const Turn turn = turnOf(shown, frame), seen = turnOf(newer, older);
		const OrbitConstants c = OrbitOf(ConstantsOf(1920u, 1080u, focal, turn, seen, 0.5, 1, 1), turn, seen, 0.5, about);
		for (const double far_ : { 2.0, 3.5, 7.0, 50.0 })
			for (const double x : { -700.0, 0.0, 700.0 })
			{
				const orbit_scene::V3 place = shown.at + (shown.ahead + shown.right * (x / focal) + shown.down * (200.0 / focal)) * far_;
				const orbit_scene::V3 inFrame = orbit_scene::Of(frame, place), inNewer = orbit_scene::Of(newer, place), inOlder = orbit_scene::Of(older, place);
				const Place a = Turned({ x, 200.0 }, turn, focal, { c.way[0], c.way[1], c.way[2] }, 1.0 / far_);
				CHECK(std::hypot(a.x - inFrame.x * focal, a.y - inFrame.y * focal) < 0.1);
				const double v[3] = { x, 200.0, focal };
				double to[3]{};
				for (int i = 0; i < 3; ++i)
					to[i] = c.look[i][0] * v[0] + c.look[i][1] * v[1] + c.look[i][2] * v[2] + c.look[i][3] * focal / far_;
				CHECK(std::hypot(to[0] / to[2] - inNewer.x, to[1] / to[2] - inNewer.y) * focal < 0.1);
				const Place b = Turned({ inFrame.x * focal, inFrame.y * focal }, Back(ToOlder(seen, 0.5), 1.0), focal, { c.wayOlder[0], c.wayOlder[1], c.wayOlder[2] }, 1.0 / inFrame.z);
				CHECK(std::hypot(b.x - inOlder.x * focal, b.y - inOlder.y * focal) < 0.1);
			}
	}

	// Whether the next picture's camera is there when a frame is shown: the game shows a picture every 16 ms and hands the next one's depth over 6 ms later,
	// and each has a frame at 4 and one at 12 ms
	{
		NextCamera camera;
		for (uint32_t n = 0u; n < 200u; ++n)
		{
			const int64_t shown = Ticks(n * 0.016) + 1;
			camera.Shows(shown, shown + Ticks(0.004), static_cast<double>(kSecond) / 1000.0);
			camera.Told(n, shown + Ticks(0.006));
			camera.Told(n, shown + Ticks(0.008)); // and its motion
			camera.Shows(shown, shown + Ticks(0.012), static_cast<double>(kSecond) / 1000.0);
		}
		CHECK(camera.Frames() == 400u && camera.Share() == 0.5);
		CHECK(std::fabs(camera.Lead().Usual() - 6.0) < 0.01 && std::fabs(camera.Lead().Most() - 6.0) < 0.01);
	}

	std::printf("warp_test: %d checks, %d failed\n", gChecks, gFailed);
	return gFailed == 0 ? 0 : 1;
}
