#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// A street with a hero in it, seen from behind the hero, for Frame Warp's tests (warp_test.cpp, warp_checks.h): what each place of a picture looks like and how
// far away it is, for a camera that goes around the hero or one that turns where it is. Nothing of the mod's is used here, so it says what is right.

#include <algorithm>
#include <array>
#include <cmath>

namespace orbit_scene
{
struct V3
{
	double x, y, z; // to the right, down, ahead
};
inline V3 operator+(V3 a, V3 b) { return { a.x + b.x, a.y + b.y, a.z + b.z }; }
inline V3 operator-(V3 a, V3 b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }
inline V3 operator*(V3 a, double s) { return { a.x * s, a.y * s, a.z * s }; }
inline double Dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

struct Camera
{
	V3 at, right, down, ahead;
};
// distance: to the point 1.5 above the hero's feet that it goes around. 0: it is there itself. It looks down by `pitch`
inline Camera Behind(V3 hero, double yaw, double pitch, double distance)
{
	const double cy = std::cos(yaw), sy = std::sin(yaw), cp = std::cos(pitch), sp = std::sin(pitch);
	Camera c{ {}, { cy, 0.0, -sy }, { -sy * sp, cp, -cy * sp }, { sy * cp, sp, cy * cp } };
	c.at = hero + V3{ 0.0, -1.5, 0.0 } - c.ahead * distance;
	return c;
}

struct Seen
{
	double far_ = 1e9; // along where the camera looks
	double light = 0.8;
	bool hero = false;
};
// Down the street: walls 8 to each side, one 40 ahead and one behind, pillars, and the hero. x, y: of the picture, from its middle, in parts of how far its plane is
inline Seen Look(const Camera& c, double x, double y, V3 hero, bool shown)
{
	const V3 d = c.ahead + c.right * x + c.down * y;
	Seen is;
	const auto stripes = [](double u, double v) { return 0.45 + 0.17 * std::sin(u * 4.1) + 0.13 * std::sin(v * 5.3 + 1.0) + 0.1 * std::sin((u + v) * 1.7); };
	const auto take = [&](double t, double u, double v, double lit, bool hero_) {
		if (t > 0.05 && t < is.far_)
			is = { t, lit * stripes(u, v), hero_ };
	};
	if (d.y > 1e-6)
	{
		const double t = -c.at.y / d.y;
		take(t, c.at.x + d.x * t, c.at.z + d.z * t, 0.7, false);
	}
	const auto wall = [&](double t, double u, double lit) {
		const double high = c.at.y + d.y * t;
		if (high > -9.0 && high <= 0.0)
			take(t, u, high, lit, false);
	};
	if (std::fabs(d.x) > 1e-6)
		wall(((d.x > 0.0 ? 8.0 : -8.0) - c.at.x) / d.x, c.at.z + d.z * ((d.x > 0.0 ? 8.0 : -8.0) - c.at.x) / d.x, 1.0);
	if (std::fabs(d.z) > 1e-6)
		wall(((d.z > 0.0 ? 40.0 : -40.0) - c.at.z) / d.z, c.at.x + d.x * ((d.z > 0.0 ? 40.0 : -40.0) - c.at.z) / d.z, 0.9);
	const auto pillar = [&](double px, double pz, double radius, double high, double lit, bool hero_) {
		const double a = d.x * d.x + d.z * d.z, ox = c.at.x - px, oz = c.at.z - pz, b = ox * d.x + oz * d.z, all = b * b - a * (ox * ox + oz * oz - radius * radius);
		if (all <= 0.0)
			return;
		const double t = (-b - std::sqrt(all)) / a, up = c.at.y + d.y * t;
		if (up > -high && up <= 0.0)
			take(t, std::atan2(c.at.x + d.x * t - px, c.at.z + d.z * t - pz) * radius * 2.0, up, lit, hero_);
	};
	for (int i = 0; i < 12; ++i)
		pillar(i % 2 ? 4.5 : -4.5, i * 5.0 - 25.0, 0.3, 4.0, 1.15, false);
	if (shown)
		pillar(hero.x, hero.z, 0.3, 1.8, 0.6, true);
	return is;
}
// Where the camera has a place, in the same parts, and how far away
inline V3 Of(const Camera& c, V3 place)
{
	const V3 to = place - c.at;
	const double z = Dot(to, c.ahead);
	return { Dot(to, c.right) / z, Dot(to, c.down) / z, z };
}
} // namespace orbit_scene
