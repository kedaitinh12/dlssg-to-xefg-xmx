#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The made-up game of the tests here. It is known at every moment, so what a generated frame should have been is known, too

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

// ---- The scene: everything moves by a whole number of pixels a frame, a disc its own way, under an interface that stands still --------------

struct Scene
{
	int W = 640, H = 360;
	double pan[2] = { 12.0, 4.0 }, disc[2] = { -16.0, 4.0 };
	double slide[2] = { 0.0, 0.0 }; // how far the two panels go with each frame of the game's, for twelve of them, and then back again
	bool told = false; // the motion vectors and the depth know of the panels
	bool untold = false; // the motion vectors have the scene's where the disc is
	bool silent = false; // and say that the scene stands still, which goes by all the same
	double rim = 0.0;    // so many pixels inside of the disc's edge they have the scene's
	bool names = false, colors = false, alpha = false, shadow = false, scope = false, icons = false;
	bool tinted = false, sight = false, border = false; // with a mark of another color than in the picture without the interface; a see-through ring instead; with a soft dark rim
	double turn[2] = {}; // radians in a frame around the camera's axes to the right and down
	float light = 1.0f;  // on the whole scene
	int look = 0;        // which scene it is, for a cut from one to another
	double lens = 0.0;   // the picture is seen through a lens, but for the interface: more and more of it towards the corners
	double grain = 0.0;  // a film grain over the scene in the shown picture, of so many steps of 255 at most: another one in each picture, under the interface
	static constexpr double kFov = 1.0; // from the top to the bottom

	using Axes = std::array<std::array<double, 3>, 3>; // to the right, down and ahead
	bool Turns() const { return turn[0] != 0.0 || turn[1] != 0.0; }
	// The camera's axes after so many frames, by its first ones
	Axes Camera(double t) const
	{
		const double x = turn[0] * t, y = turn[1] * t, angle = std::sqrt(x * x + y * y);
		if (angle == 0.0) return { { { 1.0, 0.0, 0.0 }, { 0.0, 1.0, 0.0 }, { 0.0, 0.0, 1.0 } } };
		const double a = x / angle, b = y / angle, s = std::sin(angle), c = std::cos(angle), r = 1.0 - c;
		return { { { c + a * a * r, a * b * r, b * s }, { a * b * r, c + b * b * r, -a * s }, { -b * s, a * s, c } } };
	}
	double Focal() const { return H * 0.5 / std::tan(kFov * 0.5); }
	// Where what is seen at a place is so many frames later
	void Later(double x, double y, double frames, double* to) const
	{
		const Axes m = Camera(frames);
		const double f = Focal(), p[3] = { (x - W * 0.5) / f, (y - H * 0.5) / f, 1.0 };
		double q[3];
		for (int i = 0; i < 3; ++i) q[i] = m[i][0] * p[0] + m[i][1] * p[1] + m[i][2] * p[2];
		to[0] = q[0] / q[2] * f + W * 0.5;
		to[1] = q[1] / q[2] * f + H * 0.5;
	}
	// The background's motion from the frame before, in pixels
	void Motion(double x, double y, double* by) const
	{
		if (!Turns()) { by[0] = pan[0]; by[1] = pan[1]; return; }
		Later(x, y, -1.0, by);
		by[0] = x - by[0];
		by[1] = y - by[1];
	}

	// How far from a place in the picture what is seen there is without the lens
	void Lens(double x, double y, double* by) const
	{
		const double dx = x - W * 0.5, dy = y - H * 0.5, more = -lens * (dx * dx + dy * dy) / (H * H * 0.25);
		by[0] = more * dx;
		by[1] = more * dy;
	}
	void Seen(double x, double y, double t, float* rgb) const
	{
		double by[2];
		Lens(x, y, by);
		Color(x + by[0], y + by[1], t, rgb);
	}

	double Radius() const { return H / 6.0; }
	bool InDisc(double x, double y, double t, double within = 0.0) const
	{
		const double cx = W * 0.82 + disc[0] * t, cy = H * 0.42 + disc[1] * t, r = Radius() - within;
		return (x - cx) * (x - cx) + (y - cy) * (y - cy) < r * r;
	}
	// The scene that the disc has just let go of or is about to hide, and a little more
	bool BesideDisc(double x, double y, double t) const
	{
		const double cx = W * 0.82 + disc[0] * t, cy = H * 0.42 + disc[1] * t, r = std::hypot(x - cx, y - cy);
		return r >= Radius() && r < Radius() + 16.0 + std::hypot(pan[0] - disc[0], pan[1] - disc[1]);
	}
	// How far from the middle of the shadow, 1 at its edge
	double Shadow(double x, double y) const { return std::hypot((x - W * 0.36) / (W * 0.17), (y - H * 0.68) / (H * 0.14)); }
	void Color(double x, double y, double t, float* rgb) const
	{
		const bool own = InDisc(x, y, t);
		double u = x - (own ? disc[0] : pan[0]) * t, v = y - (own ? disc[1] : pan[1]) * t;
		if (Turns() && !own) // painted around the camera, far away
		{
			const Axes m = Camera(t);
			const double f = Focal(), p[3] = { (x - W * 0.5) / f, (y - H * 0.5) / f, 1.0 };
			double d[3];
			for (int i = 0; i < 3; ++i) d[i] = m[0][i] * p[0] + m[1][i] * p[1] + m[2][i] * p[2];
			u = f * std::atan2(d[0], d[2]);
			v = f * std::atan2(d[1], std::sqrt(d[0] * d[0] + d[2] * d[2]));
		}
		if (look != 0) // with nothing in common: painted in another direction and larger
		{
			const double c = std::cos(0.9 * look), s = std::sin(0.9 * look), by = 1.0 - 0.17 * look, x0 = u;
			u = by * (c * u - s * v) + 71.0 * look;
			v = by * (s * x0 + c * v) - 43.0 * look;
		}
		const double base = own ? 0.5 : 0.42;
		rgb[0] = static_cast<float>(base + 0.17 * std::sin(u * 0.31 + 0.9 * std::sin(v * 0.11)) + 0.14 * std::sin(u * 0.047 + v * 0.13));
		rgb[1] = static_cast<float>(base + 0.16 * std::sin(u * 0.23 + v * 0.17) + 0.14 * std::cos(u * 0.061 - v * 0.09) + (own ? 0.12 : 0.0));
		rgb[2] = static_cast<float>(base + 0.16 * std::cos(u * 0.19 - v * 0.27) + 0.14 * std::sin(u * 0.071 + v * 0.053) - (own ? 0.12 : 0.0));
		if (shadow && !own && Shadow(x, y) < 1.0)
			for (int i = 0; i < 3; ++i) rgb[i] *= 0.4f;
		for (int i = 0; i < 3; ++i) rgb[i] *= light;
	}
	// Letters of 6 x 10 pixels, twelve in each name, all over the scene
	bool Name(double x, double y, double t) const
	{
		const auto within = [](double v, double all) { return v - all * std::floor(v / all); };
		const double u = std::floor(x - pan[0] * t), v = std::floor(y - pan[1] * t);
		const int nx = static_cast<int>(within(u, 352.0)), ny = static_cast<int>(within(v, 176.0));
		if (!names || nx >= 96 || ny >= 10 || nx % 8 >= 6) return false;
		const uint32_t letter = static_cast<uint32_t>(nx / 8 + 1) * 2654435761u + static_cast<uint32_t>(std::floor(u / 352.0) * 31.0 + std::floor(v / 176.0) * 17.0) * 40503u;
		return ((letter >> 9u) >> (nx % 8 / 2 + ny / 2 * 3)) & 1u;
	}
	// -1 to 1, for a pixel of the picture at t
	static float Dot(int x, int y, double t)
	{
		uint32_t h = static_cast<uint32_t>(x) * 374761393u + static_cast<uint32_t>(y) * 668265263u + static_cast<uint32_t>(std::lround(t * 64.0)) * 2246822519u;
		h = (h ^ (h >> 13)) * 1274126177u;
		h = (h ^ (h >> 16)) * 2654435761u;
		return static_cast<float>(h >> 12) / 524287.5f - 1.0f;
	}
	static double Away(double t) { const double in = t - 24.0 * std::floor(t / 24.0); return in < 12.0 ? in : 24.0 - in; }
	// The lines of a scope, which a game draws in its picture without the interface as well: a ring, and two lines through it. Or icons there, which are wide
	bool Scope(double x, double y) const
	{
		const double dx = x - W * 0.5, dy = y - H * 0.5, r = std::hypot(dx, dy), all = H * 0.4;
		if (icons)
			return std::hypot(x - W * 0.35, y - H * 0.38) < 16.0 || (std::abs(x - W * 0.6) < 15.0 && std::abs(y - H * 0.3) < 15.0) || (std::abs(x - W * 0.55) < 35.0 && std::abs(y - H * 0.62) < 4.5);
		if (sight) return std::abs(r - all * 0.5) < 5.0;
		if (Chevron(x, y)) return true;
		return scope && r < all + 1.5 && (r >= all - 1.5 || std::abs(dx) < 1.0 || std::abs(dy) < 1.0);
	}
	bool Chevron(double x, double y) const
	{
		const double down = y - H * 0.6;
		return tinted && down >= 0.0 && down < 18.0 && std::abs(std::abs(x - W * 0.5) - down) < 3.0;
	}
	// Their color over the scene. shown: in the frame, and not in the picture without the interface
	void Marks(double x, double y, float* rgb, bool shown) const
	{
		if (border)
		{
			const double all = H * 0.4, r = std::hypot(x - W * 0.5, y - H * 0.5), in = std::clamp(1.2 - std::abs(r / all - 1.15) / 0.15, 0.0, 1.0);
			for (int i = 0; i < 3; ++i) rgb[i] *= static_cast<float>(1.0 - in * in * (3.0 - 2.0 * in));
		}
		if (!Scope(x, y)) return;
		static constexpr float kThrough[3] = { 0.1f, 0.5f, 0.2f }, kRed[2][3] = { { 0.35f, 0.05f, 0.04f }, { 0.75f, 0.12f, 0.06f } };
		for (int i = 0; i < 3; ++i) rgb[i] = sight ? rgb[i] + (kThrough[i] - rgb[i]) * 0.78f : Chevron(x, y) ? kRed[shown][i] : 0.03f;
	}
	// From where a pixel is to where it would be if the panel stood still. way: -1 for the translucent one, which goes the other way
	void Slid(int& x, int& y, double t, double way = 1.0) const
	{
		const double away = Away(t);
		x -= static_cast<int>(std::lround(way * slide[0] * away));
		y -= static_cast<int>(std::lround(way * slide[1] * away));
	}
	// A panel with lines 1, a translucent one 2, a cross 3, a name of the scene's 4, nothing 0
	int Part(int x, int y, double t) const
	{
		const int still[2] = { x, y };
		Slid(x, y, t);
		if (x >= 24 && x < 24 + W / 5 && y >= 24 && y < 64) return 1;
		x = still[0];
		y = still[1];
		Slid(x, y, t, -1.0);
		if (x >= W - 24 - W / 5 && x < W - 24 && y >= H - 72 && y < H - 24) return 2;
		x = still[0];
		y = still[1];
		if ((x == W / 2 && std::abs(y - H / 2) < 12) || (y == H / 2 && std::abs(x - W / 2) < 12)) return 3;
		return Name(x, y, t) ? 4 : 0;
	}
	// How much of the interface there is, and its colour
	float Interface(int x, int y, double t, float* rgb) const
	{
		switch (Part(x, y, t))
		{
		case 1:
			Slid(x, y, t);
			rgb[0] = rgb[1] = rgb[2] = y / 3 % 2 && x / 5 % 3 ? 0.95f : 0.05f; return 1.0f;
		case 2: rgb[0] = 0.1f; rgb[1] = 0.15f; rgb[2] = 0.2f; return 0.6f;
		case 3: rgb[0] = rgb[1] = rgb[2] = 1.0f; return 0.9f;
		case 4: rgb[0] = 0.98f; rgb[1] = 0.95f; rgb[2] = 0.8f; return 1.0f;
		default: return 0.0f;
		}
	}
	// What is done to the whole frame at the end: more contrast and saturation, and warmer
	void Shown(float* rgb) const
	{
		if (!colors) return;
		const float grey = 0.3f * rgb[0] + 0.6f * rgb[1] + 0.1f * rgb[2], tint[3] = { 1.0f, 0.96f, 0.88f };
		for (int i = 0; i < 3; ++i) rgb[i] = std::pow(std::clamp(grey + 1.25f * (rgb[i] - grey), 0.0f, 1.0f), 0.8f) * tint[i];
	}
};

inline uint32_t Pack(const float* rgb, bool eight, float alpha = 1.0f)
{
	uint32_t v = static_cast<uint32_t>(std::lround(alpha * (eight ? 255.0f : 3.0f))) << (eight ? 24 : 30);
	const float most = eight ? 255.0f : 1023.0f;
	for (int i = 0; i < 3; ++i)
		v |= static_cast<uint32_t>(std::lround(std::clamp(rgb[i], 0.0f, 1.0f) * most)) << (i * (eight ? 8 : 10));
	return v;
}
// In levels of 1023, whatever the format is
inline double Level(uint32_t v, int i, bool eight) { return eight ? ((v >> (i * 8)) & 255u) * (1023.0 / 255.0) : double((v >> (i * 10)) & 1023u); }

inline std::vector<uint32_t> Picture(const Scene& s, double t, bool eight, bool withInterface, bool shown = true)
{
	std::vector<uint32_t> out(size_t(s.W) * s.H);
	for (int y = 0; y < s.H; ++y)
		for (int x = 0; x < s.W; ++x)
		{
			float c[3], ui[3];
			s.Seen(x + 0.5, y + 0.5, t, c);
			s.Marks(x + 0.5, y + 0.5, c, withInterface);
			if (s.grain > 0.0 && withInterface)
				for (float& v : c) v += Scene::Dot(x, y, t) * static_cast<float>(s.grain / 255.0);
			const float a = withInterface ? s.Interface(x, y, t, ui) : 0.0f;
			if (a > 0.0f)
				for (int i = 0; i < 3; ++i) c[i] += (ui[i] - c[i]) * a;
			if (shown) s.Shown(c);
			out[size_t(y) * s.W + x] = Pack(c, eight, s.alpha && withInterface ? a : 1.0f);
		}
	return out;
}
