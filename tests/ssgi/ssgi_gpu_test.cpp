// SPDX-License-Identifier: GPL-3.0-or-later
//
// src/ssgi on WARP, against a room whose light is known: this program follows rays through it for what every place on a surface gets from the others.
// Light that comes from what isn't on the screen can't be found there, so the truth has it only as far as the camera sees where it comes from.
//
//   ssgi_gpu_test.exe [debug]     debug: with Direct3D's debug layer, whose errors count
#include "../../src/ssgi/Ssgi.h"
#include "gpu.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace
{
constexpr uint32_t W = 480u, H = 270u;
constexpr float kFov = 1.0471976f, kNear = 0.1f;
constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

struct V3
{
	float x = 0.0f, y = 0.0f, z = 0.0f;
};
V3 operator+(V3 a, V3 b) { return { a.x + b.x, a.y + b.y, a.z + b.z }; }
V3 operator-(V3 a, V3 b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }
V3 operator*(V3 a, float s) { return { a.x * s, a.y * s, a.z * s }; }
float Dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V3 Cross(V3 a, V3 b) { return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x }; }
V3 Unit(V3 a) { return a * (1.0f / std::sqrt(Dot(a, a))); }

// ---- The room. y is down. The eye is at (eyeX, 0, 0) and looks along z
struct Hit
{
	float t = 1e30f;
	V3 at, n, light; // light: what the surface sends out, the same to all sides
};
void Rectangle(Hit& h, V3 o, V3 d, int axis, float where, float a0, float a1, float b0, float b1, V3 n, V3 light)
{
	const float od = axis == 0 ? o.x : axis == 1 ? o.y : o.z, dd = axis == 0 ? d.x : axis == 1 ? d.y : d.z;
	if (std::fabs(dd) < 1e-9f)
		return;
	const float t = (where - od) / dd;
	if (t < 1e-4f || t >= h.t)
		return;
	const V3 p = o + d * t;
	const float a = axis == 0 ? p.y : p.x, b = axis == 2 ? p.y : p.z;
	if (a >= a0 && a <= a1 && b >= b0 && b <= b1)
		h = { t, p, Dot(n, d) > 0.0f ? n * -1.0f : n, light };
}
bool gBack = true; // the wall behind is there. Else there is the sky
constexpr V3 kSky{ 0.3f, 0.5f, 0.9f };
Hit Trace(V3 o, V3 d)
{
	Hit h;
	const float wave = 1.0f; // the colours are flat, so that the error is the method's and not of a texture's
	Rectangle(h, o, d, 1, 1.0f, -3.0f, 3.0f, 0.0f, 7.0f, { 0, -1, 0 }, V3{ 0.25f, 0.25f, 0.25f } * wave); // the floor
	if (gBack)
		Rectangle(h, o, d, 2, 7.0f, -3.0f, 3.0f, -2.0f, 1.0f, { 0, 0, -1 }, { 0.9f, 0.9f, 0.8f });           // the wall behind
	Rectangle(h, o, d, 0, -3.0f, -2.0f, 1.0f, 0.0f, 7.0f, { 1, 0, 0 }, { 1.2f, 0.1f, 0.1f });            // left, red
	Rectangle(h, o, d, 0, 3.0f, -2.0f, 1.0f, 0.0f, 7.0f, { -1, 0, 0 }, { 0.1f, 0.6f, 0.1f });            // right, green
	// A box on the floor
	const float x0 = 0.4f, x1 = 1.6f, y0 = -0.1f, z0 = 4.0f, z1 = 5.2f;
	const V3 box{ 0.2f, 0.2f, 0.7f };
	Rectangle(h, o, d, 2, z0, x0, x1, y0, 1.0f, { 0, 0, -1 }, box);
	Rectangle(h, o, d, 2, z1, x0, x1, y0, 1.0f, { 0, 0, 1 }, box);
	Rectangle(h, o, d, 0, x0, y0, 1.0f, z0, z1, { -1, 0, 0 }, box);
	Rectangle(h, o, d, 0, x1, y0, 1.0f, z0, z1, { 1, 0, 0 }, box);
	Rectangle(h, o, d, 1, y0, x0, x1, z0, z1, { 0, -1, 0 }, box);
	// And a ball
	const V3 middle{ -1.1f, 0.4f, 4.3f };
	const float r = 0.6f;
	const V3 to = o - middle;
	const float a = Dot(d, d), b = Dot(to, d), c = Dot(to, to) - r * r, in = b * b - a * c; // d can have any length
	if (in > 0.0f)
	{
		const float t = (-b - std::sqrt(in)) / a;
		if (t > 1e-4f && t < h.t)
		{
			const V3 p = o + d * t;
			h = { t, p, Unit(p - middle), { 0.8f, 0.5f, 0.1f } };
		}
	}
	return h;
}

struct Camera
{
	float x = 0.0f;
	V3 Eye() const { return { x, 0.0f, 0.0f }; }
	static float Up() { return std::tan(kFov * 0.5f); }
	static float Across() { return Up() * W / H; }
	V3 Way(float px, float py) const { return { (px / W * 2 - 1) * Across(), (py / H * 2 - 1) * Up(), 1.0f }; } // z is 1
	bool Project(V3 p, float& px, float& py) const
	{
		const V3 v = p - Eye();
		if (v.z <= 0.01f)
			return false;
		px = (v.x / v.z / Across() + 1) * 0.5f * W;
		py = (v.y / v.z / Up() + 1) * 0.5f * H;
		return px >= 0 && py >= 0 && px < W && py < H;
	}
};

struct Frame
{
	std::vector<float> color, depth, z; // rgba; as a game has it, 1 is near; the distance
	std::vector<V3> place, facing;
};
Frame Draw(const Camera& c)
{
	Frame f;
	f.color.resize(size_t{ W } * H * 4);
	f.depth.resize(size_t{ W } * H);
	f.z.resize(f.depth.size());
	f.place.resize(f.depth.size());
	f.facing.resize(f.depth.size());
	for (uint32_t y = 0; y < H; ++y)
		for (uint32_t x = 0; x < W; ++x)
		{
			const size_t i = size_t{ y } * W + x;
			const V3 way = c.Way(x + 0.5f, y + 0.5f);
			const Hit h = Trace(c.Eye(), way); // way.z is 1, so t is the distance along z
			const bool there = h.t < 1e29f;
			f.z[i] = there ? h.t : 0.0f;
			f.depth[i] = there ? kNear / h.t : 0.0f;
			const V3 light = there ? h.light : kSky; // which isn't to give light, a game has that already
			const float rgba[4] = { light.x, light.y, light.z, 1.0f };
			std::copy(rgba, rgba + 4, &f.color[i * 4]);
			f.place[i] = h.at;
			f.facing[i] = h.n;
		}
	return f;
}

// ---- Relief: bricks with joints and grain, on the floor and the walls. A game has it in a picture of normals, and the depth doesn't have it
float Any(int i, int j)
{
	uint32_t h = static_cast<uint32_t>(i) * 374761393u + static_cast<uint32_t>(j) * 668265263u;
	h = (h ^ (h >> 13)) * 1274126177u;
	return static_cast<float>((h ^ (h >> 16)) & 0xFFFFu) / 65535.0f;
}
float Grain(float u, float v)
{
	const int i = static_cast<int>(std::floor(u)), j = static_cast<int>(std::floor(v));
	float a = u - i, b = v - j;
	a = a * a * (3 - 2 * a);
	b = b * b * (3 - 2 * b);
	return (Any(i, j) * (1 - a) + Any(i + 1, j) * a) * (1 - b) + (Any(i, j + 1) * (1 - a) + Any(i + 1, j + 1) * a) * b;
}
constexpr float kBrick = 0.02f, kGrain = 0.006f;
float Height(float u, float v)
{
	const float y = v / 0.25f, row = std::floor(y), x = u / 0.5f + (static_cast<int>(row) & 1) * 0.5f, a = x - std::floor(x), b = y - row;
	const float g = (std::min)((std::min)((std::min)(a, 1 - a) * 0.5f, (std::min)(b, 1 - b) * 0.25f) / 0.03f, 1.0f);
	return kBrick * g * g * (3 - 2 * g) + kGrain * Grain(u * 14, v * 14);
}
struct Bumps
{
	std::vector<V3> facing;
	std::vector<float> high; // less than 0: a place without relief
};
Bumps Relief(const Frame& f)
{
	Bumps r{ f.facing, std::vector<float>(f.z.size(), -1.0f) };
	for (size_t i = 0; i < f.z.size(); ++i)
	{
		const V3 p = f.place[i], n = f.facing[i];
		V3 t, b;
		float u = 0, v = 0;
		if (f.z[i] <= 0.0f)
			continue;
		if (std::fabs(n.y) > 0.9f && p.y > 0.99f)
			t = { 1, 0, 0 }, b = { 0, 0, 1 }, u = p.x, v = p.z;
		else if (std::fabs(n.x) > 0.9f && std::fabs(p.x) > 2.9f)
			t = { 0, 0, 1 }, b = { 0, 1, 0 }, u = p.z, v = p.y;
		else if (std::fabs(n.z) > 0.9f && p.z > 6.9f)
			t = { 1, 0, 0 }, b = { 0, 1, 0 }, u = p.x, v = p.y;
		else
			continue;
		const float e = 0.002f;
		r.high[i] = Height(u, v);
		r.facing[i] = Unit(n - t * ((Height(u + e, v) - Height(u - e, v)) / (2 * e)) - b * ((Height(u, v + e) - Height(u, v - e)) / (2 * e)));
	}
	return r;
}
// What an Unreal game has of that: the normals in its world, which is this camera's x right, y down and z forward turned, and turned over. And how
// rough it is
struct Game
{
	std::vector<uint32_t> normals, material; // R10G10B10A2, and B8G8R8A8: blue the roughness, green how much it mirrors, red the metal
};
V3 ToWorld(V3 n)
{
	const V3 unreal{ n.z, n.x, -n.y }; // forward, right, up
	const float a = 0.65f, b = -0.35f; // and looked at from anywhere
	const V3 p{ unreal.x * std::cos(b) - unreal.z * std::sin(b), unreal.y, unreal.x * std::sin(b) + unreal.z * std::cos(b) };
	return { p.x * std::cos(a) - p.y * std::sin(a), p.x * std::sin(a) + p.y * std::cos(a), p.z };
}
Game Gives(const Frame& f, const std::vector<V3>& facing, float (*rough)(V3 place, V3 n))
{
	Game g{ std::vector<uint32_t>(f.z.size()), std::vector<uint32_t>(f.z.size()) };
	for (size_t i = 0; i < f.z.size(); ++i)
	{
		if (f.z[i] <= 0.0f)
			continue; // 0 where nothing was drawn
		const V3 n = ToWorld(facing[i]);
		const auto bits = [](float v) { return static_cast<uint32_t>((std::clamp(v, -1.0f, 1.0f) * 0.5f + 0.5f) * 1023.0f + 0.5f); };
		g.normals[i] = bits(n.x) | bits(n.y) << 10 | bits(n.z) << 20;
		g.material[i] = static_cast<uint32_t>(rough(f.place[i], f.facing[i]) * 255.0f + 0.5f) | 128u << 8 | 1u << 24;
	}
	return g;
}
float AllRough(V3, V3) { return 0.8f; }

struct Truth
{
	V3 light;
	float open = 1.0f;
	bool known = false;
};
constexpr uint32_t kEvery = 5u;
// What of the half sphere above a place gives light, and how much of it is free. Only things that are on the screen count. relief: other normals to
// find it around, of the same surfaces, which hide what is below them
std::vector<Truth> Find(const Camera& c, const Frame& f, uint32_t rays, const std::vector<V3>* relief = nullptr)
{
	std::vector<Truth> all(size_t{ W } * H);
	std::vector<std::thread> pool;
	const uint32_t threads = (std::max)(1u, std::thread::hardware_concurrency());
	for (uint32_t t = 0; t < threads; ++t)
		pool.emplace_back([&, t] {
			std::mt19937 random(1234u + t);
			std::uniform_real_distribution<float> any(0.0f, 1.0f);
			for (uint32_t y = 2 + t * kEvery; y < H; y += kEvery * threads)
				for (uint32_t x = 2; x < W; x += kEvery)
				{
					const size_t i = size_t{ y } * W + x;
					if (f.z[i] <= 0.0f)
						continue;
					const V3 level = f.facing[i], n = relief ? (*relief)[i] : level, a = Unit(std::fabs(n.x) > 0.5f ? Cross(n, { 0, 1, 0 }) : Cross(n, { 1, 0, 0 })), b = Cross(n, a);
					V3 sum;
					uint32_t open = 0;
					for (uint32_t r = 0; r < rays; ++r)
					{
						const float u = any(random), v = any(random) * 6.2831853f, s = std::sqrt(u);
						const V3 way = a * (s * std::cos(v)) + b * (s * std::sin(v)) + n * std::sqrt(1 - u);
						if (relief && Dot(way, level) <= 0.0f)
							continue;
						const Hit h = Trace(f.place[i] + level * 1e-3f, way);
						float px, py;
						const bool seen = h.t < 1e29f && c.Project(h.at, px, py) && std::fabs(f.z[size_t(py) * W + size_t(px)] - (h.at.z - c.Eye().z)) < 0.03f * h.at.z;
						if (seen)
							sum = sum + h.light;
						else
							++open;
					}
					all[i] = { sum * (1.0f / rays), static_cast<float>(open) / rays, true };
				}
		});
	for (auto& t : pool)
		t.join();
	return all;
}

float HalfTo(uint16_t h)
{
	const int e = (h >> 10) & 31, m = h & 1023;
	const float v = e ? std::ldexp(static_cast<float>(m + 1024), e - 25) : std::ldexp(static_cast<float>(m), -24);
	return (h & 0x8000) ? -v : v;
}

// A texture that this program writes, in the state the game has it in
struct Texture
{
	ComPtr<ID3D12Resource> on, up;
	UINT w = 0, h = 0, pixel = 0, pitch = 0;
	DXGI_FORMAT format{};
	void Start(Gpu& g, DXGI_FORMAT f, UINT bytes, UINT tw = W, UINT th = H)
	{
		w = tw;
		h = th;
		pixel = bytes;
		format = f;
		pitch = (w * pixel + 255u) & ~255u;
		on = g.Make(D3D12_HEAP_TYPE_DEFAULT, f, w, h, kRead);
		up = g.Make(D3D12_HEAP_TYPE_UPLOAD, DXGI_FORMAT_UNKNOWN, pitch * h, 1, D3D12_RESOURCE_STATE_GENERIC_READ);
	}
	void Write(Gpu& g, const void* data)
	{
		uint8_t* to = nullptr;
		OK(up->Map(0, nullptr, reinterpret_cast<void**>(&to)));
		for (UINT y = 0; y < h; ++y)
			std::memcpy(to + size_t{ y } * pitch, static_cast<const uint8_t*>(data) + size_t{ y } * w * pixel, size_t{ w } * pixel);
		up->Unmap(0, nullptr);
		D3D12_TEXTURE_COPY_LOCATION a{}, b{};
		a.pResource = on.Get();
		b.pResource = up.Get();
		b.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
		b.PlacedFootprint.Footprint = { format, w, h, 1, pitch };
		g.Move(on.Get(), kRead, D3D12_RESOURCE_STATE_COPY_DEST);
		g.list->CopyTextureRegion(&a, 0, 0, 0, &b, nullptr);
		g.Move(on.Get(), D3D12_RESOURCE_STATE_COPY_DEST, kRead);
	}
};

struct Error
{
	double shade = 0, shadeBias = 0, light = 0, lightBias = 0, lightIs = 0;
};
// A stage with a picture of its shade or of its light, over some frames
struct Run
{
	Gpu& g;
	Texture color, depth, motion, normals, material;
	bool own = false; // normals and material are there
	ComPtr<ID3D12Resource> down;
	UINT pitch = (W * 8u + 255u) & ~255u;
	std::unique_ptr<xemfg_ssgi::Ssgi> stage[2]; // the shade, the light
	double ms = 0.0;
	std::vector<float> seen[2]; // rgba
	xemfg_ssgi::Ssgi::Agreement agreed;
	explicit Run(Gpu& gpu) : g(gpu)
	{
		color.Start(g, DXGI_FORMAT_R32G32B32A32_FLOAT, 16);
		depth.Start(g, DXGI_FORMAT_R32_FLOAT, 4);
		motion.Start(g, DXGI_FORMAT_R32G32_FLOAT, 8);
		down = g.Make(D3D12_HEAP_TYPE_READBACK, DXGI_FORMAT_UNKNOWN, ((W * 16u + 255u) & ~255u) * H, 1, D3D12_RESOURCE_STATE_COPY_DEST);
	}
	void Has(const Game& game)
	{
		if (!own)
		{
			normals.Start(g, DXGI_FORMAT_R10G10B10A2_UNORM, 4);
			material.Start(g, DXGI_FORMAT_B8G8R8A8_UNORM, 4);
		}
		own = true;
		normals.Write(g, game.normals.data());
		material.Write(g, game.material.data());
	}
	xemfg_ssgi::Inputs Inputs() const
	{
		xemfg_ssgi::Inputs in;
		if (own)
		{
			in.normals = normals.on.Get();
			in.material = material.on.Get();
			in.normalsState = in.materialState = kRead;
		}
		in.list = g.list.Get();
		in.color = color.on.Get();
		in.depth = depth.on.Get();
		in.motion = motion.on.Get();
		in.colorState = in.depthState = in.motionState = kRead;
		in.width = in.motionWidth = W;
		in.height = in.motionHeight = H;
		in.inverted = true;
		in.verticalFov = kFov;
		return in;
	}
	// Runs the list, and what is in it then
	std::vector<float> Read(ID3D12Resource* lit)
	{
		const UINT wide = (W * 16u + 255u) & ~255u;
		D3D12_TEXTURE_COPY_LOCATION a{}, b{};
		a.pResource = down.Get();
		a.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
		a.PlacedFootprint.Footprint = { DXGI_FORMAT_R32G32B32A32_FLOAT, W, H, 1, wide };
		b.pResource = lit;
		g.Move(lit, kRead, D3D12_RESOURCE_STATE_COPY_SOURCE);
		g.list->CopyTextureRegion(&a, 0, 0, 0, &b, nullptr);
		g.Move(lit, D3D12_RESOURCE_STATE_COPY_SOURCE, kRead);
		ms = g.Run();
		const uint8_t* data = nullptr;
		OK(down->Map(0, nullptr, reinterpret_cast<void**>(const_cast<uint8_t**>(&data))));
		std::vector<float> pixels(size_t{ W } * H * 4);
		for (UINT y = 0; y < H; ++y)
			std::memcpy(&pixels[size_t{ y } * W * 4], data + size_t{ y } * wide, W * 16u);
		down->Unmap(0, nullptr);
		return pixels;
	}
	void Frame(const ::Frame& f, const std::vector<float>& moved, const xemfg_ssgi::Settings& asked, bool restart, bool read)
	{
		color.Write(g, f.color.data());
		depth.Write(g, f.depth.data());
		motion.Write(g, moved.data());
		for (int i = 0; i < 2; ++i)
		{
			xemfg_ssgi::Inputs in = Inputs();
			in.restart = restart;
			std::string why;
			if (!stage[i] && !(stage[i] = xemfg_ssgi::Ssgi::Make(g.device.Get(), in, why)))
			{
				std::printf("not made: %s\n", why.c_str());
				std::fflush(stdout);
				std::_Exit(2);
			}
			xemfg_ssgi::Settings s = asked;
			s.show = i + 1u;
			ID3D12Resource* const lit = stage[i]->Record(in, s);
			if (!lit)
			{
				std::printf("not recorded\n");
				std::fflush(stdout);
				std::_Exit(2);
			}
			if (read)
			{
				seen[i] = Read(lit);
			}
			else
				ms = g.Run();
			agreed = stage[i]->Agreed();
		}
	}
	Error Against(const std::vector<Truth>& truth) const
	{
		Error e;
		double n = 0;
		for (size_t i = 0; i < truth.size(); ++i)
		{
			if (!truth[i].known)
				continue;
			const double a = seen[0][i * 4] - truth[i].open;
			e.shade += std::fabs(a);
			e.shadeBias += a;
			const float want[3] = { truth[i].light.x, truth[i].light.y, truth[i].light.z };
			for (int k = 0; k < 3; ++k)
			{
				const double b = seen[1][i * 4 + k] - want[k];
				e.light += std::fabs(b) / 3;
				e.lightBias += b / 3;
				e.lightIs += want[k] / 3;
			}
			++n;
		}
		for (double* v : { &e.shade, &e.shadeBias, &e.light, &e.lightBias, &e.lightIs })
			*v /= n;
		return e;
	}
};
// How the surfaces face, as the stage has it
std::vector<V3> Facing(Run& r, const Frame& f, float relief, bool own)
{
	r.color.Write(r.g, f.color.data());
	r.depth.Write(r.g, f.depth.data());
	r.motion.Write(r.g, std::vector<float>(size_t{ W } * H * 2).data());
	xemfg_ssgi::Settings s;
	s.show = 4u;
	s.relief = relief;
	s.own = own;
	std::string why;
	xemfg_ssgi::Inputs in = r.Inputs();
	in.restart = true;
	const auto stage = xemfg_ssgi::Ssgi::Make(r.g.device.Get(), in, why);
	ID3D12Resource* const lit = stage ? stage->Record(in, s) : nullptr;
	if (!lit)
	{
		std::printf("no relief: %s\n", why.c_str());
		std::fflush(stdout);
		std::_Exit(2);
	}
	const std::vector<float> is = r.Read(lit);
	std::vector<V3> all(f.z.size());
	for (size_t i = 0; i < all.size(); ++i)
		if (f.z[i] > 0.0f)
			all[i] = Unit(V3{ is[i * 4], is[i * 4 + 1], is[i * 4 + 2] } * 2.0f - V3{ 1, 1, 1 });
	return all;
}
double Apart(V3 a, V3 b) { return std::acos(std::clamp(Dot(a, b), -1.0f, 1.0f)) * 57.29578; }
double Middle(std::vector<double> all)
{
	if (all.empty())
		return 0.0;
	std::nth_element(all.begin(), all.begin() + static_cast<ptrdiff_t>(all.size() / 2), all.end());
	return all[all.size() / 2];
}

// What relief does to the light, against what the rays say that it does: how much of it goes the same way, how strong it is, how far off the light is
// without it and with it
struct Lit
{
	double same = 0, strong = 0, without = 0, with = 0, change = 0;
};
Lit Light(Run& r, const Frame& f, const Bumps& b, const std::vector<Truth>& level, const std::vector<Truth>& truth, float relief, bool own, const char* name)
{
	std::vector<float> is[2];
	for (int k = 0; k < 2; ++k)
	{
		xemfg_ssgi::Settings s;
		s.radius = 1.0f;
		s.relief = k ? relief : 0.0f;
		s.own = k && own;
		r.stage[0].reset();
		r.stage[1].reset();
		const std::vector<float> none(size_t{ W } * H * 2);
		for (int i = 0; i < 32; ++i)
			r.Frame(f, none, s, i == 0, i == 31);
		is[k] = r.seen[1];
	}
	Lit l;
	double ab = 0, aa = 0, bb = 0;
	size_t n = 0;
	const auto luma = [](float x, float y, float z) { return 0.2126 * x + 0.7152 * y + 0.0722 * z; };
	for (size_t i = 0; i < truth.size(); ++i)
	{
		if (!truth[i].known || b.high[i] < 0.0f)
			continue;
		const V3 want = truth[i].light, flat = level[i].light;
		const double t = luma(want.x, want.y, want.z) / (std::max)(luma(flat.x, flat.y, flat.z), 1e-4) - 1.0;
		const double m = luma(is[1][i * 4], is[1][i * 4 + 1], is[1][i * 4 + 2]) / (std::max)(luma(is[0][i * 4], is[0][i * 4 + 1], is[0][i * 4 + 2]), 1e-4) - 1.0;
		ab += t * m;
		aa += t * t;
		bb += m * m;
		for (int k = 0; k < 2; ++k)
			(k ? l.with : l.without) += (std::fabs(is[k][i * 4] - want.x) + std::fabs(is[k][i * 4 + 1] - want.y) + std::fabs(is[k][i * 4 + 2] - want.z)) / 3.0;
		++n;
	}
	l.same = ab / std::sqrt((std::max)(aa * bb, 1e-12));
	l.strong = ab / aa;
	l.change = std::sqrt(bb / static_cast<double>(n));
	l.without /= static_cast<double>(n);
	l.with /= static_cast<double>(n);
	std::printf("SCORE relief, %-32s goes with the rays' %.3f, strength %.3f, changes the light by %.3f (the rays' %.3f), light off by %.4f without it, %.4f with it, %.0f ms\n", name, l.same,
		l.strong, l.change, std::sqrt(aa / static_cast<double>(n)), l.without, l.with, r.ms);
	return l;
}

// What the floor mirrors, against the way that a ray takes from it
struct Mirrors
{
	double found = 0, color = 0, strength = 0, wrong = 0, sky = 0; // shares of what is to be seen there, and how far off it is. wrong: of the floor
	size_t elsewhere = 0, places = 0, skies = 0;
};
Mirrors Mirror(Gpu& g, const Camera& c, uint32_t quality, int frames)
{
	const Frame f = Draw(c);
	Run r(g);
	r.color.Write(g, f.color.data());
	r.depth.Write(g, f.depth.data());
	r.motion.Write(g, std::vector<float>(size_t{ W } * H * 2).data());
	xemfg_ssgi::Settings s;
	s.light = s.shade = s.blur = 0.0f;
	s.mirrors = 1.0f;
	s.quality = quality;
	s.show = 3u;
	std::string why;
	const auto stage = xemfg_ssgi::Ssgi::Make(g.device.Get(), r.Inputs(), why);
	ID3D12Resource* lit = nullptr;
	for (int i = 0; i < frames && stage; ++i)
	{
		if (i != 0)
			g.Run();
		lit = stage->Record(r.Inputs(), s);
	}
	if (!lit)
	{
		std::printf("nothing is mirrored: %s\n", why.c_str());
		std::fflush(stdout);
		std::_Exit(2);
	}
	const std::vector<float> seen = r.Read(lit);
	Mirrors m;
	size_t floor = 0, wrong = 0, found = 0, inside = 0, sky = 0;
	for (uint32_t y = 0; y < H; ++y)
		for (uint32_t x = 0; x < W; ++x)
		{
			const size_t i = size_t{ y } * W + x;
			const float* const is = &seen[i * 4];
			const V3 n = f.facing[i];
			if (f.z[i] <= 0.0f || n.y > -0.99f || f.place[i].y < 0.99f)
			{
				m.elsewhere += (f.z[i] <= 0.0f || n.y > -0.6f) && is[3] > 0.0f; // the walls, and not the ball's top nor the box's
				continue;
			}
			++floor;
			const V3 eye = Unit(f.place[i] - c.Eye()), way = eye - n * (2.0f * Dot(eye, n));
			const Hit h = Trace(f.place[i] + n * 1e-3f, way);
			float px = 0, py = 0;
			const auto far_ = [&] { return c.Project(c.Eye() + way * 1e5f, px, py) && f.z[size_t(py) * W + size_t(px)] <= 0.0f; };
			const bool there = h.t < 1e29f, visible = there ? c.Project(h.at, px, py) && std::fabs(f.z[size_t(py) * W + size_t(px)] - h.at.z) < 0.01f * h.at.z &&
				Dot(f.facing[size_t(py) * W + size_t(px)], h.n) > 0.9f : far_();
			if (!visible)
			{
				wrong += is[3] > 0.0f;
				continue;
			}
			const V3 want = there ? h.light : kSky;
			const double off = (std::fabs(is[0] - want.x) + std::fabs(is[1] - want.y) + std::fabs(is[2] - want.z)) / 3.0;
			++m.places;
			m.skies += !there;
			if (is[3] <= 0.0f)
				continue;
			++found;
			sky += !there && off < 0.02;
			m.color += off;
			if (px > 0.07f * W && px < 0.93f * W && py > 0.07f * H && py < 0.93f * H)
			{
				const double slanted = 1.0 + Dot(eye, n);
				m.strength += std::fabs(is[3] - (0.02 + 0.98 * std::pow(slanted, 5.0)));
				++inside;
			}
		}
	m.found = static_cast<double>(found) / static_cast<double>(m.places);
	m.wrong = static_cast<double>(wrong) / static_cast<double>(floor);
	m.color /= static_cast<double>(found);
	m.strength /= static_cast<double>(inside);
	m.sky = m.skies ? static_cast<double>(sky) / static_cast<double>(m.skies) : 0.0;
	std::printf("SCORE mirrors, quality %u%-12s found %.3f, color off by %.4f, strength by %.4f, not to be seen %.4f, sky %.3f of %zu, not on the floor %zu, %.0f ms\n", quality,
		gBack ? "" : ", open", m.found, m.color, m.strength, m.wrong, m.sky, m.skies, m.elsewhere, r.ms);
	return m;
}

std::string Say(const Error& e)
{
	char t[200];
	std::snprintf(t, sizeof(t), "free sky off by %.3f (%+.3f), light by %.4f (%+.4f) of %.4f", e.shade, e.shadeBias, e.light, e.lightBias, e.lightIs);
	return t;
}
std::vector<float> Moved(const Camera& now, const Camera& before, const Frame& f) // pixels, from this picture to the one before
{
	std::vector<float> m(size_t{ W } * H * 2);
	for (uint32_t y = 0; y < H; ++y)
		for (uint32_t x = 0; x < W; ++x)
		{
			const size_t i = size_t{ y } * W + x;
			if (f.z[i] > 0.0f)
				m[i * 2] = (now.x - before.x) / f.z[i] / Camera::Across() * 0.5f * W;
		}
	return m;
}
} // namespace

int main(int argc, char** argv)
{
	const bool debug = argc > 1 && std::strcmp(argv[1], "debug") == 0;
	Gpu g;
	g.Start(debug);
	const Camera still;
	const Frame picture = Draw(still);
	const std::vector<Truth> truth = Find(still, picture, debug ? 32u : 1024u);
	const std::vector<float> none(size_t{ W } * H * 2);

	const auto stand = [&](const xemfg_ssgi::Settings& s, int frames, const char* name) {
		Run r(g);
		double first = 0;
		for (int i = 0; i < frames; ++i)
		{
			r.Frame(picture, none, s, i == 0, i == 0 || i + 1 == frames);
			if (i == 0)
				first = r.Against(truth).light;
		}
		const Error e = r.Against(truth);
		std::printf("SCORE %-34s %s, %.4f in the first frame, %.0f ms\n", name, Say(e).c_str(), first, r.ms);
		return e;
	};
	xemfg_ssgi::Settings s;
	if (debug)
	{
		// GPU-based validation sometimes takes the very first pass of a new stage for one that writes a texture in the state it was made in, though the
		// list has turned it right before (in two of five runs of the same calls). What is really wrong is so every time
		size_t errors = 0;
		for (int i = 0; i < 3 && (i == 0 || errors != 0); ++i)
		{
			if (g.says)
				g.says->ClearStoredMessages();
			s.quality = 1u;
			stand(s, 4, "with the debug layer");
			s.quality = 0u;
			stand(s, 4, "with it, low");
			Mirror(g, still, 1u, 2);
			{
				Run r(g);
				r.Has(Gives(picture, picture.facing, AllRough));
				xemfg_ssgi::Settings t;
				t.relief = 1.0f;
				t.mirrors = 1.0f;
				for (int k = 0; k < 6; ++k)
				{
					t.own = k >= 2;
					t.quality = k < 4 ? 1u : 0u;
					r.Frame(picture, none, t, k == 0, k == 5);
				}
				Facing(r, picture, 1.0f, true);
			}
			errors = g.Errors(true);
		}
		if (g.says)
			Check("Direct3D is used as it has to be", errors == 0u, std::to_string(errors) + " errors");
		else
			std::printf("%-64s not run  there is no debug layer here\n", "Direct3D is used as it has to be");
		std::printf("== %d failed\n", gFailed);
		return gFailed;
	}
	s.radius = 1.0f;
	const Error all = stand(s, 32, "looks everywhere");
	Error low;
	for (uint32_t q = 0; q < 3; ++q)
	{
		s.quality = q;
		const char* names[] = { "looks everywhere, low", "looks everywhere, middle", "looks everywhere, high" };
		const Error e = stand(s, 32, names[q]);
		if (q == 0u)
			low = e;
	}
	for (const float t : { 0.01f, 0.02f, 0.1f, 0.2f, 0.5f })
	{
		xemfg_ssgi::Settings w = s;
		w.quality = 1u;
		w.thickness = t;
		char name[40];
		std::snprintf(name, sizeof(name), "everywhere, thickness %.2f", t);
		stand(w, 32, name);
	}
	const Error usual = stand({}, 32, "as it comes");

	// The camera goes sideways, a pixel or more with every picture
	Run r(g);
	Camera before, now;
	Error moving;
	std::vector<Truth> there;
	for (int i = 0; i < 32; ++i)
	{
		now.x = static_cast<float>(i) * 0.02f;
		const Frame f = Draw(now);
		xemfg_ssgi::Settings w;
		w.radius = 1.0f;
		r.Frame(f, Moved(now, before, f), w, i == 0, i == 31);
		if (i == 31)
			there = Find(now, f, 1024u);
		before = now;
	}
	moving = r.Against(there);
	std::printf("SCORE %-34s %s\n", "the camera moves", Say(moving).c_str());
	const auto near_ = [](double is, double most) { char t[60]; std::snprintf(t, sizeof(t), "%.4f, at most %.4f", is, most); return std::string(t); };
	Check("the shade is what the rays say", all.shade < 0.08, near_(all.shade, 0.08));
	Check("the light is what the rays say", all.light < 0.25 * all.lightIs, near_(all.light, 0.25 * all.lightIs));
	Check("one pixel of four that looks is enough for the low quality", low.light < 0.32 * low.lightIs && low.shade < 0.1, near_(low.light, 0.32 * low.lightIs));
	Check("it stays so while the camera moves", moving.light < 1.3 * all.light && moving.shade < 1.3 * all.shade, near_(moving.light, 1.3 * all.light));
	Check("a shorter look has less of it, not more", usual.lightBias <= all.lightBias + 0.002, near_(usual.lightBias, all.lightBias + 0.002));

	const Mirrors usually = Mirror(g, still, 1u, 1), less = Mirror(g, still, 0u, 1), more = Mirror(g, still, 2u, 1);
	gBack = false;
	const Mirrors open = Mirror(g, still, 1u, 1);
	gBack = true;
	const auto share = [](double is, double limit, const char* how) { char t[60]; std::snprintf(t, sizeof(t), "%.4f, %s %.4f", is, how, limit); return std::string(t); };
	Check("the floor mirrors what a ray from it meets on the screen", usually.found > 0.92 && more.found >= usually.found - 0.005 && less.found > 0.92, share(usually.found, 0.92, "at least"));
	Check("with its color", usually.color < 0.01, share(usually.color, 0.01, "at most"));
	Check("as much as water does", usually.strength < 0.01, share(usually.strength, 0.01, "at most"));
	Check("and not what can't be seen", usually.wrong < 0.02 && open.wrong < 0.02, share((std::max)(usually.wrong, open.wrong), 0.02, "at most"));
	Check("the walls mirror nothing", usually.elsewhere == 0u && open.elsewhere == 0u, std::to_string(usually.elsewhere + open.elsewhere) + " pixels");
	Check("the sky is mirrored where nothing is in the way", open.skies > 1000u && open.sky > 0.9, share(open.sky, 0.9, "at least"));

	// Relief that the depth doesn't have
	{
		const Bumps bumps = Relief(picture);
		const std::vector<Truth> tilted = Find(still, picture, 1024u, &bumps.facing);
		const auto degrees = [&](const std::vector<V3>& is, const std::vector<V3>& want) {
			std::vector<double> all;
			for (size_t i = 0; i < is.size(); ++i)
				if (bumps.high[i] >= 0.0f)
					all.push_back(Apart(is[i], want[i]));
			return Middle(std::move(all));
		};
		const auto say = [](double is, const char* how, double limit) { char t[80]; std::snprintf(t, sizeof(t), "%.3f, %s %.3f", is, how, limit); return std::string(t); };
		std::printf("the relief turns the surfaces by %.1f degrees in the middle\n", degrees(bumps.facing, picture.facing));

		// The game's own
		char told[96];
		Run r(g);
		r.Has(Gives(picture, bumps.facing, AllRough));
		const double turned = degrees(Facing(r, picture, 0.0f, true), bumps.facing);
		Check("the game's own normals are turned to the camera", turned < 0.5, say(turned, "degrees, at most", 0.5));
		const Lit real = Light(r, picture, bumps, truth, tilted, 0.0f, true, "the game's own");
		Check("the light on the game's own relief goes as the rays say", real.same > 0.85 && real.strong > 0.7 && real.strong < 1.3, say(real.same, "at least", 0.85));
		Check("and is nearer to it than without", real.with < real.without, say(real.with, "at most", real.without));
		const double drawn = 1.0 - static_cast<double>(std::count(picture.z.begin(), picture.z.end(), 0.0f)) / static_cast<double>(picture.z.size()); // the rest is sky
		std::snprintf(told, sizeof(told), "%.3f, sure %.2f, of %.2f of the picture, where %.2f has any", r.agreed.agree, r.agreed.sure, r.agreed.share, drawn);
		Check("the program is told how well they agree", r.agreed.known && r.agreed.agree > 0.9f && r.agreed.sure > 0.99f && std::abs(r.agreed.share - drawn) < 0.05, told);

		// A picture that is something else, and one way that everything faces, which doesn't tell how the camera is turned
		{
			Game no = Gives(picture, bumps.facing, AllRough);
			for (size_t i = 0; i < no.normals.size(); ++i)
			{
				const uint32_t x = static_cast<uint32_t>(i % W) / 24u, y = static_cast<uint32_t>(i / W) / 24u;
				const V3 n = Unit(V3{ Any(static_cast<int>(x), static_cast<int>(y)), Any(static_cast<int>(x) + 99, static_cast<int>(y)), Any(static_cast<int>(x), static_cast<int>(y) + 99) } * 2.0f - V3{ 1, 1, 1 });
				const auto bits = [](float v) { return static_cast<uint32_t>((v * 0.5f + 0.5f) * 1023.0f + 0.5f); };
				no.normals[i] = bits(n.x) | bits(n.y) << 10 | bits(n.z) << 20;
			}
			Run q(g);
			q.Has(no);
			const double off = degrees(Facing(q, picture, 0.0f, true), picture.facing);
			Check("normals of something else are left alone", off < 0.5, say(off, "degrees, at most", 0.5));

			Frame floor = picture;
			std::vector<V3> flat = bumps.facing;
			for (size_t i = 0; i < floor.z.size(); ++i)
				if (floor.z[i] > 0.0f && (floor.facing[i].y > -0.99f || floor.place[i].y < 0.99f))
					floor.z[i] = floor.depth[i] = 0.0f;
			q.Has(Gives(floor, flat, AllRough));
			const std::vector<V3> is = Facing(q, floor, 0.0f, true);
			std::vector<double> all;
			for (size_t i = 0; i < is.size(); ++i)
				if (floor.z[i] > 0.0f)
					all.push_back(Apart(is[i], floor.facing[i]));
			const double alone = Middle(std::move(all));
			Check("where all faces one way the turn isn't guessed", alone < 1.0, say(alone, "degrees, at most", 1.0));
		}

		// Guessed from the picture: joints that are dark, the sun on it, both, and joints that are only painted
		const V3 sun = Unit({ -0.5f, -0.8f, -0.45f });
		Lit guessed[4];
		const char* const names[] = { "guessed, dark joints", "guessed, lit by the sun", "guessed, both", "guessed, only painted" };
		for (int kind = 0; kind < 4; ++kind)
		{
			Frame f = picture;
			for (size_t i = 0; i < f.z.size(); ++i)
			{
				if (bumps.high[i] < 0.0f)
					continue;
				float k = kind == 1 ? 1.0f : 0.45f + 0.55f * (std::min)(bumps.high[i] / (kBrick + kGrain), 1.0f);
				if (kind == 3)
					k = bumps.high[i] > 0.9f * kBrick ? 1.0f : 0.3f;
				if (kind == 1 || kind == 2)
					k *= 0.45f + 0.8f * (std::max)(Dot(bumps.facing[i], sun), 0.0f);
				for (int c = 0; c < 3; ++c)
					f.color[i * 4 + c] *= k;
			}
			Run q(g);
			// The light in the room is another one then, but what the relief changes of it stays
			guessed[kind] = Light(q, f, bumps, truth, tilted, 1.0f, false, names[kind]);
		}
		Check("guessed relief goes the way of the real one where joints are dark", guessed[0].same > 0.5 && guessed[2].same > 0.5, say((std::min)(guessed[0].same, guessed[2].same), "at least", 0.5));
		// What only the sun shows has as many bright sides as dark ones, and which of them is lower can't be told
		Check("and does no harm where only the sun shows it", guessed[1].with < 1.03 * guessed[1].without, say(guessed[1].with, "at most", 1.03 * guessed[1].without));
		Check("and is weaker than it, more so where it is only painted", guessed[2].change < 0.3 && guessed[3].change < 0.15, say(guessed[3].change, "at most", 0.15));

		// How rough the surfaces are, from the game: the floor is smooth, a wall too, and the rest isn't
		{
			Run q(g);
			q.Has(Gives(picture, picture.facing, [](V3 p, V3 n) { return (n.y < -0.9f && p.y > 0.99f) || p.x > 2.99f ? 0.1f : 0.7f; }));
			q.color.Write(g, picture.color.data());
			q.depth.Write(g, picture.depth.data());
			q.motion.Write(g, none.data());
			xemfg_ssgi::Settings m;
			m.light = m.shade = 0.0f;
			m.mirrors = 1.0f;
			m.show = 3u;
			m.own = true;
			std::string why;
			const auto stage = xemfg_ssgi::Ssgi::Make(g.device.Get(), q.Inputs(), why);
			ID3D12Resource* const lit = stage ? stage->Record(q.Inputs(), m) : nullptr;
			size_t smooth[2]{}, there[2]{}, rough = 0;
			if (lit)
			{
				const std::vector<float> is = q.Read(lit);
				for (size_t i = 0; i < picture.z.size(); ++i)
				{
					const bool floor = picture.facing[i].y < -0.9f && picture.place[i].y > 0.99f, wall = picture.place[i].x > 2.99f;
					if (floor || wall)
						++there[wall], smooth[wall] += is[i * 4 + 3] > 0.0f;
					else
						rough += is[i * 4 + 3] > 0.0f;
				}
			}
			char t[96];
			std::snprintf(t, sizeof(t), "%zu of %zu of the floor, %zu of %zu of the wall, %zu of the rest", smooth[0], there[0], smooth[1], there[1], rough);
			Check("what the game says is smooth mirrors, and nothing else", smooth[0] * 2 > there[0] && smooth[1] * 5 > there[1] && rough == 0u, t);
		}
	}

	// Nothing to do: the picture goes through as it is
	{
		Run p(g);
		p.color.Write(g, picture.color.data());
		p.depth.Write(g, picture.depth.data());
		p.motion.Write(g, none.data());
		xemfg_ssgi::Settings off;
		off.light = off.shade = 0.0f;
		xemfg_ssgi::Inputs in = p.Inputs();
		in.restart = true;
		std::string why;
		auto stage = xemfg_ssgi::Ssgi::Make(g.device.Get(), in, why);
		ID3D12Resource* const lit = stage ? stage->Record(in, off) : nullptr;
		double most = 1.0;
		if (lit)
		{
			const std::vector<float> is = p.Read(lit);
			most = 0.0;
			for (size_t i = 0; i < is.size(); ++i)
				most = (std::max)(most, static_cast<double>(std::fabs(is[i] - picture.color[i])));
		}
		Check("without light and shade it is the picture", most < 1e-6, std::to_string(most) + " at most");

		// Less of it in the distance, a limit, and none of the shade where it's bright: against the picture without any of the three
		const auto drawn_ = [&](xemfg_ssgi::Settings s) {
			auto one = xemfg_ssgi::Ssgi::Make(g.device.Get(), in, why);
			ID3D12Resource* const r = one ? one->Record(in, s) : nullptr;
			return r ? p.Read(r) : std::vector<float>(picture.color.size());
		};
		xemfg_ssgi::Settings usual;
		usual.quality = 2u;
		usual.light = 2.0f;
		const std::vector<float> plain = drawn_(usual);
		std::vector<float> depths;
		for (const float z : picture.z)
			if (z > 0.0f)
				depths.push_back(z / kNear);
		std::nth_element(depths.begin(), depths.begin() + static_cast<ptrdiff_t>(depths.size() / 3), depths.end());
		xemfg_ssgi::Settings away = usual;
		away.fadeFrom = depths[depths.size() / 3];
		const std::vector<float> faded = drawn_(away);
		double close = 0.0, distant = 0.0, was = 0.0;
		size_t nears = 0u, fars = 0u;
		xemfg_ssgi::Settings limit = usual;
		limit.most = 1.0f;
		const std::vector<float> least = drawn_(limit);
		double over = 0.0, above = 0.0, less = 0.0;
		xemfg_ssgi::Settings lamps = usual;
		lamps.bright = true;
		const std::vector<float> lamp = drawn_(lamps);
		double darker = 0.0, other = 0.0;
		size_t brights = 0u;
		for (size_t i = 0; i < picture.z.size(); ++i)
		{
			const float z = picture.z[i] / kNear;
			if (z <= 0.0f)
				continue;
			float luma = 0.0f;
			for (int k = 0; k < 3; ++k)
				luma += picture.color[i * 4 + k] * (k == 0 ? 0.2126f : k == 1 ? 0.7152f : 0.0722f);
			const bool bright = std::pow(luma, 1.0f / 2.2f) > 0.91f, dull = std::pow(luma, 1.0f / 2.2f) < 0.54f;
			brights += bright;
			for (int k = 0; k < 3; ++k)
			{
				const double is = picture.color[i * 4 + k], with = plain[i * 4 + k];
				if (z < away.fadeFrom * 0.999f)
					close = (std::max)(close, std::fabs(faded[i * 4 + k] - with)), ++nears;
				else if (z > away.fadeFrom * 2.001f)
					distant = (std::max)(distant, std::fabs(faded[i * 4 + k] - is)), was = (std::max)(was, std::fabs(with - is)), ++fars;
				over = (std::max)(over, least[i * 4 + k] - 2.0 * is);
				above = (std::max)(above, with - 2.0 * is);
				less = (std::max)(less, static_cast<double>(least[i * 4 + k]) - with);
				if (bright)
					darker = (std::max)(darker, is - lamp[i * 4 + k]);
				else if (dull)
					other = (std::max)(other, std::fabs(lamp[i * 4 + k] - with));
			}
		}
		char t[200];
		std::snprintf(t, sizeof(t), "%.5f near by in %zu, %.5f far away in %zu, which had %.3f", close, nears, distant, fars, was);
		Check("less of it in the distance: nothing changes near by, and far away it is the picture", nears > 1000u && fars > 1000u && close < 1e-3 && distant < 1e-3 && was > 0.02, t);
		std::snprintf(t, sizeof(t), "%.4f above it, %.4f without, and never more than without by %.5f", over, above, less);
		Check("a surface gets no more than the limit", over < 2e-3 && above > 0.01 && less < 1e-3, t);
		std::snprintf(t, sizeof(t), "%zu bright values, darker by %.5f, the others changed by %.5f", brights, darker, other);
		Check("no shade on what is bright, and the same as before on the rest", darker < 1e-3 && other < 1e-3, t);
	}
	std::printf("== %d failed\n", gFailed);
	return gFailed;
}
