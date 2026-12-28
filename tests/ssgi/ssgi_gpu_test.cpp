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

struct Truth
{
	V3 light;
	float open = 1.0f;
	bool known = false;
};
constexpr uint32_t kEvery = 5u;
// What of the half sphere above a place gives light, and how much of it is free. Only things that are on the screen count
std::vector<Truth> Find(const Camera& c, const Frame& f, uint32_t rays)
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
					const V3 n = f.facing[i], a = Unit(std::fabs(n.x) > 0.5f ? Cross(n, { 0, 1, 0 }) : Cross(n, { 1, 0, 0 })), b = Cross(n, a);
					V3 sum;
					uint32_t open = 0;
					for (uint32_t r = 0; r < rays; ++r)
					{
						const float u = any(random), v = any(random) * 6.2831853f, s = std::sqrt(u);
						const Hit h = Trace(f.place[i] + n * 1e-3f, a * (s * std::cos(v)) + b * (s * std::sin(v)) + n * std::sqrt(1 - u));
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
	Texture color, depth, motion;
	ComPtr<ID3D12Resource> down;
	UINT pitch = (W * 8u + 255u) & ~255u;
	std::unique_ptr<xemfg_ssgi::Ssgi> stage[2]; // the shade, the light
	double ms = 0.0;
	std::vector<float> seen[2]; // rgba
	explicit Run(Gpu& gpu) : g(gpu)
	{
		color.Start(g, DXGI_FORMAT_R32G32B32A32_FLOAT, 16);
		depth.Start(g, DXGI_FORMAT_R32_FLOAT, 4);
		motion.Start(g, DXGI_FORMAT_R32G32_FLOAT, 8);
		down = g.Make(D3D12_HEAP_TYPE_READBACK, DXGI_FORMAT_UNKNOWN, ((W * 16u + 255u) & ~255u) * H, 1, D3D12_RESOURCE_STATE_COPY_DEST);
	}
	xemfg_ssgi::Inputs Inputs() const
	{
		xemfg_ssgi::Inputs in;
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
	Check("the floor mirrors what a ray from it meets on the screen", usually.found > 0.92 && more.found >= usually.found - 0.005 && less.found > 0.88, share(usually.found, 0.92, "at least"));
	Check("with its color", usually.color < 0.015, share(usually.color, 0.015, "at most"));
	Check("as much as water does", usually.strength < 0.01, share(usually.strength, 0.01, "at most"));
	Check("and not what can't be seen", usually.wrong < 0.02 && open.wrong < 0.02, share((std::max)(usually.wrong, open.wrong), 0.02, "at most"));
	Check("the walls mirror nothing", usually.elsewhere == 0u && open.elsewhere == 0u, std::to_string(usually.elsewhere + open.elsewhere) + " pixels");
	Check("the sky is mirrored where nothing is in the way", open.skies > 1000u && open.sky > 0.9, share(open.sky, 0.9, "at least"));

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
	}
	std::printf("== %d failed\n", gFailed);
	return gFailed;
}
