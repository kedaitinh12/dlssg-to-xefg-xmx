// SPDX-License-Identifier: GPL-3.0-or-later
//
// Ray reconstruction (src/rr) in this mod's dll, asked for as OptiScaler does, on Windows' software renderer. AMD's denoiser only runs on an RX 9000:
// amd.cpp stands in for AMD's dlls and gives the light back as it is. So the picture has to come out as it went in, and what the denoiser and the
// upscaler are given is worked out here once more.
//
//   ray_reconstruction <the mod's dll> [set], with amd_fidelityfx_denoiser_dx12.dll and amd_fidelityfx_upscaler_dx12.dll beside it, both built from
//   amd.cpp. set: with the two sliders of the menu moved, OpenRR's slowest kernels and OpenRrEven

#include "amd.h"
#include "direct3d.h"
#include "host.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace
{
constexpr uint32_t kW = 96u, kH = 54u;
using Matrix = std::array<float, 16>; // v * M, rows one after the other

uint16_t Half(float f)
{
	uint32_t b;
	std::memcpy(&b, &f, 4u);
	const uint32_t sign = b >> 16 & 0x8000u;
	const int e = static_cast<int>(b >> 23 & 255u) - 112;
	if (e >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
	const uint32_t m = (b & 0x7FFFFFu) | 0x800000u;
	if (e <= 0) return static_cast<uint16_t>(e < -10 ? sign : sign | (m >> (14 - e)));
	return static_cast<uint16_t>(sign | static_cast<uint32_t>(e) << 10 | (m >> 13 & 1023u));
}
float Real(uint16_t h)
{
	const int e = h >> 10 & 31;
	const float m = static_cast<float>(h & 1023u);
	const float v = e == 0 ? std::ldexp(m, -24) : std::ldexp(m + 1024.0f, e - 25);
	return h & 0x8000u ? -v : v;
}

struct Case
{
	const char* name;
	uint32_t outW = kW, outH = kH;
	bool inverted = true, linearDepth = false, rightHanded = true;
	bool packedRoughness = false, unormNormals = false;
	bool wideMotion = false, jittered = false; // vectors of the output's size, with the jitter in them
	uint32_t shift = 0u;                       // where the inputs' part of their textures begins
	int hits = 0;                              // 1: distances, 2: in the w of the rays' directions
	bool particles = false, noCamera = false;
	int marked = 0;                            // rain and sparks. 1: in the mask that DLSS has for it, 2: in the newer one, which goes from -1 to 1
	bool holes = false;                        // points that aren't numbers, or have no end
	int diffuse = 0, reflections = 0, before = 0; // what is picked in the menu for the diffuse light, the reflections and the picture before particles

	// What the denoiser is to get of the game's (src/rr/RrSwitches.h)
	bool UsesReflections() const { return hits && reflections != 1; }
	bool UsesDiffuse() const { return hits && diffuse != 1; }
	bool Estimates() const { return diffuse == 2 && !UsesDiffuse(); }
	bool UsesBefore() const { return particles && before != 2; }
};
double gDetail = 0.0; // of the light that goes round the denoiser
double gMarked = 0.0; // of what the game marks
float gStability = 0.5f; // that the denoiser is told
bool gEven = false;      // its light is evened out before OpenRR sees it

// Any numbers that are the same each time
struct Dice
{
	uint32_t s = 1u;
	float operator()(float from, float to) { s = s * 1664525u + 1013904223u; return from + (to - from) * static_cast<float>(s >> 8) / 16777216.0f; }
};

Matrix View(double turn, double x, double y, double z)
{
	const float c = static_cast<float>(std::cos(turn)), s = static_cast<float>(std::sin(turn));
	Matrix m{ c, 0, s, 0, 0, 1, 0, 0, -s, 0, c, 0, 0, 0, 0, 1 };
	// The camera's place goes to 0
	m[12] = static_cast<float>(-(x * c - z * s));
	m[13] = static_cast<float>(-y);
	m[14] = static_cast<float>(-(x * s + z * c));
	return m;
}

bool Broken(uint16_t h) { return (h & 0x7C00u) == 0x7C00u; }

// What the first shader makes of the game's light, on the processor. The textures are w wide and the picture begins s from their corner
struct Seeing
{
	const std::vector<uint16_t>&color, &light, &diffuse, &specular; // light: before the particles, or the color
	const std::vector<float>& marks;
	uint32_t w, s;
	using Light = std::array<double, 3>;

	size_t At(int x, int y) const { return size_t(y + int(s)) * w + size_t(x + int(s)); }
	static bool Whole(const std::vector<uint16_t>& of, size_t i) { return !Broken(of[i * 4]) && !Broken(of[i * 4 + 1]) && !Broken(of[i * 4 + 2]); }
	static double Of(uint16_t h) { return std::clamp(double(Real(h)), 0.0, 65000.0); }
	Light Mended(const std::vector<uint16_t>& of, int x, int y) const
	{
		Light sum{};
		if (const size_t i = At(x, y); Whole(of, i))
		{
			for (size_t k = 0; k < 3u; ++k) sum[k] = Of(of[i * 4 + k]);
			return sum;
		}
		int sound = 0;
		for (int dy = -1; dy <= 1; ++dy)
			for (int dx = -1; dx <= 1; ++dx)
			{
				const size_t i = At(std::clamp(x + dx, 0, int(kW) - 1), std::clamp(y + dy, 0, int(kH) - 1));
				if (!Whole(of, i)) continue;
				for (size_t k = 0; k < 3u; ++k) sum[k] += Of(of[i * 4 + k]);
				++sound;
			}
		for (double& v : sum) v /= (std::max)(sound, 1);
		return sum;
	}
	double Mark(size_t i) const { return std::clamp(double(marks[i]), 0.0, 1.0) * gMarked; }
	double White(size_t i, size_t k) const { return (std::min)(double(Real(diffuse[i * 4 + k])) + Real(specular[i * 4 + k]), 1.0); }
	// What the denoiser is to make of it
	Light Before(int x, int y) const
	{
		Light is = Mended(light, x, y);
		const size_t i = At(x, y);
		const double mark = Mark(i);
		if (mark <= 0.0) return is;
		constexpr int kAround[8][2] = { { -1, 0 }, { 1, 0 }, { 0, -1 }, { 0, 1 }, { -1, -1 }, { 1, -1 }, { -1, 1 }, { 1, 1 } };
		for (int away = 1; away <= 16; away *= 2)
		{
			Light sum{};
			int seen = 0;
			for (const auto& a : kAround)
			{
				const int qx = x + a[0] * away, qy = y + a[1] * away;
				if (qx < 0 || qy < 0 || qx >= int(kW) || qy >= int(kH)) continue;
				const size_t q = At(qx, qy);
				if (!Whole(light, q) || !(Mark(q) < mark * 0.5) || !(White(q, 0) + White(q, 1) + White(q, 2) > 3e-3)) continue;
				for (size_t k = 0; k < 3u; ++k) sum[k] += Of(light[q * 4 + k]) / (std::max)(White(q, k), 0.1);
				++seen;
			}
			if (!seen) continue;
			for (size_t k = 0; k < 3u; ++k) is[k] += ((std::min)(sum[k] / seen * White(i, k), 65000.0) - is[k]) * mark;
			break;
		}
		return is;
	}
};

int failures = 0;
void Expect(bool ok, const char* what)
{
	if (ok) return;
	std::printf("  FAIL: %s\n", what);
	++failures;
}
// The most that two are apart, by what they are
struct Apart
{
	double most = 0.0;
	uint32_t x = 0u, y = 0u;
	double got = 0.0, wanted = 0.0;
	void operator()(double g, double w, double by, uint32_t atX, uint32_t atY)
	{
		const double d = std::abs(g - w) / by;
		if (d <= most) return;
		most = d;
		x = atX;
		y = atY;
		got = g;
		wanted = w;
	}
	void Within(double limit, const char* what) const
	{
		if (most <= limit) return;
		std::printf("  FAIL: %s: %g apart at %u,%u: %g, should be %g\n", what, most, x, y, got, wanted);
		++failures;
	}
};

using Create = NGXResult (*)(ID3D12GraphicsCommandList*, uint32_t, NGXParameter*, NGXHandle**);
using Evaluate = NGXResult (*)(ID3D12GraphicsCommandList*, const NGXHandle*, NGXParameter*, void*);
using Release = NGXResult (*)(NGXHandle*);

void Run(Direct3D& gpu, const Case& c, Create create, Evaluate evaluate, Release release)
{
	std::printf("%s\n", c.name);
	const int before = failures;
	const float side = c.rightHanded ? -1.0f : 1.0f; // of z that the camera looks to
	const float nearPlane = 0.1f, farPlane = 500.0f, tall = 1.0f / std::tan(0.5f);
	const float a = c.inverted ? nearPlane / (nearPlane - farPlane) : farPlane / (farPlane - nearPlane), b = c.inverted ? -a * farPlane : -a * nearPlane;
	const Matrix clip{ tall * kH / kW, 0, 0, 0, 0, tall, 0, 0, 0, 0, a * side, side, 0, 0, b, 0 }; // depth = a + b / distance

	Parameters p;
	p.Set("Width", kW);
	p.Set("Height", kH);
	p.Set("OutWidth", c.outW);
	p.Set("OutHeight", c.outH);
	p.Set("DLSS.Feature.Create.Flags", 1 | (c.wideMotion ? 0 : 2) | (c.jittered ? 4 : 0) | (c.inverted ? 8 : 0) | 64);
	p.Set("DLSS.Use.HW.Depth", c.linearDepth ? 0 : 1);
	p.Set("DLSS.Roughness.Mode", c.packedRoughness ? 1 : 0);
	NGXHandle* feature = nullptr;
	gpu.Begin();
	const NGXResult made = create(gpu.List(), 13u, &p, &feature);
	gpu.Run();
	gpu.Wait();
	if (made != NGX_SUCCESS || !feature)
	{
		std::printf("  FAIL: CreateFeature 0x%08x\n", made);
		++failures;
		return;
	}

	const uint32_t mW = c.wideMotion ? c.outW : kW, mH = c.wideMotion ? c.outH : kH, s = c.shift, w = kW + s, h = kH + s;
	constexpr auto kNone = D3D12_RESOURCE_FLAG_NONE;
	constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
	const DXGI_FORMAT half4 = DXGI_FORMAT_R16G16B16A16_FLOAT;
	const uint32_t color = gpu.Texture(w, h, half4, kNone, kRead), depth = gpu.Texture(w, h, DXGI_FORMAT_R32_FLOAT, kNone, kRead);
	const uint32_t motion = gpu.Texture(mW + s, mH + s, DXGI_FORMAT_R16G16_FLOAT, kNone, kRead);
	const uint32_t normals = gpu.Texture(w, h, c.unormNormals ? DXGI_FORMAT_R16G16B16A16_UNORM : half4, kNone, kRead), roughness = gpu.Texture(w, h, DXGI_FORMAT_R16_FLOAT, kNone, kRead);
	const uint32_t diffuse = gpu.Texture(w, h, half4, kNone, kRead), specular = gpu.Texture(w, h, half4, kNone, kRead);
	const uint32_t specularHit = gpu.Texture(w, h, half4, kNone, kRead), diffuseHit = gpu.Texture(w, h, half4, kNone, kRead), clean = gpu.Texture(w, h, half4, kNone, kRead);
	const uint32_t marked = gpu.Texture(w, h, c.marked == 2 ? DXGI_FORMAT_R16_FLOAT : DXGI_FORMAT_R8_UNORM, kNone, kRead);
	const uint32_t output = gpu.Texture(c.outW, c.outH, half4, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

	auto* const denoiser = reinterpret_cast<Seen* (*)()>(reinterpret_cast<void*>(GetProcAddress(GetModuleHandleA("amd_fidelityfx_denoiser_dx12.dll"), "WhatWasAsked")))();
	Seen* upscaler = nullptr;
	const uint32_t denoisedBefore = denoiser->denoised;
	Dice dice;
	const Matrix views[2] = { View(0.3, 4.0, 1.5, -7.0), View(0.34, 4.25, 1.4, -6.5) };
	float jitters[2][2] = { { 0.25f, -0.125f }, { -0.375f, 0.3125f } };
	for (int frame = 0; frame < 2; ++frame)
	{
		const size_t n = size_t(w) * h;
		std::vector<uint16_t> col(n * 4), nor(n * 4), dif(n * 4), spe(n * 4), sHit(n * 4), dHit(n * 4), cle(n * 4), rou(n), mot(size_t(mW + s) * (mH + s) * 2);
		std::vector<float> dep(n), distance(n), normal(n * 3), marks(n);
		for (auto& v : mot) v = Half(dice(-6.0f, 6.0f));
		for (size_t i = 0; i < n; ++i)
		{
			// Nothing behind some of them
			const bool sky = dice(0.0f, 1.0f) < 0.1f;
			distance[i] = sky ? 0.0f : std::exp(dice(-1.0f, 5.0f));
			dep[i] = c.linearDepth ? distance[i] : sky ? (c.inverted ? 0.0f : 1.0f) : a + b / distance[i];
			float v[3], length = 0.0f;
			for (float& x : v) { x = dice(-1.0f, 1.0f); length += x * x; }
			length = std::sqrt((std::max)(length, 1e-3f));
			const float rough = dice(0.0f, 1.0f);
			for (int k = 0; k < 3; ++k)
			{
				col[i * 4 + k] = Half(std::exp(dice(-4.0f, 4.0f)));
				cle[i * 4 + k] = Half(Real(col[i * 4 + k]) * dice(0.5f, 1.5f)); // smoke and sparks
				dif[i * 4 + k] = Half(dice(0.0f, 0.8f));
				spe[i * 4 + k] = Half(dice(0.0f, 0.5f));
				normal[i * 3 + k] = v[k] / length;
				nor[i * 4 + k] = c.unormNormals ? static_cast<uint16_t>(std::lround((v[k] / length * 0.5f + 0.5f) * 65535.0f)) : Half(v[k] / length);
			}
			nor[i * 4 + 3] = c.unormNormals ? static_cast<uint16_t>(std::lround(rough * 65535.0f)) : Half(rough);
			rou[i] = Half(rough);
			const float hit[2] = { dice(0.0f, 50.0f), dice(0.0f, 50.0f) };
			for (int k = 0; k < 4; ++k)
			{
				sHit[i * 4 + k] = Half(k == (c.hits == 2 ? 3 : 0) ? hit[0] : -1.0f);
				dHit[i * 4 + k] = Half(k == (c.hits == 2 ? 3 : 0) ? hit[1] : -1.0f);
			}
		}
		std::vector<uint8_t> marksOfBytes(n);
		std::vector<uint16_t> marksOfHalves(n);
		if (c.marked)
			for (uint32_t y = 0; y < h; ++y)
				for (uint32_t x = 0; x < w; ++x)
				{
					// Rain here and there, and something of 40 pixels
					const float any = dice(0.0f, 1.0f);
					const size_t i = size_t(y) * w + x;
					marks[i] = x >= s + 20u && x < s + 60u && y >= s + 8u && y < s + 48u ? 1.0f : any < 0.1f ? 1.0f : any < 0.2f ? 0.2f : any < 0.3f && c.marked == 2 ? -0.75f : 0.0f;
					marksOfBytes[i] = static_cast<uint8_t>(std::lround((std::max)(marks[i], 0.0f) * 255.0f));
					marksOfHalves[i] = Half(marks[i]);
				}
		if (c.holes)
		{
			constexpr uint16_t kNone3[3] = { 0x7E00u, 0x7C00u, 0xFC00u }; // no number, and without an end on either side
			for (auto* const of : { &col, &cle })
				for (size_t i = 0; i < n; ++i)
				{
					const uint32_t x = uint32_t(i % w) - s, y = uint32_t(i / w) - s; // and a patch without a sound one next to its middle
					const float any = dice(0.0f, 1.0f);
					if (any < 0.03f || (x >= 70u && x < 75u && y >= 20u && y < 25u)) (*of)[i * 4 + size_t(any * 100.0f) % 3u] = kNone3[i % 3u];
				}
			for (size_t i = 0; i < mot.size(); ++i)
				if (dice(0.0f, 1.0f) < 0.01f) mot[i] = kNone3[i % 3u];
		}
		const Seeing seeing{ col, c.UsesBefore() ? cle : col, dif, spe, marks, w, s };
		gpu.Begin();
		if (c.marked == 2) gpu.Upload(marked, marksOfHalves.data());
		else gpu.Upload(marked, marksOfBytes.data());
		gpu.Upload(color, col.data());
		gpu.Upload(depth, dep.data());
		gpu.Upload(motion, mot.data());
		gpu.Upload(normals, nor.data());
		gpu.Upload(roughness, rou.data());
		gpu.Upload(diffuse, dif.data());
		gpu.Upload(specular, spe.data());
		gpu.Upload(specularHit, sHit.data());
		gpu.Upload(diffuseHit, dHit.data());
		gpu.Upload(clean, cle.data());
		gpu.Run();

		gpu.Give(p, "Color", color);
		gpu.Give(p, "Depth", depth);
		gpu.Give(p, "MotionVectors", motion);
		gpu.Give(p, "GBuffer.Normals", normals);
		if (!c.packedRoughness) gpu.Give(p, "GBuffer.Roughness", roughness);
		gpu.Give(p, "DLSS.Input.DiffuseAlbedo", diffuse);
		gpu.Give(p, "DLSS.Input.SpecularAlbedo", specular);
		if (c.hits)
		{
			gpu.Give(p, c.hits == 2 ? "DLSSD.SpecularRayDirectionHitDistance" : "DLSSD.SpecularHitDistance", specularHit);
			gpu.Give(p, c.hits == 2 ? "DLSSD.DiffuseRayDirectionHitDistance" : "DLSSD.DiffuseHitDistance", diffuseHit);
		}
		if (c.particles) gpu.Give(p, "DLSSD.ColorBeforeParticles", clean);
		if (c.marked) gpu.Give(p, c.marked == 2 ? "DLSSD.ResponsivityMask" : "DLSS.Input.Bias.Current.Color.Mask", marked);
		gpu.Give(p, "Output", output);
		for (const char* const name : { "DLSS.Input.Color", "DLSS.Input.Depth", "DLSS.Input.MV", "DLSS.Input.Normals", "DLSS.Input.Roughness", "DLSS.Input.DiffuseAlbedo", "DLSS.Input.SpecularAlbedo",
			     "DLSSD.SpecularHitDistance", "DLSSD.DiffuseHitDistance", "DLSSD.SpecularRayDirectionHitDistance", "DLSSD.DiffuseRayDirectionHitDistance", "DLSSD.ColorBeforeParticles",
			     "DLSS.Input.Bias.Current.Color", "DLSSD.ResponsivityMask" })
			for (const char* const xy : { ".Subrect.Base.X", ".Subrect.Base.Y" })
				p.Set((std::string(name) + xy).c_str(), s);
		if (!c.noCamera)
		{
			p.Set("WorldToViewMatrix", const_cast<void*>(static_cast<const void*>(views[frame].data())));
			p.Set("ViewToClipMatrix", const_cast<void*>(static_cast<const void*>(clip.data())));
		}
		p.Set("Reset", frame == 0 ? 1 : 0);
		p.Set("Jitter.Offset.X", jitters[frame][0]);
		p.Set("Jitter.Offset.Y", jitters[frame][1]);
		p.Set("MV.Scale.X", 2.0f);
		p.Set("MV.Scale.Y", -1.5f);
		p.Set("FrameTimeDeltaInMsec", 12.5f);
		gpu.Begin();
		const NGXResult r = evaluate(gpu.List(), feature, &p, nullptr);
		gpu.Run();
		gpu.Wait();
		if (r != NGX_SUCCESS)
		{
			std::printf("  FAIL: EvaluateFeature 0x%08x\n", r);
			++failures;
			break;
		}
		if (!upscaler) upscaler = reinterpret_cast<Seen* (*)()>(reinterpret_cast<void*>(GetProcAddress(GetModuleHandleA("amd_fidelityfx_upscaler_dx12_rr.dll"), "WhatWasAsked")))();

		// The picture: as it was, for this denoiser. In half floats a sum of three has an error of its own
		const auto shown = gpu.Read<uint16_t>(static_cast<ID3D12Resource*>(upscaler->upscale.output.resource), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		Apart picture;
		for (uint32_t y = 0; y < kH; ++y)
			for (uint32_t x = 0; x < kW; ++x)
			{
				const auto is = seeing.Mended(col, int(x), int(y)), was = seeing.Before(int(x), int(y));
				for (size_t k = 0; k < 3u; ++k)
				{
					const uint16_t got = shown[(size_t(y) * c.outW + x) * 4 + k];
					picture(Broken(got) ? 1.0e9 : Real(got), is[k], is[k] + (c.particles || c.marked ? was[k] : 0.0) + (c.holes ? 0.01 : 0.0), x, y);
				}
			}
		picture.Within(0.004, "the picture");

		// What the upscaler got
		const auto& u = upscaler->upscale;
		Expect(u.renderSize.width == kW && u.renderSize.height == kH && u.upscaleSize.width == c.outW && u.upscaleSize.height == c.outH, "the upscaler's sizes");
		Expect(u.motionVectorScale.x == float(kW) && u.motionVectorScale.y == float(kH), "the upscaler's scale of motion vectors");
		Expect(u.jitterOffset.x == jitters[frame][0] && u.jitterOffset.y == jitters[frame][1], "the upscaler's jitter");
		Expect(u.reset == (frame == 0) && u.frameTimeDelta == 12.5f, "the upscaler's reset or time");
		if (!c.noCamera)
			Expect(std::abs(u.cameraFovAngleVertical - 1.0f) < 1e-4f && std::abs((std::min)(u.cameraNear, u.cameraFar) - nearPlane) < 1e-3f && std::abs((std::max)(u.cameraNear, u.cameraFar) - farPlane) < 2.0f,
				"the upscaler's camera");
		Expect(((upscaler->upscaler.flags & FFX_UPSCALE_ENABLE_DEPTH_INVERTED) != 0u) == c.inverted, "the upscaler's depth");
		const auto hard = gpu.Read<float>(static_cast<ID3D12Resource*>(u.depth.resource), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		const auto moved = gpu.Read<uint16_t>(static_cast<ID3D12Resource*>(u.motionVectors.resource), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		Apart hardware, vectors, nearer;
		for (uint32_t y = 0; y < kH; ++y)
			for (uint32_t x = 0; x < kW; ++x)
			{
				const size_t i = size_t(y + s) * w + x + s, o = size_t(y) * kW + x;
				if (!(c.noCamera && c.linearDepth)) hardware(hard[o], distance[i] > 0.0f ? a + b / distance[i] : c.inverted ? 0.0 : 1.0, 1.0, x, y);
				const uint32_t mx = uint32_t((x + 0.5) * mW / kW), my = uint32_t((y + 0.5) * mH / kH);
				const size_t m = (size_t(my + s) * (mW + s) + mx + s) * 2;
				const double scale[2] = { 2.0 / mW, -1.5 / mH }, size[2] = { kW, kH };
				const bool lost = Broken(mot[m]) || Broken(mot[m + 1u]);
				for (int k = 0; k < 2; ++k)
					vectors(Real(moved[o * 4 + k]), (lost ? 0.0 : Real(mot[m + k]) * scale[k]) + (c.jittered && frame ? (jitters[1][k] - jitters[0][k]) / size[k] : 0.0), 1.0, x, y);
			}
		hardware.Within(2e-4, "the upscaler's depth");
		vectors.Within(1.5e-4, "the motion vectors");

		if (c.noCamera)
		{
			Expect(denoiser->denoised == denoisedBefore, "it denoised without a camera");
			continue;
		}

		// What the denoiser got
		const auto& d = denoiser->denoise;
		Expect(denoiser->denoised == denoisedBefore + uint32_t(frame) + 1u, "it didn't denoise");
		const uint64_t types[2] = { uint64_t(c.UsesDiffuse() || c.Estimates() ? FFX_API_DISPATCH_DESC_TYPE_DENOISER_INDIRECT_DIFFUSE : FFX_API_DISPATCH_DESC_TYPE_DENOISER_DIRECT_DIFFUSE),
			uint64_t(c.UsesReflections() ? FFX_API_DISPATCH_DESC_TYPE_DENOISER_INDIRECT_SPECULAR : FFX_API_DISPATCH_DESC_TYPE_DENOISER_DIRECT_SPECULAR) };
		Expect(denoiser->signalType[0] == types[0] && denoiser->signalType[1] == types[1], "the denoiser's signals");
		Expect(d.renderSize.width == kW && d.renderSize.height == kH && denoiser->denoiser.maxRenderSize.width == kW, "the denoiser's sizes");
		Expect(((d.flags & FFX_DENOISER_DISPATCH_RESET) != 0u) == (frame == 0), "the denoiser's reset");
		Expect(denoiser->stability == gStability, "the denoiser's stability");
		const double from[3] = { 4.0, 1.5, -7.0 }, to[3] = { 4.25, 1.4, -6.5 };
		const float went[3] = { d.cameraPositionDelta.x, d.cameraPositionDelta.y, d.cameraPositionDelta.z };
		for (int k = 0; k < 3; ++k) Expect(std::abs(went[k] - (frame ? from[k] - to[k] : 0.0)) < 1e-4, "how far the camera went");

		const auto state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
		const auto linear = gpu.Read<float>(static_cast<ID3D12Resource*>(d.linearDepth.resource), state);
		const auto shape = gpu.Read<uint16_t>(static_cast<ID3D12Resource*>(d.normals.resource), state);
		const auto whiteD = gpu.Read<uint16_t>(static_cast<ID3D12Resource*>(d.diffuseAlbedo.resource), state), whiteS = gpu.Read<uint16_t>(static_cast<ID3D12Resource*>(d.specularAlbedo.resource), state);
		const auto lightD = gpu.Read<uint16_t>(static_cast<ID3D12Resource*>(denoiser->light[0].input.resource), state), lightS = gpu.Read<uint16_t>(static_cast<ID3D12Resource*>(denoiser->light[1].input.resource), state);
		Apart depths, turned, rough, albedos, light, hitsAt;
		for (uint32_t y = 0; y < kH; ++y)
			for (uint32_t x = 0; x < kW; ++x)
			{
				const size_t i = size_t(y + s) * w + x + s, o = size_t(y) * kW + x;
				if (distance[i] <= 0.0f)
				{
					Expect(linear[o] * side >= 1.0e6f, "the sky is as near as the rest");
					continue;
				}
				const double z = distance[i] * side;
				depths(linear[o], z, distance[i], x, y);
				// Where this was in the frame before, by the camera
				const double vx = (x + 0.5) / kW * 2.0 - 1.0, vy = 1.0 - (y + 0.5) / kH * 2.0;
				const double at[3] = { vx * distance[i] / clip[0], vy * distance[i] / clip[5], z };
				const Matrix &now = views[frame], &then = views[frame ? 0 : 1 - 1];
				double world[3]{}, was = then[14];
				for (int k = 0; k < 3; ++k)
					for (int j = 0; j < 3; ++j) world[k] += (at[j] - now[12 + j]) * now[k * 4 + j]; // a turn's inverse is the turn the other way round
				for (int k = 0; k < 3; ++k) was += world[k] * then[k * 4 + 2];
				nearer(Real(moved[o * 4 + 2]), was - z, (std::max)(1.0, std::abs(z)), x, y);

				double e[2] = { Real(shape[o * 4]) * 2.0 - 1.0, Real(shape[o * 4 + 1]) * 2.0 - 1.0 }, nz = 1.0 - std::abs(e[0]) - std::abs(e[1]);
				if (nz < 0.0)
				{
					const double ex = (1.0 - std::abs(e[1])) * (e[0] >= 0.0 ? 1.0 : -1.0), ey = (1.0 - std::abs(e[0])) * (e[1] >= 0.0 ? 1.0 : -1.0);
					e[0] = ex;
					e[1] = ey;
				}
				const double length = std::sqrt(e[0] * e[0] + e[1] * e[1] + nz * nz);
				turned((e[0] * normal[i * 3] + e[1] * normal[i * 3 + 1] + nz * normal[i * 3 + 2]) / length, 1.0, 1.0, x, y);
				rough(Real(shape[o * 4 + 2]), Real(rou[i]), 1.0, x, y);
				const auto before = seeing.Before(int(x), int(y));
				for (int k = 0; k < 3; ++k)
				{
					const double sp = Real(spe[i * 4 + k]), di = (std::max)(Real(dif[i * 4 + k]) - (std::max)(Real(dif[i * 4 + k]) + sp - 1.0, 0.0), 0.0);
					albedos(Real(whiteD[o * 4 + k]), di, 1.0, x, y);
					albedos(Real(whiteS[o * 4 + k]), sp, 1.0, x, y);
					const double all = before[size_t(k)], through = 1.0 - gDetail;
					const double bright = all * sp / (std::max)(di + sp, 1e-4);
					light(Real(lightD[o * 4 + k]), (std::min)((all - bright) / (std::max)(di, 0.1), 65000.0) * through, 0.01 + all * 10.0, x, y);
					light(Real(lightS[o * 4 + k]), (std::min)(bright / (std::max)(sp, 0.1), 65000.0) * through, 0.01 + all * 10.0, x, y);
				}
				const int wide = c.hits == 2 ? 3 : 0;
				const double ofReflections = c.UsesReflections() ? Real(sHit[i * 4 + wide]) : 0.0;
				hitsAt(Real(lightS[o * 4 + 3]), ofReflections, 50.0, x, y);
				if (!c.Estimates())
					hitsAt(Real(lightD[o * 4 + 3]), c.UsesDiffuse() ? Real(dHit[i * 4 + wide]) : 0.0, 50.0, x, y);
				else if (c.UsesReflections())
					hitsAt(Real(lightD[o * 4 + 3]), ofReflections, 50.0, x, y);
				else
					hitsAt(Real(lightD[o * 4 + 3]), distance[i], distance[i] * 4.0 + 1.0, x, y);
			}
		depths.Within(2e-3, "the denoiser's depth"); // what a float's hardware depth has at 150 of 500
		nearer.Within(3e-3, "how much nearer or farther it was");
		turned.Within(2e-3, "the normals");
		rough.Within(1e-3, "the roughness");
		albedos.Within(1e-3, "the albedos");
		light.Within(2e-3, "the light in its two parts");
		hitsAt.Within(1e-3, "the rays' lengths");
	}
	Expect(!denoiser->wrong, denoiser->wrong ? denoiser->wrong : "");
	Expect(!upscaler || !upscaler->wrong, upscaler && upscaler->wrong ? upscaler->wrong : "");
	Expect(release(feature) == NGX_SUCCESS, "ReleaseFeature");
	std::printf("  %s\n", failures == before ? "OK" : "FAIL");
}

// The denoiser gives points that aren't numbers. always: in every picture but the first, or only in the second one
void RunSpoiled(Direct3D& gpu, bool always, Create create, Evaluate evaluate, Release release)
{
	std::printf("Points that the denoiser broke, %s\n", always ? "in every picture" : "once");
	const int before = failures;
	Parameters p;
	p.Set("Width", kW);
	p.Set("Height", kH);
	p.Set("OutWidth", kW);
	p.Set("OutHeight", kH);
	p.Set("DLSS.Feature.Create.Flags", 1 | 2 | 8 | 64);
	p.Set("DLSS.Use.HW.Depth", 1);
	NGXHandle* feature = nullptr;
	gpu.Begin();
	const NGXResult made = create(gpu.List(), 13u, &p, &feature);
	gpu.Run();
	gpu.Wait();
	Expect(made == NGX_SUCCESS && feature, "CreateFeature");
	if (!feature) return;
	constexpr auto kNone = D3D12_RESOURCE_FLAG_NONE;
	constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
	const DXGI_FORMAT half4 = DXGI_FORMAT_R16G16B16A16_FLOAT;
	const size_t n = size_t(kW) * kH;
	Dice dice;
	std::vector<uint16_t> col(n * 4), nor(n * 4), dif(n * 4, Half(0.5f)), spe(n * 4, Half(0.25f)), rou(n, Half(0.5f)), mot(n * 2), none(8u * 8u * 4u, uint16_t{ 0x7E00u });
	const std::vector<float> dep(n, 0.01f);
	for (auto& v : col) v = Half(std::exp(dice(-2.0f, 2.0f)));
	for (size_t i = 0; i < n; ++i) nor[i * 4 + 2] = Half(1.0f);
	struct { const char* name; DXGI_FORMAT format; const void* data; } const kInputs[] = {
		{ "Color", half4, col.data() }, { "Depth", DXGI_FORMAT_R32_FLOAT, dep.data() }, { "MotionVectors", DXGI_FORMAT_R16G16_FLOAT, mot.data() }, { "GBuffer.Normals", half4, nor.data() },
		{ "GBuffer.Roughness", DXGI_FORMAT_R16_FLOAT, rou.data() }, { "DLSS.Input.DiffuseAlbedo", half4, dif.data() }, { "DLSS.Input.SpecularAlbedo", half4, spe.data() },
	};
	gpu.Begin();
	for (const auto& i : kInputs)
	{
		const uint32_t t = gpu.Texture(kW, kH, i.format, kNone, kRead);
		gpu.Upload(t, i.data);
		gpu.Give(p, i.name, t);
	}
	Parameters own; // only to get at the texture
	const uint32_t spoiled = gpu.Texture(8u, 8u, half4, kNone, kRead);
	gpu.Upload(spoiled, none.data());
	gpu.Give(own, "Spoiled", spoiled);
	gpu.Run();
	gpu.Wait();
	gpu.Give(p, "Output", gpu.Texture(kW, kH, half4, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
	const Matrix view = View(0.3, 4.0, 1.5, -7.0), clip{ 1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, -1, 0, 0, 0.1f, 0 };
	p.Set("WorldToViewMatrix", const_cast<void*>(static_cast<const void*>(view.data())));
	p.Set("ViewToClipMatrix", const_cast<void*>(static_cast<const void*>(clip.data())));

	auto* const seen = reinterpret_cast<Seen* (*)()>(reinterpret_cast<void*>(GetProcAddress(GetModuleHandleA("amd_fidelityfx_denoiser_dx12.dll"), "WhatWasAsked")))();
	auto* const upscaler = reinterpret_cast<Seen* (*)()>(reinterpret_cast<void*>(GetProcAddress(GetModuleHandleA("amd_fidelityfx_upscaler_dx12_rr.dll"), "WhatWasAsked")))();
	std::string emptied; // the pictures with which the history began anew
	for (int frame = 0; frame < 60; ++frame)
	{
		ID3D12Resource* of = nullptr;
		(void)own.Get("Spoiled", &of);
		seen->spoiled = frame == 1 || (always && frame > 1) ? of : nullptr;
		p.Set("Reset", frame == 0 ? 1 : 0);
		const uint32_t denoised = seen->denoised;
		gpu.Begin();
		const NGXResult r = evaluate(gpu.List(), feature, &p, nullptr);
		gpu.Run();
		gpu.Wait();
		Expect(r == NGX_SUCCESS && seen->denoised == denoised + 1u, "EvaluateFeature");
		if (frame && (seen->denoise.flags & FFX_DENOISER_DISPATCH_RESET)) emptied += " " + std::to_string(frame);
		Expect(upscaler->upscale.reset == (frame == 0), "the upscaler's reset");
		if (frame != 1 && frame != 2 && frame != 59) continue;
		const auto shown = gpu.Read<uint16_t>(static_cast<ID3D12Resource*>(upscaler->upscale.output.resource), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		Apart picture;
		for (size_t i = 0; i < n * 4; ++i)
			if (i % 4 != 3) picture(Broken(shown[i]) ? 1.0e9 : Real(shown[i]), Real(col[i]), Real(col[i]), uint32_t(i / 4 % kW), uint32_t(i / 4 / kW));
		picture.Within(0.004, "the picture");
	}
	seen->spoiled = nullptr;
	// 16 pictures until the count is read, four in a row, and the next time not before 32 more
	const char* const wanted = always ? " 20 53" : "";
	if (emptied != wanted) std::printf("  FAIL: the history began anew at%s, should be%s\n", emptied.c_str(), wanted), ++failures;
	Expect(!seen->wrong && !upscaler->wrong, "a texture's state");
	Expect(release(feature) == NGX_SUCCESS, "ReleaseFeature");
	std::printf("  %s\n", failures == before ? "OK" : "FAIL");
}

// OpenRR (src/rr/OpenRr.cpp): amd.cpp stands in for its runtime as well and copies the picture, so what is looked at is what it is given
struct CaseOpenRr
{
	const char* name;
	uint32_t shift = 0u; // where the inputs' part of their textures begins, and the output's
	bool inverted = true, saysDepth = true, linearDepth = false, packedRoughness = false, jittered = false, particles = false, camera = true;
	DXGI_FORMAT depth = DXGI_FORMAT_R32_FLOAT;
	int marked = 0; // rain and sparks. 1: in the mask that DLSS has for it, 2: in the newer one as well
	bool first = false; // nobody has asked for the light evened out before
};
void RunOpenRr(Direct3D& gpu, const CaseOpenRr& c, SeenOpenRr& seen, int32_t mode, Create create, Evaluate evaluate, Release release)
{
	std::printf("OpenRR: %s\n", c.name);
	const int before = failures;
	constexpr uint32_t outW = 144u, outH = 81u;
	Parameters p;
	p.Set("Width", kW);
	p.Set("Height", kH);
	p.Set("OutWidth", outW);
	p.Set("OutHeight", outH);
	p.Set("DLSS.Feature.Create.Flags", 1 | 2 | (c.jittered ? 4 : 0) | (c.inverted ? 8 : 0) | 64);
	if (c.saysDepth) p.Set("DLSS.Use.HW.Depth", c.linearDepth ? 0 : 1);
	p.Set("DLSS.Roughness.Mode", c.packedRoughness ? 1 : 0);
	NGXHandle* feature = nullptr;
	const uint32_t madeBefore = seen.made;
	gpu.Begin();
	const NGXResult made = create(gpu.List(), 13u, &p, &feature);
	gpu.Run();
	gpu.Wait();
	Expect(made == NGX_SUCCESS && feature && seen.made == madeBefore + 1u, "CreateFeature");
	if (!feature) return;
	Expect(seen.create.max_render_width == kW && seen.create.max_render_height == kH && seen.create.output_width == outW && seen.create.output_height == outH && seen.create.d3d12_device,
		"the sizes that it is made for");
	Expect(seen.create.backend == ONR_RR_BACKEND_CHOICE_D3D12 && !seen.create.data_dir && !seen.create.vk_device, "how it is made");
	Expect(std::wcsstr(seen.network, L"\\nvngx_dlssd.dll") && !std::wcsstr(seen.network, L"opennr-rr") && seen.refused == 1u, "which nvngx_dlssd.dll it takes");

	const uint32_t s = c.shift, w = kW + s, h = kH + s;
	constexpr auto kNone = D3D12_RESOURCE_FLAG_NONE;
	constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
	const DXGI_FORMAT half4 = DXGI_FORMAT_R16G16B16A16_FLOAT;
	const uint32_t color = gpu.Texture(w, h, half4, kNone, kRead), motion = gpu.Texture(w, h, DXGI_FORMAT_R16G16_FLOAT, kNone, kRead), normals = gpu.Texture(w, h, half4, kNone, kRead);
	const uint32_t depth = gpu.Texture(w, h, c.depth, c.depth == DXGI_FORMAT_R32_FLOAT ? kNone : D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, kRead);
	const uint32_t roughness = gpu.Texture(w, h, DXGI_FORMAT_R16_FLOAT, kNone, kRead), diffuse = gpu.Texture(w, h, half4, kNone, kRead), specular = gpu.Texture(w, h, half4, kNone, kRead);
	const uint32_t hit = gpu.Texture(w, h, half4, kNone, kRead), particles = gpu.Texture(w, h, half4, kNone, kRead), rain = gpu.Texture(w, h, DXGI_FORMAT_R8_UNORM, kNone, kRead), sparks = gpu.Texture(w, h, DXGI_FORMAT_R16_FLOAT, kNone, kRead), little = gpu.Texture(kW / 2u, kH / 2u, half4, kNone, kRead);
	const uint32_t output = gpu.Texture(outW + s, outH + s, half4, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	gpu.Give(p, "Color", color);
	gpu.Give(p, "Depth", depth);
	gpu.Give(p, "MotionVectors", motion);
	gpu.Give(p, "GBuffer.Normals", normals);
	if (!c.packedRoughness) gpu.Give(p, "GBuffer.Roughness", roughness);
	gpu.Give(p, "DLSS.Input.DiffuseAlbedo", diffuse);
	gpu.Give(p, "DLSS.Input.SpecularAlbedo", specular);
	gpu.Give(p, "DLSSD.SpecularHitDistance", hit);
	if (c.particles) gpu.Give(p, "DLSSD.ColorBeforeParticles", particles);
	if (c.marked) gpu.Give(p, "DLSS.Input.Bias.Current.Color.Mask", rain);
	if (c.marked == 2) gpu.Give(p, "DLSSD.ResponsivityMask", sparks);
	gpu.Give(p, "DLSS.DisocclusionMask", little); // smaller than what is drawn: it isn't given on
	gpu.Give(p, "Output", output);
	const auto resource = [&](const char* name) { ID3D12Resource* r = nullptr; return p.Get(name, &r) == NGX_SUCCESS ? r : nullptr; };
	for (const char* const name : { "DLSS.Input.Color", "DLSS.Input.Depth", "DLSS.Input.MV", "DLSS.Input.Normals", "DLSS.Input.Roughness", "DLSS.Input.DiffuseAlbedo", "DLSS.Input.SpecularAlbedo",
		     "DLSSD.SpecularHitDistance", "DLSS.TransparencyLayer", "DLSS.Output", "DLSS.Input.Bias.Current.Color", "DLSSD.ResponsivityMask" })
		for (const char* const xy : { ".Subrect.Base.X", ".Subrect.Base.Y" })
			p.Set((std::string(name) + xy).c_str(), s);
	const Matrix view = View(0.3, 4.0, 1.5, -7.0), clip{ 1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 3, 1, 0, 0, 4, 0 };
	if (c.camera)
	{
		p.Set("WorldToViewMatrix", const_cast<void*>(static_cast<const void*>(view.data())));
		p.Set("ViewToClipMatrix", const_cast<void*>(static_cast<const void*>(clip.data())));
	}
	p.Set("Jitter.Offset.X", 0.25f);
	p.Set("Jitter.Offset.Y", -0.375f);
	p.Set("MV.Scale.X", 2.0f);
	p.Set("MV.Scale.Y", -1.5f);

	Dice dice;
	std::vector<uint16_t> col(size_t(w) * h * 4);
	uint64_t last = 0u, between = 0u; // ms, of the pictures
	const auto draw = [&] {
		const uint64_t now = GetTickCount64();
		between = now - std::exchange(last, now);
		gpu.Begin();
		const NGXResult r = evaluate(gpu.List(), feature, &p, nullptr);
		gpu.Run();
		gpu.Wait();
		return r;
	};
	if (c.first)
	{
		// The driver is at the light's shaders beside the game, and the game's own picture goes to the network until they are there
		int plain = 0;
		bool evened = false, taken = true;
		for (; plain < 1500 && taken && !evened; evened ? 0 : ++plain)
		{
			if (plain) Sleep(20);
			taken = draw() == NGX_SUCCESS;
			evened = taken && seen.frame.color.resource != resource("Color");
		}
		std::printf("  %d pictures without\n", plain);
		Expect(taken, "EvaluateFeature before the light's shaders are there");
		Expect(evened, "the light's shaders are never there");
		Expect(release(feature) == NGX_SUCCESS, "ReleaseFeature");
		return;
	}
	for (int frame = 0; frame < 3; ++frame)
	{
		if (frame == 2) Sleep(400); // a menu in between: what was before says nothing any more
		for (auto& v : col) v = Half(std::exp(dice(-4.0f, 4.0f)));
		gpu.Begin();
		gpu.Upload(color, col.data());
		gpu.Run();
		const uint32_t recorded = seen.recorded;
		Expect(draw() == NGX_SUCCESS && seen.recorded == recorded + 1u, "EvaluateFeature");
		const auto& f = seen.frame;
		if (frame == 1 && between > 200u) std::printf("  %llu ms between two pictures: no word on Reset\n", static_cast<unsigned long long>(between));
		const uint32_t anew = frame != 1 ? uint32_t{ ONR_RR_FRAME_RESET } : between > 200u ? f.flags & ONR_RR_FRAME_RESET : 0u;
		const uint32_t flags = anew | (c.linearDepth ? 0 : ONR_RR_FRAME_HW_DEPTH) | (c.inverted ? ONR_RR_FRAME_DEPTH_INVERTED : 0) |
			(c.jittered ? ONR_RR_FRAME_MV_JITTERED : 0) | (c.packedRoughness ? ONR_RR_FRAME_ROUGHNESS_PACKED : 0);
		if (f.flags != flags) std::printf("  flags 0x%x, should be 0x%x\n", f.flags, flags);
		Expect(f.size == sizeof(OnrRrFrame) && f.flags == flags, "a picture's flags");
		Expect(f.render_width == kW && f.render_height == kH && f.jitter_x == 0.25f && f.jitter_y == -0.375f && f.mv_scale_x == 2.0f && f.mv_scale_y == -1.5f, "a picture's size, jitter or scale of motion");
		const Matrix none{};
		Expect(std::memcmp(f.world_to_view, (c.camera ? view : none).data(), 64u) == 0 && std::memcmp(f.view_to_clip, (c.camera ? clip : none).data(), 64u) == 0, "the camera");
		const struct { const OnrRrTexture& is; ID3D12Resource* wanted; } kTextures[] = {
			{ f.color, resource("Color") }, { f.depth, resource("Depth") }, { f.motion, resource("MotionVectors") }, { f.normals, resource("GBuffer.Normals") },
			{ f.roughness, resource("GBuffer.Roughness") }, { f.diffuse_albedo, resource("DLSS.Input.DiffuseAlbedo") }, { f.specular_albedo, resource("DLSS.Input.SpecularAlbedo") },
			{ f.specular_hit_distance, resource("DLSSD.SpecularHitDistance") }, { f.transparency_layer, resource("DLSSD.ColorBeforeParticles") }, { f.disocclusion_mask, nullptr }, { f.sss_guide, nullptr },
			{ f.responsivity_mask, gMarked == 0.0 ? nullptr : resource(c.marked == 2 ? "DLSSD.ResponsivityMask" : "DLSS.Input.Bias.Current.Color.Mask") },
			{ f.output, resource("Output") },
		};
		for (const auto& t : kTextures)
			if (gEven && &t.is == &f.color)
				Expect(t.is.resource && t.is.resource != t.wanted && t.is.x == 0u && t.is.y == 0u && t.is.state == uint32_t(kRead), "the picture with its light evened out");
			else Expect(t.is.resource == t.wanted && t.is.x == (t.wanted ? s : 0u) && t.is.y == (t.wanted ? s : 0u) &&
				(!t.wanted || t.is.state == uint32_t(&t.is == &f.output ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : kRead)), ("texture " + std::to_string(&t - kTextures)).c_str());
		Expect(seen.mode == mode, "which kernels");
		const auto shown = gpu.Read<uint16_t>(resource("Output"), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		bool same = true;
		for (uint32_t y = 0; y < kH; ++y)
			same = same && std::memcmp(shown.data() + (size_t(y + s) * (outW + s) + s) * 4, col.data() + (size_t(y + s) * w + s) * 4, kW * 8u) == 0;
		Expect(same, "the picture");
	}
	// It turned to Vulkan on its own, and what it needs then isn't here
	seen.backend = ONR_RR_BACKEND_VULKAN;
	const uint32_t recorded = seen.recorded;
	Expect(draw() == NGX_FAIL && seen.recorded == recorded, "with the backend that isn't Direct3D 12");
	seen.backend = ONR_RR_BACKEND_D3D12;
	Expect(draw() == NGX_SUCCESS, "with Direct3D 12 again");
	p.Set("Depth", static_cast<ID3D12Resource*>(nullptr));
	Expect(draw() == NGX_FAIL, "without depth");
	const uint32_t gone = seen.gone;
	Expect(release(feature) == NGX_SUCCESS && seen.gone == gone, "ReleaseFeature"); // the graphics card could still be at it
	std::printf("  %s\n", failures == before ? "OK" : "FAIL");
}

// OpenRrEven (src/rr/EvenLight.h). A wall whose light is known, with noise in it that is two cells wide and another in each frame, and on its left a sign
// that shines by itself. step: how far the wall goes to the left in a frame, in pixels. The light is three times as bright from kBrighter on. shadow: in
// place of that, one goes over the wall from left to right that takes 40 % of the light, 4 pixels a frame, with less noise, as under a car in the sun
void RunEven(Direct3D& gpu, uint32_t step, double most, Create create, Evaluate evaluate, Release release, bool shadow = false)
{
	std::printf("OpenRR: the light evened out, %u pixels a frame%s\n", step, shadow ? ", and a shadow goes by" : "");
	const int before = failures;
	constexpr int kFrames = 36, kSettled = 16, kBrighter = 30;
	constexpr uint32_t kSign = 16u, kOutW = 144u, kOutH = 81u;
	constexpr auto kNone = D3D12_RESOURCE_FLAG_NONE;
	constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
	const DXGI_FORMAT half4 = DXGI_FORMAT_R16G16B16A16_FLOAT;
	const uint32_t color = gpu.Texture(kW, kH, half4, kNone, kRead), motion = gpu.Texture(kW, kH, DXGI_FORMAT_R16G16_FLOAT, kNone, kRead), normals = gpu.Texture(kW, kH, half4, kNone, kRead);
	const uint32_t depth = gpu.Texture(kW, kH, DXGI_FORMAT_R32_FLOAT, kNone, kRead), roughness = gpu.Texture(kW, kH, DXGI_FORMAT_R16_FLOAT, kNone, kRead);
	const uint32_t diffuse = gpu.Texture(kW, kH, half4, kNone, kRead), specular = gpu.Texture(kW, kH, half4, kNone, kRead);
	const uint32_t output = gpu.Texture(kOutW, kOutH, half4, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	const size_t all = size_t(kW) * kH;
	std::vector<uint16_t> col(all * 4), moved(all * 2), direction(all * 4), rough(all, Half(0.8f)), albedo(all * 4);
	const std::vector<float> near_(all, 0.02f);
	// Noise between exp(-w) and exp(w) that is right on average
	Dice dice;
	const auto noise = [&](float w) { return std::exp(dice(-w, w)) * w / std::sinh(w); };
	const auto wall = [&](uint32_t x, uint32_t frame) { return x + step * frame; }; // where on the wall a pixel is
	const auto paint = [&](uint32_t x, uint32_t y, uint32_t frame) { return x < kSign ? 0.0f : (wall(x, frame) + y) & 1u ? 0.3f : 0.6f; };
	const auto light = [&](uint32_t x, int frame) { return ((wall(x, uint32_t(frame)) / 32u) & 1u ? 2.0f : 1.0f) * (frame >= kBrighter && !shadow ? 3.0f : 1.0f); };
	const auto front = [](int frame) { return 4 * frame; }; // where the shadow's right end is, 48 pixels before its left one
	const auto shade = [&](uint32_t x, int frame) { return shadow && int(x) < front(frame) && int(x) >= front(frame) - 48 ? 0.6f : 1.0f; };
	for (size_t i = 0; i < all; ++i)
	{
		moved[i * 2] = Half(static_cast<float>(step) / 2.0f); // and MV.Scale.X is 2
		direction[i * 4 + 2] = Half(-1.0f);
	}
	Parameters p;
	p.Set("Width", kW);
	p.Set("Height", kH);
	p.Set("OutWidth", kOutW);
	p.Set("OutHeight", kOutH);
	p.Set("DLSS.Feature.Create.Flags", 1 | 2 | 8 | 64);
	p.Set("DLSS.Use.HW.Depth", 1);
	p.Set("DLSS.Roughness.Mode", 0);
	p.Set("MV.Scale.X", 2.0f);
	p.Set("MV.Scale.Y", 1.0f);
	const struct { const char* name; uint32_t texture; } kGiven[] = { { "Color", color }, { "Depth", depth }, { "MotionVectors", motion }, { "GBuffer.Normals", normals },
		{ "GBuffer.Roughness", roughness }, { "DLSS.Input.DiffuseAlbedo", diffuse }, { "DLSS.Input.SpecularAlbedo", specular }, { "Output", output } };
	for (const auto& g : kGiven) gpu.Give(p, g.name, g.texture);
	ID3D12Resource* out = nullptr;
	p.Get("Output", &out);
	NGXHandle* feature = nullptr;
	gpu.Begin();
	const NGXResult made = create(gpu.List(), 13u, &p, &feature);
	gpu.Upload(depth, near_.data());
	gpu.Upload(motion, moved.data());
	gpu.Upload(normals, direction.data());
	gpu.Upload(roughness, rough.data());
	gpu.Run();
	gpu.Wait();
	Expect(made == NGX_SUCCESS && feature && out, "CreateFeature");
	if (!feature || !out) return;

	double was = 0.0, is = 0.0, late[3]{}, trail = 0.0, trails = 0.0;
	bool sign = true, slow = true;
	for (int attempt = 0; attempt < 3 && slow; ++attempt)
	{
		slow = false; // a pause between two pictures, and what was before is forgotten: once more
		was = is = trail = trails = 0.0;
		uint64_t last = 0u;
		for (int frame = 0; frame < kFrames; ++frame)
		{
			float wide[kH / 16u + 1u][kW / 16u];
			for (auto& row : wide) for (float& v : row) v = noise(shadow ? 0.2f : 0.5f);
			for (uint32_t y = 0; y < kH; ++y)
				for (uint32_t x = 0; x < kW; ++x)
				{
					const float a = paint(x, y, uint32_t(frame)), v = x < kSign ? std::exp(dice(-3.0f, 3.0f)) : a * light(x, frame) * shade(x, frame) * wide[y / 16u][x / 16u] * noise(shadow ? 0.3f : 0.7f);
					const size_t i = (size_t(y) * kW + x) * 4;
					for (size_t k = 0; k < 3; ++k) col[i + k] = Half(v), albedo[i + k] = Half(a);
				}
			gpu.Begin();
			gpu.Upload(color, col.data());
			gpu.Upload(diffuse, albedo.data());
			gpu.Run();
			gpu.Wait();
			p.Set("Reset", frame == 0 ? 1 : 0);
			const uint64_t now = GetTickCount64();
			if (frame && now - last > 200u) slow = true;
			last = now;
			gpu.Begin();
			const NGXResult r = evaluate(gpu.List(), feature, &p, nullptr);
			gpu.Run();
			gpu.Wait();
			if (r != NGX_SUCCESS) return Expect(false, "EvaluateFeature");
			const auto shown = gpu.Read<uint16_t>(out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
			for (uint32_t y = 0; y < kH; ++y)
				sign = sign && std::memcmp(shown.data() + size_t(y) * kOutW * 4, col.data() + size_t(y) * kW * 4, kSign * 8u) == 0;
			double sums[2]{};
			for (uint32_t cy = 0; cy < kH / 8u; ++cy)
				for (uint32_t cx = kSign / 8u + 1u; cx < kW / 8u - 1u; ++cx)
				{
					double in = 0.0, after = 0.0, right = 0.0;
					for (uint32_t k = 0; k < 64u; ++k)
					{
						const uint32_t x = cx * 8u + (k & 7u), y = cy * 8u + (k >> 3);
						const double a = Real(albedo[(size_t(y) * kW + x) * 4]);
						in += Real(col[(size_t(y) * kW + x) * 4]) / a;
						after += Real(shown[(size_t(y) * kOutW + x) * 4]) / a;
						right += light(x, frame) * shade(x, frame);
					}
					sums[0] += in;
					sums[1] += after;
					// What the shadow has left in the last six frames, but for the cell that it is just leaving
					if (const int behind = front(frame) - 48 - int(cx * 8u + 8u); shadow && behind >= 4 && behind < 24)
					{
						trail += 1.0 - after / right;
						trails += 1.0;
					}
					if (frame >= kSettled && frame < kBrighter)
					{
						was += (in / right - 1.0) * (in / right - 1.0);
						is += (after / right - 1.0) * (after / right - 1.0);
					}
				}
			if (!shadow && frame >= kBrighter && frame < kBrighter + 3) late[frame - kBrighter] = sums[1] / sums[0];
		}
	}
	if (shadow)
	{
		trail /= (std::max)(trails, 1.0);
		std::printf("  behind the shadow it is darker by %.1f %%\n", trail * 100.0);
		Expect(!slow, "the pictures came too slowly three times");
		Expect(trails > 0.0 && trail < most, "the shadow leaves a trail");
		Expect(release(feature) == NGX_SUCCESS, "ReleaseFeature");
		std::printf("  %s\n", failures == before ? "OK" : "FAIL");
		return;
	}
	const double cells = double(kFrames - kSettled - (kFrames - kBrighter)) * (kH / 8u) * (kW / 8u - kSign / 8u - 2u);
	std::printf("  the light is off by %.1f %% in the game's picture and by %.1f %% in the one that is given on. Three times as bright: %.2f, %.2f and %.2f of it\n",
		100.0 * std::sqrt(was / cells), 100.0 * std::sqrt(is / cells), late[0], late[1], late[2]);
	Expect(!slow, "the pictures came too slowly three times");
	Expect(std::sqrt(is) <= most * std::sqrt(was), "the light isn't evener");
	Expect(sign, "the sign has changed");
	Expect(std::abs(late[1] - 1.0) < 0.1 && std::abs(late[2] - 1.0) < 0.1, "light that changes is held on to");
	Expect(release(feature) == NGX_SUCCESS, "ReleaseFeature");
	std::printf("  %s\n", failures == before ? "OK" : "FAIL");
}

// The menu's button that records what the game gives (src/recording): eight frames, with a texture of every kind that the usual ones aren't of. What was
// given and where the mod wrote it goes into the folder, for recording_test.py -rr
void RunRecorded(Direct3D& gpu, const std::filesystem::path& folder, Create create, Evaluate evaluate, Release release)
{
	std::printf("What the game gives, recorded\n");
	const int before = failures;
	constexpr uint32_t kShift = 9u, w = kW + kShift, h = kH + kShift;
	constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
	struct Kind { const char *role, *name, *corner; DXGI_FORMAT format; uint32_t bytes; uint32_t texture = 0u; std::vector<uint8_t> data{}; };
	Kind kinds[] = {
		{ "color", "Color", "DLSS.Input.Color", DXGI_FORMAT_R16G16B16A16_FLOAT, 8u }, { "depth", "Depth", "DLSS.Input.Depth", DXGI_FORMAT_R32_TYPELESS, 4u },
		{ "motion", "MotionVectors", "DLSS.Input.MV", DXGI_FORMAT_R16G16_FLOAT, 4u }, { "normals", "GBuffer.Normals", "DLSS.Input.Normals", DXGI_FORMAT_R16G16B16A16_SNORM, 8u },
		{ "roughness", "GBuffer.Roughness", "DLSS.Input.Roughness", DXGI_FORMAT_R8_UNORM, 1u }, { "diffuse_albedo", "GBuffer.DiffuseAlbedo", "DLSS.Input.DiffuseAlbedo", DXGI_FORMAT_R8G8B8A8_UNORM, 4u },
		{ "specular_albedo", "DLSS.Input.SpecularAlbedo", "DLSS.Input.SpecularAlbedo", DXGI_FORMAT_R11G11B10_FLOAT, 4u },
		{ "specular_hit_distance", "DLSSD.SpecularHitDistance", "DLSSD.SpecularHitDistance", DXGI_FORMAT_R16_FLOAT, 2u },
		{ "color_before_particles", "DLSSD.ColorBeforeParticles", "DLSSD.ColorBeforeParticles", DXGI_FORMAT_R16G16B16A16_FLOAT, 8u },
		{ "responsivity", "DLSSD.ResponsivityMask", "DLSSD.ResponsivityMask", DXGI_FORMAT_R8_SNORM, 1u } };
	Parameters p;
	p.Set("Width", kW);
	p.Set("Height", kH);
	p.Set("OutWidth", kW * 2u);
	p.Set("OutHeight", kH * 2u);
	p.Set("DLSS.Feature.Create.Flags", 1 | 2 | 8 | 64);
	p.Set("DLSS.Use.HW.Depth", 1);
	p.Set("DLSS.Roughness.Mode", 0);
	for (Kind& k : kinds)
	{
		k.texture = gpu.Texture(w, h, k.format, k.format == DXGI_FORMAT_R32_TYPELESS ? D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL : D3D12_RESOURCE_FLAG_NONE, kRead);
		k.data.resize(size_t(w) * h * k.bytes);
	}
	const uint32_t output = gpu.Texture(kW * 2u, kH * 2u, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	const Matrix view = View(0.3, 4.0, 1.5, -7.0), clip{ 1, 0, 0, 0, 0, 1.7f, 0, 0, 0, 0, 0, 1, 0, 0, 0.1f, 0 };
	NGXHandle* feature = nullptr;
	gpu.Begin();
	const NGXResult made = create(gpu.List(), 13u, &p, &feature);
	gpu.Run();
	gpu.Wait();
	Expect(made == NGX_SUCCESS && feature, "CreateFeature");
	if (!feature) return;
	std::error_code error;
	std::filesystem::remove_all(folder, error);
	std::filesystem::create_directories(folder, error);
	const auto menu = [&](const char* text) -> std::string {
		gPlugin.shown.clear();
		gPlugin.beside = false;
		if (gPlugin.draw) gPlugin.draw(gPlugin.user);
		for (const std::string& line : gPlugin.shown)
			if (line.find(text) != std::string::npos) return line;
		return {};
	};
	const char* const kButton = "Record 8 frames of ray reconstruction##RecordingRr";

	Dice dice;
	constexpr int kBefore = 2, kKept = 8;
	for (int frame = 0; frame < kBefore + kKept + 2; ++frame)
	{
		Parameters now; // what the game only says when it makes the feature isn't in it
		gpu.Begin();
		for (Kind& k : kinds)
		{
			// Some of it smooth, some of it any number at all, but none that aren't numbers
			for (size_t i = 0; i < size_t(w) * h; ++i)
			{
				const bool wild = (i / 7u + frame) % 5u == 0u;
				const auto any = [&](uint32_t most) { return static_cast<uint32_t>(dice(0.0f, 1.0f) * static_cast<float>(most)); };
				uint8_t* const to = &k.data[i * k.bytes];
				if (k.format == DXGI_FORMAT_R32_TYPELESS)
				{
					const float v = wild ? dice(0.0f, 1.0f) : 0.02f + static_cast<float>(i % w) * 1e-4f;
					std::memcpy(to, &v, 4u);
				}
				else if (k.format == DXGI_FORMAT_R11G11B10_FLOAT)
				{
					const uint32_t v = any(0x7BFu) | any(0x7BFu) << 11 | any(0x3DFu) << 22;
					std::memcpy(to, &v, 4u);
				}
				else if (std::strcmp(k.role, "color_before_particles") == 0 && !wild)
					std::memcpy(to, &kinds[0].data[i * k.bytes], k.bytes);
				else
					for (uint32_t c = 0; c < k.bytes; ++c)
						if (k.bytes == 1u || k.format == DXGI_FORMAT_R8G8B8A8_UNORM)
							to[c] = static_cast<uint8_t>(wild ? any(255u) : i % w + c);
						else if (c % 2u == 0u)
						{
							const uint16_t v = k.format == DXGI_FORMAT_R16G16B16A16_SNORM ? static_cast<uint16_t>(any(65535u)) : static_cast<uint16_t>(any(0x7BFFu) | (wild ? 0x8000u : 0u));
							std::memcpy(to + c, &v, 2u);
						}
			}
			gpu.Upload(k.texture, k.data.data());
			gpu.Give(now, k.name, k.texture);
			for (const char* const xy : { ".Subrect.Base.X", ".Subrect.Base.Y" }) now.Set((std::string(k.corner) + xy).c_str(), kShift);
		}
		gpu.Run();
		gpu.Wait();
		gpu.Give(now, "Output", output);
		now.Set("Reset", frame == 0 ? 1 : 0);
		now.Set("Jitter.Offset.X", static_cast<float>(frame) * 0.03125f);
		now.Set("Jitter.Offset.Y", static_cast<float>(frame) * -0.0625f);
		now.Set("MV.Scale.X", 2.0f);
		now.Set("MV.Scale.Y", 0.5f);
		now.Set("DLSS.Pre.Exposure", 1.5f);
		now.Set("WorldToViewMatrix", const_cast<void*>(static_cast<const void*>(view.data())));
		now.Set("ViewToClipMatrix", const_cast<void*>(static_cast<const void*>(clip.data())));
		if (frame >= kBefore && frame < kBefore + kKept)
			for (const Kind& k : kinds)
				std::ofstream(folder / (std::to_string(frame - kBefore) + "." + k.role), std::ios::binary).write(reinterpret_cast<const char*>(k.data.data()), static_cast<std::streamsize>(k.data.size()));
		gpu.Begin();
		Expect(evaluate(gpu.List(), feature, &now, nullptr) == NGX_SUCCESS, "EvaluateFeature");
		gpu.Run();
		gpu.Wait();
		if (frame == kBefore - 1)
		{
			gPlugin.press = kButton;
			Expect(!menu("it begins with the next frame").empty(), "the menu's button");
		}
	}
	{
		std::ofstream about(folder / "matrices", std::ios::binary);
		about.write(reinterpret_cast<const char*>(view.data()), 64);
		about.write(reinterpret_cast<const char*>(clip.data()), 64);
	}
	std::string says;
	for (int i = 0; i < 600 && says.empty(); ++i)
	{
		Sleep(100);
		says = menu("nothing was recorded");
		if (says.empty()) says = menu("recorded, ");
	}
	std::printf("  %s\n", says.c_str());
	const size_t at = says.find(" MB in ");
	Expect(at != std::string::npos, "nothing was recorded");
	if (at != std::string::npos) std::ofstream(folder / "recorded.txt", std::ios::binary) << says.substr(at + 7);
	Expect(release(feature) == NGX_SUCCESS, "ReleaseFeature");
	std::printf("  %s\n", failures == before ? "OK" : "FAIL");
}

// A game that doesn't keep to the sizes that it gave (src/rr/RrSizes.h). Three of the same feature see the same pictures: one that was made for much less than
// is drawn then, and has to grow twice, one that had room for all of them from the start, and one that was given the screen's size and the drawn one the other
// way round. Their pictures have to be the same bit for bit: what a feature knows of the pictures before has to outlive its growing
enum class Way { Fsr, OpenRr, Own };
void RunSizes(Direct3D& gpu, Way way, SeenOpenRr* openRr, Create create, Evaluate evaluate, Release release)
{
	std::printf("%s: pictures of other sizes than the game said\n", way == Way::Fsr ? "FSR Ray Regeneration" : way == Way::OpenRr ? "OpenRR" : "The mod's own");
	const int before = failures;
	constexpr uint32_t kOutW = 128u, kOutH = 72u, kSaidW = 64u, kSaidH = 36u;
	constexpr struct { uint32_t w, h, roomW, roomH; } kPictures[] = { { 64u, 36u, 64u, 36u }, { 72u, 40u, 72u, 40u }, { 56u, 32u, 72u, 40u }, { 96u, 54u, 120u, 67u }, { 104u, 60u, 120u, 67u },
		{ 64u, 36u, 120u, 67u }, { 104u, 60u, 120u, 67u } };
	constexpr auto kNone = D3D12_RESOURCE_FLAG_NONE;
	constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
	const DXGI_FORMAT half4 = DXGI_FORMAT_R16G16B16A16_FLOAT;
	constexpr size_t n = size_t(kOutW) * kOutH;
	const uint32_t color = gpu.Texture(kOutW, kOutH, half4, kNone, kRead), depth = gpu.Texture(kOutW, kOutH, DXGI_FORMAT_R32_FLOAT, kNone, kRead);
	const uint32_t motion = gpu.Texture(kOutW, kOutH, DXGI_FORMAT_R16G16_FLOAT, kNone, kRead), normals = gpu.Texture(kOutW, kOutH, half4, kNone, kRead);
	const uint32_t roughness = gpu.Texture(kOutW, kOutH, DXGI_FORMAT_R16_FLOAT, kNone, kRead), diffuse = gpu.Texture(kOutW, kOutH, half4, kNone, kRead), specular = gpu.Texture(kOutW, kOutH, half4, kNone, kRead);
	Dice dice;
	std::vector<uint16_t> col(n * 4), moved(n * 2, Half(0.5f)), direction(n * 4), rough(n, Half(0.8f)), paint(n * 4, Half(0.5f)), gloss(n * 4, Half(0.04f));
	const std::vector<float> near_(n, 0.02f);
	for (size_t i = 0; i < n; ++i) direction[i * 4 + 2] = Half(-1.0f);
	gpu.Begin();
	gpu.Upload(depth, near_.data());
	gpu.Upload(motion, moved.data());
	gpu.Upload(normals, direction.data());
	gpu.Upload(roughness, rough.data());
	gpu.Upload(diffuse, paint.data());
	gpu.Upload(specular, gloss.data());
	gpu.Run();
	gpu.Wait();
	const Matrix view = View(0.3, 4.0, 1.5, -7.0), clip{ 1, 0, 0, 0, 0, 1.7f, 0, 0, 0, 0, 0, 1, 0, 0, 0.1f, 0 };
	auto* const denoiser = way == Way::Fsr ? reinterpret_cast<Seen* (*)()>(reinterpret_cast<void*>(GetProcAddress(GetModuleHandleA("amd_fidelityfx_denoiser_dx12.dll"), "WhatWasAsked")))() : nullptr;

	struct One { const char* name; uint32_t w, h, outW, outH; Parameters p{}; NGXHandle* feature = nullptr; ID3D12Resource* out = nullptr; };
	One all[3] = { { "one that grows", kSaidW, kSaidH, kOutW, kOutH }, { "one with room for all", kOutW, kOutH, kOutW, kOutH }, { "one with its sizes the other way round", kOutW, kOutH, kSaidW, kSaidH } };
	const uint32_t madeBefore = openRr ? openRr->made : 0u;
	const auto give = [&](One& one, uint32_t w, uint32_t h) {
		one.p.Set("DLSS.Render.Subrect.Dimensions.Width", w);
		one.p.Set("DLSS.Render.Subrect.Dimensions.Height", h);
	};
	for (One& one : all)
	{
		Parameters& p = one.p;
		p.Set("Width", one.w);
		p.Set("Height", one.h);
		p.Set("OutWidth", one.outW);
		p.Set("OutHeight", one.outH);
		p.Set("DLSS.Feature.Create.Flags", 1 | 2 | 8 | 64);
		p.Set("DLSS.Use.HW.Depth", 1);
		p.Set("DLSS.Roughness.Mode", 0);
		const struct { const char* name; uint32_t texture; } kGiven[] = { { "Color", color }, { "Depth", depth }, { "MotionVectors", motion }, { "GBuffer.Normals", normals },
			{ "GBuffer.Roughness", roughness }, { "DLSS.Input.DiffuseAlbedo", diffuse }, { "DLSS.Input.SpecularAlbedo", specular },
			{ "Output", gpu.Texture(kOutW, kOutH, half4, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS) } };
		for (const auto& g : kGiven) gpu.Give(p, g.name, g.texture);
		p.Get("Output", &one.out);
		p.Set("WorldToViewMatrix", const_cast<void*>(static_cast<const void*>(view.data())));
		p.Set("ViewToClipMatrix", const_cast<void*>(static_cast<const void*>(clip.data())));
		gpu.Begin();
		const NGXResult made = create(gpu.List(), 13u, &p, &one.feature);
		gpu.Run();
		gpu.Wait();
		Expect(made == NGX_SUCCESS && one.feature && one.out, one.name);
		if (!one.feature || !one.out) return;
		if (openRr)
			Expect(openRr->create.max_render_width == (one.outW < one.w ? one.outW : one.w) && openRr->create.max_render_height == (one.outH < one.h ? one.outH : one.h) &&
				openRr->create.output_width == kOutW && openRr->create.output_height == kOutH, "the sizes that the runtime is made for");
	}

	// The mod's own takes seconds for a picture here, so that it always forgets what was before. tests/own_rr has what it knows in pictures that grow
	const int attempts = way == Way::Own ? 1 : 3;
	bool slow = true;
	for (int attempt = 0; attempt < attempts && slow; ++attempt)
	{
		slow = false; // a pause between two pictures, and what was before is forgotten, which would prove nothing: once more
		uint64_t last = 0u;
		int frame = 0;
		for (const auto& size : kPictures)
		{
			for (size_t i = 0; i < n; ++i)
				for (size_t k = 0; k < 4u; ++k) col[i * 4 + k] = k == 3u ? Half(1.0f) : Half(std::exp(dice(-2.0f, 2.0f)));
			gpu.Begin();
			gpu.Upload(color, col.data());
			gpu.Run();
			gpu.Wait();
			const uint64_t now = GetTickCount64();
			if (frame && now - last > 200u) slow = true;
			last = now;
			gpu.Begin(); // all three into one list, so that as much time goes by for each
			for (One& one : all)
			{
				give(one, size.w, size.h);
				one.p.Set("Reset", frame == 0 ? 1 : 0);
				one.p.Set("Jitter.Offset.X", frame % 2 ? 0.25f : -0.25f);
				one.p.Set("Jitter.Offset.Y", frame % 4 < 2 ? 0.125f : -0.125f);
				Expect(evaluate(gpu.List(), one.feature, &one.p, nullptr) == NGX_SUCCESS, one.name);
				if (openRr)
					Expect(openRr->frame.render_width == size.w && openRr->frame.render_height == size.h, "the size that the runtime is told");
				if (!denoiser) continue;
				Expect(denoiser->denoise.renderSize.width == size.w && denoiser->denoise.renderSize.height == size.h, "the size that the denoiser is told");
				// It was made anew for it when there was no room, and only then
				if (&one != &all[1] && attempt == 0 && (frame == 0 || size.roomW != kPictures[frame - 1].roomW))
					Expect(denoiser->denoiser.maxRenderSize.width == size.roomW && denoiser->denoiser.maxRenderSize.height == size.roomH && (denoiser->denoise.flags & FFX_DENOISER_DISPATCH_RESET),
						"the size that the denoiser has room for");
				else if (frame)
					Expect(!(denoiser->denoise.flags & FFX_DENOISER_DISPATCH_RESET), "the denoiser's history begins anew");
			}
			gpu.Run();
			gpu.Wait();
			const auto wanted = gpu.Read<uint16_t>(all[1].out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
			bool any = false;
			for (const uint16_t v : wanted) any = any || v;
			Expect(any, "there is no picture");
			for (const One* const one : { &all[0], &all[2] })
			{
				const auto is = gpu.Read<uint16_t>(one->out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
				size_t other = 0u;
				for (size_t i = 0; i < is.size(); ++i) other += is[i] != wanted[i];
				if (other) std::printf("  FAIL: %s, picture %d, %ux%u: %zu of %zu numbers are others\n", one->name, frame, size.w, size.h, other, is.size()), ++failures;
			}
			++frame;
		}
	}
	Expect(!slow || way == Way::Own, "the pictures came too slowly three times");
	// Rounded up to whole blocks it may be a little more than the output, and the output's part of it is taken. More than that is no picture for it
	const auto draw = [&](One& one, uint32_t w, uint32_t h) {
		give(one, w, h);
		gpu.Begin();
		const NGXResult r = evaluate(gpu.List(), one.feature, &one.p, nullptr);
		gpu.Run();
		gpu.Wait();
		return r;
	};
	Expect(draw(all[0], kOutW, kOutH + 8u) == NGX_SUCCESS, "a few lines more than the output has");
	if (openRr) Expect(openRr->frame.render_width == kOutW && openRr->frame.render_height == kOutH, "what of it is taken");
	Expect(draw(all[0], kOutW * 2u, kOutH) != NGX_SUCCESS, "twice as wide as the output");
	Expect(draw(all[0], kSaidW, kSaidH) == NGX_SUCCESS, "the size that was said, after that");
	if (openRr) Expect(openRr->made == madeBefore + 3u, "the runtime is made anew, and would have to make its kernels again");
	if (denoiser) Expect(!denoiser->wrong, denoiser->wrong ? denoiser->wrong : "");
	for (const One& one : all) Expect(release(one.feature) == NGX_SUCCESS, "ReleaseFeature");
	std::printf("  %s\n", failures == before ? "OK" : "FAIL");
}

// Games that don't give their camera with the picture but tell Streamline of it (src/rr/StreamlineCamera.h). amd.cpp by the name of Streamline's interposer is
// what they tell it to. Streamline's public header sl_consts.h has where each of the constants lies
struct Streamline
{
	using SetConstants = uint32_t (*)(const void* values, const void* frame, const void* viewport);
	SetConstants set = nullptr;
	SeenStreamline* seen = nullptr;
	static constexpr float kNone = 3.40282347e38f;

	bool Load(const std::filesystem::path& folder)
	{
		if (set) return true;
		std::error_code error;
		const auto path = folder / "sl.interposer.dll";
		std::filesystem::copy_file(folder / "amd_fidelityfx_denoiser_dx12.dll", path, std::filesystem::copy_options::overwrite_existing, error);
		const HMODULE dll = LoadLibraryW(path.c_str());
		if (!dll) return false;
		set = reinterpret_cast<SetConstants>(reinterpret_cast<void*>(GetProcAddress(dll, "slSetConstants")));
		seen = reinterpret_cast<SeenStreamline* (*)()>(reinterpret_cast<void*>(GetProcAddress(dll, "WhatStreamlineWasTold")))();
		return set != nullptr;
	}
	// clip: nullptr for a game that only gives the angles. old: as in Streamline 1, where the matrices begin at once
	void Tell(double turn, double x, double y, double z, const Matrix* clip, const float (&jitter)[2], bool old = false)
	{
		alignas(8) uint8_t c[456]{};
		const auto put = [&](size_t at, std::initializer_list<double> v) {
			for (const double one : v)
			{
				const float f = static_cast<float>(one);
				std::memcpy(c + at, &f, 4u);
				at += 4u;
			}
		};
		constexpr uint32_t kKind[4] = { 0xDCD35AD7u, 0x4BAD4E4Au, 0xC4E00CA9u, 0xFE3AB29Eu };
		const size_t version = 2u;
		if (!old)
		{
			std::memcpy(c + 8, kKind, 16u);
			std::memcpy(c + 24, &version, 8u);
		}
		const size_t from = old ? 0u : 32u;
		for (size_t i = 0; i < 80u; ++i) put(from + i * 4u, { kNone });
		if (clip) std::memcpy(c + from, clip->data(), 64u);
		put(from + 320u, { jitter[0], jitter[1] });
		const double k = std::cos(turn), s = std::sin(turn);
		put(from + 344u, { x, y, z, 0.0, 1.0, 0.0, k, 0.0, -s, -s, 0.0, -k }); // where it is, up, right and, in a right-handed view space, forward
		put(from + 392u, { 0.1, 500.0, 1.0, double(kW) / kH, kNone });
		std::memset(c + from + 412u, 2, 4u);
		const uint32_t told = seen->told;
		const int frame = 0, viewport = 0;
		const uint32_t answer = set(c, &frame, &viewport);
		Expect(answer == SeenStreamline::kAnswer && seen->told == told + 1u && seen->values == c && seen->frame == &frame && seen->viewport == &viewport, "Streamline gets all that it is told, and its answer comes back");
	}
};
Streamline gStreamline;

void RunStreamline(Direct3D& gpu, Way way, SeenOpenRr* openRr, const std::filesystem::path& folder, Create create, Evaluate evaluate, Release release)
{
	std::printf("%s: the camera that Streamline is told\n", way == Way::Fsr ? "FSR Ray Regeneration" : way == Way::OpenRr ? "OpenRR" : "The mod's own");
	const int before = failures;
	constexpr auto kNone = D3D12_RESOURCE_FLAG_NONE;
	constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
	const DXGI_FORMAT half4 = DXGI_FORMAT_R16G16B16A16_FLOAT;
	constexpr size_t n = size_t(kW) * kH;
	std::vector<uint16_t> col(n * 4, Half(0.5f)), direction(n * 4), rough(n, Half(0.8f)), moved(n * 2);
	const std::vector<float> near_(n, 0.02f);
	for (size_t i = 0; i < n; ++i) direction[i * 4 + 2] = Half(1.0f);
	Parameters p;
	p.Set("Width", kW);
	p.Set("Height", kH);
	p.Set("OutWidth", kW);
	p.Set("OutHeight", kH);
	p.Set("DLSS.Feature.Create.Flags", 1 | 2 | 8 | 64);
	p.Set("DLSS.Use.HW.Depth", 1);
	p.Set("DLSS.Roughness.Mode", 0);
	const struct { const char* name; DXGI_FORMAT format; const void* data; } kInputs[] = { { "Color", half4, col.data() }, { "Depth", DXGI_FORMAT_R32_FLOAT, near_.data() },
		{ "MotionVectors", DXGI_FORMAT_R16G16_FLOAT, moved.data() }, { "GBuffer.Normals", half4, direction.data() }, { "GBuffer.Roughness", DXGI_FORMAT_R16_FLOAT, rough.data() },
		{ "DLSS.Input.DiffuseAlbedo", half4, col.data() }, { "DLSS.Input.SpecularAlbedo", half4, col.data() } };
	gpu.Begin();
	for (const auto& i : kInputs)
	{
		const uint32_t t = gpu.Texture(kW, kH, i.format, kNone, kRead);
		gpu.Upload(t, i.data);
		gpu.Give(p, i.name, t);
	}
	gpu.Give(p, "Output", gpu.Texture(kW, kH, half4, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
	NGXHandle* feature = nullptr;
	const NGXResult made = create(gpu.List(), 13u, &p, &feature);
	gpu.Run();
	gpu.Wait();
	Expect(made == NGX_SUCCESS && feature, "CreateFeature");
	if (!feature) return;
	// Games that don't fill in their matrices hand on Streamline's "not given"
	Matrix never;
	never.fill(Streamline::kNone);
	p.Set("WorldToViewMatrix", static_cast<void*>(never.data()));
	p.Set("ViewToClipMatrix", static_cast<void*>(never.data()));
	auto* const denoiser = way == Way::Fsr ? reinterpret_cast<Seen* (*)()>(reinterpret_cast<void*>(GetProcAddress(GetModuleHandleA("amd_fidelityfx_denoiser_dx12.dll"), "WhatWasAsked")))() : nullptr;
	const float tall = 1.0f / std::tan(0.5f), a = 0.1f / (0.1f - 500.0f);
	const Matrix angles{ tall * kH / kW, 0, 0, 0, 0, tall, 0, 0, 0, 0, -a, -1, 0, 0, -a * 500.0f, 0 }, lens{ 1.25f, 0, 0, 0, 0, 2.0f, 0, 0, 0, 0, 0, -1, 0, 0, 0.25f, 0 }, none{};
	const auto close = [](const float* is, const Matrix& wanted) {
		for (size_t i = 0; i < 16u; ++i)
			if (std::abs(is[i] - wanted[i]) > 1e-4f) return false;
		return true;
	};
	// view, clip: what the picture is to be made with, nullptr: without a camera
	const auto draw = [&](const float (&jitter)[2], const Matrix* view, const Matrix* clip, const char* what) {
		p.Set("Jitter.Offset.X", jitter[0]);
		p.Set("Jitter.Offset.Y", jitter[1]);
		const uint32_t denoised = denoiser ? denoiser->denoised : 0u;
		gpu.Begin();
		const NGXResult r = evaluate(gpu.List(), feature, &p, nullptr);
		gpu.Run();
		gpu.Wait();
		bool right = r == NGX_SUCCESS;
		if (denoiser)
		{
			right = right && denoiser->denoised == denoised + (view ? 1u : 0u);
			if (view) right = right && close(reinterpret_cast<const float*>(&denoiser->denoise.view), *view) && close(reinterpret_cast<const float*>(&denoiser->denoise.projection), *clip);
		}
		if (openRr) right = right && close(openRr->frame.world_to_view, view ? *view : none) && close(openRr->frame.view_to_clip, clip ? *clip : none);
		Expect(right, what);
	};
	const float first[2] = { 0.25f, -0.125f }, second[2] = { -0.375f, 0.3125f }, third[2] = { 0.125f, 0.0f };
	const Matrix here = View(0.3, 4.0, 1.5, -7.0), there = View(0.34, 4.25, 1.4, -6.5);
	if (!gStreamline.set)
	{
		draw(first, nullptr, nullptr, "a game without Streamline");
		Expect(gStreamline.Load(folder), "the stand-in for Streamline");
		if (!gStreamline.set) return;
		draw(first, nullptr, nullptr, "the picture before it has told anything");
		gStreamline.Tell(0.3, 4.0, 1.5, -7.0, &lens, first, true);
		draw(first, nullptr, nullptr, "Streamline 1 has other constants, which aren't read");
	}
	gStreamline.Tell(0.3, 4.0, 1.5, -7.0, &lens, first);
	gStreamline.Tell(0.34, 4.25, 1.4, -6.5, &lens, second); // the game's thread is at the next picture already
	draw(first, &here, &lens, "the camera of the picture with this jitter");
	draw(second, &there, &lens, "and of the next one");
	draw(third, &there, &lens, "the last one that there is, when no jitter is the same");
	gStreamline.Tell(0.3, 4.0, 1.5, -7.0, nullptr, third);
	draw(third, &here, &angles, "a projection by the field of view and the planes");
	p.Set("WorldToViewMatrix", const_cast<void*>(static_cast<const void*>(there.data())));
	p.Set("ViewToClipMatrix", const_cast<void*>(static_cast<const void*>(lens.data())));
	draw(third, &there, &lens, "the game's own camera counts more");
	p.Set("WorldToViewMatrix", static_cast<void*>(nullptr));
	p.Set("ViewToClipMatrix", static_cast<void*>(nullptr));
	Sleep(1200);
	draw(third, nullptr, nullptr, "what was told long ago isn't of this picture");
	Expect(release(feature) == NGX_SUCCESS, "ReleaseFeature");
	std::printf("  %s\n", failures == before ? "OK" : "FAIL");
}

bool OpenRr(Direct3D& gpu, bool set)
{
	const OptiGetProcFn get = gPlugin.named["OpenRR (dlssg-to-xefg)"];
	if (!get) return std::printf("FAIL: the mod doesn't offer OpenRR\n"), false;
	const auto start = reinterpret_cast<NGXResult (*)(unsigned long long, const wchar_t*, ID3D12Device*, uint32_t, const void*)>(get(nullptr, "NVSDK_NGX_D3D12_Init_Ext"));
	const auto create = reinterpret_cast<Create>(get(nullptr, "NVSDK_NGX_D3D12_CreateFeature"));
	const auto evaluate = reinterpret_cast<Evaluate>(get(nullptr, "NVSDK_NGX_D3D12_EvaluateFeature"));
	const auto release = reinterpret_cast<Release>(get(nullptr, "NVSDK_NGX_D3D12_ReleaseFeature"));
	if (!start || !create || !evaluate || !release) return std::printf("FAIL: a function of OpenRR's is missing\n"), false;
	if (const NGXResult r = start(0u, L".", gpu.Device(), 0x15u, nullptr); r != NGX_SUCCESS) return std::printf("FAIL: OpenRR's Init 0x%08x\n", r), false;
	auto& seen = *reinterpret_cast<SeenOpenRr* (*)()>(reinterpret_cast<void*>(GetProcAddress(GetModuleHandleA("OpenNrRrRuntime.dll"), "WhatOpenRrWasAsked")))();
	const int32_t mode = set ? 0 : 1; // the runtime's numbers for Legacy and New

	CaseOpenRr c{ "Until the light's shaders are there" };
	c.first = true;
	if (gEven)
		RunOpenRr(gpu, c, seen, mode, create, evaluate, release);
	c = { "As most games have it" };
	RunOpenRr(gpu, c, seen, mode, create, evaluate, release);
	c = { "Parts of larger textures, roughness beside the normals, jitter in the motion vectors, particles" };
	c.shift = 9u; c.packedRoughness = c.jittered = c.particles = true; c.inverted = false; c.marked = 2;
	RunOpenRr(gpu, c, seen, mode, create, evaluate, release);
	c = { "Linear depth, no camera" };
	c.linearDepth = true; c.camera = false; c.marked = 1;
	RunOpenRr(gpu, c, seen, mode, create, evaluate, release);
	c = { "The hardware's depth, whatever the game doesn't say" };
	c.saysDepth = false; c.depth = DXGI_FORMAT_R32_TYPELESS;
	RunOpenRr(gpu, c, seen, mode, create, evaluate, release);
	if (gEven)
	{
		RunEven(gpu, 0u, 0.55, create, evaluate, release);
		RunEven(gpu, 8u, 0.7, create, evaluate, release); // half of the cells came into the view less than 6 frames ago
		RunEven(gpu, 3u, 0.9, create, evaluate, release); // and between two cells most of the time, where less is held
		RunEven(gpu, 0u, 0.14, create, evaluate, release, true); // it was 0.18, by the same sums in Python, when only a quarter less light counted
	}
	for (int i = 0; i < 80 && seen.gone != seen.made; ++i) Sleep(100);
	const uint32_t made = gEven ? 9u : 4u; // one for each scene
	Expect(seen.made == made && seen.gone == made, "what the game let go isn't ended");
	RunSizes(gpu, Way::OpenRr, &seen, create, evaluate, release);
	RunStreamline(gpu, Way::OpenRr, &seen, {}, create, evaluate, release);
	return true;
}
// The mod's own (src/rr/OwnRr.cpp), with the package's shaders and weights. A wall whose light is known, with noise in it that is another one in each
// picture. Until the driver has the network's kernels, the picture is only made larger
bool OwnRr(Direct3D& gpu)
{
	std::printf("The mod's own ray reconstruction\n");
	const int before = failures;
	const OptiGetProcFn get = gPlugin.named["Open Image Denoise (dlssg-to-xefg)"];
	if (!get) return std::printf("FAIL: the mod doesn't offer its own\n"), false;
	const auto start = reinterpret_cast<NGXResult (*)(unsigned long long, const wchar_t*, ID3D12Device*, uint32_t, const void*)>(get(nullptr, "NVSDK_NGX_D3D12_Init_Ext"));
	const auto create = reinterpret_cast<Create>(get(nullptr, "NVSDK_NGX_D3D12_CreateFeature"));
	const auto evaluate = reinterpret_cast<Evaluate>(get(nullptr, "NVSDK_NGX_D3D12_EvaluateFeature"));
	const auto release = reinterpret_cast<Release>(get(nullptr, "NVSDK_NGX_D3D12_ReleaseFeature"));
	if (!start || !create || !evaluate || !release) return std::printf("FAIL: a function of the mod's own is missing\n"), false;
	if (const NGXResult r = start(0u, L".", gpu.Device(), 0x15u, nullptr); r != NGX_SUCCESS) return std::printf("FAIL: its Init 0x%08x\n", r), false;

	constexpr uint32_t kOutW = kW * 2u, kOutH = kH * 2u, kShift = 9u, w = kW + kShift, h = kH + kShift;
	constexpr float kExposure = 2.0f;
	constexpr auto kNone = D3D12_RESOURCE_FLAG_NONE;
	constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
	const DXGI_FORMAT half4 = DXGI_FORMAT_R16G16B16A16_FLOAT;
	const uint32_t color = gpu.Texture(w, h, half4, kNone, kRead), motion = gpu.Texture(w, h, DXGI_FORMAT_R16G16_FLOAT, kNone, kRead), normals = gpu.Texture(w, h, half4, kNone, kRead);
	const uint32_t depth = gpu.Texture(w, h, DXGI_FORMAT_R32_TYPELESS, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, kRead);
	const uint32_t diffuse = gpu.Texture(w, h, DXGI_FORMAT_R8G8B8A8_UNORM, kNone, kRead), specular = gpu.Texture(w, h, half4, kNone, kRead);
	const uint32_t output = gpu.Texture(kOutW + kShift, kOutH + kShift, half4, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	const size_t all = size_t(w) * h;
	std::vector<uint16_t> col(all * 4), moved(all * 2, Half(0.0f)), direction(all * 4), gloss(all * 4, Half(0.04f));
	std::vector<uint32_t> paint(all);
	const std::vector<float> near_(all, 0.02f);
	const auto share = [](uint32_t x, uint32_t y) { return (x / 24u + y / 18u) & 1u ? 51u : 153u; }; // of 255: what the wall gives back
	const auto light = [](uint32_t x) { return 1.0 + 2.0 * x / kW; };
	for (uint32_t y = 0; y < kH; ++y)
		for (uint32_t x = 0; x < kW; ++x)
			paint[size_t(y + kShift) * w + x + kShift] = share(x, y) * 0x010101u | 0xFF000000u;
	for (size_t i = 0; i < all; ++i)
	{
		direction[i * 4 + 2] = Half(-1.0f);
		direction[i * 4 + 3] = Half(0.8f); // how rough it is
	}
	Parameters p;
	p.Set("Width", kW);
	p.Set("Height", kH);
	p.Set("OutWidth", kOutW);
	p.Set("OutHeight", kOutH);
	p.Set("DLSS.Feature.Create.Flags", 1 | 2 | 8 | 64);
	p.Set("DLSS.Roughness.Mode", 1);
	p.Set("DLSS.Pre.Exposure", kExposure);
	const struct { const char *name, *corner; uint32_t texture; } kGiven[] = { { "Color", "DLSS.Input.Color", color }, { "Depth", "DLSS.Input.Depth", depth }, { "MotionVectors", "DLSS.Input.MV", motion },
		{ "GBuffer.Normals", "DLSS.Input.Normals", normals }, { "DLSS.Input.DiffuseAlbedo", "DLSS.Input.DiffuseAlbedo", diffuse },
		{ "DLSS.Input.SpecularAlbedo", "DLSS.Input.SpecularAlbedo", specular }, { "Output", "DLSS.Output", output } };
	for (const auto& g : kGiven)
	{
		gpu.Give(p, g.name, g.texture);
		for (const char* const xy : { ".Subrect.Base.X", ".Subrect.Base.Y" }) p.Set((std::string(g.corner) + xy).c_str(), kShift);
	}
	const Matrix view = View(0.3, 4.0, 1.5, -7.0), clip{ 1, 0, 0, 0, 0, 1.7f, 0, 0, 0, 0, 0, 1, 0, 0, 0.1f, 0 };
	p.Set("WorldToViewMatrix", const_cast<void*>(static_cast<const void*>(view.data())));
	p.Set("ViewToClipMatrix", const_cast<void*>(static_cast<const void*>(clip.data())));
	ID3D12Resource* out = nullptr;
	p.Get("Output", &out);
	NGXHandle* feature = nullptr;
	gpu.Begin();
	const NGXResult made = create(gpu.List(), 13u, &p, &feature);
	gpu.Upload(depth, near_.data());
	gpu.Upload(motion, moved.data());
	gpu.Upload(normals, direction.data());
	gpu.Upload(diffuse, paint.data());
	gpu.Upload(specular, gloss.data());
	gpu.Run();
	gpu.Wait();
	Expect(made == NGX_SUCCESS && feature && out, "CreateFeature");
	if (!feature || !out) return false;

	Dice dice;
	const uint64_t from = GetTickCount64();
	int clean = 0, plain = 0;
	double worst = 0.0;
	for (int frame = 0; clean < 8 && GetTickCount64() - from < 180000u; ++frame)
	{
		for (uint32_t y = 0; y < kH; ++y)
			for (uint32_t x = 0; x < kW; ++x)
			{
				const float v = static_cast<float>(share(x, y) / 255.0 * light(x) * kExposure * -std::log(1.0 - dice(0.0f, 0.999f))); // as one ray for each pixel makes it
				for (size_t k = 0; k < 3; ++k) col[((size_t(y) + kShift) * w + x + kShift) * 4 + k] = Half(v);
				col[((size_t(y) + kShift) * w + x + kShift) * 4 + 3] = Half(0.75f);
			}
		gpu.Begin();
		gpu.Upload(color, col.data());
		gpu.Run();
		gpu.Wait();
		p.Set("Reset", frame == 0 ? 1 : 0);
		p.Set("Jitter.Offset.X", frame % 2 ? 0.25f : -0.25f);
		p.Set("Jitter.Offset.Y", frame % 4 < 2 ? 0.25f : -0.25f);
		gpu.Begin();
		const NGXResult r = evaluate(gpu.List(), feature, &p, nullptr);
		gpu.Run();
		gpu.Wait();
		if (r != NGX_SUCCESS) return Expect(false, "EvaluateFeature"), false;
		const auto shown = gpu.Read<uint16_t>(out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		double in = 0.0, after = 0.0, bright = 0.0;
		uint32_t counted = 0u, alpha = 0u, outside = 0u;
		for (uint32_t y = 0; y < kOutH + kShift; ++y)
			for (uint32_t x = 0; x < kOutW + kShift; ++x)
			{
				const uint16_t* const is = &shown[(size_t(y) * (kOutW + kShift) + x) * 4];
				if (x < kShift || y < kShift)
				{
					outside += is[0] || is[3];
					continue;
				}
				const uint32_t px = (x - kShift) / 2u, py = (y - kShift) / 2u;
				alpha += std::abs(Real(is[3]) - 0.75) > 1e-3;
				if (px % 24u < 4u || px % 24u >= 20u || py % 18u < 4u || py % 18u >= 14u) continue; // not beside an edge
				const double right = share(px, py) / 255.0 * light(px) * kExposure;
				in += std::pow(Real(col[((size_t(py) + kShift) * w + px + kShift) * 4]) / right - 1.0, 2.0);
				after += std::pow(Real(is[1]) / right - 1.0, 2.0);
				bright += Real(is[1]) / right;
				++counted;
			}
		in = std::sqrt(in / counted);
		after = std::sqrt(after / counted);
		bright /= counted;
		if (frame < 3 || (after < 0.35 * in && clean % 4 == 0)) std::printf("  picture %d after %llu ms: noise %.3f, and %.3f after it, %.3f times as bright\n", frame, static_cast<unsigned long long>(GetTickCount64() - from), in, after, bright);
		if (alpha || outside) Expect(false, "the output's alpha, or what is beside it");
		if (after < 0.35 * in)
		{
			++clean;
			worst = std::max(worst, std::abs(bright - 1.0));
		}
		else if (clean) Expect(false, "the noise is back");
		else ++plain, Sleep(50);
	}
	std::printf("  %d pictures without the network, then %d with it, whose light is off by %.1f %% at most\n", plain, clean, 100.0 * worst);
	Expect(clean == 8, "the noise stays");
	Expect(worst < 0.12, "the light isn't as bright as it was");
	p.Set("DLSS.Input.DiffuseAlbedo", static_cast<ID3D12Resource*>(nullptr));
	gpu.Begin();
	const NGXResult without = evaluate(gpu.List(), feature, &p, nullptr);
	gpu.Run();
	gpu.Wait();
	Expect(without == NGX_FAIL, "without an albedo");
	Expect(release(feature) == NGX_SUCCESS, "ReleaseFeature");
	std::printf("  %s\n", failures == before ? "OK" : "FAIL");
	RunSizes(gpu, Way::Own, nullptr, create, evaluate, release);
	RunStreamline(gpu, Way::Own, nullptr, {}, create, evaluate, release);
	return true;
}
} // namespace

int main(int argc, char** argv)
{
	setvbuf(stdout, nullptr, _IONBF, 0);
	if (argc != 2 && argc != 3) return 2;
	gPlugin.settings = { { "rayreconstruction", "true" }, { "overlap", "0" }, { "xefghostmode", "1" }, { "vulkanhooks", "false" }, { "openrr", "true" }, { "ownrr", "true" } };
	if (argc == 3)
	{
		gPlugin.settings["openrrmode"] = "2";
		gPlugin.settings["openrreven"] = "true";
		gEven = true;
		gPlugin.settings["rayreconstructionstability"] = "75";
		gPlugin.settings["rayreconstructiondetail"] = "20";
		gPlugin.settings["rayreconstructionmarked"] = "75";
		gPlugin.settings["openrrmarked"] = "true";
		gMarked = 0.75;
		gStability = 0.75f;
		gDetail = 0.2;
	}
	// amd.cpp by its other name. The nvngx_dlssd.dll that is found first is one that it doesn't take
	std::filesystem::path theirs;
	{
		auto folder = std::filesystem::absolute(argv[1]).parent_path();
		if (std::filesystem::exists(folder / "rr" / "amd_fidelityfx_denoiser_dx12.dll")) // where the package has them
			folder /= "rr";
		theirs = folder;
		std::filesystem::copy_file(folder / "amd_fidelityfx_denoiser_dx12.dll", folder / "OpenNrRrRuntime.dll", std::filesystem::copy_options::overwrite_existing);
		std::filesystem::create_directories(folder / "opennr-rr");
		std::ofstream(folder / "opennr-rr" / "nvngx_dlssd.dll") << "old";
		std::ofstream(folder / "nvngx_dlssd.dll") << "new";
	}
	const OptiPluginApi api = MakeApi();
	Direct3D gpu(true, false);
	const HMODULE mod = gpu.Start(argv[1], [&](HMODULE module) {
		const auto init = reinterpret_cast<PFN_OptiPluginInit>(reinterpret_cast<void*>(GetProcAddress(module, OPTI_PLUGIN_INIT_NAME)));
		return init && init(&api, &gPlugin);
	});
	const OptiGetProcFn get = gPlugin.named["FSR Ray Regeneration"];
	if (!mod || !get) { std::printf("FAIL: the mod doesn't offer ray reconstruction\n"); return 3; }
	const auto start = reinterpret_cast<NGXResult (*)(unsigned long long, const wchar_t*, ID3D12Device*, uint32_t, const void*)>(get(nullptr, "NVSDK_NGX_D3D12_Init_Ext"));
	const auto create = reinterpret_cast<Create>(get(nullptr, "NVSDK_NGX_D3D12_CreateFeature"));
	const auto evaluate = reinterpret_cast<Evaluate>(get(nullptr, "NVSDK_NGX_D3D12_EvaluateFeature"));
	const auto release = reinterpret_cast<Release>(get(nullptr, "NVSDK_NGX_D3D12_ReleaseFeature"));
	const auto stop = reinterpret_cast<NGXResult (*)()>(get(nullptr, "NVSDK_NGX_D3D12_Shutdown"));
	if (!start || !create || !evaluate || !release || !stop) { std::printf("FAIL: a function is missing\n"); return 3; }
	if (const NGXResult r = start(0u, L".", gpu.Device(), 0x15u, nullptr); r != NGX_SUCCESS) { std::printf("FAIL: Init 0x%08x\n", r); return 3; }

	Case c{ "As most games have it" };
	Run(gpu, c, create, evaluate, release);
	c = { "Upscaled, with motion vectors of the output's size that have the jitter in them" };
	c.outW = kW * 2u; c.outH = kH * 2u; c.wideMotion = c.jittered = true;
	Run(gpu, c, create, evaluate, release);
	c = { "Linear depth, a left-handed camera, roughness beside the normals, 0 .. 1 for -1 .. 1" };
	c.linearDepth = c.packedRoughness = c.unormNormals = true; c.rightHanded = c.inverted = false;
	Run(gpu, c, create, evaluate, release);
	c = { "Parts of larger textures, the rays' lengths, particles" };
	c.shift = 9u; c.hits = 1; c.particles = true; c.inverted = false;
	Run(gpu, c, create, evaluate, release);
	c = { "The rays' lengths beside their directions" };
	c.hits = 2;
	Run(gpu, c, create, evaluate, release);
	c = { "Without a camera: only upscaled" };
	c.noCamera = true; c.outW = 144u; c.outH = 81u;
	Run(gpu, c, create, evaluate, release);
	c = { "Rain in the game's mask, points that aren't numbers" };
	c.marked = 1; c.holes = true;
	Run(gpu, c, create, evaluate, release);
	c = { "Sparks in the newer mask, parts of larger textures, particles, points that aren't numbers, jitter in the motion vectors" };
	c.marked = 2; c.holes = c.particles = c.jittered = true; c.shift = 9u;
	Run(gpu, c, create, evaluate, release);
	// What of the game's is used, picked in the menu
	const auto pick = [](int diffuse, int reflections, int particles) {
		gPlugin.pick = { { "Diffuse light##Rr", diffuse }, { "Reflections##Rr", reflections }, { "The game's picture before particles##Rr", particles } };
		for (int i = 0; i < 3 && !gPlugin.pick.empty(); ++i) // the first one opens what is folded up
			if (gPlugin.draw) gPlugin.draw(gPlugin.user);
		Expect(gPlugin.pick.empty(), "the menu doesn't have the three lists");
	};
	c = { "No rays' lengths, picked: diffuse light with estimated ones, by the distance" };
	c.diffuse = 2;
	pick(c.diffuse, c.reflections, c.before);
	Run(gpu, c, create, evaluate, release);
	c = { "The rays' lengths and particles, picked: none of it" };
	c.hits = 1; c.particles = true; c.diffuse = 1; c.reflections = 1; c.before = 2;
	pick(c.diffuse, c.reflections, c.before);
	Run(gpu, c, create, evaluate, release);
	c = { "The rays' lengths and particles, picked: estimated where there are none, the game's picture before particles" };
	c.hits = 2; c.particles = true; c.diffuse = 2; c.before = 1;
	pick(c.diffuse, c.reflections, c.before);
	Run(gpu, c, create, evaluate, release);
	pick(0, 0, 0);
	RunSpoiled(gpu, true, create, evaluate, release);
	RunSpoiled(gpu, false, create, evaluate, release);
	RunSizes(gpu, Way::Fsr, nullptr, create, evaluate, release);
	RunStreamline(gpu, Way::Fsr, nullptr, theirs, create, evaluate, release);
	if (argc == 2)
		RunRecorded(gpu, std::filesystem::absolute(argv[1]).parent_path() / "given", create, evaluate, release);

	stop();
	if (!OpenRr(gpu, argc == 3)) ++failures;
	if (argc == 2 && !OwnRr(gpu)) ++failures; // it has no settings
	for (const char* const name : { "amd_fidelityfx_denoiser_dx12.dll", "amd_fidelityfx_upscaler_dx12_rr.dll", "OpenNrRrRuntime.dll" })
	{
		char path[MAX_PATH]{};
		GetModuleFileNameA(GetModuleHandleA(name), path, MAX_PATH);
		std::error_code error;
		std::printf("%s: %s\n", name, path);
		Expect(std::filesystem::equivalent(std::filesystem::path(path).parent_path(), theirs, error), "where a dll of theirs was loaded from");
	}
	// What each game gave, once for each and as it was taken
	{
		int fsr = 0, others = 0;
		constexpr const char* kTold = ": the camera is from what the game tells Streamline (slSetConstants)";
		bool told[3]{}; // by FSR Ray Regeneration, OpenRR and the mod's own
		bool linear = false, hardware = false, distance = false;
		std::error_code error;
		for (const auto& entry : std::filesystem::directory_iterator(std::filesystem::absolute(argv[1]).parent_path(), error))
		{
			if (entry.path().extension() != ".log")
				continue;
			std::ifstream f(entry.path());
			for (std::string line; std::getline(f, line);)
			{
				if (line.find(kTold) != std::string::npos)
				{
					told[0] = told[0] || line.find(" Ray reconstruction: the") != std::string::npos;
					told[1] = told[1] || line.find(" OpenRR: the") != std::string::npos;
					told[2] = told[2] || line.find(" Own ray reconstruction: the") != std::string::npos;
				}
				if (line.find(": the game gives the picture ") == std::string::npos)
					continue;
				const bool is = line.find(" Ray reconstruction: ") != std::string::npos;
				fsr += is;
				others += !is;
				if (fsr + others <= 3)
					std::printf("%s\n", line.c_str());
				linear = linear || (is && line.find("Depth is linear, 0 is near, roughness is with the normals") != std::string::npos);
				hardware = hardware || (is && line.find("Depth is the hardware's, 1 is near, roughness has its own texture") != std::string::npos);
				distance = distance || line.find("reflections' direction and distance ") != std::string::npos;
			}
		}
		std::printf("told what a game gives: %d times, and %d by the other two\n", fsr, others);
		Expect(fsr >= 8 && others > 0 && linear && hardware && distance, "the log with what the game gives");
		Expect(told[0] && told[1] && (told[2] || argc == 3), "the log with where the camera comes from");
	}
	const uint64_t errors = gpu.Complaints();
	std::printf("debug layer errors: %llu\n%s\n", static_cast<unsigned long long>(errors), errors == 0u && failures == 0 ? "OK" : "FAIL");
	std::fflush(stdout);
	TerminateProcess(GetCurrentProcess(), errors == 0u && failures == 0 ? 0u : 1u);
	return 1;
}
