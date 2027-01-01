// SPDX-License-Identifier: GPL-3.0-or-later
//
// Light and reflections in a game on native Vulkan: the mod's dll with this program as OptiScaler and as the game. Its NGX functions are exported and
// followed as OptiScaler's are, and what comes to the upscaler has to be the picture with the light, in the layout that the game's own is in. On a software
// renderer, with Vulkan's validation, whose errors count.
//   ssgi_vulkan_test <the mod's dll> [general]   general: the game's textures are in the layout for everything, which the menu is told
#include "../end_to_end/clock.h"
#include "../end_to_end/host.h"
#include "../end_to_end/vulkan.h"
#include "../../src/optiscaler_plugin.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace
{
constexpr uint32_t W = 320u, H = 180u;
constexpr float kNear = 0.1f;

Vulkan* gGpu = nullptr;
bool gGeneral = false;
int gFailed = 0;
struct Came
{
	int calls = 0;
	void* color = nullptr;
} gCame;

void Check(const char* what, bool ok, const std::string& more)
{
	std::printf("%s  %s%s%s\n", ok ? "ok  " : "FAIL", what, more.empty() ? "" : ": ", more.c_str());
	std::fflush(stdout);
	gFailed += !ok;
}

float Half(uint16_t v)
{
	const int e = (v >> 10) & 31, m = v & 1023;
	const float f = e ? std::ldexp(static_cast<float>(m + 1024), e - 25) : std::ldexp(static_cast<float>(m), -24);
	return (v & 0x8000) ? -f : f;
}
} // namespace

// ---- What OptiScaler has
#define EXPORTED extern "C" __declspec(dllexport) NGXResult __cdecl
EXPORTED NVSDK_NGX_D3D12_CreateFeature(void*, uint32_t, NGXParameter*, NGXHandle**) { return NGX_FAIL; }
EXPORTED NVSDK_NGX_D3D12_ReleaseFeature(NGXHandle* handle) { return handle ? NGX_SUCCESS : NGX_FAIL; }
EXPORTED NVSDK_NGX_D3D12_EvaluateFeature(void* list, const NGXHandle*, NGXParameter*, void*) { return list ? NGX_FAIL : NGX_SUCCESS; }
EXPORTED NVSDK_NGX_VULKAN_CreateFeature1(void*, void*, uint32_t, NGXParameter*, NGXHandle** out)
{
	static uint32_t id = 0u;
	*out = new NGXHandle{ ++id };
	return NGX_SUCCESS;
}
EXPORTED NVSDK_NGX_VULKAN_CreateFeature(void* commands, uint32_t feature, NGXParameter* p, NGXHandle** out)
{
	return NVSDK_NGX_VULKAN_CreateFeature1(nullptr, commands, feature, p, out);
}
EXPORTED NVSDK_NGX_VULKAN_ReleaseFeature(NGXHandle* handle)
{
	delete handle;
	return NGX_SUCCESS;
}
EXPORTED NVSDK_NGX_VULKAN_EvaluateFeature(void*, const NGXHandle*, NGXParameter* p, void*)
{
	++gCame.calls;
	gCame.color = nullptr;
	p->Get("Color", &gCame.color);
	gGpu->Keep(gCame.color, gGeneral);
	return NGX_SUCCESS;
}

int main(int argc, char** argv)
{
	if (argc < 2) { std::printf("ssgi_vulkan_test <the mod's dll>\n"); return 2; }
	gPlugin.settings["vulkanhooks"] = "true";
	gPlugin.settings["ssgi"] = "true";
	gPlugin.settings["ssgilight"] = "200";
	gGeneral = argc > 2 && std::strcmp(argv[2], "general") == 0;
	gPlugin.settings["ssgistates"] = gGeneral ? "2" : "0";
	const OptiPluginApi api = MakeApi();
	Vulkan gpu(true);
	gGpu = &gpu;
	const HMODULE mod = gpu.Start(argv[1], [&](HMODULE module) {
		const auto init = reinterpret_cast<PFN_OptiPluginInit>(reinterpret_cast<void*>(GetProcAddress(module, OPTI_PLUGIN_INIT_NAME)));
		return init && init(&api, &gPlugin);
	});
	if (!mod) { std::printf("FAIL: OptiPluginInit\n"); return 3; }
	// As a game finds them, so that the calls aren't made to anything else
	const HMODULE self = GetModuleHandleW(nullptr);
	const auto create = reinterpret_cast<decltype(&NVSDK_NGX_VULKAN_CreateFeature1)>(reinterpret_cast<void*>(GetProcAddress(self, "NVSDK_NGX_VULKAN_CreateFeature1")));
	const auto evaluate = reinterpret_cast<decltype(&NVSDK_NGX_VULKAN_EvaluateFeature)>(reinterpret_cast<void*>(GetProcAddress(self, "NVSDK_NGX_VULKAN_EvaluateFeature")));
	const auto release = reinterpret_cast<decltype(&NVSDK_NGX_VULKAN_ReleaseFeature)>(reinterpret_cast<void*>(GetProcAddress(self, "NVSDK_NGX_VULKAN_ReleaseFeature")));

	// A gray floor in front of a wall that shines red, nothing above it
	const uint32_t color = gpu.Texture(W, H, Kind::Picture, false), depth = gpu.Texture(W, H, Kind::Depth, false), motion = gpu.Texture(W, H, Kind::Motion, false);
	{
		std::vector<uint32_t> c(size_t{ W } * H), m(size_t{ W } * H);
		std::vector<float> z(size_t{ W } * H);
		for (uint32_t y = 0u; y < H; ++y)
			for (uint32_t x = 0u; x < W; ++x)
			{
				const float down = ((static_cast<float>(y) + 0.5f) / static_cast<float>(H) * 2.0f - 1.0f) * 0.57735f;
				const float away = (std::min)(down > 0.0f ? 1.0f / down : 1e9f, 4.0f);
				const bool sky = down < -0.25f, wall = away >= 4.0f;
				const uint32_t r = sky ? 0u : wall ? 1023u : 512u, g = sky || wall ? 0u : 512u;
				c[size_t{ y } * W + x] = r | g << 10 | g << 20 | 3u << 30;
				z[size_t{ y } * W + x] = sky ? 0.0f : kNear / away;
			}
		gpu.Begin();
		gpu.Upload(color, c.data());
		gpu.Upload(depth, z.data());
		gpu.Upload(motion, m.data());
		gpu.Run();
		gpu.Wait();
	}
	const auto turn = [&](bool toRead) {
		gpu.Begin();
		for (const uint32_t t : { color, depth, motion }) gpu.Turn(t, toRead);
		gpu.Run();
		gpu.Wait();
	};

	Parameters p;
	p.Set("Width", W);
	p.Set("Height", H);
	p.Set("OutWidth", W * 2u);
	p.Set("OutHeight", H * 2u);
	p.Set("DLSS.Feature.Create.Flags", 2u | 8u);
	p.Set("Color", gpu.Given(color));
	p.Set("Depth", gpu.Given(depth));
	p.Set("MotionVectors", gpu.Given(motion));
	p.Set("MV.Scale.X", 1.0f);
	p.Set("MV.Scale.Y", 1.0f);
	const auto run = [&](const NGXHandle* handle, int frames) {
		for (int i = 0; i < frames; ++i)
		{
			gpu.Begin();
			evaluate(gpu.List(), handle, &p, nullptr);
			gpu.Run();
			gpu.Wait();
		}
	};
	struct Color { float r, g, b; };
	const auto at = [&](uint32_t x, uint32_t y) {
		const std::vector<uint8_t> all = gpu.Kept();
		const size_t i = size_t{ y } * W + x;
		if (all.size() == size_t{ W } * H * 8u)
		{
			uint16_t c[4];
			std::memcpy(c, all.data() + i * 8u, 8u);
			return Color{ Half(c[0]), Half(c[1]), Half(c[2]) };
		}
		uint32_t c = 0u;
		if (all.size() >= (i + 1u) * 4u) std::memcpy(&c, all.data() + i * 4u, 4u);
		return Color{ static_cast<float>(c & 1023u) / 1023.0f, static_cast<float>(c >> 10 & 1023u) / 1023.0f, static_cast<float>(c >> 20 & 1023u) / 1023.0f };
	};
	const auto shown = [&](const char* name) { gPlugin.shown.clear(); if (gPlugin.draw) gPlugin.draw(gPlugin.user); for (const std::string& line : gPlugin.shown) if (line.find(name) != std::string::npos) std::printf("  menu: %s\n", line.c_str()); };
	const auto lit = [&](const char* what) {
		const Color ground = at(W / 2u, H / 2u + H / 3u), sky = at(W / 2u, 1u);
		void* mine = nullptr;
		p.Get("Color", &mine);
		char text[200];
		std::snprintf(text, sizeof(text), "the floor before the wall is %.3f %.3f %.3f, the sky %.3f, %zu bytes", ground.r, ground.g, ground.b, sky.r, gpu.Kept().size());
		Check(what, gCame.color && gCame.color != gpu.Given(color) && mine == gpu.Given(color) && ground.r > ground.g * 1.02f && ground.g < 0.6f && ground.g > 0.2f && sky.r < 0.002f, text);
	};

	if (!gGeneral) turn(true);
	const auto made = [&](uint32_t feature) {
		NGXHandle* handle = nullptr;
		gpu.Begin();
		create(nullptr, gpu.List(), feature, &p, &handle);
		gpu.Run();
		gpu.Wait();
		return handle;
	};
	NGXHandle* const handle = made(1u);
	run(handle, 20);
	lit("the upscaler gets the picture with the light, and the game keeps its own");
	NGXHandle* const other = made(13u);
	run(other, 1);
	Check("ray reconstruction is left alone", gCame.color == gpu.Given(color), "");
	release(other);
	p.Set("DLSS.Input.Color.Subrect.Base.X", 8u);
	run(handle, 1);
	Check("a picture from somewhere else in its texture is left alone", gCame.color == gpu.Given(color), "");
	p.Set("DLSS.Input.Color.Subrect.Base.X", 0u);
	run(handle, 2);
	lit("and the next one isn't");
	NGXHandle gone{ handle->Id };
	release(handle);
	run(&gone, 1);
	Check("an upscaler that is gone gets none", gCame.color == gpu.Given(color), "");
	shown("ight");
	const uint64_t complaints = gpu.Complaints();
	Check("Vulkan is used as it has to be", complaints == 0u, std::to_string(complaints) + " errors");
	std::printf("== %d failed\n", gFailed);
	std::fflush(stdout);
	TerminateProcess(GetCurrentProcess(), gFailed ? 1u : 0u); // the mod's threads may still be at it
}
