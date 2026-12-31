// SPDX-License-Identifier: GPL-3.0-or-later
//
// src/ssgi/SsgiRoute.cpp with this program as OptiScaler and as the game: its three functions are exported and followed as OptiScaler's are, and what
// comes to them has to be the picture with the light, in the state that the game left its own in. On WARP with the debug layer, whose errors count.
// Built with /DAGILITY=621 the Direct3D 12 in the folder D3D12 beside this program runs. Windows' own debug layer (Windows Server 2025) now and then
// misses that a texture was turned, and calls it wrong from there on: in 5 of 80 runs, and in none of 160 with 1.621.
//   route.exe wrong   the game leaves its depth in the wrong state, which the debug layer has to find
#include "gpu.h"
#include "../../src/ssgi/SsgiRoute.h"
#include "../../src/ssgi/UnrealStatePolicy.h"
#include "../end_to_end/host.h"

#include <algorithm>
#include <cmath>

#ifdef AGILITY
extern "C"
{
__declspec(dllexport) extern const UINT D3D12SDKVersion = AGILITY;
__declspec(dllexport) extern const char* D3D12SDKPath = ".\\D3D12\\";
}
#endif

namespace
{
constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

// Which games are Unreal's, and in which state each leaves its picture and its motion vectors
using namespace UnrealStatePolicy;
static_assert(kStateRenderTarget == D3D12_RESOURCE_STATE_RENDER_TARGET && kStateUnorderedAccess == D3D12_RESOURCE_STATE_UNORDERED_ACCESS &&
	kStateNonPixelShaderResource == kRead && kFlagAllowRenderTarget == D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET &&
	kFlagAllowUnorderedAccess == D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
static_assert(IsUnrealExecutable(L"C:\\Games\\Game\\Binaries\\Win64\\MyGame-Win64-Shipping.exe") && IsUnrealExecutable(L"D:/Game/MyGame-WinGDK-Shipping.exe") &&
	IsUnrealExecutable(L"FF7Rebirth_.exe") && !IsUnrealExecutable(L"-Win64-Shipping.exe") && !IsUnrealExecutable(L"Cyberpunk2077.exe") && !IsUnrealExecutable(L""));
constexpr uint32_t kBoth = kFlagAllowRenderTarget | kFlagAllowUnorderedAccess;
static_assert(InferInputState(L"MyGame-Win64-Shipping.exe", kBoth, false) == kStateRenderTarget && InferInputState(L"MyGame-Win64-Shipping.exe", kBoth, true) == kStateUnorderedAccess);
static_assert(InferInputState(L"MyGame-Win64-Shipping.exe", kFlagAllowUnorderedAccess, false) == kStateNonPixelShaderResource &&
	InferInputState(L"MyGame-Win64-Shipping.exe", kFlagAllowRenderTarget, true) == kStateNonPixelShaderResource);
static_assert(InferInputState(L"Avowed-Win64-Shipping.exe", kBoth, false) == kStateNonPixelShaderResource && InferInputState(L"Avowed-Win64-Shipping.exe", kBoth, true) == kStateUnorderedAccess);
static_assert(InferInputState(L"C:\\Games\\Returnal-Win64-Shipping.exe", kBoth, false) == kStateNonPixelShaderResource && InferInputState(L"ObserverSystemRedux.exe", kBoth, true) == kStateNonPixelShaderResource);
static_assert(InferInputState(L"", kBoth, false) == kStateRenderTarget); // asked for in the menu
constexpr float kNear = 0.1f;

Gpu g;
bool gUnreal = false; // the textures come in the states that OptiScaler takes for an Unreal game's
bool gWrong = false; // the depth stays in the state that it was filled in
struct Came
{
	int calls = 0;
	ID3D12Resource* color = nullptr;
	D3D12_RESOURCE_DESC desc{};
} gCame;
ComPtr<ID3D12Resource> gDown;
UINT gPitch = 0;

// The game's: a gray floor in front of a wall that shines red, nothing above it
struct Game
{
	UINT w, h;
	ComPtr<ID3D12Resource> color, depth, motion, up[2];
	Game(UINT width, UINT height) : w(width), h(height)
	{
		color = g.Make(D3D12_HEAP_TYPE_DEFAULT, DXGI_FORMAT_R16G16B16A16_FLOAT, w, h, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
		depth = g.Make(D3D12_HEAP_TYPE_DEFAULT, DXGI_FORMAT_R32_FLOAT, w, h, D3D12_RESOURCE_STATE_COPY_DEST);
		motion = g.Make(D3D12_HEAP_TYPE_DEFAULT, DXGI_FORMAT_R16G16_FLOAT, w, h, gUnreal ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : kRead, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
		const UINT wide[2] = { (w * 8u + 255u) & ~255u, (w * 4u + 255u) & ~255u };
		for (int i = 0; i < 2; ++i)
		{
			up[i] = g.Make(D3D12_HEAP_TYPE_UPLOAD, DXGI_FORMAT_UNKNOWN, wide[i] * h, 1, D3D12_RESOURCE_STATE_GENERIC_READ);
			uint8_t* to = nullptr;
			OK(up[i]->Map(0, nullptr, reinterpret_cast<void**>(&to)));
			for (UINT y = 0; y < h; ++y)
				for (UINT x = 0; x < w; ++x)
				{
					const float down = ((static_cast<float>(y) + 0.5f) / static_cast<float>(h) * 2.0f - 1.0f) * 0.57735f;
					const float floor = down > 0.0f ? 1.0f / down : 1e9f, z = (std::min)(floor, 4.0f);
					const bool sky = down < -0.25f, wall = z >= 4.0f;
					if (i == 0)
					{
						const uint16_t one = 0x3C00u, half = 0x3800u, none = 0u;
						const uint16_t c[4] = { static_cast<uint16_t>(sky ? none : wall ? one : half), static_cast<uint16_t>(sky || wall ? none : half), static_cast<uint16_t>(sky || wall ? none : half), one };
						std::memcpy(to + size_t{ y } * wide[0] + size_t{ x } * 8u, c, 8);
					}
					else
						reinterpret_cast<float*>(to + size_t{ y } * wide[1])[x] = sky ? 0.0f : kNear / z;
				}
			up[i]->Unmap(0, nullptr);
			D3D12_TEXTURE_COPY_LOCATION a{}, b{};
			a.pResource = i == 0 ? color.Get() : depth.Get();
			b.pResource = up[i].Get();
			b.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
			b.PlacedFootprint.Footprint = { i == 0 ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R32_FLOAT, w, h, 1, wide[i] };
			g.list->CopyTextureRegion(&a, 0, 0, 0, &b, nullptr);
		}
		g.Move(color.Get(), D3D12_RESOURCE_STATE_COPY_DEST, gUnreal ? D3D12_RESOURCE_STATE_RENDER_TARGET : kRead);
		if (!gWrong)
			g.Move(depth.Get(), D3D12_RESOURCE_STATE_COPY_DEST, kRead);
		gPitch = wide[0];
		gDown = g.Make(D3D12_HEAP_TYPE_READBACK, DXGI_FORMAT_UNKNOWN, wide[0] * h, 1, D3D12_RESOURCE_STATE_COPY_DEST);
		g.Run();
	}
};

float Half(uint16_t v)
{
	const int e = (v >> 10) & 31, m = v & 1023;
	const float f = e ? std::ldexp(static_cast<float>(m + 1024), e - 25) : std::ldexp(static_cast<float>(m), -24);
	return (v & 0x8000) ? -f : f;
}
struct Color
{
	float r, g, b;
};
Color At(UINT x, UINT y)
{
	const uint8_t* data = nullptr;
	OK(gDown->Map(0, nullptr, reinterpret_cast<void**>(const_cast<uint8_t**>(&data))));
	uint16_t c[4];
	std::memcpy(c, data + size_t{ y } * gPitch + size_t{ x } * 8u, 8);
	gDown->Unmap(0, nullptr);
	return { Half(c[0]), Half(c[1]), Half(c[2]) };
}
} // namespace

// ---- What OptiScaler has
extern "C" __declspec(dllexport) NGXResult __cdecl NVSDK_NGX_D3D12_CreateFeature(ID3D12GraphicsCommandList*, uint32_t, NGXParameter*, NGXHandle** out)
{
	static uint32_t id = 0u;
	*out = new NGXHandle{ ++id };
	return NGX_SUCCESS;
}
extern "C" __declspec(dllexport) NGXResult __cdecl NVSDK_NGX_D3D12_ReleaseFeature(NGXHandle* handle)
{
	delete handle;
	return NGX_SUCCESS;
}
extern "C" __declspec(dllexport) NGXResult __cdecl NVSDK_NGX_D3D12_EvaluateFeature(ID3D12GraphicsCommandList* list, const NGXHandle*, NGXParameter* p, void*)
{
	++gCame.calls;
	gCame.color = nullptr;
	p->Get("Color", &gCame.color);
	gCame.desc = gCame.color->GetDesc();
	const auto was = gUnreal ? D3D12_RESOURCE_STATE_RENDER_TARGET : kRead;
	if (gUnreal) // as its upscalers do before they read them, and back
		g.Move(gCame.color, was, kRead);
	g.Move(gCame.color, kRead, D3D12_RESOURCE_STATE_COPY_SOURCE);
	D3D12_TEXTURE_COPY_LOCATION a{}, b{};
	a.pResource = gDown.Get();
	a.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
	a.PlacedFootprint.Footprint = { gCame.desc.Format, static_cast<UINT>(gCame.desc.Width), gCame.desc.Height, 1, gPitch };
	b.pResource = gCame.color;
	list->CopyTextureRegion(&a, 0, 0, 0, &b, nullptr);
	g.Move(gCame.color, D3D12_RESOURCE_STATE_COPY_SOURCE, was);
	return NGX_SUCCESS;
}

// Whose Direct3D 12 and debug layer it is
void Whose()
{
	for (const wchar_t* const name : { L"D3D12Core.dll", L"d3d12SDKLayers.dll" })
	{
		wchar_t path[MAX_PATH]{};
		const HMODULE module = GetModuleHandleW(name);
		if (module)
			GetModuleFileNameW(module, path, MAX_PATH);
		std::printf("  %ls: %ls\n", name, module ? path : L"not there");
	}
}

int main(int argc, char** argv)
{
	namespace route = xemfg_ssgi::route;
	g.Start(true);
	Whose();
	// As a game finds them, so that the calls aren't made to anything else
	const HMODULE self = GetModuleHandleW(nullptr);
	const auto create = reinterpret_cast<decltype(&NVSDK_NGX_D3D12_CreateFeature)>(GetProcAddress(self, "NVSDK_NGX_D3D12_CreateFeature"));
	const auto evaluate = reinterpret_cast<decltype(&NVSDK_NGX_D3D12_EvaluateFeature)>(GetProcAddress(self, "NVSDK_NGX_D3D12_EvaluateFeature"));
	const auto release = reinterpret_cast<decltype(&NVSDK_NGX_D3D12_ReleaseFeature)>(GetProcAddress(self, "NVSDK_NGX_D3D12_ReleaseFeature"));
	xemfg_ssgi::Choice c;
	Check("OptiScaler's calls are followed", route::Start(reinterpret_cast<const void*>(&NVSDK_NGX_D3D12_EvaluateFeature), [](bool, const std::string& t) { std::printf("  %s\n", t.c_str()); }),
		route::Read().why);

	const auto start = [&](const Game& game, uint32_t feature, Parameters& p) {
		p.Set("Width", game.w);
		p.Set("Height", game.h);
		p.Set("OutWidth", game.w * 2u);
		p.Set("OutHeight", game.h * 2u);
		p.Set("DLSS.Feature.Create.Flags", 1u | 2u | 8u);
		p.Set("Color", game.color.Get());
		p.Set("Depth", game.depth.Get());
		p.Set("MotionVectors", game.motion.Get());
		p.Set("MV.Scale.X", 1.0f);
		p.Set("MV.Scale.Y", 1.0f);
		NGXHandle* handle = nullptr;
		create(g.list.Get(), feature, &p, &handle);
		return handle;
	};
	const auto run = [&](const NGXHandle* handle, Parameters& p, int frames) {
		for (int i = 0; i < frames; ++i)
		{
			evaluate(g.list.Get(), handle, &p, nullptr);
			g.Run();
		}
	};
	const auto mine = [](const Parameters& p) { ID3D12Resource* r = nullptr; p.Get("Color", &r); return r; };
	const auto lit = [&](const char* what, const Game& game, const Parameters& p) {
		const D3D12_RESOURCE_DESC is = game.color->GetDesc();
		const Color ground = At(game.w / 2u, game.h / 2u + game.h / 3u), sky = At(game.w / 2u, 1u);
		char text[160];
		std::snprintf(text, sizeof(text), "the floor before the wall is %.3f %.3f %.3f, the sky %.3f", ground.r, ground.g, ground.b, sky.r);
		Check(what, gCame.color != game.color.Get() && gCame.desc.Width == is.Width && gCame.desc.Height == is.Height && gCame.desc.Format == is.Format &&
			mine(p) == game.color.Get() && ground.r > ground.g * 1.02f && ground.g < 0.5f && ground.g > 0.2f && sky.r == 0.0f && route::Read().why.empty(), text);
	};
	const auto own = [&](const char* what, const Game& game) { Check(what, gCame.color == game.color.Get(), route::Read().why); };

	if (argc > 1 && std::strcmp(argv[1], "wrong") == 0)
	{
		c.on = true;
		c.light = 200;
		route::choice = c.Pack();
		for (const bool wrong : { false, true })
		{
			gWrong = wrong;
			const Game game(320u, 180u);
			game.depth->SetName(L"The game's depth");
			Parameters p;
			NGXHandle* const handle = start(game, 1u, p);
			run(handle, p, 3);
			const size_t all = g.Errors(wrong), depth = g.Errors(false, "The game's depth");
			const std::string text = std::to_string(all) + " errors, " + std::to_string(depth) + " of them about the depth";
			if (wrong)
				Check("a depth in the wrong state is found, and nothing else", g.says && depth != 0u && all == depth, text);
			else
				Check("a depth in the right state is no error", g.says && all == 0u, text);
			release(handle);
		}
		std::printf("== %d failed\n", gFailed);
		std::fflush(stdout);
		std::_Exit(gFailed ? 1 : 0);
	}

	{
		const Game game(320u, 180u);
		Parameters p;
		NGXHandle* const handle = start(game, 1u, p);
		run(handle, p, 1);
		own("off, the upscaler gets the game's picture", game);
		c.on = true;
		c.light = 200;
		route::choice = c.Pack();
		run(handle, p, 20);
		lit("on, it gets the one with the light, and the game keeps its own", game, p);
		xemfg_ssgi::Choice only;
		only.mirrors = true;
		route::choice = only.Pack();
		run(handle, p, 2);
		{
			const Color ground = At(game.w / 2u, game.h / 2u + game.h / 4u + 4u), high = At(game.w / 2u, game.h / 2u);
			char text[160];
			std::snprintf(text, sizeof(text), "the floor before the wall is %.3f %.3f %.3f, the wall %.3f", ground.r, ground.g, ground.b, high.r);
			Check("the reflections alone: the wall's red is on the floor", gCame.color != game.color.Get() && ground.r > ground.g + 0.02f && ground.g < 0.499f && high.r == 1.0f, text);
		}
		route::choice = c.Pack();
		p.Set("DLSS.Render.Subrect.Dimensions.Width", 256u);
		p.Set("DLSS.Render.Subrect.Dimensions.Height", 144u);
		run(handle, p, 3);
		Check("a smaller picture in the same texture has it as well", gCame.color != game.color.Get() && route::Read().why.empty() && route::Read().width == 256u, route::Read().why);
		p.Set("DLSS.Render.Subrect.Dimensions.Width", 320u);
		p.Set("DLSS.Render.Subrect.Dimensions.Height", 180u);
		p.Set("DLSS.Input.Color.Subrect.Base.X", 8u);
		run(handle, p, 1);
		own("a picture from somewhere else in its texture is left alone", game);
		p.Set("DLSS.Input.Color.Subrect.Base.X", 0u);

		Parameters rr;
		NGXHandle* const other = start(game, 13u, rr);
		run(other, rr, 1);
		own("ray reconstruction is left alone", game);

		// The next size, and the calls for the one before don't end at once
		const Game larger(400u, 226u);
		Parameters q;
		NGXHandle* const next = start(larger, 1u, q);
		run(next, q, 40);
		lit("in another size as well", larger, q);
		NGXHandle gone{ handle->Id };
		release(handle);
		release(other);
		release(next);
		const Game again(320u, 180u);
		p.Set("Color", again.color.Get());
		run(&gone, p, 1);
		own("an upscaler that is gone gets none", again);
	}
	{
		gUnreal = true;
		route::states = 2;
		const Game game(320u, 180u);
		Parameters p;
		NGXHandle* const handle = start(game, 1u, p);
		run(handle, p, 20);
		lit("an Unreal game's textures, in the states it leaves them in", game, p);
		Check("and it says so", route::Read().unreal && route::Read().width == 320u, "");
		release(handle);
	}
	const size_t errors = g.Errors(true);
	Check("Direct3D is used as it has to be", g.says && errors == 0u, std::to_string(errors) + (g.says ? " errors" : " errors, and there is no debug layer"));
	std::printf("== %d failed\n", gFailed);
	std::fflush(stdout);
	std::_Exit(gFailed ? 1 : 0); // the light that was made is never let go of
}
