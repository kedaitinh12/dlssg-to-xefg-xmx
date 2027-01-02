// SPDX-License-Identifier: GPL-3.0-or-later
//
// How the constants lie in memory is from Streamline's public headers, sl_struct.h and sl_consts.h (MIT, Copyright (c) 2022-2023 NVIDIA CORPORATION)
#include "StreamlineCamera.h"

#include "../Log.h"
#include "../Util.h"

#include <MinHook.h>
#include <Windows.h>

#include <atomic>
#include <cstddef>
#include <cstring>
#include <iterator>
#include <mutex>

namespace rr
{
namespace
{
struct Constants // sl::Constants, version 1 and later ones
{
	void* next;
	uint32_t kind[4];
	size_t version;
	float viewToClip[16], clipToView[16], clipToLens[16], clipToBefore[16], beforeToClip[16];
	float jitter[2], motionScale[2], pinhole[2];
	float place[3], up[3], right[3], forward[3];
	float nearPlane, farPlane, fov, aspect, noMotion;
	char depthInverted, cameraInMotion, motion3D, reset, orthographic, dilated, jittered; // 0, 1 or 2: not given
};
static_assert(offsetof(Constants, viewToClip) == 32u && offsetof(Constants, jitter) == 352u && offsetof(Constants, place) == 376u && offsetof(Constants, nearPlane) == 424u &&
	offsetof(Constants, aspect) == 436u && offsetof(Constants, orthographic) == 448u);
// {DCD35AD7-4E4A-4BAD-A90C-E0C49EB23AFE}. Streamline 1 has others, without this in front
constexpr uint32_t kKind[4] = { 0xDCD35AD7u, 0x4BAD4E4Au, 0xC4E00CA9u, 0xFE3AB29Eu };

constexpr uint64_t kOld = 1000u; // ms, after which what was said isn't of this picture any more

struct Heard
{
	uint64_t at = 0u; // ms
	ToldCamera camera;
};
std::mutex gMutex;
Heard gHeard[8]; // a game can be at the next picture with its thread while this one is drawn
uint32_t gNext = 0u;

// Three arguments, whatever they are in this version, and what it returns goes back as it is
using Set = uintptr_t(__cdecl*)(const void*, uintptr_t, uintptr_t);
std::atomic<Set> gSet{ nullptr };
uintptr_t __cdecl OnSet(const void* values, uintptr_t frame, uintptr_t viewport) noexcept
{
	if (const auto* const c = static_cast<const Constants*>(values); c && std::memcmp(c->kind, kKind, sizeof(kKind)) == 0)
	{
		Heard h;
		h.at = GetTickCount64();
		const auto take = [](auto& to, const auto& from) {
			static_assert(sizeof(to) == sizeof(from));
			std::memcpy(&to, &from, sizeof(to));
		};
		take(h.camera.viewToClip, c->viewToClip);
		take(h.camera.place, c->place);
		take(h.camera.up, c->up);
		take(h.camera.right, c->right);
		take(h.camera.forward, c->forward);
		take(h.camera.jitter, c->jitter);
		h.camera.nearPlane = c->nearPlane;
		h.camera.farPlane = c->farPlane;
		h.camera.fov = c->fov;
		h.camera.aspect = c->aspect;
		h.camera.flat = c->orthographic == 1;
		const std::lock_guard lock(gMutex);
		gHeard[gNext++ % std::size(gHeard)] = h;
	}
	return gSet.load(std::memory_order_acquire)(values, frame, viewport);
}

// Cheap while the dll isn't there, which may come later than ray reconstruction
void Listen() noexcept
{
	static std::atomic<int> state{ 0 }; // 1: it listens, or it can't
	if (state.load(std::memory_order_acquire))
		return;
	const HMODULE dll = GetModuleHandleW(L"sl.interposer.dll");
	if (!dll)
		return;
	static std::mutex once;
	const std::lock_guard lock(once);
	if (state.load(std::memory_order_acquire))
		return;
	void* const target = reinterpret_cast<void*>(GetProcAddress(dll, "slSetConstants"));
	void* original = nullptr;
	HMODULE pinned = nullptr;
	const MH_STATUS start = target ? MH_Initialize() : MH_UNKNOWN;
	bool ok = (start == MH_OK || start == MH_ERROR_ALREADY_INITIALIZED) &&
		GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN, reinterpret_cast<LPCWSTR>(dll), &pinned) &&
		MH_CreateHook(target, reinterpret_cast<void*>(&OnSet), &original) == MH_OK && original;
	if (ok)
	{
		PinThisModule();
		gSet.store(reinterpret_cast<Set>(original), std::memory_order_release); // before the first call can come through it
		ok = MH_EnableHook(target) == MH_OK;
	}
	state.store(1, std::memory_order_release);
	if (ok)
		Log::Info("Ray reconstruction: the game doesn't give its camera with the picture. What it tells Streamline is read from here on (slSetConstants)");
	else
		Log::Warn("Ray reconstruction: the game doesn't give its camera with the picture, and what it tells Streamline can't be read ({})",
			target ? "slSetConstants can't be hooked" : "sl.interposer.dll has no slSetConstants");
}

// Streamline hands the jitter that it was told on to the picture, so the one with the same is this picture's. Else the last one
bool Hear(float jitterX, float jitterY, ToldCamera& to) noexcept
{
	const uint64_t now = GetTickCount64();
	const std::lock_guard lock(gMutex);
	const Heard* best = nullptr;
	for (uint32_t back = 1u; back <= std::size(gHeard) && back <= gNext; ++back)
	{
		const Heard& h = gHeard[(gNext - back) % std::size(gHeard)];
		if (now - h.at > kOld)
			break;
		if (!best)
			best = &h;
		if (h.camera.jitter[0] == jitterX && h.camera.jitter[1] == jitterY)
		{
			best = &h;
			break;
		}
	}
	if (best)
		to = best->camera;
	return best != nullptr;
}
} // namespace

FoundCamera CameraOfPicture(const NGXParameter& p, bool inverted, uint32_t width, uint32_t height) noexcept
{
	const auto given = [&](const char* name) -> const float* {
		void* at = nullptr;
		return p.Get(name, &at) == NGX_SUCCESS ? static_cast<const float*>(at) : nullptr;
	};
	const float *const view = given("WorldToViewMatrix"), *const clip = given("ViewToClipMatrix");
	ToldCamera told;
	bool heard = false;
	if (!IsEnough(view, clip))
	{
		Listen();
		heard = Hear(p.GetOr<float>("Jitter.Offset.X", 0.0f), p.GetOr<float>("Jitter.Offset.Y", 0.0f), told);
	}
	return FindCamera(view, clip, heard ? &told : nullptr, inverted, height ? static_cast<double>(width) / height : 0.0);
}

} // namespace rr
