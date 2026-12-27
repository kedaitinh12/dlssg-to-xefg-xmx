#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// What the fake dlls of fake_ngx.cpp tell nv_dlss_test.cpp. Nothing of NVIDIA's is in them: they only have the names of its functions, take a
// preset out of the parameters as its dlls do, and count.

#include <cstdint>

struct FakeHandle
{
	uint32_t id;     // what a game sees of it
	uint32_t kind;   // 0 Super Resolution, 1 Ray Reconstruction, 2 frame generation
	uint32_t preset; // that it was made with
	uint32_t api;    // 11, 12, or 1 for Vulkan
};

struct FakeRuntime
{
	int created = 0, released = 0, wrongReleases = 0, evaluated = 0;
	uint32_t lastPreset = 0u, lastKind = 0u, lastId = 0u, lastApi = 0u; // of the feature that was evaluated last
	wchar_t snippet[2][512]{};                                          // the dll that was loaded for each kind
};
using FakeReadFn = const FakeRuntime*(__cdecl*)();
using FakePresetFn = uint32_t(__cdecl*)(const void* parameters, uint32_t kind);
