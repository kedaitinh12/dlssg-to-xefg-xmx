// SPDX-License-Identifier: GPL-3.0-or-later
//
// Two dlls for nv_dlss_test.cpp. With FAKE_RUNTIME: _nvngx.dll, which loads the dll of a feature from the folder in FAKE_NGX_GAME when a game makes
// the first one, as NVIDIA's runtime does. Without: nvngx_dlss.dll or nvngx_dlssd.dll, whose version is the resource's (fake_ngx.rc).

#include "fake_ngx.h"

#include "../../src/NGX.h"

#include <Windows.h>

#include <set>
#include <string>

#ifdef FAKE_RUNTIME
namespace
{
FakeRuntime gState;
std::set<FakeHandle*> gLive;
FakePresetFn gPreset[2]{};
uint32_t gNext = 1u;

NGXResult Create(uint32_t api, uint32_t feature, const NGXParameter* parameters, FakeHandle** handle)
{
	const uint32_t kind = feature == 1u ? 0u : feature == 13u ? 1u : 2u;
	if (kind < 2u && !gPreset[kind])
	{
		wchar_t folder[400]{};
		GetEnvironmentVariableW(L"FAKE_NGX_GAME", folder, 400u);
		const std::wstring path = std::wstring(folder) + (kind == 0u ? L"\\nvngx_dlss.dll" : L"\\nvngx_dlssd.dll");
		const HMODULE module = LoadLibraryW(path.c_str());
		if (!module || !GetProcAddress(module, "NVSDK_NGX_GetSnippetVersion"))
			return NGX_FAIL_FEATURE_NOT_FOUND;
		GetModuleFileNameW(module, gState.snippet[kind], 512u);
		gPreset[kind] = reinterpret_cast<FakePresetFn>(GetProcAddress(module, "FakePreset"));
	}
	FakeHandle* const made = new FakeHandle{ gNext++, kind, kind < 2u ? gPreset[kind](parameters, kind) : 0u, api };
	gLive.insert(made);
	++gState.created;
	*handle = made;
	return NGX_SUCCESS;
}
NGXResult Evaluate(uint32_t api, const FakeHandle* handle)
{
	if (!gLive.count(const_cast<FakeHandle*>(handle)))
		return NGX_FAIL_FEATURE_NOT_FOUND;
	++gState.evaluated;
	gState.lastPreset = handle->preset;
	gState.lastKind = handle->kind;
	gState.lastId = handle->id;
	gState.lastApi = api;
	return handle->api == api ? NGX_SUCCESS : NGX_FAIL_INVALID_PARAMETER;
}
NGXResult Release(uint32_t api, FakeHandle* handle)
{
	if (!gLive.erase(handle) || handle->api != api)
	{
		++gState.wrongReleases;
		return NGX_FAIL_FEATURE_NOT_FOUND;
	}
	++gState.released;
	delete handle;
	return NGX_SUCCESS;
}
} // namespace

#define FAKE extern "C" __declspec(dllexport) NGXResult __cdecl
FAKE NVSDK_NGX_D3D12_CreateFeature(void*, uint32_t f, const NGXParameter* p, FakeHandle** h) { return Create(12u, f, p, h); }
FAKE NVSDK_NGX_D3D12_EvaluateFeature(void*, const FakeHandle* h, const NGXParameter*, void*) { return Evaluate(12u, h); }
FAKE NVSDK_NGX_D3D12_ReleaseFeature(FakeHandle* h) { return Release(12u, h); }
FAKE NVSDK_NGX_D3D11_CreateFeature(void*, uint32_t f, const NGXParameter* p, FakeHandle** h) { return Create(11u, f, p, h); }
FAKE NVSDK_NGX_D3D11_EvaluateFeature(void*, const FakeHandle* h, const NGXParameter*, void*) { return Evaluate(11u, h); }
FAKE NVSDK_NGX_D3D11_ReleaseFeature(FakeHandle* h) { return Release(11u, h); }
FAKE NVSDK_NGX_VULKAN_CreateFeature(void*, uint32_t f, const NGXParameter* p, FakeHandle** h) { return Create(1u, f, p, h); }
FAKE NVSDK_NGX_VULKAN_CreateFeature1(void* device, void*, uint32_t f, const NGXParameter* p, FakeHandle** h) { return device ? Create(1u, f, p, h) : NGX_FAIL_INVALID_PARAMETER; }
FAKE NVSDK_NGX_VULKAN_EvaluateFeature(void*, const FakeHandle* h, const NGXParameter*, void*) { return Evaluate(1u, h); }
FAKE NVSDK_NGX_VULKAN_ReleaseFeature(FakeHandle* h) { return Release(1u, h); }
extern "C" __declspec(dllexport) const FakeRuntime* __cdecl FakeRead() { return &gState; }

#else

extern "C" __declspec(dllexport) uint32_t __cdecl NVSDK_NGX_GetSnippetVersion() { return 1u; }
extern "C" __declspec(dllexport) uint32_t __cdecl FakePreset(const void* parameters, uint32_t kind)
{
	const auto* const p = static_cast<const NGXParameter*>(parameters);
	const int quality = p->GetOr("PerfQualityValue", 0);
	const char* const mode = quality == 0 ? "Performance" : quality == 1 ? "Balanced" : quality == 5 ? "DLAA" : "Quality";
	const std::string key = std::string(kind == 0u ? "DLSS" : "RayReconstruction") + ".Hint.Render.Preset." + mode;
	const uint32_t whole = p->GetOr(key.c_str(), 0u);
	return whole != 0u ? whole : static_cast<uint32_t>(p->GetOr(key.c_str(), 0));
}
#endif
