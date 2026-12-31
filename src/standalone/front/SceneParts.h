#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// What Scene.cpp and UnityBridge.cpp both need: a clock, fences, textures that two devices see, and what the ini says about super resolution.

#include "Front.h"
#include "Upscaler.h"
#include "../HostSettings.h"

#include <d3d12.h>
#include <wrl/client.h>

#include <algorithm>

namespace xemfg_standalone
{

using CreateDeviceFn = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
CreateDeviceFn PlainCreateDevice() noexcept; // D3D12CreateDevice past the scene feed's hook: for a device that isn't the game's

inline double Milliseconds() noexcept
{
	static const double toMs = [] { LARGE_INTEGER f{}; QueryPerformanceFrequency(&f); return 1000.0 / static_cast<double>(f.QuadPart); }();
	LARGE_INTEGER t{};
	QueryPerformanceCounter(&t);
	return static_cast<double>(t.QuadPart) * toMs;
}

inline bool Reached(ID3D12Fence* fence, uint64_t value) noexcept { return !fence || value == 0u || fence->GetCompletedValue() >= value; }

// Never for long: the game waits with it
inline bool WaitFor(ID3D12Fence* fence, uint64_t value, DWORD ms) noexcept
{
	if (Reached(fence, value))
		return true;
	const HANDLE e = CreateEventW(nullptr, TRUE, FALSE, nullptr);
	if (e && SUCCEEDED(fence->SetEventOnCompletion(value, e)))
		WaitForSingleObject(e, ms);
	if (e)
		CloseHandle(e);
	return Reached(fence, value);
}

inline Microsoft::WRL::ComPtr<ID3D12Resource> SharedTexture(ID3D12Device* device, uint32_t width, uint32_t height, DXGI_FORMAT format, D3D12_RESOURCE_FLAGS flags, HRESULT& hr) noexcept
{
	D3D12_HEAP_PROPERTIES heap{};
	heap.Type = D3D12_HEAP_TYPE_DEFAULT;
	D3D12_RESOURCE_DESC d{};
	d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
	d.Width = width;
	d.Height = height;
	d.DepthOrArraySize = d.MipLevels = 1;
	d.Format = format;
	d.SampleDesc.Count = 1;
	d.Flags = D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS | flags;
	Microsoft::WRL::ComPtr<ID3D12Resource> r;
	hr = device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_SHARED, &d, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&r));
	return r;
}

// The menu writes them to the ini
inline Sr WantedSr() noexcept
{
	const std::wstring ini = Front::Get().Folder() + L"XeMFG-Standalone.ini";
	return static_cast<Sr>((std::min)(GetPrivateProfileIntW(L"Standalone", L"SuperResolution", 0, ini.c_str()), kSrs - 1u));
}
inline uint32_t WantedKind(Sr sr) noexcept // DLSS's network, or FSR's shaders
{
	if (sr == Sr::Fsr)
		return (std::min)(GetPrivateProfileIntW(L"Standalone", L"FsrShaders", 0, (Front::Get().Folder() + L"XeMFG-Standalone.ini").c_str()), kFsrShaders - 1u);
	return ClampedPreset(GetPrivateProfileIntW(L"Standalone", L"DlssPreset", 0, (Front::Get().Folder() + L"XeMFG-Standalone.ini").c_str()));
}

inline bool WantedInterface() noexcept
{
	return GetPrivateProfileIntW(L"Standalone", L"FindInterface", 0, (Front::Get().Folder() + L"XeMFG-Standalone.ini").c_str()) != 0;
}

inline SrExtras WantedExtras() noexcept
{
	const std::wstring ini = Front::Get().Folder() + L"XeMFG-Standalone.ini";
	const auto number = [&](const wchar_t* key, int value) { return static_cast<int>(GetPrivateProfileIntW(L"Standalone", key, value, ini.c_str())); };
	const xemfg_ssgi::Choice usual;
	const xemfg_ssgi::Choice light{ number(L"Ssgi", 0) != 0, number(L"SsgiLight", usual.light), number(L"SsgiShade", usual.shade), number(L"SsgiReach", usual.reach),
		number(L"SsgiQuality", usual.quality), number(L"SsgiShow", 0), number(L"Ssr", 0) != 0, number(L"SsrStrength", usual.strength), number(L"SsrBlur", usual.blur),
		number(L"SsgiRelief", usual.relief), number(L"SsgiNormals", 1) != 0,
		number(L"SsgiAway", usual.away), number(L"SsgiMost", usual.most), number(L"SsgiBright", 0) != 0 };
	return { number(L"SrTrails", 0) != 0, (std::min)(static_cast<uint32_t>(number(L"SrSteady", 0)), 100u), light.Clamped(), number(L"SrClean", 1) != 0 };
}
inline bool WantedTextures() noexcept
{
	return GetPrivateProfileIntW(L"Standalone", L"SharperTextures", 0, (Front::Get().Folder() + L"XeMFG-Standalone.ini").c_str()) != 0;
}

inline uint32_t WantedSharpness() noexcept
{
	return (std::min)(GetPrivateProfileIntW(L"Standalone", L"SrSharpness", 0, (Front::Get().Folder() + L"XeMFG-Standalone.ini").c_str()), 100u);
}

} // namespace xemfg_standalone
