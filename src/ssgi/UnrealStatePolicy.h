#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
// D3D12 resource-state inference for Unreal Engine titles under OptiScaler plugins
// (OptiScaler does not forward its internal per-game state table to external plugins).
// Which games keep theirs readable is what OptiScaler has in misc/Quirks.h (GPL-3.0): DontUseUnrealColorBarriers and DontUseUnrealMVBarriers.
//
// Pure C++20 with zero Windows/D3D12 header dependencies so it compiles and tests
// cleanly on both Windows and Linux.

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace UnrealStatePolicy
{
// Mirrors the relevant D3D12_RESOURCE_FLAGS and D3D12_RESOURCE_STATES bit values.
inline constexpr uint32_t kFlagAllowRenderTarget = 0x1u;    // D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
inline constexpr uint32_t kFlagAllowUnorderedAccess = 0x4u; // D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS

inline constexpr uint32_t kStateRenderTarget = 0x4u;          // D3D12_RESOURCE_STATE_RENDER_TARGET
inline constexpr uint32_t kStateUnorderedAccess = 0x8u;       // D3D12_RESOURCE_STATE_UNORDERED_ACCESS
inline constexpr uint32_t kStateNonPixelShaderResource = 0x40u; // D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE

inline constexpr wchar_t ToLowerAscii(wchar_t c) noexcept
{
	return (c >= L'A' && c <= L'Z') ? static_cast<wchar_t>(c + 32) : c;
}

inline constexpr bool EqualsIgnoreCase(std::wstring_view a, std::wstring_view b) noexcept
{
	if (a.size() != b.size())
		return false;
	for (size_t i = 0; i < a.size(); ++i)
	{
		if (ToLowerAscii(a[i]) != ToLowerAscii(b[i]))
			return false;
	}
	return true;
}

inline constexpr bool EndsWithIgnoreCase(std::wstring_view s, std::wstring_view suffix) noexcept
{
	if (s.size() < suffix.size())
		return false;
	return EqualsIgnoreCase(s.substr(s.size() - suffix.size()), suffix);
}

inline constexpr std::wstring_view BaseName(std::wstring_view path) noexcept
{
	size_t pos = std::wstring_view::npos;
	for (size_t i = path.size(); i-- > 0;)
	{
		if (path[i] == L'\\' || path[i] == L'/')
		{
			pos = i;
			break;
		}
	}
	return (pos == std::wstring_view::npos) ? path : path.substr(pos + 1);
}

// True for Unreal Engine executables that may not report NVSDK_NGX_ENGINE_TYPE_UNREAL to NGX.
inline constexpr bool IsUnrealExecutable(std::wstring_view exeOrPath) noexcept
{
	const std::wstring_view exe = BaseName(exeOrPath);
	if (exe.empty())
		return false;
	if (exe.size() > 19u && EndsWithIgnoreCase(exe, L"-Win64-Shipping.exe"))
		return true;
	if (exe.size() > 20u && EndsWithIgnoreCase(exe, L"-WinGDK-Shipping.exe"))
		return true;
	return EqualsIgnoreCase(exe, L"ff7rebirth_.exe");
}

// True for Unreal titles whose color (and usually motion vector) inputs OptiScaler leaves in
// NON_PIXEL_SHADER_RESOURCE rather than RENDER_TARGET / UNORDERED_ACCESS.
// Note: Avowed keeps color readable (SRV) while leaving motion vectors in UAV.
inline constexpr bool KeepsInputReadable(std::wstring_view exeOrPath, bool isMotion) noexcept
{
	const std::wstring_view exe = BaseName(exeOrPath);
	if (exe.empty())
		return false;

	constexpr std::wstring_view kPrefixes[] = {
		L"returnal",
		L"hellbladegame",
		L"outriders",
		L"medium",
		L"sackboy",
		L"pumpkinjack",
		L"dungeonhaven",
		L"pal7",
		L"avowed",
	};

	for (std::wstring_view prefix : kPrefixes)
	{
		if (exe.size() > prefix.size() && EqualsIgnoreCase(exe.substr(0, prefix.size()), prefix))
		{
			const std::wstring_view tail = exe.substr(prefix.size());
			if (EqualsIgnoreCase(tail, L"-win64-shipping.exe") || EqualsIgnoreCase(tail, L"-wingdk-shipping.exe"))
				return !isMotion || !EqualsIgnoreCase(prefix, L"avowed");
		}
	}
	return EqualsIgnoreCase(exe, L"observersystemredux.exe");
}

// Infers the safe D3D12 resource state for an Unreal Engine DLSS input texture.
// If the resource lacks ALLOW_RENDER_TARGET (for color) or ALLOW_UNORDERED_ACCESS (for motion),
// issuing a barrier from that state causes ID3D12GraphicsCommandList::Close() to fail with
// E_INVALIDARG, so this always falls back to NON_PIXEL_SHADER_RESOURCE.
inline constexpr uint32_t InferInputState(
	std::wstring_view exeOrPath,
	uint32_t resourceFlags,
	bool isMotion) noexcept
{
	const uint32_t requiredFlag = isMotion ? kFlagAllowUnorderedAccess : kFlagAllowRenderTarget;
	if ((resourceFlags & requiredFlag) == 0u || KeepsInputReadable(exeOrPath, isMotion))
		return kStateNonPixelShaderResource;
	return isMotion ? kStateUnorderedAccess : kStateRenderTarget;
}
} // namespace UnrealStatePolicy
