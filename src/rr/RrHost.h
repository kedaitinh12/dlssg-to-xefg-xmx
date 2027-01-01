#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// What the ray reconstructions in this folder share: where the player's dlls are, and reading what the game gives

#include "../ChoiceTrial.h"
#include "../NGX.h"

#include <Windows.h>
#include <d3d12.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <vector>

namespace rr
{
// In the folder rr beside this mod's dll, beside that dll, up to three folders above it, where OptiScaler's is, and beside the game.
// rr is the place for them: OptiScaler takes the first dll in custom\<name>\dlssg for the mod, and AMD's names come before this one's
inline std::vector<std::filesystem::path> PlayersFolders()
{
	std::vector<std::filesystem::path> folders;
	HMODULE self = nullptr;
	wchar_t path[MAX_PATH]{};
	if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, reinterpret_cast<LPCWSTR>(&PlayersFolders), &self) &&
		GetModuleFileNameW(self, path, MAX_PATH) - 1u < MAX_PATH - 1u)
	{
		std::filesystem::path folder = std::filesystem::path(path).parent_path();
		folders.push_back(folder / L"rr");
		for (int i = 0; i < 4 && !folder.empty(); ++i, folder = folder.parent_path())
			folders.push_back(folder);
	}
	if (GetModuleFileNameW(nullptr, path, MAX_PATH) - 1u < MAX_PATH - 1u)
		folders.push_back(std::filesystem::path(path).parent_path());
	return folders;
}
inline std::filesystem::path Find(const wchar_t* file)
{
	std::error_code error;
	for (const auto& folder : PlayersFolders())
		if (std::filesystem::is_regular_file(folder / file, error))
			return folder / file;
	return {};
}

// A dll in the folder rr that ended the last game isn't used until the player picks it anew (ChoiceTrial.h)
enum : uint64_t { kTriedDenoiser = 1u, kTriedOpenRr = 2u };
inline constexpr char kEndedLast[] = "it ended the last game. Untick it here and tick it again to let it try once more";
inline choice_trial::Trial& Trial() noexcept
{
	static choice_trial::Trial& trial = []() noexcept -> choice_trial::Trial& {
		static choice_trial::Trial& made = *new choice_trial::Trial; // the process may end in a call
		try
		{
			uint64_t ended = 0u;
			made.Open(PlayersFolders().front(), ended);
		}
		catch (...)
		{
		}
		return made;
	}();
	return trial;
}
inline bool EndedLast(uint64_t which) noexcept { return Trial().Instead(which) != which; }
// From before one is made. It counts as not tried where it couldn't be
class Trying
{
public:
	explicit Trying(uint64_t which) noexcept { Trial().Begin(which); }
	~Trying()
	{
		if (!made)
			Trial().End();
	}
	Trying(const Trying&) = delete;
	Trying& operator=(const Trying&) = delete;
	bool made = false;
};

inline ID3D12Resource* Resource(const NGXParameter& p, const char* name) noexcept
{
	ID3D12Resource* r = nullptr;
	return p.Get(name, &r) == NGX_SUCCESS ? r : nullptr;
}
// What a shader reads a texture as
// One channel of whole numbers, which can't be read as a share
inline bool IsWhole(DXGI_FORMAT f) noexcept
{
	return f == DXGI_FORMAT_R8_UINT || f == DXGI_FORMAT_R8_SINT || f == DXGI_FORMAT_R16_UINT || f == DXGI_FORMAT_R16_SINT || f == DXGI_FORMAT_R32_UINT || f == DXGI_FORMAT_R32_SINT;
}
inline DXGI_FORMAT ReadAs(DXGI_FORMAT f) noexcept
{
	switch (f)
	{
	case DXGI_FORMAT_R32G8X24_TYPELESS:
	case DXGI_FORMAT_D32_FLOAT_S8X24_UINT: return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
	case DXGI_FORMAT_R24G8_TYPELESS:
	case DXGI_FORMAT_D24_UNORM_S8_UINT: return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
	case DXGI_FORMAT_D32_FLOAT:
	case DXGI_FORMAT_R32_TYPELESS: return DXGI_FORMAT_R32_FLOAT;
	case DXGI_FORMAT_D16_UNORM: return DXGI_FORMAT_R16_UNORM;
	case DXGI_FORMAT_R16_TYPELESS: return DXGI_FORMAT_R16_FLOAT;
	case DXGI_FORMAT_R8_TYPELESS: return DXGI_FORMAT_R8_UNORM;
	case DXGI_FORMAT_R8G8_TYPELESS: return DXGI_FORMAT_R8G8_UNORM;
	case DXGI_FORMAT_R16G16_TYPELESS: return DXGI_FORMAT_R16G16_FLOAT;
	case DXGI_FORMAT_R32G32_TYPELESS: return DXGI_FORMAT_R32G32_FLOAT;
	case DXGI_FORMAT_R8G8B8A8_TYPELESS:
	case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: return DXGI_FORMAT_R8G8B8A8_UNORM; // what is stored is linear
	case DXGI_FORMAT_B8G8R8A8_TYPELESS:
	case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: return DXGI_FORMAT_B8G8R8A8_UNORM;
	case DXGI_FORMAT_R10G10B10A2_TYPELESS: return DXGI_FORMAT_R10G10B10A2_UNORM;
	case DXGI_FORMAT_R16G16B16A16_TYPELESS: return DXGI_FORMAT_R16G16B16A16_FLOAT;
	case DXGI_FORMAT_R32G32B32A32_TYPELESS: return DXGI_FORMAT_R32G32B32A32_FLOAT;
	default: return f;
	}
}
// A texture that depth is drawn to has the hardware's depth in it, whatever the game says
inline bool HasHardwareDepth(ID3D12Resource* depth, int told) noexcept
{
	const D3D12_RESOURCE_DESC d = depth->GetDesc();
	if (d.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)
		return true;
	switch (d.Format)
	{
	case DXGI_FORMAT_R32G8X24_TYPELESS:
	case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
	case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
	case DXGI_FORMAT_D32_FLOAT:
	case DXGI_FORMAT_R24G8_TYPELESS:
	case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
	case DXGI_FORMAT_D24_UNORM_S8_UINT:
	case DXGI_FORMAT_D16_UNORM: return true;
	default: break;
	}
	return told >= 0 ? told != 0 : !(d.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS));
}
inline float Finite(float v, float instead) noexcept { return std::isfinite(v) ? v : instead; }
} // namespace rr
