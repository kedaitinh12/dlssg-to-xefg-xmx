#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// What the ray reconstructions in this folder share: where the player's dlls are, and reading what the game gives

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
// Beside this mod's dll, up to three folders above it, where OptiScaler's is, and beside the game
inline std::vector<std::filesystem::path> PlayersFolders()
{
	std::vector<std::filesystem::path> folders;
	HMODULE self = nullptr;
	wchar_t path[MAX_PATH]{};
	if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, reinterpret_cast<LPCWSTR>(&PlayersFolders), &self) &&
		GetModuleFileNameW(self, path, MAX_PATH) - 1u < MAX_PATH - 1u)
	{
		std::filesystem::path folder = std::filesystem::path(path).parent_path();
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

inline ID3D12Resource* Resource(const NGXParameter& p, const char* name) noexcept
{
	ID3D12Resource* r = nullptr;
	return p.Get(name, &r) == NGX_SUCCESS ? r : nullptr;
}
inline float Finite(float v, float instead) noexcept { return std::isfinite(v) ? v : instead; }
} // namespace rr
