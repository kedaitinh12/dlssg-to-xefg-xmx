#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// NVIDIA's DLSS Super Resolution and Ray Reconstruction in a game that has them: a newer nvngx_dlss.dll or nvngx_dlssd.dll that the player put
// beside this dll is loaded instead of the game's, and the preset can be picked, also while the game runs (dlss_sr.h). NVIDIA's own runtime,
// _nvngx.dll, has to be there, so nothing of this does anything with another card. Off until it is chosen, and nothing is hooked before that.

#include "dlss_sr.h"

#include <Windows.h>

#include <cstdint>
#include <filesystem>
#include <string>

namespace NvDlss
{
	struct Choice
	{
		bool on = false;
		bool ownDlls = true; // the player's, where they are newer
		uint32_t sr = 0u;    // 0: the game's preset. 10 to 13: J to M
		uint32_t rr = 0u;    // 0: the game's. 4 to 6: D to F
	};

	using LogFn = void (*)(bool warning, const std::string& text);

	// Once, early and outside DllMain: where the player's dlls are
	void Start(const std::filesystem::path& folder, LogFn log) noexcept;
	// At any time. The dll is picked when the game starts DLSS, so another choice of it comes with the next start of the game
	void Choose(const Choice& choice) noexcept;

	// From the hook of LoadLibraryExW (AmdLinAlgUnlock.h): what to load instead of path, empty for path itself. And what came of it
	std::wstring Instead(const wchar_t* path) noexcept;
	void Loaded(const wchar_t* path, HMODULE module) noexcept;

	// What a path is: 0 Super Resolution's dll, 1 Ray Reconstruction's, -1 neither. The driver keeps newer ones than a game's as .bin files
	int KindOf(const wchar_t* path) noexcept;

	struct Dll
	{
		std::string running; // the version, empty while none is loaded
		bool ours = false;   // it's the player's
		std::string own;     // the version of the player's, empty without one
		std::string why;     // why the player's isn't taken, or wasn't
	};
	struct State
	{
		bool runtime = false; // _nvngx.dll is there and hooked
		std::string problem;  // what couldn't be hooked
		Dll dll[2];
		dlss_sr::Snapshot features;
	};
	State Read();

	namespace testing
	{
		// The player's dll without NVIDIA's signature, for the test's own
		void AcceptAnySigner(bool accept) noexcept;
	}
} // namespace NvDlss
