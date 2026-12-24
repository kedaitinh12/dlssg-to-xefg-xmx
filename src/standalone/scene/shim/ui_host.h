// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// The scene feed's settings are the section [SceneFeed] of XeMFG-Standalone.ini. ReadOnOff is MFG-Unlocker's (dashdogy, MIT), and so are the
// defaults but for three: the game's picture stays as the game draws it, and the camera isn't searched for in the picture where the game has
// no motion vectors, because the host has the optical flow for that
#include <Windows.h>
#include <iterator>
#include <string>
namespace standalone_ui
{
std::wstring SettingsPath(const char*);
template <class Setting>
Setting ReadOnOff(const wchar_t* section, const wchar_t* key, const wchar_t* path, Setting missing) noexcept
{
	if (!_wcsicmp(key, L"GameMotionBlur") || !_wcsicmp(key, L"GameTaa"))
		missing = Setting::eOn;
	if (!_wcsicmp(key, L"PictureCamera"))
		missing = Setting::eOff;
	if (!path || !*path)
		return missing;
	wchar_t value[16]{};
	const DWORD count = GetPrivateProfileStringW(section, key, L"", value, static_cast<DWORD>(std::size(value)), path);
	if (!count)
		return missing;
	for (const wchar_t* on : { L"1", L"true", L"on" })
		if (!_wcsicmp(value, on))
			return Setting::eOn;
	for (const wchar_t* off : { L"0", L"false", L"off" })
		if (!_wcsicmp(value, off))
			return Setting::eOff;
	return Setting::eInvalid;
}
}
