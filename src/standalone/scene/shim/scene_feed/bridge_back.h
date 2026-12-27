// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// The feed's presentation chain isn't here: only its log
#include "single_module.h"
#include <cstdarg>
#include <cwchar>
#include <iterator>
namespace scene_feed::bridge
{
inline void Log(const wchar_t* format, ...) noexcept
{
	wchar_t text[1024] = L"SCENEFEED_LIVE vulkan ";
	const size_t at = std::wcslen(text);
	va_list args;
	va_start(args, format);
	std::vswprintf(text + at, std::size(text) - at, format, args);
	va_end(args);
	single_module::Log(text);
}
}
