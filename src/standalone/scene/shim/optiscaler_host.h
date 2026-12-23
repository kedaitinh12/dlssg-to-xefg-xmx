// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// The feed hands its frames to an OptiScaler that has picked it as its input (optiscaler_plugin.h). Here that is the standalone.
#include <Windows.h>
#include <string>
namespace optiscaler_host
{
enum class Route : unsigned { None = 0, Proxy = 1, Plugin = 2, Late = 3 };
// Beside an OptiScaler the calls that a game makes to its own upscaler are left alone, here they are wanted: game_inputs.cpp is compiled with
// XEMFG_READ_GAME_INPUTS. One answer for each file, so it has a name of its own there
namespace
{
#ifdef XEMFG_READ_GAME_INPUTS
[[maybe_unused]] inline bool Detected() noexcept { return false; }
#else
[[maybe_unused]] inline bool Detected() noexcept { return true; }
#endif
}
inline Route CurrentRoute() noexcept { return Route::Plugin; }
inline bool PluginFgInputSelected(const wchar_t*) noexcept { return true; }
inline std::wstring ReadFrameGenSetting(const wchar_t*) noexcept { return {}; }
// One string of a loaded module's version resource, read from the mapped image
bool ReadVersionString(HMODULE module, const wchar_t* name, wchar_t* text, size_t count) noexcept;
}
