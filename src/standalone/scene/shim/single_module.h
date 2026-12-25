// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// The scene feed's log and module helpers (Scene.cpp).
#include <Windows.h>
namespace single_module
{
HMODULE Self() noexcept;
HMODULE LoadSystemModule(const wchar_t* basename) noexcept; // System32's, never one beside the game
void Log(const wchar_t* text) noexcept;
}
