// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// Import tables stay as they are here
#include <Windows.h>
namespace caller_scoped_import
{
inline bool Eligible(HMODULE, void**, void*, const char*) noexcept { return false; }
inline bool Prepare(HMODULE, void**, void*, void*, const char*, void*&) noexcept { return false; }
inline bool Activate(void*, void*) noexcept { return false; }
inline bool Deactivate(void*, void*) noexcept { return false; }
}
