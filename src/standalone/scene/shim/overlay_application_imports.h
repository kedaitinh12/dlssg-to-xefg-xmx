// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <Windows.h>
namespace single_overlay::application_imports
{
inline bool Armed(HMODULE) noexcept { return true; }
}
