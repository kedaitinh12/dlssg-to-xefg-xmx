// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <atomic>

// Colors over what Cleaner UI takes for interface (MfgPort/InterfaceShown.hlsl, and vulkan/shaders/xefg_interface_shown.comp for Vulkan). For this session only, and nothing runs while it's off
namespace InterfaceShown
{
	inline std::atomic_bool gOn{ false };
}
