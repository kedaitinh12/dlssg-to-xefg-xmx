// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "game_inputs/game_inputs.h"
#if __has_include(<vulkan/vulkan.h>)
#include "../../../../../third_party/scene_feed/scene_feed/vulkan_game_inputs.h"
#else
namespace scene_feed::vulkan_inputs
{
inline void OnDlssEvaluate(void*, const NVSDK_NGX_Parameter*) noexcept {}
inline void OnCall(const game_inputs::CallVk&) noexcept {}
}
#endif
