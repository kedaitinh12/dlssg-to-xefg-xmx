// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#if __has_include(<vulkan/vulkan.h>)
#include "../../../../../third_party/scene_feed/scene_feed/vulkan_observer.h"
#else
#include <cstdint>
namespace scene_feed::vulkan_observer
{
inline void SetJitter(bool) noexcept {}
inline void MotionJudged(uint64_t, bool) noexcept {}
}
#endif
