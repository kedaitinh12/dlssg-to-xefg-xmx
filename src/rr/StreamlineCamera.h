#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Listens to what a game tells Streamline of its camera, for the games that don't give it with the picture (RrCamera.h). slSetConstants of sl.interposer.dll
// is hooked only once such a game is there. Nothing in here needs a graphics API.

#include "RrCamera.h"

#include "../NGX.h"

namespace rr
{

// The camera of the picture that p describes. inverted: 1 is near in its depth. width, height: of the picture
FoundCamera CameraOfPicture(const NGXParameter& p, bool inverted, uint32_t width, uint32_t height) noexcept;

} // namespace rr
