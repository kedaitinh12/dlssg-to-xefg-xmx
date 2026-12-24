#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The standalone from outside the game, for the ones that a dll can't be put beside or that don't take one. Nothing is loaded into the game and
// nothing in it is hooked: Windows gives the picture of its window (Windows.Graphics.Capture), the host makes the frames between in this
// process, and they are shown on a window of this program's own, which lies over the game's and lets the mouse through.
//
// What that costs: the picture comes once Windows has composed it, so everything is later by about a frame of the display, the game can't be
// held back to what the display can show, and there are no depth and motion vectors of its own. Exclusive fullscreen has no picture to give.
//
// XeMFG-Host.exe does it when it is started by itself: a key, with the game in front, turns it on and off for that window.

#include <Windows.h>

namespace xemfg_standalone
{

// Until the person quits. window: from the start on, and only as long as it is there. Null: wait for the key
int RunOutside(HWND window) noexcept;

} // namespace xemfg_standalone
