// SPDX-License-Identifier: GPL-3.0-or-later
// From dlssg-to-xefg (src/shaders/XeFGMotionMap.hlsli, commit 39dcd73, FakeMichau, GPL-3.0), see NOTICE.md.
// The motion map's layout (XeFGMotionMap.hlsl). It has a cell for every one of the splat's and one of border on each side,
// for the pixels that the jitter takes there, in three planes:
// - a word, the motion of the cell's pixels as two half floats, or one of two codes that no motion has. Hole: nothing landed
//   there, the last plane has the game's own vector. Border: it comes from so near the frame's border that XeFG drops it for
//   some of the pixels, dithered. The last plane has it and the texel of the game's vector to take instead;
// - a word, the vector that landed on the cell itself, or Edge: none did, or something next to it moves differently;
// - two words, see above, only written for the two codes.
//
// The shader declares vectorSize before it

static const uint Hole = 0x7FFE7FFF, Border = 0x7FFF7FFF, Edge = 0x7FFF7FFF;

uint MapWidth() { return vectorSize.x + 2; }
uint MapPlane() { return MapWidth() * (vectorSize.y + 2); }
uint MapAt(int2 cell) { return MapWidth() * (cell.y + 1) + cell.x + 1; }
float2 Unpacked(uint v) { return float2(f16tof32(v), f16tof32(v >> 16)); }
