// SPDX-License-Identifier: GPL-3.0-or-later
// From dlssg-to-xefg (src/shaders/Alike.hlsli, commit 39dcd73, FakeMichau, GPL-3.0), see NOTICE.md.
// How far the motion of a cell next to one that moves like this can be from it on the same surface, in output pixels. A
// road in perspective changes by about half a pixel from cell to cell, whatever the resolution
float Alike(float2 motion) { return min(0.5 + 0.08 * length(motion), 1.5); }

// Whether one of four cells moves differently
bool Unlike(uint4 xs, uint4 ys, float2 motion, float2 cellSize)
{
	const float4 dx = (f16tof32(xs) - motion.x) * cellSize.x, dy = (f16tof32(ys) - motion.y) * cellSize.y;
	const float limit = Alike(motion * cellSize);
	return any(dx * dx + dy * dy > limit * limit);
}
