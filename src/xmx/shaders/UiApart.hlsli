// SPDX-License-Identifier: GPL-3.0-or-later
// From dlssg-to-xefg (src/shaders/UiApart.hlsli, commit 39dcd73, FakeMichau, GPL-3.0), see NOTICE.md.
// Whether a pixel of a shown frame has interface: it isn't as in the image without. Not for what rounding makes differ, nor
// for the blackest, a game may put in the screen's black after that image (as Valarck's fork found)
bool Apart(float3 shown, float3 bare)
{
	const float3 differs = abs(max(shown, 0.012) - max(bare, 0.012));
	return max(max(differs.x, differs.y), differs.z) > 0.004;
}
