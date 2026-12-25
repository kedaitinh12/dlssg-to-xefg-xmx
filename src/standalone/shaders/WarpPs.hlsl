// SPDX-License-Identifier: GPL-3.0-or-later
// Frame Warp for the standalone. Drawn with ShowVs.hlsl's triangle.
#include "WarpPicture.hlsli"

float4 PSMain(float4 position : SV_Position) : SV_Target { return Picture(position.xy); }
