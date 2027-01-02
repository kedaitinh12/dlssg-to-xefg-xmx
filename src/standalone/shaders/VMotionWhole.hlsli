// SPDX-License-Identifier: GPL-3.0-or-later
// The motion of a flat thing, or of everything while the view only turns: eight numbers a (xyz), b (xyz) and c. Exact to the second order
#include "VMotion.hlsli"

// Across from -1 to 1, and as much down as the picture is high. uv: 0 to 1
float2 PlaceOf(float2 uv) { return (uv * 2.0 - 1.0) * float2(1.0, float(size.y) / float(size.x)); }
float2 ByWhole(float3 a, float3 b, float2 c, float2 x) { return float2(a.x + a.y * x.x + a.z * x.y, b.x + b.y * x.x + b.z * x.y) + dot(c, x) * x; }
