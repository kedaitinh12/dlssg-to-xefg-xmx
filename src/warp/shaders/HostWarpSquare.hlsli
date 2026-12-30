// SPDX-License-Identifier: GPL-3.0-or-later
// The scene by direction in a square, an octahedron that is folded open: SeenBefore in src/warp/WarpPolicy.h
float2 Folded(float2 p) { return (1.0 - abs(p.yx)) * (p < 0.0 ? -1.0 : 1.0); }
float2 Square(float3 v)
{
    v /= abs(v.x) + abs(v.y) + abs(v.z);
    return (v.z < 0.0 ? Folded(v.xy) : v.xy) * 0.5 + 0.5;
}
float3 Direction(float2 at)
{
    const float2 p = at * 2.0 - 1.0;
    const float z = 1.0 - abs(p.x) - abs(p.y);
    return float3(z < 0.0 ? Folded(p) : p, z);
}
