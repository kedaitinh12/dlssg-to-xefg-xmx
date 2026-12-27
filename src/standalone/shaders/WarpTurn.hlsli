// SPDX-License-Identifier: GPL-3.0-or-later
// Where the place p of a picture, from its middle, is for a view that is turned: Turned() in src/warp/WarpPolicy.h.
// turn: the sine and cosine to the right, then down
float2 Turned(float2 p, float4 turn, float focal)
{
    const float z = turn.w * focal - turn.z * p.y, y = turn.z * focal + turn.w * p.y;
    const float x = turn.y * p.x + turn.x * z, ahead = turn.y * z - turn.x * p.x;
    return ahead > focal * 0.05 ? float2(x, y) * (focal / ahead) : p;
}

// How much of what is at a depth is held for being near: half of it at the limit, none 15 % behind it. nearer: Nearer in src/warp/WarpPolicy.h
float Nearness(float depth, float2 nearer) { return smoothstep(0.87, 1.13, depth * nearer.x + nearer.y); }
