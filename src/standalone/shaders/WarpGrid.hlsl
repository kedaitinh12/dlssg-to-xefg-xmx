// SPDX-License-Identifier: GPL-3.0-or-later
// Frame Warp: the motion at 32 x 18 places of the picture, for the processor to find out how the view turned (src/warp/WarpPolicy.h, TurnOf).
Texture2D<float2> Motion : register(t0);
RWBuffer<float2> Places : register(u0);
cbuffer Constants : register(b0)
{
    uint2 size; // of the motion
    uint2 grid;
};

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= grid))
        return;
    Places[id.y * grid.x + id.x] = Motion.Load(int3((id * 2 + 1) * size / (grid * 2), 0));
}
