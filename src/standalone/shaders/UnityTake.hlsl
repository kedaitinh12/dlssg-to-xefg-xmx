// SPDX-License-Identifier: GPL-3.0-or-later
//
// The depth and the motion vectors of a Direct3D 11 game's call for an upscaler (front/UnityBridge.cpp), whatever formats it has them in, into
// textures that Direct3D 12 reads too.
Texture2D<float> Depth : register(t0);
Texture2D<float2> Motion : register(t1);
RWTexture2D<float> DepthOut : register(u0);
RWTexture2D<float2> MotionOut : register(u1);
cbuffer Constants : register(b0) { uint2 size; uint2 unused; };

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= size))
        return;
    DepthOut[id] = Depth.Load(int3(id, 0));
    MotionOut[id] = Motion.Load(int3(id, 0));
}
