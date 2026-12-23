// SPDX-License-Identifier: GPL-3.0-or-later
// The game's finished picture from its slot into the host's own texture: any format, first row on top.
Texture2D<float4> Slot : register(t0);
RWTexture2D<float4> Picture : register(u0);
cbuffer Constants : register(b0) { uint2 size; uint bottomUp; uint unused; };

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= size))
        return;
    const uint2 from = uint2(id.x, bottomUp != 0 ? size.y - 1 - id.y : id.y);
    Picture[id] = float4(Slot.Load(int3(from, 0)).rgb, 1.0);
}
