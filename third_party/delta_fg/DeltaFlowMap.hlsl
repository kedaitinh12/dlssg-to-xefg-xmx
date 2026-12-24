// SPDX-License-Identifier: GPL-3.0-or-later
// XeFG's model 16 looks for the optical flow in two places, four times in every pixel of its warp: what landed on a cell when the flow was
// moved to the time of the generated frame and, where nothing did, the flow itself times that. Here it's worked out once per cell: for the
// warp (DeltaWarpMap.hlsl with -DMODEL16), and in the layout of model 18's flow for the compositions, which then serve both models.
// D3D12 cs_6_4 -> D12FlowMap.dxil.

#define DELTA_OPTICAL_FLOW_ROOT_SIG \
    "RootFlags(0)," \
    "DescriptorTable(" \
        "SRV(t0, numDescriptors=1, space=0, flags=DATA_VOLATILE)," \
        "SRV(t8, numDescriptors=1, space=0, flags=DATA_VOLATILE)," \
        "SRV(t9, numDescriptors=1, space=0, flags=DATA_VOLATILE))," \
    "CBV(b6, space=0, flags=DATA_VOLATILE)," \
    "UAV(u12, space=0, flags=DATA_VOLATILE)"

cbuffer FlowMapParams : register(b6)
{
    uint2 grid;      // cells
    uint pitch;      // cells in a row of XeFG's flow
    float when;      // the time of the generated frame
    float2 cellSize; // pixels of the output in a cell
    float2 toCells;  // from XeFG's flow to cells at that time
};

ByteAddressBuffer flow : register(t0);      // four halves in a cell, of which these two count
ByteAddressBuffer projected : register(t9); // moved to that time: x of all cells and then y, below a key. 0 where nothing landed
RWByteAddressBuffer cells : register(u12);  // for the warp two floats in a cell, the first one's last bit: it landed. Then the four halves

uint halves(float2 v)
{
    return f32tof16(v.x) | (f32tof16(v.y) << 16u);
}

[RootSignature(DELTA_OPTICAL_FLOW_ROOT_SIG)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= grid))
        return;
    const uint all = grid.x * grid.y;
    const uint i = grid.x * id.y + id.x;
    const uint x = projected.Load(i * 4u);
    const bool landed = (x != 0u);
    float2 v;
    [branch]
    if (landed)
    {
        const uint y = projected.Load((i + all) * 4u);
        v = float2(f16tof32(x), (y == 0u) ? 0.0f : f16tof32(y));
    }
    else
    {
        const uint own = flow.Load((pitch * id.y + id.x) * 8u);
        v = float2(f16tof32(own), f16tof32(own >> 16u)) * toCells;
    }
    const uint2 exact = asuint(v);
    cells.Store2(i * 8u, uint2(landed ? (exact.x | 1u) : (exact.x & 0xFFFFFFFEu), exact.y));
    // As model 18's: pixels to where the older frame has it, and to where the newer one does
    cells.Store2((all + i) * 8u, uint2(halves(-cellSize * v), halves(cellSize * v * ((1.0f - when) / when))));
}
