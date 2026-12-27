// SPDX-License-Identifier: GPL-3.0-or-later
// MODEL16: where in the two real frames the optical flow says that a pixel comes from, for the compositions. The flow is DeltaFlowMap.comp's
// then: two floats in a cell, how many cells it moves until the time of the frame. With the formulas of that model's warp (DeltaWarp.comp), to
// the last bit: a position that's only a little off takes another step of the sampler. As DeltaFlow.hlsli.
// The includer has fd and, in pc, inverse, flowStep (the frame's size in xy) and flowLast.

// The cell of the flow at two pixels, here their middles, with how far it is to the next ones
vec4 flowCells(vec4 here)
{
    const precise vec4 cells = fma((vec2(pc.flowLast.xy + 1u) / pc.flowStep.xy).xyxy, here, vec4(-0.5));
    return max(cells, vec4(0.0));
}

// ab and cd: the cells in this row and in the next one, l: how far between them, later: the time from this frame to the newer one by the
// time from the older one. The place in the older frame and in the newer one, as the sampler takes it
vec4 flowMoved(uvec4 ab, uvec4 cd, vec2 l, vec2 here, float later)
{
    const vec2 g = 1.0 - l;
    const vec2 flow = ((uintBitsToFloat(ab.xy) * (g.y * g.x) + uintBitsToFloat(ab.zw) * (g.y * l.x)) + uintBitsToFloat(cd.xy) * (g.x * l.y))
        + uintBitsToFloat(cd.zw) * (l.y * l.x);
    const vec2 cellSize = pc.flowStep.xy / vec2(pc.flowLast.xy + 1u);
    const precise vec2 older = fma(-cellSize, flow, here), newer = fma(later * flow, cellSize, here);
    return pc.inverse * vec4(older, newer);
}
