// SPDX-License-Identifier: GPL-3.0-or-later
// Where in the two real frames the optical flow says that a pixel comes from, for the compositions: what XeFG's warps store the colors of.
// Both of its models have two words in a cell. Model 18's own flow has four halves, how many pixels it is to where the older and to where
// the newer frame has it. Of model 16 it's DeltaFlowMap.hlsl's: two floats, how many cells it moves until the time of the frame.
// Each with the formulas of its warp (DeltaWarp.hlsl), to the last bit: a position that's only a little off takes another step of the
// sampler, and in halves model 16's would be off by up to a sixteenth of a pixel where it moves fast.
//
// Includer must declare fd, inverse, flowStep, flowLast and:
//   float4 flowFrame; // .xy: the size of the output, if the flow is DeltaFlowMap.hlsl's. 0: it's XeFG's own
#ifndef DELTA_FLOW_HLSLI
#define DELTA_FLOW_HLSLI

#define FLOW_MOVED (flowFrame.x != 0.0f)

// The cell of the flow at two pixels, with how far it is to the next ones. A cell is at the first pixel of what it stands for with model
// 18, and in the middle of it with model 16
float4 flowCells(float4 at)
{
    const precise float4 middles = max(mad((float2(flowLast.xy + 1u) / flowStep.xy).xyxy, at + 0.5f, float4(-0.5f, -0.5f, -0.5f, -0.5f)), float4(0.0f, 0.0f, 0.0f, 0.0f));
    const float4 corners = (float2(flowLast.xy) / flowStep.xy).xyxy * at;
    return FLOW_MOVED ? middles : corners;
}

// here: the middle of the pixel, ab and cd: the cells in this row and in the next one, l: how far between them. The place in the older frame
// and in the newer one, as the sampler takes it
float4 flowOwn(uint4 ab, uint4 cd, float2 l, float2 here)
{
    const float2 g = 1.0f - l;
    const float4 flow =
        ((float4(UnpackHalf2x16(ab.z), UnpackHalf2x16(ab.w)) * (g.y * l.x) +
          float4(UnpackHalf2x16(ab.x), UnpackHalf2x16(ab.y)) * (g.y * g.x)) +
         float4(UnpackHalf2x16(cd.x), UnpackHalf2x16(cd.y)) * (g.x * l.y)) +
        float4(UnpackHalf2x16(cd.z), UnpackHalf2x16(cd.w)) * (l.y * l.x);
    return inverse * (flowStep.z * flow + here.xyxy);
}

float4 flowMoved(uint4 ab, uint4 cd, float2 l, float2 here)
{
    const float2 g = 1.0f - l;
    const float2 flow = ((asfloat(ab.xy) * (g.y * g.x) + asfloat(ab.zw) * (g.y * l.x)) + asfloat(cd.xy) * (g.x * l.y)) + asfloat(cd.zw) * (l.y * l.x);
    const float2 cellSize = flowFrame.xy / float2(flowLast.xy + 1u);
    const float later = (1.0f - flowStep.w) / flowStep.w;
    const precise float2 older = mad(-cellSize, flow, here);
    const precise float2 newer = mad(later * flow, cellSize, here);
    return inverse * float4(older, newer);
}

#endif
