// SPDX-License-Identifier: GPL-3.0-or-later
// Trial, not to be merged: another way to find the motion between two pictures
cbuffer Constants : register(b0) { uint W, H, FRAME_COUNT, cutKnown; uint2 outSize; uint2 unused; };
Texture2D<float4> tPicture : register(t0);
Texture2D<uint> tCut : register(t1);
Texture2D<float4> tFlow : register(t2);
Texture2D<float4> tFlowHQ : register(t3);
Texture2D<float4> tFine4A : register(t4);
Texture2D<float4> tFine4B : register(t5);
Texture2D<float4> tPrevResolution : register(t6);
Texture2D<float4> tLumaPP : register(t7);
Texture2D<float4> tLuma5PP : register(t8);
Texture2D<float4> tChroma4PP : register(t9);
Texture2D<float4> tFlow128 : register(t10);
Texture2D<float4> tFlow64A : register(t11);
Texture2D<float4> tFlow64B : register(t12);
Texture2D<float4> tFlow32A : register(t13);
Texture2D<float4> tFlow32B : register(t14);
Texture2D<float4> tFlow16A : register(t15);
Texture2D<float4> tFlow16B : register(t16);
Texture2D<float4> tFlow8 : register(t17);
Texture2D<float4> tConfidenceHQ : register(t18);
SamplerState Pnt : register(s0);
SamplerState Lin : register(s1);
#ifdef PACK
RWTexture2D<float> stLumaPP0 : register(u0);
RWTexture2D<float> stLumaPP1 : register(u1);
RWTexture2D<float> stLumaPP2 : register(u2);
RWTexture2D<float> stLumaPP3 : register(u3);
RWTexture2D<float> stLumaPP4 : register(u4);
RWTexture2D<float2> stChroma4PP : register(u5);
#else
RWTexture2D<float4> Out0 : register(u0);
RWTexture2D<float4> Out1 : register(u1);
#endif
float2 SizeOf(Texture2D<float4> t) { uint w, h; t.GetDimensions(w, h); return float2(w, h); }

#ifdef PACK
groupshared float gsLumaTile[256];
groupshared float2 gsCoCgTile[256];
[numthreads(16, 16, 1)]
void PackLuma(uint3 id : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID)
    {
        uint lid = gtid.y * 16u + gtid.x;
        bool odd = ((FRAME_COUNT & 1u) != 0u);
        uint yOff0 = odd ? uint((((((H / 1)) + (32) - 1) / (32)) * 32)) : 0u;
        uint2 cPx = min(id.xy, uint2((W / 1) - 1, (H / 1) - 1));
        float2 uv = (float2(cPx) + 0.5) / float2((W / 1), (H / 1));
        float3 color = tPicture.SampleLevel(Lin, uv, 0).rgb;
        float rawLuma = dot(color, float3(0.2126, 0.7152, 0.0722));
        float luma = (rawLuma > 0.0) ? min(rawLuma, 65504.0) : 0.0;
        float encL = saturate(luma * rcp(0.5 + luma));
        gsLumaTile[lid] = encL;
        gsCoCgTile[lid] = saturate(float2(0.5 * (color.r - color.b), 0.5 * color.g - 0.25 * (color.r + color.b)) + 0.5);
        if (id.x < uint((W / 1)) && id.y < uint((H / 1))) {
            stLumaPP0[uint2(id.x, id.y + yOff0)] = encL;
        }
        GroupMemoryBarrierWithGroupSync();
        if (((gtid.x | gtid.y) & 1u) == 0u) {
            float m1 = 0.25 * (gsLumaTile[lid] + gsLumaTile[lid + 1u] +
                               gsLumaTile[lid + 16u] + gsLumaTile[lid + 17u]);
            gsLumaTile[lid] = m1;
            uint2 p1 = id.xy >> 1u;
            if (p1.x < uint(max((W / 1) / 2, 1)) && p1.y < uint(max((H / 1) / 2, 1))) {
                stLumaPP1[uint2(p1.x, p1.y + (yOff0 >> 1u))] = m1;
            }
            float2 c1 = 0.25 * (gsCoCgTile[lid] + gsCoCgTile[lid + 1u] +
                                gsCoCgTile[lid + 16u] + gsCoCgTile[lid + 17u]);
            gsCoCgTile[lid] = c1;
        }
        GroupMemoryBarrierWithGroupSync();
        if (((gtid.x | gtid.y) & 3u) == 0u) {
            float m2 = 0.25 * (gsLumaTile[lid] + gsLumaTile[lid + 2u] +
                               gsLumaTile[lid + 32u] + gsLumaTile[lid + 34u]);
            gsLumaTile[lid] = m2;
            uint2 p2 = id.xy >> 2u;
            if (p2.x < uint(max((W / 1) / 4, 1)) && p2.y < uint(max((H / 1) / 4, 1))) {
                stLumaPP2[uint2(p2.x, p2.y + (yOff0 >> 2u))] = m2;
            }
                float2 c2 = 0.25 * (gsCoCgTile[lid] + gsCoCgTile[lid + 2u] +
                                    gsCoCgTile[lid + 32u] + gsCoCgTile[lid + 34u]);
                if (p2.x < uint((((W) + (4) - 1) / (4))) && p2.y < uint((((H) + (4) - 1) / (4)))) {
                    uint cOff = odd ? uint((((H) + (4) - 1) / (4))) : 0u;
                    stChroma4PP[uint2(p2.x, p2.y + cOff)] = c2;
                }
        }
        GroupMemoryBarrierWithGroupSync();
        if (((gtid.x | gtid.y) & 7u) == 0u) {
            float m3 = 0.25 * (gsLumaTile[lid] + gsLumaTile[lid + 4u] +
                               gsLumaTile[lid + 64u] + gsLumaTile[lid + 68u]);
            gsLumaTile[lid] = m3;
            uint2 p3 = id.xy >> 3u;
            if (p3.x < uint(max((W / 1) / 8, 1)) && p3.y < uint(max((H / 1) / 8, 1))) {
                stLumaPP3[uint2(p3.x, p3.y + (yOff0 >> 3u))] = m3;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (lid == 0u) {
            float m4 = 0.25 * (gsLumaTile[0] + gsLumaTile[8] + gsLumaTile[128] + gsLumaTile[136]);
            uint2 p4 = id.xy >> 4u;
            if (p4.x < uint(max((W / 1) / 16, 1)) && p4.y < uint(max((H / 1) / 16, 1))) {
                stLumaPP4[uint2(p4.x, p4.y + (yOff0 >> 4u))] = m4;
            }
        }
    }
#else
bool IsOOB(float2 uv) {
    return any(uv < 0.0) || any(uv > 1.0);
}
float2 LumaMipSize(uint mip)
{
    return float2(max(uint((W / 1)) >> mip, 1u), max(uint((H / 1)) >> mip, 1u));
}
void LumaPPParams(uint mip, out float scaleY, out float halfTex, out float currOff, out float prevOff)
    {
        uint halfH = max(uint((((((H / 1)) + (32) - 1) / (32)) * 32)) >> mip, 1u);
        uint validH = max(uint((H / 1)) >> mip, 1u);
        float invFullH = rcp(float(halfH * 2u));
        scaleY = float(validH) * invFullH;
        halfTex = 0.5 * invFullH;
        bool odd = ((FRAME_COUNT & 1u) != 0u);
        currOff = odd ? 0.5 : 0.0;
        prevOff = odd ? 0.0 : 0.5;
    }
float SampleCurrLumaRaw(float2 uv, uint mip)
    {
        float scaleY, halfTex, currOff, prevOff;
        LumaPPParams(mip, scaleY, halfTex, currOff, prevOff);
        return tLumaPP.SampleLevel(Lin, float2(uv.x, clamp(uv.y * scaleY, halfTex, scaleY - halfTex) + currOff), mip).r;
    }
float SamplePrevLumaRaw(float2 uv, uint mip)
    {
        float scaleY, halfTex, currOff, prevOff;
        LumaPPParams(mip, scaleY, halfTex, currOff, prevOff);
        return tLumaPP.SampleLevel(Lin, float2(uv.x, clamp(uv.y * scaleY, halfTex, scaleY - halfTex) + prevOff), mip).r;
    }
float SampleLumaPP(float2 uv, uint mip, float scaleY, float halfTex, float maxY, float yOff)
    {
        return tLumaPP.SampleLevel(Lin, float2(uv.x, clamp(uv.y * scaleY, halfTex, maxY) + yOff), mip).r;
    }
float SampleCurrKLuma(float2 uv, uint fullMip)
{
    uint m = (fullMip > uint(0)) ? (fullMip - uint(0)) : 0u;
    return SampleCurrLumaRaw(uv, m);
}
float2 Chroma4PPUV(float2 uv, bool isPrev)
{
    float halfTex = 0.25 / float((((H) + (4) - 1) / (4)));
    bool useBottom = (((FRAME_COUNT & 1u) != 0u) != isPrev);
    return float2(uv.x, clamp(uv.y * 0.5, halfTex, 0.5 - halfTex) + (useBottom ? 0.5 : 0.0));
}
float2 SampleCurrChroma4(float2 uv) { return tChroma4PP.SampleLevel(Lin, Chroma4PPUV(uv, false), 0).xy - 0.5; }
float2 SamplePrevChroma4(float2 uv) { return tChroma4PP.SampleLevel(Lin, Chroma4PPUV(uv, true), 0).xy - 0.5; }
float ChromaMatchCost1(float2 targetUV, float2 c0)
{
    float2 p0 = SamplePrevChroma4(targetUV);
    return abs(c0.x - p0.x) + abs(c0.y - p0.y);
}
float ChromaTiePenalty(float chromaGate, float2 targetUV, float2 c0)
{
    if (chromaGate <= 0.0) return 0.0;
    return chromaGate * max(ChromaMatchCost1(targetUV, c0) - 0.008, 0.0);
}
float2 RefineChromaCross(float2 uv, float2 flow, float2 c0)
{
    float2 bestF = flow;
    float bestC = ChromaMatchCost1(uv + bestF, c0);
    if (IsOOB(uv + bestF)) bestC += 0.25;
    static const float radii[3] = { 4.0, 2.0, 1.0 };
    static const float2 dirs[4] = { float2(1, 0), float2(-1, 0), float2(0, 1), float2(0, -1) };
    [unroll] for (int r = 0; r < 3; ++r) {
        float2 stepR = float2((1.0/W), (1.0/H)) * radii[r];
        float2 baseF = bestF;
        [unroll] for (int d = 0; d < 4; ++d) {
            float2 cf = baseF + dirs[d] * stepR;
            float2 tuv = uv + cf;
            float c = ChromaMatchCost1(tuv, c0) + (IsOOB(tuv) ? 0.25 : 0.0);
            if (c + 1e-4 < bestC) { bestC = c; bestF = cf; }
        }
    }
    return bestF;
}
static const int2 MATCH_OFFSETS5[5] = { int2(0,0), int2(0,2), int2(0,-2), int2(2,0), int2(-2,0) };
void BuildMatchReference5(float2 uv,float2 step,uint mip,out float ref5[5],out float outCenter)
{
        float scaleY, halfTex, currOff, prevOff;
        LumaPPParams(mip, scaleY, halfTex, currOff, prevOff);
        float maxY = scaleY - halfTex;
    float mean=0.0;
    [unroll] for(int i=0;i<5;++i) {
        float2 p = uv + float2(MATCH_OFFSETS5[i]) * step;
            ref5[i] = tLumaPP.SampleLevel(Lin, float2(p.x, clamp(p.y * scaleY, halfTex, maxY) + currOff), mip).r;
        mean+=ref5[i];
    }
    outCenter = ref5[0];
    mean*=0.2;
    [unroll] for(int i=0;i<5;++i) ref5[i]-=mean;
}
float MatchCost5(float2 uv,float2 step,uint mip,const float ref5[5],out float outCenter)
{
        float scaleY, halfTex, currOff, prevOff;
        LumaPPParams(mip, scaleY, halfTex, currOff, prevOff);
        float maxY = scaleY - halfTex;
    float s[5],mean=0.0;
    [unroll] for(int i=0;i<5;++i) {
        float2 p = uv + float2(MATCH_OFFSETS5[i]) * step;
            s[i] = tLumaPP.SampleLevel(Lin, float2(p.x, clamp(p.y * scaleY, halfTex, maxY) + prevOff), mip).r;
        mean+=s[i];
    }
    outCenter = s[0];
    mean*=0.2; float error=0.0;
    [unroll] for(int i=0;i<5;++i) error+=abs(ref5[i]-(s[i]-mean));
    return error*0.2+1e-6;
}
float MatchCost5(float2 uv,float2 step,uint mip,const float ref5[5]) { float c; return MatchCost5(uv, step, mip, ref5, c); }
static const int2 MATCH_OFFSETS[9] = {
    int2(0,3),int2(0,1),int2(-3,0),int2(-1,0),int2(0,0),
    int2(1,0),int2(3,0),int2(0,-1),int2(0,-3)
};
void BuildMatchReference(float2 uv,float2 step,uint mip,out float ref[9],out float outCenter)
{
            bool useMip5 = (mip >= 5u);
            float h5Tex = 0.25 / float(max((H / 1) / 32, 1));
        float scaleY, halfTex, currOff, prevOff;
        LumaPPParams(min(mip, 4u), scaleY, halfTex, currOff, prevOff);
        float maxY = scaleY - halfTex;
    float mean=0.0;
    [unroll] for(int i=0;i<9;++i) {
        float2 p = uv + float2(MATCH_OFFSETS[i]) * step;
                if (useMip5)
                    ref[i] = tLuma5PP.SampleLevel(Lin, float2(p.x, clamp(p.y * 0.5, h5Tex, 0.5 - h5Tex) + currOff), 0).r;
                else
            ref[i] = tLumaPP.SampleLevel(Lin, float2(p.x, clamp(p.y * scaleY, halfTex, maxY) + currOff), mip).r;
        mean+=ref[i];
    }
    outCenter = ref[4];
    mean/=9.0;
    [unroll] for(int i=0;i<9;++i)ref[i]-=mean;
}
void BuildMatchReference(float2 uv,float2 step,uint mip,out float ref[9]) { float c; BuildMatchReference(uv, step, mip, ref, c); }
float MatchCost(float2 uv,float2 step,uint mip,const float ref[9],out float outCenter)
{
            bool useMip5 = (mip >= 5u);
            float h5Tex = 0.25 / float(max((H / 1) / 32, 1));
        float scaleY, halfTex, currOff, prevOff;
        LumaPPParams(min(mip, 4u), scaleY, halfTex, currOff, prevOff);
        float maxY = scaleY - halfTex;
    float samples[9],mean=0.0;
    [unroll] for(int i=0;i<9;++i) {
        float2 p = uv + float2(MATCH_OFFSETS[i]) * step;
                if (useMip5)
                    samples[i] = tLuma5PP.SampleLevel(Lin, float2(p.x, clamp(p.y * 0.5, h5Tex, 0.5 - h5Tex) + prevOff), 0).r;
                else
            samples[i] = tLumaPP.SampleLevel(Lin, float2(p.x, clamp(p.y * scaleY, halfTex, maxY) + prevOff), mip).r;
        mean+=samples[i];
    }
    outCenter = samples[4];
    mean/=9.0;float error=0.0;
    [unroll] for(int i=0;i<9;++i)error+=abs(ref[i]-(samples[i]-mean));
    return error/9.0+1e-6;
}
float MatchCost(float2 uv,float2 step,uint mip,const float ref[9]) { float c; return MatchCost(uv, step, mip, ref, c); }
void SortFlowPair(inout float2 a,inout float2 b)
{
    float2 lo=min(a,b);b=max(a,b);a=lo;
}
void SortFlow9(inout float2 v[9])
{
    SortFlowPair(v[0],v[3]);SortFlowPair(v[1],v[7]);SortFlowPair(v[2],v[5]);SortFlowPair(v[4],v[8]);
    SortFlowPair(v[0],v[7]);SortFlowPair(v[2],v[4]);SortFlowPair(v[3],v[8]);SortFlowPair(v[5],v[6]);
    SortFlowPair(v[0],v[2]);SortFlowPair(v[1],v[3]);SortFlowPair(v[4],v[5]);SortFlowPair(v[7],v[8]);
    SortFlowPair(v[1],v[4]);SortFlowPair(v[3],v[6]);SortFlowPair(v[5],v[7]);
    SortFlowPair(v[0],v[1]);SortFlowPair(v[2],v[4]);SortFlowPair(v[3],v[5]);SortFlowPair(v[6],v[8]);
    SortFlowPair(v[2],v[3]);SortFlowPair(v[4],v[5]);SortFlowPair(v[6],v[7]);
    SortFlowPair(v[1],v[2]);SortFlowPair(v[3],v[4]);SortFlowPair(v[5],v[6]);
}
void SortFlow5(inout float2 v[5])
{
    SortFlowPair(v[0], v[1]); SortFlowPair(v[3], v[4]); SortFlowPair(v[2], v[4]);
    SortFlowPair(v[2], v[3]); SortFlowPair(v[0], v[3]); SortFlowPair(v[0], v[2]);
    SortFlowPair(v[1], v[4]); SortFlowPair(v[1], v[3]); SortFlowPair(v[1], v[2]);
}
float2 Median9(Texture2D<float4> flowSrc, float2 uv)
{
    float2 texelSize = rcp(float2(SizeOf(flowSrc)));
    float2 v[9];
    int idx = 0;
    [unroll] for(int dy = -1; dy <= 1; dy++) for(int dx = -1; dx <= 1; dx++)
            v[idx++] = flowSrc.SampleLevel(Pnt, uv + float2(dx, dy) * texelSize, 0).xy;
    SortFlow9(v);
    return v[4];
}
float2 BilateralMedian9(Texture2D<float4> flowSrc, float2 uv, uint mip)
{
    float2 texelSize = rcp(float2(SizeOf(flowSrc)));
    static const int2 DENSE_3X3[9] = {
        int2(-1,-1), int2(0,-1), int2(1,-1),
        int2(-1, 0), int2(0, 0), int2(1, 0),
        int2(-1, 1), int2(0, 1), int2(1, 1)
    };
        float lumaC = SampleCurrKLuma(uv, mip);
    float2 v[9];
    uint validCount = 0;
    [unroll] for (int i = 0; i < 9; i++) {
        int2 off = DENSE_3X3[i];
        float2 sampleUV = uv + float2(off) * texelSize;
        bool isValid = (i == 4);
            if (i != 4) {
                float sampleLuma = SampleCurrKLuma(sampleUV, mip);
                isValid = abs(lumaC - sampleLuma) <= 0.06;
            }
        v[i] = isValid ? flowSrc.SampleLevel(Pnt, sampleUV, 0).xy : float2(1e38, 1e38);
        validCount += uint(isValid);
    }
    if(validCount < 3u) return v[4];
    SortFlow9(v);
    uint medianIdx = validCount / 2u;
    float2 result = v[1];
    if (medianIdx == 2u) result = v[2];
    if (medianIdx == 3u) result = v[3];
    if (medianIdx == 4u) result = v[4];
    return result;
}
bool FineHistoryValid()
{
    float4 state=tPrevResolution.SampleLevel(Pnt, float2(0.5, 0.5), 0);
    float stamp=float((uint(FRAME_COUNT-1u)&0xfffffu)+1u);
    return FRAME_COUNT>0 && abs(state.x-float((3 - 1)))<0.25 && state.y==stamp
        && state.z==float(W) && state.w==float(H);
}
static const float LK_BORDER = 2.0;
static const float LK_PRIOR = 0.02;
static const float LK_FLOOR = 0.0000007;
float LKInsideAxis(float coordinate, float margin)
{
    return abs(coordinate - 0.5) <= 0.5 - margin ? 1.0 : 0.0;
}
float2 LKEigen(float3 m, out float2 axis)
{
    float halfSum = 0.5 * (m.x + m.y);
    float radius = sqrt(0.25 * (m.x - m.y) * (m.x - m.y) + m.z * m.z);
    float across = m.x - m.y;
    float angle = 0.5 * atan2(2.0 * m.z, (across == 0.0 && m.z == 0.0) ? 1.0 : across);
    axis = float2(cos(angle), sin(angle));
    return float2(halfSum + radius, halfSum - radius);
}
float2 LKStep3Stream1(float2 uv, float2 texel, float lod, float2 flow, float priorWeight, out float2 outStrength, out float outPhotoTrust, bool allowIter2 = false, float2 lkWindowShift = 0.0, float iter2DeltaSq = 0.012)
{
    static const float w1d[3] = { 0.60653066, 1.0, 0.60653066 };
    float2 position = flow / texel;
    float2 shift = -0.5 * (position - round(position)) * texel;
    float2 baseCurr = uv + shift + lkWindowShift * texel;
    float2 basePrev = baseCurr + position * texel;
        float lkScaleY, lkHalfTex, lkCurrOff, lkPrevOff;
        LumaPPParams(uint(lod), lkScaleY, lkHalfTex, lkCurrOff, lkPrevOff);
        float lkMaxY = lkScaleY - lkHalfTex;
    float wx[3], px[3], wyArr[3];
    [unroll] for (int k = 0; k < 3; k++)
    {
        float off = float(k) - 1.0;
        wx[k] = w1d[k] * LKInsideAxis(baseCurr.x + off * texel.x, texel.x * LK_BORDER);
        px[k] = wx[k] * LKInsideAxis(basePrev.x + off * texel.x, texel.x * LK_BORDER);
    }
    float r0[5], r1[5], r2[5];
    r0[0] = 0.0; r0[4] = 0.0;
        float yR0 = clamp((baseCurr.y - 2.0 * texel.y) * lkScaleY, lkHalfTex, lkMaxY) + lkCurrOff;
        float yR1 = clamp((baseCurr.y - 1.0 * texel.y) * lkScaleY, lkHalfTex, lkMaxY) + lkCurrOff;
        [unroll] for (int c = 1; c < 4; c++)
            r0[c] = tLumaPP.SampleLevel(Lin, float2(baseCurr.x + (float(c) - 2.0) * texel.x, yR0), lod).r;
        [unroll] for (int c = 0; c < 5; c++)
            r1[c] = tLumaPP.SampleLevel(Lin, float2(baseCurr.x + (float(c) - 2.0) * texel.x, yR1), lod).r;
    float weightSum = 0.0;
    float2 gradientMean = 0.0;
    float3 tensor = 0.0;
    float2 slopeG = 0.0;
    float slopeE = 0.0;
    float errAbsSum = 0.0;
    float lumaSum = 0.0;
    float lumaSqSum = 0.0;
    float sampleSum = 0.0;
    float3 cg9[9];
    [unroll] for (int z = 0; z < 9; ++z) cg9[z] = 0.0;
    [unroll] for (int j = 0; j < 3; j++)
    {
        float oyNext = float(j) * texel.y;
            float yR2 = clamp((baseCurr.y + oyNext) * lkScaleY, lkHalfTex, lkMaxY) + lkCurrOff;
        if (j < 2)
        {
            [unroll] for (int c = 0; c < 5; c++)
                    r2[c] = tLumaPP.SampleLevel(Lin, float2(baseCurr.x + (float(c) - 2.0) * texel.x, yR2), lod).r;
        }
        else
        {
            r2[0] = 0.0; r2[4] = 0.0;
            [unroll] for (int c = 1; c < 4; c++)
                    r2[c] = tLumaPP.SampleLevel(Lin, float2(baseCurr.x + (float(c) - 2.0) * texel.x, yR2), lod).r;
        }
        float offY = float(j) - 1.0;
        float wy = w1d[j] * LKInsideAxis(baseCurr.y + offY * texel.y, texel.y * LK_BORDER);
        wyArr[j] = wy;
        float py = wy * LKInsideAxis(basePrev.y + offY * texel.y, texel.y * LK_BORDER);
            float yPrevRow = clamp((basePrev.y + offY * texel.y) * lkScaleY, lkHalfTex, lkMaxY) + lkPrevOff;
        [unroll] for (int i = 0; i < 3; i++)
        {
            float valC = r1[i + 1];
            float2 gradient = 0.5 * float2(r1[i + 2] - r1[i], r2[i + 1] - r0[i + 1]);
            float w = wx[i] * wy;
            weightSum += w;
            gradientMean += w * gradient;
            tensor += w * float3(gradient * gradient, gradient.x * gradient.y);
            lumaSum += w * valC;
            lumaSqSum += w * valC * valC;
            float wp = px[i] * py;
                float err = tLumaPP.SampleLevel(Lin, float2(basePrev.x + (float(i) - 1.0) * texel.x, yPrevRow), lod).r - valC;
            slopeG += wp * gradient * err;
            slopeE += wp * err;
            errAbsSum += wp * abs(err);
            sampleSum += wp;
            if (allowIter2) cg9[j * 3 + i] = float3(valC, gradient);
        }
        [unroll] for (int c = 0; c < 5; c++) { r0[c] = r1[c]; r1[c] = r2[c]; }
    }
    weightSum = max(weightSum, 1e-6);
    gradientMean /= weightSum;
    tensor = tensor / weightSum - float3(gradientMean * gradientMean, gradientMean.x * gradientMean.y);
    float2 axis;
    float2 strength = max(LKEigen(tensor, axis), 0.0);
    outStrength = strength;
    float2 axis2 = float2(-axis.y, axis.x);
    float prior = priorWeight * strength.x + LK_FLOOR;
    float2 dataShare = strength / (strength + prior);
    float2 slope = (slopeG - gradientMean * slopeE) / max(sampleSum, 1e-6);
    float2 dataStep = clamp(float2(dot(slope, axis), dot(slope, axis2)) / max(strength, 1e-12), -1.0, 1.0);
    float2 delta = dataStep * dataShare;
    position -= delta.x * axis + delta.y * axis2;
    float2 outFlow = position * texel;
    float lumaMean = lumaSum / weightSum;
    float localStd = sqrt(max(lumaSqSum / weightSum - lumaMean * lumaMean, 0.0));
    float mae = errAbsSum / max(sampleSum, 1e-6);
    outPhotoTrust = (sampleSum > 0.5 && !IsOOB(uv + outFlow))
                   ? (1.0 - smoothstep(0.012, 0.048, mae - localStd * 0.25))
                   : 0.0;
    [branch] if (allowIter2 && outPhotoTrust > 0.30 && dot(delta, delta) > iter2DeltaSq) {
        float2 basePrev2 = baseCurr + position * texel;
        float px2[3], py2[3];
        [unroll] for (int k = 0; k < 3; ++k) {
            float off = float(k) - 1.0;
            px2[k] = wx[k] * LKInsideAxis(basePrev2.x + off * texel.x, texel.x * LK_BORDER);
            py2[k] = wyArr[k] * LKInsideAxis(basePrev2.y + off * texel.y, texel.y * LK_BORDER);
        }
        float2 sG2 = 0.0; float sE2 = 0.0; float err2Sum = 0.0; float w2Sum = 0.0;
        [unroll] for (int j2 = 0; j2 < 3; ++j2) {
            float offY2 = float(j2) - 1.0;
                float yPrevRow2 = clamp((basePrev2.y + offY2 * texel.y) * lkScaleY, lkHalfTex, lkMaxY) + lkPrevOff;
            [unroll] for (int i2 = 0; i2 < 3; ++i2) {
                int m = j2 * 3 + i2;
                float wm = px2[i2] * py2[j2];
                    float err2 = tLumaPP.SampleLevel(Lin, float2(basePrev2.x + (float(i2) - 1.0) * texel.x, yPrevRow2), lod).r - cg9[m].x;
                sG2 += wm * cg9[m].yz * err2;
                sE2 += wm * err2;
                err2Sum += wm * abs(err2);
                w2Sum += wm;
            }
        }
        float mae2 = err2Sum / max(w2Sum, 1e-6);
        if (w2Sum > 0.5 && mae2 <= mae + 0.002) {
            float2 slope2 = (sG2 - gradientMean * sE2) * rcp(w2Sum);
            float2 dStep2 = clamp(float2(dot(slope2, axis), dot(slope2, axis2)) / max(strength, 1e-12), -0.85, 0.85);
            float2 delta2 = dStep2 * dataShare;
            float2 pos2 = position - (delta2.x * axis + delta2.y * axis2);
            float2 flow2 = pos2 * texel;
            if (!IsOOB(uv + flow2)) {
                outFlow = flow2;
                float trust2 = 1.0 - smoothstep(0.012, 0.048, mae2 - localStd * 0.25);
                outPhotoTrust = max(outPhotoTrust, trust2);
            }
        }
    }
    return outFlow;
}
float2 UpscaleFlow(Texture2D<float4> coarseSrc, float2 uv, uint mip)
{
    if (FRAME_COUNT == 0) return 0.0;
    float2 step = rcp(LumaMipSize(mip));
    float2 coarseStep = rcp(float2(SizeOf(coarseSrc)));
    float ref[9]; BuildMatchReference(uv, step, mip, ref);
    float meanContrast9 = 0.0; [unroll] for (int k = 0; k < 9; ++k) meanContrast9 += abs(ref[k]); meanContrast9 /= 9.0;
    float chromaGate = 0.0;
    float2 c0Ref = 0.0;
    if (meanContrast9 < 0.015) {
        c0Ref = SampleCurrChroma4(uv);
        float cMag = abs(c0Ref.x) + abs(c0Ref.y);
        if (cMag > 0.040) chromaGate = 0.25 * smoothstep(0.015, 0.003, meanContrast9);
    }
    float2 s0 = coarseSrc.SampleLevel(Pnt, uv, 0).xy;
    float2 s1 = coarseSrc.SampleLevel(Pnt, uv + float2( 0.0, -1.0) * coarseStep, 0).xy;
    float2 s2 = coarseSrc.SampleLevel(Pnt, uv + float2( 0.0, 1.0) * coarseStep, 0).xy;
    float2 s3 = coarseSrc.SampleLevel(Pnt, uv + float2(-1.0, 0.0) * coarseStep, 0).xy;
    float2 s4 = coarseSrc.SampleLevel(Pnt, uv + float2( 1.0, 0.0) * coarseStep, 0).xy;
    float2 s5 = coarseSrc.SampleLevel(Pnt, uv + float2(-1.0, -1.0) * coarseStep, 0).xy;
    float2 s6 = coarseSrc.SampleLevel(Pnt, uv + float2( 1.0, -1.0) * coarseStep, 0).xy;
    float2 s7 = coarseSrc.SampleLevel(Pnt, uv + float2(-1.0, 1.0) * coarseStep, 0).xy;
    float2 s8 = coarseSrc.SampleLevel(Pnt, uv + float2( 1.0, 1.0) * coarseStep, 0).xy;
    float2 s9 = tFlow8.SampleLevel(Pnt, uv, 0).xy;
    float4 c01 = float4(s0, s1), c23 = float4(s2, s3), c45 = float4(s4, s5), c67 = float4(s6, s7), c89 = float4(s8, s9);
    float zeroCost = MatchCost(uv, step, mip, ref);
    zeroCost += ChromaTiePenalty(chromaGate, uv, c0Ref);
    float2 zeroEpsC = step * 0.25;
    float2 dupEpsC = step * 0.75;
    float best = 1e6, cost0 = 1e6, prevCost = 1e6;
    float2 bestFlow = c01.xy, prevCand = c01.xy;
    [loop] for (int i = 0; i < 10; ++i) {
        float2 ci = (i < 4) ? ((i < 2) ? (i == 0 ? c01.xy : c01.zw) : (i == 2 ? c23.xy : c23.zw))
                  : (i < 8) ? ((i < 6) ? (i == 4 ? c45.xy : c45.zw) : (i == 6 ? c67.xy : c67.zw))
                  : ((i == 8) ? c89.xy : c89.zw);
        float c;
        [branch] if (all(abs(ci) <= zeroEpsC)) c = zeroCost;
        else if (i > 0 && all(abs(ci - c01.xy) <= dupEpsC)) c = cost0;
        else if (i > 1 && all(abs(ci - prevCand) <= dupEpsC)) c = prevCost;
        else {
            float2 targetUV = uv + ci;
            c = MatchCost(targetUV, step, mip, ref);
            c += ChromaTiePenalty(chromaGate, targetUV, c0Ref);
            if (IsOOB(targetUV)) c += 0.25;
        }
        if (i == 0) cost0 = c;
        prevCost = c; prevCand = ci;
        if (c < best) { best = c; bestFlow = ci; }
    }
    if (meanContrast9 >= 0.020 && zeroCost < 0.015 && zeroCost + 0.012 < best * 0.50) bestFlow = 0.0;
    float2 lkStrength0 = 0.0;
    float photoTrust0 = 1.0;
    float2 lkRefined = LKStep3Stream1(uv, step, float(mip), bestFlow, LK_PRIOR, lkStrength0, photoTrust0, true, 0.0, 0.025);
    if (all(lkRefined == lkRefined) && all(abs(lkRefined) < 16.0)) bestFlow = lkRefined;
    return bestFlow;
}
float2 MatchAndRefine8(Texture2D<float4> coarseSrc, float2 uv, uint mip, out float uniqueness, bool allowIter2)
{
    uniqueness = 0.0;
    if (FRAME_COUNT == 0) return 0.0;
    float2 step = rcp(LumaMipSize(mip));
    float2 coarseStep = rcp(float2(SizeOf(coarseSrc)));
    float ref[9]; float cL8; BuildMatchReference(uv, step, mip, ref, cL8);
    float meanContrast9 = 0.0; [unroll] for (int k = 0; k < 9; ++k) meanContrast9 += abs(ref[k]); meanContrast9 /= 9.0;
    float chromaGate8 = 0.0;
    float2 c0Ref8 = 0.0;
    if (meanContrast9 < 0.015) {
        c0Ref8 = SampleCurrChroma4(uv);
        float cMag8 = abs(c0Ref8.x) + abs(c0Ref8.y);
        if (cMag8 > 0.040) chromaGate8 = 0.25 * smoothstep(0.015, 0.003, meanContrast9);
    }
    float2 s0 = coarseSrc.SampleLevel(Pnt, uv, 0).xy;
    float2 s1 = coarseSrc.SampleLevel(Pnt, uv + float2( 0.0, -1.0) * coarseStep, 0).xy;
    float2 s2 = coarseSrc.SampleLevel(Pnt, uv + float2( 0.0, 1.0) * coarseStep, 0).xy;
    float2 s3 = coarseSrc.SampleLevel(Pnt, uv + float2(-1.0, 0.0) * coarseStep, 0).xy;
    float2 s4 = coarseSrc.SampleLevel(Pnt, uv + float2( 1.0, 0.0) * coarseStep, 0).xy;
    float2 s5 = tFlow8.SampleLevel(Pnt, uv, 0).xy;
    float4 c01 = float4(s0, s1), c23 = float4(s2, s3), c45 = float4(s4, s5);
    int geometryIndex = -1;
    float2 extraCam8 = 0.0;
    bool hasExtraCam8 = false;
    float2 camPred8 = 0.0;
    bool hasCamPred8 = false;
    float2 coarseLkShift = 0.0;
    float resSc8 = max(H / 1080.0, 1.0);
    float pL08;
    float zeroCost = MatchCost(uv, step, mip, ref, pL08);
    zeroCost += ChromaTiePenalty(chromaGate8, uv, c0Ref8);
    float2 zeroEpsC = step * 0.25;
    float2 dupEpsC = step * 0.75;
    float4 k0123 = 1e6; float2 k45 = 1e6;
    float best = 1e6, bestMove = 1e6, prevCost = 1e6;
    int winner8 = 0;
    float2 flow = c01.xy, prevCand = c01.xy;
    [loop] for (int i = 0; i < 6; ++i) {
        float2 ci = (i < 4) ? ((i < 2) ? (i == 0 ? c01.xy : c01.zw) : (i == 2 ? c23.xy : c23.zw))
                            : ((i == 4) ? c45.xy : c45.zw);
        bool isZeroC = all(abs(ci) <= zeroEpsC);
        float c;
        [branch] if (isZeroC) c = zeroCost;
        else if (i > 0 && all(abs(ci - c01.xy) <= dupEpsC)) c = k0123.x;
        else if (i > 1 && all(abs(ci - prevCand) <= dupEpsC)) c = prevCost;
        else {
            float2 targetUV = uv + ci;
            c = MatchCost(targetUV, step, mip, ref);
            c += ChromaTiePenalty(chromaGate8, targetUV, c0Ref8);
            if (IsOOB(targetUV)) c += 0.25;
        }
        if (i == 0) k0123.x = c;
        else if (i == 1) k0123.y = c;
        else if (i == 2) k0123.z = c;
        else if (i == 3) k0123.w = c;
        else if (i == 4) k45.x = c;
        else k45.y = c;
        prevCost = c; prevCand = ci;
        if (!isZeroC && c < bestMove) bestMove = c;
        if (c < best) { best = c; winner8 = i; flow = ci; }
    }
    if (hasExtraCam8) {
        float cCam8 = MatchCost(uv + extraCam8, step, mip, ref);
        cCam8 += ChromaTiePenalty(chromaGate8, uv + extraCam8, c0Ref8);
        if (!all(abs(extraCam8) <= zeroEpsC) && cCam8 < bestMove) bestMove = cCam8;
        if (cCam8 < best) {
            int wSlot = 1; float wCost = k0123.y;
            if (k0123.z > wCost) { wCost = k0123.z; wSlot = 2; }
            if (k0123.w > wCost) { wCost = k0123.w; wSlot = 3; }
            if (k45.x > wCost) { wCost = k45.x; wSlot = 4; }
            if (wSlot == 1) { c01.zw = extraCam8; k0123.y = cCam8; }
            else if (wSlot == 2) { c23.xy = extraCam8; k0123.z = cCam8; }
            else if (wSlot == 3) { c23.zw = extraCam8; k0123.w = cCam8; }
            else { c45.xy = extraCam8; k45.x = cCam8; }
            geometryIndex = wSlot;
            best = cCam8; winner8 = wSlot; flow = extraCam8;
        }
    }
    float finalCost = best;
    float camSpdPx8 = hasCamPred8 ? length(camPred8 * float2(W, H)) : 0.0;
    bool staticHud8 = (meanContrast9 >= 0.020 && zeroCost < 0.015 && zeroCost + 0.012 < bestMove * 0.50)
                   || (camSpdPx8 > 3.5 * resSc8 && meanContrast9 >= 0.012 && (
                          (zeroCost < 0.048 && zeroCost * 2.0 + 0.010 < bestMove)
                       || (zeroCost < 0.078 && zeroCost * 1.40 + 0.010 < bestMove && abs(cL8 - pL08) < 0.055)
                      ));
    if (!staticHud8 && meanContrast9 < 0.012 && !all(abs(flow) <= zeroEpsC) && abs(cL8 - pL08) < 0.012) {
        float pLF8 = !IsOOB(uv + flow) ? SamplePrevLumaRaw(uv + flow, mip) : 10.0;
        if (abs(cL8 - pLF8) > abs(cL8 - pL08) * 1.8 + 0.025) staticHud8 = true;
    }
    if (staticHud8) { best = zeroCost; finalCost = zeroCost; winner8 = 6; flow = 0.0; }
    if (geometryIndex >= 0 && winner8 != geometryIndex && !staticHud8) {
        float geoCost = (geometryIndex == 1) ? k0123.y : (geometryIndex == 2) ? k0123.z : (geometryIndex == 3) ? k0123.w : k45.x;
        float allowance = min(meanContrast9 * 0.01, best * 0.03 + 1e-6);
        bool stopGuard = (meanContrast9 < 0.004 && zeroCost <= geoCost && all(abs(flow) <= zeroEpsC));
        if (!stopGuard && geoCost <= best + allowance) {
            float2 geoFlow = (geometryIndex == 1) ? c01.zw : (geometryIndex == 2) ? c23.xy : (geometryIndex == 3) ? c23.zw : c45.xy;
            bool hudFlat8 = false;
            if (meanContrast9 < 0.012 && abs(cL8 - pL08) < 0.012) {
                float pLG8 = SamplePrevLumaRaw(uv + geoFlow, mip);
                hudFlat8 = (abs(cL8 - pLG8) > abs(cL8 - pL08) * 1.8 + 0.025);
            }
            if (!hudFlat8) { flow = geoFlow; finalCost = geoCost; }
        }
    }
    float2 lkStrength0 = 0.0;
    float photoTrust0 = 1.0;
    float2 lkRefined = LKStep3Stream1(uv, step, float(mip), flow, LK_PRIOR, lkStrength0, photoTrust0, allowIter2, coarseLkShift, ((3 - 1) == 0) ? 0.012 : 0.020);
    if (all(lkRefined == lkRefined) && all(abs(lkRefined) < 16.0)) flow = lkRefined;
    if (hasCamPred8 && !staticHud8 && IsOOB(uv + camPred8) && (IsOOB(uv + flow) || photoTrust0 < 0.35)) {
        flow = camPred8;
        photoTrust0 = min(photoTrust0, 0.10);
    }
    float distinctSq = max(1.0, max(step.x * W, step.y * H));
    distinctSq *= distinctSq;
    float second = 1e6;
    float2 dd;
    dd = (c01.xy - flow) * float2(W, H); if (dot(dd, dd) >= distinctSq) second = min(second, k0123.x);
    dd = (c01.zw - flow) * float2(W, H); if (dot(dd, dd) >= distinctSq) second = min(second, k0123.y);
    dd = (c23.xy - flow) * float2(W, H); if (dot(dd, dd) >= distinctSq) second = min(second, k0123.z);
    dd = (c23.zw - flow) * float2(W, H); if (dot(dd, dd) >= distinctSq) second = min(second, k0123.w);
    dd = (c45.xy - flow) * float2(W, H); if (dot(dd, dd) >= distinctSq) second = min(second, k45.x);
    dd = (c45.zw - flow) * float2(W, H); if (dot(dd, dd) >= distinctSq) second = min(second, k45.y);
    dd = (-flow) * float2(W, H); if (dot(dd, dd) >= distinctSq) second = min(second, zeroCost);
    float tensorU = smoothstep(0.000015, 0.00045, lkStrength0.y);
    float rawU = second < 1e5 ? max(tensorU, smoothstep(0.02, 0.15, max(second - finalCost, 0.0) / max(second + finalCost + 0.012, 1e-5))) : tensorU;
    uniqueness = rawU * photoTrust0;
    return flow;
}
float2 MatchAndRefine(Texture2D<float4> coarseSrc,
                     float2 uv,uint mip,out float uniqueness,bool allowIter2=false,bool hasCoarseDepth=false,float selfIZ=-1.0,bool occludedStraddle=false,bool fgStraddle=false,float preDepth=-1.0,float2 lkWindowShift=0.0,out float2 outCamBase=0.0)
{
    uniqueness=0.0;outCamBase=0.0;
    if(FRAME_COUNT==0)return 0.0;
    float2 step=rcp(LumaMipSize(mip));
    float2 coarseStep=rcp(float2(SizeOf(coarseSrc)));
    float ref5[5]; float cLF; BuildMatchReference5(uv,step,mip,ref5,cLF);
    float contrast5=0.0;[unroll]for(int k=0;k<5;++k)contrast5+=abs(ref5[k]);
    float meanContrast5 = contrast5 * 0.2;
    float chromaGateF = 0.0;
    float2 c0RefF = 0.0;
    if (meanContrast5 < 0.015) {
        c0RefF = SampleCurrChroma4(uv);
        float cMagF = abs(c0RefF.x) + abs(c0RefF.y);
        if (cMagF > 0.040) chromaGateF = 0.25 * smoothstep(0.015, 0.003, meanContrast5);
    }
    const int2 offsetsF[5]={int2(0,0),int2(0,-1),int2(0,1),int2(-1,0),int2(1,0)};
    float4 c4[5];
    [unroll] for(int i=0;i<5;++i) c4[i] = coarseSrc.SampleLevel(Pnt, uv+float2(offsetsF[i])*coarseStep, 0);
    float4 c01 = float4(c4[0].xy, c4[1].xy);
    float4 c23 = float4(c4[2].xy, c4[3].xy);
    float2 s4 = c4[4].xy;
    float2 cSpread = max(max(abs(c4[1].xy - c4[0].xy), abs(c4[2].xy - c4[0].xy)),
                         max(abs(c4[3].xy - c4[0].xy), abs(c4[4].xy - c4[0].xy))) * float2(W, H);
    bool darkDisagree = (meanContrast5 < 0.012) && (max(cSpread.x, cSpread.y) > 2.0);
    [branch] if (hasCoarseDepth && (occludedStraddle || fgStraddle || darkDisagree)) {
        bool sd0 = (selfIZ <= 0.0) ? (c4[0].w <= 0.0) : (c4[0].w > 0.0 && abs(c4[0].w - selfIZ) <= 0.16 * max(c4[0].w, selfIZ));
        bool sd1 = (selfIZ <= 0.0) ? (c4[1].w <= 0.0) : (c4[1].w > 0.0 && abs(c4[1].w - selfIZ) <= 0.16 * max(c4[1].w, selfIZ));
        bool sd2 = (selfIZ <= 0.0) ? (c4[2].w <= 0.0) : (c4[2].w > 0.0 && abs(c4[2].w - selfIZ) <= 0.16 * max(c4[2].w, selfIZ));
        bool sd3 = (selfIZ <= 0.0) ? (c4[3].w <= 0.0) : (c4[3].w > 0.0 && abs(c4[3].w - selfIZ) <= 0.16 * max(c4[3].w, selfIZ));
        bool sd4 = (selfIZ <= 0.0) ? (c4[4].w <= 0.0) : (c4[4].w > 0.0 && abs(c4[4].w - selfIZ) <= 0.16 * max(c4[4].w, selfIZ));
        if (sd0 || sd1 || sd2 || sd3 || sd4) {
            float2 goodSeed = sd0 ? c4[0].xy : sd1 ? c4[1].xy : sd2 ? c4[2].xy : sd3 ? c4[3].xy : c4[4].xy;
            if (!sd0) c01.xy = goodSeed;
            if (!sd1) c01.zw = goodSeed;
            if (!sd2) c23.xy = goodSeed;
            if (!sd3) c23.zw = goodSeed;
            if (!sd4) s4 = goodSeed;
        }
    }
    bool fineHistReady = FineHistoryValid();
    bool historyValid = fineHistReady && !occludedStraddle;
    float2 histUV = uv + c01.xy;
        float2 histF0 = (historyValid && !IsOOB(histUV)) ? tFlowHQ.SampleLevel(Pnt, histUV, 0).xy : c01.xy;
        float4 c45 = float4(s4, histF0);
    int geoIdxF = -1;
    float2 extraCamF = 0.0;
    bool hasExtraCamF = false;
    bool farExtraCamF = false;
    bool hasCamBase = false;
    float camDenF = 1.0;
    float camSpdPxF = 0.0;
    float resScF = max(H / 1080.0, 1.0);
    bool movingFgCam = false;
    float cachedCamPrevIZ = -2.0;
    float expIZ_cam = selfIZ;
    float pL0F;
    float zeroCost = MatchCost5(uv, step, mip, ref5, pL0F);
    zeroCost += ChromaTiePenalty(chromaGateF, uv, c0RefF);
    float2 zeroEps = step * 0.25;
    float2 dupEps = step * 0.75;
    float4 k0123 = 1e6; float2 k45 = 1e6;
    float best = 1e6, bestMove = 1e6, prevCost = 1e6;
    int winner = 0;
    float2 flow = c01.xy, prevCand = c01.xy;
    [loop] for (int i = 0; i < 6; ++i) {
        float2 ci = (i < 4) ? ((i < 2) ? (i == 0 ? c01.xy : c01.zw) : (i == 2 ? c23.xy : c23.zw))
                            : ((i == 4) ? c45.xy : c45.zw);
        bool isZeroC = all(abs(ci) <= zeroEps);
        float c;
        [branch] if (isZeroC) c = zeroCost;
        else if (i > 0 && all(abs(ci - c01.xy) <= dupEps)) c = k0123.x;
        else if (i > 1 && all(abs(ci - prevCand) <= dupEps)) c = prevCost;
        else {
            float2 targetUV = uv + ci;
            c = MatchCost5(targetUV, step, mip, ref5);
            c += ChromaTiePenalty(chromaGateF, targetUV, c0RefF);
            if (IsOOB(targetUV)) c += 0.25;
        }
        if (i == 0) k0123.x = c;
        else if (i == 1) k0123.y = c;
        else if (i == 2) k0123.z = c;
        else if (i == 3) k0123.w = c;
        else if (i == 4) k45.x = c;
        else k45.y = c;
        prevCost = c; prevCand = ci;
        if (!isZeroC && c < bestMove) bestMove = c;
        if (c < best) { best = c; winner = i; flow = ci; }
    }
    if (hasExtraCamF) {
        float cCam = MatchCost5(uv + extraCamF, step, mip, ref5);
        cCam += ChromaTiePenalty(chromaGateF, uv + extraCamF, c0RefF);
        if (!all(abs(extraCamF) <= zeroEps) && cCam < bestMove) bestMove = cCam;
        bool camFWins = farExtraCamF ? (cCam + 0.0018 < best * 0.80) : (cCam < best);
        if (camFWins) {
            int worstSlot = 1; float worstCost = k0123.y;
            if (k0123.z > worstCost) { worstCost = k0123.z; worstSlot = 2; }
            if (k0123.w > worstCost) { worstCost = k0123.w; worstSlot = 3; }
            if (k45.x > worstCost) { worstCost = k45.x; worstSlot = 4; }
            if (worstSlot == 1) { c01.zw = extraCamF; k0123.y = cCam; }
            else if (worstSlot == 2) { c23.xy = extraCamF; k0123.z = cCam; }
            else if (worstSlot == 3) { c23.zw = extraCamF; k0123.w = cCam; }
            else { c45.xy = extraCamF; k45.x = cCam; }
            if (!farExtraCamF) geoIdxF = worstSlot;
            best = cCam; winner = worstSlot; flow = extraCamF;
        }
    }
    float finalCost = best;
    bool trueStaticHUD = (meanContrast5 >= 0.022 && zeroCost < 0.015 && zeroCost + 0.012 < bestMove * 0.50)
                      || (camSpdPxF > 3.5 * resScF && meanContrast5 >= 0.012 && (
                             (zeroCost < 0.048 && zeroCost * 2.0 + 0.010 < bestMove)
                          || (zeroCost < 0.078 && zeroCost * 1.40 + 0.010 < bestMove && abs(cLF - pL0F) < 0.055)
                         ));
    if (!trueStaticHUD && meanContrast5 < 0.012 && !all(abs(flow) <= zeroEps) && abs(cLF - pL0F) < 0.012) {
        float pLBF = !IsOOB(uv + flow) ? SamplePrevLumaRaw(uv + flow, mip) : 10.0;
        if (abs(cLF - pLBF) > abs(cLF - pL0F) * 1.8 + 0.025) trueStaticHUD = true;
    }
    if (trueStaticHUD) { best = zeroCost; finalCost = zeroCost; winner = 6; flow = 0.0; }
    if (geoIdxF >= 0 && winner != geoIdxF && !trueStaticHUD && meanContrast5 < 0.012) {
        float geoCost = (geoIdxF == 1) ? k0123.y : (geoIdxF == 2) ? k0123.z : (geoIdxF == 3) ? k0123.w : (geoIdxF == 4) ? k45.x : k45.y;
        float camAllow = min(meanContrast5 * 0.012, best * 0.035 + 1e-6);
        if (geoCost <= best + camAllow) {
            float2 geoFlow = (geoIdxF == 1) ? c01.zw : (geoIdxF == 2) ? c23.xy : (geoIdxF == 3) ? c23.zw : (geoIdxF == 4) ? c45.xy : c45.zw;
            bool hudFlatF = false;
            if (abs(cLF - pL0F) < 0.012) {
                float pLGF = !IsOOB(uv + geoFlow) ? SamplePrevLumaRaw(uv + geoFlow, mip) : 10.0;
                hudFlatF = (abs(cLF - pLGF) > abs(cLF - pL0F) * 1.8 + 0.025);
            }
            if (!hudFlatF) { winner = geoIdxF; flow = geoFlow; finalCost = geoCost; }
        }
    }
    if (historyValid && !trueStaticHUD && !(geoIdxF >= 0 && winner == geoIdxF && meanContrast5 < 0.012)) {
        float allowance = max(1e-6, meanContrast5 * 0.015);
        float thresh = best + allowance;
        float distanceBest = 1e30;
        float2 hRef = c45.zw;
        float2 dd; float d2;
        dd = (c01.xy - hRef) * float2(W, H); d2 = dot(dd, dd); if (k0123.x <= thresh && d2 < distanceBest) { distanceBest = d2; flow = c01.xy; finalCost = k0123.x; }
        dd = (c01.zw - hRef) * float2(W, H); d2 = dot(dd, dd); if (k0123.y <= thresh && d2 < distanceBest) { distanceBest = d2; flow = c01.zw; finalCost = k0123.y; }
        dd = (c23.xy - hRef) * float2(W, H); d2 = dot(dd, dd); if (k0123.z <= thresh && d2 < distanceBest) { distanceBest = d2; flow = c23.xy; finalCost = k0123.z; }
        dd = (c23.zw - hRef) * float2(W, H); d2 = dot(dd, dd); if (k0123.w <= thresh && d2 < distanceBest) { distanceBest = d2; flow = c23.zw; finalCost = k0123.w; }
        dd = (c45.xy - hRef) * float2(W, H); d2 = dot(dd, dd); if (k45.x <= thresh && d2 < distanceBest) { distanceBest = d2; flow = c45.xy; finalCost = k45.x; }
        if (k45.y <= thresh && 0.0 < distanceBest) { distanceBest = 0.0; flow = hRef; finalCost = k45.y; }
        dd = (-hRef) * float2(W, H); d2 = dot(dd, dd); if (zeroCost <= thresh && d2 < distanceBest) { distanceBest = d2; flow = 0.0; finalCost = zeroCost; }
    }
    float2 seedFlow = flow;
    float2 lkStrength = 0.0;
    float photoTrust = 1.0;
    bool targetDisocc = false;
    float cachedTgtPrevIZ = -2.0;
    [branch] if ((!occludedStraddle && !targetDisocc) || trueStaticHUD) {
        float2 flowPx = flow * float2(W, H);
        bool fastMotion = (HIGH > 0 && 0 == 0 && mip == 0u && dot(flowPx, flowPx) > 25.0);
        float2 lkStep = fastMotion ? (step * 2.0) : step;
        float lkLod = fastMotion ? 1.0 : float(mip);
        bool twoSidedCliff = (fgStraddle || occludedStraddle) && all(abs(lkWindowShift) < 0.01);
        float effPrior = twoSidedCliff ? (LK_PRIOR * 2.5) : LK_PRIOR;
        float2 lkShiftEff = (fastMotion || 0 > 0) ? (lkWindowShift * 0.5) : lkWindowShift;
        float2 lkRefined = LKStep3Stream1(uv, lkStep, lkLod, flow, effPrior, lkStrength, photoTrust, allowIter2, lkShiftEff, fastMotion ? 0.035 : 0.012);
        if (all(lkRefined == lkRefined) && all(abs(lkRefined) < 16.0)) flow = lkRefined;
        if (photoTrust < 0.35 && !trueStaticHUD) {
            flow = lerp(seedFlow, flow, saturate(photoTrust / 0.35));
        }
        [branch] if (chromaGateF > 0.0 && lkStrength.y < 1e-5 && !trueStaticHUD && photoTrust > 0.35) {
            flow = RefineChromaCross(uv, flow, c0RefF);
        }
    } else {
        photoTrust = targetDisocc ? 0.05 : 0.12;
    }
    float distinctSq = max(1.0, max(step.x * W, step.y * H));
    distinctSq *= distinctSq;
    float second = 1e6;
    float2 sd;
    sd = (c01.xy - flow) * float2(W, H); if (dot(sd, sd) >= distinctSq) second = min(second, k0123.x);
    sd = (c01.zw - flow) * float2(W, H); if (dot(sd, sd) >= distinctSq) second = min(second, k0123.y);
    sd = (c23.xy - flow) * float2(W, H); if (dot(sd, sd) >= distinctSq) second = min(second, k0123.z);
    sd = (c23.zw - flow) * float2(W, H); if (dot(sd, sd) >= distinctSq) second = min(second, k0123.w);
    sd = (c45.xy - flow) * float2(W, H); if (dot(sd, sd) >= distinctSq) second = min(second, k45.x);
    sd = (c45.zw - flow) * float2(W, H); if (dot(sd, sd) >= distinctSq) second = min(second, k45.y);
    sd = (-flow) * float2(W, H); if (dot(sd, sd) >= distinctSq) second = min(second, zeroCost);
    float tensorU = smoothstep(0.000015, 0.00045, lkStrength.y);
    float rawU = second < 1e5 ? max(tensorU, smoothstep(0.02, 0.15, max(second - finalCost, 0.0) / max(second + finalCost + 0.012, 1e-5))) : tensorU;
    uniqueness = rawU * photoTrust;
    return flow;
}
float2 PS_ComputeFlow128(float4 pos, float2 uv)
{
    if(FRAME_COUNT == 0) return float2(0, 0);
    static const int SEARCH_RADIUS = 4;
    static const uint mip = 5u - uint(0);
    float2 texelSize = rcp(LumaMipSize(mip));
    float ref[9]; BuildMatchReference(uv, texelSize, mip, ref);
    float meanC128 = 0.0;
    [unroll] for (int k = 0; k < 9; ++k) meanC128 += abs(ref[k]);
    meanC128 /= 9.0;
    float chromaGate128 = 0.0;
    float2 c0Ref128 = 0.0;
    if (meanC128 < 0.015) {
        c0Ref128 = SampleCurrChroma4(uv);
        float cMag128 = abs(c0Ref128.x) + abs(c0Ref128.y);
        if (cMag128 > 0.040) chromaGate128 = 0.25 * smoothstep(0.015, 0.003, meanC128);
    }
    float zeroBias = min(0.004, meanC128 * 0.22 + 0.00035);
    float moveBias = min(0.002, meanC128 * 0.10 + 0.00020);
    float distBias = min(0.0012, meanC128 * 0.06 + 0.00012);
    float2 prevSeed = tFlow8.SampleLevel(Pnt, uv, 0).xy;
    float2 zeroSeed = float2(0, 0);
    float prevCost = MatchCost(uv + prevSeed, texelSize, mip, ref);
    prevCost += ChromaTiePenalty(chromaGate128, uv + prevSeed, c0Ref128);
    if (IsOOB(uv + prevSeed)) prevCost += 0.25;
    float zeroCost = MatchCost(uv + zeroSeed, texelSize, mip, ref);
    zeroCost += ChromaTiePenalty(chromaGate128, uv + zeroSeed, c0Ref128);
    float2 seed = (zeroCost + zeroBias < prevCost) ? zeroSeed : prevSeed;
    float seedCost = (zeroCost + zeroBias < prevCost) ? zeroCost : prevCost;
    float2 bestFlow = seed;
    float bestScore = seedCost;
    float bestSub = seedCost;
    for (int y = -SEARCH_RADIUS; y <= SEARCH_RADIUS; ++y)
    for (int x = -SEARCH_RADIUS; x <= SEARCH_RADIUS; ++x) {
        if (x == 0 && y == 0) continue;
        float2 candidateFlow = seed + float2(x, y) * texelSize;
        float2 targetUV = uv + candidateFlow;
        float cost = MatchCost(targetUV, texelSize, mip, ref);
        cost += ChromaTiePenalty(chromaGate128, targetUV, c0Ref128);
        if (IsOOB(targetUV)) cost += 0.25;
        float score = cost + moveBias + distBias * length(float2(x, y));
        if (score < bestScore) {
            bestScore = score;
            bestSub = cost;
            bestFlow = candidateFlow;
        }
    }
    static const float2 halfOff[8] = {
        float2(-0.5, 0.0), float2(0.5, 0.0), float2(0.0, -0.5), float2(0.0, 0.5),
        float2(-0.5,-0.5), float2(0.5,-0.5), float2(-0.5, 0.5), float2(0.5, 0.5)
    };
    float2 baseBest = bestFlow;
    [unroll] for (int h = 0; h < 8; ++h) {
        float2 cf = baseBest + halfOff[h] * texelSize;
        float2 tuv = uv + cf;
        float c = MatchCost(tuv, texelSize, mip, ref) + (IsOOB(tuv) ? 0.25 : 0.0) + moveBias * 0.5;
        c += ChromaTiePenalty(chromaGate128, tuv, c0Ref128);
        if (c < bestSub) { bestSub = c; bestFlow = cf; }
    }
    static const float2 qtrOff[4] = { float2(-0.25, 0.0), float2(0.25, 0.0), float2(0.0, -0.25), float2(0.0, 0.25) };
    baseBest = bestFlow;
    [unroll] for (int q = 0; q < 4; ++q) {
        float2 cf = baseBest + qtrOff[q] * texelSize;
        float2 tuv = uv + cf;
        float c = MatchCost(tuv, texelSize, mip, ref) + (IsOOB(tuv) ? 0.25 : 0.0) + moveBias * 0.25;
        c += ChromaTiePenalty(chromaGate128, tuv, c0Ref128);
        if (c < bestSub) { bestSub = c; bestFlow = cf; }
    }
    return bestFlow;
}
float2 PS_UpscaleFlow64(float4 pos, float2 uv)
{
    return UpscaleFlow(tFlow128, uv, 4u - uint(0));
}
float2 PS_MedianPass64(float4 pos, float2 uv)
{
    return Median9(tFlow64A, uv);
}
float2 PS_UpscaleFlow32(float4 pos, float2 uv)
{
    return UpscaleFlow(tFlow64B, uv, 3u - uint(0));
}
float2 PS_MedianPass32(float4 pos, float2 uv)
{
    return BilateralMedian9(tFlow32A, uv, 3);
}
float2 PS_UpscaleFlow16(float4 pos,float2 uv)
{
    return UpscaleFlow(tFlow32B, uv, 2u - uint(0));
}
float2 PS_MedianPass16(float4 pos, float2 uv)
{
    return BilateralMedian9(tFlow16A, uv, 3);
}
void PS_UpscaleFlow8(float4 pos,float2 uv,out float2 flow,out float outUnique)
{
    float uniqueness;
    uint u8Mip = (uint(HIGH) > uint(0)) ? (uint(HIGH) - uint(0)) : 0u;
    flow = MatchAndRefine8(tFlow16B,uv,u8Mip,uniqueness,true);
    outUnique = uniqueness;
}
float2 PS_MedianPass8A(float4 pos, float2 uv)
{
    return BilateralMedian9(tFlow, uv, 3);
}
float ComputeHQPhotoPatternConf(float2 uv, float2 prevUV, float jbuVarCurr)
{
    uint photoMip = uint(HIGH);
    float2 stepUV = float2((1.0/W), (1.0/H)) * ((HIGH > 0) ? 2.0 : 1.5);
    static const float2 offsets[5] = {
                      float2(0, 1),
        float2(-1,0), float2(0, 0), float2(1,0),
                      float2(0,-1)
    };
        uint pMipRaw = (photoMip > uint(0)) ? (photoMip - uint(0)) : 0u;
        float pScaleY, pHalfTex, pCurrOff, pPrevOff;
        LumaPPParams(pMipRaw, pScaleY, pHalfTex, pCurrOff, pPrevOff);
        float pMaxY = pScaleY - pHalfTex;
    float sumX = 0.0, sumX2 = 0.0, sumY = 0.0, sumY2 = 0.0;
    float cCenter = 0.0, pCenter = 0.0;
    [unroll] for (int i = 0; i < 5; ++i) {
        float2 off = offsets[i] * stepUV;
            float vc = SampleLumaPP(uv + off, pMipRaw, pScaleY, pHalfTex, pMaxY, pCurrOff);
            float vp = SampleLumaPP(prevUV + off, pMipRaw, pScaleY, pHalfTex, pMaxY, pPrevOff);
        if (i == 2) { cCenter = vc; pCenter = vp; }
        sumX += vc; sumX2 += vc * vc;
        sumY += vp; sumY2 += vp * vp;
    }
    float meanX = sumX * 0.2;
    float meanY = sumY * 0.2;
    float varC = max(0.0, (sumX2 * 0.2) - meanX * meanX);
    float varP = max(0.0, (sumY2 * 0.2) - meanY * meanY);
    float stdC = sqrt(varC);
    float stdP = sqrt(varP);
    float stdDiff = max(0.0, abs(stdC - stdP) - 0.008);
    float patternConf = 1.0 - saturate(stdDiff / (max(stdC, stdP) * 0.85 + 0.018));
    float localStd = max(stdC, sqrt(max(jbuVarCurr, 0.0)));
    float centerMargin = localStd * 0.25 + 0.018;
    float photoCenter = 1.0 - smoothstep(centerMargin, centerMargin * 3.2, abs(cCenter - pCenter));
    float meanMargin = localStd * 0.18 + 0.014;
    float photoMean = 1.0 - smoothstep(meanMargin, meanMargin * 3.0, abs(meanX - meanY));
    float chromaConf = 1.0;
    [branch] if (stdC < 0.025 && stdP < 0.025) {
        float2 cChroma = SampleCurrChroma4(uv);
        float2 pChroma = SamplePrevChroma4(prevUV);
        float cMag = abs(cChroma.x) + abs(cChroma.y) + abs(pChroma.x) + abs(pChroma.y);
        float cDiff = abs(cChroma.x - pChroma.x) + abs(cChroma.y - pChroma.y);
        if (cMag > 0.06) chromaConf = 1.0 - smoothstep(0.14, 0.36, cDiff);
    }
    return min(photoCenter, photoMean) * patternConf * chromaConf;
}
float4 FilterHQFlowPacked(Texture2D<float4> packedSrc,float2 uv,float stride,bool useLumaOnGeo,bool fastAnchor=false)
{
    float2 size=float2(SizeOf(packedSrc));
    float2 step=rcp(size);
    float4 ownP=packedSrc.SampleLevel(Pnt, uv, 0);
    float2 own=ownP.xy;
    float ownQ=saturate(ownP.z);
    float izC=ownP.w;
    static const int2 ring[9]={int2(-1,-1),int2(0,-1),int2(1,-1),int2(-1,0),int2(0,0),int2(1,0),int2(-1,1),int2(0,1),int2(1,1)};
    float2 sStep = step * stride;
    float2 pf[9];
    float pq[9];
    float weights[9];
    float2 ordered[9];
    uint validCount=0u;
    float bestQ = -1.0;
    float2 bestNeighbor = own;
    uint rawGuideMip = max(uint(HIGH), 2u);
    uint guideMip = (rawGuideMip > uint(0)) ? (rawGuideMip - uint(0)) : 0u;
    float occMask = 0.0;
            float gScaleY, gHalfTex, gCurrOff, gPrevOff;
            LumaPPParams(guideMip, gScaleY, gHalfTex, gCurrOff, gPrevOff);
            float gMaxY = gScaleY - gHalfTex;
            float luma = SampleLumaPP(uv, guideMip, gScaleY, gHalfTex, gMaxY, gCurrOff);
        [unroll]for(int i=0;i<9;++i) {
            float2 luv = uv + float2(ring[i]) * sStep;
            float4 tp = (i==4)?ownP:packedSrc.SampleLevel(Pnt, luv, 0);
                float lw = (i==4) ? 1.0 : saturate(1.0 - abs(SampleLumaPP(luv, guideMip, gScaleY, gHalfTex, gMaxY, gCurrOff) - luma)*3.5);
            bool ok = (i==4) || (lw >= 0.25);
            float q = saturate(tp.z);
            pf[i] = tp.xy;
            pq[i] = q;
            if (ok && q > bestQ) { bestQ = q; bestNeighbor = tp.xy; }
            weights[i] = ok ? (0.40 + 0.60*lw) * (0.18 + 0.82*q) : 0.0;
            ordered[i] = ok ? tp.xy : float2(1e38, 1e38);
            validCount += uint(ok);
        }
    if(validCount < 3u) {
        float2 fb = (ownQ < 0.15 && bestQ > ownQ + 0.1) ? bestNeighbor : own;
        return float4(fb, ownP.z, izC);
    }
    float2 consensus;
    if (fastAnchor) {
        float2 c5[5];
        uint cCount = 0u;
        bool ok1 = weights[1] > 0.0; bool s0ok = ok1 || (weights[0] > 0.0); c5[0] = s0ok ? (ok1 ? pf[1] : pf[0]) : float2(1e38, 1e38); cCount += uint(s0ok);
        bool ok3 = weights[3] > 0.0; bool s1ok = ok3 || (weights[6] > 0.0); c5[1] = s1ok ? (ok3 ? pf[3] : pf[6]) : float2(1e38, 1e38); cCount += uint(s1ok);
        bool ok5 = weights[5] > 0.0; bool s3ok = ok5 || (weights[2] > 0.0); c5[3] = s3ok ? (ok5 ? pf[5] : pf[2]) : float2(1e38, 1e38); cCount += uint(s3ok);
        bool ok7 = weights[7] > 0.0; bool s4ok = ok7 || (weights[8] > 0.0); c5[4] = s4ok ? (ok7 ? pf[7] : pf[8]) : float2(1e38, 1e38); cCount += uint(s4ok);
        bool keepCenter = !(occMask > 0.5 && cCount >= 2u);
        c5[2] = keepCenter ? pf[4] : float2(1e38, 1e38);
        cCount += uint(keepCenter);
        consensus = own;
        if (cCount >= 2u) {
            SortFlow5(c5);
            consensus = (cCount >= 4u) ? c5[2] : ((cCount == 3u) ? c5[1] : 0.5 * (c5[0] + c5[1]));
        }
    } else {
        if (occMask > 0.5 && validCount >= 4u) {
            ordered[4] = float2(1e38, 1e38);
            validCount -= 1u;
        }
        SortFlow9(ordered);
        uint mIdx = validCount / 2u;
        consensus = ordered[1];
        if (mIdx == 2u) consensus = ordered[2];
        if (mIdx == 3u) consensus = ordered[3];
        if (mIdx == 4u) consensus = ordered[4];
    }
    float2 px1080 = float2(W, H) * (1080.0 / max(float(H), 1080.0));
    float cSpeed = min(length(consensus * px1080), 14.0);
    float invFlowVar = rcp(0.48 + (cSpeed * 0.06) * (cSpeed * 0.06));
    float2 dc1080 = (pf[4] - consensus) * px1080;
    if (validCount >= 5u && ownQ < 0.56 && dot(dc1080, dc1080) > 4.0) {
        weights[4] *= lerp(1.0, 0.08, smoothstep(4.0, 12.0, dot(dc1080, dc1080)));
    }
    float2 sum=0.0;
    float sumQ=0.0;
    float total=0.0;
    [unroll]for(int j=0;j<9;++j) {
        float2 d1080=(pf[j]-consensus)*px1080;
        float weight=weights[j]*rcp(1.0+dot(d1080,d1080)*invFlowVar);
        sum+=pf[j]*weight;
        sumQ+=pq[j]*weight;
        total+=weight;
    }
    float invTot = (total > 1e-5) ? rcp(total) : 0.0;
    float2 outFlow = (total>1e-5) ? (sum*invTot) : consensus;
    float qCap = (occMask > 0.3) ? 0.18 : 0.32;
    float qOut = ownQ;
    if (total > 1e-5) {
        float qAvg = sumQ * invTot;
        float qUp = max(ownQ, min(qCap, qAvg * 0.60));
        float qSmoothGate = (occMask < 0.15) ? smoothstep(0.14, 0.26, ownQ) : 0.0;
        qOut = lerp(qUp, lerp(ownQ, qAvg, 0.55), qSmoothGate);
    }
    return float4(outFlow, qOut, izC);
}
float2 ApplyReBLURTemporal(float2 uv, float2 outFlow, float ownQ, float izC, bool activeRes,
                           float2 camB, float camDen, float2 minF, float2 maxF,
                           float occTemporalGate, float2 px1080, uint guideMip, out float outGeoTrust)
{
    outGeoTrust = 1.0;
    if (!FineHistoryValid()) return outFlow;
    float resMag = activeRes ? length(outFlow * px1080) : 99.0;
    [branch] if (ownQ < 0.72 || resMag < 0.38) {
        float2 fullOut = outFlow + camB;
        float2 prevUV = uv + fullOut;
        if (!IsOOB(prevUV)) {
            float2 histFlow = tFlowHQ.SampleLevel(Pnt, prevUV, 0).xy;
                float prevDepthGate = 1.0;
                float tScaleY, tHalfTex, tCurrOff, tPrevOff;
                LumaPPParams(guideMip, tScaleY, tHalfTex, tCurrOff, tPrevOff);
                float tMaxY = tScaleY - tHalfTex;
                float lumaDiff = abs(SampleLumaPP(uv, guideMip, tScaleY, tHalfTex, tMaxY, tCurrOff)
                                   - SampleLumaPP(prevUV, guideMip, tScaleY, tHalfTex, tMaxY, tPrevOff));
            float lumaGate = 1.0 - smoothstep(0.060, 0.16, lumaDiff);
            float2 clampedHist = clamp(histFlow, minF + camB, maxF + camB);
            float histDiff = length((histFlow - fullOut) * px1080);
            float tW_flat = 0.68 * (1.0 - smoothstep(0.05, 0.52, histDiff)) * (1.0 - smoothstep(0.18, 0.72, ownQ));
            float staticResGate = 1.0 - smoothstep(0.12, 0.36, resMag);
            float tW_tex = 0.48 * staticResGate * (1.0 - smoothstep(0.03, 0.32, histDiff)) * smoothstep(0.42, 0.72, ownQ);
            float tW = occTemporalGate * prevDepthGate * lumaGate * max(tW_flat, tW_tex);
            float2 blendedOut = lerp(fullOut, clampedHist, tW);
            return blendedOut - camB;
        } else {
            outGeoTrust = 0.0;
        }
    }
    return outFlow;
}
float4 DenoiseHQATrousPacked(Texture2D<float4> packedSrc,float2 uv,float dilation,bool useTemporal,bool isHalfGrid,bool needCamB,out float2 outCamB,out float outCamConf,out float outCamDen,bool smoothQ,out float2 outMinF,out float2 outMaxF,out float outOccGate,out float outHalfSurf)
{
    outCamB = 0.0; outCamConf = 0.0; outCamDen = 1.0; outHalfSurf = 0.0;
    float2 size=float2(SizeOf(packedSrc));
    float2 step=rcp(size);
    float4 ownP=packedSrc.SampleLevel(Pnt, uv, 0);
    float2 own=ownP.xy;
    float ownQ=saturate(ownP.z);
    float izC=ownP.w;
    static const int2 ring[9]={int2(-1,-1),int2(0,-1),int2(1,-1),int2(-1,0),int2(0,0),int2(1,0),int2(-1,1),int2(0,1),int2(1,1)};
    static const float gw46[9]={0.38, 0.72, 0.38, 0.72, 1.0, 0.72, 0.38, 0.72, 0.38};
    static const float gw2[9] ={0.45, 0.78, 0.45, 0.78, 1.0, 0.78, 0.45, 0.78, 0.45};
    float2 dStep = step * dilation;
    float2 pf[9];
    float pq[9];
    float baseW[9];
    uint rawGuideMip = max(uint(HIGH), 2u);
    uint guideMip = (rawGuideMip > uint(0)) ? (rawGuideMip - uint(0)) : 0u;
    float occTemporalGate = 1.0;
            float gScaleY, gHalfTex, gCurrOff, gPrevOff;
            LumaPPParams(guideMip, gScaleY, gHalfTex, gCurrOff, gPrevOff);
            float gMaxY = gScaleY - gHalfTex;
            float luma = SampleLumaPP(uv, guideMip, gScaleY, gHalfTex, gMaxY, gCurrOff);
        [unroll]for(int i=0;i<9;++i) {
            float2 luv = uv + float2(ring[i]) * dStep;
            float4 tp = (i==4)?ownP:packedSrc.SampleLevel(Pnt, luv, 0);
                float lw = (i==4) ? 1.0 : saturate(1.0 - abs(SampleLumaPP(luv, guideMip, gScaleY, gHalfTex, gMaxY, gCurrOff) - luma)*3.5);
            bool ok = (i==4) || (lw >= 0.25);
            float q = saturate(tp.z);
            pf[i] = tp.xy;
            pq[i] = q;
            float kw = isHalfGrid ? gw2[i] : gw46[i];
            baseW[i] = ok ? kw*(0.45+0.55*lw)*(0.18+0.82*q) : 0.0;
        }
    float2 c5[5];
    uint cCount = 0u;
    bool ok1 = baseW[1] > 0.0; bool s0ok = ok1 || (baseW[0] > 0.0); c5[0] = s0ok ? (ok1 ? pf[1] : pf[0]) : float2(1e38, 1e38); cCount += uint(s0ok);
    bool ok3 = baseW[3] > 0.0; bool s1ok = ok3 || (baseW[6] > 0.0); c5[1] = s1ok ? (ok3 ? pf[3] : pf[6]) : float2(1e38, 1e38); cCount += uint(s1ok);
    c5[2] = pf[4]; cCount += 1u;
    bool ok5 = baseW[5] > 0.0; bool s3ok = ok5 || (baseW[2] > 0.0); c5[3] = s3ok ? (ok5 ? pf[5] : pf[2]) : float2(1e38, 1e38); cCount += uint(s3ok);
    bool ok7 = baseW[7] > 0.0; bool s4ok = ok7 || (baseW[8] > 0.0); c5[4] = s4ok ? (ok7 ? pf[7] : pf[8]) : float2(1e38, 1e38); cCount += uint(s4ok);
    float2 anchor = own;
    if (cCount >= 3u) {
        SortFlow5(c5);
        anchor = (cCount >= 4u) ? c5[2] : c5[1];
    }
    float2 px1080 = float2(W, H) * (1080.0 / max(float(H), 1080.0));
    float dSq[9];
    float nbrVarSum = 0.0, nbrW = 0.0;
    float varCap = lerp(2.5, 1.2, smoothstep(0.45, 0.80, ownQ));
    float2 minF = own, maxF = own;
    [unroll]for(int k=0;k<9;++k) {
        float2 d1080 = (pf[k] - anchor) * px1080;
        dSq[k] = dot(d1080, d1080);
        if (k != 4) {
            nbrVarSum += baseW[k] * min(dSq[k], varCap);
            nbrW += baseW[k];
        }
        if (baseW[k] > 0.0) { minF = min(minF, pf[k]); maxF = max(maxF, pf[k]); }
    }
    float nbrVar = nbrVarSum / max(nbrW, 1e-5);
    if (nbrW >= 2.0 && ownQ < 0.48 && dSq[4] > 9.0) {
        float outRatio = dSq[4] * rcp(max(nbrVar * 10.0 + 5.5, 5.5));
        baseW[4] *= lerp(1.0, 0.06, smoothstep(1.0, 2.5, outRatio));
    }
    float localVar = (nbrVarSum + baseW[4] * min(dSq[4], varCap)) / max(nbrW + baseW[4], 1e-5);
    float aSpeed = min(length(anchor * px1080), 12.0);
    float flatBoost = 1.0 - smoothstep(0.08, isHalfGrid ? 0.58 : 0.54, ownQ);
    bool activeRes = false;
    float resFlatPad = activeRes ? (0.56 * flatBoost) : 0.0;
    float spdPad = (dilation >= 3.0) ? ((aSpeed * 0.04) * (aSpeed * 0.04)) : ((aSpeed * 0.06) * (aSpeed * 0.06));
    float sigmaSq = (isHalfGrid ? (0.34 + 0.90 * flatBoost) : (0.32 + 0.52 * flatBoost)) + resFlatPad + localVar * (isHalfGrid ? (0.65 + 4.35 * flatBoost) : (0.65 + 3.40 * flatBoost)) + spdPad;
    float invSigL2 = 1.44269504 * rcp(sigmaSq);
    float2 sum=0.0; float sumQ=0.0; float total=0.0;
    float wTap[9];
    [unroll]for(int j=0;j<9;++j) {
        float flowGate = exp2(-dSq[j] * invSigL2);
        float weight = baseW[j] * flowGate;
        wTap[j] = weight;
        sum += pf[j] * weight;
        if (dilation <= 1.0 || smoothQ) sumQ += pq[j] * weight;
        total += weight;
    }
    float maxE0 = 2.0 * min(baseW[1], baseW[7]) - (wTap[1] + wTap[7]);
    float maxE1 = 2.0 * min(baseW[3], baseW[5]) - (wTap[3] + wTap[5]);
    float maxE2 = 2.0 * min(baseW[0], baseW[8]) - (wTap[0] + wTap[8]);
    float maxE3 = 2.0 * min(baseW[2], baseW[6]) - (wTap[2] + wTap[6]);
    [branch] if (max(max(maxE0, maxE1), max(maxE2, maxE3)) > 0.001) {
        static const int2 symPairs[4] = { int2(1,7), int2(3,5), int2(0,8), int2(2,6) };
        float maxEA[4] = { maxE0, maxE1, maxE2, maxE3 };
        [unroll] for (int pIdx = 0; pIdx < 4; ++pIdx) {
            if (maxEA[pIdx] > 0.001) {
                int ia = symPairs[pIdx].x, ib = symPairs[pIdx].y;
                float minBW = min(baseW[ia], baseW[ib]);
                float2 mid = 0.5 * (pf[ia] + pf[ib]);
                float2 devM = (mid - anchor) * px1080;
                float pairArg = 0.52 * dot(devM, devM) + 0.24 * (dSq[ia] + dSq[ib]);
                float wPair = minBW * exp2(-pairArg * invSigL2);
                float extraSym = max(2.0 * wPair - (wTap[ia] + wTap[ib]), 0.0);
                sum += mid * extraSym;
                if (dilation <= 1.0 || smoothQ) sumQ += 0.5 * (pq[ia] + pq[ib]) * extraSym;
                total += extraSym;
            }
        }
    }
    float invTotal = (total > 1e-5) ? rcp(total) : 0.0;
    float2 outFlow = (total>1e-5) ? (sum*invTotal) : anchor;
    outMinF = min(minF, outFlow);
    outMaxF = max(maxF, outFlow);
    outOccGate = occTemporalGate;
    float qOut;
    if (smoothQ && total > 1e-5) {
        float qBlend = smoothstep(0.14, 0.26, ownQ);
        qOut = lerp(ownQ, lerp(ownQ, sumQ * invTotal, 0.75), qBlend);
    } else {
        qOut = (dilation <= 1.0 && total>1e-5) ? max(ownQ, min(0.20, (sumQ*invTotal)*0.60)) : ownQ;
    }
    float geoTrust = 1.0;
        if (useTemporal) {
            outFlow = ApplyReBLURTemporal(uv, outFlow, ownQ, izC, activeRes, outCamB, outCamDen,
                                          outMinF, outMaxF, occTemporalGate, px1080, guideMip, geoTrust);
        }
    float packedQ = (useTemporal && geoTrust < 0.99) ? (-(1.0 - geoTrust) - 0.001) : ((ownP.z < 0.0) ? ownP.z : qOut);
    return float4(outFlow, packedQ, izC);
}
float4 DenoiseHQATrousPacked(Texture2D<float4> packedSrc,float2 uv,float dilation,bool useTemporal,bool isHalfGrid,bool needCamB,out float2 outCamB,out float outCamConf,out float outCamDen,bool smoothQ,out float2 outMinF,out float2 outMaxF,out float outOccGate)
{
    float dSurf;
    return DenoiseHQATrousPacked(packedSrc, uv, dilation, useTemporal, isHalfGrid, needCamB, outCamB, outCamConf, outCamDen, smoothQ, outMinF, outMaxF, outOccGate, dSurf);
}
float4 DenoiseHQATrousPacked(Texture2D<float4> packedSrc,float2 uv,float dilation,bool useTemporal,bool isHalfGrid,bool needCamB,out float2 outCamB,out float outCamConf,out float outCamDen,bool smoothQ=false)
{
    float2 dMin, dMax; float dOcc, dSurf;
    return DenoiseHQATrousPacked(packedSrc, uv, dilation, useTemporal, isHalfGrid, needCamB, outCamB, outCamConf, outCamDen, smoothQ, dMin, dMax, dOcc, dSurf);
}
float4 DenoiseHQATrousPacked(Texture2D<float4> packedSrc,float2 uv,float dilation,bool useTemporal,bool isHalfGrid)
{
    float2 dummyCamB, dMin, dMax; float dummyConf, dummyDen, dOcc, dSurf;
    return DenoiseHQATrousPacked(packedSrc, uv, dilation, useTemporal, isHalfGrid, false, dummyCamB, dummyConf, dummyDen, false, dMin, dMax, dOcc, dSurf);
}
float4 PS_Refine4(float4 pos,float2 uv)
{
    [branch] if((3 - 1) < 2)return 0.0;
        float depth=1.0;
        float iz=1.0;
        bool pyrSilGuard = false;
        bool blockOccLK = false;
        float2 lkShift = 0.0;
    float uniqueness=0.0; float2 camBase4=0.0;
        bool full4 = ((3 - 1) == 2);
        float2 flow=MatchAndRefine(tFlow8,uv,0,uniqueness,full4,false,iz,blockOccLK,pyrSilGuard,depth,lkShift,camBase4);
        if (full4) flow -= camBase4;
    return float4(flow, uniqueness, iz);
}
float4 PS_Filter4(float4 pos,float2 uv)
{
    if((3 - 1)<2)return 0.0;
    return FilterHQFlowPacked(tFine4A,uv,1.0,true);
}
float4 PS_Filter4M(float4 pos,float2 uv)
{
    if((3 - 1)!=2)return 0.0;
    return FilterHQFlowPacked(tFine4B,uv,2.0,false,true);
}
float4 PS_Filter4A1(float4 pos,float2 uv)
{
    if((3 - 1)!=2)return 0.0;
    return DenoiseHQATrousPacked(tFine4A,uv,8.0,false,false);
}
float4 PS_Filter4A2(float4 pos,float2 uv)
{
    if((3 - 1)!=2)return 0.0;
    float2 camB, minF, maxF; float camConf, camDen, occGate;
    float4 filt=DenoiseHQATrousPacked(tFine4B,uv,3.0,false,false,false,camB,camConf,camDen,true,minF,maxF,occGate);
    float filtQ = saturate(filt.z);
    float2 flowRes=filt.xy;
    float2 px1080 = float2(W, H) * (1080.0 / max(float(H), 1080.0));
    bool fineHist = FineHistoryValid();
    float packedZ = filt.z;
        float geoTrust = 1.0;
        uint rawGuideMip = max(uint(HIGH), 2u);
        uint guideMip = (rawGuideMip > uint(0)) ? (rawGuideMip - uint(0)) : 0u;
        flowRes = ApplyReBLURTemporal(uv, flowRes, filtQ, filt.w, camConf > 0.0, camB, camDen,
                                      min(minF, flowRes), max(maxF, flowRes), occGate, px1080, guideMip, geoTrust);
        if (geoTrust < 0.99) packedZ = -(1.0 - geoTrust) - 0.001;
    return float4(flowRes, packedZ, filt.w);
}
float4 PS_Filter4B(float4 pos,float2 uv)
{
    if((3 - 1)!=2)return 0.0;
    float2 camB; float camConf, camDen;
    float4 filt=DenoiseHQATrousPacked(tFine4A,uv,1.0,false,false,true,camB,camConf,camDen);
    return float4(filt.xy + camB, filt.zw);
}
void ReconstructHQFlowAndStats(Texture2D<float4> source,float2 uv,out float2 outFlow,out float outSpatialConf,out float outVarCurr,out float outGeoTrust)
{
    outFlow=0.0;outSpatialConf=1.0;outVarCurr=0.0;outGeoTrust=1.0;
    float2 size=float2(SizeOf(source));
    float2 invSize=rcp(size);
    float2 maxIdx=size-1.0;
    float2 position=uv*size-0.5;
    float2 base=floor(position),fraction=position-base;
    float2 uv00=(base+0.5)*invSize;
    float2 w0=1.0-fraction;
    float4 p[4];
    p[0]=source.SampleLevel(Pnt, uv00, 0);
    p[1]=source.SampleLevel(Pnt, uv00+float2(invSize.x,0.0), 0);
    p[2]=source.SampleLevel(Pnt, uv00+float2(0.0,invSize.y), 0);
    p[3]=source.SampleLevel(Pnt, uv00+invSize, 0);
        uint hMipRaw = (uint(HIGH) > uint(0)) ? (uint(HIGH) - uint(0)) : 0u;
        float hScaleY, hHalfTex, hCurrOff, hPrevOff;
        LumaPPParams(hMipRaw, hScaleY, hHalfTex, hCurrOff, hPrevOff);
        float hMaxY = hScaleY - hHalfTex;
        float centreLuma = SampleLumaPP(uv, hMipRaw, hScaleY, hHalfTex, hMaxY, hCurrOff);
    float2 sum=0.0;float total=0.0;
    float sumGeoTrust=0.0;
    float2 fSum=0.0; float fCount=0.0;
    float lSum=centreLuma, lSqSum=centreLuma*centreLuma;
    [unroll]for(int i=0;i<4;++i) {
        float2 corner=float2(i&1,i>>1);
        float2 atUV=(clamp(base+corner,0.0,maxIdx)+0.5)*invSize;
        float2 bilinear=lerp(w0,fraction,corner);
        float wB=bilinear.x*bilinear.y;
        float2 sampleFlow=p[i].xy;
        float sampleQ=saturate(p[i].z);
        float sampleGeoTrust=(p[i].z < 0.0) ? saturate(1.0 + p[i].z + 0.001) : 1.0;
            float luma=SampleLumaPP(atUV,hMipRaw,hScaleY,hHalfTex,hMaxY,hCurrOff);
        lSum+=luma; lSqSum+=luma*luma;
        float dL=luma-centreLuma;
        float lumaW=0.06+0.94*exp2(-dL*dL*32.0);
        float weight=wB*lumaW*(0.30+0.70*sampleQ);
        float samePlane=1.0;
        fSum += sampleFlow * samePlane;
        fCount += samePlane;
        sum+=sampleFlow*weight;
        sumGeoTrust+=sampleGeoTrust*weight;
        total+=weight;
    }
        float invTotal = (total > 1e-5) ? rcp(total) : 0.0;
        outFlow = (total > 1e-5) ? (sum * invTotal) : source.SampleLevel(Pnt, uv, 0).xy;
        outGeoTrust = (total > 1e-5) ? saturate(sumGeoTrust * invTotal) : 1.0;
    float2 avgF = (fCount > 0.5) ? (fSum * rcp(fCount)) : outFlow;
    float flowMag = length(outFlow);
    float sDiff = distance(outFlow, avgF);
    float spatialAllow = flowMag * 0.20 + float2((1.0/W), (1.0/H)).x * 1.5;
    outSpatialConf = 1.0 - smoothstep(spatialAllow, spatialAllow * 3.0, sDiff);
    outVarCurr = max(0.0, (lSqSum * 0.2) - (lSum * 0.2) * (lSum * 0.2));
}
void ExportFineGridHelper(Texture2D<float4> src, float2 uv, out float2 outFlow, out float outConf)
{
    outFlow = 0.0; outConf = 0.0;
    float spatialConf = 1.0, varCurr = 0.0, geoTrust = 1.0;
    ReconstructHQFlowAndStats(src, uv, outFlow, spatialConf, varCurr, geoTrust);
    if (FRAME_COUNT == 0) { outConf = 0.0; return; }
    float2 prevUV = uv + outFlow;
    if (IsOOB(prevUV)) { outConf = 0.0; return; }
    float photoConf = ComputeHQPhotoPatternConf(uv, prevUV, varCurr);
    outConf = saturate(geoTrust * spatialConf * photoConf);
}
void PS_ExportFlow4(float4 pos, float2 uv, out float2 outFlow, out float outConf)
{
    ExportFineGridHelper(tFine4B, uv, outFlow, outConf);
}
float4 PS_StoreResolution(float4 pos, float2 uv)
{
    return float4(float((3 - 1)),float((uint(FRAME_COUNT)&0xfffffu)+1u),W,H);
}

#define TEXEL if (any(id >= outSize)) return; const float4 pos = float4(id + 0.5, 0.0, 1.0); const float2 uv = pos.xy / float2(outSize)
[numthreads(8, 8, 1)] void Luma5(uint2 id : SV_DispatchThreadID)
{
    TEXEL; const bool odd = (FRAME_COUNT & 1u) != 0u;
    if (odd ? uv.y < 0.5 : uv.y >= 0.5) return;
    Out0[id] = SampleCurrLumaRaw(float2(uv.x, odd ? uv.y * 2.0 - 1.0 : uv.y * 2.0), 4u);
}
[numthreads(8, 8, 1)] void Flow128(uint2 id : SV_DispatchThreadID) { TEXEL; Out0[id] = float4(PS_ComputeFlow128(pos, uv), 0.0, 0.0); }
[numthreads(8, 8, 1)] void Flow64(uint2 id : SV_DispatchThreadID) { TEXEL; Out0[id] = float4(PS_UpscaleFlow64(pos, uv), 0.0, 0.0); }
[numthreads(8, 8, 1)] void Median64(uint2 id : SV_DispatchThreadID) { TEXEL; Out0[id] = float4(PS_MedianPass64(pos, uv), 0.0, 0.0); }
[numthreads(8, 8, 1)] void Flow32(uint2 id : SV_DispatchThreadID) { TEXEL; Out0[id] = float4(PS_UpscaleFlow32(pos, uv), 0.0, 0.0); }
[numthreads(8, 8, 1)] void Median32(uint2 id : SV_DispatchThreadID) { TEXEL; Out0[id] = float4(PS_MedianPass32(pos, uv), 0.0, 0.0); }
[numthreads(8, 8, 1)] void Flow16(uint2 id : SV_DispatchThreadID) { TEXEL; Out0[id] = float4(PS_UpscaleFlow16(pos, uv), 0.0, 0.0); }
[numthreads(8, 8, 1)] void Median16(uint2 id : SV_DispatchThreadID) { TEXEL; Out0[id] = float4(PS_MedianPass16(pos, uv), 0.0, 0.0); }
[numthreads(8, 8, 1)] void Median8(uint2 id : SV_DispatchThreadID) { TEXEL; Out0[id] = float4(PS_MedianPass8A(pos, uv), 0.0, 0.0); }
[numthreads(8, 8, 1)] void Flow8(uint2 id : SV_DispatchThreadID) { TEXEL; float2 f; float u; PS_UpscaleFlow8(pos, uv, f, u); Out0[id] = float4(f, 0.0, 0.0); Out1[id] = u; }
[numthreads(8, 8, 1)] void Refine4(uint2 id : SV_DispatchThreadID) { TEXEL; Out0[id] = PS_Refine4(pos, uv); }
[numthreads(8, 8, 1)] void Filter4(uint2 id : SV_DispatchThreadID) { TEXEL; Out0[id] = PS_Filter4(pos, uv); }
[numthreads(8, 8, 1)] void Filter4M(uint2 id : SV_DispatchThreadID) { TEXEL; Out0[id] = PS_Filter4M(pos, uv); }
[numthreads(8, 8, 1)] void Filter4A1(uint2 id : SV_DispatchThreadID) { TEXEL; Out0[id] = PS_Filter4A1(pos, uv); }
[numthreads(8, 8, 1)] void Filter4A2(uint2 id : SV_DispatchThreadID) { TEXEL; Out0[id] = PS_Filter4A2(pos, uv); }
[numthreads(8, 8, 1)] void Filter4B(uint2 id : SV_DispatchThreadID) { TEXEL; Out0[id] = PS_Filter4B(pos, uv); }
[numthreads(8, 8, 1)] void Export(uint2 id : SV_DispatchThreadID) { TEXEL; float2 f; float c; PS_ExportFlow4(pos, uv, f, c); Out0[id] = float4(f, 0.0, 0.0); Out1[id] = c; }
[numthreads(1, 1, 1)] void Store(uint2 id : SV_DispatchThreadID) { TEXEL; Out0[id] = PS_StoreResolution(pos, uv); }
// In the picture's pixels, with how sure it is, as the other way has it
[numthreads(8, 8, 1)] void Give(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= outSize)) return;
    const int3 at = int3(min(id, uint2(SizeOf(tFlowHQ)) - 1u), 0);
    float2 f = tFlowHQ.Load(at).xy * float2(W, H); float c = tConfidenceHQ.Load(at).x;
    if (!all(isfinite(f)) || (cutKnown != 0u && tCut.Load(int3(0, 0, 0)) != 0u)) { f = 0.0; c = 0.0; }
    Out0[id] = float4(f, c, c);
}
#endif
