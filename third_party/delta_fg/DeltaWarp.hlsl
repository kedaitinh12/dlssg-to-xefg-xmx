// SPDX-License-Identifier: GPL-3.0-or-later
// Based on Valarck82/Delta-FG Build 58 (commit e8aaf00, kernels/DeltaWarp.comp, -DOPTICAL).
// Rewritten XeFG warp + U-Net input shader in HLSL (cs_6_4) for D3D12 and vkd3d-proton,
// supporting all 8 depth-enabled variants of model 18 (7423/7417/7444/7420) and model 16
// (7472/7445/7440/7478) via MODEL16, PACKED, and HOLE_MINUS defines.
// FULL_MOTION: the two of model 18 for motion vectors of the output's size (7430, 7421 with PACKED), which look for nothing. The tests
// compare the motion map's route with them.

#ifdef MODEL16
#define DELTA_WARP_ROOT_SIG \
    "RootFlags(0)," \
    "DescriptorTable(" \
        "SRV(t0, numDescriptors=1, space=0, flags=0)," \
        "SRV(t8, numDescriptors=1, space=0, flags=0)," \
        "SRV(t9, numDescriptors=1, space=0, flags=0)," \
        "UAV(u0, numDescriptors=1, space=0, flags=0)," \
        "UAV(u1, numDescriptors=1, space=0, flags=0)," \
        "UAV(u2, numDescriptors=1, space=0, flags=0)," \
        "UAV(u3, numDescriptors=1, space=0, flags=0)," \
        "UAV(u4, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t2, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t3, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t4, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t6, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(" \
        "CBV(b1, numDescriptors=1, space=0, flags=0)," \
        "CBV(b2, numDescriptors=1, space=0, flags=0)," \
        "CBV(b3, numDescriptors=1, space=0, flags=0)," \
        "CBV(b4, numDescriptors=1, space=0, flags=0)," \
        "SRV(t7, numDescriptors=1, space=0, flags=0))," \
    "RootConstants(num32BitConstants=51, b6, space=0)," \
    "StaticSampler(s0," \
        "filter=FILTER_MIN_MAG_MIP_LINEAR," \
        "addressU=TEXTURE_ADDRESS_CLAMP," \
        "addressV=TEXTURE_ADDRESS_CLAMP," \
        "addressW=TEXTURE_ADDRESS_WRAP," \
        "mipLODBias=0.0f," \
        "maxAnisotropy=16," \
        "comparisonFunc=COMPARISON_LESS_EQUAL," \
        "borderColor=STATIC_BORDER_COLOR_OPAQUE_WHITE," \
        "minLOD=0.0f," \
        "maxLOD=3.402823466e+38f)"
#else
#define DELTA_WARP_ROOT_SIG \
    "RootFlags(0)," \
    "DescriptorTable(" \
        "SRV(t0, numDescriptors=1, space=0, flags=0)," \
        "SRV(t8, numDescriptors=1, space=0, flags=0)," \
        "UAV(u0, numDescriptors=1, space=0, flags=0)," \
        "UAV(u1, numDescriptors=1, space=0, flags=0)," \
        "UAV(u2, numDescriptors=1, space=0, flags=0)," \
        "UAV(u3, numDescriptors=1, space=0, flags=0)," \
        "UAV(u4, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t2, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t3, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t4, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t5, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(" \
        "CBV(b1, numDescriptors=1, space=0, flags=0)," \
        "CBV(b2, numDescriptors=1, space=0, flags=0)," \
        "CBV(b3, numDescriptors=1, space=0, flags=0)," \
        "CBV(b4, numDescriptors=1, space=0, flags=0)," \
        "SRV(t6, numDescriptors=1, space=0, flags=0))," \
    "RootConstants(num32BitConstants=51, b6, space=0)," \
    "StaticSampler(s0," \
        "filter=FILTER_MIN_MAG_MIP_LINEAR," \
        "addressU=TEXTURE_ADDRESS_CLAMP," \
        "addressV=TEXTURE_ADDRESS_CLAMP," \
        "addressW=TEXTURE_ADDRESS_WRAP," \
        "mipLODBias=0.0f," \
        "maxAnisotropy=16," \
        "comparisonFunc=COMPARISON_LESS_EQUAL," \
        "borderColor=STATIC_BORDER_COLOR_OPAQUE_WHITE," \
        "minLOD=0.0f," \
        "maxLOD=3.402823466e+38f)"
#endif

struct RootConstants
{
    float4 C[12];
#ifdef MODEL16
    uint unused0;
    float when;
    float flowScale;
#else
    uint hdr;
    uint unused;
    float when;
#endif
};

#ifdef __spirv__
[[vk::push_constant]]
#endif
ConstantBuffer<RootConstants> pass_cb : register(b6);

cbuffer PackedConvolutionWeights : register(b2)
{
    uint4 W[80];
};

cbuffer ScaleCoefficients : register(b3)
{
    float4 scale[4];
};

cbuffer BiasCoefficients : register(b4)
{
    float4 bias[4];
};

ByteAddressBuffer fd : register(t0);
ByteAddressBuffer sd : register(t8);
#ifdef MODEL16
ByteAddressBuffer pfd : register(t9);
#endif

Texture2D<float4> frameA : register(t2);
Texture2D<float4> frameB : register(t3);
Texture2D<float2> motion : register(t4);
#ifdef MODEL16
Texture2D<float> depth : register(t6);
Texture2D<float> noise : register(t7);
#else
Texture2D<float> depth : register(t5);
Texture2D<float> noise : register(t6);
#endif

RWTexture2DArray<uint4> netIn : register(u0);
RWTexture2D<float4> opticalA : register(u1);
RWTexture2D<float4> opticalB : register(u2);
RWTexture2D<float4> warpA : register(u3);
#ifndef PACKED
RWTexture2D<float4> warpB : register(u4);
#endif

SamplerState smp : register(s0);

static const float E = 0.50010001659393310546875f;

#define EDGE(v, lo, hi) min(max((v), (lo)), (hi))
#define FROM(origin, v) ((origin) + (v))
#define SAT(x) clamp((x), 0.0f, 1.0f)
#define KEY(w, code) (((w) & 0xFFFF0000u) | ((code) & 0xFFFFu))

float2 UnpackHalf2x16(uint v)
{
    return float2(f16tof32(v), f16tof32(v >> 16u));
}

float3 pq(float3 c)
{
    const float3 e = exp2(log2(c) * 0.0126833133399486541748046875f);
    return min(exp2(log2(max(e - 0.8359375f, 0.0f) / (18.8515625f - e * 18.6875f)) * 2.8533611297607421875f) * 4.589730739593505859375f, 1.0f);
}

uint4 load4(uint i)
{
    return sd.Load4(i * 4u);
}

uint hole(float z)
{
#ifdef HOLE_MINUS
    return 0x80000000u | (min(asuint(1000.0f - z) - 0x4479C000u, 0x7FFFu) << 16u);
#else
    return 0x80000000u | (min(asuint(1000.0f + z) - 0x447A0000u, 0x7FFFu) << 16u);
#endif
}

uint nearest(uint c, uint ul, uint ur, uint dl, uint dr)
{
    return max(max(max(ul, ur), max(dl, dr)), c);
}

#ifdef MODEL16
float2 m16Corner(int2 c, float weight, uint gw, uint gh, uint fpitch, float2 R, out bool landed)
{
    const uint x = pfd.Load((gw * uint(c.y) + uint(c.x)) * 4u);
    landed = (x != 0u);
    if (landed)
    {
        const uint y = pfd.Load((gw * uint(c.y) + uint(c.x) + gw * gh) * 4u);
        return float2(f16tof32(x), (y == 0u) ? 0.0f : f16tof32(y)) * weight;
    }
    const float2 raw = UnpackHalf2x16(fd.Load(((fpitch * uint(c.y) + uint(c.x)) * 2u) * 4u));
    const float k = (pass_cb.flowScale * weight) * pass_cb.when;
    return float2((raw.x * R.x) * k, (k * R.y) * raw.y);
}
#endif

[RootSignature(DELTA_WARP_ROOT_SIG)]
[numthreads(8, 16, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    const uint2 id = dispatchThreadId.xy;
    const uint4 rect = asuint(pass_cb.C[7]);
    if ((id.x >= rect.x && id.x < rect.z) || (id.y >= rect.y && id.y < rect.w))
    {
        netIn[uint3(id, 0u)] = uint4(0u, 0u, 0u, 0u);
        return;
    }
    if (id.x >= rect.z || id.y >= rect.w)
        return;

    const uint2 p = id * 2u;
    const uint2 size = asuint(pass_cb.C[2]).xy;
    const uint4 ra = asuint(pass_cb.C[0]);
    const uint4 rb = asuint(pass_cb.C[1]);
    const uint4 fsz = asuint(pass_cb.C[9]);
    const uint fpitch = asuint(pass_cb.C[11]).z;
#ifdef MODEL16
    const uint hdrFlag = asuint(pass_cb.C[11]).w;
    const float2 m16R = float2(fsz.xy) / float2(fsz.zw);
    const float2 m16D = float2(size) / float2(fsz.xy);
    const float m16Rt = (1.0f - pass_cb.when) / pass_cb.when;
    const int2 m16Max = int2(fsz.xy) - 1;
    const bool m16UseWin = (m16R.x <= 1.0f && m16R.y <= 1.0f);
    int2 m16Win0 = int2(0, 0);
    float2 m16CellVal[9];
    bool m16CellLand[9];
    if (m16UseWin)
    {
        const precise float2 fp0 = max(mad(m16R, float2(p) + 0.5f, float2(-0.5f, -0.5f)), float2(0.0f, 0.0f));
        m16Win0 = int2(floor(fp0));
        [unroll]
        for (int dy = 0; dy < 3; ++dy)
        {
            const uint cy = uint(clamp(m16Win0.y + dy, 0, m16Max.y));
            [unroll]
            for (int dx = 0; dx < 3; ++dx)
            {
                const uint cx = uint(clamp(m16Win0.x + dx, 0, m16Max.x));
                const uint idx = uint(dy * 3 + dx);
                const uint x = pfd.Load((fsz.x * cy + cx) * 4u);
                m16CellLand[idx] = (x != 0u);
                if (m16CellLand[idx])
                {
                    const uint y = pfd.Load((fsz.x * cy + cx + fsz.x * fsz.y) * 4u);
                    m16CellVal[idx] = float2(f16tof32(x), (y == 0u) ? 0.0f : f16tof32(y));
                }
                else
                {
                    m16CellVal[idx] = UnpackHalf2x16(fd.Load(((fpitch * cy + cx) * 2u) * 4u));
                }
            }
        }
    }
#else
    const uint2 fmx = fsz.xy - 1u;
    const float2 fs = float2(fmx) / float2(fsz.zw - 1u);
#endif
    const float4 off = float4(float2(ra.xy), float2(rb.xy));
    const float4 inv = float4(pass_cb.C[10].zw, pass_cb.C[11].xy);
    const float4 lo = off + E;
    const float4 hi = float4(float2(ra.zw + ra.xy), float2(rb.zw + rb.xy)) - E;
    const int2 msz = int2(asuint(pass_cb.C[3]).xy);
    const int2 ssz = int2(asuint(pass_cb.C[4]).xy);
    const int2 smx = ssz - 1;
    const int4 org = int4(asuint(pass_cb.C[8]));
    const float tr = pass_cb.when / (1.0f - pass_cb.when);

    float2 pos[2];
#ifndef MODEL16
    float2 ff[2];
    uint2 f0[2];
    uint r0[2];
    uint r1[2];
#endif
    int2 mv[2];
    float4 at[2];

    [unroll]
    for (uint i = 0u; i < 2u; ++i)
    {
        const uint2 q = p + i;
#ifndef MODEL16
        const float2 f = fs * float2(q);
        ff[i] = frac(f);
        f0[i] = uint2(int2(floor(f)));
        // The last column reads the last two with all the weight on the second
        if (f0[i].x >= fmx.x)
        {
            f0[i].x = fmx.x - 1u;
            ff[i].x = 1.0f;
        }
        r0[i] = fpitch * min(f0[i].y, fmx.y);
        r1[i] = fpitch * min(f0[i].y + 1u, fmx.y);
#endif
        pos[i] = float2(q) + 0.5f;
        at[i] = FROM(off, pos[i].xyxy);
        // Precise: a driver may swap the products too, and a pixel right between two vectors would take the other one
#ifdef FULL_MOTION
        mv[i] = int2(q);
#else
        const precise float2 cell = pass_cb.C[2].zw * pos[i] * float2(msz) + pass_cb.C[5].zw;
        mv[i] = int2(floor(cell));
#endif
    }

    // Nearest projected motion vector around each pixel: the 4 pixels share a window of 4 x 4 except at borders
    uint best[4];
#ifdef FULL_MOTION
    best[0] = best[1] = best[2] = best[3] = 4u; // the pixel's own
#else
    const int2 w0 = mv[0] - 1;
    const int2 dm = mv[1] - mv[0];
    if (all(w0 >= int2(0, 0)) && all((w0 + 3) < min(msz, ssz)) && all(uint2(dm) <= uint2(1u, 1u)))
    {
        uint4 r[4];
        const uint b = uint(ssz.x * w0.y + w0.x);
        [unroll]
        for (uint i = 0u; i < 4u; ++i)
            r[i] = load4(b + uint(ssz.x) * i);

        const uint4 m = min(min(r[0], r[1]), min(r[2], r[3]));
        [branch]
        if (min(min(m.x, m.y), min(m.z, m.w)) < 0x80000000u)
        {
            [unroll]
            for (int i = 0; i < 4; ++i)
            {
                [unroll]
                for (int j = 0; j < 4; ++j)
                {
                    if (r[i][j] == 0u)
                        r[i][j] = hole(depth.Load(int3(w0 + org.zw + int2(j, i), 0)));
                    else
                        r[i][j] &= 0x7FFFFFFFu;
                }
            }
        }

        const bool2 s = (dm == int2(1, 1));
        uint3 c1[4];
        [unroll]
        for (uint i = 0u; i < 4u; ++i)
            c1[i] = s.x ? r[i].yzw : r[i].xyz;

        const uint3 a0 = s.y ? r[1].xyz : r[0].xyz;
        const uint3 a1 = s.y ? r[2].xyz : r[1].xyz;
        const uint3 a2 = s.y ? r[3].xyz : r[2].xyz;
        const uint3 b0 = s.y ? c1[1] : c1[0];
        const uint3 b1 = s.y ? c1[2] : c1[1];
        const uint3 b2 = s.y ? c1[3] : c1[2];

        #define PICK(u, c, d) nearest(KEY((c).y, 4u), KEY((u).x, 0u), KEY((u).z, 1u), KEY((d).x, 2u), KEY((d).z, 3u))
        best[0] = PICK(r[0], r[1], r[2]);
        best[1] = PICK(c1[0], c1[1], c1[2]);
        best[2] = PICK(a0, a1, a2);
        best[3] = PICK(b0, b1, b2);
        #undef PICK
    }
    else
    {
        [unroll]
        for (uint i = 0u; i < 4u; ++i)
        {
            const int2 m = int2(mv[i & 1u].x, mv[i >> 1u].y);
            [unroll]
            for (uint k = 0u; k < 5u; ++k)
            {
                const int2 t = m + int2((0x188u >> (2u * k)) & 3u, (0x1A0u >> (2u * k)) & 3u) - 1;
                const int2 u = clamp(t, int2(0, 0), smx);
                const uint w = sd.Load(uint(ssz.x * u.y + u.x) * 4u);
                const int2 dcoord = (k == 4u) ? (t + org.zw) : clamp(t + org.zw, org.zw, org.zw + msz - 1);
                const uint v = KEY(w == 0u ? hole(depth.Load(int3(dcoord, 0))) : (w & 0x7FFFFFFFu), k);
                best[i] = (k == 0u) ? v : max(best[i], v);
            }
        }
    }
#endif

#ifdef MODEL16
    uint word[20];
#else
    uint word[19];
#endif
    [unroll]
    for (uint i = 0u; i < 4u; ++i)
    {
        const uint2 s = uint2(i & 1u, i >> 1u);
        const uint2 q = p + s;
        const float4 pp = float4(at[s.x].x, at[s.y].y, at[s.x].z, at[s.y].w);
        const float2 here = float2(pos[s.x].x, pos[s.y].y);

        // Optical flow
#ifdef MODEL16
        const precise float2 fp = max(mad(m16R, float2(q) + 0.5f, float2(-0.5f, -0.5f)), float2(0.0f, 0.0f));
        const float2 f = frac(fp);
        const float2 g = 1.0f - f;
        const int2 c0 = int2(floor(fp));
        const float wf[4] = { g.y * g.x, g.y * f.x, g.x * f.y, f.y * f.x };
        float2 cv[4];
        bool landed[4];
        if (m16UseWin)
        {
            const bool2 d0 = c0 > m16Win0;
            [unroll]
            for (int ci = 0; ci < 4; ++ci)
            {
                // Constant places of the window, and a choice between them: an index that depends on the pixel would put the
                // window in memory
                const uint idx = uint((ci >> 1) * 3 + (ci & 1));
                landed[ci] = d0.y ? (d0.x ? m16CellLand[idx + 4u] : m16CellLand[idx + 3u]) : (d0.x ? m16CellLand[idx + 1u] : m16CellLand[idx]);
                const float2 cellVal = d0.y ? (d0.x ? m16CellVal[idx + 4u] : m16CellVal[idx + 3u]) : (d0.x ? m16CellVal[idx + 1u] : m16CellVal[idx]);
                if (landed[ci])
                {
                    cv[ci] = cellVal * wf[ci];
                }
                else
                {
                    const float k = (pass_cb.flowScale * wf[ci]) * pass_cb.when;
                    cv[ci] = float2((cellVal.x * m16R.x) * k, (k * m16R.y) * cellVal.y);
                }
            }
        }
        else
        {
            const int2 c00 = clamp(c0, int2(0, 0), m16Max);
            const int2 c10 = clamp(c0 + int2(1, 0), int2(0, 0), m16Max);
            const int2 c01 = clamp(c0 + int2(0, 1), int2(0, 0), m16Max);
            const int2 c11 = clamp(c0 + int2(1, 1), int2(0, 0), m16Max);
            cv[0] = m16Corner(c00, wf[0], fsz.x, fsz.y, fpitch, m16R, landed[0]);
            cv[1] = m16Corner(c10, wf[1], fsz.x, fsz.y, fpitch, m16R, landed[1]);
            cv[2] = m16Corner(c01, wf[2], fsz.x, fsz.y, fpitch, m16R, landed[2]);
            cv[3] = m16Corner(c11, wf[3], fsz.x, fsz.y, fpitch, m16R, landed[3]);
        }
        const float2 flow = ((cv[0] + cv[1]) + cv[2]) + cv[3];
        const precise float2 opA = mad(-m16D, flow, pp.xy);
        const precise float2 opB = mad(m16Rt * flow, m16D, pp.zw);
        const float4 op = inv * EDGE(float4(opA, opB), lo, hi);
        float bestW = 0.0f;
        float flowMask = 0.0f;
        [unroll]
        for (int ci = 0; ci < 4; ++ci)
        {
            if (wf[ci] > bestW)
            {
                bestW = wf[ci];
                flowMask = landed[ci] ? 1.0f : 0.0f;
            }
        }
#else
        const float2 f = float2(ff[s.x].x, ff[s.y].y);
        const float2 g = 1.0f - f;
        const uint ia = (r0[s.y] + f0[s.x].x) * 2u;
        const uint ic = (r1[s.y] + f0[s.x].x) * 2u;
        const uint4 ab = fd.Load4(ia * 4u);
        const uint4 cd = fd.Load4(ic * 4u);
        const float4 flow =
            ((float4(UnpackHalf2x16(ab.z), UnpackHalf2x16(ab.w)) * (g.y * f.x) +
              float4(UnpackHalf2x16(ab.x), UnpackHalf2x16(ab.y)) * (g.y * g.x)) +
             float4(UnpackHalf2x16(cd.x), UnpackHalf2x16(cd.y)) * (g.x * f.y)) +
            float4(UnpackHalf2x16(cd.z), UnpackHalf2x16(cd.w)) * (f.y * f.x);
        const float4 op = inv * EDGE(pass_cb.C[11].w * flow + pp, lo, hi);
#endif

        // Motion vector of the nearest one, or the game's where nothing landed
        const uint k = (best[i] & 7u) * 2u;
        const int2 n = clamp(
            int2(mv[s.x].x, mv[s.y].y) - 1 + int2((0x188u >> k) & 3u, (0x1A0u >> k) & 3u),
            int2(0, 0), msz - 1);
        const uint ni = uint(ssz.x * n.y + n.x);
        const uint wx = sd.Load(ni * 4u);
        float2 v = float2(0.0f, 0.0f);
        float mask = 0.0f;
        if (wx != 0u)
        {
            const uint wy = sd.Load((ni + uint(ssz.y * ssz.x)) * 4u);
            v = float2(f16tof32(wx), wy == 0u ? 0.0f : f16tof32(wy));
            mask = 1.0f;
            const float2 e1 = abs(pass_cb.C[2].zw * 2.0f * (here - pass_cb.C[6].zw * v) - 1.0f);
            const float m1 = max(e1.x, e1.y);
            // XeFG drops them little by little near the border
            [branch]
            if (!(m1 <= 0.899999f))
            {
                const float2 e0 = abs(here * 2.0f * pass_cb.C[2].zw - 1.0f);
                const float e = clamp((max(e0.x, e0.y) - 0.800000011920928955078125f) * 5.000000476837158203125f + 0.25f, 0.0f, 1.0f) * 0.099000036716461181640625f;
                if (!(1.0f - clamp(((-0.89999997615814208984375f - e) + m1) / (0.10000002384185791015625f - e), 0.0f, 1.0f) >= noise.Load(int3(int2(q & 31u), 0))))
                    mask = 0.0f;
            }
        }
        if (mask == 0.0f)
            v = pass_cb.C[5].xy * motion.Load(int3(org.xy + n, 0));

        float3 mA = float3(0.0f, 0.0f, 0.0f);
        float3 mB = float3(0.0f, 0.0f, 0.0f);
        [branch]
        if (all(q < size))
        {
#ifdef MODEL16
            const precise float2 mvA = mad(tr * v, pass_cb.C[6].zw, pp.xy);
            const precise float2 mvB = mad(-pass_cb.C[6].zw, v, pp.zw);
            mA = frameA.SampleLevel(smp, EDGE(mvA, lo.xy, hi.xy) * inv.xy, 0.0f).xyz;
            mB = frameB.SampleLevel(smp, EDGE(mvB, lo.zw, hi.zw) * inv.zw, 0.0f).xyz;
#else
            mA = frameA.SampleLevel(smp, EDGE(pp.xy + tr * v * pass_cb.C[6].zw, lo.xy, hi.xy) * inv.xy, 0.0f).xyz;
            mB = frameB.SampleLevel(smp, EDGE(pp.zw - pass_cb.C[6].zw * v, lo.zw, hi.zw) * inv.zw, 0.0f).xyz;
#endif
        }
#ifdef PACKED
        warpA[q] = float4(mA, mB.z);
#else
        warpA[q] = float4(mA, 0.0f);
        warpB[q] = float4(mB, 0.0f);
#endif

        float3 c[6];
        c[0] = SAT(mA);
        c[1] = SAT(mB);
#ifdef MODEL16
        c[2] = float3(0.0f, 0.0f, 0.0f);
        c[3] = float3(0.0f, 0.0f, 0.0f);
        [branch]
        if (all(q < size))
        {
            c[2] = SAT(frameA.SampleLevel(smp, op.xy, 0.0f).xyz);
            c[3] = SAT(frameB.SampleLevel(smp, op.zw, 0.0f).xyz);
        }
#else
        c[2] = SAT(frameA.SampleLevel(smp, op.xy, 0.0f).xyz);
        c[3] = SAT(frameB.SampleLevel(smp, op.zw, 0.0f).xyz);
#endif
#ifdef PACKED
        opticalA[q] = float4(c[2], mB.x);
        opticalB[q] = float4(c[3], mB.y);
#else
        opticalA[q] = float4(c[2], 0.0f);
        opticalB[q] = float4(c[3], 0.0f);
#endif
        c[4] = SAT(frameA.Load(int3(int2(FROM(ra.xy, q)), 0)).xyz);
        c[5] = SAT(frameB.Load(int3(int2(FROM(rb.xy, q)), 0)).xyz);

        [branch]
#ifdef MODEL16
        if (hdrFlag == 1u)
#else
        if (pass_cb.hdr == 1u)
#endif
        {
            [unroll]
            for (uint ch = 0u; ch < 6u; ++ch)
                c[ch] = pq(c[ch]);
        }

        [unroll]
        for (uint ch = 0u; ch < 6u; ++ch)
        {
            const uint3 b = uint3(c[ch] * 255.0f);
            [unroll]
            for (uint j = 0u; j < 3u; ++j)
            {
                const uint o = ch * 3u + j + (ch > 3u ? 1u : 0u);
                word[o] = (i == 0u) ? b[j] : ((b[j] << (8u * i)) | word[o]);
            }
        }
        const uint bm = (mask == 0.0f) ? 0u : (255u << (8u * i));
        word[12] = (i == 0u) ? bm : (bm | word[12]);
#ifdef MODEL16
        const uint bfm = (flowMask == 0.0f) ? 0u : (255u << (8u * i));
        word[19] = (i == 0u) ? bfm : (bfm | word[19]);
#endif
    }

    int4 acc[4];
    [unroll]
    for (uint i = 0u; i < 4u; ++i)
        acc[i] = int4(0, 0, 0, 0);

    [unroll]
    for (uint k = 0u; k < 20u; ++k)
    {
#ifdef MODEL16
        const uint v = word[k] ^ 0x80808080u;
#else
        const uint v = (k < 19u) ? (word[k] ^ 0x80808080u) : 0x80808080u;
#endif
        [unroll]
        for (uint i = 0u; i < 4u; ++i)
        {
            [unroll]
            for (uint j = 0u; j < 4u; ++j)
                acc[i][j] = dot4add_i8packed(v, W[k * 4u + i][j], acc[i][j]);
        }
    }

    uint4 o;
    [unroll]
    for (uint i = 0u; i < 4u; ++i)
    {
        const uint4 b = uint4(clamp(scale[i] * float4(acc[i]) + bias[i], 0.0f, 127.0f));
        o[i] = b.x | (b.y << 8u) | (b.z << 16u) | (b.w << 24u);
    }
    netIn[uint3(id, 0u)] = o;
}
