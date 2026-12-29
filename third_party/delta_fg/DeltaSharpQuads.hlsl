// SPDX-License-Identifier: GPL-3.0-or-later
// Based on Valarck82/Delta-FG Build 69/71 (kernels/DeltaSharpQuads.comp, GPL-3.0) and
// FakeMichau's SharpBlend.hlsl (dlssg-to-xefg build 25).
// D3D12 "Sharper motion" 2x2 quad composition shader (cs_6_4, -DCOLUMNS) -> D12SharpQuads.dxil (+ Tier 4 LIST/HUD variants).

// HUDLESS: with the game's interface added afterwards (DeltaHudless.hlsli), for XeFG's composition mode 4.
// Without COLUMNS it goes by the splat that XeFG's warp has read, whichever wrote it: XeFG's own, the padded one, model 16's.
// FULL, only without COLUMNS: for motion vectors of the output's size, whose splat has a cell for every pixel.

cbuffer SharpQuadsParams : register(b0)
{
#ifdef HUDLESS
    uint4 shown;        // origin of the newer frame with its interface in xy
#else
    uint4 unused0;
#endif
    uint4 source;       // origin of the two unmoved frames in zw, with HUDLESS of the newer one without its interface in xy
    uint4 origin;       // of the image to write
    uint4 limit;        // its size
    uint4 splat;        // word 18 = cols row stride (w[16] + 1, without COLUMNS w[16]), word 19 = cols rows (w[17]); with FULL, the jitter in xy
    float4 inverse;
    float4 flowStep;
    uint4 flowLast;     // word 31 = HUD pair stamp (0 when HUD off)
    float4 size;
    float4 cells;
    float4 motionScale;
    int4 motionOrigin;
    float4 flowFrame;   // DeltaFlow.hlsli
    uint4 pad0;
    uint turn;          // word 56, DeltaTurn.hlsli
    uint stills;        // word 57: not 0 for what stands still on the screen (StillShadows)
    uint edge;          // word 58, SHARP_EDGE
    uint pad1;
    uint mapStride;     // word 60
    uint mapRows;       // word 61
    uint tilesX;        // word 62
    uint tilesY;        // word 63
};

Texture2D<uint4> net : register(t0);
StructuredBuffer<uint4> d18 : register(t5);
StructuredBuffer<float4> d19 : register(t6);
StructuredBuffer<float4> d20 : register(t7);
Texture2D<float4> stillA : register(t11);
Texture2D<float4> stillB : register(t12);
RWTexture2D<unorm float4> image : register(u0);

ByteAddressBuffer fd : register(t17);
Texture2D<float4> warpA : register(t20);
Texture2D<float4> warpB : register(t21);
Texture2D<float2> motion : register(t29);
Texture2D<float> noise : register(t31);
RWByteAddressBuffer map0 : register(u10);
RWByteAddressBuffer map1 : register(u11);
#ifdef COLUMNS
#define SPLAT_BINDING DELTA_SPLAT_COLUMNS
RWByteAddressBuffer cols : register(u12);
#else
#define SPLAT_BINDING DELTA_SPLAT_XEFG
ByteAddressBuffer cols : register(t33);
#endif
#ifdef LIST
ByteAddressBuffer listsRead : register(t32);
#endif
#ifdef HUD
RWByteAddressBuffer hudMask : register(u13);
#endif
SamplerState bilinear : register(s0);

#ifndef STILLS
#define STILLS stills
#endif
#define INVERSE_SIZE size.zw
#define CELLS motionOrigin.zw
#define MOTION_SCALE motionScale.xy
#define MOTION_ORIGIN motionOrigin.xy
#define MOVE cells.zw
#define MAP_STRIDE mapStride
#define MAP_ROWS mapRows
#define TIME_RATIO (flowStep.w / (1.0f - flowStep.w))
#define DELTA_MOTION_MAP_READER
#define SHARP_EDGE edge
#include "DeltaMotionMap.hlsli"
#include "DeltaFlow.hlsli"
#define TURN turn
#define TURN_TIME TIME_RATIO
#include "DeltaTurn.hlsli"

#ifdef LIST
#include "DeltaHudLists.hlsli"
#endif
#ifdef HUD
#include "DeltaHud.hlsli"
#endif
#ifdef HUDLESS
#include "DeltaHudless.hlsli"
#endif

uint2 stillSize()
{
    uint width = 1u, height = 1u;
    stillA.GetDimensions(width, height);
    return uint2(width, height);
}

float3 movedA(float2 here, float2 v)
{
    return warpA.SampleLevel(bilinear, (here + TIME_RATIO * v * MOVE) * inverse.xy, 0.0f).xyz;
}

float3 movedB(float2 here, float2 v)
{
    return warpB.SampleLevel(bilinear, (here - MOVE * v) * inverse.zw, 0.0f).xyz;
}

float preference(uint4 n, uint quad, uint k)
{
    const uint4 weights = d18[quad | (k * 4u)];
    int s = dot4add_i8packed(n.x, weights.x, 0);
    s = dot4add_i8packed(n.y, weights.y, s);
    s = dot4add_i8packed(n.z, weights.z, s);
    s = dot4add_i8packed(n.w, weights.w, s);
    return d20[k][quad] + d19[k][quad] * float(s);
}

float weight(float preferred)
{
    return 1.0f / (exp2(preferred * (-1.44269502162933349609375f)) + 1.0f);
}

#define BLEND(a, b, w) (((a) - (b)) * (w) + (b))

static const float Sharpness = 1.5f;
static const float Still = 0.25f;
static const float Used = 2.944439f;
static const float Noise = 12.0f / 65025.0f;
static const float Coarse = 16.0f / 255.0f;
static const float3 Luma = float3(0.299f, 0.587f, 0.114f);

#ifndef REFUSED_LO
#define REFUSED_LO 0.05f
#define REFUSED_HI 0.2f
#endif
#ifndef APART_LO
#define APART_LO 0.15f
#define APART_HI 0.3f
#endif

uint landed(int2 cell, uint plane)
{
    const uint i = splat.z * uint(cell.y) + uint(cell.x) + plane;
#ifdef COLUMNS
    return max(cols.Load(i * 4u), cols.Load((i + 1u) * 4u));
#else
    return cols.Load(i * 4u);
#endif
}

float alikeMotion(float2 v)
{
    return min(0.5f + 0.08f * length(v), 1.5f);
}

float2 quadMotion(int2 corner, out bool edge)
{
    const float2 middle = float2(corner) + 1.0f;
#ifdef FULL
    const precise float2 position = middle * INVERSE_SIZE * cells.xy + asfloat(splat.xy);
#else
    const precise float2 position = middle * INVERSE_SIZE * cells.xy + motionScale.zw;
#endif
    const int2 last = CELLS - 1;
    const int2 cell = clamp(int2(floor(position)), int2(0, 0), last);
    const uint plane = splat.z * splat.w;
#ifdef FULL // the quad's own four, against its first
    const int2 lo = corner;
    const int2 hi = corner + 1;
    const uint x = landed(lo, 0u);
    const uint y = landed(lo, plane);
#else
    const int2 lo = max(cell - 1, int2(0, 0));
    const int2 hi = min(cell + 1, last);
    const uint x = landed(cell, 0u);
    const uint y = landed(cell, plane);
#endif
    const uint4 xs = uint4(landed(lo, 0u), landed(int2(hi.x, lo.y), 0u), landed(int2(lo.x, hi.y), 0u), landed(hi, 0u));
    const uint4 ys = uint4(landed(lo, plane), landed(int2(hi.x, lo.y), plane), landed(int2(lo.x, hi.y), plane), landed(hi, plane));

    float2 v = float2(f16tof32(x), f16tof32(y));
    const float4 hx = float4(f16tof32(xs.x), f16tof32(xs.y), f16tof32(xs.z), f16tof32(xs.w));
    const float4 hy = float4(f16tof32(ys.x), f16tof32(ys.y), f16tof32(ys.z), f16tof32(ys.w));
    const float4 ax = (hx - v.x) * MOVE.x;
    const float4 ay = (hy - v.y) * MOVE.y;
    const float near = alikeMotion(v * MOVE);
    bool hole = (x == 0u);
    edge = hole || any(xs == uint4(0u, 0u, 0u, 0u)) || any(ax * ax + ay * ay > float4(near * near, near * near, near * near, near * near));
    [branch]
    if (edge)
        return float2(0.0f, 0.0f); // its pixels go by the map's vectors then, not by this one

    const float2 landing = abs((middle - MOVE * v) * 2.0f * INVERSE_SIZE - 1.0f);
    const float border = max(landing.x, landing.y);
    [branch]
    if (!hole && border > 0.9f)
    {
        const float2 own = abs(middle * 2.0f * INVERSE_SIZE - 1.0f);
        const float fade = clamp((max(own.x, own.y) - 0.8f) * 5.0f + 0.25f, 0.0f, 1.0f) * 0.099f;
        hole = (1.0f - clamp((border - 0.9f - fade) / (0.1f - fade), 0.0f, 1.0f)) < edgeStep(corner & 30);
    }
    [branch]
    if (hole)
        v = motion.Load(int3(MOTION_ORIGIN + cell, 0)).xy * MOTION_SCALE;

    uint mvTexW = 1u, mvTexH = 1u;
    motion.GetDimensions(mvTexW, mvTexH);
    const float2 start = position - v - 0.5f;
    const float2 f = frac(start);
    const float2 at = (clamp(floor(start), float2(0.0f, 0.0f), float2(CELLS - 2)) + float2(MOTION_ORIGIN) + 1.0f) / float2(mvTexW, mvTexH);
    const float4 x4 = motion.GatherRed(bilinear, at) * MOTION_SCALE.x;
    const float4 y4 = motion.GatherGreen(bilinear, at) * MOTION_SCALE.y;
    const float4 bx = (x4 - v.x) * MOVE.x;
    const float4 by = (y4 - v.y) * MOVE.y;
    const float limitDist = alikeMotion(v * MOVE);
    const float4 inRange = float4((bx * bx + by * by) < (limitDist * limitDist));
    const float4 share = float4(1.0f - f.x, f.x, f.x, 1.0f - f.x) * float4(f.y, f.y, 1.0f - f.y, 1.0f - f.y) * inRange;
    const float total = dot(share, float4(1.0f, 1.0f, 1.0f, 1.0f));
    edge = edge || (total < 0.999f);
    return (total > 0.05f) ? (float2(dot(x4, share), dot(y4, share)) / total) : v;
}

#define CORNER(i, j) (((i) == 0 || (i) == 3) && ((j) == 0 || (j) == 3))
#define AROUND(s, tex, pos, texel) { \
    const float2 _uv = (pos) * (texel); \
    const float4 _sx = _uv.x + float4(-1.0f, 0.0f, 1.0f, 2.0f) * (texel).x; \
    const float4 _sy = _uv.y + float4(-1.0f, 0.0f, 1.0f, 2.0f) * (texel).y; \
    [unroll] for (int _j = 0; _j < 4; ++_j) \
        [unroll] for (int _i = 0; _i < 4; ++_i) \
            if (!CORNER(_i, _j)) \
                (s)[_j][_i] = (tex).SampleLevel(bilinear, float2(_sx[_i], _sy[_j]), 0.0f).xyz; \
}

float3 sharp(float3 s[4][4], uint i, float3 sharpen, out float3 sum)
{
    const uint x = (i & 1u) + 1u;
    const uint y = (i >> 1u) + 1u;
    const float3 c = s[y][x];
    const float3 l = s[y][x - 1u];
    const float3 r = s[y][x + 1u];
    const float3 u = s[y - 1u][x];
    const float3 d = s[y + 1u][x];
    const float3 row = l + r;
    const float3 column = u + d;
    const float3 low = min(min(min(min(c, l), r), u), d);
    const float3 high = max(max(max(max(c, l), r), u), d);
    const float3 margin = 0.25f * (high - low);
    sum = c + row + column;
    return min(max(sharpen.z * c - sharpen.x * row - sharpen.y * column, low - margin), high + margin);
}

#ifdef LIST
[RootSignature(DELTA_OPTICAL_HUD_COMPOSE_ROOT_SIG_WITH(SPLAT_BINDING))]
#ifdef COMPOSE_WAVE
[WaveSize(COMPOSE_WAVE)]
#endif
[numthreads(8, 8, 1)]
void main(uint3 groupId : SV_GroupID, uint3 groupThreadId : SV_GroupThreadID)
{
    uint2 tile = uint2(0u, 0u);
    if (!takeTile(listsRead, limit.xy, LIST, groupId.xy, tile))
        return;
    const uint3 dispatchThreadId = uint3(tile * 8u + groupThreadId.xy, 0u);
#else
[RootSignature(DELTA_OPTICAL_COMPOSE2_ROOT_SIG_WITH(SPLAT_BINDING))]
#ifdef COMPOSE_WAVE
[WaveSize(COMPOSE_WAVE)]
#endif
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
#endif
    const uint4 q = dispatchThreadId.xyxy * 2u + uint4(0u, 0u, 1u, 1u);
    if (q.x >= limit.x || q.y >= limit.y)
        return;

    const float4 at = float4(q);
    const float4 here = at + 0.5f;

    #define PX(i) ((i & 1u) * 2u)
    #define PY(i) ((i >> 1u) * 2u + 1u)
    #define PIXEL2_I(v, i) int2((v)[PX(i)], (v)[PY(i)])
    #define PIXEL2_U(v, i) uint2((v)[PX(i)], (v)[PY(i)])
    #define PIXEL2_F(v, i) float2((v)[PX(i)], (v)[PY(i)])
    #define EACH [unroll] for (uint i = 0u; i < 4u; ++i)
    #define MEAN(w) (0.25f * ((w)[0] + (w)[1] + (w)[2] + (w)[3]))

#ifdef HUD
    const float shows = hudHere(here.xy + 0.5f); // asked for along with the motion, which it doesn't depend on
#endif
    bool edge = false;
    const uint4 n = net.Load(int3(int2(dispatchThreadId.xy), 0));
    const float2 move = quadMotion(int2(q.xy), edge) * MOVE;
    const float timeSpan = 1.0f + TIME_RATIO;
    const bool moves = !edge && (dot(move, move) * timeSpan * timeSpan > Still * Still);

    float wm[4], prefersMoved[4], prefersWarps[4];
    EACH
    {
        wm[i] = weight(preference(n, i, 0u));
        prefersMoved[i] = preference(n, i, 1u);
        prefersWarps[i] = preference(n, i, 4u);
    }

#ifdef HUD
    uint cleaning = 0u;
    float2 full = move * timeSpan;
    {
        const float2 middle = here.xy + 0.5f;
        float3 clean = float3(0.0f, 0.0f, 0.0f);
        [branch]
        if (moves)
        {
            clean = hudChecked(cleaner(middle, move * TIME_RATIO, -move), middle, move * TIME_RATIO, -move, MEAN(wm));
            EACH wm[i] = CLEANED(wm[i], clean);
        }
        cleaning = packUnorm4x8(float4(clean, shows));
    }
    const bool flowUsed = !moves || ((cleaning & 0xFF0000u) != 0u) || (min(min(prefersMoved[0], prefersMoved[1]), min(prefersMoved[2], prefersMoved[3])) < Used);
    const bool stillUsed = !moves || ((cleaning >> 24u) != 0u) || (min(min(prefersWarps[0], prefersWarps[1]), min(prefersWarps[2], prefersWarps[3])) < Used);
#else
    const bool flowUsed = !moves || (min(min(prefersMoved[0], prefersMoved[1]), min(prefersMoved[2], prefersMoved[3])) < Used);
    const bool stillUsed = !moves || (min(min(prefersWarps[0], prefersWarps[1]), min(prefersWarps[2], prefersWarps[3])) < Used);
#endif

    float3 result[4];
    float3 movedMean = float3(0.0f, 0.0f, 0.0f);
    float movedError = 0.0f;
    float largest = 0.0f;
    float2 bright = float2(0.0f, 0.0f); // of the two moved frames around here
    float3 fromA[4], fromB[4];         // and what they have for each pixel
    EACH { fromA[i] = float3(0.0f, 0.0f, 0.0f); fromB[i] = float3(0.0f, 0.0f, 0.0f); }

    [branch]
    if (!moves)
    {
        const precise float4 place = size.zwzw * here * cells.xyxy + motionScale.zwzw; // in this order, as DeltaWarp.hlsl
        const int4 cell = int4(floor(place)) + 1;
        uint4 near = uint4(0u, 0u, 0u, 0u);
        EACH near[i] = LoadMap0(PIXEL2_I(cell, i));
        float2 v[4];
        EACH v[i] = UnpackHalf2x16(near[i]);
        const int4 codes = int4(near);
        [branch]
        if (max(max(codes.x, codes.y), max(codes.z, codes.w)) >= int(HOLE))
        {
            uint2 more[4];
            EACH more[i] = LoadMap1(PIXEL2_I(cell, i));
            EACH
            {
                if (CLOSER(near[i]))
                    closerVector(near[i], more[i], PIXEL2_I(cell, i), PIXEL2_U(q, i), PIXEL2_F(here, i), v[i]);
            }
        }
        float3 mA[4], mB[4];
        float2 turned[4]; // the pixels, each one where the straight line would have it
        EACH turned[i] = PIXEL2_F(here, i);
        [branch]
        if (TURN != 0u)
        {
            EACH turned[i] += turnedBy(turned[i], -(1.0f + TURN_TIME) * MOVE * v[i]);
        }
        EACH mA[i] = movedA(turned[i], v[i]);
        EACH mB[i] = movedB(turned[i], v[i]);
#ifdef HUD
        {
            const float2 middle = here.xy + 0.5f;
            const float2 older = TIME_RATIO * v[0] * MOVE;
            const float2 newer = -MOVE * v[0];
            const float3 clean = hudChecked(cleaner(middle, older, newer), middle, older, newer, MEAN(wm));
            full = older - newer;
            EACH wm[i] = CLEANED(wm[i], clean);
            cleaning = (cleaning & 0xFF000000u) | packUnorm4x8(float4(clean, 0.0f));
        }
#endif
        EACH result[i] = BLEND(mA[i], mB[i], wm[i]);
    }
    else
    {
        float3 s0[4][4], s1[4][4];
        float2 turned = here.xy;
        [branch]
        if (TURN != 0u)
            turned += turnedBy(here.xy + 0.5f, -(1.0f + TURN_TIME) * move);
        const float2 p0 = turned + move * TIME_RATIO;
        const float2 p1 = turned - move;
        AROUND(s0, warpA, p0, inverse.xy)
        AROUND(s1, warpB, p1, inverse.zw)
        const float2 f0 = frac(p0 - 0.5f);
        const float2 f1 = frac(p1 - 0.5f);
        const float2 k0 = 0.5f * Sharpness * f0 * (1.0f - f0);
        const float2 k1 = 0.5f * Sharpness * f1 * (1.0f - f1);
        const float3 h0 = float3(k0, 1.0f + 2.0f * (k0.x + k0.y));
        const float3 h1 = float3(k1, 1.0f + 2.0f * (k1.x + k1.y));

        float total0 = 0.0f, total1 = 0.0f, square0 = 0.0f, square1 = 0.0f, product = 0.0f;
        [unroll]
        for (int j = 0; j < 4; ++j)
        {
            [unroll]
            for (int i = 0; i < 4; ++i)
            {
                if (!CORNER(i, j))
                {
                    const float a = dot(s0[j][i], Luma);
                    const float b = dot(s1[j][i], Luma);
                    total0 += a;
                    total1 += b;
                    square0 += a * a;
                    square1 += b * b;
                    product += a * b;
                }
            }
        }

        const float variance0 = max(square0 - total0 * total0 / 12.0f, 0.0f);
        const float variance1 = max(square1 - total1 * total1 / 12.0f, 0.0f);
        const float sharper = (variance0 * variance0) / (variance0 * variance0 + variance1 * variance1 + 1e-10f);
        const float alike = smoothstep(0.4f, 0.7f, (product - total0 * total1 / 12.0f) / sqrt(variance0 * variance1 + 1e-9f));

        [branch]
        if (flowUsed || stillUsed)
        {
            [unroll]
            for (int j = 0; j < 4; ++j)
            {
                [unroll]
                for (int i = 0; i < 4; ++i)
                {
                    if (!CORNER(i, j))
                    {
                        const float3 apart = s0[j][i] - s1[j][i];
                        movedError += dot(apart, apart) / 12.0f;
                        largest = max(largest, abs(dot(apart, Luma)));
                    }
                }
            }
        }

        EACH
        {
            float3 sum0, sum1;
            const float3 a = sharp(s0, i, h0, sum0);
            const float3 b = sharp(s1, i, h1, sum1);
            const float3 apart = a - b;
            const float undecided = clamp(4.0f * min(wm[i], 1.0f - wm[i]), 0.0f, 1.0f);
            const float detail = alike * undecided * (sharper - wm[i]);
            result[i] = b + (wm[i] + detail) * apart - 0.2f * detail * (sum0 - sum1);
            movedMean += lerp(sum1, sum0, wm[i]) * 0.05f;
        }
        bright = float2(total0, total1) / 12.0f;
        EACH { fromA[i] = s0[(i >> 1u) + 1u][(i & 1u) + 1u]; fromB[i] = s1[(i >> 1u) + 1u][(i & 1u) + 1u]; }
    }

#ifdef HUD
    float3 now[4];
    EACH now[i] = result[i];
#endif

    [branch]
    if (flowUsed)
    {
        const float4 fp = flowCells(at);
        float4 f = frac(fp);
        uint4 f0 = uint4(fp);
        if (f0.x >= flowLast.x) { f0.x = flowLast.x - 1u; f.x = 1.0f; }
        if (f0.z >= flowLast.x) { f0.z = flowLast.x - 1u; f.z = 1.0f; }
        const uint rowCells = flowLast.z & 0xFFFFu;
        const uint lastRow = flowLast.y & 0xFFFFu;
        const uint2 r0 = rowCells * min(f0.yw, uint2(lastRow, lastRow));
        const uint2 r1 = rowCells * min(f0.yw + 1u, uint2(lastRow, lastRow));
        uint4 ab[4], cd[4];
        float4 op[4];
        EACH
        {
            const uint ia = (r0[i >> 1u] + f0[PX(i)]) * 2u;
            const uint ic = (r1[i >> 1u] + f0[PX(i)]) * 2u;
            ab[i] = fd.Load4(ia * 4u);
            cd[i] = fd.Load4(ic * 4u);
        }
        [branch]
        if (FLOW_MOVED)
        {
            EACH op[i] = flowMoved(ab[i], cd[i], PIXEL2_F(f, i), PIXEL2_F(here, i));
        }
        else
        {
            EACH op[i] = flowOwn(ab[i], cd[i], PIXEL2_F(f, i), PIXEL2_F(here, i));
        }
        [branch]
        if (TURN != 0u)
        {
            EACH op[i] += inverse * turnedBy(PIXEL2_F(here, i), op[i].zw / inverse.zw - op[i].xy / inverse.xy).xyxy;
        }
        float3 oA[4], oB[4], o[4];
        EACH oA[i] = warpA.SampleLevel(bilinear, op[i].xy, 0.0f).xyz;
        EACH oB[i] = warpB.SampleLevel(bilinear, op[i].zw, 0.0f).xyz;
        float toVectors = 0.0f;
#ifdef HUD
        float3 cleanFlow = float3(0.0f, 0.0f, 0.0f);
        float wo[4];
        EACH wo[i] = weight(preference(n, i, 2u));
        {
            const float2 middle = here.xy + 0.5f;
            const float2 older = op[0].xy / inverse.xy - here.xy;
            const float2 newer = op[0].zw / inverse.zw - here.xy;
            cleanFlow = hudChecked(cleaner(middle, older, newer), middle, older, newer, MEAN(wo));
        }
        const float cleanZ = unpackUnorm4x8(cleaning).z;
        const float onlyFlow = cleanZ * (1.0f - cleanFlow.z);
        const float onlyVectors = cleanFlow.z * (1.0f - cleanZ);
#endif
        EACH
        {
            const float3 apart = oA[i] - oB[i];
#ifdef HUD
            o[i] = apart * CLEANED(wo[i], cleanFlow) + oB[i];
#else
            o[i] = apart * weight(preference(n, i, 2u)) + oB[i];
#endif
        }
        [branch]
        if (moves)
        {
            float flowError = 0.0f;
            float3 flowMean = float3(0.0f, 0.0f, 0.0f);
            EACH
            {
                const float3 off = oA[i] - oB[i];
                flowError += dot(off, off) * 0.25f;
                flowMean += o[i] * 0.25f;
            }
            const float3 apart = flowMean - movedMean;
            toVectors = (1.0f - smoothstep(APART_LO, APART_HI, largest)) *
                        smoothstep(1.0f, 1.6f, (flowError + Noise) / (movedError + Noise)) *
                        (1.0f - smoothstep(Coarse * Coarse, 4.0f * Coarse * Coarse, dot(apart, apart) / 3.0f));
        }
        EACH
        {
            const float w = weight(prefersMoved[i]);
#ifdef HUD
            result[i] = BLEND(result[i], o[i],
                lerp(lerp(lerp(w, 1.0f, toVectors * smoothstep(REFUSED_LO, REFUSED_HI, w)), 0.0f, onlyFlow), 1.0f, onlyVectors));
#else
            result[i] = BLEND(result[i], o[i], lerp(w, 1.0f, toVectors * smoothstep(REFUSED_LO, REFUSED_HI, w)));
#endif
        }
    }

    [branch]
    if (stillUsed)
    {
        float3 sA[4], sB[4];
        EACH sA[i] = stillA.Load(int3(int2(PIXEL2_U(q, i) + source.zw), 0)).xyz;
        EACH sB[i] = stillB.Load(int3(int2(PIXEL2_U(q, i) + source.zw), 0)).xyz;
#ifdef HUD
        float4 shown = float4(0.0f, 0.0f, 0.0f, 0.0f);
        [branch]
        if ((cleaning >> 24u) != 0u)
        {
            const Behind behind = hudBehind(here.xy + 0.5f, full);
            const float cleanW = unpackUnorm4x8(cleaning).w;
            EACH shown[i] = cleanW * hudUnchanged(sA[i], sB[i]) * hudShown(behind, sA[i], sB[i], now[i]);
        }
#endif
        float toWarps = 0.0f;
        [branch]
        if (moves)
        {
            float stillError = 0.0f;
            EACH
            {
                const float3 apart = sA[i] - sB[i];
                stillError += dot(apart, apart) * 0.25f;
            }
            toWarps = smoothstep(1.0f, 1.6f, (stillError + Noise) / (movedError + Noise));
        }
        EACH
        {
            const float w = weight(prefersWarps[i]);
            const float3 s = BLEND(sA[i], sB[i], weight(preference(n, i, 3u)));
#ifdef HUD
            result[i] = BLEND(result[i], s, lerp(w, 1.0f, toWarps * smoothstep(0.3f, 0.7f, w)) * (1.0f - shown[i]));
#else
            result[i] = BLEND(result[i], s, lerp(w, 1.0f, toWarps * smoothstep(0.3f, 0.7f, w)));
#endif
        }
    }

    // What stands still on the screen while the ground goes through under it: the shadow of the car that the camera follows. The vectors are the ground's,
    // so one of the two moved frames has its edge already where the other one hasn't. How bright it is around here in the two unmoved frames, which have
    // the shadow where it belongs, tells which one is right; the ground is in its place in both (src/StillShadows.h).
    // Only where a frame is a sixty-fourth of the picture's height and more from the next
    [branch]
    if (STILLS != 0u && moves && dot(move, move) * timeSpan * timeSpan * 4096.0f > float(limit.y * limit.y))
    {
        const float differ = abs(bright.x - bright.y) / max(max(bright.x, bright.y), 0.02f);
        [branch]
        if (differ > 0.15f)
        {
            const float2 texel = 1.0f / float2(stillSize());
            const float2 middle = here.xy + 0.5f + float2(source.zw);
            float2 stands = float2(0.0f, 0.0f);
            [unroll]
            for (int j = 0; j < 4; ++j)
                [unroll]
                for (int i = 0; i < 4; ++i)
                {
                    const float2 at = (middle + float2(i, j) * 2.0f - 3.0f) * texel;
                    stands += float2(dot(stillA.SampleLevel(bilinear, at, 0.0f).xyz, Luma), dot(stillB.SampleLevel(bilinear, at, 0.0f).xyz, Luma));
                }
            stands /= 16.0f;
            const float same = abs(stands.x - stands.y) / max(max(stands.x, stands.y), 0.02f);
            const float between = 0.5f * (stands.x + stands.y);
            const float2 off = abs(bright - between);
            const float older = smoothstep(0.35f, 0.65f, off.y / max(off.x + off.y, 1e-4f));
            const float leans = smoothstep(0.15f, 0.35f, differ) * (1.0f - smoothstep(0.3f, 0.7f, same / differ));
            // What is the very same in both unmoved frames stands still itself, as an interface does; of a shadow only its brightness does
            float3 sA[4], sB[4];
            EACH sA[i] = stillA.Load(int3(int2(PIXEL2_U(q, i) + source.zw), 0)).xyz;
            EACH sB[i] = stillB.Load(int3(int2(PIXEL2_U(q, i) + source.zw), 0)).xyz;
            const float goes = dot(abs(sA[0] - sB[0]) + abs(sA[1] - sB[1]) + abs(sA[2] - sB[2]) + abs(sA[3] - sB[3]), Luma) * 0.25f / max(between, 0.02f);
            const float ground = smoothstep(0.03f, 0.1f, goes);
            EACH result[i] = lerp(result[i], lerp(BLEND(sA[i], sB[i], 0.5f), BLEND(fromA[i], fromB[i], older), ground), leans);
        }
    }

#ifdef HUDLESS
    EACH result[i] = withInterface(result[i], PIXEL2_U(q, i));
#endif
    EACH image[origin.xy + PIXEL2_U(q, i)] = float4(result[i], 1.0f);
}
