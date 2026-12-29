// SPDX-License-Identifier: GPL-3.0-or-later
// Port of Valarck82/Delta-FG Build 80 (kernels/DeltaHudLists.glsl, GPL-3.0) to HLSL cs_6_4
// with buffer-backed R8G8_UNORM / RGBA16F helpers (no descriptor heap changes on D3D12).
#ifndef DELTA_HUD_LISTS_HLSLI
#define DELTA_HUD_LISTS_HLSLI

#define DELTA_OPTICAL_HUD_RESET_ROOT_SIG \
    "RootFlags(0)," \
    "UAV(u12, space=0, flags=DATA_VOLATILE)," \
    "UAV(u17, space=0, flags=DATA_VOLATILE)"

#define DELTA_OPTICAL_HUD_WARP_ROOT_SIG \
    "RootFlags(0)," \
    "DescriptorTable(" \
        "SRV(t0, numDescriptors=1, space=0, flags=DATA_VOLATILE)," \
        "SRV(t8, numDescriptors=1, space=0, flags=DATA_VOLATILE))," \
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
    "CBV(b6, space=0, flags=DATA_VOLATILE)," \
    "UAV(u10, space=0, flags=DATA_VOLATILE)," \
    "UAV(u11, space=0, flags=DATA_VOLATILE)," \
    "UAV(u12, space=0, flags=DATA_VOLATILE)," \
    "UAV(u13, space=0, flags=DATA_VOLATILE)," \
    "UAV(u14, space=0, flags=DATA_VOLATILE)," \
    "UAV(u15, space=0, flags=DATA_VOLATILE)," \
    "UAV(u16, space=0, flags=DATA_VOLATILE)," \
    "UAV(u17, space=0, flags=DATA_VOLATILE)," \
    "UAV(u18, space=0, flags=DATA_VOLATILE)," \
    "UAV(u19, space=0, flags=DATA_VOLATILE)," \
    "UAV(u20, space=0, flags=DATA_VOLATILE)," \
    "UAV(u21, space=0, flags=DATA_VOLATILE)," \
    "UAV(u22, space=0, flags=DATA_VOLATILE)," \
    "UAV(u23, space=0, flags=DATA_VOLATILE)," \
    "SRV(t32, space=0, flags=DATA_VOLATILE)," \
    "UAV(u24, space=0, flags=DATA_VOLATILE)," \
    "SRV(t17, space=0, flags=DATA_VOLATILE)," \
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

#define DELTA_OPTICAL_HUD_COMPOSE_ROOT_SIG_WITH(SPLAT) \
    "RootFlags(0)," \
    "DescriptorTable(SRV(t0, numDescriptors=5, space=0, flags=0))," \
    "DescriptorTable(SRV(t5, numDescriptors=3, space=0, flags=0))," \
    "DescriptorTable(UAV(u0, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t8, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t9, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t10, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t11, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t12, numDescriptors=1, space=0, flags=0))," \
    "SRV(t17, space=0, flags=DATA_VOLATILE)," \
    "DescriptorTable(SRV(t20, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t21, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t29, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t31, numDescriptors=1, space=0, offset=4, flags=0))," \
    "CBV(b0, space=0, flags=DATA_VOLATILE)," \
    "UAV(u10, space=0, flags=DATA_VOLATILE)," \
    "UAV(u11, space=0, flags=DATA_VOLATILE)," \
    SPLAT \
    "UAV(u13, space=0, flags=DATA_VOLATILE)," \
    "UAV(u14, space=0, flags=DATA_VOLATILE)," \
    "UAV(u15, space=0, flags=DATA_VOLATILE)," \
    "UAV(u16, space=0, flags=DATA_VOLATILE)," \
    "UAV(u17, space=0, flags=DATA_VOLATILE)," \
    "SRV(t32, space=0, flags=DATA_VOLATILE)," \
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
#define DELTA_OPTICAL_HUD_COMPOSE_ROOT_SIG DELTA_OPTICAL_HUD_COMPOSE_ROOT_SIG_WITH(DELTA_SPLAT_COLUMNS)


static const uint PlainTiles = 0u;
static const uint MaskTiles  = 1u;
static const uint LayerTiles = 2u;
static const uint TrialTiles = 3u;
static const uint DrawnTiles = 4u; // with what the game draws in both pictures (DeltaHudDrawn.hlsl), next to interface
static const uint MarkTiles  = 5u; // and without any
static const uint ReadTiles  = 6u; // without interface, but reading from ones with it: takes about half of what the ones with it do
static const uint HudListsAll   = 7u;
static const uint HudListRow    = 64u;
static const uint HudListHeader = 4u * HudListsAll;
// With a tile's stamp: interface over what moves, and remembered over what doesn't
static const uint HudSeen = 512u;
static const uint HudHeld = 256u;
// With a tile. HudHold: in TrialTiles, that nothing of it changes, and in LayerTiles, that a light goes over it. HudMoves: that the
// interface itself moves there, as a map that scrolls
// In the compositions with BARE, HudHold: that only one of the two frames has interface there, and HudMoves: that what changes stays where
// it is, and doesn't go with the scene. In ReadTiles, HudHold: that not all of the tile was looked at. HudBlurs: that the interface doesn't let through any of the scene's detail (DeltaHudBare.hlsl)
static const uint HudHold = 0x80000000u;
static const uint HudMoves = 0x8000u;
static const uint HudBlurs = 0x4000u;
// Left in the mask's y by what was a light instead, for DeltaHudLayer.hlsl: next to interface it would take it for more
static const float HudLight = 2.0f / 255.0f;

uint2 tilesOf(uint2 limitXy)
{
    return (limitXy + 15u) / 16u;
}

uint tileAt(uint2 limitXy, uint list, uint place)
{
    const uint2 all = tilesOf(limitXy);
    return HudListHeader + all.x * all.y * list + place;
}

uint stampAt(uint2 limitXy, int2 tile)
{
    const uint2 all = tilesOf(limitXy);
    const int base = int(tileAt(limitXy, HudListsAll, 0u));
    const int idx = base + tile.y * int(all.x) + tile.x;
    const int maxIdx = base + int(all.x * (all.y + 2u)) - 1;
    return uint(clamp(idx, base, maxIdx));
}

// After what DeltaHudApart.hlsli has, the stamp of the last pair that had something that only an interface can be (DeltaHudMask.hlsl), or 0:
// anywhere, and near each square of 4 x 4 tiles
uint provenAnyAt(uint2 limitXy)
{
    const uint2 all = tilesOf(limitXy);
    return tileAt(limitXy, HudListsAll + 1u, 2u * all.x) + 14u + 9u * all.x * all.y;
}

uint provenAt(uint2 limitXy, int2 square)
{
    const int2 all = int2((tilesOf(limitXy) + 3u) / 4u);
    square = clamp(square, int2(0, 0), all - 1);
    return provenAnyAt(limitXy) + 1u + uint(square.y * all.x + square.x);
}

// Whether one of those is recent. known: there was a pair before
static const uint HudProven = 120u;
bool isProven(uint had, uint stamp, bool known)
{
    return had != 0u && had < 256u && (had == stamp || (known && (stamp + 255u - had) % 255u < HudProven));
}

// UNORM8x2 pack/unpack in lower 16 bits of a uint (exact R8G8_UNORM rounding).
uint packUnorm2x8(float2 v)
{
    const uint2 q = uint2(round(saturate(v) * 255.0f));
    return (q.x & 0xFFu) | ((q.y & 0xFFu) << 8u);
}

float2 unpackUnorm2x8(uint u)
{
    return float2(float(u & 0xFFu), float((u >> 8u) & 0xFFu)) * (1.0f / 255.0f);
}

// UNORM8x4 pack/unpack (matches GLSL packUnorm4x8 / unpackUnorm4x8).
uint packUnorm4x8(float4 v)
{
    const uint4 q = uint4(round(saturate(v) * 255.0f));
    return (q.x & 0xFFu) | ((q.y & 0xFFu) << 8u) | ((q.z & 0xFFu) << 16u) | ((q.w & 0xFFu) << 24u);
}

float4 unpackUnorm4x8(uint u)
{
    return float4(
        float(u & 0xFFu),
        float((u >> 8u) & 0xFFu),
        float((u >> 16u) & 0xFFu),
        float((u >> 24u) & 0xFFu)) * (1.0f / 255.0f);
}

// RGBA16F pack/unpack in uint2 (preserves negative alpha in .w).
uint2 packHalf4x16(float4 v)
{
    return uint2(
        f32tof16(v.x) | (f32tof16(v.y) << 16u),
        f32tof16(v.z) | (f32tof16(v.w) << 16u));
}

float4 unpackHalf4x16(uint2 u)
{
    return float4(
        f16tof32(u.x & 0xFFFFu),
        f16tof32(u.x >> 16u),
        f16tof32(u.y & 0xFFFFu),
        f16tof32(u.y >> 16u));
}

// Clamped texel load for a 2D UNORM8x2 buffer (4 bytes/texel).
float2 loadUnorm2(RWByteAddressBuffer buf, int2 coord, int2 dims)
{
    const int2 c = clamp(coord, int2(0, 0), max(dims - 1, int2(0, 0)));
    return unpackUnorm2x8(buf.Load(uint(c.y * dims.x + c.x) * 4u));
}

// pos is precise in all of these: its floor and its fraction have to be of the same number.
// Clamped bilinear filter for a 2D UNORM8x2 buffer (matches D3D12 clamp-to-edge linear sampler).
float2 sampleUnorm2Bilinear(RWByteAddressBuffer buf, float2 uv, int2 dims)
{
    const precise float2 pos = uv * float2(dims) - 0.5f;
    const int2 p0 = int2(floor(pos));
    const float2 f = frac(pos);
    const float2 c00 = loadUnorm2(buf, p0, dims);
    const float2 c10 = loadUnorm2(buf, p0 + int2(1, 0), dims);
    const float2 c01 = loadUnorm2(buf, p0 + int2(0, 1), dims);
    const float2 c11 = loadUnorm2(buf, p0 + int2(1, 1), dims);
    return lerp(lerp(c00, c10, f.x), lerp(c01, c11, f.x), f.y);
}

// Clamped gather of .x channel for a 2D UNORM8x2 buffer (matches textureGather(..., 0)).
float4 gatherUnorm2X(RWByteAddressBuffer buf, float2 uv, int2 dims)
{
    const precise float2 pos = uv * float2(dims) - 0.5f;
    const int2 p0 = int2(floor(pos));
    return float4(
        loadUnorm2(buf, p0 + int2(0, 1), dims).x,
        loadUnorm2(buf, p0 + int2(1, 1), dims).x,
        loadUnorm2(buf, p0 + int2(1, 0), dims).x,
        loadUnorm2(buf, p0 + int2(0, 0), dims).x);
}

// Clamped gather of a uint stamp buffer (4 bytes/tile) checking equality with stamp.
bool gatherTileStampMatches(RWByteAddressBuffer buf, float2 tileUv, int2 tileDims, uint stamp)
{
    const precise float2 pos = tileUv * float2(tileDims) - 0.5f;
    const int2 p0 = int2(floor(pos));
    const int2 mx = max(tileDims - 1, int2(0, 0));
    const int2 c00 = clamp(p0 + int2(0, 0), int2(0, 0), mx);
    const int2 c10 = clamp(p0 + int2(1, 0), int2(0, 0), mx);
    const int2 c01 = clamp(p0 + int2(0, 1), int2(0, 0), mx);
    const int2 c11 = clamp(p0 + int2(1, 1), int2(0, 0), mx);
    const uint s00 = buf.Load(uint(c00.y * tileDims.x + c00.x) * 4u);
    const uint s10 = buf.Load(uint(c10.y * tileDims.x + c10.x) * 4u);
    const uint s01 = buf.Load(uint(c01.y * tileDims.x + c01.x) * 4u);
    const uint s11 = buf.Load(uint(c11.y * tileDims.x + c11.x) * 4u);
    return (s00 == stamp) || (s10 == stamp) || (s01 == stamp) || (s11 == stamp);
}

// Clamped texel load & bilinear filter for 2D RGBA16F layer buffer (8 bytes/texel, negative alpha preserved).
float4 loadLayerHalf4(RWByteAddressBuffer buf, int2 coord, int2 dims)
{
    const int2 c = clamp(coord, int2(0, 0), max(dims - 1, int2(0, 0)));
    return unpackHalf4x16(buf.Load2(uint(c.y * dims.x + c.x) * 8u));
}

// Clamped gather of the layer's .w (matches textureGather(..., 3)).
float4 gatherLayerW(RWByteAddressBuffer buf, float2 uv, int2 dims)
{
    const precise float2 pos = uv * float2(dims) - 0.5f;
    const int2 p0 = int2(floor(pos));
    const int2 mx = max(dims - 1, int2(0, 0));
    const int2 lo = clamp(p0, int2(0, 0), mx);
    const int2 hi = clamp(p0 + 1, int2(0, 0), mx);
    return float4(
        f16tof32(buf.Load(uint(hi.y * dims.x + lo.x) * 8u + 4u) >> 16u),
        f16tof32(buf.Load(uint(hi.y * dims.x + hi.x) * 8u + 4u) >> 16u),
        f16tof32(buf.Load(uint(lo.y * dims.x + hi.x) * 8u + 4u) >> 16u),
        f16tof32(buf.Load(uint(lo.y * dims.x + lo.x) * 8u + 4u) >> 16u));
}

float4 sampleLayerHalf4Bilinear(RWByteAddressBuffer buf, float2 uv, int2 dims)
{
    const precise float2 pos = uv * float2(dims) - 0.5f;
    const int2 p0 = int2(floor(pos));
    const float2 f = frac(pos);
    const float4 c00 = loadLayerHalf4(buf, p0, dims);
    const float4 c10 = loadLayerHalf4(buf, p0 + int2(1, 0), dims);
    const float4 c01 = loadLayerHalf4(buf, p0 + int2(0, 1), dims);
    const float4 c11 = loadLayerHalf4(buf, p0 + int2(1, 1), dims);
    return lerp(lerp(c00, c10, f.x), lerp(c01, c11, f.x), f.y);
}

#ifdef DELTA_HUD_LISTS_WRITES
void addTile(RWByteAddressBuffer listsWrite, uint2 limitXy, uint list, uint2 tile, uint flags)
{
    uint place = 0u;
    listsWrite.InterlockedAdd((list * 4u + 3u) * 4u, 1u, place);
    listsWrite.Store(tileAt(limitXy, list, place) * 4u, tile.x | (tile.y << 16u) | flags);
    uint prevY = 0u;
    if (place % HudListRow == 0u) // the first tile of a row counts it
        listsWrite.InterlockedMax((list * 4u + 1u) * 4u, place / HudListRow + 1u, prevY);
}

void addTile(RWByteAddressBuffer listsWrite, uint2 limitXy, uint list, uint2 tile)
{
    addTile(listsWrite, limitXy, list, tile, 0u);
}
#else
bool takeTile(ByteAddressBuffer listsRead, uint2 limitXy, uint list, uint2 groupId, out uint2 tile, out bool hold, out bool moves, out bool blurs)
{
    hold = false;
    moves = false;
    blurs = false;
    const uint place = groupId.y * HudListRow + groupId.x;
    tile = uint2(0u, 0u);
    if (place >= listsRead.Load((list * 4u + 3u) * 4u))
        return false;
    const uint both = listsRead.Load(tileAt(limitXy, list, place) * 4u);
    tile = uint2(both, both >> 16u) & 0x3FFFu;
    hold = (both & HudHold) != 0u;
    moves = (both & HudMoves) != 0u;
    blurs = (both & HudBlurs) != 0u;
    return true;
}

bool takeTile(ByteAddressBuffer listsRead, uint2 limitXy, uint list, uint2 groupId, out uint2 tile, out bool hold, out bool moves)
{
    bool blurs;
    return takeTile(listsRead, limitXy, list, groupId, tile, hold, moves, blurs);
}

bool takeTile(ByteAddressBuffer listsRead, uint2 limitXy, uint list, uint2 groupId, out uint2 tile, out bool hold)
{
    bool moves;
    return takeTile(listsRead, limitXy, list, groupId, tile, hold, moves);
}

bool takeTile(ByteAddressBuffer listsRead, uint2 limitXy, uint list, uint2 groupId, out uint2 tile)
{
    bool hold;
    return takeTile(listsRead, limitXy, list, groupId, tile, hold);
}
#endif

#endif // DELTA_HUD_LISTS_HLSLI
