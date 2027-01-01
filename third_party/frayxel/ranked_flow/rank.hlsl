// Adapted from lrylnx, Ranked Flow v6 (PR #5). Rank nine proposals per direction.
cbuffer shape : register(b0) {
    uint4 info;
}
SamplerState bil : register(s0);
float length_squared(float2 a) {
    return dot(a, a);
}
float2 dims(Texture2D<float4> tex) {
    uint w, h;
    tex.GetDimensions(w, h);
    return float2(w, h);
}
float4 pick(Texture2D<float4> tex, float2 q) {
    return tex.Load(int3(clamp(floor(q), 0, dims(tex) - 1), 0));
}
float4 lin(Texture2D<float4> tex, float2 q) {
    return tex.SampleLevel(bil, q / dims(tex), 0);
}

Texture2D<float4> field : register(t2);
Texture2D<float4> lum : register(t3);
#ifdef __spirv__
[[vk::image_format("unknown")]]
#endif
RWTexture2D<float4> dst : register(u0);
#ifdef FX_FOUR_SRVS
Texture2D<float4> transfer : register(t0);
#else
Texture2D<float4> transfer : register(t4);
#endif

// Photometric error, cycle consistency, neighborhood support, texture and penalties.
struct Features {
    float4 a, b, c, d, e;
};

inline float2 side(float4 v, bool rev) {
    return rev ? v.zw : v.xy;
}
inline float bounded(float x, float scale) {
    return x / (x + scale);
}
inline float4 ring(Texture2D<float4> v, float2 q) {
    return pick(v, q);
}
inline float2 pickMotion(Texture2D<float4> field, Texture2D<float4> lum, Texture2D<float4> transfer,
                         float2 p, uint2 gid, bool rev) {
    float2 g = ((float2)gid) + .5f;
    float2 c = side(field[gid], rev);
    float2 size = dims(lum);
    float2 dirs[4] = {float2(1, 0), float2(-1, 0), float2(0, 1), float2(0, -1)};
    float2 props[9];
    props[0] = c;
    float2 local[4];
    float mixed = 0;
    for (int i = 0; i < 4; i++) {
        local[i] = side(ring(field, g + dirs[i]), rev);
        props[i + 1] = side(ring(field, g + dirs[i] * 3.f), rev);
        mixed += bounded(length(c - props[i + 1]), 3.f);
    }

    props[5] = 2.f * side(pick(transfer, p * .125f), rev);
    props[6] = 2.f * side(lin(transfer, p * .125f), rev);
    props[7] = -side(pick(field, (p + c) * .25f), !rev);
    props[8] = 0;
    int s = rev ? 1 : 0;
    float a = lin(lum, p)[s];
    float4 nearVal, farVal;
    for (int i = 0; i < 4; i++) {
        nearVal[i] = lin(lum, p + dirs[i] * 1.75f)[s];
        farVal[i] = lin(lum, p + dirs[i] * 6.f)[s];
    }
    float4 unit = ((float4).25f);
    float tex = dot(abs(nearVal - a), unit), wide = dot(abs(farVal - a), unit);
    float best = -1e6f;
    float2 chosen = c;
    [loop] for (int k = 0; k < 9; k++) {
        float2 v = props[k];

        if (k > 0 && length_squared(v - c) < .0225f)
            continue;

        float2 q = p + v;
        float2 back = side(lin(field, q * .25f), !rev);
        float2 backN = side(pick(field, q * .25f), !rev);
        float cycle = length(v + back), roundTrip = length(v + backN);
        float b = lin(lum, q)[1 - s];
        float4 nb, fb;
        float support = 0, broad = 0;
        for (int i = 0; i < 4; i++) {
            nb[i] = lin(lum, q + dirs[i] * 1.75f)[1 - s];
            fb[i] = lin(lum, q + dirs[i] * 6.f)[1 - s];
            support += bounded(length(v - local[i]), 1.5f);
            broad += bounded(length(v - props[i + 1]), 3.f);
        }
        float4 r = abs(nb - nearVal);
        float diff = abs(a - b), fine = dot(r, unit), coarse = dot(abs(fb - farVal), unit);
        float mag = length(v), delta = length(c - v);
        Features f;
        f.a = float4(bounded(diff, .036f), bounded(fine, .04f), bounded(coarse, .06f),
                     bounded(dot(abs((nb - b) - (nearVal - a)), unit), .04f));
        f.b = float4(bounded(cycle, 1.5f), bounded(roundTrip, 2.f), bounded(cycle, 2.f + .18f * mag),
                     bounded(delta, 3.f));
        f.c = float4(support * .25f, broad * .25f, mixed * .25f, bounded(mag, 14.f));
        f.d = float4(bounded(tex, .04f), bounded(wide, .07f), bounded(fine, .008f + tex),
                     bounded(coarse, .02f + wide));
        f.e = float4(any(q < .5f) || any(q > size - .5f), k == 0, mag < .01f,
                     bounded(min(min(r.x, r.y), min(r.z, r.w)), .025f));

        // Fixed polynomial fitted to the candidate scores. Preserve the evaluation order.
        float score = (0.385635878f) * f.a.x + (0.14675664f) * f.a.y + (-5.14965937f) * f.a.z +
                      (-3.63557634f) * f.a.w + (1.28454818f) * f.b.x + (0.0181895429f) * f.b.y +
                      (0.976816751f) * f.b.z + (0.434988501f) * f.b.w + (0.741442803f) * f.c.x +
                      (-2.77229888f) * f.c.y + (-1.95673022f) * f.c.w + (-2.38867857f) * f.d.z +
                      (-2.53860686f) * f.d.w + (-1.82140437f) * f.e.x + (-0.298578562f) * f.e.y +
                      (-0.782804244f) * f.e.z + (-0.889670808f) * f.e.w + (-1.36955193f) * f.a.y * f.c.z +
                      (2.1886275f) * f.a.y * f.d.x + (1.75183953f) * f.a.y * f.d.y +
                      (-1.00252895f) * f.a.z * f.c.z + (2.06371784f) * f.a.z * f.d.x +
                      (6.61185628f) * f.a.z * f.d.y + (0.577195253f) * f.b.z * f.c.z +
                      (-0.352627822f) * f.b.z * f.d.x + (0.282261265f) * f.b.z * f.d.y +
                      (2.98723448f) * f.b.w * f.c.z + (0.725119562f) * f.b.w * f.d.x +
                      (0.167058969f) * f.b.w * f.d.y + (1.01129924f) * f.c.x * f.c.z +
                      (0.142396541f) * f.c.x * f.d.x + (-0.644231635f) * f.c.x * f.d.y +
                      (-1.99192781f) * f.c.w * f.c.z + (0.518855999f) * f.c.w * f.d.x +
                      (3.39517118f) * f.c.w * f.d.y + (-2.32752034f) * f.d.z * f.c.z +
                      (-0.285600849f) * f.d.z * f.d.x + (-5.41094128f) * f.d.z * f.d.y +
                      (1.15290037f) * f.d.w * f.c.z + (0.0629521364f) * f.d.w * f.d.x +
                      (-6.02074633f) * f.d.w * f.d.y + (1.13151553f) * f.e.y * f.c.z +
                      (0.139481576f) * f.e.y * f.d.x + (0.1389725f) * f.e.y * f.d.y +
                      (-0.511302791f) * f.e.z * f.c.z + (0.917916176f) * f.e.z * f.d.x +
                      (0.761341552f) * f.e.z * f.d.y + (-1.18743123f) * f.a.x * f.a.x +
                      (0.212556842f) * f.a.y * f.a.y + (-0.151426216f) * f.a.z * f.a.z +
                      (-3.17589922f) * f.b.x * f.b.x + (-2.1298695f) * f.b.z * f.b.z +
                      (-0.904578137f) * f.b.w * f.b.w + (-1.01375934f) * f.c.x * f.c.x +
                      (1.07974096f) * f.c.y * f.c.y + (0.395678962f) * f.c.w * f.c.w +
                      (4.32405547f) * f.d.z * f.d.z + (6.08996243f) * f.d.w * f.d.w;
        if (score > best) {
            best = score;
            chosen = v;
        }
    }
    return chosen;
}
[numthreads(8, 8, 1)]
void main(uint2 gid : SV_DispatchThreadID) {
    if (any(gid >= info.xy))
        return;
    float4 v = field[gid];

    float2 p = min(((float2)gid) * 4 + 2.f, dims(lum) - .5f);

    if (v.x >= 16384.f) {
        dst[gid] = v;
        return;
    }

    float2 a = pickMotion(field, lum, transfer, p, gid, false);
    float2 b = pickMotion(field, lum, transfer, p, gid, true);
    dst[gid] = float4(a, b);
}
