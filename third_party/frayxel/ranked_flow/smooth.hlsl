// One half-resolution pass, once per pair. Avoid crossing layers when vectors disagree.
Texture2D<float4> field : register(t2);
Texture2D<float2> lum : register(t3);
#ifdef __spirv__
[[vk::image_format("unknown")]]
#endif
RWTexture2D<float4> dst : register(u0);
SamplerState bil : register(s0);
cbuffer Params : register(b0) {
    uint4 info;
}
float2 side(float4 v, int s) {
    return s ? v.zw : v.xy;
}
float sq(float2 d) {
    return dot(d, d);
}
float2 refine(int2 gid, int s, float2 a, float2 size) {
    float2 p = min(gid * 4 + 2, size - .5);
    float l = lum.SampleLevel(bil, p / size, 0)[s];
    float2 acc = 0;
    float total = 0;
    float rad = 9 + .002 * sq(a);
    [unroll] for (int i = 0; i < 9; i++) {
        int2 q = clamp(gid + int2(i % 3 - 1, i / 3 - 1), 0, int2(info.xy) - 1);
        float2 v = side(field[q], s);
        float r = lum.SampleLevel(bil, (q * 4 + 2) / size, 0)[s];
        float weight = rcp(1 + sq(v - a) / rad) * (.3 + .7 / (1 + 200 * (l - r) * (l - r)));
        acc += weight * v;
        total += weight;
    }
    float2 b = acc / total;
    if (sq(a - b) < .0001 || (sq(a) < .005 && sq(b) < .12))
        return a;
    float2 e = 0;
    [unroll] for (int i = 0; i < 4; i++) {
        float2 x = p + (float2(i % 2, i / 2) - .5) * 3.0;
        float r = lum.SampleLevel(bil, x / size, 0)[s];
        e += abs(r - float2(lum.SampleLevel(bil, (x + a) / size, 0)[1 - s],
                            lum.SampleLevel(bil, (x + b) / size, 0)[1 - s]));
    }
    return lerp(a, b, smoothstep(-.037, .003, e.x - e.y));
}
[numthreads(8, 8, 1)]
void main(uint2 gid : SV_DispatchThreadID) {
    if (any(gid >= info.xy))
        return;
    uint w, h;
    lum.GetDimensions(w, h);
    float4 a = field[gid];
    if (a.x >= 16384 || all(a == 0)) {
        dst[gid] = a;
        return;
    }
    dst[gid] = float4(refine(gid, 0, a.xy, float2(w, h)), refine(gid, 1, a.zw, float2(w, h)));
}
