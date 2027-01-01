// Keep an exiting surface unless the original also projects inside the image.
Texture2D<float4> original : register(t2);
Texture2D<float2> luma : register(t3);
#ifdef FX_FOUR_SRVS
Texture2D<float4> candidate : register(t0);
#else
Texture2D<float4> candidate : register(t4);
#endif
#ifdef __spirv__
[[vk::image_format("unknown")]]
#endif
RWTexture2D<float4> outputFlow : register(u0);
SamplerState bilinear : register(s0);
cbuffer Params : register(b0) {
    uint4 info;
}
float2 side(float4 v, int s) {
    return s ? v.zw : v.xy;
}
float sq(float2 d) {
    return dot(d, d);
}
float confidence(Texture2D<float4> vectors, float2 p, float2 v, int s) {
    float2 q = p + v;
    float2 inv = side(vectors.SampleLevel(bilinear, q / (4 * info.xy), 0), 1 - s);
    float2 nearest = side(vectors[clamp(int2(floor(q * .25)), 0, int2(info.xy) - 1)], 1 - s);
    float e = min(sq(v + inv), sq(v + nearest) + .22);
    return rcp(1 + e / (1.15 + .002 * sq(v)));
}
float2 choose(int2 gid, int s, float2 a, float2 b, float2 size) {
    float diff = sq(b - a);
    if (diff < .0225)
        return a;
    float2 p = min(gid * 4 + 2, size - .5);
    float2 extent = min(p + a, size - p - a);
    float outA = min(extent.x, extent.y);
    extent = min(p + b, size - p - b);
    float outB = min(extent.x, extent.y);
    bool exitA = outA < 0 && outB >= 0;
    float cb = confidence(candidate, p, b, s);
    float rad = 1.6 + .002 * sq(b);
    float support = 0;
    [unroll] for (int i = 0; i < 9; i++) {
        int2 q = clamp(gid + int2(i % 3 - 1, i / 3 - 1), 0, int2(info.xy) - 1);
        float2 v = side(candidate[q], s);
        support += rad / (rad + sq(v - b));
    }
    // A weak return alone at a thin edge need not be a bad candidate. Check support too.
    bool conflict = cb < .10 && support < 2.45 && diff > 3;
    return exitA || conflict ? a : b;
}
[numthreads(8, 8, 1)]
void main(uint2 gid : SV_DispatchThreadID) {
    if (any(gid >= info.xy))
        return;
    uint w, h;
    luma.GetDimensions(w, h);
    float4 a = original[gid], b = candidate[gid];
    if (a.x >= 16384 || all(a == b)) {
        outputFlow[gid] = a;
        return;
    }
    outputFlow[gid] =
        float4(choose(gid, 0, a.xy, b.xy, float2(w, h)), choose(gid, 1, a.zw, b.zw, float2(w, h)));
}
