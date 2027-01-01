// Coarse adaptive search followed by a small refinement within the same thread group.
Texture2D<float2> lum : register(t2);
Texture2D<float4> prior : register(t3);
#ifdef __spirv__
[[vk::image_format("unknown")]]
#endif
RWTexture2D<float4> dst : register(u0);
groupshared float2 costs[128];
groupshared float4 motions[128];
float2 side(float4 v, int s) {
    return s ? v.zw : v.xy;
}
float2 readAt(int2 q, int2 size) {
    return lum[clamp(q, 0, size - 1)];
}
float2 penalty(float2 a, float2 b) {
    return min(.135, abs(a - b));
}
[numthreads(128, 1, 1)]
void main(uint2 tile : SV_GroupID, uint lane : SV_GroupIndex) {
    uint w, h, x, y;
    lum.GetDimensions(w, h);
    prior.GetDimensions(x, y);
    int2 size = int2(w, h), p = min(int2(tile) * 4 + 2, size - 1);
    float4 v = prior[tile];
    float2 err = 0;
    [unroll] for (int s = 0; s < 2; s++) {
        float2 d = side(v, s);
        float2 back = side(prior[clamp(int2(floor((p + d) * .25)), 0, int2(x, y) - 1)], 1 - s);
        float e = 0;
        [unroll] for (int k = 0; k < 4; k++) {
            int2 a = clamp(p + int2(k % 2, k / 2) * 3 - 2, 0, size - 1);
            e += abs(lum[a][s] - readAt(a + int2(round(d)), size)[1 - s]);
        }
        err[s] = e + .06 * min(3., length(d + back));
    }
    if (v.x >= 16384 || max(err.x, err.y) < .12) {
        if (!lane)
            dst[tile] = v;
        return;
    }
    float2 refVal[9];
    [unroll] for (int k = 0; k < 9; k++) refVal[k] = readAt(p + int2(k % 3, k / 3) * 3 - 3, size);
    float2 best = 1e4;
    float4 flow = v;
    [unroll] for (int j = 0; j < 2; j++) {
        int t = int(lane) + j * 128;
        int2 a = int2(t % 16 - 8, t / 16 - 8);
        int2 d = a + sign(a) * max(abs(a) - 2, 0) * int2(2, 1);
        int2 q = p + d;
        float2 sad = 0;
        [unroll] for (int k = 0; k < 9; k++) sad +=
            penalty(refVal[k], readAt(q + int2(k % 3, k / 3) * 3 - 3, size).yx);
        float2 cost = sad + .0012 * length(float2(d));
        if (any(q < 0) || any(q >= size))
            cost = 100;
        if (cost.x < best.x)
            flow.xy = d;
        if (cost.y < best.y)
            flow.zw = d;
        best = min(best, cost);
    }
    costs[lane] = best;
    motions[lane] = flow;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint gap = 64; gap; gap >>= 1) {
        if (lane < gap) {
            float2 c = costs[lane + gap];
            if (c.x < costs[lane].x)
                motions[lane].xy = motions[lane + gap].xy;
            if (c.y < costs[lane].y)
                motions[lane].zw = motions[lane + gap].zw;
            costs[lane] = min(costs[lane], c);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    float4 seed = motions[0];
    GroupMemoryBarrierWithGroupSync();
    if (lane < 32) {
        int2 d = int2(int(lane % 5) - 2, int(lane / 5) % 3 - 1);
        float4 hypothesis = (lane < 15 ? seed : round(v)) + float4(d, d);
        float2 cost = 0;
        [unroll] for (int s = 0; s < 2; s++) {
            int2 step = int2(side(hypothesis, s));
            int2 q = p + step;
            float sad = 0;
            [unroll] for (int j = 0; j < 16; j++) {
                int2 delta = int2(j % 4, j / 4) * 2 - 3;
                sad += min(.15, abs(readAt(p + delta, size)[s] - readAt(q + delta, size)[1 - s]));
            }
            cost[s] =
                (any(q < 0) || any(q >= size) || lane >= 30) ? 100 : sad + .0015 * length(float2(step));
        }
        costs[lane] = cost;
        motions[lane] = hypothesis;
    }
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint gap = 16; gap; gap >>= 1) {
        if (lane < gap) {
            float2 c = costs[lane + gap];
            if (c.x < costs[lane].x)
                motions[lane].xy = motions[lane + gap].xy;
            if (c.y < costs[lane].y)
                motions[lane].zw = motions[lane + gap].zw;
            costs[lane] = min(costs[lane], c);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (!lane)
        dst[tile] = float4(err.x < .08 ? v.xy : motions[0].xy, err.y < .08 ? v.zw : motions[0].zw);
}
