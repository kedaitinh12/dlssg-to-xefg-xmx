// "Cleaner UI" where the game gives an image without the interface: how far the interface of each tile of 16 x 16 pixels went from the
// older real frame to the newer one, in pixels, by where it is in the newer one (DeltaHudSway.comp). The tiles without interface that are
// near one with it have that one's. Nowhere, for the others, and where it isn't found in the older frame
layout(set = 0, binding = 13) uniform texture2D sway;
const float Nowhere = 1000.0;
vec2 swayAt(vec2 at) { return texelFetch(sway, clamp(ivec2(floor(at / 16.0)), ivec2(0), textureSize(sway, 0) - 1), 0).xy; }
bool goes(vec2 d) { return d.x != Nowhere && dot(d, d) > 0.0; }
// The same between the tiles, for what turns or grows: of the four around, those that go about as the pixel's own
vec2 swayBetween(vec2 at)
{
    const vec2 own = swayAt(at), p = at / 16.0 - 0.5, o = floor(p), f = p - o;
    if (!goes(own)) return own;
    vec3 sum = vec3(own, 1.0) * 1e-3;
    [[unroll]] for (int i = 0; i < 4; i++)
    {
        const vec2 q = vec2(i & 1, i >> 1), d = swayAt((o + q + 0.5) * 16.0), w = mix(1.0 - f, f, q), apart = abs(d - own);
        if (goes(d) && max(apart.x, apart.y) < 5.0) sum += vec3(d, 1.0) * (w.x * w.y);
    }
    return sum.xy / sum.z;
}
