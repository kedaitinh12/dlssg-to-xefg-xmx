// "Cleaner UI", for the compositions with HUD. The mask (DeltaHud.comp) is what stays on the screen while the scene moves: the game's
// interface. XeFG is given it drawn into the frames and carries
// it along with the scene, which leaves a faint copy to a side. A thread is 2 x 2 pixels and so is a texel of the mask.
//
// What this does wrong is seen more than the copy it takes away. So a pixel keeps XeFG's own color unless the two real frames bear out
// each step: that what a warp has in it does stay in its place (hudStays), that the unmoved frames don't show the scene where it no longer
// is (hudShown), and that what comes out isn't something that neither of them has there (hudStray).
// The includer declares warpA, warpB, bilinear and motion, and defines INVERSE_SIZE, CELLS, MOTION_SCALE, MOTION_ORIGIN and MOVE.
layout(set = 0, binding = 13) uniform texture2D hudMask;
#define LINEAR(from, to, x) clamp(((x) - (from)) * (1.0 / ((to) - (from))), 0.0, 1.0)
float most(vec3 v) { return max(max(v.x, v.y), v.z); }
float least(vec3 v) { return min(min(v.x, v.y), v.z); }

// Share of interface in what a warp reads offset pixels away. Under 2 pixels it's the interface in its own place
float hudAt(vec2 here, vec2 offset)
{
    return dot(offset, offset) > 4.0 ? smoothstep(0.1, 0.5, textureLod(sampler2D(hudMask, bilinear), (here + offset) * INVERSE_SIZE, 0.0).x) : 0.0;
}
// Whether what the other frame shows there does move that way: not something in front, nor past the border. times: of the motion vectors
float movesSo(vec2 here, vec2 offset, float times)
{
    const vec2 at = (here + offset) * INVERSE_SIZE;
    if (any(lessThan(at, vec2(0.0))) || any(greaterThan(at, vec2(1.0)))) return 0.0;
    const ivec2 cell = clamp(ivec2(at * pc.cells.xy), ivec2(0), CELLS - 1);
    const vec2 own = texelFetch(motion, MOTION_ORIGIN + cell, 0).xy * MOTION_SCALE * MOVE * times;
    return 1.0 - smoothstep(0.2, 0.4, distance(own, offset) / max(length(offset), 1.0));
}
// For a pair of warps of the quad: how much to move its blend to the older frame's in x, and to the newer one's in y, since the other has
// the interface in it; z: both have
vec3 cleaner(vec2 here, vec2 older, vec2 newer)
{
    const float a = hudAt(here, older), b = hudAt(here, newer);
    vec3 r = vec3(b * (1.0 - a), a * (1.0 - b), a * b);
    [[branch]] if (max(r.x, r.y) > 0.0)
    {
        // Nearly always a single one of the two counts, so this is one look for whichever it is
        const bool first = r.x > 0.0;
        const float so = movesSo(here, first ? older : newer, first ? pc.flowStep.w : -1.0);
        [[branch]] if (first && r.y > 0.0) r.y *= movesSo(here, newer, -1.0);
        else r.y *= so;
        r.x *= so;
    }
    return r;
}
// The same with movesSo of both already known
vec3 cleaner(vec2 here, vec2 older, vec2 newer, vec2 so)
{
    const float a = hudAt(here, older), b = hudAt(here, newer);
    return vec3(b * (1.0 - a) * so.x, a * (1.0 - b) * so.y, a * b);
}
#define CLEANED(w, c) mix(mix(w, 1.0, (c).x), 0.0, (c).y)
// How much of that to do: what the warps have there, seenA and seenB, is interface if the other frame shows it in the same place
vec4 hudStays(vec2 here, vec2 older, vec2 newer, vec3 seenA, vec3 seenB)
{
    const vec3 otherA = textureLod(sampler2D(warpB, bilinear), (here + older) * pc.inverse.zw, 0.0).xyz;
    const vec3 otherB = textureLod(sampler2D(warpA, bilinear), (here + newer) * pc.inverse.xy, 0.0).xyz;
    const vec2 stays = vec2(LINEAR(0.05, 0.02, most(abs(otherB - seenB))), LINEAR(0.05, 0.02, most(abs(otherA - seenA))));
    return vec4(stays, stays.x * stays.y, 1.0);
}
// How much of the cleaned color to take instead of XeFG's own: not something that neither frame has here, unless its own is that too.
// slack: how far from what they have none of it is taken, and all
float hudStray(vec3 cleaned, vec3 own, vec3 a, vec3 b, vec2 slack)
{
    const vec3 lo = min(a, b), hi = max(a, b);
    return LINEAR(slack.x, slack.y, most(max(lo - cleaned, cleaned - hi)) - max(most(max(lo - own, own - hi)), 0.0));
}
float hudStray(vec3 cleaned, vec3 own, vec3 a, vec3 b) { return hudStray(cleaned, own, a, b, vec2(0.15, 0.0495)); }
// Both for a whole quad, where its colors aren't at hand: how much of clean to do for a pair of warps that it blends by w
vec3 hudChecked(vec3 clean, vec2 here, vec2 older, vec2 newer, float w)
{
    [[branch]] if (max(max(clean.x, clean.y), clean.z) <= 0.0) return clean;
    const vec3 seenA = textureLod(sampler2D(warpA, bilinear), (here + older) * pc.inverse.xy, 0.0).xyz;
    const vec3 seenB = textureLod(sampler2D(warpB, bilinear), (here + newer) * pc.inverse.zw, 0.0).xyz;
    clean *= hudStays(here, older, newer, seenA, seenB).xyz;
    return clean * hudStray(mix(seenB, seenA, CLEANED(w, clean)), mix(seenB, seenA, w),
        textureLod(sampler2D(warpA, bilinear), here * pc.inverse.xy, 0.0).xyz, textureLod(sampler2D(warpB, bilinear), here * pc.inverse.zw, 0.0).xyz);
}

// The pixel shows the interface in its own place
float hudHere(vec2 here) { return smoothstep(0.05, 0.4, textureLod(sampler2D(hudMask, bilinear), here * INVERSE_SIZE, 0.0).x); }
// How much of that to show of the two unmoved frames' pixels: not where they differ, which is the scene around a thin mark
float unchanged(vec3 a, vec3 b) { return 1.0 - smoothstep(0.03, 0.16, most(abs(a - b))); }
// The scene that each of them has behind the interface here, by where the other one shows it
struct Behind { vec3 a, b, overA, underA, overB, underB; float changes; };
Behind hudBehind(vec2 here, vec2 full)
{
    Behind r;
    r.a = textureLod(sampler2D(warpB, bilinear), (here - full) * pc.inverse.zw, 0.0).xyz;
    r.b = textureLod(sampler2D(warpA, bilinear), (here + full) * pc.inverse.xy, 0.0).xyz;
    r.overA = 1.0 / (r.a + 0.02); r.underA = 1.0 / (1.02 - r.a); r.overB = 1.0 / (r.b + 0.02); r.underB = 1.0 / (1.02 - r.b);
    r.changes = 1.0 / (most(abs(r.a - r.b)) + 0.012);
    return r;
}
// How much of the unmoved a and b can be shown, now being the scene that there is behind: through a translucent interface they still have
// the scenes of the real frames
float hudShown(Behind behind, vec3 a, vec3 b, vec3 now)
{
    // The most of the scene that there can be in the pixel: by how much less it changes than what's behind, and by its color
    const float through = min(min(most(abs(a - b)) * behind.changes + 0.012 * behind.changes, 1.0),
        min(least(min((a + 0.02) * behind.overA, (1.02 - a) * behind.underA)), least(min((b + 0.02) * behind.overB, (1.02 - b) * behind.underB))));
    const float wrong = through * max(most(max(min(behind.a, behind.b) - now, now - max(behind.a, behind.b))), 0.0);
    // Or one of them has no interface here, just the scene
    const float plain = LINEAR(0.12, 0.048, min(most(abs(behind.a - a)), most(abs(behind.b - b))));
    return LINEAR(0.07, 0.015, max(wrong, 3.0 * plain * max(most(max(min(a, b) - now, now - max(a, b))), 0.0)));
}

#ifdef LAYER
// By the layer (DeltaHudLayer.comp) of each real frame: a pixel is a times the scene behind it, plus rgb. Of those not to be used a is
// under 0. 1 is that there's surely no interface, and just under it, that it isn't known
layout(set = 0, binding = 2) uniform texture2D hudWide; // DeltaHudGrow.comp's: near the interface, in x
layout(set = 0, binding = 3) uniform texture2D layerA;
layout(set = 0, binding = 4) uniform texture2D layerB;
const float Known = 0.97, None = 0.9985;
struct Layered { vec4 here[2], from[2]; }; // the layers of the older frame and the newer one: at the pixel, and where its warps come from
// Near the interface
float hudRegion(vec2 p) { return textureLod(sampler2D(hudWide, bilinear), p * INVERSE_SIZE, 0.0).x; }
// Whether there's no interface in a pixel, by its a and by what is around it
float hudFree(float a, float region) { return a < Known ? 0.0 : a > None ? LINEAR(0.5, 0.4, region) : LINEAR(0.55, 0.45, region); }
// How alike the interface of a pixel is by each frame: its layers a and b, and what is seen in them
float hudAlike(vec4 a, vec4 b, vec3 sA, vec3 sB)
{
    const float k = min(a.w, b.w);
    const vec4 change = abs(a - b);
    const vec3 ownA = sA - k / a.w * (sA - a.xyz), ownB = sB - k / b.w * (sB - b.xyz);
    return LINEAR(0.2, 0.1, most(abs(ownA - ownB))) * LINEAR(0.3, 0.15, max(most(change.xyz), change.w));
}
// The pixel with the interface apart from the scene, instead of color, which is made with the mask alone: also only where all this says
// that it's right. so: whether each warp's scene moves as the vectors say; region: hudRegion here and where they come from; flowed and w1:
// the optical flow's color, and the vectors' share against it; shade: how much brighter mA's scene is than mB's under a light that goes
// with the camera. DeltaCompositionQuads.comp only does it where it changes something
vec3 hudApart(Layered l, vec3 shade, bool moves, vec2 so, float region, float regionA, float regionB, vec3 mA, vec3 mB, vec3 sA, vec3 sB, float w0, vec3 flowed, float w1, vec3 color)
{
    // The interface here: what is known of it by each frame has to be alike, and opaque it's as well with the mask
    const float t = pc.flowStep.w / (1.0 + pc.flowStep.w), k = min(l.here[0].w, l.here[1].w);
    if (k < 0.02) return color;
    const vec4 change = abs(l.here[0] - l.here[1]);
    const vec3 ownA = sA - k / l.here[0].w * (sA - l.here[0].xyz), ownB = sB - k / l.here[1].w * (sB - l.here[1].xyz), over = mix(ownA, ownB, t);
    const bool bare = k > Known;
    float trust = LINEAR(0.2, 0.1, most(abs(ownA - ownB))) * LINEAR(0.3, 0.15, max(most(change.xyz), change.w));
    // The scene, by each frame: how much of it is left there. A large piece of interface goes with the scene in the middle, as if there were none
    const float aA = l.from[0].w, aB = l.from[1].w;
    const vec3 a = clamp((mA - l.from[0].xyz) / max(aA, 0.35), 0.0, 1.0), b = clamp((mB - l.from[1].xyz) / max(aB, 0.35), 0.0, 1.0);
    // What is clean of it is used as XeFG would without interface. Where only one is, that one, if its scene does move as the vectors say
    float cleanA = LINEAR(0.35, 0.6, aA) * (aA > Known ? LINEAR(0.82, 0.72, regionA) : 1.0);
    float cleanB = LINEAR(0.35, 0.6, aB) * (aB > Known ? LINEAR(0.82, 0.72, regionB) : 1.0);
    // Where they don't agree, and it isn't known whether there's interface in one of them, the other one
    const float unlike = LINEAR(0.04, 0.12, most(abs(a - b))), unsureA = float(aA > Known && aA < None), unsureB = float(aB > Known && aB < None);
    const float lessA = unlike * unsureA * (1.0 - unsureB) * cleanB, lessB = unlike * unsureB * (1.0 - unsureA) * cleanA;
    cleanA *= 1.0 - lessA; cleanB *= 1.0 - lessB;
    // If both are, and still don't agree, that's mostly the vectors' fault, and XeFG's own color has it as well
    const float both = min(cleanA, cleanB), agree = max(LINEAR(0.3, 0.15, k * most(abs(a - b))), 0.25);
    const float onlyA = cleanA * (1.0 - cleanB), onlyB = cleanB * (1.0 - cleanA);
    trust *= max(both * agree, max(onlyA * so.x * hudFree(aA, regionA), onlyB * so.y * hudFree(aB, regionB)));
    const float w = clamp(mix(mix(w0, 1.0, onlyA), 0.0, onlyB), 0.0, 1.0);
    vec3 by = (mix(b, a, w) + (w0 - w) * shade) * k + over;
    // Without interface here, XeFG's own share of the optical flow, unless the two of them say the same; and nothing if there's no copy
    if (bare)
    {
        by = mix(by, flowed, (1.0 - w1) * (1.0 - both * agree));
        trust *= LINEAR(0.03, 0.08, most(abs(mA - mB)));
    }
    // Something that neither frame has here, nor the color by the mask. An interface that moves is taken for the scene in parts: nearly nothing
    // But where one of them surely has a small mark and the other only the scene, it's a copy: what goes by between the two may be in neither
    const bool copy = bare && !moves && max(aA, aB) > None && min(aA, aB) >= 0.0 && min(aA, aB) < 0.35 && max(regionA, regionB) < 0.9;
    [[branch]] if (!copy) trust *= mix(1.0, hudStray(by, color, sA, sB, moves ? vec2(0.04, 0.0132) : bare ? vec2(0.15, 0.0495) : vec2(0.1, 0.03)),
        bare || moves ? 1.0 : max(LINEAR(0.06, 0.03, most(abs(sA - sB))), LINEAR(0.85, 0.95, region)));
    // Nor for a difference that isn't seen, nor without interface
    const float some = max(max(1.0 - k, most(over)), max(aA > 0.0 ? 1.0 - aA : 1.0, aB > 0.0 ? 1.0 - aB : 1.0));
    return mix(color, by, trust * LINEAR(0.025, 0.05, most(abs(by - color))) * LINEAR(0.02, 0.06, some));
}
#endif
