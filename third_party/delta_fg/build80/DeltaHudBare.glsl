// "Cleaner UI" where the game gives an image without the interface, for the composition with BARE. What the shown image has and that one
// doesn't is interface, so there's nothing to guess: the scene of the generated frame is put together from the images without it, with
// XeFG's own weights, and the interface that is the same in both real frames goes over it, in its place. The one that changes is left to
// XeFG, and so is the one that moves but with SWAY, which puts it where it is in between, for it to go at the rate of the generated
// frames. The includer declares what DeltaCompositionQuads.comp does
layout(set = 0, binding = 3) uniform texture2D bareA;
layout(set = 0, binding = 4) uniform texture2D bareB;
#include "DeltaHudApart.glsl"
#define LINEAR(from, to, x) clamp(((x) - (from)) * (1.0 / ((to) - (from))), 0.0, 1.0)
float most(vec3 v) { return max(max(v.x, v.y), v.z); }
float least(vec3 v) { return min(min(v.x, v.y), v.z); }
// The most of the scene that can show through the interface: what it adds is neither less than nothing nor more than what it hides
float through(vec3 shown, vec3 bare) { return min(least(shown / max(bare, 0.002)), least((1.0 - shown) / max(1.0 - bare, 0.002))); }
// How much alike the interface of the two frames is, by how much it differs and how much the scene behind does, which is what the share of it
// that shows through can be off by. Over a scene that hasn't changed, the same interface is the very same
float alike(vec3 overA, vec3 overB, vec3 changes)
{
    const float off = mix(0.15, 1.0, LINEAR(0.0, 0.06, most(abs(changes))));
    return LINEAR(0.08 * off, 0.03 * off, most(abs(overA - overB)));
}
// Whether a frame has interface where a warp found some in the other one
bool stays(texture2D shown, texture2D bare, vec2 at)
{
    return apart(textureLod(sampler2D(shown, bilinear), at, 0.0).xyz, textureLod(sampler2D(bare, bilinear), at, 0.0).xyz);
}

// Whether what a warp found isn't interface that stays where it is, but goes with the scene: the other frame has none in that place
float strays(bool inA, bool inB, vec4 at) { return float(inA && !stays(warpB, bareB, at.xy) || inB && !stays(warpA, bareA, at.zw)); }

// A pixel. at: where both images have it unmoved, moved: where the warps by the motion vectors read, and flow: by the optical flow, in
// their images' coordinates. What each of them found in the shown images, XeFG's weights, and the color that they make
vec3 hudBare(ivec2 at, vec4 moved, vec4 flow, vec3 stillA, vec3 stillB, vec3 seenA, vec3 seenB, vec3 flowA, vec3 flowB, float w[5], vec3 own)
{
    const vec3 hereA = texelFetch(bareA, at, 0).xyz, hereB = texelFetch(bareB, at, 0).xyz;
    const vec3 sceneA = textureLod(sampler2D(bareA, bilinear), moved.xy, 0.0).xyz, sceneB = textureLod(sampler2D(bareB, bilinear), moved.zw, 0.0).xyz;
    const vec3 otherA = textureLod(sampler2D(bareA, bilinear), flow.xy, 0.0).xyz, otherB = textureLod(sampler2D(bareB, bilinear), flow.zw, 0.0).xyz;
    const bool hasA = apart(stillA, hereA), hasB = apart(stillB, hereB);
    if (!(hasA || hasB || apart(seenA, sceneA) || apart(seenB, sceneB) || apart(flowA, otherA) || apart(flowB, otherB))) return own;
    // The unmoved frames have a large share under the interface and next to it, because it doesn't move: here only if the scene doesn't either
    const float unmoved = (1.0 - w[4]) * LINEAR(1.0, 0.5, (most(abs(hereA - hereB)) + 0.004) / (most(abs(sceneA - sceneB)) + 0.004));
    const vec3 scene = mix(BLEND(BLEND(sceneA, sceneB, w[0]), BLEND(otherA, otherB, w[2]), w[1]), BLEND(hereA, hereB, w[3]), unmoved);
    if (!(hasA || hasB))
    {
        // Names and marks over what is in the scene, or an effect that isn't in the images without interface, are XeFG's to make
        return mix(scene, own, mix(strays(apart(seenA, sceneA), apart(seenB, sceneB), moved), strays(apart(flowA, otherA), apart(flowB, otherB), flow), w[1]));
    }
    if (!(hasA && hasB)) return own;
    // How much of the scene shows through: by what the shown image changes from one frame to the other and what the scene behind does. If
    // that hardly changes, the most that can be
    const vec3 changes = hereB - hereA;
    const float top = clamp(min(through(stillA, hereA), through(stillB, hereB)), 0.0, 1.0), Few = 0.0004;
    const float k = clamp((top * Few + dot(stillB - stillA, changes)) / (Few + dot(changes, changes)), 0.0, top);
    const vec3 overA = stillA - k * hereA, overB = stillB - k * hereB;
    // The interface as it is in the frame whose scene is more like this one there: what k is off by then matters less
    const vec3 farA = scene - hereA, farB = scene - hereB;
    const float a = dot(farA, farA) + 1e-5, b = dot(farB, farB) + 1e-5;
    return mix(own, clamp(mix(overA, overB, a / (a + b)) + k * scene, 0.0, 1.0), alike(overA, overB, changes));
}

#ifdef SWAY
#include "DeltaHudSway.glsl"
// Where the interface that is at a pixel goes, from the older frame to the newer one. later: how much of the way it still has to go
vec2 swayOf(vec2 at, float later)
{
    vec2 d = swayAt(at);
    [[unroll]] for (int i = 0; i < 2; i++) if (d.x != Nowhere) d = swayAt(at + later * d);
    return goes(d) ? d : vec2(0.0);
}
// The interface of a pixel over the scene of the generated frame, by what each real frame shows and has behind it, as hudBare does it.
// same: how much alike their interface is. later: the newer one's share where it isn't
vec3 overScene(vec3 shownA, vec3 behindA, vec3 shownB, vec3 behindB, vec3 scene, float later, out float same)
{
    const vec3 changes = behindB - behindA;
    const float top = clamp(min(through(shownA, behindA), through(shownB, behindB)), 0.0, 1.0), Few = 0.0004;
    const float k = clamp((top * Few + dot(shownB - shownA, changes)) / (Few + dot(changes, changes)), 0.0, top);
    const vec3 overA = shownA - k * behindA, overB = shownB - k * behindB, farA = scene - behindA, farB = scene - behindB;
    const float a = dot(farA, farA) + 1e-5, b = dot(farB, farB) + 1e-5;
    same = alike(overA, overB, changes);
    return clamp(mix(overA, overB, mix(later, a / (a + b), same)) + k * scene, 0.0, 1.0);
}
// As hudBare, where the interface goes from one place to another. at: the pixel's middle
vec3 hudSway(vec2 at, vec4 moved, vec4 flow, vec3 stillA, vec3 stillB, vec3 seenA, vec3 seenB, vec3 flowA, vec3 flowB, float w[5], vec3 own)
{
    const float t = pc.flowStep.w / (1.0 + pc.flowStep.w);
    const vec2 d = swayOf(at, 1.0 - t);
    const bool sways = dot(d, d) > 0.0;
    const vec4 from = vec4(at - t * d, at + (1.0 - t) * d) * pc.inverse; // where it is in each frame
    const vec3 hereA = texelFetch(bareA, ivec2(at), 0).xyz, hereB = texelFetch(bareB, ivec2(at), 0).xyz;
    const vec3 wentA = textureLod(sampler2D(warpA, bilinear), from.xy, 0.0).xyz, wentB = textureLod(sampler2D(warpB, bilinear), from.zw, 0.0).xyz;
    const vec3 behindA = textureLod(sampler2D(bareA, bilinear), from.xy, 0.0).xyz, behindB = textureLod(sampler2D(bareB, bilinear), from.zw, 0.0).xyz;
    const vec3 sceneA = textureLod(sampler2D(bareA, bilinear), moved.xy, 0.0).xyz, sceneB = textureLod(sampler2D(bareB, bilinear), moved.zw, 0.0).xyz;
    const vec3 otherA = textureLod(sampler2D(bareA, bilinear), flow.xy, 0.0).xyz, otherB = textureLod(sampler2D(bareB, bilinear), flow.zw, 0.0).xyz;
    const bool hasA = apart(stillA, hereA), hasB = apart(stillB, hereB), goneA = sways && apart(wentA, behindA), goneB = sways && apart(wentB, behindB);
    if (!(hasA || hasB || goneA || goneB || apart(seenA, sceneA) || apart(seenB, sceneB) || apart(flowA, otherA) || apart(flowB, otherB))) return own;
    const float unmoved = (1.0 - w[4]) * LINEAR(1.0, 0.5, (most(abs(hereA - hereB)) + 0.004) / (most(abs(sceneA - sceneB)) + 0.004));
    const vec3 scene = mix(BLEND(BLEND(sceneA, sceneB, w[0]), BLEND(otherA, otherB, w[2]), w[1]), BLEND(hereA, hereB, w[3]), unmoved);
    float same = 0.0, stay = 0.0;
    vec3 still = scene;
    if (hasA && hasB) still = overScene(stillA, hereA, stillB, hereB, scene, t, stay);
    vec3 color = scene;
    if (goneA && goneB)
    {
        const vec3 gone = overScene(wentA, behindA, wentB, behindB, scene, t, same);
        // Not alike, but it is where it stays: it's of something else, next to it
        color = mix(gone, still, stay * (1.0 - same));
    }
    else if (goneA || goneB)
    {
        // Its edge, or what is there in one frame alone
        const vec3 shown = goneA ? wentA : wentB, behind = goneA ? behindA : behindB;
        const float k = clamp(through(shown, behind), 0.0, 1.0);
        color = mix(scene, clamp(shown - k * behind + k * scene, 0.0, 1.0), goneA ? 1.0 - t : t);
    }
    else if (!sways && (hasA || hasB)) return hasA && hasB ? mix(own, still, stay) : own;
    else
    {
        // As in hudBare, but the interface that a warp finds in a frame is in the other one as far as this one goes
        const vec4 other = vec4(moved.xy + d * pc.inverse.zw, moved.zw - d * pc.inverse.xy), others = vec4(flow.xy + d * pc.inverse.zw, flow.zw - d * pc.inverse.xy);
        return mix(scene, own, mix(strays(apart(seenA, sceneA), apart(seenB, sceneB), other), strays(apart(flowA, otherA), apart(flowB, otherB), others), w[1]));
    }
    // What goes with the scene, as names and marks over it or an effect that isn't in the images without interface, is XeFG's to make
    const vec4 away = (from - moved) / pc.inverse;
    return mix(color, own, LINEAR(4.0, 2.0, sqrt(max(dot(away.xy, away.xy), dot(away.zw, away.zw)))));
}
#endif
