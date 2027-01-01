// "Cleaner UI" where the game gives an image without the interface, for the composition with BARE. What the shown image has and that one
// doesn't is interface, so there's nothing to guess: the scene of the generated frame is put together from the images without it, with
// XeFG's own weights, and the interface that is the same in both real frames goes over it, in its place. The one that changes is left to
// XeFG, and so is the one that moves but with SWAY, which puts it where it is in between, for it to go at the rate of the generated
// frames. The includer declares what DeltaCompositionQuads.comp does
// MADE: by the images that DeltaHudMade.comp makes where the game gives none. How much is known of the scene is in their alphas
// READS: of the tiles that have no interface, but read from others with it
// DRAWN: with what the game draws in both images (DeltaHudDrawn.comp). MARKS: with only that and no interface, where both images are the same
#ifdef MARKS
#define bareA warpA
#define bareB warpB
#else
layout(set = 0, binding = 3) uniform texture2D bareA;
layout(set = 0, binding = 4) uniform texture2D bareB;
#endif
#include "DeltaHudApart.glsl"
#ifdef READS
bool comes; // of the pixel, whether interface has come up in it since all of the tile was last looked at (DeltaHudBare.comp)
#endif
#define LINEAR(from, to, x) clamp(((x) - (from)) * (1.0 / ((to) - (from))), 0.0, 1.0)
float most(vec3 v) { return max(max(v.x, v.y), v.z); }
float least(vec3 v) { return min(min(v.x, v.y), v.z); }
#ifdef MADE
float behindHas = 1.0; // of the pixel, the least of both frames
#endif
// The most of the scene that can show through the interface: what it adds is neither less than nothing nor more than what it hides
bool blurs = false; // the tile's interface lets through nothing of the scene, or only a blurred one, that can't be put together: it goes as it is
float through(vec3 shown, vec3 bare) { return blurs ? 0.0 : min(least(shown / max(bare, 0.002)), least((1.0 - shown) / max(1.0 - bare, 0.002))); }
// How much alike the interface of the two frames is, by how much it differs and how much the scene behind does, which is what the share of it
// that shows through can be off by. Over a scene that hasn't changed, the same interface is the very same
float alike(vec3 overA, vec3 overB, vec3 changes)
{
    const float off = mix(0.15, 1.0, LINEAR(0.0, 0.06, most(abs(changes))));
    return LINEAR(0.08 * off, 0.03 * off, most(abs(overA - overB)));
}
// Whether what a warp found isn't interface that stays where it is, but goes with the scene: the other frame has none in that place. Nor does
// it over a scene of the interface's color, which says nothing
bool strays(vec3 seen, vec3 scene, texture2D shown, texture2D bare, vec2 at)
{
    if (!apart(seen, scene)) return false;
    const vec3 there = textureLod(sampler2D(shown, bilinear), at, 0.0).xyz, behind = textureLod(sampler2D(bare, bilinear), at, 0.0).xyz;
    return !apart(there, behind) && !sameOver(seen, scene, there, behind);
}
float strays(vec3 seenA, vec3 sceneA, vec3 seenB, vec3 sceneB, vec4 at)
{
    return float(strays(seenA, sceneA, warpB, bareB, at.xy) || strays(seenB, sceneB, warpA, bareA, at.zw));
}

// What the four pixels of a group say of how much of the scene shows through, by its detail: how much of what changes from one of them to the
// next changes in the shown image too, whatever the interface is. A panel may let through only a blurred scene, without any of it
vec3 fineOf(vec3 sA[4], vec3 sB[4], vec3 hA[4], vec3 hB[4])
{
    vec3 shows[4], behind[4], show = vec3(0.0), scene = vec3(0.0);
    vec2 sum = vec2(0.0);
    [[unroll]] for (int i = 0; i < 4; i++) { shows[i] = sB[i] - sA[i]; behind[i] = hB[i] - hA[i]; show += 0.25 * shows[i]; scene += 0.25 * behind[i]; }
    [[unroll]] for (int i = 0; i < 4; i++) sum += vec2(dot(shows[i] - show, behind[i] - scene), dot(behind[i] - scene, behind[i] - scene));
    return vec3(sum, 0.0004 + 0.5 * dot(scene, scene));
}
// The interface of a pixel over the scene of the generated frame, by what each real frame shows and has behind it.
// same: how much alike their interface is. later: the newer one's share where it isn't
float differ; // how much the interface of the two frames does
vec3 overScene(vec3 shownA, vec3 behindA, vec3 shownB, vec3 behindB, vec3 fine, vec3 scene, float later, out float same)
{
    const vec3 changes = behindB - behindA;
    const float top = clamp(min(through(shownA, behindA), through(shownB, behindB)), 0.0, 1.0), Few = 0.0004;
    float k = (top * Few + dot(shownB - shownA, changes)) / (Few + dot(changes, changes));
    k = clamp((k * fine.z + fine.x) / (fine.z + fine.y), 0.0, top);
    const vec3 overA = shownA - k * behindA, overB = shownB - k * behindB, farA = scene - behindA, farB = scene - behindB;
    const float a = dot(farA, farA) + 1e-5, b = dot(farB, farB) + 1e-5;
    same = alike(overA, overB, changes);
    differ = most(abs(overA - overB));
    return clamp(mix(overA, overB, mix(later, a / (a + b), same)) + k * scene, 0.0, 1.0);
}
// What the detail of the four pixels says of it in one frame, for where the other one has none to go by
vec2 detailOf(vec3 shown[4], vec3 bare[4])
{
    const vec3 show = 0.25 * (shown[0] + shown[1] + shown[2] + shown[3]), scene = 0.25 * (bare[0] + bare[1] + bare[2] + bare[3]);
    vec2 sum = vec2(0.0);
    [[unroll]] for (int i = 0; i < 4; i++) sum += vec2(dot(shown[i] - show, bare[i] - scene), dot(bare[i] - scene, bare[i] - scene));
    return sum;
}
// Interface that a frame alone has, which comes or goes little by little. a: whether it's the older one
vec3 overOne(vec3 shown, vec3 behind, vec2 detail, vec3 scene, bool a, float later)
{
    const float top = clamp(through(shown, behind), 0.0, 1.0), Few = 0.00002, k = clamp((top * Few + detail.x) / (Few + detail.y), 0.0, top);
    return mix(scene, clamp(shown - k * behind + k * scene, 0.0, 1.0), a ? 1.0 - later : later);
}
// The same for a panel that lets through only a blurred scene, by its tiles' means: what isn't of them goes from one frame to the other little
// by little, and so does all of it where the scene doesn't tell how much shows through
DECLARE_BLURRED
vec3 blurredA, blurredB, blurredScene;
float lets = 0.0; // how much of it shows through around here, by all the pairs before
void blurredAt(vec2 at)
{
    const uint turn = lists[BareTurn] / 2u;
    blurredA = BLURRED(1u - turn, at); blurredB = BLURRED(turn, at); blurredScene = BLURRED(2u, at);
    const vec2 p = at / 16.0 - 0.5, f = p - floor(p);
    vec2 sum = vec2(0.0);
    [[unroll]] for (int i = 0; i < 4; i++)
    {
        const ivec2 o = ivec2(i & 1, i >> 1);
        const uint from = throughAt(turn, ivec2(floor(p)) + o);
        const vec2 part = mix(1.0 - f, f, vec2(o));
        sum += part.x * part.y * unpackHalf2x16(lists[from + 1u]);
    }
    lets = clamp(sum.y / max(sum.x, 0.0001), 0.0, 1.0);
}
vec3 overBlurred(vec3 shownA, vec3 shownB, float later, out float same)
{
    const vec3 changes = blurredB - blurredA;
    // What the interface adds is neither less than nothing nor more than what it hides
    const float top = clamp(min(min(least(shownA / max(blurredA, 0.002)), least((1.0 - shownA) / max(1.0 - blurredA, 0.002))),
        min(least(shownB / max(blurredB, 0.002)), least((1.0 - shownB) / max(1.0 - blurredB, 0.002)))), 0.0, 1.0);
    const float k = clamp((lets * 0.01 + dot(shownB - shownA, changes)) / (0.01 + dot(changes, changes)), 0.0, top);
    const vec3 overA = shownA - k * blurredA, overB = shownB - k * blurredB;
    const float off = most(abs(overA - overB)); // the game's blur is of some other width
    same = LINEAR(0.2, 0.1, off);
    return clamp(mix(overA, overB, off < 0.25 ? later : step(0.499, later)) + k * blurredScene, 0.0, 1.0);
}
// Interface that stays where it is, in either frame or in both. stays: what isn't alike doesn't go with the scene either (DeltaHudTiles.comp),
// as a map that turns, a number that changes or a panel that comes at once: it's as in the nearer real frame, since between the two of them
// there would be a copy of each. Without that, it's XeFG's to make. alone: one of the frames has none in the tile, for sure
vec3 stillOver(vec3 stillA, vec3 hereA, bool hasA, vec3 stillB, vec3 hereB, bool hasB,
    vec3 fine, vec4 detail, vec3 scene, float later, vec3 own, bool stays, bool alone)
{
    float same;
#ifdef MADE
    if (behindHas < 0.2) return mix(own, mix(stillA, stillB, later), LINEAR(0.08, 0.03, most(abs(stillA - stillB)))); // as it's seen, whatever is behind it
    if (behindHas < 0.5) return own;
#endif
    if (blurs) // where it's of the color of the scene behind it, a frame seems to have none
    {
        const vec3 still = overBlurred(stillA, stillB, later, same);
        return stays ? still : mix(own, still, same);
    }
    const float nearer = blurs && most(abs(stillA - stillB)) < 0.25 ? later : step(0.499, later); // a blurred scene goes little by little
    const vec3 still = overScene(stillA, hereA, stillB, hereB, fine, scene, nearer, same);
    const vec3 changes = hasA && hasB ? still : overOne(hasA ? stillA : stillB, hasA ? hereA : hereB, hasA ? detail.xy : detail.zw, scene, hasA, nearer);
    return mix(stays ? changes : own, still, alone && !(hasA && hasB) ? 0.0 : same);
}

#ifdef DRAWN
// Of what the game draws in both images and stays in its place, instead of the scene: the other frame has the same there
// Two bits for each of the four pixels of a group, as coversOf: of what each warp reads for it, and in its place, from bit 8 on. Then from bit 26 on
// which of the four drawnOver goes after
uint lines = 0u, marks = 0u;
// 0 without any, 1 in a square or tile with some but nothing more is known of it, 2 next to some, 3 with some
uint coversOf(ivec2 at)
{
    at = clamp(at, ivec2(0), ivec2(pc.limit.xy) - 1);
    const uint own = lists[rowsAt(at)] >> uint(at.x & 15) & 0x10001u;
    return (own | own >> 15u) & 3u;
}
// Of the four at once, by their first and last corners: a row has 16 of them, and past its end it's the last one
uint coversOf(vec2 first, vec2 last)
{
    const ivec2 most = ivec2(pc.limit.xy) - 1, a = clamp(ivec2(first), ivec2(0), most), b = clamp(ivec2(last), ivec2(0), most);
    const uint top = lists[rowsAt(a)], bottom = lists[rowsAt(b)];
    const bool same = a.x >> 4 == b.x >> 4;
    const uvec4 own = uvec4(top, top, bottom, bottom) >> uvec4(a.x & 15, same ? b.x & 15 : 15, same ? a.x & 15 : 0, b.x & 15) & 0x10001u;
    const uint all = own.x | own.y << 2u | own.z << 4u | own.w << 6u;
    return (all | all >> 15u) & 255u;
}
// How opaque what the game draws in both is in a pixel, 0 without any, or below that where nothing is known of it yet
float lineOf(ivec2 at, uint covers)
{
    if (covers < 2u) return covers == 0u ? 0.0 : -1.0;
    const float a = float(pixelOf(at)) / 127.5 - 1.0;
    return clamp(a * LINEAR(0.1, 0.3, a), 0.0, 1.0);
}
const float Rim = 0.02; // next to what stays it's taken only where no warp found anything else
#endif
#ifdef MADE
// XeFG's weights by whether the scene is known where each warp reads, and how much of the pixel's isn't
float byKnown(inout float w[5], vec4 has)
{
    if (all(greaterThan(has, vec4(0.99)))) return 0.0;
    const vec4 k = clamp((has - 0.5) * 2.0, 0.0, 1.0), sure = max(k, 0.01);
    const vec2 a = vec2(w[0], w[2]), all_ = a * sure.xz + (1.0 - a) * sure.yw;
    w[0] = a.x * sure.x / all_.x; w[2] = a.y * sure.z / all_.y;
    w[1] = w[1] * all_.x / (w[1] * all_.x + (1.0 - w[1]) * all_.y);
    const vec2 left = vec2(w[0] * k.x + (1.0 - w[0]) * k.y, w[2] * k.z + (1.0 - w[2]) * k.w);
    return 1.0 - (w[1] * left.x + (1.0 - w[1]) * left.y);
}
// Interface that wasn't told, or was taken for the scene, leaves a hole: what is made is none of the colors that there are here in the real
// frames, nor in between, and XeFG's is. pc.unused.x is this mod's own: the interface is told by the frame's alpha (src/HudByAlpha.cpp), and none can have
// been missed
float hole(vec3 color, vec3 own, vec3 stillA, vec3 stillB)
{
    if (pc.unused.x != 0u) return 0.0;
    const vec3 lo = min(stillA, stillB), hi = max(stillA, stillB);
    return LINEAR(1.0, 2.0, most(max(lo - color, color - hi)) / (max(most(max(lo - own, own - hi)), 0.0) + 0.03));
}

// Whether a pixel shows the scene in both real frames: what is seen there is in the other frame's image without interface, where the scene goes
// to and comes from, and it isn't the same in both, as interface is. Where that image doesn't know the scene, the other side tells it alone.
// Next to a panel, what is made of the scene is none of the colors of these frames either, but there's no hole: what comes from under the panel
// is only seen in one of them, and what XeFG makes there is a copy of the panel's rim. In a translucent one that wasn't told, which goes along
// with the scene on one side only, there is. This mod's own. moved: where the warps by the motion vectors read
float follows(vec3 stillA, vec3 stillB, vec4 moved, float later)
{
    const vec2 way = moved.zw - moved.xy, here = moved.xy + later * way;
    const vec4 thereB = textureLod(sampler2D(bareB, bilinear), here + way, 0.0), thereA = textureLod(sampler2D(bareA, bilinear), here - way, 0.0);
    if (max(thereA.w, thereB.w) < 0.9) return 0.0;
    const float offA = thereB.w < 0.9 ? 0.0 : most(abs(stillA - thereB.xyz)), offB = thereA.w < 0.9 ? 0.0 : most(abs(stillB - thereA.xyz));
    return LINEAR(0.1, 0.05, max(offA, offB)) * LINEAR(0.01, 0.03, most(abs(stillA - stillB)));
}
#endif

#ifdef DRAWN
float unsure = 0.0; // how much of the pixel's scene none of the warps found
float clearly = 1.0; // and of what XeFG counts there, how much is of the warps that found none of what stays
// What none of the real frames nor XeFG has around there isn't the scene, but what a warp found somewhere else: then it's as XeFG has it. Not
// where XeFG counts on the clean warps about as much as on the others, which is this mod's own: a scene with a lot of detail is none of those
// colors either, and XeFG's has a copy of the line
vec3 likely(vec3 made, vec3 own, vec3 stillA, vec3 stillB)
{
    const vec3 lo = min(own, min(stillA, stillB)), hi = max(own, max(stillA, stillB));
    return mix(made, own, LINEAR(0.5, 1.0, most(max(lo - made, made - hi)) / (most(hi - lo) + 0.06)) * LINEAR(0.45, 0.25, clearly));
}
// What stays there over what was made of the scene. own: as XeFG has it. a: how opaque it is, as lineOf. v: the motion, in pixels
vec3 drawnOver(vec3 made, vec3 own, vec3 stillA, vec3 stillB, float a, ivec2 pixelAt, vec2 v)
{
    const vec3 still = mix(stillA, stillB, pc.flowStep.w / (1.0 + pc.flowStep.w));
    const vec3 seen = mix(made, still, LINEAR(0.6, 0.3, most(abs(stillA - stillB)) / (most(abs(still - made)) + 0.01)));
    [[branch]] if (a <= 0.0)
    {
        // Something else may stay next to it, as a gun: XeFG has that as it's in both frames
        const float stays = LINEAR(0.4, 0.2, most(max(abs(stillA - stillB), abs(own - still))) / (most(abs(still - made)) + 0.01));
        return likely(a < 0.0 ? seen : mix(made, still, stays), own, stillA, stillB);
    }
    // What it adds in each frame, by the scene that the other one has where it was or will be
    const vec2 at = vec2(pixelAt) + 0.5;
    const vec3 behindA = textureLod(sampler2D(bareB, bilinear), (at - v) / vec2(pc.limit.xy), 0.0).xyz, behindB = textureLod(sampler2D(bareA, bilinear), (at + v) / vec2(pc.limit.xy), 0.0).xyz;
    const vec3 addsA = stillA - (1.0 - a) * behindA, addsB = stillB - (1.0 - a) * behindB;
    const vec3 adds = clamp(0.5 * (addsA + addsB), max(max(stillA, stillB) - (1.0 - a), 0.0), max(min(stillA, stillB), 0.0)), over = (1.0 - a) * made + adds;
    const float differ = most(abs(addsA - addsB));
    // It says something only where it accounts for how the two frames differ there
    return mix(seen, mix(mix(made, seen, LINEAR(0.0, 0.3, a)), over, LINEAR(1.5, 1.0, differ / (most(abs(over - made)) + 0.02))), (1.0 - unsure) * LINEAR(1.5, 1.0, differ / (most(abs(stillA - stillB)) + 0.01)));
}
#endif
// A pixel. moved: where the warps by the motion vectors read, and flow: by the optical flow, in their images' coordinates. hereA and hereB:
// the images without interface, unmoved. What each of the warps found in the shown images, XeFG's weights, and the color that they make
vec3 hudBare(vec4 moved, vec4 flow, vec3 hereA, vec3 hereB, vec3 fine, vec4 detail, vec3 stillA, vec3 stillB,
    vec3 seenA, vec3 seenB, vec3 flowA, vec3 flowB, float w[5], vec3 own, bool stays, bool alone
#ifdef DRAWN
    , uint i // which of the four
#endif
    )
{
#ifdef MADE
    const vec4 scenesA = textureLod(sampler2D(bareA, bilinear), moved.xy, 0.0), scenesB = textureLod(sampler2D(bareB, bilinear), moved.zw, 0.0);
    const vec4 othersA = textureLod(sampler2D(bareA, bilinear), flow.xy, 0.0), othersB = textureLod(sampler2D(bareB, bilinear), flow.zw, 0.0);
    const vec3 sceneA = scenesA.xyz, sceneB = scenesB.xyz, otherA = othersA.xyz, otherB = othersB.xyz;
    const float unknown = byKnown(w, vec4(scenesA.w, scenesB.w, othersA.w, othersB.w));
#elif defined(MARKS)
    const vec3 sceneA = seenA, sceneB = seenB, otherA = flowA, otherB = flowB;
#else
    const vec3 sceneA = textureLod(sampler2D(bareA, bilinear), moved.xy, 0.0).xyz, sceneB = textureLod(sampler2D(bareB, bilinear), moved.zw, 0.0).xyz;
    const vec3 otherA = textureLod(sampler2D(bareA, bilinear), flow.xy, 0.0).xyz, otherB = textureLod(sampler2D(bareB, bilinear), flow.zw, 0.0).xyz;
#endif
#ifdef DRAWN
    // Where one of the warps found some, by the other ones
    const uvec4 covers = uvec4(lines >> 2u * i) >> uvec4(0u, 8u, 16u, 24u) & 3u;
    const bool here = (marks & 0xFF00u) != 0u;
    bool some = (lines >> 2u * i & 0x2020202u) != 0u;
    vec4 clean = mix(vec4(1.0), vec4(0.0), equal(covers, uvec4(3u)));
    const bvec4 ask = equal(covers, uvec4(1u)); const bool sure = some; // or it's only by what the frames show
    [[branch]] if (any(ask))
    {
        // By whether the other frame has the same there, as what stays does. Not where the two warps found the same: that's right anyway
        const vec4 stays = vec4(most(abs(sceneA - textureLod(sampler2D(bareB, bilinear), moved.xy, 0.0).xyz)), most(abs(sceneB - textureLod(sampler2D(bareA, bilinear), moved.zw, 0.0).xyz)),
            most(abs(otherA - textureLod(sampler2D(bareB, bilinear), flow.xy, 0.0).xyz)), most(abs(otherB - textureLod(sampler2D(bareA, bilinear), flow.zw, 0.0).xyz)));
        const vec2 off = vec2(most(abs(sceneA - sceneB)), most(abs(otherA - otherB)));
        clean = mix(clean, mix(clamp(stays / max(off.xxyy, 0.01) * 2.0 - 0.6, 0.0, 1.0), vec4(1.0), lessThan(off.xxyy, vec4(0.01))), ask);
        some = some || any(lessThan(clean, vec4(0.98)));
    }
    // XeFG's weights without them. The other ones may be of something else that is in the way, which XeFG knows: then it's left as it is
    const vec4 share = vec4(w[1] * w[0], w[1] * (1.0 - w[0]), (1.0 - w[1]) * w[2], (1.0 - w[1]) * (1.0 - w[2]));
    const vec4 used = share * mix(clean, vec4(Rim), equal(covers, uvec4(2u)));
    clearly = dot(share, clean);
    const float left = dot(used, vec4(1.0)); float unknown = LINEAR(0.1, 0.05, clearly);
#endif
#if defined(MARKS) || defined(READS)
    const bool hasA = false, hasB = false;
#else
    const bool hasA = apart(stillA, hereA), hasB = apart(stillB, hereB);
#endif
#ifdef READS
    if (comes) return own; // it's XeFG's to make until then
#endif
    if (!(
#ifdef DRAWN
        some || here ||
#endif
        hasA || hasB || apart(seenA, sceneA) || apart(seenB, sceneB) || apart(flowA, otherA) || apart(flowB, otherB))) return own;
    // The unmoved frames have a large share under the interface and next to it, because it doesn't move: here only if the scene doesn't either
    const float unmoved =
#ifdef DRAWN
        // The warps differ by what one of them found, and something that isn't known yet may stay here too, as XeFG has it
        here ? 0.0 : sure ? (1.0 - w[4]) * LINEAR(0.04, 0.02, most(max(abs(hereA - hereB), abs(own - hereA)))) :
#endif
        (1.0 - w[4]) * LINEAR(1.0, 0.5, (most(abs(hereA - hereB)) + 0.004) / (most(abs(sceneA - sceneB)) + 0.004));
    vec3 scene = mix(BLEND(BLEND(sceneA, sceneB, w[0]), BLEND(otherA, otherB, w[2]), w[1]), BLEND(hereA, hereB, w[3]), unmoved);
#ifdef DRAWN
    if (some || here) scene = (used.x * sceneA + used.y * sceneB + used.z * otherA + used.w * otherB) / max(left, 0.001);
    [[branch]] if (some && (left < 0.5 || !sure))
    {
        // What is next to it where XeFG's warp of the most weight found it
        const bool first = max(share.x, share.z) > max(share.y, share.w);
        const vec2 at = first ? (share.x > share.z ? moved.xy : flow.xy) : (share.y > share.w ? moved.zw : flow.zw);
        vec4 sum = vec4(0.0); const uint free = sure ? 2u : 1u;
        [[unroll]] for (int i = 0; i < 4; i++)
        {
            const vec2 beside = at + (vec2(i & 1, i >> 1) * 10.0 - 5.0) * pc.size.zw;
            if (coversOf(ivec2(beside * vec2(pc.limit.xy))) < free) sum += vec4(first ? textureLod(sampler2D(bareA, bilinear), beside, 0.0).xyz : textureLod(sampler2D(bareB, bilinear), beside, 0.0).xyz, 1.0);
        }
        // Next to something wide, as a panel, there's only more of it: then it's as XeFG makes it
        const vec3 fill = sum.w > 0.0 ? sum.xyz / sum.w : own;
        const float off = most(abs(scene - fill));
        // The other warps found something else, farther from what is next to it than what is taken out, or than how much they count
        if (sum.w == 0.0) unknown = LINEAR(0.02, 0.05, off);
        else if (left < 0.3 || !sure) unknown = max(unknown, max(LINEAR(2.0, 2.5, off / (most(abs(own - fill)) + 0.02)), LINEAR(1.0, 2.0, off / (dot(share, clean) + 0.02))));
        scene = mix(scene, fill, unknown);
    }
    // Where something stays without being known, and the warps left found what is far from it, as a gun next to it, it's as XeFG has it. How far is
    // this mod's own (0.4 and 0.2 in place of 0.75 and 0.45): next to a line XeFG's color is partly that of the frames unmoved, and passed for
    // something that stays
    const float still = here ? 0.0 : (1.0 - w[4]) * (!sure ? 1.0 : LINEAR(0.4, 0.2, most(max(abs(hereA - hereB), abs(own - hereA))) / (most(abs(scene - hereA)) + 0.004)));
    if (some) scene = mix(scene, BLEND(hereA, hereB, w[3]), max(unmoved, still));
    unsure = unknown;
#endif
    // Names and marks over what is in the scene, or an effect that isn't in the images without interface, are XeFG's to make
#ifdef MARKS
    const float along = 0.0;
#else
    const float along = mix(strays(seenA, sceneA, seenB, sceneB, moved), strays(flowA, otherA, flowB, otherB, flow), w[1]);
#endif
#ifdef MADE
    if (!(hasA || hasB))
    {
        float gap = hole(scene, own, stillA, stillB);
        if (gap > 0.0) gap *= 1.0 - follows(stillA, stillB, moved, pc.flowStep.w / (1.0 + pc.flowStep.w));
        return mix(scene, own, max(along, max(LINEAR(0.8, 1.0, unknown), gap)));
    }
#elif defined(DRAWN)
    // And here, as it's seen in both frames
    if (!(hasA || hasB))
    {
        if (here) marks |= 0x4000000u << i; // drawnOver goes after it
        return !some ? mix(scene, own, along) : here ? scene : likely(scene, own, stillA, stillB);
    }
    // Under what the game does tell, it's in the images without that
    if ((marks >> 8u + 2u * i & 1u) != 0u) scene = mix(scene, BLEND(hereA, hereB, w[3]), LINEAR(0.1, 0.05, most(abs(hereA - hereB))));
#else
    if (!(hasA || hasB)) return mix(scene, own, along);
#endif
    // It may show in one of them alone: over a scene of its color it can't be told, as a dark panel over what is black
    const vec3 over = stillOver(stillA, hereA, hasA, stillB, hereB, hasB, fine, detail, scene, pc.flowStep.w / (1.0 + pc.flowStep.w), own, stays, alone);
#ifdef MADE
    return mix(over, own, hole(over, own, stillA, stillB));
#else
    return over;
#endif
}

#ifdef SWAY
#include "DeltaHudSway.glsl"
// Whether interface is in the same place in the other frame too, over the scene that this one has there. Not if the other frame's came from
// where the one that goes would have, way, as another part of the same mark, of the same color
bool stuck(vec3 went, vec3 behind, texture2D shown, texture2D bare, texture2D whence, texture2D whenceBare, vec2 at, vec2 way)
{
    const vec3 there = textureLod(sampler2D(shown, bilinear), at, 0.0).xyz, scene = textureLod(sampler2D(bare, bilinear), at, 0.0).xyz;
    // The scene that is seen there may be of its color, and out of the screen there is none
    const vec3 came = textureLod(sampler2D(whence, bilinear), way, 0.0).xyz, under = textureLod(sampler2D(whenceBare, bilinear), way, 0.0).xyz;
    return apart(there, scene) && most(abs(went - there)) < 0.1 + min(most(abs(behind - scene)), 0.2) &&
        (most(abs(there - came)) > 0.1 || way != clamp(way, 0.0, 1.0) || !apart(came, under));
}
// How far a color is from the ones that the interface has around a place, 1 without any there. By its edges too, that aren't found to the pixel.
// The place itself is this mod's: a line of one pixel is in none of the four beside it, and was taken for what stays
float unlike(vec3 color, texture2D shown, texture2D bare, vec2 at, vec2 pixel)
{
    vec3 lo = vec3(1.0), hi = vec3(0.0); bool has = false;
    [[unroll]] for (int i = 0; i < 5; i++)
    {
        const vec2 q = i < 4 ? at + (vec2(i & 1, i >> 1) * 1.5 - 0.75) * pixel : at;
        const vec3 there = textureLod(sampler2D(shown, bilinear), q, 0.0).xyz;
        const bool is = apart(there, textureLod(sampler2D(bare, bilinear), q, 0.0).xyz); // the scene next to it says nothing of its colors
        has = has || is; lo = is ? min(lo, there) : lo; hi = is ? max(hi, there) : hi;
    }
    return has ? max(most(max(lo - color, color - hi)), 0.0) : 1.0;
}
// As the strays above, by two places. both: whether the second one counts
float strays(vec3 seenA, vec3 sceneA, vec3 seenB, vec3 sceneB, vec4 at, vec4 stays, bool both)
{
    return float((strays(seenA, sceneA, warpB, bareB, at.xy) && (!both || strays(seenA, sceneA, warpB, bareB, stays.xy))) ||
        (strays(seenB, sceneB, warpA, bareA, at.zw) && (!both || strays(seenB, sceneB, warpA, bareA, stays.zw))));
}
// Where the interface that is at a pixel goes, from the older frame to the newer one. later: how much of the way it still has to go
vec2 swayOf(vec2 at, float later)
{
    vec2 d = swayAt(at);
    [[unroll]] for (int i = 0; i < 2; i++) if (d.x != Nowhere) d = swayBetween(at + later * d);
    return goes(d) ? d : vec2(0.0);
}
// As hudBare, where the interface goes from one place to another. at: the pixel's middle
vec3 hudSway(vec2 at, vec4 moved, vec4 flow, vec3 hereA, vec3 hereB, vec3 fine, vec4 detail, vec3 stillA, vec3 stillB,
    vec3 seenA, vec3 seenB, vec3 flowA, vec3 flowB, float w[5], vec3 own, bool stays, bool alone)
{
    const float t = pc.flowStep.w / (1.0 + pc.flowStep.w);
    const vec2 d = swayOf(at, 1.0 - t);
    const bool sways = dot(d, d) > 0.0, far = dot(d, d) > 1024.0; // far: so that it isn't alike in its old place, nor what turns next to a rim
    const vec4 from = vec4(at - t * d, at + (1.0 - t) * d) * pc.inverse; // where it is in each frame
    const vec4 way = from + vec4(-d, d) * pc.inverse;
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
    // What is seen to go may be the blurred scene behind a panel that stays
    const bool panel = blurs && (hasA || hasB);
    if (panel) still = overBlurred(stillA, stillB, t, stay);
    else if (hasA || hasB) still = overScene(stillA, hereA, stillB, hereB, fine, scene, t, stay);
    // What stays, as a crosshair, while something goes past it: neither did it come from where that would have, nor is it where that would go
    [[branch]] if (sways && hasA && hasB && !panel && most(abs(stillA - stillB)) < most(abs(hereA - hereB)) + 0.03)
    {
        const vec4 ways = vec4(at - d, at + d) * pc.inverse;
        if (max(unlike(stillB, warpA, bareA, ways.xy, pc.inverse.xy), unlike(stillA, warpB, bareB, ways.zw, pc.inverse.zw)) > 0.25) return still;
    }
    // How far from where the scene goes, in pixels: all the way between the real frames, the same for each generated one, in the middle of what
    // it is off in the farther of them
    const vec4 away = (from - moved) / pc.inverse; const float off = 0.667 * length(away.zw - away.xy);
    vec3 color = scene; float found = 0.0;
    if (goneA && goneB)
    {
        const vec3 gone = overScene(wentA, behindA, wentB, behindB, vec3(0.0, 0.0, 1.0), scene, step(0.499, t), same);
        // Not alike, as in a map that turns or a number that changes: as in the nearer frame, since both would be a copy of each. But if it is
        // where it stays, it's of something else, next to it. What differs little is still the same one, however little the scene behind it changed
        found = max(same, LINEAR(0.25, 0.1, differ));
        color = mix(gone, still, stay * (1.0 - found));
        // One of them may be what stays there, over the one that goes
        const bool other = far && found < 0.5;
        // XeFG makes what goes right with the scene better, but for what is alike to the last: its edges by one frame alone are rough
        found = mix(same, found, LINEAR(0.5, 1.5, off));
        [[branch]] if (other)
        {
            const bool stuckA = stuck(wentA, behindA, warpB, bareB, warpA, bareA, from.xy, way.xy), stuckB = stuck(wentB, behindB, warpA, bareA, warpB, bareB, from.zw, way.zw);
            if (stuckA != stuckB) color = stuckA ? overOne(wentB, behindB, vec2(0.0), scene, false, 1.0) : overOne(wentA, behindA, vec2(0.0), scene, true, 0.0);
            else if (stuckA) color = scene;
            if (stuckA || stuckB) found = 1.0;
        }
    }
    else if ((goneA || goneB) && (hasA || hasB))
    {
        // Its edge, or what is there in one frame alone. Not where neither of them has any: what goes past there, both have
        // Not what stays in the place that it would come from
        if (far && (goneA ? stuck(wentA, behindA, warpB, bareB, warpA, bareA, from.xy, way.xy) : stuck(wentB, behindB, warpA, bareA, warpB, bareB, from.zw, way.zw))) found = 1.0;
        else color = overOne(goneA ? wentA : wentB, goneA ? behindA : behindB, vec2(0.0), scene, goneA, t);
    }
    else
    {
        // As in hudBare, but the interface that a warp finds in a frame is in the other one as far as this one goes
        const vec4 other = vec4(moved.xy + d * pc.inverse.zw, moved.zw - d * pc.inverse.xy), others = vec4(flow.xy + d * pc.inverse.zw, flow.zw - d * pc.inverse.xy);
        // Nor what stays next to it, that a warp brings here
        const float along = mix(strays(seenA, sceneA, seenB, sceneB, other, moved, sways), strays(flowA, otherA, flowB, otherB, others, flow, sways), w[1]);
        return sways || !(hasA || hasB) ? mix(scene, own, along) : stillOver(stillA, hereA, hasA, stillB, hereB, hasB, fine, detail, scene, t, own, stays, alone);
    }
    // What goes with the scene, as names and marks over it or an effect that isn't in the images without interface, is XeFG's to make
    color = mix(color, own, (1.0 - found) * LINEAR(4.0, 2.0, off));
    return panel ? mix(color, still, stay) : color;
}
#endif
