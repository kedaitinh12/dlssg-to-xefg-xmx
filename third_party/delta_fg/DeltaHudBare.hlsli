// SPDX-License-Identifier: GPL-3.0-or-later
// Port of xefg-FakeMichau-tuned-by-Valarck (v15, commit 6956bfb: src/shaders/tuned/TunedHudBare.glsl, GPL-3.0) to HLSL.
//
// "Cleaner UI" where the game gives a picture without the interface, for the composition with BARE. What the shown picture has and that one
// doesn't is interface, so there's nothing to guess: the scene of the generated frame is put together from the pictures without it, with
// XeFG's own weights, and the interface that is the same in both real frames goes over it, in its place. The one that changes is left to
// XeFG, and so is the one that moves but with SWAY, which puts it where it is in between, for it to go at the rate of the generated
// frames. The includer declares what DeltaCompositionQuads.hlsl does.
//
// MADE (v17, commit 2de78a5): by the pictures that DeltaHudMade.hlsl makes where the game gives none. How much is known of the scene is in their
// alphas.
//
// DRAWN (v23, commit b10bec5): of the tiles that have what the game draws in both pictures over the scene, as the lines of a scope, or read
// from ones with it (DeltaHudDrawn.hlsl). MARKS, with DRAWN: and have no interface. READS (commit 5306bf9): of the ones without interface that read
// from others with it.
#ifndef DELTA_HUD_BARE_HLSLI
#define DELTA_HUD_BARE_HLSLI

#define BARE_LISTS listsRead
#include "DeltaHudApart.hlsli"

#define BARE_LINEAR(fromVal, toVal, x) saturate(((x) - (fromVal)) * (1.0f / ((toVal) - (fromVal))))

float most(float3 v)
{
    return max(max(v.x, v.y), v.z);
}

float least(float3 v)
{
    return min(min(v.x, v.y), v.z);
}

// The most of the scene that can show through the interface: what it adds is neither less than nothing nor more than what it hides
float through(float3 shown, float3 bare)
{
    return min(least(shown / max(bare, 0.002f)), least((1.0f - shown) / max(1.0f - bare, 0.002f)));
}

// How much alike the interface of the two frames is, by how much it differs and how much the scene behind does, which is what the share of
// it that shows through can be off by. Over a scene that hasn't changed, the same interface is the very same
float alike(float differ, float3 changes)
{
    const float off = lerp(0.15f, 1.0f, BARE_LINEAR(0.0f, 0.06f, most(abs(changes))));
    return saturate((differ - 0.08f * off) * (1.0f / (0.03f * off - 0.08f * off)));
}

// Whether what a warp found isn't interface that stays where it is, but goes with the scene: the other frame has none in that place. Nor does
// it over a scene of the interface's color, which says nothing
bool straysFrom(float3 seen, float3 scene, Texture2D<float4> shown, RWByteAddressBuffer bare, float2 uv)
{
    if (!apart(seen, scene))
        return false;
    const float3 there = shown.SampleLevel(bilinear, uv, 0.0f).xyz;
    const float3 behind = bareSampled(bare, uv);
    return !apart(there, behind) && !sameOver(seen, scene, there, behind);
}

float strays(float3 seenA, float3 sceneA, float3 seenB, float3 sceneB, float4 uv)
{
    bool so = straysFrom(seenA, sceneA, warpB, bareB, uv.xy);
    if (!so)
        so = straysFrom(seenB, sceneB, warpA, bareA, uv.zw);
    return so ? 1.0f : 0.0f;
}

// What the four pixels of a group have in common
struct Quad
{
    bool blurs;  // the tile's interface lets through nothing of the scene, or only a blurred one, that can't be put together: it goes as it is
    bool stays;  // what isn't alike there doesn't go with the scene either (DeltaHudTiles.hlsl), as a map that turns, a number that changes or a
                 // panel that comes at once
    bool alone;  // one of the frames has no interface in the tile, for sure
    float later; // the newer frame's share
    // How much of what changes from one pixel to the next changes in the shown picture too, whatever the interface is: how much of the scene
    // shows through, by its detail. A panel may let through only a blurred scene, without any of it. Between the two frames, and in each
    float3 fine;
    float4 detail;
    // The pictures without interface as blurred as that, of the two frames and in between, and how much of them shows through around here, by all
    // the pairs before
    float3 blurredA;
    float3 blurredB;
    float3 blurredScene;
    float lets;
};

float3 fineOf(float3 shownA[4], float3 shownB[4], float3 bareOfA[4], float3 bareOfB[4])
{
    float3 shows[4], behind[4];
    float3 show = float3(0.0f, 0.0f, 0.0f);
    float3 scene = float3(0.0f, 0.0f, 0.0f);
    float2 sum = float2(0.0f, 0.0f);
    [unroll] for (int i = 0; i < 4; ++i)
    {
        shows[i] = shownB[i] - shownA[i];
        behind[i] = bareOfB[i] - bareOfA[i];
        show += 0.25f * shows[i];
        scene += 0.25f * behind[i];
    }
    [unroll] for (int i = 0; i < 4; ++i)
        sum += float2(dot(shows[i] - show, behind[i] - scene), dot(behind[i] - scene, behind[i] - scene));
    return float3(sum, 0.0004f + 0.5f * dot(scene, scene));
}

float2 detailOf(float3 shown[4], float3 bareOf[4])
{
    const float3 show = 0.25f * (shown[0] + shown[1] + shown[2] + shown[3]);
    const float3 scene = 0.25f * (bareOf[0] + bareOf[1] + bareOf[2] + bareOf[3]);
    float2 sum = float2(0.0f, 0.0f);
    [unroll] for (int i = 0; i < 4; ++i)
        sum += float2(dot(shown[i] - show, bareOf[i] - scene), dot(bareOf[i] - scene, bareOf[i] - scene));
    return sum;
}

// middle: of the four pixels
Quad quadOf(float2 middle, bool blurs, bool stays, bool alone, float3 shownA[4], float3 shownB[4], float3 bareOfA[4], float3 bareOfB[4])
{
    Quad q;
    q.blurs = blurs;
    q.stays = stays;
    q.alone = alone;
    q.later = flowStep.w;
    q.fine = fineOf(shownA, shownB, bareOfA, bareOfB);
    q.detail = float4(detailOf(shownA, bareOfA), detailOf(shownB, bareOfB));
    q.blurredA = q.blurredB = q.blurredScene = float3(0.0f, 0.0f, 0.0f);
    q.lets = 0.0f;
    [branch] if (blurs)
    {
        const uint turn = listsRead.Load(BARE_TURN_AT * 4u) / 2u;
        q.blurredA = blurredOf(1u - turn, middle);
        q.blurredB = blurredOf(turn, middle);
        q.blurredScene = blurredOf(2u, middle);
        const float2 p = middle / 16.0f - 0.5f;
        const float2 f = p - floor(p);
        float2 sum = float2(0.0f, 0.0f);
        [unroll] for (int i = 0; i < 4; ++i)
        {
            const int2 o = int2(i & 1, i >> 1);
            const float2 part = lerp(1.0f - f, f, float2(o));
            sum += part.x * part.y * throughOf(turn, int2(floor(p)) + o).coarse.xy;
        }
        q.lets = saturate(sum.y / max(sum.x, 0.0001f));
    }
    return q;
}

// The interface of a pixel over the scene of the generated frame
struct Over
{
    float3 color;
    float same;   // how much alike the interface of the two real frames is,
    float differ; // and how much it differs
};

// By what each real frame shows and has behind the interface. later: the newer one's share where it isn't alike
Over overScene(Quad q, float3 fine, float3 shownA, float3 behindA, float3 shownB, float3 behindB, float3 scene, float later)
{
    // By what the shown picture changes from one frame to the other and what the scene behind does. If that hardly changes, the most that can be
    const float few = 0.0004f;
    const float3 changes = behindB - behindA;
    const float top = q.blurs ? 0.0f : saturate(min(through(shownA, behindA), through(shownB, behindB)));
    float k = (top * few + dot(shownB - shownA, changes)) / (few + dot(changes, changes));
    k = clamp((k * fine.z + fine.x) / (fine.z + fine.y), 0.0f, top);
    const float3 overA = shownA - k * behindA;
    const float3 overB = shownB - k * behindB;
    // As it is in the frame whose scene is more like this one there: what the share is off by then matters less
    const float3 farA = scene - behindA;
    const float3 farB = scene - behindB;
    const float a = dot(farA, farA) + 1e-5f;
    const float b = dot(farB, farB) + 1e-5f;
    Over r;
    r.differ = most(abs(overA - overB));
    r.same = alike(r.differ, changes);
    r.color = saturate(lerp(overA, overB, lerp(later, a / (a + b), r.same)) + k * scene);
    return r;
}

// Interface that a frame alone has, which comes or goes little by little. inA: whether it's the older one, share: how much of it there is
float3 overOne(Quad q, float3 shown, float3 behind, float2 detail, float3 scene, float share)
{
    const float few = 0.00002f;
    const float top = q.blurs ? 0.0f : saturate(through(shown, behind));
    const float k = clamp((top * few + detail.x) / (few + detail.y), 0.0f, top);
    return lerp(scene, saturate(shown - k * behind + k * scene), share);
}

// The same for a panel that lets through only a blurred scene, by its tiles' means: what isn't of them goes from one frame to the other
// little by little, and so does all of it where the scene doesn't tell how much shows through
Over overBlurred(Quad q, float3 shownA, float3 shownB)
{
    const float3 changes = q.blurredB - q.blurredA;
    const float top = saturate(min(through(shownA, q.blurredA), through(shownB, q.blurredB)));
    const float k = clamp((q.lets * 0.01f + dot(shownB - shownA, changes)) / (0.01f + dot(changes, changes)), 0.0f, top);
    const float3 overA = shownA - k * q.blurredA;
    const float3 overB = shownB - k * q.blurredB;
    Over r;
    r.differ = most(abs(overA - overB)); // the game's blur is of some other width
    r.same = BARE_LINEAR(0.2f, 0.1f, r.differ);
    r.color = saturate(lerp(overA, overB, r.differ < 0.25f ? q.later : step(0.499f, q.later)) + k * q.blurredScene);
    return r;
}

// Interface that stays where it is, in either frame or in both. Where what changes stays too (Quad's stays), it's as in the nearer real frame,
// since between the two of them there would be a copy of each. Without that, it's XeFG's to make
#ifdef MADE
static float behindHas = 1.0f; // of the pixel, the least of both frames
#endif
float3 stillOver(Quad q, float3 stillA, float3 hereA, bool hasA, float3 stillB, float3 hereB, bool hasB, float3 scene, float3 own)
{
#ifdef MADE
    if (behindHas < 0.2f) // as it's seen, whatever is behind it
        return lerp(own, lerp(stillA, stillB, q.later), BARE_LINEAR(0.08f, 0.03f, most(abs(stillA - stillB))));
    if (behindHas < 0.5f)
        return own;
#endif
    [branch] if (q.blurs) // where it's of the color of the scene behind it, a frame seems to have none
    {
        const Over still = overBlurred(q, stillA, stillB);
        return q.stays ? still.color : lerp(own, still.color, still.same);
    }
    const float nearer = step(0.499f, q.later);
    const Over still = overScene(q, q.fine, stillA, hereA, stillB, hereB, scene, nearer);
    const bool both = hasA && hasB;
    const float3 changes = both ? still.color :
        overOne(q, hasA ? stillA : stillB, hasA ? hereA : hereB, hasA ? q.detail.xy : q.detail.zw, scene, hasA ? 1.0f - nearer : nearer);
    return lerp(q.stays ? changes : own, still.color, (q.alone && !both) ? 0.0f : still.same);
}

// The unmoved frames have a large share under the interface and next to it, because it doesn't move: here only if the scene doesn't either
float unmovedOf(float3 hereA, float3 hereB, float3 sceneA, float3 sceneB, float w[5])
{
    return (1.0f - w[4]) * BARE_LINEAR(1.0f, 0.5f, (most(abs(hereA - hereB)) + 0.004f) / (most(abs(sceneA - sceneB)) + 0.004f));
}

// The scene of the generated frame at a pixel, by the pictures without interface: hereA and hereB, unmoved, what the motion vectors' warps
// find there, and the optical flow's. w: XeFG's weights
float3 sceneOf(float3 hereA, float3 hereB, float3 sceneA, float3 sceneB, float3 otherA, float3 otherB, float w[5])
{
    return lerp(BLEND(BLEND(sceneA, sceneB, w[0]), BLEND(otherA, otherB, w[2]), w[1]), BLEND(hereA, hereB, w[3]),
                unmovedOf(hereA, hereB, sceneA, sceneB, w));
}

#ifdef READS
static bool comes = false; // of the pixel, whether interface has come up in it since all of the tile was last looked at (DeltaHudBare.hlsl)
#endif
#ifdef DRAWN
// Of what the game draws in both pictures and stays in its place, instead of the scene: the other frame has the same there
#ifdef MARKS // where there's no interface both pictures are the same, and the shown ones have a sampler
#define PICTURE Texture2D<float4>
#define PICTURE_A warpA
#define PICTURE_B warpB
float3 bareSampled(Texture2D<float4> picture, float2 uv)
{
    return picture.SampleLevel(bilinear, uv, 0.0f).xyz;
}
#else
#define PICTURE RWByteAddressBuffer
#define PICTURE_A bareA
#define PICTURE_B bareB
#endif
#define TRIAL 0
static float2 drawnPlace = float2(0.0f, 0.0f);
#define DRAWN_RIM ((TRIAL & 8) != 0 ? 1.0f : 0.75f)
static uint marks = 0u; // whether the four pixels of a group have some or are next to it, as the rim of a line may be in the next square: a
                        // bit for each warp, and here

uint squareBit(int x, int y)
{
    return 2u << uint(((y >> 2) & 3) * 8 + ((x >> 2) & 3) * 2);
}

// Whether there's any in a square of 4 x 4 pixels around some places. In two reads, as they are close to each other: at their first and last
// corners, whose tiles have the other two but where four tiles meet
bool drawnAround(float2 first, float2 last)
{
    const int2 end = int2(limit.xy) - 1;
    const int2 a = clamp(int2(first - DRAWN_RIM), int2(0, 0), end);
    const int2 b = clamp(int2(last + DRAWN_RIM), int2(0, 0), end);
    const uint from = listsRead.Load(drawnAt(a >> 4) * 4u);
    const uint to = listsRead.Load(drawnAt(b >> 4) * 4u);
    const uint aside = squareBit(b.x, a.y);
    const uint below = squareBit(a.x, b.y);
    const bool sameX = (a.x >> 4) == (b.x >> 4);
    const bool sameY = (a.y >> 4) == (b.y >> 4);
    const uint one = squareBit(a.x, a.y) | ((sameX && sameY) ? (aside | below) : sameX ? aside : sameY ? below : 0u);
    const uint other = squareBit(b.x, b.y) | ((sameX && sameY) ? 0u : sameX ? below : sameY ? aside : 0u);
    return ((from & one) != 0u && isDrawn(from)) || ((to & other) != 0u && isDrawn(to));
}

// How much of what a warp found is the scene. scene: what the other warp found
float knownOf(uint warp, float2 at, float3 seen, PICTURE other, float3 scene)
{
    if (((marks >> warp) & 1u) == 0u)
        return 1.0f;
#if TRIAL & 1
    const float2 p = at * float2(limit.xy);
    if (!drawnAround(p, p))
        return 1.0f;
#endif
    const float moved = most(abs(seen - scene));
    if (moved < 0.01f)
        return 1.0f;
    return 0.5f + 0.5f * BARE_LINEAR(0.3f, 0.8f, most(abs(seen - bareSampled(other, at))) / moved);
}

// Whether there's more of it around a place, as of something wide, an icon
uint wideAt(float2 at)
{
    uint wide = 0u;
    [unroll] for (int i = 0; i < 4; ++i)
    {
        const int2 p = clamp(int2(at * float2(limit.xy) + float2(int2(i & 1, i >> 1)) * 12.0f - 6.0f), int2(0, 0), int2(limit.xy) - 1);
        const uint have = listsRead.Load(drawnAt(p >> 4) * 4u);
        wide += ((have & squareBit(p.x, p.y)) != 0u && isDrawn(have)) ? 1u : 0u;
    }
    return wide;
}

// What is next to a place in one of the pictures, for a line: without the farthest ones, as the line itself
float3 besideOf(PICTURE picture, float2 at)
{
    float3 lo = float3(1e9f, 1e9f, 1e9f);
    float3 hi = -lo;
    float3 sum = float3(0.0f, 0.0f, 0.0f);
    [unroll] for (int i = 0; i < 4; ++i)
    {
        const float3 color = bareSampled(picture, at + (float2(int2(i & 1, i >> 1)) * 6.0f - 3.0f) * size.zw);
        sum += color;
        lo = min(lo, color);
        hi = max(hi, color);
    }
    return 0.5f * (sum - lo - hi);
}
#endif

#ifdef MADE
// XeFG's weights by whether the scene is known where each warp reads, and how much of the pixel's isn't
float byKnown(inout float w[5], float4 has)
{
    if (all(has > float4(0.99f, 0.99f, 0.99f, 0.99f)))
        return 0.0f;
    const float4 k = saturate((has - 0.5f) * 2.0f);
    const float4 sure = max(k, 0.01f);
    const float2 a = float2(w[0], w[2]);
    const float2 whole = a * sure.xz + (1.0f - a) * sure.yw;
    w[0] = a.x * sure.x / whole.x;
    w[2] = a.y * sure.z / whole.y;
    w[1] = w[1] * whole.x / (w[1] * whole.x + (1.0f - w[1]) * whole.y);
    const float2 left = float2(w[0] * k.x + (1.0f - w[0]) * k.y, w[2] * k.z + (1.0f - w[2]) * k.w);
    return 1.0f - (w[1] * left.x + (1.0f - w[1]) * left.y);
}

// Interface that wasn't told, or was taken for the scene, leaves a hole: what is made is none of the colors that there are here in the real
// frames, nor in between, and XeFG's is. That is so as well where a scene with fine detail goes far, so not where the interface is known for sure
float hole(float3 color, float3 own, float3 stillA, float3 stillB)
{
    if (bareExact != 0u)
        return 0.0f;
    const float3 lo = min(stillA, stillB);
    const float3 hi = max(stillA, stillB);
    return BARE_LINEAR(1.0f, 2.0f, most(max(lo - color, color - hi)) / (max(most(max(lo - own, own - hi)), 0.0f) + 0.03f));
}

// Whether a pixel shows the scene in both real frames: what is seen there is in the other frame's image without interface, where the scene goes
// to and comes from, and it isn't the same in both, as interface is. Where that image doesn't know the scene, the other side tells it alone.
// Next to a panel, what is made of the scene is none of the colors of these frames either, but there's no hole: what comes from under the panel
// is only seen in one of them, and what XeFG makes there is a copy of the panel's rim. In a translucent one that wasn't told, which goes along
// with the scene on one side only, there is. This mod's own. moved: where the warps by the motion vectors read
float follows(float3 stillA, float3 stillB, float4 moved, float later)
{
    const float2 way = moved.zw - moved.xy;
    const float2 here = moved.xy + later * way;
    const float4 thereB = bareSampled4(bareB, here + way);
    const float4 thereA = bareSampled4(bareA, here - way);
    const float offA = thereB.w < 0.9f ? 0.0f : most(abs(stillA - thereB.xyz));
    const float offB = thereA.w < 0.9f ? 0.0f : most(abs(stillB - thereA.xyz));
    if (max(thereA.w, thereB.w) < 0.9f)
        return 0.0f;
    return BARE_LINEAR(0.1f, 0.05f, max(offA, offB)) * BARE_LINEAR(0.01f, 0.03f, most(abs(stillA - stillB)));
}
#endif

#ifndef SWAY
// A pixel. moved: where the warps by the motion vectors read, and flow: by the optical flow, in their pictures' coordinates. hereA and hereB:
// the pictures without interface, unmoved. What each of the warps found in the shown pictures, XeFG's weights, and the color that they make.
float3 hudBare(Quad q, float4 moved, float4 flow, float3 hereA, float3 hereB, float3 stillA, float3 stillB, float3 seenA, float3 seenB,
               float3 flowA, float3 flowB, float w[5], float3 own)
{
#ifdef MADE
    const float4 scenesA = bareSampled4(bareA, moved.xy);
    const float4 scenesB = bareSampled4(bareB, moved.zw);
    const float4 othersA = bareSampled4(bareA, flow.xy);
    const float4 othersB = bareSampled4(bareB, flow.zw);
    const float3 sceneA = scenesA.xyz;
    const float3 sceneB = scenesB.xyz;
    const float3 otherA = othersA.xyz;
    const float3 otherB = othersB.xyz;
    const float unknown = byKnown(w, float4(scenesA.w, scenesB.w, othersA.w, othersB.w));
#elif defined(MARKS)
    const float3 sceneA = seenA;
    const float3 sceneB = seenB;
    const float3 otherA = flowA;
    const float3 otherB = flowB;
#else
    const float3 sceneA = bareSampled(bareA, moved.xy);
    const float3 sceneB = bareSampled(bareB, moved.zw);
    const float3 otherA = bareSampled(bareA, flow.xy);
    const float3 otherB = bareSampled(bareB, flow.zw);
#endif
#ifdef READS
    if (comes) // it's XeFG's to make until then
        return own;
#endif
#if defined(MARKS) || defined(READS)
    const bool hasA = false;
    const bool hasB = false;
#else
    const bool hasA = apart(stillA, hereA);
    const bool hasB = apart(stillB, hereB);
#endif
#ifdef DRAWN
    // Where one of the warps found some, by the other ones
    const float4 known = float4(knownOf(0u, moved.xy, sceneA, PICTURE_B, sceneB), knownOf(1u, moved.zw, sceneB, PICTURE_A, sceneA),
                                knownOf(2u, flow.xy, otherA, PICTURE_B, otherB), knownOf(3u, flow.zw, otherB, PICTURE_A, otherA));
    const bool some = any(known < 0.99f);
#if TRIAL & 1
    const bool here = (marks & 16u) != 0u && drawnAround(drawnPlace, drawnPlace);
#else
    const bool here = (marks & 16u) != 0u;
#endif
    // XeFG's weights without them. The other ones may be of something else that is in the way, which XeFG knows: then it's left as it is
    const float4 share = float4(w[1] * w[0], w[1] * (1.0f - w[0]), (1.0f - w[1]) * w[2], (1.0f - w[1]) * (1.0f - w[2]));
    const float4 used = share * saturate((known - 0.5f) * 2.0f);
    const float left = dot(used, float4(1.0f, 1.0f, 1.0f, 1.0f));
    if (!(some || here || hasA || hasB || apart(seenA, sceneA) || apart(seenB, sceneB) || apart(flowA, otherA) || apart(flowB, otherB)))
        return own;
    float3 scene;
    [branch] if (some || here)
    {
        float unknown = BARE_LINEAR(0.1f, 0.05f, left);
        float3 fill = own; // what is next to it where XeFG's warp of the most weight found it
        bool wide = false;
        [branch] if (some)
        {
            const bool first = max(share.x, share.z) > max(share.y, share.w);
            const float2 at = first ? (share.x > share.z ? moved.xy : flow.xy) : (share.y > share.w ? moved.zw : flow.zw);
            // Next to something wide there's only more of it: then it's as XeFG makes it
            wide = (TRIAL & 2) != 0 ? false : wideAt(at) >= ((TRIAL & 16) != 0 ? 3u : (TRIAL & 64) != 0 ? 4u : 2u);
            [branch] if (!wide)
            {
                [branch] if (first)
                    fill = besideOf(PICTURE_A, at);
                else
                    fill = besideOf(PICTURE_B, at);
            }
        }
        scene = (used.x * sceneA + used.y * sceneB + used.z * otherA + used.w * otherB) / max(left, 0.001f);
        // The other warps found something else, farther from what is next to it than what is taken out
        if (some)
            unknown = max(unknown, BARE_LINEAR(1.5f, 2.0f, most(abs(scene - fill)) / (most(abs(own - fill)) + 0.02f)));
        scene = lerp(scene, fill, unknown);
#if TRIAL & 384
        // What is the very same in both is there, whatever the warps found
        if (!here)
            scene = lerp(scene, BLEND(hereA, hereB, w[3]), ((TRIAL & 256) != 0 ? 1.0f : 1.0f - w[4]) * BARE_LINEAR(0.02f, 0.005f, most(abs(hereA - hereB))));
#endif
        if (!here && (TRIAL & 388) == 0 && ((TRIAL & 32) == 0 || wide))
            scene = lerp(scene, BLEND(hereA, hereB, w[3]), unmovedOf(hereA, hereB, sceneA, sceneB, w));
    }
    else
        scene = sceneOf(hereA, hereB, sceneA, sceneB, otherA, otherB, w);
#else
    if (!(hasA || hasB || apart(seenA, sceneA) || apart(seenB, sceneB) || apart(flowA, otherA) || apart(flowB, otherB)))
        return own;
    const float3 scene = sceneOf(hereA, hereB, sceneA, sceneB, otherA, otherB, w);
#endif
    [branch] if (!(hasA || hasB))
    {
        // Names and marks over what is in the scene, or an effect that isn't in the pictures without interface, are XeFG's to make
#ifdef MARKS
        const float along = 0.0f;
#else
        const float along = lerp(strays(seenA, sceneA, seenB, sceneB, moved), strays(flowA, otherA, flowB, otherB, flow), w[1]);
#endif
#ifdef DRAWN
        // And here, as it's seen in both frames
        const float3 made = lerp(scene, own, some ? 0.0f : along);
        if (!here)
            return made;
        const float3 still = lerp(stillA, stillB, q.later);
        return lerp(made, still, BARE_LINEAR(0.6f, 0.3f, most(abs(stillA - stillB)) / (most(abs(still - made)) + 0.01f)));
#elif defined(MADE)
        float gap = hole(scene, own, stillA, stillB);
        [branch] if (gap > 0.0f)
            gap *= 1.0f - follows(stillA, stillB, moved, q.later);
        return lerp(scene, own, max(along, max(BARE_LINEAR(0.8f, 1.0f, unknown), gap)));
#else
        return lerp(scene, own, along);
#endif
    }
    // It may show in one of them alone: over a scene of its color it can't be told, as a dark panel over what is black
    const float3 over = stillOver(q, stillA, hereA, hasA, stillB, hereB, hasB, scene, own);
#ifdef MADE
    return lerp(over, own, hole(over, own, stillA, stillB));
#else
    return over;
#endif
}
#else
// Whether interface is in the same place in the other frame too, over the scene that this one has there. Not if the other frame's came from
// where the one that goes would have, way, as another part of the same mark, of the same color
bool stuck(float3 went, float3 behind, Texture2D<float4> shown, RWByteAddressBuffer bare, Texture2D<float4> whence, RWByteAddressBuffer whenceBare,
           float2 uv, float2 way)
{
    const float3 there = shown.SampleLevel(bilinear, uv, 0.0f).xyz;
    const float3 scene = bareSampled(bare, uv);
    // The scene that is seen there may be of its color, and out of the screen there is none
    const float3 came = whence.SampleLevel(bilinear, way, 0.0f).xyz;
    const float3 under = bareSampled(whenceBare, way);
    return apart(there, scene) && most(abs(went - there)) < 0.1f + min(most(abs(behind - scene)), 0.2f) &&
        (most(abs(there - came)) > 0.1f || any(way != saturate(way)) || !apart(came, under));
}

// How far a color is from the ones that the interface has around a place, 1 without any there. By its edges too, that aren't found to the pixel.
// The place itself is this mod's: a line of one pixel is in none of the four beside it, and was taken for what stays
float unlike(float3 color, Texture2D<float4> shown, RWByteAddressBuffer bare, float2 uv, float2 pixel)
{
    float3 lo = float3(1.0f, 1.0f, 1.0f);
    float3 hi = float3(0.0f, 0.0f, 0.0f);
    bool has = false;
    [unroll] for (int i = 0; i < 5; ++i)
    {
        const float2 beside = i < 4 ? uv + (float2(i & 1, i >> 1) * 1.5f - 0.75f) * pixel : uv;
        const float3 there = shown.SampleLevel(bilinear, beside, 0.0f).xyz;
        const bool so = apart(there, bareSampled(bare, beside)); // the scene next to it says nothing of its colors
        has = has || so;
        if (so)
        {
            lo = min(lo, there);
            hi = max(hi, there);
        }
    }
    return has ? max(most(max(lo - color, color - hi)), 0.0f) : 1.0f;
}

// As strays, by two places. both: whether the second one counts
float straysBeside(float3 seenA, float3 sceneA, float3 seenB, float3 sceneB, float4 uv, float4 unmoved, bool both)
{
    bool so = straysFrom(seenA, sceneA, warpB, bareB, uv.xy);
    [branch] if (so && both)
        so = straysFrom(seenA, sceneA, warpB, bareB, unmoved.xy);
    [branch] if (!so)
    {
        so = straysFrom(seenB, sceneB, warpA, bareA, uv.zw);
        [branch] if (so && both)
            so = straysFrom(seenB, sceneB, warpA, bareA, unmoved.zw);
    }
    return so ? 1.0f : 0.0f;
}

// Where the interface that is at a pixel goes, from the older frame to the newer one. later: how much of the way it still has to go
float2 swayOf(float2 at, float later)
{
    float2 d = swayAt(sways, at);
    [unroll] for (int i = 0; i < 2; ++i)
    {
        if (d.x != Nowhere)
            d = swayBetween(sways, at + later * d);
    }
    return goes(d) ? d : float2(0.0f, 0.0f);
}

// As hudBare, where the interface goes from one place to another. at: the pixel's middle
float3 hudSway(Quad q, float2 at, float4 moved, float4 flow, float3 hereA, float3 hereB, float3 stillA, float3 stillB, float3 seenA, float3 seenB,
               float3 flowA, float3 flowB, float w[5], float3 own)
{
    const float t = q.later;
    const float2 d = swayOf(at, 1.0f - t);
    const bool swayed = dot(d, d) > 0.0f;
    const bool far = dot(d, d) > 1024.0f; // so that it isn't alike in its old place, nor what turns next to a rim
    const float4 from = float4(at - t * d, at + (1.0f - t) * d) * inverse; // where it is in each frame
    const float4 way = from + float4(-d, d) * inverse;
    const float3 wentA = warpA.SampleLevel(bilinear, from.xy, 0.0f).xyz;
    const float3 wentB = warpB.SampleLevel(bilinear, from.zw, 0.0f).xyz;
    const float3 behindA = bareSampled(bareA, from.xy);
    const float3 behindB = bareSampled(bareB, from.zw);
    const float3 sceneA = bareSampled(bareA, moved.xy);
    const float3 sceneB = bareSampled(bareB, moved.zw);
    const float3 otherA = bareSampled(bareA, flow.xy);
    const float3 otherB = bareSampled(bareB, flow.zw);
    const bool hasA = apart(stillA, hereA);
    const bool hasB = apart(stillB, hereB);
    const bool goneA = swayed && apart(wentA, behindA);
    const bool goneB = swayed && apart(wentB, behindB);
    if (!(hasA || hasB || goneA || goneB || apart(seenA, sceneA) || apart(seenB, sceneB) || apart(flowA, otherA) || apart(flowB, otherB)))
        return own;
    const float3 scene = sceneOf(hereA, hereB, sceneA, sceneB, otherA, otherB, w);
    // What is seen to go may be the blurred scene behind a panel that stays
    const bool panel = q.blurs && (hasA || hasB);
    Over still;
    still.color = scene;
    still.same = still.differ = 0.0f;
    [branch] if (panel)
        still = overBlurred(q, stillA, stillB);
    // What stays, as a crosshair, while something goes past it: neither did it come from where that would have, nor is it where that would go
    [branch] if (swayed && hasA && hasB && !panel && most(abs(stillA - stillB)) < most(abs(hereA - hereB)) + 0.03f)
    {
        const float4 ways = float4(at - d, at + d) * inverse;
        if (max(unlike(stillB, warpA, bareA, ways.xy, inverse.xy), unlike(stillA, warpB, bareB, ways.zw, inverse.zw)) > 0.25f)
            return overScene(q, q.fine, stillA, hereA, stillB, hereB, scene, t).color;
    }
    // How far from where the scene goes, in pixels: all the way between the real frames, the same for each generated one, in the middle of what
    // it is off in the farther of them
    const float4 away = (from - moved) / inverse;
    const float off = 0.667f * length(away.zw - away.xy);
    float3 color = scene;
    float found = 0.0f;
    [branch] if (goneA && goneB)
    {
        const Over gone = overScene(q, float3(0.0f, 0.0f, 1.0f), wentA, behindA, wentB, behindB, scene, step(0.499f, t));
        if (!panel && (hasA || hasB))
            still = overScene(q, q.fine, stillA, hereA, stillB, hereB, scene, t);
        // Not alike, as in a map that turns or a number that changes: as in the nearer frame, since both would be a copy of each. But if it is
        // where it stays, it's of something else, next to it. What differs little is still the same one, however little the scene behind it
        // changed
        found = max(gone.same, BARE_LINEAR(0.25f, 0.1f, gone.differ));
        color = lerp(gone.color, still.color, still.same * (1.0f - found));
        // One of them may be what stays there, over the one that goes
        const bool other = far && found < 0.5f;
        // XeFG makes what goes right with the scene better, but for what is alike to the last: its edges by one frame alone are rough
        found = lerp(gone.same, found, BARE_LINEAR(0.5f, 1.5f, off));
        [branch] if (other)
        {
            const bool stuckA = stuck(wentA, behindA, warpB, bareB, warpA, bareA, from.xy, way.xy);
            const bool stuckB = stuck(wentB, behindB, warpA, bareA, warpB, bareB, from.zw, way.zw);
            if (stuckA != stuckB)
                color = overOne(q, stuckA ? wentB : wentA, stuckA ? behindB : behindA, float2(0.0f, 0.0f), scene, 1.0f);
            else if (stuckA)
                color = scene;
            if (stuckA || stuckB)
                found = 1.0f;
        }
    }
    else if ((goneA || goneB) && (hasA || hasB))
    {
        // Its edge, or what is there in one frame alone. Not where neither of them has any: what goes past there, both have.
        // Not what stays in the place that it would come from
        [branch] if (far && (goneA ? stuck(wentA, behindA, warpB, bareB, warpA, bareA, from.xy, way.xy)
                                   : stuck(wentB, behindB, warpA, bareA, warpB, bareB, from.zw, way.zw)))
            found = 1.0f;
        else
            color = overOne(q, goneA ? wentA : wentB, goneA ? behindA : behindB, float2(0.0f, 0.0f), scene, goneA ? 1.0f - t : t);
    }
    else if (swayed || !(hasA || hasB))
    {
        // As in hudBare, but the interface that a warp finds in a frame is in the other one as far as this one goes. Nor what stays next to it,
        // that a warp brings here
        const float4 other = float4(moved.xy + d * inverse.zw, moved.zw - d * inverse.xy);
        const float4 others = float4(flow.xy + d * inverse.zw, flow.zw - d * inverse.xy);
        return lerp(scene, own, lerp(straysBeside(seenA, sceneA, seenB, sceneB, other, moved, swayed),
                                     straysBeside(flowA, otherA, flowB, otherB, others, flow, swayed), w[1]));
    }
    else
        return stillOver(q, stillA, hereA, hasA, stillB, hereB, hasB, scene, own);
    // What goes with the scene, as names and marks over it or an effect that isn't in the pictures without interface, is XeFG's to make
    color = lerp(color, own, (1.0f - found) * BARE_LINEAR(4.0f, 2.0f, off));
    return panel ? lerp(color, still.color, still.same) : color;
}
#endif // SWAY

#endif // DELTA_HUD_BARE_HLSLI
