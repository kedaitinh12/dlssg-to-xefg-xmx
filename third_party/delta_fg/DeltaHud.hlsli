// SPDX-License-Identifier: GPL-3.0-or-later
// Port of Valarck82/Delta-FG Build 80 (kernels/DeltaHud.glsl, GPL-3.0) to HLSL cs_6_4.
// Uses TIME_RATIO = flowStep.w / (1 - flowStep.w) per DX12 spec §2.3 and buffer-backed masks/layers per §2.6.
#ifndef DELTA_HUD_HLSLI
#define DELTA_HUD_HLSLI

#define HUD_LINEAR(fromVal, toVal, x) saturate(((x) - (fromVal)) * (1.0f / ((toVal) - (fromVal))))
float hudMost(float3 v) { return max(max(v.x, v.y), v.z); }
float hudLeast(float3 v) { return min(min(v.x, v.y), v.z); }

int2 hudMaskDims() { return int2(limit.xy / 2u); }
int2 hudWideDims() { return int2((limit.xy + 3u) / 4u); }
int2 hudLayerDims() { return int2(limit.xy); }

float hudAt(float2 here, float2 offset)
{
    return dot(offset, offset) > 4.0f
        ? smoothstep(0.1f, 0.5f, sampleUnorm2Bilinear(hudMask, (here + offset) * INVERSE_SIZE, hudMaskDims()).x)
        : 0.0f;
}

float movesSo(float2 here, float2 offset, float times)
{
    const float2 at = (here + offset) * INVERSE_SIZE;
    if (any(at < float2(0.0f, 0.0f)) || any(at > float2(1.0f, 1.0f)))
        return 0.0f;
    const int2 cell = clamp(int2(at * cells.xy), int2(0, 0), CELLS - 1);
    const float2 own = motion.Load(int3(MOTION_ORIGIN + cell, 0)).xy * MOTION_SCALE * MOVE * times;
    return 1.0f - smoothstep(0.2f, 0.4f, distance(own, offset) / max(length(offset), 1.0f));
}

float3 cleaner(float2 here, float2 older, float2 newer)
{
    const float a = hudAt(here, older);
    const float b = hudAt(here, newer);
    float3 r = float3(b * (1.0f - a), a * (1.0f - b), a * b);
    [branch] if (max(r.x, r.y) > 0.0f)
    {
        // Nearly always a single one of the two counts, so this is one look for whichever it is
        const bool first = r.x > 0.0f;
        const float so = movesSo(here, first ? older : newer, first ? TIME_RATIO : -1.0f);
        [branch] if (first && r.y > 0.0f)
            r.y *= movesSo(here, newer, -1.0f);
        else
            r.y *= so;
        r.x *= so;
    }
    return r;
}

// The same with movesSo of both already known
float3 cleaner(float2 here, float2 older, float2 newer, float2 so)
{
    const float a = hudAt(here, older);
    const float b = hudAt(here, newer);
    return float3(b * (1.0f - a) * so.x, a * (1.0f - b) * so.y, a * b);
}

#define CLEANED(w, c) lerp(lerp((w), 1.0f, (c).x), 0.0f, (c).y)

float4 hudStays(float2 here, float2 older, float2 newer, float3 seenA, float3 seenB)
{
    const float3 otherA = warpB.SampleLevel(bilinear, (here + older) * inverse.zw, 0.0f).xyz;
    const float3 otherB = warpA.SampleLevel(bilinear, (here + newer) * inverse.xy, 0.0f).xyz;
    const float2 stays = float2(
        HUD_LINEAR(0.05f, 0.02f, hudMost(abs(otherB - seenB))),
        HUD_LINEAR(0.05f, 0.02f, hudMost(abs(otherA - seenA))));
    return float4(stays, stays.x * stays.y, 1.0f);
}

// How much of the cleaned color to take instead of XeFG's own: not something that neither frame has here, unless its own is that too.
// slack: how far from what they have none of it is taken, and all
float hudStray(float3 cleaned, float3 own, float3 a, float3 b, float2 slack)
{
    const float3 lo = min(a, b);
    const float3 hi = max(a, b);
    return HUD_LINEAR(slack.x, slack.y,
        hudMost(max(lo - cleaned, cleaned - hi)) - max(hudMost(max(lo - own, own - hi)), 0.0f));
}

float hudStray(float3 cleaned, float3 own, float3 a, float3 b)
{
    return hudStray(cleaned, own, a, b, float2(0.15f, 0.0495f));
}

float3 hudChecked(float3 clean, float2 here, float2 older, float2 newer, float w)
{
    [branch] if (max(max(clean.x, clean.y), clean.z) <= 0.0f)
        return clean;
    const float3 seenA = warpA.SampleLevel(bilinear, (here + older) * inverse.xy, 0.0f).xyz;
    const float3 seenB = warpB.SampleLevel(bilinear, (here + newer) * inverse.zw, 0.0f).xyz;
    clean *= hudStays(here, older, newer, seenA, seenB).xyz;
    return clean * hudStray(
        lerp(seenB, seenA, CLEANED(w, clean)),
        lerp(seenB, seenA, w),
        warpA.SampleLevel(bilinear, here * inverse.xy, 0.0f).xyz,
        warpB.SampleLevel(bilinear, here * inverse.zw, 0.0f).xyz);
}

float hudHere(float2 here)
{
    return smoothstep(0.05f, 0.4f, sampleUnorm2Bilinear(hudMask, here * INVERSE_SIZE, hudMaskDims()).x);
}

float hudUnchanged(float3 a, float3 b)
{
    return 1.0f - smoothstep(0.03f, 0.16f, hudMost(abs(a - b)));
}

struct Behind
{
    float3 a;
    float3 b;
    float3 overA;
    float3 underA;
    float3 overB;
    float3 underB;
    float changes;
};

Behind hudBehind(float2 here, float2 full)
{
    Behind r;
    r.a = warpB.SampleLevel(bilinear, (here - full) * inverse.zw, 0.0f).xyz;
    r.b = warpA.SampleLevel(bilinear, (here + full) * inverse.xy, 0.0f).xyz;
    r.overA = 1.0f / (r.a + 0.02f);
    r.underA = 1.0f / (1.02f - r.a);
    r.overB = 1.0f / (r.b + 0.02f);
    r.underB = 1.0f / (1.02f - r.b);
    r.changes = 1.0f / (hudMost(abs(r.a - r.b)) + 0.012f);
    return r;
}

float hudShown(Behind behind, float3 a, float3 b, float3 now)
{
    const float through = min(
        min(hudMost(abs(a - b)) * behind.changes + 0.012f * behind.changes, 1.0f),
        min(
            hudLeast(min((a + 0.02f) * behind.overA, (1.02f - a) * behind.underA)),
            hudLeast(min((b + 0.02f) * behind.overB, (1.02f - b) * behind.underB))));
    const float wrong = through * max(hudMost(max(min(behind.a, behind.b) - now, now - max(behind.a, behind.b))), 0.0f);
    const float plain = HUD_LINEAR(0.12f, 0.048f, min(hudMost(abs(behind.a - a)), hudMost(abs(behind.b - b))));
    return HUD_LINEAR(0.07f, 0.015f, max(wrong, 3.0f * plain * max(hudMost(max(min(a, b) - now, now - max(a, b))), 0.0f)));
}

#ifdef LAYER
// By the layer (DeltaHudLayer.hlsl) of each real frame: a pixel is a times the scene behind it, plus rgb. Of those not to be used a is
// under 0. 1 is that there's surely no interface, and just under it, that it isn't known
static const float HudLayerKnown = 0.97f;
static const float HudLayerNone  = 0.9985f;

struct Layered
{
    float4 here[2]; // the layers of the older frame and the newer one: at the pixel,
    float4 from[2]; // and where its warps come from
};

// Near the interface
float hudRegion(float2 p)
{
    return sampleUnorm2Bilinear(hudWide, p * INVERSE_SIZE, hudWideDims()).x;
}

// Whether there's no interface in a pixel, by its a and by what is around it
float hudFree(float a, float region)
{
    return a < HudLayerKnown ? 0.0f : (a > HudLayerNone ? HUD_LINEAR(0.5f, 0.4f, region) : HUD_LINEAR(0.55f, 0.45f, region));
}

// How alike the interface of a pixel is by each frame: its layers a and b, and what is seen in them
float hudAlike(float4 a, float4 b, float3 sA, float3 sB)
{
    const float k = min(a.w, b.w);
    const float4 change = abs(a - b);
    const float3 ownA = sA - (k / a.w) * (sA - a.xyz);
    const float3 ownB = sB - (k / b.w) * (sB - b.xyz);
    return HUD_LINEAR(0.2f, 0.1f, hudMost(abs(ownA - ownB))) * HUD_LINEAR(0.3f, 0.15f, max(hudMost(change.xyz), change.w));
}

// The pixel with the interface apart from the scene, instead of color, which is made with the mask alone: also only where all this says
// that it's right. so: whether each warp's scene moves as the vectors say; region: hudRegion here and where they come from; flowed and w1:
// the optical flow's color, and the vectors' share against it; shade: how much brighter mA's scene is than mB's under a light that goes
// with the camera; moves: whether the interface itself does. DeltaCompositionQuads.hlsl only does it where it changes something
float3 hudApart(Layered l, float3 shade, bool moves, float2 so, float region, float regionA, float regionB,
                float3 mA, float3 mB, float3 sA, float3 sB, float w0, float3 flowed, float w1, float3 color)
{
    // The interface here: what is known of it by each frame has to be alike, and opaque it's as well with the mask
    const float t = flowStep.w;
    const float k = min(l.here[0].w, l.here[1].w);
    if (k < 0.02f)
        return color;
    const float4 change = abs(l.here[0] - l.here[1]);
    const float3 ownA = sA - (k / l.here[0].w) * (sA - l.here[0].xyz);
    const float3 ownB = sB - (k / l.here[1].w) * (sB - l.here[1].xyz);
    const float3 over = lerp(ownA, ownB, t);
    const bool bare = k > HudLayerKnown;
    float trust = HUD_LINEAR(0.2f, 0.1f, hudMost(abs(ownA - ownB))) * HUD_LINEAR(0.3f, 0.15f, max(hudMost(change.xyz), change.w));
    // The scene, by each frame: how much of it is left there. A large piece of interface goes with the scene in the middle, as if there were
    // none
    const float aA = l.from[0].w;
    const float aB = l.from[1].w;
    const float3 a = saturate((mA - l.from[0].xyz) / max(aA, 0.35f));
    const float3 b = saturate((mB - l.from[1].xyz) / max(aB, 0.35f));
    // What is clean of it is used as XeFG would without interface. Where only one is, that one, if its scene does move as the vectors say
    float cleanA = HUD_LINEAR(0.35f, 0.6f, aA) * (aA > HudLayerKnown ? HUD_LINEAR(0.82f, 0.72f, regionA) : 1.0f);
    float cleanB = HUD_LINEAR(0.35f, 0.6f, aB) * (aB > HudLayerKnown ? HUD_LINEAR(0.82f, 0.72f, regionB) : 1.0f);
    // Where they don't agree, and it isn't known whether there's interface in one of them, the other one
    const float unlike = HUD_LINEAR(0.04f, 0.12f, hudMost(abs(a - b)));
    const float unsureA = (aA > HudLayerKnown && aA < HudLayerNone) ? 1.0f : 0.0f;
    const float unsureB = (aB > HudLayerKnown && aB < HudLayerNone) ? 1.0f : 0.0f;
    const float lessA = unlike * unsureA * (1.0f - unsureB) * cleanB;
    const float lessB = unlike * unsureB * (1.0f - unsureA) * cleanA;
    cleanA *= 1.0f - lessA;
    cleanB *= 1.0f - lessB;
    // If both are, and still don't agree, that's mostly the vectors' fault, and XeFG's own color has it as well
    const float both = min(cleanA, cleanB);
    const float agree = max(HUD_LINEAR(0.3f, 0.15f, k * hudMost(abs(a - b))), 0.25f);
    const float onlyA = cleanA * (1.0f - cleanB);
    const float onlyB = cleanB * (1.0f - cleanA);
    trust *= max(both * agree, max(onlyA * so.x * hudFree(aA, regionA), onlyB * so.y * hudFree(aB, regionB)));
    const float w = saturate(lerp(lerp(w0, 1.0f, onlyA), 0.0f, onlyB));
    float3 by = (lerp(b, a, w) + (w0 - w) * shade) * k + over;
    // Without interface here, XeFG's own share of the optical flow, unless the two of them say the same; and nothing if there's no copy
    if (bare)
    {
        by = lerp(by, flowed, (1.0f - w1) * (1.0f - both * agree));
        trust *= HUD_LINEAR(0.03f, 0.08f, hudMost(abs(mA - mB)));
    }
    // Something that neither frame has here, nor the color by the mask. An interface that moves is taken for the scene in parts: nearly
    // nothing. But where one of them surely has a small mark and the other only the scene, it's a copy: what goes by between the two may be
    // in neither
    const bool copy = bare && !moves && max(aA, aB) > HudLayerNone && min(aA, aB) >= 0.0f && min(aA, aB) < 0.35f && max(regionA, regionB) < 0.9f;
    [branch] if (!copy)
        trust *= lerp(1.0f, hudStray(by, color, sA, sB, moves ? float2(0.04f, 0.0132f) : bare ? float2(0.15f, 0.0495f) : float2(0.1f, 0.03f)),
            (bare || moves) ? 1.0f : max(HUD_LINEAR(0.06f, 0.03f, hudMost(abs(sA - sB))), HUD_LINEAR(0.85f, 0.95f, region)));
    // Nor for a difference that isn't seen, nor without interface
    const float some = max(max(1.0f - k, hudMost(over)), max(aA > 0.0f ? 1.0f - aA : 1.0f, aB > 0.0f ? 1.0f - aB : 1.0f));
    return lerp(color, by, trust * HUD_LINEAR(0.025f, 0.05f, hudMost(abs(by - color))) * HUD_LINEAR(0.02f, 0.06f, some));
}
#endif // LAYER

#endif // DELTA_HUD_HLSLI
