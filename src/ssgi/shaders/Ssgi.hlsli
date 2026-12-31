// SPDX-License-Identifier: GPL-3.0-or-later
//
// Light that bounces between the surfaces on the screen, and the shade between them (../Ssgi.h). What the passes share.
//
// Lengths are in units of the camera's near plane, and what they are compared with grows with the distance. So nothing has to be known of the game's
// own units, nor its planes: they only change how far away the far things are.
// The camera looks along z. x is to the right and y down, as in the picture.

cbuffer Constants : register(b0)
{
    uint2 size;
    float2 tangent;     // of half the field of view, across and down
    float2 motionScale; // from the game's motion vectors to pixels
    float2 depthTo;     // 1 / z = depth * x + y
    uint flags;
    uint frame;
    float radius;       // how far is looked for light, in heights of the picture
    float thickness;    // of what is seen, as a share of its distance
    float light, shade; // how much of either goes into the picture
    uint slices, steps; // directions of a pixel, and looks to either side of one. SsgiMirror: looks
    uint reach;         // SsgiSmooth: how far apart its nine looks are. SsgiShrink: how many times smaller, as a power of two
    float most;         // SsgiKeep: this many frames are kept
    uint show;          // SsgiCompose: 0 the picture, 1 the shade, 2 the light, 3 what is mirrored, 4 which way everything faces
    float mirrors;      // SsgiCompose: how much of what level ground mirrors
    float2 motionTo;    // from a pixel to its motion vector, which may be there for more pixels
    float2 resized;     // the size of the picture before, in this one's
    float blur;         // SsgiMirror: 0 a mirror, 1 a tenth of the way to what is mirrored to either side
    float relief;       // SsgiRelief: how much of it is guessed from the picture where the game's own isn't there
    float fadeFrom;     // SsgiCompose: how far away there begins to be less of it, 0: nowhere
    float ceiling;      // SsgiCompose: how many times its own color a surface gets at most, 0: whatever comes
    float bright;       // SsgiCompose: 1: no shade on what is bright
};
static const uint kReversed = 1, kLinear = 2, kRestart = 4, kHalf = 8, kBounce = 16, kMirrors = 32, kRelief = 64, kOwn = 128, kRough = 256;
// kHalf: one pixel of every four looks for light, another one in each frame. kBounce: there is light and shade between surfaces, kMirrors: and mirrors
// kRelief: there is SsgiRelief's picture of which way the surfaces face with their relief. kOwn: the game's own normals are there, kRough: and how rough
// its surfaces are

SamplerState Nearest : register(s0);
SamplerState Smooth : register(s1);

static const float kSky = 1e9; // z where there is nothing
static const float kPi = 3.14159265;

// With kHalf: how many look, and which one of the four it is
uint2 HalfSize() { return (size + 1) >> 1; }
uint2 Looks(uint2 of) { return min(of * 2 + uint2(((frame >> 1) ^ frame) & 1, frame & 1), size - 1); }

float Luma(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }

// What a pixel's middle is, z away
float3 Place(float2 pixel, float z)
{
    return float3((pixel / float2(size) * 2.0 - 1.0) * tangent * z, z);
}

float3 Pack(float3 n) { return n * 0.5 + 0.5; }
float3 Unpack(float3 n) { return normalize(n * 2.0 - 1.0); }
