// SPDX-License-Identifier: GPL-3.0-or-later
// Before super resolution (front/UpscalerClean.cpp): a number in the game's picture that is none (NaN, infinity) makes a black square of what an
// upscaler makes, which its history keeps for some pictures. Such a pixel gets what is around it, and a motion vector like that is 0. Everything
// else goes through as it is. That there are such pixels, and that the middle of the ones around is better than black, is what Tequila found
// (crates/larp-gpu/src/dlss/sanitize.rs), and that infinite is something bright, over wide places too, Bloody (hustler-pc's shaders/finite.hlsli), both
// GPL-3.0-or-later.
Texture2D<float4> Theirs : register(t0);
RWTexture2D<float4> Clean : register(u0);
RWByteAddressBuffer Count : register(u1); // of all pictures so far: the pixels of the picture, those of the motion
cbuffer Constants : register(b0)
{
    uint2 size;
    uint fill; // from what is around it. Else 0
    uint unused;
};

bool4 Broken(float4 v) { return (asuint(v) & 0x7F800000u) == 0x7F800000u; }

// bright: it was more than the format holds, as the sun on a windscreen is. The brightest around it stands for that, else a sun has a hole
float3 Around(int2 at, bool bright)
{
    [loop] for (int reach = 1; reach <= 128; reach += max(1, reach / 4)) // 21 rings at most, and no rim is stepped over
    {
        float3 sum = 0.0, top = 0.0;
        float light = -1.0, n = 0.0;
        [loop] for (int i = 0; i < 9; ++i)
        {
            const int2 beside = at + reach * (int2(i % 3, i / 3) - 1);
            if (any(beside < 0) || any(beside >= int2(size)))
                continue;
            const float3 v = Theirs.Load(int3(beside, 0)).rgb;
            if (any(Broken(v.rgbb)))
                continue;
            // The brightest of them stays out, else a lone spark gets larger
            const float l = dot(v, 1.0);
            sum += l > light ? (light < 0.0 ? float3(0.0, 0.0, 0.0) : top) : v;
            if (l > light)
            {
                light = l;
                top = v;
            }
            n += 1.0;
        }
        if (n > 0.0)
            return bright || n < 2.0 ? top : sum / (n - 1.0);
    }
    return 0.0;
}

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= size))
        return;
    float4 v = Theirs.Load(int3(id, 0));
    const bool4 broken = Broken(v);
    [branch] if (any(broken))
    {
        uint before;
        Count.InterlockedAdd(fill != 0 ? 0 : 4, 1, before);
        if (fill == 0)
            v = 0.0; // half of a vector is none
        else
        {
            if (any(broken.rgb))
                v.rgb = Around(id, any(asuint(v.rgb) == 0x7F800000u));
            if (broken.a)
                v.a = 1.0;
        }
    }
    Clean[id] = v;
}
