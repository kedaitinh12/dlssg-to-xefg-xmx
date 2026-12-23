// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from Valarck82/Delta-FG (kernels/DeltaHudless.glsl, Build 75, GPL-3.0).
// The game's interface over the generated frame, where the game gives an image without it and "UI interpolation" is off: mode 4 of XeFG's
// composition, the same math in the same order (DeltaCompose.hlsl). The interface is what the newer real frame has and its image without it
// doesn't.
Texture2D<float4> hudlessImage : register(t8);
Texture2D<float4> shownImage : register(t10);

float3 withInterface(float3 scene, uint2 pixel)
{
    const float3 bare = hudlessImage.Load(int3(int2(source.xy + pixel), 0)).xyz;
    const float3 full = shownImage.Load(int3(int2(shown.xy + pixel), 0)).xyz;
    const float3 apart = bare - full;
    const float away = clamp(sqrt(dot(apart, apart)) * 20.0f, 0.0f, 1.0f);
    return (1.0f - ((away * away) * (3.0f - (away * 2.0f)))) * (scene - bare) + full;
}
