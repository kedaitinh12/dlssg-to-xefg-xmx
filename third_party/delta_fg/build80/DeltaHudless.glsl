// The game's interface over the generated frame where the game gives an image without it and "UI interpolation" is off: 6108B's mode 4, the
// same math in the same order. The interface is what the newer real frame has and its image without it doesn't
layout(set = 0, binding = 8) uniform texture2D hudlessImage;
layout(set = 0, binding = 10) uniform texture2D shownImage;
vec3 withInterface(vec3 scene, uvec2 pixel)
{
    const vec3 bare = texelFetch(hudlessImage, ivec2(pc.source.xy + pixel), 0).xyz, shown = texelFetch(shownImage, ivec2(pc.shown.xy + pixel), 0).xyz;
    const vec3 apart = bare - shown;
    const float far = clamp(sqrt(((apart.x * apart.x) + (apart.y * apart.y)) + (apart.z * apart.z)) * 20.0, 0.0, 1.0);
    return ((1.0 - ((far * far) * (3.0 - (far * 2.0)))) * (scene - bare)) + shown;
}
