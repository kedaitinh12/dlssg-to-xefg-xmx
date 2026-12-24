// The motion map, as the warp (DeltaWarpMap.comp) and the composition (DeltaOptical.comp) read it: DeltaMotionMap.comp leaves in each cell
// of the game's motion vectors the projected one its pixels take, or one of two values that no vector has, and the rest in map1:
// - HOLE: nothing landed there. map1 has the game's own vector, in floats.
// - BORDER: it points so near the border that XeFG drops it for some pixels, by the threshold texture. map1 has it and its place in the
//   pattern, and each pixel looks for itself.
// The includer declares noise and motion, and defines where b6's values are: INVERSE_SIZE, CELLS, MOTION_SCALE, MOTION_ORIGIN and MOVE.
#define HOLE 0x7FFE7FFFu
#define CLOSER(near) (int(near) >= int(HOLE))
layout(set = 0, binding = 27) uniform utexture2D map0;
layout(set = 0, binding = 28) uniform utexture2D map1;

// The vector of pixel q, here its centre, cell its cell of the map, more what map1 has there. Returns XeFG's mask: 1 if it's a projected
// one, 0 if it's the game's
float closerVector(uint near, uvec2 more, ivec2 cell, uvec2 q, vec2 here, out vec2 v)
{
    v = uintBitsToFloat(more);
    float mask = 0.0;
    [[branch]] if (near != HOLE)
    {
        v = unpackHalf2x16(more.x);
        mask = 1.0;
        const vec2 e1 = abs(INVERSE_SIZE * 2.0 * (here - MOVE * v) - 1.0);
        const float m1 = max(e1.x, e1.y);
        if (!(m1 <= 0.899999))
        {
            const vec2 e0 = abs(here * 2.0 * INVERSE_SIZE - 1.0);
            const float e = clamp((max(e0.x, e0.y) - 0.800000011920928955078125) * 5.000000476837158203125 + 0.25, 0.0, 1.0) * 0.099000036716461181640625;
            if (!(1.0 - clamp(((-0.89999997615814208984375 - e) + m1) / (0.10000002384185791015625 - e), 0.0, 1.0) >= texelFetch(noise, ivec2(q & 31u), 0).x)) mask = 0.0;
        }
        [[branch]] if (mask == 0.0)
        {
            const int k = int(more.y) * 2;
            const ivec2 n = clamp(cell - 2 + ivec2(bitfieldExtract(0x188u, k, 2), bitfieldExtract(0x1A0u, k, 2)), ivec2(0), CELLS - 1);
            v = MOTION_SCALE * texelFetch(motion, MOTION_ORIGIN + n, 0).xy;
        }
    }
    return mask;
}

float mapVector(ivec2 cell, uvec2 q, vec2 here, out vec2 v)
{
    const uint near = texelFetch(map0, cell, 0).x;
    float mask = 1.0;
    v = unpackHalf2x16(near);
    [[branch]] if (CLOSER(near)) mask = closerVector(near, texelFetch(map1, cell, 0).xy, cell, q, here, v);
    return mask;
}
