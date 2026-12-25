// SPDX-License-Identifier: GPL-3.0-or-later
// XeFG moves every pixel in a straight line from one real frame to the next one. While the camera turns the scene goes along curves, and in
// between them it's beside that line: at 90 degrees of view and 6 degrees a frame by 2 pixels, in the middle between a frame's edge and its
// middle. A cell of the motion map has one vector for both frames, which moves them against each other. This moves both the same way.
//
// While a camera turns evenly, what a pixel of the scene does next follows from where it is and how it moves: along the gradient of the
// turn's own motion, whatever its depth is. t (1 - t) / 2 of that is how far the curve is from the line. What stands still on the screen (a
// weapon, the interface) has no motion and stays where it is, and so does what goes the other way than the turn has it: that would be a camera
// whose axes are the other way round, or something that moves by itself. As DeltaTurn.glsl.
//
// Includer must declare:
//   TURN      how the camera turned (TurnWord in src/CurvedFrames.h). 0: it didn't, and nobody asks here
//   TURN_TIME the older frame's way through the newer one's, t / (1 - t)
//   INVERSE_SIZE
// here: the pixel. to: how far the scene goes there from the older real frame to the newer one
#ifndef DELTA_TURN_HLSLI
#define DELTA_TURN_HLSLI

float2 turnedBy(float2 here, float2 to)
{
    const int word = int(TURN);
    const float3 turn = float3((word << 22) >> 22, (word << 12) >> 22, ((word << 6) >> 26) * 16) * (0.4f / 511.0f);
    const float focal = 0.25f / INVERSE_SIZE.y * exp2(float(uint(word) >> 26u) * (4.5f / 63.0f));
    const float share = 0.5f * TURN_TIME / ((1.0f + TURN_TIME) * (1.0f + TURN_TIME));
    const float2 p = (here - 0.5f / INVERSE_SIZE) / focal;
    const float2 own = focal * float2(turn.y * (1.0f + p.x * p.x) - turn.x * p.x * p.y - turn.z * p.y, turn.y * p.x * p.y - turn.x * (1.0f + p.y * p.y) + turn.z * p.x);
    const float2 next = float2((2.0f * p.x * turn.y - p.y * turn.x) * to.x - (p.x * turn.x + turn.z) * to.y,
        (p.y * turn.y + turn.z) * to.x + (p.x * turn.y - 2.0f * p.y * turn.x) * to.y);
    return share * clamp(2.0f * dot(to, own) / max(dot(own, own), 1e-6f), 0.0f, 1.0f) * next;
}

#endif
