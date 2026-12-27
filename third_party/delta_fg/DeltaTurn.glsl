// SPDX-License-Identifier: GPL-3.0-or-later
// XeFG moves every pixel in a straight line from one real frame to the next one. While the camera turns the scene goes along curves, and in
// between them it's beside that line: at 90 degrees of view and 6 degrees a frame by 2 pixels, in the middle between a frame's edge and its
// middle. A cell of the motion map has one vector for both frames, which moves them against each other. This moves both the same way.
//
// While a camera turns evenly, what a pixel of the scene does next follows from where it is and how it moves: along the gradient of the
// turn's own motion, whatever its depth is. t (1 - t) / 2 of that is how far the curve is from the line. What stands still on the screen (a
// weapon, the interface) has no motion and stays where it is, and so does what goes the other way than the turn has it: that would be a camera
// whose axes are the other way round, or something that moves by itself. As DeltaTurn.hlsli.
//
// Includer must declare:
//   TURN      how the camera turned (TurnWord in src/CurvedFrames.h). 0: it didn't, and nobody asks here
//   TURN_TIME the older frame's way through the newer one's, t / (1 - t)
//   INVERSE_SIZE
// here: the pixel. to: how far the scene goes there from the older real frame to the newer one
vec2 turnedBy(vec2 here, vec2 to)
{
    const uint word = TURN;
    const vec3 turn = vec3(bitfieldExtract(int(word), 0, 10), bitfieldExtract(int(word), 10, 10), bitfieldExtract(int(word), 20, 6) * 16) * (0.4 / 511.0);
    const float focal = 0.25 / INVERSE_SIZE.y * exp2(float(word >> 26) * (4.5 / 63.0)), share = 0.5 * TURN_TIME / ((1.0 + TURN_TIME) * (1.0 + TURN_TIME));
    const vec2 p = (here - 0.5 / INVERSE_SIZE) / focal;
    const vec2 own = focal * vec2(turn.y * (1.0 + p.x * p.x) - turn.x * p.x * p.y - turn.z * p.y, turn.y * p.x * p.y - turn.x * (1.0 + p.y * p.y) + turn.z * p.x);
    const vec2 next = vec2((2.0 * p.x * turn.y - p.y * turn.x) * to.x - (p.x * turn.x + turn.z) * to.y,
        (p.y * turn.y + turn.z) * to.x + (p.x * turn.y - 2.0 * p.y * turn.x) * to.y);
    return share * clamp(2.0 * dot(to, own) / max(dot(own, own), 1e-6), 0.0, 1.0) * next;
}
