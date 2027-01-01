// SPDX-License-Identifier: GPL-3.0-or-later
// Takes the newest of the constants that the processor goes on writing (src/warp/LateTurn.h) into memory that nothing else writes, right before the pass
// that turns a frame. That pass runs for many groups and pixels, and each would find other ones: this is one thread, so all of the frame is turned alike.
ByteAddressBuffer Cells : register(t0); // of one list: the newest cell's number, and the cells from kCell on
RWByteAddressBuffer Taken : register(u0);
static const uint kCell = 256u, kCells = 16u; // LateTurn there

[numthreads(1, 1, 1)]
void main()
{
    const uint at = kCell + (Cells.Load(0u) % kCells) * kCell;
    [unroll] for (uint i = 0u; i < kCell; i += 16u)
        Taken.Store4(i, Cells.Load4(at + i));
}
