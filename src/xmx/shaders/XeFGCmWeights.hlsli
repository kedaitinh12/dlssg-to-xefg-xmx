// SPDX-License-Identifier: GPL-3.0-or-later
// From dlssg-to-xefg (src/shaders/XeFGCmWeights.hlsli, commit 39dcd73, FakeMichau, GPL-3.0), see NOTICE.md.
// Where the weights of model 17's last layer and of its blend are in their buffers, which XeFG lays out for its CM kernels: tiles of
// 16 outputs for the matrix units of Xe2 and newer, of 8 for Alchemist's and for Meteor Lake's dot products. The bytes are those
// of model 18. In a tile the outputs of 4 inputs lie next to each other, a dword each.
//
// The dword of inputs 4g to 4g + 3 for output 4o, followed by those of the next three outputs. block: 512 bytes, a tap of a 3x3
// layer or 16 outputs of a 1x1 one, o counts from its first. tile: the bytes from a block's first 8 outputs to its others,
// and from 4 inputs to the next 4
uint Offset(uint block, uint g, uint o, uint2 tile) { return 512 * block + tile.x * (o >> 1) + tile.y * g + 16 * (o & 1); }
