// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
//
// What a game gives frame generation at eight of its frames in a row, kept in files: the picture, the one without the interface, the interface, the depth, the
// motion vectors and all of DLSS-G's numbers. tests/end_to_end/recording.cpp has a dll of this mod generate frames of it again, outside of the game, so two
// builds can be compared on the very same frames. Direct3D 12 only, and only at the press of the menu's button: until then it costs a look at a flag.
//
// The textures are packed on the graphics card (FrameRecordPack.hlsl), without loss, and written by a thread of its own. The files are laid out as an existing
// tool for that lays them out, whose author allowed it, so either side can read the other's.
//

#include "../NGX.h"

#include <d3d12.h>
#include <string>

namespace recording
{
	// The menu's button: the next eight frames
	void Start();

	// For the menu: what it's doing, or what became of the last one
	std::string Status();
	bool Busy();

	// Before each evaluate, on its command list. The textures' states are those of an evaluate, and stay so
	void Evaluate(ID3D12GraphicsCommandList* list, const NGXParameter& params) noexcept;
}
