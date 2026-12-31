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
// Another button does the same with what a game gives ray reconstruction, where one of this mod's (src/rr) runs: the picture that is all noise, the depth,
// the motion vectors, the normals, how rough and of what color everything is, and whatever else there is. tests/own_rr plays that.
//

#include "../NGX.h"

#include <d3d12.h>
#include <cstdint>
#include <string>

namespace recording
{
	// The menu's buttons: the next eight frames, of one of the two. One at a time
	enum class What { FrameGeneration, RayReconstruction };
	void Start(What what = What::FrameGeneration);
	bool RayReconstructionRuns(); // in the last two seconds

	// For the menu: what it's doing, or what became of the last one
	std::string Status();
	bool Busy();

	// Before each evaluate, on its command list. The textures' states are those of an evaluate, and stay so
	void Evaluate(ID3D12GraphicsCommandList* list, const NGXParameter& params) noexcept;

	// The same for ray reconstruction. What the game only said when it made it is given beside, -1: it didn't say. All textures can be read by a compute shader
	struct Made { uint32_t width = 0u, height = 0u, outWidth = 0u, outHeight = 0u, flags = 0u; int hardwareDepth = -1, packedRoughness = -1; };
	void EvaluateRayReconstruction(ID3D12GraphicsCommandList* list, const NGXParameter& params, const Made& made) noexcept;
}
