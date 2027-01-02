#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// What makes the frames between two pictures for the standalone host.

#include <d3d12.h>

#include <cstdint>
#include <memory>
#include <string>

namespace xemfg_standalone
{

struct GeneratorInputs
{
	ID3D12Resource* picture = nullptr; // the newer picture, NON_PIXEL_SHADER_RESOURCE
	ID3D12Resource* motion = nullptr;  // R16G16_FLOAT, COPY_DEST: to the older picture, in the newer one's pixels
	ID3D12Resource* depth = nullptr;   // R32_FLOAT, COPY_DEST, the size of motion
	ID3D12Resource* hudless = nullptr; // the newer picture before the game drew its interface, COPY_DEST, like picture otherwise. Null: not known
	uint32_t width = 0u, height = 0u;
	uint32_t motionWidth = 0u, motionHeight = 0u;
	bool restart = false; // the older picture has nothing to do with this one
	bool games = false;   // motion has the game's own vectors
	ID3D12Resource* found = nullptr; // VMotion::Pairs(), for a generator that finds the motion by itself otherwise
	bool pq = false;      // the picture is HDR10's. One in half floats is scRGB
	float nearPlane = 0.1f, farPlane = 1000.0f, verticalFov = 1.0f; // of the depth, in which 1 is near
};

class Generator
{
public:
	virtual ~Generator() = default;
	virtual const char* Name() const noexcept = 0;
	// For pictures of this size. list is a compute list, which the host executes before anything is made
	virtual bool Create(ID3D12GraphicsCommandList* list, uint32_t width, uint32_t height, std::string& error) = 0;
	virtual void Destroy() noexcept = 0; // the GPU is done with everything it recorded
	// Frame index (1 .. count) of count, into frame (UNORDERED_ACCESS). 1 comes first and takes the inputs. share: how far between the two
	// pictures the frame is, more than 0 and less than 1. 0: index of count + 1 even steps
	virtual bool Make(ID3D12GraphicsCommandList* list, const GeneratorInputs& in, ID3D12Resource* frame, uint32_t index, uint32_t count, float share) = 0;
	// The same for frame index and frame count + 1 - index, of even steps, in one pass (PartnerOf in PacerPolicy.h). mirrored: the latter's. False: it failed, as Make()
	virtual bool MakePair(ID3D12GraphicsCommandList*, const GeneratorInputs&, ID3D12Resource* /*frame*/, ID3D12Resource* /*mirrored*/, uint32_t /*index*/, uint32_t /*count*/) { return false; }
	virtual bool MakesPairs() const noexcept { return false; } // it has MakePair()
	// Null: it can make a frame for any share. Else why it only makes even steps. After Create(), and it can be another one later
	virtual const char* OnlyEvenSteps() noexcept = 0;
	// It finds the motion in the pictures by itself, and doesn't look at depth and hudless, and at motion only where that has the game's
	virtual bool FindsMotion() const noexcept { return false; }
};

std::unique_ptr<Generator> MakeXeFgGenerator(); // this mod's own DLSS-G exports
std::unique_ptr<Generator> MakeFrayxelGenerator(ID3D12Device* device, bool rails = true, bool parts = true, bool sharp = true, bool still = true, bool rank = true); // on every card, without anything of Intel's. As in Frayxel::Extras
std::unique_ptr<Generator> MakeTestGenerator(ID3D12Device* device); // blends the two pictures: tests/standalone

} // namespace xemfg_standalone
