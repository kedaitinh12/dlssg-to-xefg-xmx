#pragma once
// SPDX-License-Identifier: GPL-3.0-only
#include "CameraFit.h"

#include <d3d12.h>
#include <wrl/client.h>

// The rows of the game's motion vectors that CameraFit.h compares with its camera, on D3D12
class CameraRows
{
public:
	~CameraRows() { Reset(); }

	// Each real frame: reads what was copied before, and copies what is wanted now. vectors: in NON_PIXEL_SHADER_RESOURCE, which they stay in. follows: the frame before was the one before this
	void Frame(ID3D12Device* device, ID3D12GraphicsCommandList* list, ID3D12Resource* vectors, const float (&view)[16], const float (&projection)[16], CameraWatch::Vectors of, bool follows) noexcept;
	// The game's camera isn't its picture's: nothing may go along its turn
	bool Wrong() const noexcept { return watch_.Wrong(); }
	void Reset() noexcept;

	// What is known now, for the log and the menu
	static void Tell(const CameraWatch& watch) noexcept;
	// A buffer that the CPU reads
	static Microsoft::WRL::ComPtr<ID3D12Resource> Readback(ID3D12Device* device, uint64_t bytes) noexcept;
	static constexpr uint32_t Pitch(uint32_t bytes) noexcept { return (bytes + D3D12_TEXTURE_DATA_PITCH_ALIGNMENT - 1u) & ~(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT - 1u); }

private:
	CameraWatch watch_;
	ID3D12Device* device_ = nullptr; // only to be compared
	Microsoft::WRL::ComPtr<ID3D12Resource> back_;
	uint64_t bytes_ = 0u;
	uint32_t pitch_ = 0u;
};
