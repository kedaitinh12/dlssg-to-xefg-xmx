#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The edges of the frames that were made between two pictures: shaders/Edge.hlsl fills in what only one of the two has there.

#include <d3d12.h>
#include <wrl/client.h>

#include <cstdint>

namespace xemfg_standalone
{

class Edges
{
public:
	static constexpr uint32_t kSlots = 16u; // of the frames that the graphics card may have at once

	// Everything it needs, the first time and when the picture gets another size or format. The graphics card is done with everything then
	bool Prepare(ID3D12Device* device, uint32_t width, uint32_t height, uint32_t motionWidth, uint32_t motionHeight, DXGI_FORMAT format) noexcept;
	void Forget() noexcept { has = false; } // the picture that was kept has nothing to do with the next one
	HRESULT Failed() const noexcept { return failed; }

	// Behind what makes a frame. picture: the newer one, to be read by a compute shader. motion: in COPY_DEST. frame: in UNORDERED_ACCESS. share:
	// how far it is from the older picture to the newer one. estimated: the motion isn't the game's
	void Mend(ID3D12GraphicsCommandList* list, uint32_t slot, ID3D12Resource* picture, ID3D12Resource* motion, ID3D12Resource* frame, float share, bool estimated) noexcept;
	// Behind the last frame: the picture is the older one for the next frames
	void Keep(ID3D12GraphicsCommandList* list, ID3D12Resource* picture) noexcept;

private:
	Microsoft::WRL::ComPtr<ID3D12Device> device;
	Microsoft::WRL::ComPtr<ID3D12RootSignature> root;
	Microsoft::WRL::ComPtr<ID3D12PipelineState> pso;
	Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> heap;
	Microsoft::WRL::ComPtr<ID3D12Resource> before;
	uint32_t viewSize = 0u, width = 0u, height = 0u, motionWidth = 0u, motionHeight = 0u;
	DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
	HRESULT failed = S_OK;
	bool has = false;
};

} // namespace xemfg_standalone
