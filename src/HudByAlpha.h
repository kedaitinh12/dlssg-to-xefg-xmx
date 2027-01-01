// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "HudByAlphaPolicy.h"

#include <d3d12.h>
#include <wrl/client.h>

#include <atomic>
#include <cstdint>

// Cleaner UI in games that give no picture without interface but leave in the shown one's alpha how much of a pixel the interface covers, as Unreal
// Engine and others do: a pass makes such a picture from it and the motion vectors, once per real frame. It goes the way that a game's own does, so
// it's looked at first, and one that isn't of use is left out (OpticalD3d12Policy::HudBareWatch).
// After FrameGenerator::MakeBare and shaders/UiBare.hlsl of dlssg-to-xefg by FakeMichau (commit 6ecb166, GPL-3.0)
class HudByAlpha
{
public:
	~HudByAlpha() { Reset(); }

	// A real frame. shown and vectors are in NON_PIXEL_SHADER_RESOURCE, which they stay in
	struct Input
	{
		ID3D12Resource* shown = nullptr;      // whole, width x height
		ID3D12Resource* shownBefore = nullptr; // the frame before's, or none after a cut
		ID3D12Resource* before = nullptr;      // and what this gave for that one
		ID3D12Resource* vectors = nullptr;     // from a pixel to where it was in the frame before
		uint32_t vectorBase[2]{}, vectorSize[2]{};
		float vectorScale[2]{};               // of a vector, in pixels of the motion vectors
		uint32_t rendered[2]{};               // the size that the game renders the scene at
		uint32_t width = 0u, height = 0u;
	};
	// The picture, in NON_PIXEL_SHADER_RESOURCE, or none while the alpha doesn't tell. recorded: the list has other descriptor heaps
	Microsoft::WRL::ComPtr<ID3D12Resource> Record(ID3D12Device* device, ID3D12GraphicsCommandList* list, const Input& in, bool& recorded) noexcept;
	void Reset() noexcept;

	static int32_t Base() noexcept { return base.load(std::memory_order_relaxed); } // HudAlphaBase's, for the menu. -2: it hasn't been looked at
	static void Say(int32_t found) noexcept { base.store(found, std::memory_order_relaxed); } // native Vulkan's own (VulkanRuntime::RecordAlpha)

private:
	template <class T> using ComPtr = Microsoft::WRL::ComPtr<T>;
	static constexpr uint32_t kSets = 16u, kViews = 5u, kPictures = 4u; // the pictures of two pairs, which the GPU may still be reading

	bool EnsurePasses();
	bool EnsureBuffers(uint32_t width, uint32_t height);

	ComPtr<ID3D12Device> device_;
	ComPtr<ID3D12RootSignature> root_;
	ComPtr<ID3D12PipelineState> pipelines_[2];
	ComPtr<ID3D12DescriptorHeap> heap_;
	uint32_t step_ = 0u, sets_ = 0u, width_ = 0u, height_ = 0u, frame_ = 0u, made_ = 0u, told_ = 0u;
	bool failed_ = false, fresh_ = false; // fresh_: the base has changed since the last picture
	HudAlphaBase alpha_;
	ComPtr<ID3D12Resource> counts_, back_, scores_; // of the alphas, the same for the CPU, and what each cell of 8 x 8 pixels is believed
	const volatile uint32_t* counted_ = nullptr;    // back_, mapped
	ComPtr<ID3D12Resource> pictures_[kPictures];

	static std::atomic<int32_t> base;
};
