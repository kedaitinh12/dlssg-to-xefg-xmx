// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <d3d12.h>
#include <wrl/client.h>

#include <atomic>
#include <cstdint>

// Cuts to another scene, in a game that tells neither of them nor of its camera. Between two scenes there is nothing to generate: the frames that
// XeFG makes there are a mixture of both, torn along vectors that belong to neither. This sees the cut on the GPU, in the pair that has it, and has
// the new scene's real frame shown in place of that pair's generated ones, as after a reset that the game tells of.
// Both real frames are looked at as 128x72 cells. A cut has most of them changed, and what is seen isn't what was at the other end of the game's motion
// vectors. Light that goes on or off changes most of them, too, and so does a fast turn, but both still fit along the vectors. In a game whose
// vectors don't fit anyway, nothing counts as a cut: the pair before has to have fitted (tests/end_to_end, -cuts).
class SceneCut
{
public:
	~SceneCut() { Reset(); }

	// A real frame. All are in NON_PIXEL_SHADER_RESOURCE, which they stay in
	struct Input
	{
		ID3D12Resource *shown = nullptr, *shownBefore = nullptr; // this frame and the one before, whole, width x height
		ID3D12Resource* vectors = nullptr;                       // from a pixel to where it was in the frame before
		uint32_t vectorBase[2]{}, vectorSize[2]{};
		float vectorScale[2]{}; // of a vector, in pixels of the motion vectors
		uint32_t width = 0u, height = 0u;
	};
	// The list has other descriptor heaps afterwards. Whether Stamp has something to go by
	bool Record(ID3D12Device* device, ID3D12GraphicsCommandList* list, const Input& in) noexcept;
	// Into each frame that is generated between the last two: the newer one, if there is a cut between them. frame: in UNORDERED_ACCESS before and after.
	// The list has other descriptor heaps afterwards
	void Stamp(ID3D12GraphicsCommandList* list, ID3D12Resource* frame) noexcept;
	// 1 into this buffer if there is a cut between the last two, else 0 (SkipHint.h). buffer: in COPY_DEST. Whether there was anything to go by
	bool Tell(ID3D12GraphicsCommandList* list, ID3D12Resource* buffer) noexcept;
	void Reset() noexcept;

	// For the menu and the log
	enum class State : uint32_t { Waiting, NotHere, CameraTells, Looking, Unreadable, Failed };
	static State Now() noexcept { return state.load(std::memory_order_relaxed); }
	static void Say(State now) noexcept { state.store(now, std::memory_order_relaxed); }
	static uint64_t Cuts() noexcept { return cuts.load(std::memory_order_relaxed); }
	static void Count(uint32_t more) noexcept { cuts.fetch_add(more, std::memory_order_relaxed); } // Vulkan's own (VulkanRuntime.cpp)

private:
	template <class T> using ComPtr = Microsoft::WRL::ComPtr<T>;
	static constexpr uint32_t kPasses = 3u, kSets = 32u, kViews = 4u;

	bool EnsurePasses();
	D3D12_GPU_DESCRIPTOR_HANDLE Views(ID3D12Resource* frame) noexcept;

	ComPtr<ID3D12Device> device_;
	ComPtr<ID3D12RootSignature> root_;
	ComPtr<ID3D12CommandSignature> dispatch_;
	ComPtr<ID3D12PipelineState> pipelines_[kPasses];
	ComPtr<ID3D12DescriptorHeap> heap_;
	uint32_t step_ = 0u, sets_ = 0u, told_ = 0u;
	bool failed_ = false;
	const char* badEntry_ = nullptr; // which pass there is none of, and why, for the log
	HRESULT badResult_ = S_OK;
	ComPtr<ID3D12Resource> words_, back_;      // what the passes tell each other, and its beginning, for the CPU
	const volatile uint32_t* found_ = nullptr; // back_, mapped
	Input last_;                               // what Record was given, for Stamp
	DXGI_FORMAT lastViews_[2]{};               // and how the passes see it: the frames, the vectors

	static std::atomic<uint64_t> cuts;
	static std::atomic<State> state;
};
