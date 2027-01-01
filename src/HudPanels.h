// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <d3d12.h>
#include <wrl/client.h>

#include <atomic>
#include <cstdint>

// Panels of the interface that slide, as those of a menu that comes in, in a game that gives no picture without its interface. The motion vectors
// know nothing of them, so XeFG tears them along with the scene. A panel that slides is an exact copy of itself in the frame before, which nothing
// of a scene is: this looks for such copies where neither the game's vectors nor standing still explains what is seen, lets all of them say which
// way they came, so that a panel goes as a whole, and gives XeFG vectors and a depth that have those panels, in front of everything.
// A panel that the scene shows through isn't found, and is left to XeFG, which is better at it (tests/end_to_end, -slide and -told).
class HudPanels
{
public:
	~HudPanels() { Reset(); }

	// A real frame. All are in NON_PIXEL_SHADER_RESOURCE, which they stay in
	struct Input
	{
		ID3D12Resource *shown = nullptr, *shownBefore = nullptr; // this frame and the one before, whole, width x height
		ID3D12Resource *vectors = nullptr, *depth = nullptr;     // vectors: from a pixel to where it was in the frame before
		uint32_t vectorBase[2]{}, vectorSize[2]{}, depthBase[2]{}; // the depth is of the vectors' size
		float vectorScale[2]{};                                  // of a vector, in pixels of the motion vectors
		bool inverted = false;                                   // what is near has the greater depth
		uint32_t width = 0u, height = 0u;
	};
	struct Output
	{
		Microsoft::WRL::ComPtr<ID3D12Resource> vectors, depth; // to use in place of the game's, at the same places in them, or none
	};
	// The list has other descriptor heaps afterwards
	Output Record(ID3D12Device* device, ID3D12GraphicsCommandList* list, const Input& in) noexcept;
	// Into each frame that is generated between the last two, while a panel slides: a thin mark that stays where it is, a crosshair above all, is in both of
	// them, and XeFG tears it then. frame: in UNORDERED_ACCESS before and after, time: where it is between them. The list has other descriptor heaps afterwards
	void Stamp(ID3D12GraphicsCommandList* list, ID3D12Resource* frame, float time) noexcept;
	void Reset() noexcept;

	// For the menu and the log
	enum class State : uint32_t { Waiting, NotHere, Looking, Unreadable, Failed };
	static State Now() noexcept { return state.load(std::memory_order_relaxed); }
	static void NotHere() noexcept { state.store(State::NotHere, std::memory_order_relaxed); } // these frames can't have it
	static void Say(State now) noexcept { state.store(now, std::memory_order_relaxed); }        // Vulkan's own (VulkanRuntime.cpp), and the next one
	static void Slid() noexcept { frames.fetch_add(1u, std::memory_order_relaxed); }
	static uint64_t Frames() noexcept { return frames.load(std::memory_order_relaxed); } // real frames with a panel that slid

private:
	template <class T> using ComPtr = Microsoft::WRL::ComPtr<T>;
	static constexpr uint32_t kPasses = 6u, kSets = 32u, kViews = 7u, kMade = 4u; // made for two pairs, which the GPU may still be reading

	bool EnsurePasses();
	bool EnsureBuffers(uint32_t width, uint32_t height);
	D3D12_GPU_DESCRIPTOR_HANDLE Views(const Input& in, DXGI_FORMAT shown, DXGI_FORMAT vectors, DXGI_FORMAT depth, ID3D12Resource* madeVectors, DXGI_FORMAT madeFormat,
		ID3D12Resource* madeDepth, ID3D12Resource* frame) noexcept;
	bool EnsureTexture(ComPtr<ID3D12Resource>& texture, ID3D12Resource* like, DXGI_FORMAT format);

	ComPtr<ID3D12Device> device_;
	ComPtr<ID3D12RootSignature> root_;
	ComPtr<ID3D12PipelineState> pipelines_[kPasses];
	ComPtr<ID3D12DescriptorHeap> heap_;
	uint32_t step_ = 0u, sets_ = 0u, width_ = 0u, height_ = 0u, made_ = 0u, told_ = 0u, looked_ = 0u;
	bool failed_ = false;
	const char* badEntry_ = nullptr; // which pass there is none of, and why, for the log
	HRESULT badResult_ = S_OK;
	ComPtr<ID3D12Resource> words_, back_; // what the passes tell each other, and the ways that they found, for the CPU
	const volatile uint32_t* found_ = nullptr; // back_, mapped
	Input last_;                               // what Record was given, for Stamp
	DXGI_FORMAT lastViews_[3]{};               // and how the passes see it: the frames, the vectors, the depth
	ComPtr<ID3D12Resource> vectors_[kMade], depths_[kMade];

	static std::atomic<uint64_t> frames;
	static std::atomic<State> state;
};
