// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <d3d12.h>
#include <wrl/client.h>

#include <atomic>
#include <cstdint>

// The blurred trail behind something that moves in front of a scene, as a car, and the picture's edges while the camera turns. What is there in a
// generated frame is in one of the two real ones only: in the other it's behind the car, or outside of the picture. XeFG blends both all the same.
// The depths and the motion vectors of both tell which one has it, so this takes it from there. What neither the vectors nor the depths tell apart
// stays XeFG's, and so does the car itself (tests/end_to_end). And so does all of a place where the two pictures say that the game's vectors are wrong.
// The menu calls it GhostBuster
class CleanTrails
{
public:
	~CleanTrails() { Reset(); }

	// A real frame's. All are in NON_PIXEL_SHADER_RESOURCE, which they stay in
	struct Side
	{
		ID3D12Resource* picture = nullptr;                         // whole
		ID3D12Resource* alone = nullptr;                           // the same without interface, where both frames have one, to tell what is interface
		ID3D12Resource *vectors = nullptr, *depth = nullptr;       // vectors: from a pixel to where it was in the frame before. The earlier frame may have none
		uint32_t vectorBase[2]{}, vectorSize[2]{}, depthBase[2]{}; // the depth is of the vectors' size
		float vectorScale[2]{};                                    // of a vector, in pixels of the motion vectors
	};
	struct Input
	{
		Side now, before;
		bool inverted = false;             // what is near has the greater depth
		float nearPlane = 0.0f, farPlane = 0.0f;
		uint32_t width = 0u, height = 0u;
		int32_t show = 0; // CleanTrailsPolicy::ShownParts
	};
	// A pair of real frames: which surfaces are near each other in the picture. Whether Fill has something to go by. The list has other descriptor heaps afterwards
	bool Record(ID3D12Device* device, ID3D12GraphicsCommandList* list, const Input& in) noexcept;
	// Into each frame that is generated between the two. frame: in UNORDERED_ACCESS before and after, time: where it is between them.
	// The list has other descriptor heaps afterwards
	void Fill(ID3D12GraphicsCommandList* list, ID3D12Resource* frame, float time) noexcept;
	void Reset() noexcept;

	// For the menu and the log
	enum class State : uint32_t { Waiting, NotHere, On, Unreadable, Failed };
	static State Now() noexcept { return state.load(std::memory_order_relaxed); }
	static void Say(State now) noexcept { state.store(now, std::memory_order_relaxed); } // for these frames, or of Vulkan's own (VulkanRuntime.cpp)

private:
	template <class T> using ComPtr = Microsoft::WRL::ComPtr<T>;
	static constexpr uint32_t kPasses = 3u, kSets = 32u, kRead = 8u, kViews = kRead + 1u;

	bool EnsurePasses();
	bool EnsureWords(uint32_t width, uint32_t height);
	bool Formats(const Input& in, DXGI_FORMAT (&formats)[kRead]) noexcept;
	void Bind(ID3D12GraphicsCommandList* list, ID3D12Resource* frame, float time) noexcept;

	ComPtr<ID3D12Device> device_;
	ComPtr<ID3D12RootSignature> root_;
	ComPtr<ID3D12PipelineState> pipelines_[kPasses];
	ComPtr<ID3D12DescriptorHeap> heap_;
	uint32_t step_ = 0u, sets_ = 0u, width_ = 0u, height_ = 0u;
	bool failed_ = false;
	const char* badEntry_ = nullptr; // which pass there is none of, and why, for the log
	HRESULT badResult_ = S_OK;
	ComPtr<ID3D12Resource> words_; // what the passes tell each other
	Input last_;                   // what Record was given, for Fill
	DXGI_FORMAT lastViews_[kRead]{}; // and how the passes see it

	static std::atomic<State> state;
};
