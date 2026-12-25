// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "HudlessColors.h"
#include "MfgPort/OpticalD3d12Policy.h"

#include <d3d12.h>
#include <wrl/client.h>

#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <vector>

// Cleaner UI where something changes the colors after the game gives its picture without interface, as RenoDX or ReShade's effects do. Nothing
// here runs, nor is anything created, until that picture has turned out to differ from the shown one in most of what moves and not as another
// frame would (OpticalD3d12Policy::HudBareWatch). Then a few pixels of some real frames go to the CPU, a thread learns the change from them
// (HudlessColors.h), and a pass gives the picture with it: to Cleaner UI's passes, which know nothing of it, and to XeFG's networks. The watch
// looks at that one from the start: if it isn't right either, all goes back to the game's own.
// After src/TunedMatch.inl of xefg-FakeMichau-tuned-by-Valarck, v15, commit 6956bfb, GPL-3.0
class HudlessMatch
{
public:
	~HudlessMatch() { Reset(nullptr); }

	// Once for each real frame that has such a picture, shown and bare whole, of the same size and in NON_PIXEL_SHADER_RESOURCE, which they stay in.
	// The picture with the shown one's colors, in that state too, for the use in place of bare, or none. recorded: whether there's anything new in
	// the list, which has other descriptor heaps then
	Microsoft::WRL::ComPtr<ID3D12Resource> Record(ID3D12Device* device, ID3D12GraphicsCommandList* list, ID3D12Resource* shown, ID3D12Resource* bare,
		uint32_t width, uint32_t height, OpticalD3d12Policy::HudColorsLink& link, bool& recorded) noexcept;
	// It has something to do, and the game's picture is needed even where nobody else wants it
	bool Busy() const noexcept { return learning_ || matching_; }
	void Reset(OpticalD3d12Policy::HudColorsLink* link) noexcept;

	// The mods in the game that may be why the picture isn't right, ReShade's add-ons, as they were when it was turned down last. For the menu
	static std::string Mods();

private:
	template <class T> using ComPtr = Microsoft::WRL::ComPtr<T>;
	static constexpr uint32_t kPixels = 3600u, kLatency = 8u; // of a frame, more or less, and real frames until the CPU reads them
	static constexpr uint32_t kFirst = 5u, kKept = 8u, kEvery = 32u; // frames that it learns from, at first and later on, and real frames between two
	static constexpr uint32_t kAgain = 128u; // real frames until it's tried again, twice as many each time
	static constexpr uint32_t kLong = 1024u; // and of a map in use that make it a good one
	static constexpr uint32_t kSets = 16u, kViews = 3u, kPictures = 4u;

	// What a thread learns, which may outlive this
	struct Job
	{
		std::vector<HudlessColors::Sample> samples;
		HudlessColors::Map map;
		std::atomic_bool done{ false };
	};

	bool EnsurePasses(ID3D12Device* device);
	bool Learn();
	void Stop(OpticalD3d12Policy::HudColorsLink& link, bool again, int32_t later = -1);
	void GiveUp(OpticalD3d12Policy::HudColorsLink& link, const char* what);
	bool TakeLearnt(ID3D12Device* device, ID3D12GraphicsCommandList* list, OpticalD3d12Policy::HudColorsLink& link);
	void Dispatch(ID3D12Device* device, ID3D12GraphicsCommandList* list, uint32_t pass, ID3D12Resource* shown, ID3D12Resource* bare, ID3D12Resource* target,
		const uint32_t (&constants)[7], uint32_t x, uint32_t y);

	ComPtr<ID3D12Device> device_;
	ComPtr<ID3D12RootSignature> root_;
	ComPtr<ID3D12PipelineState> pipelines_[2];
	ComPtr<ID3D12DescriptorHeap> heap_;
	uint32_t step_ = 0u, sets_ = 0u;

	uint32_t width_ = 0u, height_ = 0u, count_[2]{}, apart_ = 1u;
	uint64_t frame_ = 0u, next_ = 0u, due_ = 0u, tryAt_ = 0u; // real frames. due_: when what was taken last can be read, 0 if nothing was
	uint64_t since_ = 0u; // it's matching
	uint32_t failures_ = 0u, worse_ = 0u, told_ = 0u, missed_ = 0u, made_ = 0u;
	uint32_t unseen_ = 0u; // times that it was learnt, but no interface was over it
	bool learning_ = false, matching_ = false, grown_ = false;
	bool unasked_ = false; // once it has been in vain it's learnt aside, while something else protects the HUD, and only told if it's found
	std::deque<std::vector<HudlessColors::Sample>> frames_;
	std::shared_ptr<Job> job_;
	HudlessColors::Map map_;
	ComPtr<ID3D12Resource> taken_, back_, words_; // the pixels, for the CPU, and the map for the pass
	ComPtr<ID3D12Resource> pictures_[kPictures];
};
