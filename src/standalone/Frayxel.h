#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Frayxel (third_party/frayxel, MIT): a search for the motion between two pictures, from a small size to the full one, and frames at any place between
// them. Plain compute shaders of Direct3D 12's feature level 11, so it runs on every card, and the search is done once for all frames of a pair.

#include <d3d12.h>
#include <wrl/client.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace xemfg_standalone
{

class Frayxel
{
public:
	// Everything it needs for pictures of this size and format. pq: they are HDR10's. Half floats are taken for scRGB. The graphics card is done
	// with everything then
	bool Prepare(ID3D12Device* device, uint32_t width, uint32_t height, DXGI_FORMAT format, bool pq, std::string& error);
	void Release() noexcept;

	// Railings, fences and stripes that go by: the search takes the next rail for this one, and a second look at the picture's lines puts that right
	// parts: vectors to a part of a pixel. sharp: a picture between its pixels by more than the two beside. still: an interface that is drawn into the picture stays where it is, and the scene goes on behind it
	struct Extras
	{
		bool rails = true, parts = true, sharp = true, still = true;
		// Nine motions for a place, from beside it, from a second search at an eighth of the size and from the way back, and a formula that was fitted to games'
		// pictures says which one it is. Smoothed once at half the size. The frames are put together a little differently with it
		bool rank = true;
	};
	void Use(const Extras& extras) noexcept { use = extras; }
	// The motion between two pictures, both to be read by a compute shader. games: the game's own vectors for half of the size, to the older picture in pixels, to be read
	// by one as well. Null: there are none. found: what something else found already (VMotion::Pairs()), as Vectors() has it and readable. It's taken instead of a search
	void Search(ID3D12GraphicsCommandList* list, ID3D12Resource* older, ID3D12Resource* newer, ID3D12Resource* games = nullptr, ID3D12Resource* found = nullptr) noexcept;
	// Behind Search(), with the same pictures. frame: in UNORDERED_ACCESS. share: how far it is from the older picture to the newer one, between 0 and 1
	void Frame(ID3D12GraphicsCommandList* list, ID3D12Resource* older, ID3D12Resource* newer, ID3D12Resource* frame, float share) noexcept;
	// Frame() for share and for 1 - share in one pass, which reads the two pictures once
	void Both(ID3D12GraphicsCommandList* list, ID3D12Resource* older, ID3D12Resource* newer, ID3D12Resource* frame, ID3D12Resource* mirrored, float share) noexcept;
	// What Search() found, to be read by a compute shader: a quarter of the picture's size, in the picture's pixels, xy from the older picture to
	// the newer one and zw the other way. kCut in all of it where the two have nothing to do with each other
	ID3D12Resource* Vectors() const noexcept { return levels.empty() ? nullptr : levels.front().vectors.Get(); }
	static constexpr float kCut = 16384.0f;

private:
	enum Kernel : uint32_t { Luma, Cut, Middle, Between, Two, Shrink, Coarse, Wide, Full, Sparse, Fine, Profiles, Consensus, Lines, Settle, Still, Cells, Behind, Hold, RankSearch, Rank, RankCheck, Smooth, Games, Adopt, Kernels };
	struct Level
	{
		uint32_t width, height;
		Microsoft::WRL::ComPtr<ID3D12Resource> luma, vectors;
	};
	struct Constants // cbuffer Settings
	{
		uint32_t size[2], first, plain;
		float weights[124];
	};
	static_assert(sizeof(Constants) == 512u);
	static constexpr uint32_t kViews = 10u, kRuns = 256u; // of a pass; passes that the graphics card may have at once: 36 at most for a picture

	void Run(ID3D12GraphicsCommandList* list, Kernel kernel, const Constants& c, const std::array<ID3D12Resource*, 5>& in, uint32_t at, ID3D12Resource* out,
		uint32_t x, uint32_t y, ID3D12Resource* second = nullptr) noexcept;
	void Refine(ID3D12GraphicsCommandList* list, size_t at) noexcept;
	void HoldStill(ID3D12GraphicsCommandList* list, ID3D12Resource* older, ID3D12Resource* newer, ID3D12Resource* frame, float share) noexcept;

	Microsoft::WRL::ComPtr<ID3D12Device> device;
	Microsoft::WRL::ComPtr<ID3D12RootSignature> root;
	std::array<Microsoft::WRL::ComPtr<ID3D12PipelineState>, Kernels> pso;
	Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> heap;
	Microsoft::WRL::ComPtr<ID3D12Resource> constants, cut, evidence, matches, corrected, still[2], cells, where, scene, second, ranked, checked, smoothed; // still: the newest first. scene: the pair before's vectors
	std::vector<Level> levels; // the full size first
	uint8_t* mapped = nullptr;
	uint32_t viewSize = 0u, width = 0u, height = 0u, run = 0u;
	float encoding = 0.0f; // the shader's: 0: as for a display, 1: scRGB, 2: PQ
	bool hdr = false;      // what the pipelines are for
	Extras use;
	bool followed = false; // still[0] is of the pair before
	bool told = false;     // the vectors were found by something else, which has the interface stand still
};

} // namespace xemfg_standalone
