#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Frame Warp for the standalone: each frame is turned to where the mouse points right before it is shown. What it goes by is in
// src/warp/WarpPolicy.h, the mouse comes from Mouse.h, and the picture itself is turned by shaders/WarpPs.hlsl.

#include "HostSettings.h"
#include "Mouse.h"

#include "../warp/LateTurn.h"
#include "../warp/WarpPolicy.h"

#include <d3d12.h>
#include <wrl/client.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>

namespace xemfg_standalone
{

class Warp
{
public:
	static constexpr uint32_t kGroups = 2u;
	Warp() noexcept;

	// The picture gets another size or format. Nothing is shown and the graphics card is done with everything
	void Reset() noexcept { ready.store(false, std::memory_order_release); }

	// ---- On the thread that makes the frames
	// Everything it needs, the first time and after Reset()
	bool Prepare(ID3D12Device* device, const wchar_t* ini, bool ownProcess, uint32_t width, uint32_t height, uint32_t motionWidth, uint32_t motionHeight,
		DXGI_FORMAT format) noexcept;
	// Into the list that makes the frames of a group: the motion is kept for Next(). It is in COPY_DEST before and after
	void Keep(ID3D12GraphicsCommandList* list, uint32_t group, ID3D12Resource* motion, float verticalFov, ID3D12Resource* depth, const xemfg_warp::Nearer& nearer) noexcept;
	// And before that the game's picture itself, each one. It is in NON_PIXEL_SHADER_RESOURCE before and after. number: goes up by one each time
	void Copy(ID3D12GraphicsCommandList* list, ID3D12Resource* picture, uint64_t number) noexcept;
	// Before both, for each group: nothing is known of its motion yet. number: Copy()'s, also where no copy is made. Draw() binds the copies of that number
	// and the one before, and only those are never written while the group is shown
	void Forget(uint32_t group, uint64_t number) noexcept
	{
		kept[group].there = kept[group].older = false;
		kept[group].picture = number;
	}
	void Listen(const wchar_t* ini, bool ownProcess) noexcept; // to the mouse, which Prepare() does as well
	HRESULT Failed() const noexcept { return failed; } // why Prepare() did

	// ---- On the thread that shows them
	// The picture of a group was shown by the game at `at`, and the one that its motion goes to at `before`. The graphics card is through with the
	// group's first list
	void Next(uint32_t group, int64_t before, int64_t at) noexcept;
	// Into the list that shows a frame: returns what to show instead, which is in COMMON like the frame is. share: where the frame is between
	// the two pictures, 1 is the newer one. slot: of the lists that the graphics card may have at once, under kSlots
	// late: the graphics card takes the turn right before it uses it, and Follow() has it kept new until then (src/warp/LateTurn.h)
	static constexpr uint32_t kSlots = 4u;
	static_assert(kSlots <= xemfg_warp::LateTurn::kSlots);
	ID3D12Resource* Draw(ID3D12GraphicsCommandList* list, uint32_t slot, ID3D12Resource* frame, double share, HWND window, bool wanted, int strength, int most, bool late) noexcept;
	// Right after the list with that was sent. fence: has this value once the list is done
	void Follow(ID3D12Fence* fence, uint64_t value) noexcept;
	void Stop(bool passed) noexcept; // passed: the graphics card is through with everything

	const xemfg_warp::Turn& Last() const noexcept { return last; } // what the last frame was turned by, when its list was recorded
	bool FollowsLast() const noexcept { return follow.is; }        // with late: the graphics card took a newer one, which Took() has once it's done with the list
	const xemfg_warp::LateTurn& Late() const noexcept { return late; }
	xemfg_warp::LateTurn& Late() noexcept { return late; }
	const xemfg_warp::Turn& Seen() const noexcept { return seen; } // how the game's view turned to the picture that is shown now
	int64_t Clicked() noexcept { return listens.load(std::memory_order_acquire) ? mouse.Clicked() : 0; } // Mouse.h
	const char* State() const noexcept { return state; }            // for the menu
	const char* News() noexcept;                                      // for the log: null if there are none

	bool heapTarget = false; // before Prepare: what it draws to goes into a heap of its own (TargetMemory.h)

private:
	static constexpr uint32_t kGridX = 32u, kGridY = 18u, kPlaces = kGridX * kGridY;
	static constexpr uint32_t kSlotViews = 9u, kViews = kGroups * 2u + kSlots * kSlotViews, kCopies = kGroups + 1u;
	bool Pipelines(ID3D12Device* device) noexcept;
	bool Latches() noexcept;
	xemfg_warp::Turn Lacks(double share, double strength, int most, int64_t now) const noexcept;
	void Again() noexcept; // from LateTurn's thread
	void Learn(ID3D12GraphicsCommandList* list, uint32_t slot) noexcept;
	D3D12_CPU_DESCRIPTOR_HANDLE Cpu(uint32_t view) const noexcept;
	D3D12_GPU_DESCRIPTOR_HANDLE Gpu(uint32_t view) const noexcept;

	struct Kept
	{
		Microsoft::WRL::ComPtr<ID3D12Resource> motion, places; // places: to be read by the processor
		Microsoft::WRL::ComPtr<ID3D12Resource> depth;          // made once something is to be held for being near
		xemfg_warp::Nearer nearer;
		double fov = 0.0;      // as the game says, 0 where it doesn't
		uint64_t picture = 0u; // of the copies
		bool there = false, older = false; // older: the one before it is there as well
	};

	Microsoft::WRL::ComPtr<ID3D12Device> device;
	Microsoft::WRL::ComPtr<ID3D12RootSignature> gridRoot, holdRoot, drawRoot;
	Microsoft::WRL::ComPtr<ID3D12PipelineState> gridPso, holdPso, drawPso;
	Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> heap, targetHeap;
	Microsoft::WRL::ComPtr<ID3D12Resource> grid, held[2], wide, target, copies[kCopies];
	uint64_t copied = 0u; // the number of the last one, which is copies[copied % kCopies]
	bool twice = false;   // and the one before is there
	std::array<Kept, kGroups> kept;
	uint32_t viewSize = 0u, width = 0u, height = 0u, motionWidth = 0u, motionHeight = 0u;
	DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
	HRESULT failed = S_OK;

	Mouse mouse;
	xemfg_warp::InputLook look;
	xemfg_warp::Fade fade;
	xemfg_warp::Figure figure;
	xemfg_warp::Turn seen, last; // seen: how the view turned to the picture that is shown now
	xemfg_warp::Lens lens;
	double focal = 0.0;
	uint32_t group = 0u, turns = 0u;
	std::atomic<bool> ready{ false }, listens{ false };
	bool fresh = true, learn = false, mouseAsked = false, told = false, toldError = false;
	const char *does = nullptr, *toldDoes = nullptr; // whether frames are turned, and why not
	uint32_t changes = 0u;
	int64_t drawnAt = 0;
	char state[160]{}, news[200]{};

	Microsoft::WRL::ComPtr<ID3D12RootSignature> lateRoot; // these two are only there once they are asked for
	Microsoft::WRL::ComPtr<ID3D12PipelineState> latePso;
	bool cantLatch = false;
	struct Following // the frame that was sent last, while its turn is still worked out anew
	{
		bool is = false;
		double share = 0.0, strength = 0.0;
		int most = 0;
		xemfg_warp::PictureConstants constants{};
	} follow;
	std::mutex turning; // the thread that shows the frames has it while it changes what the turn goes by, and LateTurn's while it reads that
	xemfg_warp::LateTurn late; // the last one: its thread uses the rest
};

} // namespace xemfg_standalone
