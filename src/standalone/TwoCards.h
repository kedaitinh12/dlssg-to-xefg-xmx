#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The way of the game's pictures to another graphics card, which makes the frames and shows them. The front only knows the game's card: its slots are there. From
// them a copy queue of that card writes into memory of the computer that both cards have opened, and the card that makes the frames copies it into textures
// of its own, which the host goes on with as if they were the slots. It is one way: the display hangs on the card that makes the frames, or Windows brings them back.
//
// The memory is VirtualAlloc's and opened by its address. A heap that one card makes and shares costs the game's card more: that is from the mGPU plugin for
// OptiScaler, where the same way is taken (src/adapters/d3d12_cross_adapter, GPL-3.0). No code of it is used.

#include "CardPolicy.h"
#include "Protocol.h"

#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <cstdint>
#include <memory>

namespace xemfg_standalone
{

class TwoCards
{
public:
	enum Kind : uint32_t
	{
		kDepth,
		kMotion,
		kPicture,
		kWithout, // the picture without the interface, from the front
		kHudless, // the same, from the scene feed
		kKinds,
	};
	using Texture = Microsoft::WRL::ComPtr<ID3D12Resource>;

	~TwoCards() { Stop(); }
	// Whether both cards can do it, with what every picture needs
	HRESULT Start(ID3D12Device* game, ID3D12Device* frames) noexcept;
	bool On() const noexcept { return on; }

	// slots: textures on the game's card, one for each slot, or none. In their place come those on the other card. Nothing may be at work with the last ones
	HRESULT Take(Kind kind, Texture (&slots)[kSlots]) noexcept;

	// What is in the slot, by bits of Kind, to the computer's memory. Waits for it. The front may write to the slot again then, which taken says with number
	HRESULT Carry(uint32_t slot, uint32_t kinds, ID3D12Fence* taken, uint64_t number) noexcept;
	// And from there to the textures, which are in COMMON before and behind it. On the card that makes the frames
	void Land(ID3D12GraphicsCommandList* list, uint32_t slot, uint32_t kinds) const noexcept;
	// The slot is free without having been read
	void Free(ID3D12Fence* taken, uint64_t number) noexcept;

	double Ms() const noexcept { return ms; } // for a picture's way to the computer's memory, lately
	uint64_t Bytes(uint32_t kinds) const noexcept;

private:
	struct Release
	{
		void operator()(void* p) const noexcept;
	};
	struct Lane
	{
		std::unique_ptr<void, Release> memory; // goes last
		Microsoft::WRL::ComPtr<ID3D12Heap> heaps[2];
		Texture from[kSlots], sent[kSlots], landed[kSlots], to[kSlots]; // the slot, the memory as both cards see it, and the texture on the other one
		D3D12_PLACED_SUBRESOURCE_FOOTPRINT layout{};
		uint64_t bytes = 0u;
		void Clear() noexcept;
	};
	void Stop() noexcept;
	bool Through() noexcept; // with the last copy
	HRESULT Open(Lane& lane, uint64_t each, uint32_t count) noexcept;

	Microsoft::WRL::ComPtr<ID3D12Device3> cards[2]; // the game's, the frames'
	Microsoft::WRL::ComPtr<ID3D12CommandQueue> queue;
	Microsoft::WRL::ComPtr<ID3D12CommandAllocator> allocator;
	Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> list;
	Microsoft::WRL::ComPtr<ID3D12Fence> fence;
	HANDLE event = nullptr;
	uint64_t copies = 0u, freed = 0u;
	ID3D12Fence* freedOf = nullptr; // the fence that freed counts for
	double ms = 0.0;
	bool on = false;
	Lane lanes[kKinds];
};

// The card for the frames, by the setting. Null: the game's. window: of the game, for the display that it is on
Microsoft::WRL::ComPtr<IDXGIAdapter1> CardForFrames(IDXGIFactory1* factory, LUID game, HWND window, FramesOn wanted) noexcept;

} // namespace xemfg_standalone
