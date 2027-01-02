#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// A tiny piece of work for the graphics card behind each present, on NVIDIA's cards: one time stamp that nobody reads. With frames that are shown from a queue of its own on the card
// that the game draws with, every other one came up to 2 ms late there although it was done. The mGPU-Optiscaler-Plugin (Alan Horta, GPL-3.0, src/adapters/dxgi/frame_presenter.cpp)
// measured it with PresentMon on an RTX 3080: 1.0 to 1.5 ms off the beat without this, 0.3 to 0.4 ms with it. An empty list and a fence don't do it, and why this does isn't known.

#include <d3d12.h>
#include <wrl/client.h>

#include <array>
#include <cstdint>

namespace xemfg_standalone
{

class AfterPresent
{
public:
	static constexpr uint32_t kLists = 4u; // presents that the graphics card may have at once

	bool Make(ID3D12Device* device) noexcept
	{
		*this = {};
		const D3D12_QUERY_HEAP_DESC q{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 1u, 0u };
		if (FAILED(device->CreateQueryHeap(&q, IID_PPV_ARGS(&stamp))))
			return false;
		for (One& one : all)
		{
			if (FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&one.allocator))) ||
				FAILED(device->CreateCommandList(0u, D3D12_COMMAND_LIST_TYPE_DIRECT, one.allocator.Get(), nullptr, IID_PPV_ARGS(&one.list))))
				return false;
			one.list->EndQuery(stamp.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0u);
			if (FAILED(one.list->Close()))
				return false;
		}
		return made = true;
	}
	// Right behind Present, before the signal that says that the present is through. turn: of the presents, where the one kLists before has been waited for
	void Send(ID3D12CommandQueue* queue, uint64_t turn) noexcept
	{
		if (!made)
			return;
		ID3D12CommandList* const lists[] = { all[turn % kLists].list.Get() };
		queue->ExecuteCommandLists(1u, lists);
	}
	bool On() const noexcept { return made; }

private:
	struct One
	{
		Microsoft::WRL::ComPtr<ID3D12CommandAllocator> allocator;
		Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> list;
	};
	Microsoft::WRL::ComPtr<ID3D12QueryHeap> stamp;
	std::array<One, kLists> all;
	bool made = false;
};

} // namespace xemfg_standalone
