#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// How long a frame that Frame Warp turns waits before the graphics card begins with that: from ExecuteCommandLists to a timestamp in the list, right
// before the pass that turns it. The turn is worked out earlier, so this much of the mouse's way is missing in it, and about this much could be won by
// letting the graphics card read the mouse itself.

#include "WarpPolicy.h"

#include <d3d12.h>
#include <wrl/client.h>

#include <atomic>
#include <cstdint>

namespace xemfg_warp
{

class QueueWait
{
public:
	static constexpr uint32_t kSlots = 8u; // lists that the graphics card may have at once

	// Again for another device or queue. Without it nothing is measured
	void Make(ID3D12Device* device, ID3D12CommandQueue* of) noexcept
	{
		began = nullptr;
		for (List& l : sent)
			l = {};
		times = {};
		usual.store(-1.0f, std::memory_order_relaxed);
		most.store(-1.0f, std::memory_order_relaxed);
		D3D12_QUERY_HEAP_DESC h{};
		h.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
		h.Count = kSlots;
		D3D12_HEAP_PROPERTIES p{};
		p.Type = D3D12_HEAP_TYPE_READBACK;
		D3D12_RESOURCE_DESC d{};
		d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
		d.Width = kSlots * sizeof(uint64_t);
		d.Height = d.DepthOrArraySize = d.MipLevels = 1u;
		d.SampleDesc.Count = 1u;
		d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
		UINT64 rate = 0u;
		LARGE_INTEGER second{};
		QueryPerformanceFrequency(&second);
		if (!device || !of || FAILED(of->GetTimestampFrequency(&rate)) || rate == 0u || FAILED(device->CreateQueryHeap(&h, IID_PPV_ARGS(&heap))) ||
			FAILED(device->CreateCommittedResource(&p, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&buffer))) ||
			FAILED(buffer->Map(0u, nullptr, reinterpret_cast<void**>(const_cast<uint64_t**>(&began)))))
		{
			began = nullptr;
			return;
		}
		msPerTick = 1000.0 / static_cast<double>(rate);
		msPerCount = 1000.0 / static_cast<double>(second.QuadPart);
	}
	// Right before the pass that uses the turn. slot: under kSlots, and the graphics card is through with it
	void Begin(ID3D12GraphicsCommandList* list, uint32_t slot) noexcept
	{
		if (!began)
			return;
		list->EndQuery(heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, slot);
		list->ResolveQueryData(heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, slot, 1u, buffer.Get(), slot * sizeof(uint64_t));
	}
	// Right before ExecuteCommandLists. through: what the queue's fence has once the list is done
	void Sent(uint32_t slot, uint64_t through) noexcept
	{
		LARGE_INTEGER now{};
		QueryPerformanceCounter(&now);
		sent[slot] = { now.QuadPart, through };
	}
	// of: the queue. done: what its fence has by now
	void Read(ID3D12CommandQueue* of, uint64_t done) noexcept
	{
		if (!began)
			return;
		for (uint32_t i = 0u; i < kSlots; ++i)
		{
			if (sent[i].through == 0u || sent[i].through > done)
				continue;
			UINT64 there = 0u, here = 0u; // the same moment, by both clocks
			if (SUCCEEDED(of->GetClockCalibration(&there, &here)))
				times.Add(static_cast<double>(static_cast<int64_t>(here) - sent[i].at) * msPerCount - static_cast<double>(static_cast<int64_t>(there - began[i])) * msPerTick);
			sent[i].through = 0u;
		}
		usual.store(static_cast<float>(times.Usual()), std::memory_order_relaxed);
		most.store(static_cast<float>(times.Most()), std::memory_order_relaxed);
	}

	// In ms, for any thread. Below 0 while it isn't known
	double Usual() const noexcept { return usual.load(std::memory_order_relaxed); }
	double Most() const noexcept { return most.load(std::memory_order_relaxed); } // one time in ten it takes at least this

private:
	struct List
	{
		int64_t at = 0;
		uint64_t through = 0u;
	};
	Microsoft::WRL::ComPtr<ID3D12QueryHeap> heap;
	Microsoft::WRL::ComPtr<ID3D12Resource> buffer;
	const uint64_t* began = nullptr;
	List sent[kSlots]{};
	WaitTimes times;
	double msPerTick = 0.0, msPerCount = 0.0;
	std::atomic<float> usual{ -1.0f }, most{ -1.0f };
};

} // namespace xemfg_warp
