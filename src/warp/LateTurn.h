#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Frame Warp's turn, from the mouse as it is when the graphics card gets to the frame. A frame's turn is worked out while its list is recorded, and the
// list may then wait behind other work (QueueWait.h says how long): this much of the mouse's way is missing in it. Here the constants aren't in the list.
// They are in memory that the processor goes on writing, a thread puts newer ones there until the graphics card is through with the list, and right
// before the pass that turns the frame the list takes the newest ones (shaders/LateTurn.hlsl).
//
// Each time all of them go into a cell that isn't in use, and only then its number is told. So the graphics card never finds one that is half written:
// it would have to take as long to read a cell as the processor takes for kCells - 1 more of them, several ms.
//
// AMDNR's Frame Warp and ORBITA's reprojection have the mouse read this late. Only the idea is theirs, there is no code of either here.

#include "../standalone/Dx12.h"
#include "../StackRoom.h"
#include "WarpPolicy.h"

#include <Windows.h>
#include <d3d12.h>
#include <emmintrin.h>
#include <wrl/client.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>

#include "XemfgLateTurn.h"

namespace xemfg_warp
{

class LateTurn
{
public:
	static constexpr uint32_t kSlots = 8u, kCells = 16u, kMost = 192u; // lists that the graphics card may have at once, and the bytes that a pass can go by
	struct Cell
	{
		uint8_t constants[kMost];
		float right, down; // the turn that they are for
		uint32_t number, unused;
		int64_t at; // when that was worked out
		uint8_t rest[40];
	};
	static_assert(sizeof(Cell) == 256u && D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT == 256);

	// again: works the turn out anew and has it Put(). It comes on a thread of its own. It must not wait for a lock that is held while Leave() is called
	explicit LateTurn(std::function<void()> again) noexcept : again(std::move(again)) {}
	LateTurn(const LateTurn&) = delete;
	LateTurn& operator=(const LateTurn&) = delete;
	~LateTurn() { Leave(); }

	bool Made() const noexcept { return pso != nullptr; }
	HRESULT Make(ID3D12Device* device) noexcept
	{
		D3D12_ROOT_PARAMETER params[2]{};
		params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
		params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
		// Of the first version, for which what is in the memory may change while a list runs
		const D3D12_ROOT_SIGNATURE_DESC desc{ 2u, params, 0u, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE };
		Microsoft::WRL::ComPtr<ID3DBlob> blob, error;
		HRESULT hr = D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &error);
		if (SUCCEEDED(hr)) hr = device->CreateRootSignature(0u, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(root.ReleaseAndGetAddressOf()));
		using xemfg_standalone::BufferDesc;
		using xemfg_standalone::MakeResource;
		if (SUCCEEDED(hr)) hr = MakeResource(device, BufferDesc(uint64_t{ kSlots } * kSlot, D3D12_RESOURCE_FLAG_NONE), D3D12_HEAP_TYPE_UPLOAD, D3D12_HEAP_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, cells);
		if (SUCCEEDED(hr)) hr = MakeResource(device, BufferDesc(uint64_t{ kSlots } * sizeof(Cell), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, taken);
		if (SUCCEEDED(hr)) hr = MakeResource(device, BufferDesc(uint64_t{ kSlots } * sizeof(Cell), D3D12_RESOURCE_FLAG_NONE), D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, back);
		if (SUCCEEDED(hr)) hr = cells->Map(0u, nullptr, reinterpret_cast<void**>(&writes));
		if (SUCCEEDED(hr)) hr = back->Map(0u, nullptr, reinterpret_cast<void**>(const_cast<Cell**>(&took)));
		D3D12_COMPUTE_PIPELINE_STATE_DESC p{};
		p.pRootSignature = root.Get();
		p.CS = { g_XemfgLateTurn, sizeof(g_XemfgLateTurn) };
		if (SUCCEEDED(hr)) hr = stack_room::ComputePipeline(device, &p, IID_PPV_ARGS(pso.ReleaseAndGetAddressOf()));
		if (FAILED(hr))
			Leave();
		for (Sent& s : sent)
			s = {};
		times = {};
		usual.store(-1.0f, std::memory_order_relaxed);
		most.store(-1.0f, std::memory_order_relaxed);
		return hr;
	}
	// The thread ends, and all of it is let go of. passed: the graphics card is through with every list. Else what it may still use is left to it
	void Leave(bool passed = true) noexcept
	{
		if (thread.joinable())
		{
			{
				const std::lock_guard lock(work);
				quits = true;
			}
			Rest();
			wake.notify_one();
			thread.join();
			quits = false;
			fence.Reset();
		}
		writes = nullptr;
		took = nullptr;
		const auto drop = [passed](auto& of) { passed ? (void)of.Reset() : (void)of.Detach(); };
		drop(pso), drop(root), drop(cells), drop(taken), drop(back);
	}

	// Into the list, right before the pass that turns the frame: where that one finds its constants, for a root CBV. It takes the compute pipeline's root
	// signature. slot: under kSlots, and the graphics card is through with it. bytes: up to kMost
	D3D12_GPU_VIRTUAL_ADDRESS Take(ID3D12GraphicsCommandList* list, uint32_t slot, const void* constants, uint32_t bytes, const Turn& turn, int64_t now) noexcept
	{
		at = slot;
		Put(constants, bytes, turn, now);
		sent[slot] = { now, 0u };
		list->SetComputeRootSignature(root.Get());
		list->SetPipelineState(pso.Get());
		list->SetComputeRootShaderResourceView(0u, cells->GetGPUVirtualAddress() + uint64_t{ slot } * kSlot);
		const D3D12_GPU_VIRTUAL_ADDRESS to = taken->GetGPUVirtualAddress() + uint64_t{ slot } * sizeof(Cell);
		list->SetComputeRootUnorderedAccessView(1u, to);
		list->Dispatch(1u, 1u, 1u); // a buffer is in the state that it's used in first, and in COMMON again behind the list
		const D3D12_RESOURCE_BARRIER b = xemfg_standalone::Transition(taken.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER | D3D12_RESOURCE_STATE_COPY_SOURCE);
		list->ResourceBarrier(1u, &b);
		list->CopyBufferRegion(back.Get(), uint64_t{ slot } * sizeof(Cell), taken.Get(), uint64_t{ slot } * sizeof(Cell), sizeof(Cell));
		return to;
	}
	// Newer ones for the list that Take() was called for last. Not at the same time as another call but Follow()'s thread
	void Put(const void* constants, uint32_t bytes, const Turn& turn, int64_t now) noexcept
	{
		Cell c{};
		std::memcpy(c.constants, constants, bytes);
		c.right = static_cast<float>(turn.right);
		c.down = static_cast<float>(turn.down);
		c.number = ++number;
		c.at = now;
		uint8_t* const to = writes + size_t{ at } * kSlot;
		std::memcpy(to + sizeof(Cell) * (1u + number % kCells), &c, sizeof(c));
		_mm_sfence(); // the processor gathers what goes to this memory, and hands it over in any order
		*reinterpret_cast<volatile uint32_t*>(to) = number;
		_mm_sfence();
	}

	// Right after the list was sent: `again` is called about every half a millisecond until the fence has this value, or Rest()
	void Follow(ID3D12Fence* of, uint64_t value) noexcept
	{
		sent[at].through = value;
		try
		{
			if (!thread.joinable())
				thread = std::thread([this] { Run(); });
		}
		catch (const std::system_error&)
		{
			return; // then it is the turn from when the list was recorded, as without this
		}
		{
			const std::lock_guard lock(work);
			fence = of;
			until = value;
			follows = job.fetch_add(1u, std::memory_order_acq_rel) + 1u; // so a Rest() that comes before the thread wakes counts as well
		}
		wake.notify_one();
	}
	// Nothing more comes for that list
	void Rest() noexcept { job.fetch_add(1u, std::memory_order_release); }

	// done: what the fence has by now
	void Read(uint64_t done) noexcept
	{
		LARGE_INTEGER second{};
		QueryPerformanceFrequency(&second);
		for (uint32_t i = 0u; took && i < kSlots; ++i)
		{
			if (sent[i].through == 0u || sent[i].through > done)
				continue;
			times.Add(static_cast<double>(took[i].at - sent[i].at) * 1000.0 / static_cast<double>(second.QuadPart));
			sent[i].through = 0u;
		}
		usual.store(static_cast<float>(times.Usual()), std::memory_order_relaxed);
		most.store(static_cast<float>(times.Most()), std::memory_order_relaxed);
	}
	// What the list of a slot took. Only once the graphics card is through with it
	const Cell& Took(uint32_t slot) const noexcept { return took[slot]; }

	// How much newer the turn is than the one when the list was recorded, in ms, for any thread. Below 0 while it isn't known
	double Usual() const noexcept { return usual.load(std::memory_order_relaxed); }
	double Most() const noexcept { return most.load(std::memory_order_relaxed); } // one time in ten it is at least this

private:
	static constexpr uint32_t kSlot = sizeof(Cell) * (1u + kCells); // the newest cell's number, and the cells

	void Run() noexcept
	{
		SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
		const HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
		const auto moment = [timer]() noexcept {
			LARGE_INTEGER due{};
			due.QuadPart = -5000; // of 100 ns
			if (!timer || !SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE) || WaitForSingleObject(timer, 20u) != WAIT_OBJECT_0)
				Sleep(1u);
		};
		std::unique_lock lock(work);
		for (;;)
		{
			wake.wait(lock, [this] { return quits || fence; });
			if (quits)
				break;
			const Microsoft::WRL::ComPtr<ID3D12Fence> of = std::move(fence);
			fence.Reset();
			const uint64_t value = until, mine = follows;
			lock.unlock();
			const auto goes = [&]() noexcept { return job.load(std::memory_order_acquire) == mine && of->GetCompletedValue() < value; }; // a lost device has the greatest one
			while (goes())
			{
				moment();
				if (goes())
					again();
			}
			lock.lock();
		}
		if (timer)
			CloseHandle(timer);
	}

	struct Sent
	{
		int64_t at = 0;
		uint64_t through = 0u;
	};
	std::function<void()> again;
	Microsoft::WRL::ComPtr<ID3D12RootSignature> root;
	Microsoft::WRL::ComPtr<ID3D12PipelineState> pso;
	Microsoft::WRL::ComPtr<ID3D12Resource> cells, taken, back; // written by the processor, read by the pass, read by the processor
	uint8_t* writes = nullptr;
	const Cell* took = nullptr;
	uint32_t at = 0u, number = 0u; // the slot, and of the last cell in any
	Sent sent[kSlots]{};
	WaitTimes times;
	std::atomic<float> usual{ -1.0f }, most{ -1.0f };

	std::thread thread;
	std::mutex work;
	std::condition_variable wake;
	Microsoft::WRL::ComPtr<ID3D12Fence> fence; // these are what the thread does next
	uint64_t until = 0u, follows = 0u;
	bool quits = false;
	std::atomic<uint64_t> job{ 0u };
};

} // namespace xemfg_warp
