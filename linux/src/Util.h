#pragma once

#include "Platform.h"

#include <algorithm>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

// Keeps objects a recorded command list may still use alive for a while, Collect is called once per evaluation.
// ponytail: counts evaluations instead of waiting on a fence, enough for the usual 2-3 frames in flight at 6x. An object
// added with a way to tell that the GPU is done with it (GpuProgress) also waits for that, up to a limit: a recorded list
// may never be executed
namespace DeferredDestroy
{
	constexpr uint64_t Delay = 32;
	constexpr ULONGLONG LimitMs = 10000;
	// Everything goes at once at shutdown, after which the caller may destroy the device: this long for the GPU first
	constexpr ULONGLONG ShutdownLimitMs = 1000;

	struct Entry
	{
		uint64_t destroyAt;
		std::shared_ptr<void> object;
		std::function<bool()> done; // empty: goes by the evaluations alone
		bool tracked;               // done knows how far the GPU is, it's enough by itself
		ULONGLONG limit;
	};

	inline std::mutex mutex;
	// Held by CollectWithoutEvaluations while it destroys something, and by who is about to destroy what that stands on. Shared by
	// the evaluations: a D3D12OnVk device takes one thread at a time
	inline std::shared_mutex destroying;
	// Leaked on purpose: destroying XeFG contexts from our static destructors at process exit would call into a
	// libxess_fg.dll that may already be torn down
	inline std::vector<Entry>& entries = *new std::vector<Entry>;
	inline uint64_t evaluations = 0;
	// For what an evaluation on this thread adds
	inline thread_local std::function<bool()> currentDone;
	inline thread_local bool currentTracked = false;

	inline void Add(std::shared_ptr<void> object, std::function<bool()> done = currentDone, bool tracked = currentTracked)
	{
		std::scoped_lock lock(mutex);
		entries.push_back({ evaluations + Delay, std::move(object), std::move(done), tracked, GetTickCount64() + LimitMs });
	}

	inline void Collect(bool all = false)
	{
		std::vector<Entry> due;
		std::unique_lock wait(destroying, std::defer_lock);
		if (all)
			wait.lock();
		{
			std::scoped_lock lock(mutex);
			evaluations++;
			auto split = std::partition(entries.begin(), entries.end(),
				[all, now = GetTickCount64()](const Entry& e)
				{ return !all && (e.destroyAt > evaluations || (e.done && now < e.limit && !e.done())); });
			due.assign(std::make_move_iterator(split), std::make_move_iterator(entries.end()));
			entries.erase(split, entries.end());
		}

		const auto pending = [](const Entry& e) { return e.done && !e.done(); };
		for (const ULONGLONG end = GetTickCount64() + ShutdownLimitMs; all && GetTickCount64() < end &&
			std::ranges::any_of(due, pending);)
			Sleep(1);
		// Destroyed here, outside the lock
	}

} // namespace DeferredDestroy

inline void Barrier(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* resource, D3D12_RESOURCE_STATES before,
	D3D12_RESOURCE_STATES after)
{
	if (before == after)
		return;

	D3D12_RESOURCE_BARRIER barrier{};
	barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
	barrier.Transition.pResource = resource;
	barrier.Transition.StateBefore = before;
	barrier.Transition.StateAfter = after;
	barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
	cmdList->ResourceBarrier(1, &barrier);
}

// Both resources are back in their states afterwards
inline void Copy(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* destination, D3D12_RESOURCE_STATES destinationState,
	ID3D12Resource* source, D3D12_RESOURCE_STATES sourceState)
{
	Barrier(cmdList, destination, destinationState, D3D12_RESOURCE_STATE_COPY_DEST);
	Barrier(cmdList, source, sourceState, D3D12_RESOURCE_STATE_COPY_SOURCE);
	cmdList->CopyResource(destination, source);
	Barrier(cmdList, destination, D3D12_RESOURCE_STATE_COPY_DEST, destinationState);
	Barrier(cmdList, source, D3D12_RESOURCE_STATE_COPY_SOURCE, sourceState);
}

// The same for a part of them, at the same place in both
inline void CopyRegion(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* destination, D3D12_RESOURCE_STATES destinationState,
	ID3D12Resource* source, D3D12_RESOURCE_STATES sourceState, const D3D12_BOX& box)
{
	const D3D12_TEXTURE_COPY_LOCATION to{ destination, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
	const D3D12_TEXTURE_COPY_LOCATION from{ source, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
	Barrier(cmdList, destination, destinationState, D3D12_RESOURCE_STATE_COPY_DEST);
	Barrier(cmdList, source, sourceState, D3D12_RESOURCE_STATE_COPY_SOURCE);
	cmdList->CopyTextureRegion(&to, box.left, box.top, 0, &from, &box);
	Barrier(cmdList, destination, D3D12_RESOURCE_STATE_COPY_DEST, destinationState);
	Barrier(cmdList, source, D3D12_RESOURCE_STATE_COPY_SOURCE, sourceState);
}

// Typed formats for views on typeless or depth resources. 8-bit sRGB maps to UNORM, typed UAVs can't be sRGB
inline DXGI_FORMAT TypedFormat(DXGI_FORMAT format)
{
	switch (format)
	{
	case DXGI_FORMAT_R8G8B8A8_TYPELESS:
	case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
		return DXGI_FORMAT_R8G8B8A8_UNORM;
	case DXGI_FORMAT_B8G8R8A8_TYPELESS:
	case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
		return DXGI_FORMAT_B8G8R8A8_UNORM;
	case DXGI_FORMAT_R10G10B10A2_TYPELESS:
		return DXGI_FORMAT_R10G10B10A2_UNORM;
	case DXGI_FORMAT_R16G16B16A16_TYPELESS:
		return DXGI_FORMAT_R16G16B16A16_FLOAT;
	case DXGI_FORMAT_R16G16_TYPELESS:
		return DXGI_FORMAT_R16G16_FLOAT;
	case DXGI_FORMAT_R32G32_TYPELESS:
		return DXGI_FORMAT_R32G32_FLOAT;
	case DXGI_FORMAT_R32_TYPELESS:
	case DXGI_FORMAT_D32_FLOAT:
		return DXGI_FORMAT_R32_FLOAT;
	case DXGI_FORMAT_R16_TYPELESS:
	case DXGI_FORMAT_D16_UNORM:
		return DXGI_FORMAT_R16_UNORM;
	default:
		return format;
	}
}
