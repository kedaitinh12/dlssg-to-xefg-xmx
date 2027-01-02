#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// What a picture takes on this graphics card, by how it's made. NVIDIA's driver is said to take three times the memory for one that can be drawn to and
// has a format that a display takes (8 or 10 bits a color), and once for the same one in a heap of the program's own: Pint's placed.rs, by way of
// nv_placed_rt, both GPL-3.0-or-later. Tequila 2.0.0-rc1 has looked at an
// RTX 4080 with driver 621.14: there is nothing to save. So the host looks before it goes by that, and the log has what it saw.

#include "Dx12.h"

#include <dxgi1_4.h>

#include <algorithm>
#include <array>
#include <cstdint>

namespace xemfg_standalone
{

struct TargetMemory
{
	uint64_t asked = 0u;                              // what Direct3D says that one takes
	uint64_t plain = 0u, target = 0u, heap = 0u;      // bytes more in use with one that is only read, one that is drawn to, and that one in its own heap
	uint64_t shared = 0u, sharedTarget = 0u;          // the first two, for another device to open
	bool seen = false;
};

// Whether to take the one over the other: half a picture less is more than what Windows rounds and what the game takes meanwhile
inline constexpr bool LessMemory(uint64_t one, uint64_t other, uint64_t asked) noexcept { return asked != 0u && one != 0u && one + asked / 2u <= other; }

inline bool ForDisplays(DXGI_FORMAT f) noexcept
{
	return f == DXGI_FORMAT_R10G10B10A2_UNORM || f == DXGI_FORMAT_R8G8B8A8_UNORM || f == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB || f == DXGI_FORMAT_B8G8R8A8_UNORM ||
		f == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB || f == DXGI_FORMAT_B8G8R8X8_UNORM;
}

inline constexpr GUID kTargetsHeap = { 0x5d0c5c1bu, 0x7b0eu, 0x4e0bu, { 0x9cu, 0x55u, 0x2fu, 0x6bu, 0x6eu, 0x1au, 0x74u, 0xd3u } };

// A target in a heap of its own, which goes with it. It has nothing in it: the first list that draws to it discards or clears it before
inline HRESULT MakeTargetInHeap(ID3D12Device* device, const D3D12_RESOURCE_DESC& desc, D3D12_RESOURCE_STATES state, Microsoft::WRL::ComPtr<ID3D12Resource>& out) noexcept
{
	const D3D12_RESOURCE_ALLOCATION_INFO info = device->GetResourceAllocationInfo(0u, 1u, &desc);
	if (info.SizeInBytes == 0u || info.SizeInBytes == UINT64_MAX)
		return E_INVALIDARG;
	D3D12_HEAP_DESC h{};
	h.SizeInBytes = info.SizeInBytes;
	h.Alignment = info.Alignment;
	h.Properties.Type = D3D12_HEAP_TYPE_DEFAULT;
	h.Flags = D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES;
	Microsoft::WRL::ComPtr<ID3D12Heap> heap;
	HRESULT hr = device->CreateHeap(&h, IID_PPV_ARGS(&heap));
	if (SUCCEEDED(hr))
		hr = device->CreatePlacedResource(heap.Get(), 0u, &desc, state, nullptr, IID_PPV_ARGS(out.ReleaseAndGetAddressOf()));
	if (SUCCEEDED(hr) && FAILED(hr = out->SetPrivateDataInterface(kTargetsHeap, heap.Get())))
		out.Reset();
	return hr;
}

// heap: one in its own heap, if that can be made
inline HRESULT MakeTarget(ID3D12Device* device, const D3D12_RESOURCE_DESC& desc, D3D12_RESOURCE_STATES state, bool heap, Microsoft::WRL::ComPtr<ID3D12Resource>& out) noexcept
{
	if (heap && ForDisplays(desc.Format) && SUCCEEDED(MakeTargetInHeap(device, desc, state, out)))
		return S_OK;
	return MakeResource(device, desc, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_NONE, state, out);
}

// Makes one of each and asks Windows what is in use then, three times: what else the program takes meanwhile is in some of them
inline TargetMemory SeeTargets(ID3D12Device* device, IDXGIAdapter3* adapter, uint32_t width, uint32_t height, DXGI_FORMAT format) noexcept
{
	TargetMemory seen;
	const auto inUse = [&]() -> int64_t {
		DXGI_QUERY_VIDEO_MEMORY_INFO info{};
		return SUCCEEDED(adapter->QueryVideoMemoryInfo(0u, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info)) ? static_cast<int64_t>(info.CurrentUsage) : -1;
	};
	const D3D12_RESOURCE_DESC read = TextureDesc(width, height, format, D3D12_RESOURCE_FLAG_NONE), drawn = TextureDesc(width, height, format, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
	const D3D12_RESOURCE_DESC open = TextureDesc(width, height, format, D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS),
		openDrawn = TextureDesc(width, height, format, D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
	seen.asked = device->GetResourceAllocationInfo(0u, 1u, &drawn).SizeInBytes;
	const auto one = [&](const auto& make) noexcept -> uint64_t {
		std::array<int64_t, 3> took{};
		for (int64_t& t : took)
		{
			Microsoft::WRL::ComPtr<ID3D12Resource> r;
			const int64_t before = inUse();
			if (before < 0 || FAILED(make(r)))
				return 0u;
			t = inUse() - before;
		}
		std::sort(took.begin(), took.end());
		return took[1] > 0 ? static_cast<uint64_t>(took[1]) : 0u;
	};
	const auto committed = [&](const D3D12_RESOURCE_DESC& d, D3D12_HEAP_FLAGS flags) {
		return one([&](Microsoft::WRL::ComPtr<ID3D12Resource>& r) { return MakeResource(device, d, D3D12_HEAP_TYPE_DEFAULT, flags, D3D12_RESOURCE_STATE_COMMON, r); });
	};
	seen.plain = committed(read, D3D12_HEAP_FLAG_NONE);
	seen.target = committed(drawn, D3D12_HEAP_FLAG_NONE);
	seen.heap = one([&](Microsoft::WRL::ComPtr<ID3D12Resource>& r) { return MakeTargetInHeap(device, drawn, D3D12_RESOURCE_STATE_COMMON, r); });
	seen.shared = committed(open, D3D12_HEAP_FLAG_SHARED);
	seen.sharedTarget = committed(openDrawn, D3D12_HEAP_FLAG_SHARED);
	seen.seen = seen.target != 0u;
	return seen;
}

} // namespace xemfg_standalone
