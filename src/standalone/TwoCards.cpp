// SPDX-License-Identifier: GPL-3.0-or-later
#include "TwoCards.h"

#include "Dx12.h"

#include <algorithm>
#include <utility>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace xemfg_standalone
{
namespace
{
constexpr uint64_t kPage = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT; // 64 KB, also where VirtualAlloc's memory begins
constexpr DWORD kCopyTimeoutMs = 2000u;

uint64_t Number(LUID l) noexcept { return static_cast<uint64_t>(static_cast<uint32_t>(l.HighPart)) << 32 | l.LowPart; }

int64_t Ticks() noexcept
{
	LARGE_INTEGER t{};
	QueryPerformanceCounter(&t);
	return t.QuadPart;
}

// The card that the window's display is connected to, 0 when Windows doesn't say. Not by DXGI's outputs: in a game that asks for the faster card they are all that one's
uint64_t DisplaysCard(HWND window) noexcept
{
	try
	{
		MONITORINFOEXW info{};
		info.cbSize = sizeof(info);
		if (!GetMonitorInfoW(MonitorFromWindow(window, MONITOR_DEFAULTTONEAREST), &info))
			return 0u;
		UINT32 paths = 0u, modes = 0u;
		if (GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &paths, &modes) != ERROR_SUCCESS)
			return 0u;
		std::vector<DISPLAYCONFIG_PATH_INFO> path(paths);
		std::vector<DISPLAYCONFIG_MODE_INFO> mode(modes);
		if (QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &paths, path.data(), &modes, mode.data(), nullptr) != ERROR_SUCCESS)
			return 0u;
		for (UINT32 i = 0u; i < paths; ++i)
		{
			DISPLAYCONFIG_SOURCE_DEVICE_NAME name{};
			name.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME;
			name.header.size = sizeof(name);
			name.header.adapterId = path[i].sourceInfo.adapterId;
			name.header.id = path[i].sourceInfo.id;
			if (DisplayConfigGetDeviceInfo(&name.header) == ERROR_SUCCESS && lstrcmpiW(name.viewGdiDeviceName, info.szDevice) == 0)
				return Number(path[i].targetInfo.adapterId);
		}
	}
	catch (...)
	{
	}
	return 0u;
}
} // namespace

ComPtr<IDXGIAdapter1> CardForFrames(IDXGIFactory1* factory, LUID game, HWND window, FramesOn wanted) noexcept
{
	if (wanted == FramesOn::Game)
		return nullptr;
	try
	{
		std::vector<CardHere> cards;
		std::vector<ComPtr<IDXGIAdapter1>> adapters;
		ComPtr<IDXGIAdapter1> a;
		for (UINT i = 0u; SUCCEEDED(factory->EnumAdapters1(i, a.ReleaseAndGetAddressOf())); ++i)
		{
			DXGI_ADAPTER_DESC1 d{};
			if (FAILED(a->GetDesc1(&d)))
				continue;
			cards.push_back({ Number(d.AdapterLuid), d.DedicatedVideoMemory, (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0u });
			adapters.push_back(a);
		}
		const size_t at = ChooseCard(cards.data(), cards.size(), Number(game), DisplaysCard(window), wanted);
		return at == kGamesCard ? nullptr : adapters[at];
	}
	catch (...)
	{
		return nullptr;
	}
}

void TwoCards::Release::operator()(void* p) const noexcept { VirtualFree(p, 0, MEM_RELEASE); }

// The memory goes when nothing is in it any more
void TwoCards::Lane::Clear() noexcept
{
	for (uint32_t i = 0u; i < kSlots; ++i)
		for (Texture* const t : { &from[i], &sent[i], &landed[i], &to[i] })
			t->Reset();
	heaps[0].Reset();
	heaps[1].Reset();
	memory.reset();
	bytes = 0u;
}

HRESULT TwoCards::Open(Lane& lane, uint64_t each, uint32_t count) noexcept
{
	each = (each + kPage - 1u) / kPage * kPage;
	lane.memory.reset(VirtualAlloc(nullptr, static_cast<SIZE_T>(each * count), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
	if (!lane.memory)
		return E_OUTOFMEMORY;
	for (uint32_t card = 0u; card < 2u; ++card)
	{
		HRESULT hr = cards[card]->OpenExistingHeapFromAddress(lane.memory.get(), IID_PPV_ARGS(lane.heaps[card].ReleaseAndGetAddressOf()));
		const D3D12_RESOURCE_DESC d = BufferDesc(each, D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER);
		for (uint32_t i = 0u; i < count && SUCCEEDED(hr); ++i)
			hr = cards[card]->CreatePlacedResource(lane.heaps[card].Get(), each * i, &d, D3D12_RESOURCE_STATE_COMMON, nullptr,
				IID_PPV_ARGS((card ? lane.landed : lane.sent)[i].ReleaseAndGetAddressOf()));
		if (FAILED(hr))
			return hr;
	}
	return S_OK;
}

HRESULT TwoCards::Start(ID3D12Device* game, ID3D12Device* frames) noexcept
{
	HRESULT hr = S_OK;
	for (uint32_t card = 0u; card < 2u; ++card)
	{
		ID3D12Device* const d = card ? frames : game;
		D3D12_FEATURE_DATA_EXISTING_HEAPS heaps{};
		if (FAILED(hr = d->QueryInterface(IID_PPV_ARGS(cards[card].ReleaseAndGetAddressOf()))))
			return hr;
		if (FAILED(d->CheckFeatureSupport(D3D12_FEATURE_EXISTING_HEAPS, &heaps, sizeof(heaps))) || !heaps.Supported)
			return DXGI_ERROR_UNSUPPORTED;
	}
	D3D12_COMMAND_QUEUE_DESC q{};
	q.Type = D3D12_COMMAND_LIST_TYPE_COPY;
	q.Priority = D3D12_COMMAND_QUEUE_PRIORITY_HIGH;
	if (FAILED(hr = game->CreateCommandQueue(&q, IID_PPV_ARGS(&queue))) || FAILED(hr = game->CreateCommandAllocator(q.Type, IID_PPV_ARGS(&allocator))) ||
		FAILED(hr = game->CreateCommandList(0, q.Type, allocator.Get(), nullptr, IID_PPV_ARGS(&list))) || FAILED(hr = list->Close()) ||
		FAILED(hr = game->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))))
		return hr;
	queue->SetName(L"XeMFG standalone, to the other card");
	event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
	if (!event)
		return HRESULT_FROM_WIN32(GetLastError());
	Lane one; // a driver can say that it can and not do it
	if (FAILED(hr = Open(one, kPage, 1u)))
		return hr;
	on = true;
	return S_OK;
}

bool TwoCards::Through() noexcept
{
	if (!fence || fence->GetCompletedValue() >= copies)
		return true;
	ResetEvent(event);
	if (SUCCEEDED(fence->SetEventOnCompletion(copies, event)))
		WaitForSingleObject(event, kCopyTimeoutMs);
	return fence->GetCompletedValue() >= copies;
}

void TwoCards::Stop() noexcept
{
	const bool through = Through();
	on = false;
	for (Lane& lane : lanes)
		if (!through)
			(void)lane.memory.release(); // a card that hangs may still write to it
	if (event)
		CloseHandle(event);
	event = nullptr;
}

HRESULT TwoCards::Take(Kind kind, Texture (&slots)[kSlots]) noexcept
{
	if (!Through())
		return DXGI_ERROR_DEVICE_HUNG;
	Lane& lane = lanes[kind];
	lane.Clear();
	if (!slots[0])
		return S_OK;
	D3D12_RESOURCE_DESC d = slots[0]->GetDesc();
	uint64_t total = 0u;
	cards[0]->GetCopyableFootprints(&d, 0, 1, 0, &lane.layout, nullptr, nullptr, &total);
	if (total == 0u || total == UINT64_MAX)
		return E_INVALIDARG;
	lane.bytes = total;
	HRESULT hr = Open(lane, total, kSlots);
	d = TextureDesc(static_cast<uint32_t>(d.Width), d.Height, d.Format, D3D12_RESOURCE_FLAG_NONE);
	for (uint32_t i = 0u; i < kSlots && SUCCEEDED(hr); ++i)
		hr = MakeResource(cards[1].Get(), d, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, lane.to[i]);
	if (FAILED(hr))
	{
		lane.Clear();
		return hr;
	}
	for (uint32_t i = 0u; i < kSlots; ++i)
	{
		lane.from[i] = std::move(slots[i]);
		slots[i] = lane.to[i];
	}
	return S_OK;
}

HRESULT TwoCards::Carry(uint32_t slot, uint32_t kinds, ID3D12Fence* taken, uint64_t number) noexcept
{
	const int64_t began = Ticks();
	HRESULT hr = Through() ? S_OK : DXGI_ERROR_DEVICE_HUNG;
	if (FAILED(hr) || FAILED(hr = allocator->Reset()) || FAILED(hr = list->Reset(allocator.Get(), nullptr)))
		return hr;
	for (uint32_t k = 0u; k < kKinds; ++k)
	{
		const Lane& lane = lanes[k];
		if ((kinds >> k & 1u) == 0u || !lane.memory || !lane.from[slot])
			continue;
		D3D12_TEXTURE_COPY_LOCATION from{}, to{};
		from.pResource = lane.from[slot].Get();
		from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
		to.pResource = lane.sent[slot].Get();
		to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
		to.PlacedFootprint = lane.layout;
		list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
	}
	if (FAILED(hr = list->Close()))
		return hr;
	ID3D12CommandList* const all[] = { list.Get() };
	queue->ExecuteCommandLists(1, all);
	if (FAILED(hr = queue->Signal(fence.Get(), ++copies)))
		return hr;
	Free(taken, number);
	if (!Through())
		return DXGI_ERROR_DEVICE_HUNG;
	LARGE_INTEGER second{};
	QueryPerformanceFrequency(&second);
	const double now = static_cast<double>(Ticks() - began) * 1000.0 / static_cast<double>(second.QuadPart);
	ms = ms == 0.0 ? now : ms + (now - ms) * 0.05;
	return S_OK;
}

void TwoCards::Free(ID3D12Fence* taken, uint64_t number) noexcept
{
	if (freedOf != taken)
		freed = 0u;
	freedOf = taken;
	if (number <= freed)
		return;
	freed = number;
	queue->Signal(taken, number);
}

void TwoCards::Land(ID3D12GraphicsCommandList* l, uint32_t slot, uint32_t kinds) const noexcept
{
	for (uint32_t k = 0u; k < kKinds; ++k)
	{
		const Lane& lane = lanes[k];
		if ((kinds >> k & 1u) == 0u || !lane.memory)
			continue;
		auto b = Transition(lane.to[slot].Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
		l->ResourceBarrier(1, &b);
		D3D12_TEXTURE_COPY_LOCATION from{}, to{};
		from.pResource = lane.landed[slot].Get();
		from.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
		from.PlacedFootprint = lane.layout;
		to.pResource = lane.to[slot].Get();
		to.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
		l->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
		b = Transition(lane.to[slot].Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
		l->ResourceBarrier(1, &b);
	}
}

uint64_t TwoCards::Bytes(uint32_t kinds) const noexcept
{
	uint64_t n = 0u;
	for (uint32_t k = 0u; k < kKinds; ++k)
		n += (kinds >> k & 1u) != 0u ? lanes[k].bytes : 0u;
	return n;
}

} // namespace xemfg_standalone
