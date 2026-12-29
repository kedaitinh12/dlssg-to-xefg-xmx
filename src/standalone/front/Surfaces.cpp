// SPDX-License-Identifier: GPL-3.0-or-later
#include "Surfaces.h"

#include "Front.h"
#include "SceneParts.h"

#include "scene_feed/surfaces_hook.h"

#include <d3d11_4.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cwchar>
#include <iterator>
#include <mutex>
#include <utility>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace xemfg_standalone::surfaces
{
namespace
{
constexpr uint32_t kTurnsHere = 3u; // Direct3D 11: what one is drawn into while the ones before are read
constexpr uint64_t kWantedMs = 5000u, kKnownMs = 6000u, kParkedMs = 5000u; // a loading game may take seconds from one picture to the next

std::atomic<bool> gOn{ false };
std::atomic<uint64_t> gUntil{ 0u }; // GetTickCount64(): so long they're wanted
std::atomic<uint32_t> gWidth{ 0u }, gHeight{ 0u };

std::mutex gMutex; // all below

// ---- Which textures they are
bool Normals(DXGI_FORMAT f) noexcept { return f == DXGI_FORMAT_R10G10B10A2_UNORM || f == DXGI_FORMAT_R10G10B10A2_TYPELESS; }
DXGI_FORMAT Material(DXGI_FORMAT f) noexcept // what a copy of it is, with the same channels in the same places
{
	switch (f)
	{
	case DXGI_FORMAT_B8G8R8A8_UNORM:
	case DXGI_FORMAT_B8G8R8A8_TYPELESS:
	case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: return DXGI_FORMAT_B8G8R8A8_UNORM;
	case DXGI_FORMAT_R8G8B8A8_UNORM:
	case DXGI_FORMAT_R8G8B8A8_TYPELESS:
	case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: return DXGI_FORMAT_R8G8B8A8_UNORM;
	default: return DXGI_FORMAT_UNKNOWN;
	}
}
// The game's textures may be larger than the picture, but one that is much larger is of another view
bool Fits(uint64_t width, uint32_t height) noexcept
{
	const uint32_t w = gWidth.load(std::memory_order_relaxed), h = gHeight.load(std::memory_order_relaxed);
	return w != 0u && width >= w && height >= h && width <= uint64_t{ w } * 2u && height <= h * 2u;
}
bool Wanted() noexcept { return gOn.load(std::memory_order_relaxed) && GetTickCount64() < gUntil.load(std::memory_order_relaxed); }

struct Copy
{
	ComPtr<ID3D12Resource> texture;
	uint64_t width = 0u;
	uint32_t height = 0u;
	DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
	bool fresh = false;
	bool Is(uint64_t w, uint32_t h, DXGI_FORMAT f) const noexcept { return texture && width == w && height == h && format == f; }
};
// This and all below that has something of Direct3D is never let go of when the process ends (see gCopier11 in DxgiFront.cpp)
auto& gParked = *new std::vector<std::pair<ComPtr<IUnknown>, uint64_t>>; // the graphics card may still be at them
void Park(ComPtr<IUnknown> old) noexcept
{
	const uint64_t now = GetTickCount64();
	std::erase_if(gParked, [&](const auto& p) { return now - p.second > kParkedMs; });
	if (old)
		gParked.emplace_back(std::move(old), now);
}

// ---- Direct3D 12: on the game's own list, when it turns them from something to draw into into something to read
struct Pair
{
	ID3D12Resource* part[2]{}; // only compared
	uint64_t at = 0u;
};
Pair gPairs[6];
auto& gCopies = *new std::array<Copy, 2>; // the normals, the material
constexpr auto kRests = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

void Bound12(ID3D12Resource* const* targets, uint32_t count) noexcept
{
	if (count < 4u || !targets[1] || !targets[2] || !Wanted())
		return;
	const uint64_t now = GetTickCount64();
	std::scoped_lock lock(gMutex);
	Pair* oldest = gPairs;
	for (Pair& p : gPairs)
	{
		if (p.part[0] == targets[1] && p.part[1] == targets[2])
		{
			p.at = now;
			return;
		}
		if (p.at < oldest->at)
			oldest = &p;
	}
	const D3D12_RESOURCE_DESC n = targets[1]->GetDesc(), m = targets[2]->GetDesc();
	if (!Normals(n.Format) || Material(m.Format) == DXGI_FORMAT_UNKNOWN || n.Width != m.Width || n.Height != m.Height || n.SampleDesc.Count != 1u || m.SampleDesc.Count != 1u ||
		!Fits(n.Width, n.Height))
		return;
	*oldest = { { targets[1], targets[2] }, now };
}

void Copy12(ID3D12GraphicsCommandList* list, ID3D12Resource* from, int part, D3D12_RESOURCE_STATES state) noexcept
{
	const D3D12_RESOURCE_DESC d = from->GetDesc();
	const DXGI_FORMAT format = part == 0 ? (Normals(d.Format) ? DXGI_FORMAT_R10G10B10A2_UNORM : DXGI_FORMAT_UNKNOWN) : Material(d.Format);
	if (format == DXGI_FORMAT_UNKNOWN || !Fits(d.Width, d.Height) || d.SampleDesc.Count != 1u) // the address may be another texture's by now
		return;
	Copy& to = gCopies[part];
	if (!to.Is(d.Width, d.Height, format))
	{
		Park(to.texture);
		to = { nullptr, d.Width, d.Height, format, false };
		ComPtr<ID3D12Device> device;
		D3D12_HEAP_PROPERTIES heap{};
		heap.Type = D3D12_HEAP_TYPE_DEFAULT;
		D3D12_RESOURCE_DESC own{};
		own.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
		own.Width = d.Width;
		own.Height = d.Height;
		own.DepthOrArraySize = own.MipLevels = 1u;
		own.Format = format;
		own.SampleDesc.Count = 1u;
		if (FAILED(from->GetDevice(IID_PPV_ARGS(&device))) || FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &own, kRests, nullptr, IID_PPV_ARGS(&to.texture))))
		{
			to.texture.Reset();
			return;
		}
		to.texture->SetName(part == 0 ? L"XeMFG normals" : L"XeMFG material");
	}
	D3D12_RESOURCE_BARRIER b[2]{};
	b[0].Transition = { from, 0u, state, D3D12_RESOURCE_STATE_COPY_SOURCE };
	b[1].Transition = { to.texture.Get(), 0u, kRests, D3D12_RESOURCE_STATE_COPY_DEST };
	list->ResourceBarrier(2, b);
	D3D12_TEXTURE_COPY_LOCATION target{}, source{};
	target.pResource = to.texture.Get();
	source.pResource = from;
	target.Type = source.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
	list->CopyTextureRegion(&target, 0, 0, 0, &source, nullptr);
	for (auto& t : b)
		std::swap(t.Transition.StateBefore, t.Transition.StateAfter);
	list->ResourceBarrier(2, b);
	to.fresh = true;
}

void Barriers12(ID3D12GraphicsCommandList* list, UINT count, const D3D12_RESOURCE_BARRIER* barriers) noexcept
{
	if (!Wanted())
		return;
	constexpr auto kWritten = D3D12_RESOURCE_STATE_RENDER_TARGET | D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
	for (UINT i = 0u; i < count; ++i)
	{
		const D3D12_RESOURCE_BARRIER& b = barriers[i];
		if (b.Type != D3D12_RESOURCE_BARRIER_TYPE_TRANSITION || !b.Transition.pResource || (b.Flags & D3D12_RESOURCE_BARRIER_FLAG_END_ONLY) ||
			!(b.Transition.StateBefore & kWritten) || (b.Transition.StateAfter & kWritten) || (b.Transition.Subresource != 0u && b.Transition.Subresource != D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES))
			continue;
		const uint64_t now = GetTickCount64();
		std::scoped_lock lock(gMutex);
		int part = -1; // it may be in more than one pair
		for (const Pair& p : gPairs)
			if (now - p.at < kKnownMs)
				part = p.part[0] == b.Transition.pResource ? 0 : p.part[1] == b.Transition.pResource ? 1 : part;
		if (part >= 0)
			Copy12(list, b.Transition.pResource, part, b.Transition.StateBefore);
	}
}

// ---- Direct3D 11: behind the last draw into them, when other targets are set. The copies are textures that both sides see
struct Shared
{
	Copy twelve;
	ComPtr<ID3D11Texture2D> eleven;
};
auto& gShared = *new std::array<std::array<Shared, kTurnsHere>, 2>;
uint32_t gTurn = 0u;                 // what is copied into
auto& gOpen = *new std::array<ComPtr<ID3D11Texture2D>, 2>; // the game's, while it draws into them
D3D11_TEXTURE2D_DESC gSeen[2]{};     // what they're like, for the ones to copy into
auto& gDevice11 = *new ComPtr<ID3D11Device>;

void Copy11(ID3D11DeviceContext* context) noexcept
{
	for (int part = 0; part < 2; ++part)
	{
		Shared& to = gShared[part][gTurn];
		D3D11_TEXTURE2D_DESC d{};
		gOpen[part]->GetDesc(&d);
		if (to.eleven && to.twelve.Is(d.Width, d.Height, part == 0 ? DXGI_FORMAT_R10G10B10A2_UNORM : Material(d.Format)))
		{
			context->CopySubresourceRegion(to.eleven.Get(), 0, 0, 0, 0, gOpen[part].Get(), 0, nullptr);
			to.twelve.fresh = true;
		}
		gSeen[part] = d;
	}
}

void Bound11(ID3D11DeviceContext* context, UINT count, ID3D11RenderTargetView* const* views) noexcept
{
	static std::atomic<bool> drawing{ false }; // the mutex isn't needed for any other of the game's calls
	const bool several = count >= 4u && count <= D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT && views && views[1] && views[2] && Wanted();
	if (!several && !drawing.load(std::memory_order_relaxed))
		return;
	ComPtr<ID3D11Texture2D> next[2];
	if (several)
		for (int part = 0; part < 2; ++part)
		{
			ComPtr<ID3D11Resource> r;
			D3D11_TEXTURE2D_DESC d{};
			views[1 + part]->GetResource(&r);
			if (r && SUCCEEDED(r.As(&next[part])))
				next[part]->GetDesc(&d);
			if (!next[part] || !(part == 0 ? Normals(d.Format) : Material(d.Format) != DXGI_FORMAT_UNKNOWN) || d.SampleDesc.Count != 1u || !Fits(d.Width, d.Height))
				next[part].Reset();
		}
	const bool both = next[0] && next[1];
	std::scoped_lock lock(gMutex);
	if (gOpen[0] && !(both && next[0] == gOpen[0] && next[1] == gOpen[1]))
	{
		Copy11(context);
		gOpen[0].Reset();
		gOpen[1].Reset();
	}
	if (both)
	{
		if (!gDevice11)
			context->GetDevice(&gDevice11);
		gOpen[0] = next[0];
		gOpen[1] = next[1];
	}
	drawing.store(both, std::memory_order_relaxed);
}

// Textures like those that were seen, for the next pictures
void Make11(ID3D12Device* device) noexcept
{
	ComPtr<ID3D11Device1> d1;
	if (!gDevice11 || gSeen[0].Width == 0u || FAILED(gDevice11.As(&d1)))
		return;
	for (int part = 0; part < 2; ++part)
	{
		const DXGI_FORMAT format = part == 0 ? DXGI_FORMAT_R10G10B10A2_UNORM : Material(gSeen[part].Format);
		for (Shared& s : gShared[part])
		{
			if (s.twelve.Is(gSeen[part].Width, gSeen[part].Height, format))
				continue;
			Park(s.twelve.texture);
			Park(s.eleven);
			s = {};
			HRESULT hr = S_OK;
			HANDLE handle = nullptr;
			auto texture = SharedTexture(device, gSeen[part].Width, gSeen[part].Height, format, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, hr); // or Direct3D 11 doesn't open it
			if (SUCCEEDED(hr))
				hr = device->CreateSharedHandle(texture.Get(), nullptr, GENERIC_ALL, nullptr, &handle);
			if (SUCCEEDED(hr))
				hr = d1->OpenSharedResource1(handle, IID_PPV_ARGS(&s.eleven));
			if (handle)
				CloseHandle(handle);
			if (FAILED(hr))
			{
				FrontLog("scene: the game's own normals can't cross over: 0x%08lx", static_cast<unsigned long>(hr));
				gOn.store(false, std::memory_order_relaxed);
				s = {};
				return;
			}
			s.twelve = { std::move(texture), gSeen[part].Width, gSeen[part].Height, format, false };
		}
	}
}

bool Unreal() noexcept
{
	wchar_t path[1024]{};
	const DWORD length = GetModuleFileNameW(nullptr, path, static_cast<DWORD>(std::size(path)));
	if (length == 0u || length >= std::size(path))
		return false;
	for (const wchar_t* const end : { L"-Win64-Shipping.exe", L"-WinGDK-Shipping.exe", L"-Win32-Shipping.exe" })
		if (std::wcsstr(path, end))
			return true;
	return false;
}
} // namespace

void Start(int which) noexcept
{
	if (which <= 0)
		return;
	if (which == 1 && !Unreal())
	{
		FrontLog("scene: the game's own normals are only looked for in Unreal Engine's games");
		return;
	}
	gOn.store(true, std::memory_order_relaxed);
	namespace hook = scene_feed::surfaces_hook;
	hook::bound12.store(&Bound12, std::memory_order_relaxed);
	hook::barriers12.store(&Barriers12, std::memory_order_relaxed);
	hook::bound11.store(&Bound11, std::memory_order_relaxed);
	take.store(&Take, std::memory_order_release);
}

Drawn Take(ID3D12Device* device, uint32_t width, uint32_t height) noexcept
{
	Drawn drawn;
	if (!gOn.load(std::memory_order_relaxed) || !device)
		return drawn;
	gWidth.store(width, std::memory_order_relaxed);
	gHeight.store(height, std::memory_order_relaxed);
	gUntil.store(GetTickCount64() + kWantedMs, std::memory_order_relaxed);
	std::scoped_lock lock(gMutex);
	const auto give = [&](Copy& normals, Copy& material, D3D12_RESOURCE_STATES state) {
		if (std::exchange(normals.fresh, false) && normals.width >= width && normals.height >= height)
		{
			ComPtr<ID3D12Device> of;
			if (FAILED(normals.texture->GetDevice(IID_PPV_ARGS(&of))) || of.Get() != device)
				return;
			drawn.normals = normals.texture;
			if (material.fresh && material.width == normals.width && material.height == normals.height)
				drawn.material = material.texture;
			drawn.state = state;
		}
		material.fresh = false;
	};
	if (gDevice11)
	{
		give(gShared[0][gTurn].twelve, gShared[1][gTurn].twelve, D3D12_RESOURCE_STATE_COMMON);
		if (drawn.normals)
			gTurn = (gTurn + 1u) % kTurnsHere;
		Make11(device);
	}
	else
		give(gCopies[0], gCopies[1], kRests);
	static bool told = false;
	if (drawn.normals && !std::exchange(told, true))
		FrontLog("scene: the game's own normals%s, %ux%u", drawn.material ? " and roughness" : "", static_cast<uint32_t>(drawn.normals->GetDesc().Width), drawn.normals->GetDesc().Height);
	return drawn;
}

} // namespace xemfg_standalone::surfaces
