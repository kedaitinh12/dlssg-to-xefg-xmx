// SPDX-License-Identifier: GPL-3.0-or-later
//
// Direct3D 10, 11 and 12: the picture is the back buffer at Present. A Direct3D 12 swap chain is shown on the queue it was made with, which
// is noted where the game makes it. Windows' Direct3D 10 is Direct3D 11 underneath: its device takes Direct3D 11's calls while a context
// state made for them is set.

#include "D3d10Interface.h"
#include "Front.h"
#include "Hooks.h"
#include "Scene.h"

#include <d3d10_1.h>
#include <d3d11_4.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <atomic>
#include <mutex>
#include <thread>
#include <unordered_map>

using Microsoft::WRL::ComPtr;

namespace xemfg_standalone
{
namespace
{
using PresentFn = HRESULT(STDMETHODCALLTYPE*)(IDXGISwapChain*, UINT, UINT);
using Present1Fn = HRESULT(STDMETHODCALLTYPE*)(IDXGISwapChain1*, UINT, UINT, const DXGI_PRESENT_PARAMETERS*);
using ResizeBuffersFn = HRESULT(STDMETHODCALLTYPE*)(IDXGISwapChain*, UINT, UINT, UINT, DXGI_FORMAT, UINT);
using ResizeBuffers1Fn = HRESULT(STDMETHODCALLTYPE*)(IDXGISwapChain3*, UINT, UINT, UINT, DXGI_FORMAT, UINT, const UINT*, IUnknown* const*);
using CreateChainFn = HRESULT(STDMETHODCALLTYPE*)(IDXGIFactory*, IUnknown*, DXGI_SWAP_CHAIN_DESC*, IDXGISwapChain**);
using CreateForHwndFn = HRESULT(STDMETHODCALLTYPE*)(IDXGIFactory2*, IUnknown*, HWND, const DXGI_SWAP_CHAIN_DESC1*, const DXGI_SWAP_CHAIN_FULLSCREEN_DESC*, IDXGIOutput*, IDXGISwapChain1**);
using SetFullscreenFn = HRESULT(STDMETHODCALLTYPE*)(IDXGISwapChain*, BOOL, IDXGIOutput*);
using GetFullscreenFn = HRESULT(STDMETHODCALLTYPE*)(IDXGISwapChain*, BOOL*, IDXGIOutput**);
using SetColorSpaceFn = HRESULT(STDMETHODCALLTYPE*)(IDXGISwapChain3*, DXGI_COLOR_SPACE_TYPE);
using SetLatencyFn = HRESULT(STDMETHODCALLTYPE*)(IDXGISwapChain2*, UINT);
using GetLatencyFn = HRESULT(STDMETHODCALLTYPE*)(IDXGISwapChain2*, UINT*);

PresentFn gPresent = nullptr;
Present1Fn gPresent1 = nullptr;
ResizeBuffersFn gResizeBuffers = nullptr;
ResizeBuffers1Fn gResizeBuffers1 = nullptr;
CreateChainFn gCreateChain = nullptr;
CreateForHwndFn gCreateForHwnd = nullptr;
SetFullscreenFn gSetFullscreen = nullptr;
GetFullscreenFn gGetFullscreen = nullptr;
SetColorSpaceFn gSetColorSpace = nullptr;
SetLatencyFn gSetLatency = nullptr; // these two only together
GetLatencyFn gGetLatency = nullptr;

std::mutex gMutex; // the members below. Never held over a call into DXGI that shows or resizes

// What isn't asked of a swap chain, only seen when the game makes it or sets it. By its address, which is only compared
struct Noted
{
	ComPtr<ID3D12CommandQueue> queue;
	DXGI_COLOR_SPACE_TYPE colorSpace = DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
	bool pretends = false; // the game believes in exclusive fullscreen
	enum class Ten : uint8_t { Unknown, No, Yes } ten = Ten::Unknown; // made with Direct3D 10
};
auto& gNoted = *new std::unordered_map<IDXGISwapChain*, Noted>; // never let go of, as the copiers below

// What the slots are to the game's device
struct Copier11
{
	ComPtr<ID3D11Device> device;
	ComPtr<ID3D11DeviceContext4> context;
	ComPtr<ID3DDeviceContextState> eleven; // of a Direct3D 10 game: what its context is while it takes Direct3D 11's calls
	ComPtr<ID3D11Texture2D> slots[kSlots], withouts[kSlots]; // the second: for the pictures without the interface of a Direct3D 10 game
	ComPtr<ID3D11Fence> ready, taken;

	bool Open(ID3D11Device* d, const Shared& s, bool ten)
	{
		*this = {};
		device = d;
		ComPtr<ID3D11Device1> d1;
		ComPtr<ID3D11Device5> d5;
		ComPtr<ID3D11DeviceContext> c;
		d->GetImmediateContext(&c);
		HRESULT hr = device.As(&d1);
		if (SUCCEEDED(hr)) hr = device.As(&d5);
		if (SUCCEEDED(hr)) hr = c.As(&context);
		if (SUCCEEDED(hr) && ten)
		{
			const D3D_FEATURE_LEVEL level = d->GetFeatureLevel();
			const UINT flags = (d->GetCreationFlags() & D3D11_CREATE_DEVICE_SINGLETHREADED) ? D3D11_1_CREATE_DEVICE_CONTEXT_STATE_SINGLETHREADED : 0u;
			hr = d1->CreateDeviceContextState(flags, &level, 1, D3D11_SDK_VERSION, __uuidof(ID3D11Device1), nullptr, &eleven);
		}
		for (uint32_t i = 0; SUCCEEDED(hr) && i < kSlots; ++i)
		{
			hr = d1->OpenSharedResource1(s.slot[i], IID_PPV_ARGS(&slots[i]));
			if (SUCCEEDED(hr) && s.without[i])
				hr = d1->OpenSharedResource1(s.without[i], IID_PPV_ARGS(&withouts[i]));
		}
		if (SUCCEEDED(hr)) hr = d5->OpenSharedFence(s.readyFence, IID_PPV_ARGS(&ready));
		if (SUCCEEDED(hr)) hr = d5->OpenSharedFence(s.takenFence, IID_PPV_ARGS(&taken));
		if (FAILED(hr))
		{
			FrontLog("Direct3D 11: opening the host's textures: 0x%08lx", static_cast<unsigned long>(hr));
			*this = {};
			return false;
		}
		return true;
	}
	uint64_t Taken() const { return taken ? taken->GetCompletedValue() : 0u; }

	// Until the graphics card is through with that picture
	void Drawn(uint64_t number, uint32_t ms)
	{
		if (!ready || ready->GetCompletedValue() >= number)
			return;
		// What the game has drawn for this picture may still be with its driver. Left there, the graphics card would have nothing to do when
		// it is through with the picture before
		ComPtr<ID3DDeviceContextState> games;
		if (eleven)
			context->SwapDeviceContextState(eleven.Get(), &games);
		context->Flush();
		if (eleven)
			context->SwapDeviceContextState(games.Get(), nullptr);
		WaitForFence(ready.Get(), number, ms);
	}

	// before: the picture as it was before the game's interface, or null. without: whether it went along
	bool Copy(IDXGISwapChain* chain, uint32_t slot, uint64_t number, ID3D10Texture2D* before, bool& without)
	{
		ComPtr<ID3D11Texture2D> back, early;
		without = before && withouts[slot] && SUCCEEDED(before->QueryInterface(IID_PPV_ARGS(&early)));
		if (FAILED(chain->GetBuffer(0, IID_PPV_ARGS(&back))))
			return false;
		D3D11_TEXTURE2D_DESC d{}, s{};
		back->GetDesc(&d);
		slots[slot]->GetDesc(&s);
		if (d.Width != s.Width || d.Height != s.Height)
			return false;
		ComPtr<ID3DDeviceContextState> games;
		if (eleven)
			context->SwapDeviceContextState(eleven.Get(), &games);
		if (d.SampleDesc.Count > 1u)
			context->ResolveSubresource(slots[slot].Get(), 0, back.Get(), 0, s.Format);
		else
			context->CopySubresourceRegion(slots[slot].Get(), 0, 0, 0, 0, back.Get(), 0, nullptr);
		if (without)
			context->CopySubresourceRegion(withouts[slot].Get(), 0, 0, 0, 0, early.Get(), 0, nullptr);
		context->Signal(ready.Get(), number);
		context->Flush();
		if (eleven)
			context->SwapDeviceContextState(games.Get(), nullptr);
		return true;
	}
};

struct Copier12
{
	ComPtr<ID3D12Device> device;
	ComPtr<ID3D12CommandQueue> queue;
	ComPtr<ID3D12Resource> slots[kSlots];
	ComPtr<ID3D12Fence> ready, taken, own;
	ComPtr<ID3D12CommandAllocator> allocators[kSlots + 1u];
	uint64_t used[kSlots + 1u]{};
	ComPtr<ID3D12GraphicsCommandList> list;
	uint64_t count = 0u;

	bool Open(ID3D12Device* d, ID3D12CommandQueue* q, const Shared& s)
	{
		Idle();
		*this = {};
		device = d;
		queue = q;
		HRESULT hr = S_OK;
		for (uint32_t i = 0; SUCCEEDED(hr) && i < kSlots; ++i)
			hr = d->OpenSharedHandle(s.slot[i], IID_PPV_ARGS(&slots[i]));
		if (SUCCEEDED(hr)) hr = d->OpenSharedHandle(s.readyFence, IID_PPV_ARGS(&ready));
		if (SUCCEEDED(hr)) hr = d->OpenSharedHandle(s.takenFence, IID_PPV_ARGS(&taken));
		if (SUCCEEDED(hr)) hr = d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&own));
		const D3D12_COMMAND_LIST_TYPE type = q->GetDesc().Type;
		for (auto& a : allocators)
			if (SUCCEEDED(hr)) hr = d->CreateCommandAllocator(type, IID_PPV_ARGS(&a));
		if (SUCCEEDED(hr)) hr = d->CreateCommandList(0, type, allocators[0].Get(), nullptr, IID_PPV_ARGS(&list));
		if (SUCCEEDED(hr)) hr = list->Close();
		if (FAILED(hr))
		{
			FrontLog("Direct3D 12: opening the host's textures: 0x%08lx", static_cast<unsigned long>(hr));
			*this = {};
			return false;
		}
		return true;
	}
	uint64_t Taken() const { return taken ? taken->GetCompletedValue() : 0u; }

	// The game waited for its own work before it resizes or leaves, not for these copies
	void Idle() const
	{
		if (!own || own->GetCompletedValue() >= count)
			return;
		const HANDLE e = CreateEventW(nullptr, TRUE, FALSE, nullptr);
		if (e && SUCCEEDED(own->SetEventOnCompletion(count, e)))
			WaitForSingleObject(e, 1000);
		if (e)
			CloseHandle(e);
	}

	bool Copy(IDXGISwapChain* chain, uint32_t slot, uint64_t number)
	{
		ComPtr<IDXGISwapChain3> chain3;
		ComPtr<ID3D12Resource> back;
		if (FAILED(chain->QueryInterface(IID_PPV_ARGS(&chain3))) || FAILED(chain->GetBuffer(chain3->GetCurrentBackBufferIndex(), IID_PPV_ARGS(&back))))
			return false;
		const D3D12_RESOURCE_DESC d = back->GetDesc(), s = slots[slot]->GetDesc();
		if (d.Width != s.Width || d.Height != s.Height)
			return false;
		const uint32_t turn = static_cast<uint32_t>(count % std::size(allocators));
		if (used[turn] != 0u && own->GetCompletedValue() < used[turn])
			return false; // the GPU is that far behind: leave this picture out
		if (FAILED(allocators[turn]->Reset()) || FAILED(list->Reset(allocators[turn].Get(), nullptr)))
			return false;
		D3D12_RESOURCE_BARRIER b[2]{};
		b[0].Type = b[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
		b[0].Transition = { back.Get(), 0, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_SOURCE };
		b[1].Transition = { slots[slot].Get(), 0, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST };
		list->ResourceBarrier(2, b);
		D3D12_TEXTURE_COPY_LOCATION to{}, from{};
		to.pResource = slots[slot].Get();
		from.pResource = back.Get();
		list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
		std::swap(b[0].Transition.StateBefore, b[0].Transition.StateAfter);
		std::swap(b[1].Transition.StateBefore, b[1].Transition.StateAfter);
		list->ResourceBarrier(2, b);
		if (FAILED(list->Close()))
			return false;
		ID3D12CommandList* lists[] = { list.Get() };
		queue->ExecuteCommandLists(1, lists);
		queue->Signal(ready.Get(), number);
		used[turn] = ++count;
		queue->Signal(own.Get(), used[turn]);
		return true;
	}
};

// Not let go of when the process ends. Its other threads are gone by then, the graphics driver's and WARP's as well, and a driver that is still at
// something waits for them when it is to let go of it: the game's window is gone, and its process never ends (d3d10warp!ThreadPool::WaitWhileBusy)
Copier11& gCopier11 = *new Copier11;
Copier12& gCopier12 = *new Copier12;

bool FormatTaken(DXGI_FORMAT f) noexcept
{
	switch (f)
	{
	case DXGI_FORMAT_R8G8B8A8_UNORM:
	case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
	case DXGI_FORMAT_B8G8R8A8_UNORM:
	case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
	case DXGI_FORMAT_R10G10B10A2_UNORM:
	case DXGI_FORMAT_R16G16B16A16_FLOAT:
		return true;
	default:
		return false;
	}
}

// Windows' Direct3D 10 device has Direct3D 11's interface as well, and its buffers have too, but only the calls of the one the game made do
// anything (ID3D11Device1::CreateDeviceContextState). So one of Direct3D 10's sets something, and it is Direct3D 10 if it can be read back
bool SpeaksDirect3D10(ID3D10Device* d) noexcept
{
	D3D10_PRIMITIVE_TOPOLOGY before = D3D10_PRIMITIVE_TOPOLOGY_UNDEFINED, after = before;
	d->IAGetPrimitiveTopology(&before);
	const auto other = before == D3D10_PRIMITIVE_TOPOLOGY_LINELIST_ADJ ? D3D10_PRIMITIVE_TOPOLOGY_LINESTRIP_ADJ : D3D10_PRIMITIVE_TOPOLOGY_LINELIST_ADJ;
	d->IASetPrimitiveTopology(other);
	d->IAGetPrimitiveTopology(&after);
	if (after != other)
		return false;
	d->IASetPrimitiveTopology(before);
	return true;
}

// The device of a swap chain of Direct3D 10 or 11
bool DeviceBelow12(IDXGISwapChain* chain, ComPtr<ID3D11Device>& d11, bool& isTen) noexcept
{
	if (FAILED(chain->GetDevice(IID_PPV_ARGS(&d11))))
		return false;
	using Ten = Noted::Ten;
	ComPtr<ID3D10Device> d10;
	Ten ten;
	{
		std::scoped_lock lock(gMutex);
		ten = gNoted[chain].ten;
	}
	if (ten != Ten::No && FAILED(d11.As(&d10)))
		ten = Ten::No;
	if (ten == Ten::Unknown)
	{
		ten = SpeaksDirect3D10(d10.Get()) ? Ten::Yes : Ten::No;
		std::scoped_lock lock(gMutex);
		gNoted[chain].ten = ten;
	}
	isTen = ten == Ten::Yes;
	return true;
}

// One more picture on its way for a game that waits for its swap chain. What the game waits for is a semaphore: DXGI counts it up when the display has
// taken a picture, and by the difference when the number of pictures goes up. When the number goes down it leaves the count as it is, and whoever did that
// has to wait for the difference. So the one that is given is taken back by a wait of this one's own, or the game would have it for good.
// The game's own number stays what it set and what it is told. Where it asks for more pictures by itself, the one that was given is a part of those, and
// there is nothing to take back. That the count is taken back this way is DLSSNR-AMD's (nr_frame_latency.hpp, mochizuki0323, MIT)
struct Given
{
	UINT own = 0u;      // the game's number
	bool more = false;  // it has one more now
	bool owes = false;  // the number is the game's again, but what it waits for still has the one that was given
	uint32_t tries = 0u;
	HANDLE object = nullptr; // what the game waits for, by a handle of this one's own. Only while one of the two is true
	bool failed = false;
};
std::recursive_mutex gGivenMutex; // the next two. Never held while waiting. Another mod's hook of the same calls can come back to these ones
auto& gGiven = *new std::unordered_map<IDXGISwapChain*, Given>; // by its address
std::atomic<uint32_t> gGivenNow{ 0u }; // how many of them have more or owe
// On a swap chain that was given one more: another one can have the same address later
constexpr GUID kGivenMark = { 0x5c1f6f0e, 0x8a0b, 0x4d5d, { 0x9b, 0x0e, 0x3d, 0x52, 0x71, 0x6c, 0x2a, 0x94 } };

void Settle(Given& g) noexcept // nothing is given and nothing is owed any more
{
	if (g.more || g.owes)
		gGivenNow.fetch_sub(1u, std::memory_order_relaxed);
	if (g.object)
		CloseHandle(g.object);
	g.object = nullptr;
	g.more = g.owes = false;
}

void ForgetGiven(IDXGISwapChain* chain) noexcept // the address is another swap chain's now
{
	std::scoped_lock lock(gGivenMutex);
	if (const auto it = gGiven.find(chain); it != gGiven.end())
	{
		Settle(it->second);
		gGiven.erase(it);
	}
}

// What a swap chain was given, null: nothing that is still with it. With the mutex held
Given* FindGiven(IDXGISwapChain* chain) noexcept
{
	const auto it = gGiven.find(chain);
	if (it == gGiven.end() || (!it->second.more && !it->second.owes))
		return nullptr;
	uint32_t mark = 0u;
	UINT bytes = sizeof(mark);
	if (SUCCEEDED(chain->GetPrivateData(kGivenMark, &bytes, &mark)))
		return &it->second;
	ForgetGiven(chain);
	return nullptr;
}

// Behind the game's call to show a picture: the one before it is taken by then, or soon, so that there is something to take back
void GiveOneMore(IDXGISwapChain* chain, bool wanted) noexcept
{
	if (!gSetLatency || !gGetLatency || (!wanted && gGivenNow.load(std::memory_order_relaxed) == 0u))
		return;
	HANDLE object = nullptr;
	DWORD patience = 0u;
	{
		std::scoped_lock lock(gGivenMutex);
		Given* const has = FindGiven(chain);
		if (!has && !wanted)
			return;
		auto it = gGiven.find(chain);
		if (it == gGiven.end())
		{
			it = gGiven.emplace(chain, Given{}).first;
			DXGI_SWAP_CHAIN_DESC d{};
			it->second.failed = FAILED(chain->GetDesc(&d)) || !(d.Flags & DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT);
		}
		Given& g = it->second;
		if (g.failed || (wanted && g.more))
			return;
		ComPtr<IDXGISwapChain2> two;
		UINT now = 0u;
		if (FAILED(chain->QueryInterface(IID_PPV_ARGS(&two))) || FAILED(gGetLatency(two.Get(), &now)))
		{
			Settle(g);
			g.failed = true;
			return;
		}
		if (wanted && !g.owes)
		{
			g.own = now;
			if (now == 0u || now >= OneMore::kRoom)
				return;
			g.object = two->GetFrameLatencyWaitableObject();
			HRESULT hr = g.object ? chain->SetPrivateData(kGivenMark, sizeof(g.own), &g.own) : E_HANDLE;
			if (SUCCEEDED(hr))
				hr = gSetLatency(two.Get(), OneMore::kRoom);
			if (FAILED(hr))
			{
				FrontLog("the game can't have one more picture on its way (0x%08lx)", static_cast<unsigned long>(hr));
				Settle(g);
				g.failed = true;
				return;
			}
			g.more = true;
			gGivenNow.fetch_add(1u, std::memory_order_relaxed);
			if (Front::Get().SaysWaits())
				FrontLog("the game waits for its pictures and is held back: it may have one more on its way, %u instead of %u", OneMore::kRoom, g.own);
			Front::Get().Waits(kWaitsOneMore);
			return;
		}
		if (g.more)
		{
			// Somebody has changed it behind the hooks: it isn't this one's any more
			if (now != OneMore::kRoom || FAILED(gSetLatency(two.Get(), g.own)))
			{
				FrontLog("the game's number of pictures on their way is %u and stays that", now);
				Settle(g);
				return;
			}
			g.more = false;
			g.owes = true;
			g.tries = 0u;
			if (Front::Get().SaysWaits())
				FrontLog("the game isn't held back any more: it has its own number of pictures on their way again, %u", g.own);
			Front::Get().Waits(kWaitsItsOwn);
		}
		// A game that works ahead on another thread takes each one as it comes, so this one waits for it, too, but only at a few pictures
		object = g.object;
		patience = g.tries++ < 4u ? 40u : 0u;
	}
	if (WaitForSingleObject(object, patience) != WAIT_OBJECT_0) // only the thread that shows this swap chain's pictures closes it
		return;
	std::scoped_lock lock(gGivenMutex);
	if (Given* const g = FindGiven(chain); g && g->owes)
	{
		if (Front::Get().SaysWaits())
			FrontLog("what was given to the game is taken back, at picture %u", g->tries);
		Settle(*g);
	}
}

// How a game is kept from working ahead of the display. One that waits for its swap chain begins a picture only when the ones before it are taken, and with
// room for a single one it goes slower while the standalone holds a picture back (OneMore in PacerPolicy.h)
void SayHowItWaits(IDXGISwapChain* chain, const DXGI_SWAP_CHAIN_DESC& d) noexcept
{
	ComPtr<IDXGISwapChain2> two;
	UINT most = 0u;
	const bool can = (d.Flags & DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT) != 0u;
	if (!can)
		FrontLog("the game's swap chain: %u buffers, the game doesn't wait for it", d.BufferCount);
	else if (SUCCEEDED(chain->QueryInterface(IID_PPV_ARGS(&two))) && SUCCEEDED(two->GetMaximumFrameLatency(&most)))
		FrontLog("the game's swap chain: %u buffers, the game can wait until fewer than %u pictures are on their way", d.BufferCount, most);
	else
		FrontLog("the game's swap chain: %u buffers, the game can wait for it", d.BufferCount);
	std::scoped_lock lock(gGivenMutex);
	const Given* const g = FindGiven(chain);
	Front::Get().Waits(!can ? kWaitsNot : g && g->more ? kWaitsOneMore : kWaitsItsOwn);
}

void OnPresent(IDXGISwapChain* chain) noexcept
{
	Front& front = Front::Get();
	if (!front.Active())
		return;
	DXGI_SWAP_CHAIN_DESC d{};
	if (FAILED(chain->GetDesc(&d)) || !d.OutputWindow || d.BufferDesc.Width < 320u || d.BufferDesc.Height < 200u || !FormatTaken(d.BufferDesc.Format))
		return;
	DWORD owner = 0;
	GetWindowThreadProcessId(d.OutputWindow, &owner);
	if (owner != GetCurrentProcessId())
		return;

	bool ten = false;
	ComPtr<ID3D11Device> d11;
	ComPtr<ID3D12Device> d12;
	ComPtr<ID3D12CommandQueue> queue;
	LUID adapter{};
	if (DeviceBelow12(chain, d11, ten))
	{
		ComPtr<IDXGIDevice> dx;
		ComPtr<IDXGIAdapter> a;
		DXGI_ADAPTER_DESC ad{};
		if (FAILED(d11.As(&dx)) || FAILED(dx->GetAdapter(&a)) || FAILED(a->GetDesc(&ad)))
			return;
		adapter = ad.AdapterLuid;
	}
	else if (SUCCEEDED(chain->GetDevice(IID_PPV_ARGS(&d12))))
	{
		adapter = d12->GetAdapterLuid();
		{
			std::scoped_lock lock(gMutex);
			const auto it = gNoted.find(chain);
			if (it != gNoted.end())
				queue = it->second.queue;
		}
		if (!queue)
		{
			static bool said = false;
			if (!said)
				FrontLog("Direct3D 12: this swap chain was made before the standalone was here, so its queue isn't known. Load the standalone earlier");
			said = true;
			return;
		}
	}
	else
		return;
	const Api api = ten ? Api::D3D10 : d11 ? Api::D3D11 : Api::D3D12;
	if (!front.Mine(chain, api, d.OutputWindow, d.BufferDesc.Width, d.BufferDesc.Height))
		return;

	Picture p{};
	p.api = api;
	p.window = d.OutputWindow;
	p.width = d.BufferDesc.Width;
	p.height = d.BufferDesc.Height;
	p.format = static_cast<uint32_t>(d.BufferDesc.Format);
	p.colorSpace = static_cast<uint32_t>(d.BufferDesc.Format == DXGI_FORMAT_R16G16B16A16_FLOAT ? DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709 : DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709);
	p.adapter = adapter;
	BOOL exclusive = FALSE;
	const auto fullscreen = gGetFullscreen ? gGetFullscreen(chain, &exclusive, nullptr) : E_FAIL;
	p.exclusive = SUCCEEDED(fullscreen) && exclusive;
	p.flags = ten && WantsInterface() && Interface10::Takes(d.BufferDesc.Format) ? kRequestWithout : 0u;

	bool copy = false;
	{
		std::scoped_lock lock(gMutex);
		if (const auto it = gNoted.find(chain); it != gNoted.end() && d.BufferDesc.Format == DXGI_FORMAT_R10G10B10A2_UNORM)
			p.colorSpace = static_cast<uint32_t>(it->second.colorSpace);
		const Step step = d11 ? front.Next(p, gCopier11.Taken(), [](uint64_t number, uint32_t ms) { gCopier11.Drawn(number, ms); }) :
			front.Next(p, gCopier12.Taken(), [](uint64_t number, uint32_t ms) { WaitForFence(gCopier12.ready.Get(), number, ms); });
		if (step == Step::Open)
			SayHowItWaits(chain, d);
		if (step == Step::Open)
		{
			ComPtr<ID3D10Device> d10;
			if (front.Handles().without[0] && SUCCEEDED(d11.As(&d10)))
				Interface10::Open(d10.Get(), chain);
			front.Opened(d11 ? gCopier11.Open(d11.Get(), front.Handles(), ten) : gCopier12.Open(d12.Get(), queue.Get(), front.Handles()));
		}
		copy = step == Step::Copy;
	}
	// Before the picture is copied: the feed goes by what the game does with its context. And without the lock: it asks the game's engine
	if (!ten && front.Taking())
		FollowScene({ chain, p.window, p.width, p.height, p.format, d11.Get(), d12.Get(), queue.Get() }, front.Shares(), front.Slot(), copy ? front.Number() : 0u);
	else
		LeaveScene();
	if (!copy)
		return;
	std::scoped_lock lock(gMutex);
	bool without = false;
	if (d11 ? gCopier11.device == d11 && gCopier11.Copy(chain, front.Slot(), front.Number(), gCopier11.withouts[0] ? Interface10::Shown(chain) : nullptr, without) :
			gCopier12.device == d12 && gCopier12.Copy(chain, front.Slot(), front.Number()))
	{
		if (gCopier11.withouts[0])
			front.Without(without);
		front.Handed();
	}
	else
		SceneMissed();
}

// Every reference to the swap chain's buffers has to be gone before it is resized. The copiers keep none, their textures are of the old size
void OnResize(IDXGISwapChain* chain) noexcept
{
	if (!Front::Get().IsMine(chain))
		return;
	SceneResize(chain);
	std::scoped_lock lock(gMutex);
	Front::Get().Leave();
	gCopier12.Idle();
	if (gCopier11.withouts[0])
		Interface10::Drop();
	gCopier11 = {};
	gCopier12 = {};
}

// Present1 calls Present in some versions of DXGI, and the other way round
HRESULT STDMETHODCALLTYPE HookPresent(IDXGISwapChain* chain, UINT sync, UINT flags)
{
	if (Inside::Now() || (flags & DXGI_PRESENT_TEST))
		return gPresent(chain, sync, flags);
	Inside inside;
	OnPresent(chain);
	if (Front::Get().Covered() && Front::Get().IsMine(chain))
		sync = 0u; // nobody sees this one: it needn't wait for the display
	const HRESULT hr = gPresent(chain, sync, flags);
	SceneShown(chain, hr);
	GiveOneMore(chain, Front::Get().IsMine(chain) && Front::Get().WantsOneMore());
	return hr;
}

HRESULT STDMETHODCALLTYPE HookPresent1(IDXGISwapChain1* chain, UINT sync, UINT flags, const DXGI_PRESENT_PARAMETERS* params)
{
	if (Inside::Now() || (flags & DXGI_PRESENT_TEST))
		return gPresent1(chain, sync, flags, params);
	Inside inside;
	OnPresent(chain);
	if (Front::Get().Covered() && Front::Get().IsMine(chain))
		sync = 0u;
	const HRESULT hr = gPresent1(chain, sync, flags, params);
	SceneShown(chain, hr);
	GiveOneMore(chain, Front::Get().IsMine(chain) && Front::Get().WantsOneMore());
	return hr;
}

HRESULT STDMETHODCALLTYPE HookResizeBuffers(IDXGISwapChain* chain, UINT count, UINT w, UINT h, DXGI_FORMAT f, UINT flags)
{
	OnResize(chain);
	return gResizeBuffers(chain, count, w, h, f, flags);
}

HRESULT STDMETHODCALLTYPE HookResizeBuffers1(IDXGISwapChain3* chain, UINT count, UINT w, UINT h, DXGI_FORMAT f, UINT flags, const UINT* nodes, IUnknown* const* queues)
{
	OnResize(chain);
	const HRESULT hr = gResizeBuffers1(chain, count, w, h, f, flags, nodes, queues);
	if (SUCCEEDED(hr) && queues && queues[0])
	{
		ComPtr<ID3D12CommandQueue> q;
		if (SUCCEEDED(queues[0]->QueryInterface(IID_PPV_ARGS(&q))))
		{
			std::scoped_lock lock(gMutex);
			gNoted[chain].queue = q;
		}
	}
	return hr;
}

// Nothing can be shown over exclusive fullscreen, so the game gets a window that fills the screen and is told that it has what it asked for
HRESULT STDMETHODCALLTYPE HookSetFullscreen(IDXGISwapChain* chain, BOOL on, IDXGIOutput* output)
{
	DXGI_SWAP_CHAIN_DESC d{};
	if (!Front::Get().Borderless() || FAILED(chain->GetDesc(&d)) || !d.OutputWindow)
		return gSetFullscreen(chain, on, output);
	bool before = false;
	{
		std::scoped_lock lock(gMutex);
		Noted& n = gNoted[chain];
		before = n.pretends;
		n.pretends = on != FALSE;
	}
	if (on && !before)
		MakeBorderless(d.OutputWindow);
	return S_OK;
}

HRESULT STDMETHODCALLTYPE HookGetFullscreen(IDXGISwapChain* chain, BOOL* on, IDXGIOutput** output)
{
	const HRESULT hr = gGetFullscreen(chain, on, output);
	if (FAILED(hr) || !on || *on)
		return hr;
	bool pretends = false;
	{
		std::scoped_lock lock(gMutex);
		const auto it = gNoted.find(chain);
		pretends = it != gNoted.end() && it->second.pretends;
	}
	if (pretends)
	{
		*on = TRUE;
		if (output && !*output)
			chain->GetContainingOutput(output);
	}
	return hr;
}

HRESULT STDMETHODCALLTYPE HookSetColorSpace(IDXGISwapChain3* chain, DXGI_COLOR_SPACE_TYPE space)
{
	const HRESULT hr = gSetColorSpace(chain, space);
	if (SUCCEEDED(hr))
	{
		std::scoped_lock lock(gMutex);
		gNoted[chain].colorSpace = space;
	}
	return hr;
}

// The game's own number of pictures on their way. While it has one more, that goes along
HRESULT STDMETHODCALLTYPE HookSetLatency(IDXGISwapChain2* chain, UINT most)
{
	std::scoped_lock lock(gGivenMutex);
	Given* const g = gGivenNow.load(std::memory_order_relaxed) != 0u ? FindGiven(chain) : nullptr;
	if (!g || !g->more || most == 0u)
		return gSetLatency(chain, most);
	if (most < OneMore::kRoom)
	{
		g->own = most;
		return gSetLatency(chain, OneMore::kRoom);
	}
	const HRESULT hr = gSetLatency(chain, most);
	if (SUCCEEDED(hr))
	{
		FrontLog("the game wants up to %u pictures on their way by itself now", most);
		g->own = most;
		Settle(*g);
		Front::Get().Waits(kWaitsItsOwn);
	}
	return hr;
}

HRESULT STDMETHODCALLTYPE HookGetLatency(IDXGISwapChain2* chain, UINT* most)
{
	std::scoped_lock lock(gGivenMutex);
	const HRESULT hr = gGetLatency(chain, most);
	if (SUCCEEDED(hr) && most && *most == OneMore::kRoom && gGivenNow.load(std::memory_order_relaxed) != 0u)
		if (const Given* const g = FindGiven(chain); g && g->more)
			*most = g->own;
	return hr;
}

void NoteQueue(IUnknown* device, IDXGISwapChain* chain) noexcept
{
	ComPtr<ID3D12CommandQueue> q;
	if (!chain)
		return;
	ForgetGiven(chain);
	if (device)
		device->QueryInterface(IID_PPV_ARGS(&q));
	std::scoped_lock lock(gMutex);
	gNoted[chain] = {}; // the address may have been another one's
	gNoted[chain].queue = q;
}

HRESULT STDMETHODCALLTYPE HookCreateChain(IDXGIFactory* factory, IUnknown* device, DXGI_SWAP_CHAIN_DESC* desc, IDXGISwapChain** chain)
{
	DXGI_SWAP_CHAIN_DESC windowed{};
	const bool changed = desc && !desc->Windowed && desc->OutputWindow && Front::Get().Borderless();
	if (changed)
	{
		windowed = *desc;
		windowed.Windowed = TRUE;
	}
	const HRESULT hr = gCreateChain(factory, device, changed ? &windowed : desc, chain);
	if (FAILED(hr) || !chain)
		return hr;
	NoteQueue(device, *chain);
	if (changed)
		(*chain)->SetFullscreenState(TRUE, nullptr); // HookSetFullscreen
	return hr;
}

HRESULT STDMETHODCALLTYPE HookCreateForHwnd(IDXGIFactory2* factory, IUnknown* device, HWND window, const DXGI_SWAP_CHAIN_DESC1* desc,
	const DXGI_SWAP_CHAIN_FULLSCREEN_DESC* fullscreen, IDXGIOutput* output, IDXGISwapChain1** chain)
{
	const bool changed = fullscreen && !fullscreen->Windowed && Front::Get().Borderless();
	const HRESULT hr = gCreateForHwnd(factory, device, window, desc, changed ? nullptr : fullscreen, output, chain);
	if (FAILED(hr) || !chain)
		return hr;
	NoteQueue(device, *chain);
	if (changed)
		(*chain)->SetFullscreenState(TRUE, nullptr);
	return hr;
}

// A small swap chain of our own shows where DXGI's functions are
void Install() noexcept
{
	const auto createFactory = Export<HRESULT(WINAPI*)(UINT, REFIID, void**)>(SystemDll(L"dxgi.dll"), "CreateDXGIFactory2");
	const auto createDevice = Export<PFN_D3D11_CREATE_DEVICE>(SystemDll(L"d3d11.dll"), "D3D11CreateDevice");
	if (!createFactory || !createDevice)
		return;
	ProbeWindow window;
	ComPtr<IDXGIFactory2> factory;
	ComPtr<ID3D11Device> device;
	ComPtr<IDXGISwapChain1> chain;
	DXGI_SWAP_CHAIN_DESC1 d{};
	d.Width = d.Height = 64u;
	d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
	d.SampleDesc.Count = 1u;
	d.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
	d.BufferCount = 2u;
	d.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
	HRESULT hr = createFactory(0, IID_PPV_ARGS(&factory));
	if (SUCCEEDED(hr))
		hr = createDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &device, nullptr, nullptr);
	if (SUCCEEDED(hr))
		WatchScene(device.Get());
	if (SUCCEEDED(hr))
		hr = factory->CreateSwapChainForHwnd(device.Get(), window, &d, nullptr, nullptr, &chain);
	ComPtr<IDXGISwapChain3> chain3;
	if (SUCCEEDED(hr))
		hr = chain.As(&chain3);
	if (SUCCEEDED(hr))
	{
		// IDXGISwapChain: Present 8, SetFullscreenState 10, GetFullscreenState 11, ResizeBuffers 13. IDXGISwapChain1: Present1 22.
		// IDXGISwapChain2: SetMaximumFrameLatency 31, GetMaximumFrameLatency 32. IDXGISwapChain3: SetColorSpace1 38, ResizeBuffers1 39. IDXGIFactory: CreateSwapChain 10. IDXGIFactory2: CreateSwapChainForHwnd 15
		IDXGISwapChain3* const c = chain3.Get();
		const bool ok = HookMethod(c, 8u, &HookPresent, gPresent, "Present") && HookMethod(c, 22u, &HookPresent1, gPresent1, "Present1") &&
			HookMethod(c, 13u, &HookResizeBuffers, gResizeBuffers, "ResizeBuffers") && HookMethod(c, 39u, &HookResizeBuffers1, gResizeBuffers1, "ResizeBuffers1") &&
			HookMethod(c, 10u, &HookSetFullscreen, gSetFullscreen, "SetFullscreenState") && HookMethod(c, 11u, &HookGetFullscreen, gGetFullscreen, "GetFullscreenState") &&
			HookMethod(c, 38u, &HookSetColorSpace, gSetColorSpace, "SetColorSpace1") &&
			HookMethod(factory.Get(), 10u, &HookCreateChain, gCreateChain, "CreateSwapChain") &&
			HookMethod(factory.Get(), 15u, &HookCreateForHwnd, gCreateForHwnd, "CreateSwapChainForHwnd");
		// Without these two a game that waits for its pictures stays as it is, and nothing else is lost
		if (!HookMethod(c, 32u, &HookGetLatency, gGetLatency, "GetMaximumFrameLatency") || !HookMethod(c, 31u, &HookSetLatency, gSetLatency, "SetMaximumFrameLatency"))
			gSetLatency = nullptr;
		FrontLog("DXGI: %s", ok ? "ready" : "not all hooks are in");
	}
	else
		FrontLog("DXGI: no swap chain to look at (0x%08lx)", static_cast<unsigned long>(hr));
}
} // namespace

void InstallDxgiFront() noexcept { Install(); }

} // namespace xemfg_standalone
