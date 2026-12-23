// SPDX-License-Identifier: GPL-3.0-or-later
//
// Direct3D 10, 11 and 12: the picture is the back buffer at Present. A Direct3D 12 swap chain is shown on the queue it was made with, which
// is noted where the game makes it. Direct3D 10 opens only the older kind of shared texture, so there is one of those between it and the
// host's (Bridge11.h), with a keyed mutex that keeps the two devices in order on the GPU.

#include "Bridge11.h"
#include "Hooks.h"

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

PresentFn gPresent = nullptr;
Present1Fn gPresent1 = nullptr;
ResizeBuffersFn gResizeBuffers = nullptr;
ResizeBuffers1Fn gResizeBuffers1 = nullptr;
CreateChainFn gCreateChain = nullptr;
CreateForHwndFn gCreateForHwnd = nullptr;
SetFullscreenFn gSetFullscreen = nullptr;
GetFullscreenFn gGetFullscreen = nullptr;
SetColorSpaceFn gSetColorSpace = nullptr;

std::mutex gMutex; // the members below. Never held over a call into DXGI that shows or resizes

// What isn't asked of a swap chain, only seen when the game makes it or sets it. By its address, which is only compared
struct Noted
{
	ComPtr<ID3D12CommandQueue> queue;
	DXGI_COLOR_SPACE_TYPE colorSpace = DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
	bool pretends = false; // the game believes in exclusive fullscreen
	enum class Ten : uint8_t { Unknown, No, Yes } ten = Ten::Unknown; // made with Direct3D 10
};
std::unordered_map<IDXGISwapChain*, Noted> gNoted;

// What the slots are to the game's device
struct Copier11
{
	ComPtr<ID3D11Device> device;
	ComPtr<ID3D11DeviceContext4> context;
	ComPtr<ID3D11Texture2D> slots[kSlots];
	ComPtr<ID3D11Fence> ready, taken;

	bool Open(ID3D11Device* d, const Shared& s)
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
		for (uint32_t i = 0; SUCCEEDED(hr) && i < kSlots; ++i)
			hr = d1->OpenSharedResource1(s.slot[i], IID_PPV_ARGS(&slots[i]));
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

	bool Copy(IDXGISwapChain* chain, uint32_t slot, uint64_t number)
	{
		ComPtr<ID3D11Texture2D> back;
		if (FAILED(chain->GetBuffer(0, IID_PPV_ARGS(&back))))
			return false;
		D3D11_TEXTURE2D_DESC d{}, s{};
		back->GetDesc(&d);
		slots[slot]->GetDesc(&s);
		if (d.Width != s.Width || d.Height != s.Height)
			return false;
		if (d.SampleDesc.Count > 1u)
			context->ResolveSubresource(slots[slot].Get(), 0, back.Get(), 0, s.Format);
		else
			context->CopySubresourceRegion(slots[slot].Get(), 0, 0, 0, 0, back.Get(), 0, nullptr);
		context->Signal(ready.Get(), number);
		context->Flush();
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

struct Copier10
{
	ComPtr<ID3D10Device> device;
	Bridge11 bridge;
	ComPtr<ID3D10Texture2D> here;
	ComPtr<ID3D11Texture2D> there;
	ComPtr<IDXGIKeyedMutex> hereTurn, thereTurn; // 0: Direct3D 10's, 1: the bridge's

	bool Open(ID3D10Device* d, const LUID& adapter, const Picture& p, const Shared& s)
	{
		Close();
		if (!bridge.Start(&adapter) || !bridge.Open(s))
			return false;
		device = d;
		D3D11_TEXTURE2D_DESC desc{};
		desc.Width = p.width;
		desc.Height = p.height;
		desc.MipLevels = desc.ArraySize = 1u;
		desc.Format = static_cast<DXGI_FORMAT>(p.format);
		desc.SampleDesc.Count = 1u;
		desc.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
		desc.MiscFlags = D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX;
		ComPtr<IDXGIResource> resource;
		HANDLE handle = nullptr; // not one to close
		HRESULT hr = bridge.Device()->CreateTexture2D(&desc, nullptr, &there);
		if (SUCCEEDED(hr)) hr = there.As(&thereTurn);
		if (SUCCEEDED(hr)) hr = there.As(&resource);
		if (SUCCEEDED(hr)) hr = resource->GetSharedHandle(&handle);
		if (SUCCEEDED(hr)) hr = d->OpenSharedResource(handle, IID_PPV_ARGS(&here));
		if (SUCCEEDED(hr)) hr = here.As(&hereTurn);
		if (FAILED(hr))
		{
			FrontLog("Direct3D 10: a texture for both devices: 0x%08lx", static_cast<unsigned long>(hr));
			Close();
			return false;
		}
		return true;
	}
	void Close()
	{
		device.Reset();
		here.Reset();
		there.Reset();
		hereTurn.Reset();
		thereTurn.Reset();
		bridge.Close();
	}
	uint64_t Taken() const { return bridge.Taken(); }

	bool Copy(IDXGISwapChain* chain, uint32_t slot, uint64_t number)
	{
		ComPtr<ID3D10Texture2D> back;
		if (FAILED(chain->GetBuffer(0, IID_PPV_ARGS(&back))))
			return false;
		D3D10_TEXTURE2D_DESC d{}, s{};
		back->GetDesc(&d);
		here->GetDesc(&s);
		if (d.Width != s.Width || d.Height != s.Height || hereTurn->AcquireSync(0u, 0u) != S_OK)
			return false;
		if (d.SampleDesc.Count > 1u)
			device->ResolveSubresource(here.Get(), 0, back.Get(), 0, s.Format);
		else
			device->CopyResource(here.Get(), back.Get());
		hereTurn->ReleaseSync(1u);
		device->Flush();
		if (thereTurn->AcquireSync(1u, 100u) != S_OK)
			return false;
		const bool ok = bridge.Copy(there.Get(), slot, number);
		thereTurn->ReleaseSync(0u);
		return ok;
	}
};

Copier10 gCopier10;
Copier11 gCopier11;
Copier12 gCopier12;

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

// The device of a swap chain of Direct3D 10 or 11: one of the two is set
bool DeviceBelow12(IDXGISwapChain* chain, ComPtr<ID3D10Device>& d10, ComPtr<ID3D11Device>& d11) noexcept
{
	if (FAILED(chain->GetDevice(IID_PPV_ARGS(&d11))))
		return SUCCEEDED(chain->GetDevice(IID_PPV_ARGS(&d10)));
	using Ten = Noted::Ten;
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
	if (ten == Ten::Yes)
		d11.Reset();
	else
		d10.Reset();
	return true;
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

	ComPtr<ID3D10Device> d10;
	ComPtr<ID3D11Device> d11;
	ComPtr<ID3D12Device> d12;
	ComPtr<ID3D12CommandQueue> queue;
	LUID adapter{};
	if (DeviceBelow12(chain, d10, d11))
	{
		ComPtr<IDXGIDevice> dx;
		ComPtr<IDXGIAdapter> a;
		DXGI_ADAPTER_DESC ad{};
		if (FAILED(d11 ? d11.As(&dx) : d10.As(&dx)) || FAILED(dx->GetAdapter(&a)) || FAILED(a->GetDesc(&ad)))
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
	if (!front.Mine(chain, d10 ? Api::D3D10 : d11 ? Api::D3D11 : Api::D3D12, d.OutputWindow, d.BufferDesc.Width, d.BufferDesc.Height))
		return;

	Picture p{};
	p.api = d10 ? Api::D3D10 : d11 ? Api::D3D11 : Api::D3D12;
	p.window = d.OutputWindow;
	p.width = d.BufferDesc.Width;
	p.height = d.BufferDesc.Height;
	p.format = static_cast<uint32_t>(d.BufferDesc.Format);
	p.colorSpace = static_cast<uint32_t>(d.BufferDesc.Format == DXGI_FORMAT_R16G16B16A16_FLOAT ? DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709 : DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709);
	p.adapter = adapter;
	BOOL exclusive = FALSE;
	const auto fullscreen = gGetFullscreen ? gGetFullscreen(chain, &exclusive, nullptr) : E_FAIL;
	p.exclusive = SUCCEEDED(fullscreen) && exclusive;

	std::scoped_lock lock(gMutex);
	if (const auto it = gNoted.find(chain); it != gNoted.end() && d.BufferDesc.Format == DXGI_FORMAT_R10G10B10A2_UNORM)
		p.colorSpace = static_cast<uint32_t>(it->second.colorSpace);
	switch (front.Next(p, d10 ? gCopier10.Taken() : d11 ? gCopier11.Taken() : gCopier12.Taken()))
	{
	case Step::Open:
		front.Opened(d10 ? gCopier10.Open(d10.Get(), adapter, p, front.Handles()) : d11 ? gCopier11.Open(d11.Get(), front.Handles()) :
			gCopier12.Open(d12.Get(), queue.Get(), front.Handles()));
		break;
	case Step::Copy:
		if (d10 ? gCopier10.device == d10 && gCopier10.Copy(chain, front.Slot(), front.Number()) :
			d11 ? gCopier11.device == d11 && gCopier11.Copy(chain, front.Slot(), front.Number()) :
				gCopier12.device == d12 && gCopier12.Copy(chain, front.Slot(), front.Number()))
			front.Handed();
		break;
	default:
		break;
	}
}

// Every reference to the swap chain's buffers has to be gone before it is resized. The copiers keep none, their textures are of the old size
void OnResize(IDXGISwapChain* chain) noexcept
{
	if (!Front::Get().IsMine(chain))
		return;
	std::scoped_lock lock(gMutex);
	Front::Get().Leave();
	gCopier12.Idle();
	gCopier10.Close();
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
	return gPresent(chain, sync, flags);
}

HRESULT STDMETHODCALLTYPE HookPresent1(IDXGISwapChain1* chain, UINT sync, UINT flags, const DXGI_PRESENT_PARAMETERS* params)
{
	if (Inside::Now() || (flags & DXGI_PRESENT_TEST))
		return gPresent1(chain, sync, flags, params);
	Inside inside;
	OnPresent(chain);
	if (Front::Get().Covered() && Front::Get().IsMine(chain))
		sync = 0u;
	return gPresent1(chain, sync, flags, params);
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

void NoteQueue(IUnknown* device, IDXGISwapChain* chain) noexcept
{
	ComPtr<ID3D12CommandQueue> q;
	if (!chain)
		return;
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
		hr = factory->CreateSwapChainForHwnd(device.Get(), window, &d, nullptr, nullptr, &chain);
	ComPtr<IDXGISwapChain3> chain3;
	if (SUCCEEDED(hr))
		hr = chain.As(&chain3);
	if (SUCCEEDED(hr))
	{
		// IDXGISwapChain: Present 8, SetFullscreenState 10, GetFullscreenState 11, ResizeBuffers 13. IDXGISwapChain1: Present1 22.
		// IDXGISwapChain3: SetColorSpace1 38, ResizeBuffers1 39. IDXGIFactory: CreateSwapChain 10. IDXGIFactory2: CreateSwapChainForHwnd 15
		IDXGISwapChain3* const c = chain3.Get();
		const bool ok = HookMethod(c, 8u, &HookPresent, gPresent, "Present") && HookMethod(c, 22u, &HookPresent1, gPresent1, "Present1") &&
			HookMethod(c, 13u, &HookResizeBuffers, gResizeBuffers, "ResizeBuffers") && HookMethod(c, 39u, &HookResizeBuffers1, gResizeBuffers1, "ResizeBuffers1") &&
			HookMethod(c, 10u, &HookSetFullscreen, gSetFullscreen, "SetFullscreenState") && HookMethod(c, 11u, &HookGetFullscreen, gGetFullscreen, "GetFullscreenState") &&
			HookMethod(c, 38u, &HookSetColorSpace, gSetColorSpace, "SetColorSpace1") &&
			HookMethod(factory.Get(), 10u, &HookCreateChain, gCreateChain, "CreateSwapChain") &&
			HookMethod(factory.Get(), 15u, &HookCreateForHwnd, gCreateForHwnd, "CreateSwapChainForHwnd");
		FrontLog("DXGI: %s", ok ? "ready" : "not all hooks are in");
	}
	else
		FrontLog("DXGI: no swap chain to look at (0x%08lx)", static_cast<unsigned long>(hr));
}
} // namespace

void InstallDxgiFront() noexcept { Install(); }

} // namespace xemfg_standalone
