// SPDX-License-Identifier: GPL-3.0-or-later
#include "Scene.h"

#include "Front.h"
#include "Hooks.h"
#include "Upscaler.h"
#include "../scene/KnownTaa.h"
#include "../HostSettings.h"
#include "../../NGX.h"

#include "optiscaler_plugin.h"
#include "game_inputs/game_inputs.h"
#include "scene_feed/live.h"
#include "scene_feed/live_d3d11.h"
#include "scene_feed/live_opti.h"
#include "nvsdk_ngx_params.h"

#include <d3d11_4.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <intrin.h>
#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <iterator>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace xemfg_standalone
{
namespace
{
namespace live = scene_feed::live;

constexpr uint32_t kTurns = kSlots + 1u; // what the graphics card may still be at
constexpr wchar_t kHostDll[] = L"dlssg_to_xefg_intel_is_better.dll";

std::atomic<bool> gOn{ false };

double Milliseconds() noexcept
{
	static const double toMs = [] { LARGE_INTEGER f{}; QueryPerformanceFrequency(&f); return 1000.0 / static_cast<double>(f.QuadPart); }();
	LARGE_INTEGER t{};
	QueryPerformanceCounter(&t);
	return static_cast<double>(t.QuadPart) * toMs;
}

// ---- The game's device --------------------------------------------------------------------------------------------------------------

using CreateDeviceFn = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
CreateDeviceFn gCreateDevice = nullptr;

// The host makes one too, for itself
bool FromHost(const void* caller) noexcept
{
	HMODULE dll = nullptr;
	return GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, static_cast<LPCWSTR>(caller), &dll) &&
		dll == GetModuleHandleW(kHostDll);
}

HRESULT WINAPI HookCreateDevice(IUnknown* adapter, D3D_FEATURE_LEVEL level, REFIID iid, void** device)
{
	const HRESULT hr = gCreateDevice(adapter, level, iid, device);
	const DWORD error = GetLastError();
	if (SUCCEEDED(hr) && device && *device && !FromHost(_ReturnAddress()))
		live::OnDeviceD3D12(static_cast<IUnknown*>(*device));
	SetLastError(error);
	return hr;
}

// ---- The game's own DLSS -----------------------------------------------------------------------------------------------------------

constexpr uint32_t kNgxSuperSampling = 1u, kNgxRayReconstruction = 13u;

using NgxCreateFn = NGXResult (*)(ID3D12GraphicsCommandList*, uint32_t, NGXParameter*, NGXHandle**);
using NgxEvaluateFn = NGXResult (*)(ID3D12GraphicsCommandList*, const NGXHandle*, const NGXParameter*, void*);
NgxCreateFn gNgxCreate = nullptr;
NgxEvaluateFn gNgxEvaluate = nullptr;
std::mutex gNgxMutex;
std::unordered_map<const NGXHandle*, uint32_t> gNgxFeatures;

NGXResult HookNgxCreate(ID3D12GraphicsCommandList* list, uint32_t feature, NGXParameter* parameters, NGXHandle** handle)
{
	const NGXResult r = gNgxCreate(list, feature, parameters, handle);
	if (r == NGX_SUCCESS && handle && *handle && !Upscaler::Running())
	{
		std::scoped_lock lock(gNgxMutex);
		gNgxFeatures[*handle] = feature;
	}
	return r;
}

// Only what upscales. Streamline has one set of parameters for all features, so frame generation's still names an upscaler's textures. Ray
// reconstruction can have linear depth, which isn't what the generator takes
bool Upscales(const NGXHandle* handle, const NGXParameter& parameters)
{
	uint32_t feature = 0u;
	{
		std::scoped_lock lock(gNgxMutex);
		if (const auto it = gNgxFeatures.find(handle); it != gNgxFeatures.end())
			feature = it->second;
	}
	if (feature == kNgxRayReconstruction)
		return parameters.GetOr("DLSS.Use.HW.Depth", 0) == 1;
	return feature == kNgxSuperSampling || (feature == 0u && parameters.GetOr("DLSSG.MultiFrameCount", 0u) == 0u);
}

NGXResult HookNgxEvaluate(ID3D12GraphicsCommandList* list, const NGXHandle* handle, const NGXParameter* parameters, void* progress)
{
	if (handle && parameters && !Upscaler::Running() && Upscales(handle, *parameters))
		game_inputs::OnDlssEvaluate(list, static_cast<const NVSDK_NGX_Parameter*>(parameters));
	return gNgxEvaluate(list, handle, parameters, progress);
}

// The game loads its upscaler when it likes. Only modules that are there are looked at, and each once
void WatchUpscalers() noexcept
{
	static bool ngx = false, others[8]{};
	if (!ngx)
	{
		HMODULE dll = GetModuleHandleW(L"_nvngx.dll");
		if (!dll)
			dll = GetModuleHandleW(L"nvngx.dll");
		if (dll)
		{
			ngx = true;
			HMODULE pinned = nullptr;
			GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN, reinterpret_cast<LPCWSTR>(dll), &pinned);
			const auto create = reinterpret_cast<void*>(GetProcAddress(dll, "NVSDK_NGX_D3D12_CreateFeature"));
			const auto evaluate = reinterpret_cast<void*>(GetProcAddress(dll, "NVSDK_NGX_D3D12_EvaluateFeature"));
			if (create && evaluate)
				FrontLog("scene: DLSS: %s", HookFunction(create, &HookNgxCreate, gNgxCreate, "NVSDK_NGX_D3D12_CreateFeature") &&
					HookFunction(evaluate, &HookNgxEvaluate, gNgxEvaluate, "NVSDK_NGX_D3D12_EvaluateFeature") ? "its calls are read" : "not hooked");
		}
	}
	bool look = false;
	static constexpr const wchar_t* kNames[] = { L"libxess.dll", L"amd_fidelityfx_dx12.dll", L"amd_fidelityfx_loader_dx12.dll", L"amd_fidelityfx_upscaler_dx12.dll",
		L"ffx_fsr2_api_x64.dll", L"ffx_fsr3upscaler_x64.dll", L"ffx_fsr3_x64.dll", L"ffx_fsr2_api_dx12_x64.dll" };
	static_assert(std::size(kNames) == std::size(others));
	for (size_t i = 0; i < std::size(kNames); ++i)
		if (!others[i] && GetModuleHandleW(kNames[i]))
			others[i] = look = true;
	if (look)
		game_inputs::Discover();
}

// ---- Direct3D 11 -------------------------------------------------------------------------------------------------------------------

bool Reached(ID3D12Fence* fence, uint64_t value) noexcept { return !fence || value == 0u || fence->GetCompletedValue() >= value; }

// Never for long: the game waits with it
bool WaitFor(ID3D12Fence* fence, uint64_t value, DWORD ms) noexcept
{
	if (Reached(fence, value))
		return true;
	const HANDLE e = CreateEventW(nullptr, TRUE, FALSE, nullptr);
	if (e && SUCCEEDED(fence->SetEventOnCompletion(value, e)))
		WaitForSingleObject(e, ms);
	if (e)
		CloseHandle(e);
	return Reached(fence, value);
}
// What the graphics card may still be at when it isn't wanted any more: freed once it isn't
struct Parked
{
	ComPtr<ID3D12Fence> fence;
	uint64_t value;
	std::vector<ComPtr<IUnknown>> objects;
};
std::vector<Parked> gParked; // under gMutex

template <class... Objects>
void Park(const ComPtr<ID3D12Fence>& fence, uint64_t value, const Objects&... objects)
{
	std::erase_if(gParked, [](const Parked& p) { return Reached(p.fence.Get(), p.value); });
	if (Reached(fence.Get(), value))
		return;
	Parked p{ fence, value, {} };
	const auto keep = [&](const auto& set) {
		for (const auto& o : set)
			p.objects.emplace_back(o);
	};
	(keep(objects), ...);
	gParked.push_back(std::move(p));
}

ComPtr<ID3D12Resource> SharedTexture(ID3D12Device* device, uint32_t width, uint32_t height, DXGI_FORMAT format, D3D12_RESOURCE_FLAGS flags, HRESULT& hr) noexcept
{
	D3D12_HEAP_PROPERTIES heap{};
	heap.Type = D3D12_HEAP_TYPE_DEFAULT;
	D3D12_RESOURCE_DESC d{};
	d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
	d.Width = width;
	d.Height = height;
	d.DepthOrArraySize = d.MipLevels = 1;
	d.Format = format;
	d.SampleDesc.Count = 1;
	d.Flags = D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS | flags;
	ComPtr<ID3D12Resource> r;
	hr = device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_SHARED, &d, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&r));
	return r;
}

// The feed works with Direct3D 12. For a Direct3D 11 game that is a device of our own, which sees the finished picture as its texture
struct Side
{
	ComPtr<ID3D11Device> device11;
	ComPtr<ID3D11DeviceContext4> context;
	ComPtr<ID3D12Device> device;
	ComPtr<ID3D12CommandQueue> queue;
	ComPtr<ID3D11Fence> drawn11;
	ComPtr<ID3D12Fence> drawn, read; // behind the copy of a picture on the game's context, and behind the feed's work with it
	ComPtr<ID3D11Texture2D> picture11[kTurns];
	ComPtr<ID3D12Resource> picture[kTurns];
	uint64_t used[kTurns]{};
	uint64_t count = 0u;
	D3D11_TEXTURE2D_DESC made{};
	bool taken = false;

	bool Open(ID3D11Device* d) noexcept
	{
		Close();
		ComPtr<IDXGIDevice> dx;
		ComPtr<IDXGIAdapter> adapter;
		ComPtr<ID3D11Device5> d5;
		ComPtr<ID3D11DeviceContext> c;
		d->GetImmediateContext(&c);
		HRESULT hr = d->QueryInterface(IID_PPV_ARGS(&dx));
		if (SUCCEEDED(hr)) hr = dx->GetAdapter(&adapter);
		if (SUCCEEDED(hr)) hr = d->QueryInterface(IID_PPV_ARGS(&d5));
		if (SUCCEEDED(hr)) hr = c.As(&context);
		if (SUCCEEDED(hr)) hr = gCreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device));
		D3D12_COMMAND_QUEUE_DESC q{};
		q.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
		q.Priority = D3D12_COMMAND_QUEUE_PRIORITY_HIGH;
		if (SUCCEEDED(hr)) hr = device->CreateCommandQueue(&q, IID_PPV_ARGS(&queue));
		if (SUCCEEDED(hr)) hr = device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&read));
		if (SUCCEEDED(hr)) hr = device->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&drawn));
		HANDLE handle = nullptr;
		if (SUCCEEDED(hr)) hr = device->CreateSharedHandle(drawn.Get(), nullptr, GENERIC_ALL, nullptr, &handle);
		if (SUCCEEDED(hr)) hr = d5->OpenSharedFence(handle, IID_PPV_ARGS(&drawn11));
		if (handle)
			CloseHandle(handle);
		if (FAILED(hr))
		{
			FrontLog("scene: no Direct3D 12 beside the game's Direct3D 11 (0x%08lx)", static_cast<unsigned long>(hr));
			*this = {};
			return false;
		}
		queue->SetName(L"XeMFG standalone, scene");
		device11 = d;
		return true;
	}

	void Close() noexcept
	{
		Park(read, count, picture, std::initializer_list<ComPtr<ID3D12CommandQueue>>{ queue });
		*this = {};
	}

	bool Fit(const D3D11_TEXTURE2D_DESC& d) noexcept
	{
		if (picture[0] && made.Width == d.Width && made.Height == d.Height && made.Format == d.Format)
			return true;
		Park(read, count, picture);
		const DXGI_FORMAT format = d.Format == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB ? DXGI_FORMAT_R8G8B8A8_UNORM :
			d.Format == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB ? DXGI_FORMAT_B8G8R8A8_UNORM : d.Format;
		ComPtr<ID3D11Device1> d1;
		HRESULT hr = device11.As(&d1);
		for (uint32_t i = 0; SUCCEEDED(hr) && i < kTurns; ++i)
		{
			picture11[i].Reset();
			picture[i] = SharedTexture(device.Get(), d.Width, d.Height, format, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, hr);
			HANDLE handle = nullptr;
			if (SUCCEEDED(hr)) hr = device->CreateSharedHandle(picture[i].Get(), nullptr, GENERIC_ALL, nullptr, &handle);
			if (SUCCEEDED(hr)) hr = d1->OpenSharedResource1(handle, IID_PPV_ARGS(&picture11[i]));
			if (handle)
				CloseHandle(handle);
			used[i] = 0u;
		}
		if (FAILED(hr))
		{
			picture[0].Reset();
			return false;
		}
		made = d;
		return true;
	}

	// The game's finished picture on the queue. Null: not this time
	ID3D12Resource* Take(IDXGISwapChain* chain) noexcept
	{
		taken = false;
		ComPtr<ID3D11Texture2D> back;
		if (FAILED(chain->GetBuffer(0, IID_PPV_ARGS(&back))))
			return nullptr;
		D3D11_TEXTURE2D_DESC d{};
		back->GetDesc(&d);
		const uint32_t turn = static_cast<uint32_t>(count % kTurns);
		if (!Fit(d) || !WaitFor(read.Get(), used[turn], 100u)) // four pictures behind: only a very slow graphics card is
			return nullptr;
		if (d.SampleDesc.Count > 1u)
			context->ResolveSubresource(picture11[turn].Get(), 0, back.Get(), 0, d.Format);
		else
			context->CopySubresourceRegion(picture11[turn].Get(), 0, 0, 0, 0, back.Get(), 0, nullptr);
		if (FAILED(context->Signal(drawn11.Get(), count + 1u)))
			return nullptr;
		context->Flush();
		if (FAILED(queue->Wait(drawn.Get(), count + 1u)))
			return nullptr;
		used[turn] = ++count;
		taken = true;
		return picture[turn].Get();
	}

	void Read() noexcept
	{
		if (taken)
			queue->Signal(read.Get(), count);
		taken = false;
	}
};

// ---- What the feed made, in textures that the host reads ---------------------------------------------------------------------------

struct Out
{
	ComPtr<ID3D12Device> device;
	ComPtr<ID3D12CommandQueue> queue;
	ComPtr<ID3D12Resource> depth[kSlots], motion[kSlots];
	ComPtr<ID3D12Fence> fence, own;
	ComPtr<ID3D12CommandAllocator> allocators[kTurns];
	ComPtr<ID3D12GraphicsCommandList> list;
	uint64_t used[kTurns]{};
	uint64_t count = 0u;
	uint32_t width = 0u, height = 0u;
	uint32_t generation = 0u;             // whose handles these are
	HANDLE handles[2u * kSlots + 1u]{};

	bool Open(ID3D12CommandQueue* q) noexcept
	{
		queue = q;
		HRESULT hr = q->GetDevice(IID_PPV_ARGS(&device));
		if (SUCCEEDED(hr)) hr = device->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&fence));
		if (SUCCEEDED(hr)) hr = device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&own));
		for (auto& a : allocators)
			if (SUCCEEDED(hr)) hr = device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&a));
		if (SUCCEEDED(hr)) hr = device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocators[0].Get(), nullptr, IID_PPV_ARGS(&list));
		if (SUCCEEDED(hr)) hr = list->Close();
		if (FAILED(hr))
			FrontLog("scene: the command lists: 0x%08lx", static_cast<unsigned long>(hr));
		return SUCCEEDED(hr);
	}

	// The host has opened them, or there is nobody who could
	void CloseHandles() noexcept
	{
		for (HANDLE& h : handles)
		{
			if (h)
				CloseHandle(h);
			h = nullptr;
		}
	}

	bool Fit(SceneTextures& shared, uint32_t w, uint32_t h) noexcept
	{
		const uint32_t last = shared.generation.load(std::memory_order_acquire);
		const bool opened = shared.opened.load(std::memory_order_acquire) == last;
		if (opened)
			CloseHandles();
		if (depth[0] && generation == last && width == w && height == h)
			return true;
		if (!opened)
			return false; // its handles may be in use right now
		Park(own, count, depth, motion);
		HRESULT hr = S_OK;
		for (uint32_t i = 0; SUCCEEDED(hr) && i < kSlots; ++i)
		{
			depth[i] = SharedTexture(device.Get(), w, h, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, hr);
			if (SUCCEEDED(hr)) motion[i] = SharedTexture(device.Get(), w, h, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, hr);
			if (SUCCEEDED(hr)) hr = device->CreateSharedHandle(depth[i].Get(), nullptr, GENERIC_ALL, nullptr, &handles[2u * i]);
			if (SUCCEEDED(hr)) hr = device->CreateSharedHandle(motion[i].Get(), nullptr, GENERIC_ALL, nullptr, &handles[2u * i + 1u]);
		}
		if (SUCCEEDED(hr)) hr = device->CreateSharedHandle(fence.Get(), nullptr, GENERIC_ALL, nullptr, &handles[2u * kSlots]);
		if (FAILED(hr))
		{
			FrontLog("scene: the shared textures: 0x%08lx", static_cast<unsigned long>(hr));
			CloseHandles();
			depth[0].Reset();
			return false;
		}
		width = shared.width = w;
		height = shared.height = h;
		for (uint32_t i = 0; i < kSlots; ++i)
		{
			shared.depth[i] = reinterpret_cast<uint64_t>(handles[2u * i]);
			shared.motion[i] = reinterpret_cast<uint64_t>(handles[2u * i + 1u]);
		}
		shared.fence = reinterpret_cast<uint64_t>(handles[2u * kSlots]);
		generation = last + 1u;
		shared.generation.store(generation, std::memory_order_release);
		FrontLog("scene: %ux%u", w, h);
		return true;
	}

	bool Copy(const OptiFgTexture& d, const OptiFgTexture& m, uint32_t slot, uint64_t number) noexcept
	{
		const uint32_t turn = static_cast<uint32_t>(count % kTurns);
		if (!Reached(own.Get(), used[turn]) || FAILED(allocators[turn]->Reset()) || FAILED(list->Reset(allocators[turn].Get(), nullptr)))
			return false;
		ID3D12Resource* const from[2] = { static_cast<ID3D12Resource*>(d.resource), static_cast<ID3D12Resource*>(m.resource) };
		ID3D12Resource* const to[2] = { depth[slot].Get(), motion[slot].Get() };
		const auto state = [&](int i) { return static_cast<D3D12_RESOURCE_STATES>(i == 0 ? d.state : m.state); };
		D3D12_RESOURCE_BARRIER b[4]{};
		for (int i = 0; i < 2; ++i)
		{
			b[i].Transition = { from[i], 0, state(i), D3D12_RESOURCE_STATE_COPY_SOURCE };
			b[2 + i].Transition = { to[i], 0, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST };
		}
		list->ResourceBarrier(4, b);
		const D3D12_BOX box{ 0, 0, 0, width, height, 1 };
		for (int i = 0; i < 2; ++i)
		{
			D3D12_TEXTURE_COPY_LOCATION target{}, source{};
			target.pResource = to[i];
			source.pResource = from[i];
			list->CopyTextureRegion(&target, 0, 0, 0, &source, &box);
		}
		for (auto& x : b)
			std::swap(x.Transition.StateBefore, x.Transition.StateAfter);
		list->ResourceBarrier(4, b);
		if (FAILED(list->Close()))
			return false;
		ID3D12CommandList* lists[] = { list.Get() };
		queue->ExecuteCommandLists(1, lists);
		queue->Signal(fence.Get(), number);
		used[turn] = ++count;
		queue->Signal(own.Get(), count);
		return true;
	}

	void Close() noexcept
	{
		Park(own, count, depth, motion, allocators, std::initializer_list<ComPtr<ID3D12GraphicsCommandList>>{ list });
		// The handles stay for the host if it hasn't opened them: closing them now could close another one's of the same value there
		HANDLE kept[std::size(handles)]{};
		std::copy(std::begin(handles), std::end(handles), kept);
		const uint32_t last = generation;
		*this = {};
		std::copy(std::begin(kept), std::end(kept), handles);
		generation = last;
	}
};

// ---- With each Present ------------------------------------------------------------------------------------------------------------

struct Following
{
	IDXGISwapChain* chain = nullptr; // only compared, and so are the next two
	const void* device = nullptr;
	const void* queue = nullptr;
	bool refused = false, presenting = false;
	bool handedLast = false; // the picture of the Present before this one went to the host
	uint64_t presents = 0u;
	double last = 0.0, saidAt = 0.0, lookedAt = 0.0, askedAt = 0.0;
	Side side;
	Out out;
	Sr sr = Sr::Off; // what the feed has an upscaler for
	Upscaler upscaler;
	ComPtr<ID3D12Device> srDevice; // the ones it works with
	ComPtr<ID3D12CommandQueue> srQueue;
};

Sr WantedSr() noexcept
{
	const std::wstring ini = Front::Get().Folder() + L"XeMFG-Standalone.ini";
	return static_cast<Sr>((std::min)(GetPrivateProfileIntW(L"Standalone", L"SuperResolution", 0, ini.c_str()), kSrs - 1u));
}
uint32_t WantedPreset() noexcept
{
	return ClampedPreset(GetPrivateProfileIntW(L"Standalone", L"DlssPreset", 0, (Front::Get().Folder() + L"XeMFG-Standalone.ini").c_str()));
}

std::mutex gMutex;
Following& gFollowing = *new Following; // the process may end in a Present

// The graphics card may still be at the last pictures it upscaled
void CloseSr(Following& f) noexcept
{
	if (f.srQueue)
	{
		ComPtr<ID3D12Fence> through;
		if (SUCCEEDED(f.srDevice->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&through))) && SUCCEEDED(f.srQueue->Signal(through.Get(), 1u)))
			WaitFor(through.Get(), 1u, 2000u);
	}
	f.upscaler.Close();
	f.srQueue.Reset();
	f.srDevice.Reset();
}

void Detach(Following& f, uint32_t reason) noexcept
{
	if (f.chain && !f.refused)
	{
		live::opti::Detach(reason);
		CloseSr(f);
		f.out.Close();
		f.side.Close();
	}
	f.chain = nullptr;
	f.device = f.queue = nullptr;
	f.refused = f.presenting = f.handedLast = false;
}

bool Attach(Following& f, const ScenePlace& p) noexcept
{
	OptiFgAttach a{};
	a.size = sizeof(a);
	ComPtr<ID3D11DeviceContext> context;
	if (p.device11)
	{
		if (!f.side.Open(p.device11))
			return false;
		p.device11->GetImmediateContext(&context);
		a.api = OptiFgApi_Dx11;
		a.d3d12Device = f.side.device.Get();
		a.d3d12Queue = f.side.queue.Get();
		a.d3d11Device = p.device11;
		a.d3d11Context = context.Get();
	}
	else
	{
		if (p.queue12->GetDesc().Type != D3D12_COMMAND_LIST_TYPE_DIRECT)
		{
			FrontLog("scene: off, the game shows its picture on a queue that doesn't draw");
			return false;
		}
		live::OnDeviceD3D12(p.device12); // for a game that made its device before the hook was there
		a.api = OptiFgApi_Dx12;
		a.d3d12Device = p.device12;
		a.d3d12Queue = p.queue12;
	}
	a.swapChain = p.chain;
	a.window = p.window;
	a.width = p.width;
	a.height = p.height;
	a.format = p.format;
	a.output = 3u; // XeFG
	f.sr = WantedSr();
	if (f.sr != Sr::Off)
	{
		f.srDevice = static_cast<ID3D12Device*>(a.d3d12Device);
		f.srQueue = static_cast<ID3D12CommandQueue*>(a.d3d12Queue);
		f.upscaler.Open(f.srDevice.Get(), Front::Get().Folder() + L"XeMFG-SR\\", f.sr, WantedPreset());
		a.upscaleContext = &f.upscaler; // the ratio isn't given: the render size is DlssMode's, in the ini's section [SceneFeed]
		a.upscale = &Upscaler::Upscale;
		a.upscaleRelease = &Upscaler::Release;
	}
	if (!f.out.Open(static_cast<ID3D12CommandQueue*>(a.d3d12Queue)) || !live::opti::Attach(a))
	{
		CloseSr(f);
		f.out.Close();
		f.side.Close();
		return false;
	}
	return true;
}

// For the menu: a line about the depth and the motion, and one about super resolution
void Tell(Block& block, const live::Status& s, bool given, bool sr) noexcept
{
	using scene_feed::live_policy::DlssState;
	using scene_feed::live_policy::FeedState;
	using scene_feed::live_policy::MotionSource;
	char text[sizeof(block.sceneText)]{};
	if (given && s.depth && s.motion == MotionSource::eVelocity)
		std::snprintf(text, sizeof(text), "The game's depth and motion vectors, %ux%u%s%s", s.width, s.height, s.gameInput ? ", from its call to " : "",
			s.gameInput ? game_inputs::RuntimeName(static_cast<game_inputs::Runtime>(s.gameInput)) : "");
	else if (given && s.depth)
		std::snprintf(text, sizeof(text), "The game's depth, %ux%u. Its motion vectors %s", s.width, s.height,
			s.state == FeedState::eLearning ? "are being checked against the picture" : "weren't found: motion is estimated from the picture");
	else
		std::snprintf(text, sizeof(text), "%s", s.depthEmpty ? "The game has no depth, it seems to be a 2D one" : "Looking for the game's depth");
	if (sr)
	{
		const size_t at = std::strlen(text);
		char* const more = text + at;
		const size_t room = sizeof(text) - at;
		if (s.dlss == DlssState::eRunning)
			std::snprintf(more, room, "\n%s: %ux%u to %ux%u", scene_feed::live_opti::UpscalerName(), s.dlssRenderWidth, s.dlssRenderHeight, s.dlssOutputWidth, s.dlssOutputHeight);
		else
			std::snprintf(more, room, "\nSuper resolution: %s", s.dlss == DlssState::eWaitingDepth ? "waits for the game's depth" :
				s.dlss == DlssState::eWaitingMotion ? "waits for the game's motion vectors" : s.dlss == DlssState::eWarming ? "starting" :
				s.dlssWhy && *s.dlssWhy ? s.dlssWhy : "not in this game");
	}
	std::memcpy(block.sceneText, text, sizeof(text));
}

bool Taken(const OptiFgTexture& t, DXGI_FORMAT format) noexcept
{
	if (!t.resource || t.width == 0u || t.height == 0u)
		return false;
	const D3D12_RESOURCE_DESC d = static_cast<ID3D12Resource*>(t.resource)->GetDesc();
	return d.Format == format && d.Width >= t.width && d.Height >= t.height && d.SampleDesc.Count == 1u;
}
} // namespace

void StartScene() noexcept
{
	// It takes the standalone for an OptiScaler that has picked it as its frame generation input
	scene_feed::live_opti::NoteRegistered();
	live::OptiPluginReady();
	const auto create = Export<CreateDeviceFn>(SystemDll(L"d3d12.dll"), "D3D12CreateDevice");
	if (!HookFunction(reinterpret_cast<void*>(create), &HookCreateDevice, gCreateDevice, "D3D12CreateDevice"))
		return;
	if (!live::Wanted())
	{
		FrontLog("scene: off (%s)", live::Refusal());
		return;
	}
	{
		wchar_t read[80]{};
		char known[std::size(read)]{};
		GetPrivateProfileStringW(L"SceneFeed", L"KnownTaa", L"", read, static_cast<DWORD>(std::size(read)), (Front::Get().Folder() + L"XeMFG-Standalone.ini").c_str());
		std::transform(std::begin(read), std::end(read), std::begin(known), [](wchar_t c) { return c < 128 ? static_cast<char>(c) : '?'; });
		known_taa::Add(known);
		if (known[0] != 0)
			FrontLog("scene: KnownTaa=%s %s", known, known_taa::gAdded.shader != 0u ? "is looked for" : "can't be read");
	}
	gOn = true;
	FrontLog("scene: the game's depth and motion vectors are looked for");
}

void WatchScene(ID3D11Device* any) noexcept
{
	if (gOn)
		scene_feed::live11::WatchShaders(any);
}

void FollowScene(const ScenePlace& p, Block& block, uint32_t slot, uint64_t number) noexcept
{
	if (number != 0u)
		block.scene[slot].flags = 0u;
	if (!gOn)
		return;
	std::scoped_lock lock(gMutex);
	Following& f = gFollowing;
	const double now = Milliseconds();
	if (now - f.askedAt > 1000.0) // the menu writes it to the ini
	{
		f.askedAt = now;
		if (const Sr wanted = WantedSr(); f.chain && !f.refused)
		{
			if (wanted != f.sr)
			{
				FrontLog("super resolution: %s", NameOf(wanted));
				if (wanted == Sr::Off || f.sr == Sr::Off)
					Detach(f, OptiFgDetach_SwapchainReleased); // the feed asks for an upscaler when it is attached, which it is below
				f.sr = wanted;
			}
			f.upscaler.Select(wanted, WantedPreset());
		}
	}
	const void* const device = p.device11 ? static_cast<const void*>(p.device11) : p.device12;
	if (f.chain != p.chain || f.device != device || f.queue != p.queue12)
	{
		Detach(f, OptiFgDetach_SwapchainReleased);
		f.refused = !Attach(f, p);
		f.chain = p.chain;
		f.device = device;
		f.queue = p.queue12;
		if (f.refused)
			std::snprintf(block.sceneText, sizeof(block.sceneText), "Not in this game. XeMFG-Standalone.log says why");
	}
	if (f.refused)
		return;
	if (p.device12 && now - f.lookedAt > 1000.0)
	{
		f.lookedAt = now;
		WatchUpscalers();
	}

	OptiFgPresent present{};
	present.size = sizeof(present);
	present.presentId = ++f.presents;
	present.framesPerPresent = (std::max)(block.multiplier.load(std::memory_order_relaxed), 1u);
	present.flags = present.framesPerPresent > 1u ? OptiFgPresent_Generating : 0u;
	present.backBufferState = D3D12_RESOURCE_STATE_PRESENT;
	present.frameTimeMs = f.last != 0.0 ? now - f.last : 0.0;
	f.last = now;
	ComPtr<ID3D12Resource> back;
	if (p.device11)
	{
		live::opti::FrameEnd();
		present.d3d12Queue = f.side.queue.Get();
		present.backBuffer = f.side.Take(p.chain);
	}
	else
	{
		ComPtr<IDXGISwapChain3> chain3;
		if (SUCCEEDED(p.chain->QueryInterface(IID_PPV_ARGS(&chain3))))
			p.chain->GetBuffer(chain3->GetCurrentBackBufferIndex(), IID_PPV_ARGS(&back));
		present.d3d12Queue = p.queue12;
		present.backBuffer = back.Get();
	}
	OptiFgFrame frame{};
	frame.size = sizeof(frame);
	const bool given = live::opti::Frame(present, frame) && (frame.flags & OptiFgFrame_Generate) != 0u && Taken(frame.depth, DXGI_FORMAT_R32_FLOAT) &&
		Taken(frame.motion, DXGI_FORMAT_R16G16_FLOAT) && frame.depth.width == frame.motion.width && frame.depth.height == frame.motion.height;
	f.presenting = true;

	const live::Status status = live::Snapshot();
	if (number != 0u && given && status.depth && f.out.Fit(block.sceneTextures, frame.depth.width, frame.depth.height) &&
		f.out.Copy(frame.depth, frame.motion, slot, number))
	{
		SceneFrame& s = block.scene[slot];
		s.generation = f.out.generation;
		s.motionScale[0] = frame.motionScaleX;
		s.motionScale[1] = frame.motionScaleY;
		s.nearPlane = frame.cameraNear;
		s.farPlane = frame.cameraFar;
		s.verticalFov = frame.cameraVerticalFov;
		std::memcpy(s.clipToPrevClip, frame.clipToPrevClip, sizeof(s.clipToPrevClip));
		s.flags = kSceneDepth | ((frame.flags & OptiFgFrame_InvertedDepth) ? kSceneReversed : 0u);
		// They go to the picture of the Present before
		if (f.handedLast && !(frame.flags & OptiFgFrame_Reset))
			s.flags |= (status.motion == scene_feed::live_policy::MotionSource::eVelocity ? kSceneMotion : 0u) |
				((frame.flags & OptiFgFrame_CameraMotion) ? kSceneCamera : 0u);
	}
	if (p.device11)
		f.side.Read();
	f.handedLast = number != 0u;
	if (now - f.saidAt > 500.0)
	{
		f.saidAt = now;
		Tell(block, status, given, f.sr != Sr::Off);
	}
}

void SceneMissed() noexcept
{
	if (!gOn)
		return;
	std::scoped_lock lock(gMutex);
	gFollowing.handedLast = false;
}

void SceneShown(IDXGISwapChain* chain, HRESULT shown) noexcept
{
	if (!gOn)
		return;
	std::scoped_lock lock(gMutex);
	if (gFollowing.chain != chain || !gFollowing.presenting)
		return;
	gFollowing.presenting = false;
	live::opti::Presented(nullptr, shown);
}

void SceneResize(IDXGISwapChain* chain) noexcept
{
	if (!gOn)
		return;
	std::scoped_lock lock(gMutex);
	if (gFollowing.chain != chain || gFollowing.refused)
		return;
	gFollowing.handedLast = false;
	live::opti::Resize(false, S_OK);
}

void LeaveScene() noexcept
{
	if (!gOn)
		return;
	std::scoped_lock lock(gMutex);
	Detach(gFollowing, OptiFgDetach_OutputGone);
}

} // namespace xemfg_standalone
