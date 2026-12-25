// SPDX-License-Identifier: GPL-3.0-or-later
//
// Direct3D 9: the picture is the first back buffer at Present. Nothing of Direct3D 9 can be opened by Direct3D 12 or the other way round, so
// a Direct3D 11 device of the front's own (Bridge11.h) is between them. A Direct3D 9Ex device shares a texture with that one and the picture
// stays on the GPU. A plain device can't share anything, its picture goes through system memory.
//
// Direct3D 9 has no signal for another API either: a thread asks its event query until the GPU is behind the copy, then hands the picture
// on. The game's thread never waits for that. Only a device that was made before the front was here, and not for several threads, has the
// question asked at its next present instead.

#include "Bridge11.h"
#include "Hooks.h"

#include <d3d9.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>

using Microsoft::WRL::ComPtr;

namespace xemfg_standalone
{
namespace
{
using CreateDeviceFn = HRESULT(STDMETHODCALLTYPE*)(IDirect3D9*, UINT, D3DDEVTYPE, HWND, DWORD, D3DPRESENT_PARAMETERS*, IDirect3DDevice9**);
using CreateDeviceExFn = HRESULT(STDMETHODCALLTYPE*)(IDirect3D9Ex*, UINT, D3DDEVTYPE, HWND, DWORD, D3DPRESENT_PARAMETERS*, D3DDISPLAYMODEEX*, IDirect3DDevice9Ex**);
using ReleaseFn = ULONG(STDMETHODCALLTYPE*)(IDirect3DDevice9*);
using ResetFn = HRESULT(STDMETHODCALLTYPE*)(IDirect3DDevice9*, D3DPRESENT_PARAMETERS*);
using ResetExFn = HRESULT(STDMETHODCALLTYPE*)(IDirect3DDevice9Ex*, D3DPRESENT_PARAMETERS*, D3DDISPLAYMODEEX*);
using PresentFn = HRESULT(STDMETHODCALLTYPE*)(IDirect3DDevice9*, const RECT*, const RECT*, HWND, const RGNDATA*);
using PresentExFn = HRESULT(STDMETHODCALLTYPE*)(IDirect3DDevice9Ex*, const RECT*, const RECT*, HWND, const RGNDATA*, DWORD);
using ChainPresentFn = HRESULT(STDMETHODCALLTYPE*)(IDirect3DSwapChain9*, const RECT*, const RECT*, HWND, const RGNDATA*, DWORD);

using CreateFn = IDirect3D9*(WINAPI*)(UINT);
using CreateExFn = HRESULT(WINAPI*)(UINT, IDirect3D9Ex**);
using CreateOn12Fn = IDirect3D9*(WINAPI*)(UINT, void*, UINT);
using CreateOn12ExFn = HRESULT(WINAPI*)(UINT, void*, UINT, IDirect3D9Ex**);

// Hooked where a function is first seen, by its address. A plain device and an Ex one may have functions of their own, so there can be two
template <class Fn>
struct Twice
{
	void* at[2]{};
	Fn original[2]{};
};
Twice<CreateDeviceFn> gCreateDevice;
Twice<CreateDeviceExFn> gCreateDeviceEx;
Twice<ReleaseFn> gRelease;
Twice<ResetFn> gReset;
Twice<ResetExFn> gResetEx;
Twice<PresentFn> gPresent;
Twice<PresentExFn> gPresentEx;
Twice<ChainPresentFn> gChainPresent;
CreateFn gCreate = nullptr;
CreateExFn gCreateEx = nullptr;
CreateOn12Fn gCreateOn12 = nullptr;
CreateOn12ExFn gCreateOn12Ex = nullptr;

std::mutex gLearning; // the ones above
std::mutex gMutex; // gCopier

int64_t Now() noexcept
{
	LARGE_INTEGER t{};
	QueryPerformanceCounter(&t);
	return t.QuadPart;
}
int64_t TicksPerSecond() noexcept
{
	static const int64_t f = [] { LARGE_INTEGER v{}; QueryPerformanceFrequency(&v); return v.QuadPart; }();
	return f;
}

class Copier
{
public:
	IDirect3DDevice9* Device() const noexcept { return device.load(std::memory_order_acquire); }
	ULONG Refs() const noexcept { return refs.load(std::memory_order_acquire); }
	uint64_t Taken() const noexcept { return bridge.Taken(); }
	void Drawn(uint64_t number, uint32_t ms) noexcept
	{
		if (bridge.Given(number))
			return;
		// What the game has drawn for this picture may still be with its driver. Left there, the graphics card would have nothing to do when
		// it is through with the picture before
		if (SUCCEEDED(flush->Issue(D3DISSUE_END)))
			flush->GetData(nullptr, 0u, D3DGETDATA_FLUSH);
		// Without the thread nobody else takes the picture on from here
		const int64_t until = Now() + TicksPerSecond() * ms / 1000;
		while (!threaded && !jobs.empty() && jobs.front().number <= number && Now() < until)
		{
			if (Finish(jobs.front(), 0u))
				jobs.pop_front();
			else
				SwitchToThread();
		}
		bridge.Drawn(number, ms);
	}
	LUID Adapter() const noexcept { return bridge.Adapter(); }

	// Where the host's device has to be for this one. Asked once per device
	bool Prepare(IDirect3DDevice9* d, const D3DDEVICE_CREATION_PARAMETERS& c) noexcept
	{
		if (prepared == d)
			return bridge.Device() != nullptr;
		Drop();
		prepared = d;
		shares = false;
		ComPtr<IDirect3DDevice9Ex> ex;
		ComPtr<IDirect3D9> parent;
		ComPtr<IDirect3D9Ex> parentEx;
		LUID luid{};
		if (SUCCEEDED(d->QueryInterface(IID_PPV_ARGS(&ex))) && SUCCEEDED(d->GetDirect3D(&parent)) && SUCCEEDED(parent.As(&parentEx)) &&
			SUCCEEDED(parentEx->GetAdapterLUID(c.AdapterOrdinal, &luid)))
			shares = bridge.Start(&luid);
		return shares || bridge.Start(nullptr);
	}

	bool Open(IDirect3DDevice9* d, uint32_t w, uint32_t h, bool threads, const Shared& s) noexcept
	{
		Drop();
		if (!bridge.Open(s))
			return false;
		const ULONG before = Count(d);
		HRESULT hr = S_OK;
		bool share = shares;
		for (uint32_t i = 0; SUCCEEDED(hr) && i < kSlots; ++i)
		{
			if (share)
			{
				HANDLE handle = nullptr;
				hr = d->CreateTexture(w, h, 1u, D3DUSAGE_RENDERTARGET, D3DFMT_A8R8G8B8, D3DPOOL_DEFAULT, &textures[i], &handle);
				if (SUCCEEDED(hr))
					hr = bridge.Device()->OpenSharedResource(handle, IID_PPV_ARGS(&there[i]));
				if (SUCCEEDED(hr))
					hr = textures[i]->GetSurfaceLevel(0u, &targets[i]);
				if (FAILED(hr) && i == 0u)
				{
					FrontLog("Direct3D 9: no shared texture (0x%08lx)", static_cast<unsigned long>(hr));
					there[0].Reset();
					textures[0].Reset();
					share = false;
					hr = S_OK;
				}
			}
			if (!share)
			{
				hr = d->CreateRenderTarget(w, h, D3DFMT_A8R8G8B8, D3DMULTISAMPLE_NONE, 0u, FALSE, &targets[i], nullptr);
				if (SUCCEEDED(hr))
					hr = d->CreateOffscreenPlainSurface(w, h, D3DFMT_A8R8G8B8, D3DPOOL_SYSTEMMEM, &reads[i], nullptr);
			}
			if (SUCCEEDED(hr))
				hr = d->CreateQuery(D3DQUERYTYPE_EVENT, &queries[i]);
		}
		if (SUCCEEDED(hr))
			hr = d->CreateQuery(D3DQUERYTYPE_EVENT, &flush);
		refs = Count(d) - before;
		threaded = threads;
		device.store(d, std::memory_order_release);
		if (FAILED(hr))
		{
			FrontLog("Direct3D 9: textures for the copies: 0x%08lx", static_cast<unsigned long>(hr));
			Drop();
			return false;
		}
		FrontLog("Direct3D 9: the picture goes %s, %s", share ? "through a shared texture" : "through system memory", threads ? "without a wait" : "one present later");
		if (threads && !thread)
			thread = CreateThread(nullptr, 0, [](void* self) -> DWORD { static_cast<Copier*>(self)->Work(); }, this, 0, nullptr);
		return !threads || thread;
	}

	bool Copy(IDirect3DDevice9* d, IDirect3DSurface9* back, const RECT* from, uint32_t slot, uint64_t number) noexcept
	{
		{
			std::scoped_lock lock(jobMutex);
			if (jobs.size() >= kSlots)
				return false; // the GPU is that far behind: leave this picture out
		}
		const uint32_t i = turn++ % kSlots;
		if (FAILED(d->StretchRect(back, from, targets[i].Get(), nullptr, D3DTEXF_NONE)))
			return false;
		if (reads[i] && FAILED(d->GetRenderTargetData(targets[i].Get(), reads[i].Get())))
			return false;
		if (FAILED(queries[i]->Issue(D3DISSUE_END)))
			return false;
		queries[i]->GetData(nullptr, 0u, D3DGETDATA_FLUSH); // on its way to the GPU
		{
			std::scoped_lock lock(jobMutex);
			jobs.push_back({ i, slot, number, Now() });
		}
		if (threaded)
			jobChanged.notify_all();
		return true;
	}

	// Without the thread
	void Poll() noexcept
	{
		while (!threaded && !jobs.empty() && Finish(jobs.front(), D3DGETDATA_FLUSH))
			jobs.pop_front();
	}

	// Everything of the device's: it is reset or goes away
	void Drop() noexcept
	{
		if (thread)
		{
			std::unique_lock lock(jobMutex);
			dropping = true;
			jobChanged.wait_for(lock, std::chrono::seconds(5), [&] { return jobs.empty(); });
		}
		device.store(nullptr, std::memory_order_release);
		for (uint32_t i = 0; i < kSlots; ++i)
		{
			queries[i].Reset();
			reads[i].Reset();
			targets[i].Reset();
			there[i].Reset();
			textures[i].Reset();
		}
		flush.Reset();
		bridge.Close();
		refs = 0u;
		std::scoped_lock lock(jobMutex);
		jobs.clear();
		dropping = false;
	}
	void Forget() noexcept { prepared = nullptr; }

private:
	struct Job
	{
		uint32_t i, slot;
		uint64_t number;
		int64_t since;
	};

	static ULONG Count(IDirect3DDevice9* d) noexcept
	{
		d->AddRef();
		return d->Release();
	}

	// True: done with it, handed on or given up
	bool Finish(const Job& job, DWORD flags) noexcept
	{
		if (dropping)
			return true;
		const HRESULT hr = queries[job.i]->GetData(nullptr, 0u, flags);
		if (hr == S_FALSE && Now() - job.since < TicksPerSecond())
			return false;
		if (hr != S_OK)
			return true;
		if (!reads[job.i])
		{
			bridge.Copy(there[job.i].Get(), job.slot, job.number);
			return true;
		}
		D3DLOCKED_RECT r{};
		if (SUCCEEDED(reads[job.i]->LockRect(&r, nullptr, D3DLOCK_READONLY)))
		{
			bridge.Write(r.pBits, static_cast<uint32_t>(r.Pitch), job.slot, job.number);
			reads[job.i]->UnlockRect();
		}
		return true;
	}

	[[noreturn]] void Work() noexcept
	{
		SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
		const HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
		for (;;)
		{
			Job job{};
			{
				std::unique_lock lock(jobMutex);
				jobChanged.wait(lock, [&] { return !jobs.empty(); });
				job = jobs.front(); // stays in the queue until it is done: Drop() waits for an empty one
			}
			while (!Finish(job, 0u))
			{
				LARGE_INTEGER due{};
				due.QuadPart = -2500; // 0.25 ms
				if (timer && SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE))
					WaitForSingleObject(timer, 10u);
				else
					Sleep(1);
			}
			{
				std::scoped_lock lock(jobMutex);
				if (!jobs.empty())
					jobs.pop_front();
			}
			jobChanged.notify_all();
		}
	}

	std::atomic<IDirect3DDevice9*> device{ nullptr };
	IDirect3DDevice9* prepared = nullptr; // only compared
	std::atomic<ULONG> refs{ 0u }; // of the device, that what is below holds
	bool shares = false, threaded = false;
	uint32_t turn = 0u;
	ComPtr<IDirect3DTexture9> textures[kSlots];
	ComPtr<IDirect3DSurface9> targets[kSlots], reads[kSlots];
	ComPtr<IDirect3DQuery9> queries[kSlots], flush; // flush: only there to send on what the game has drawn
	ComPtr<ID3D11Texture2D> there[kSlots];
	Bridge11 bridge;

	std::mutex jobMutex;
	std::condition_variable jobChanged;
	std::deque<Job> jobs;
	std::atomic<bool> dropping{ false };
	HANDLE thread = nullptr;
};

Copier& gCopier = *new Copier; // its thread runs until the process ends

void OnPresent(IDirect3DDevice9* device, IDirect3DSwapChain9* chain, const RECT* from, HWND over) noexcept
{
	Front& front = Front::Get();
	if (!front.Active())
		return;
	ComPtr<IDirect3DSwapChain9> first;
	if (!chain)
	{
		if (FAILED(device->GetSwapChain(0u, &first)))
			return;
		chain = first.Get();
	}
	D3DPRESENT_PARAMETERS pp{};
	D3DDEVICE_CREATION_PARAMETERS c{};
	ComPtr<IDirect3DSurface9> back;
	D3DSURFACE_DESC d{};
	if (FAILED(chain->GetPresentParameters(&pp)) || FAILED(device->GetCreationParameters(&c)) || FAILED(chain->GetBackBuffer(0u, D3DBACKBUFFER_TYPE_MONO, &back)) ||
		FAILED(back->GetDesc(&d)))
		return;

	Picture p{};
	p.api = Api::D3D9;
	p.window = over ? over : pp.hDeviceWindow ? pp.hDeviceWindow : c.hFocusWindow;
	p.width = from ? static_cast<uint32_t>(from->right - from->left) : d.Width;
	p.height = from ? static_cast<uint32_t>(from->bottom - from->top) : d.Height;
	DWORD owner = 0;
	GetWindowThreadProcessId(p.window, &owner);
	if (!p.window || p.width < 320u || p.height < 200u || p.width > d.Width || p.height > d.Height || owner != GetCurrentProcessId() ||
		!front.Mine(device, p.api, p.window, p.width, p.height))
		return;

	std::scoped_lock lock(gMutex);
	gCopier.Poll();
	if (!gCopier.Prepare(device, c))
		return;
	p.format = DXGI_FORMAT_B8G8R8A8_UNORM;
	p.colorSpace = DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
	p.adapter = gCopier.Adapter();
	p.exclusive = !pp.Windowed;
	switch (front.Next(p, gCopier.Taken(), [](uint64_t number, uint32_t ms) { gCopier.Drawn(number, ms); }))
	{
	case Step::Open:
		front.Opened(gCopier.Open(device, p.width, p.height, (c.BehaviorFlags & D3DCREATE_MULTITHREADED) != 0u, front.Handles()));
		break;
	case Step::Copy:
		if (gCopier.Device() == device && gCopier.Copy(device, back.Get(), from, front.Slot(), front.Number()))
			front.Handed();
		break;
	default:
		break;
	}
}

// Before a reset, which fails as long as anything is left in video memory, and when only the front still holds the device
void OnLeave(IDirect3DDevice9* device) noexcept
{
	Front& front = Front::Get();
	std::scoped_lock lock(gMutex);
	if (gCopier.Device() != device)
		return;
	if (front.IsMine(device))
		front.Leave();
	gCopier.Drop();
}

// Over exclusive fullscreen nothing can be shown, so the game gets a window that fills the screen
bool MakeWindowed(IDirect3D9* parent, UINT adapter, D3DDEVTYPE type, D3DPRESENT_PARAMETERS& p) noexcept
{
	if (p.Windowed || !Front::Get().Borderless())
		return false;
	p.Windowed = TRUE;
	p.FullScreen_RefreshRateInHz = 0u;
	if (p.PresentationInterval != D3DPRESENT_INTERVAL_IMMEDIATE && p.PresentationInterval > D3DPRESENT_INTERVAL_ONE)
		p.PresentationInterval = D3DPRESENT_INTERVAL_ONE;
	if (p.BackBufferFormat != D3DFMT_X8R8G8B8 && p.BackBufferFormat != D3DFMT_A8R8G8B8 &&
		(!parent || FAILED(parent->CheckDeviceType(adapter, type, D3DFMT_X8R8G8B8, p.BackBufferFormat, TRUE))))
		p.BackBufferFormat = D3DFMT_X8R8G8B8;
	return true;
}

void LearnDevice(IDirect3DDevice9* device) noexcept;

// What Direct3D filled in. That it is a window now stays between the two of us
void GiveBack(D3DPRESENT_PARAMETERS& game, const D3DPRESENT_PARAMETERS& mine) noexcept
{
	game.BackBufferWidth = mine.BackBufferWidth;
	game.BackBufferHeight = mine.BackBufferHeight;
	game.BackBufferFormat = mine.BackBufferFormat;
	game.BackBufferCount = mine.BackBufferCount;
}

template <int I>
HRESULT STDMETHODCALLTYPE HookCreateDevice(IDirect3D9* parent, UINT adapter, D3DDEVTYPE type, HWND focus, DWORD flags, D3DPRESENT_PARAMETERS* p, IDirect3DDevice9** device)
{
	if (Inside::Now() || !Front::Get().Active() || !p || (flags & D3DCREATE_ADAPTERGROUP_DEVICE))
		return gCreateDevice.original[I](parent, adapter, type, focus, flags, p, device);
	Inside inside;
	D3DPRESENT_PARAMETERS mine = *p;
	const bool changed = MakeWindowed(parent, adapter, type, mine);
	HRESULT hr = gCreateDevice.original[I](parent, adapter, type, focus, flags | D3DCREATE_MULTITHREADED, &mine, device);
	if (SUCCEEDED(hr))
	{
		GiveBack(*p, mine);
		if (changed)
			MakeBorderless(mine.hDeviceWindow ? mine.hDeviceWindow : focus);
	}
	else
		hr = gCreateDevice.original[I](parent, adapter, type, focus, flags, p, device);
	if (SUCCEEDED(hr))
		LearnDevice(*device);
	return hr;
}

template <int I>
HRESULT STDMETHODCALLTYPE HookCreateDeviceEx(IDirect3D9Ex* parent, UINT adapter, D3DDEVTYPE type, HWND focus, DWORD flags, D3DPRESENT_PARAMETERS* p, D3DDISPLAYMODEEX* mode,
	IDirect3DDevice9Ex** device)
{
	if (Inside::Now() || !Front::Get().Active() || !p || (flags & D3DCREATE_ADAPTERGROUP_DEVICE))
		return gCreateDeviceEx.original[I](parent, adapter, type, focus, flags, p, mode, device);
	Inside inside;
	D3DPRESENT_PARAMETERS mine = *p;
	const bool changed = MakeWindowed(parent, adapter, type, mine);
	HRESULT hr = gCreateDeviceEx.original[I](parent, adapter, type, focus, flags | D3DCREATE_MULTITHREADED, &mine, changed ? nullptr : mode, device);
	if (SUCCEEDED(hr))
	{
		GiveBack(*p, mine);
		if (changed)
			MakeBorderless(mine.hDeviceWindow ? mine.hDeviceWindow : focus);
	}
	else
		hr = gCreateDeviceEx.original[I](parent, adapter, type, focus, flags, p, mode, device);
	if (SUCCEEDED(hr))
		LearnDevice(*device);
	return hr;
}

// The same for Reset and ResetEx: reset is called with the parameters to use, and whether they are the front's
template <class Fn>
HRESULT ResetWith(IDirect3DDevice9* device, D3DPRESENT_PARAMETERS* p, const Fn& reset) noexcept
{
	Inside inside;
	OnLeave(device);
	ComPtr<IDirect3D9> parent;
	D3DDEVICE_CREATION_PARAMETERS c{};
	if (!p || FAILED(device->GetDirect3D(&parent)) || FAILED(device->GetCreationParameters(&c)))
		return reset(p, false);
	D3DPRESENT_PARAMETERS mine = *p;
	if (!MakeWindowed(parent.Get(), c.AdapterOrdinal, c.DeviceType, mine))
		return reset(p, false);
	const HRESULT hr = reset(&mine, true);
	if (FAILED(hr))
		return reset(p, false);
	GiveBack(*p, mine);
	MakeBorderless(mine.hDeviceWindow ? mine.hDeviceWindow : c.hFocusWindow);
	return hr;
}

template <int I>
HRESULT STDMETHODCALLTYPE HookReset(IDirect3DDevice9* device, D3DPRESENT_PARAMETERS* p)
{
	if (Inside::Now() || !Front::Get().Active())
		return gReset.original[I](device, p);
	return ResetWith(device, p, [device](D3DPRESENT_PARAMETERS* q, bool) { return gReset.original[I](device, q); });
}

template <int I>
HRESULT STDMETHODCALLTYPE HookResetEx(IDirect3DDevice9Ex* device, D3DPRESENT_PARAMETERS* p, D3DDISPLAYMODEEX* mode)
{
	if (Inside::Now() || !Front::Get().Active())
		return gResetEx.original[I](device, p, mode);
	return ResetWith(device, p, [device, mode](D3DPRESENT_PARAMETERS* q, bool changed) { return gResetEx.original[I](device, q, changed ? nullptr : mode); });
}

template <int I>
HRESULT STDMETHODCALLTYPE HookPresent(IDirect3DDevice9* device, const RECT* from, const RECT* to, HWND over, const RGNDATA* dirty)
{
	if (Inside::Now())
		return gPresent.original[I](device, from, to, over, dirty);
	Inside inside;
	OnPresent(device, nullptr, from, over);
	return gPresent.original[I](device, from, to, over, dirty);
}

template <int I>
HRESULT STDMETHODCALLTYPE HookPresentEx(IDirect3DDevice9Ex* device, const RECT* from, const RECT* to, HWND over, const RGNDATA* dirty, DWORD flags)
{
	if (Inside::Now())
		return gPresentEx.original[I](device, from, to, over, dirty, flags);
	Inside inside;
	OnPresent(device, nullptr, from, over);
	return gPresentEx.original[I](device, from, to, over, dirty, flags);
}

template <int I>
HRESULT STDMETHODCALLTYPE HookChainPresent(IDirect3DSwapChain9* chain, const RECT* from, const RECT* to, HWND over, const RGNDATA* dirty, DWORD flags)
{
	if (Inside::Now())
		return gChainPresent.original[I](chain, from, to, over, dirty, flags);
	Inside inside;
	ComPtr<IDirect3DDevice9> device;
	if (SUCCEEDED(chain->GetDevice(&device)))
		OnPresent(device.Get(), chain, from, over);
	device.Reset();
	return gChainPresent.original[I](chain, from, to, over, dirty, flags);
}

// The textures for the copies hold the device. When nobody else does any more, the game has let it go
template <int I>
ULONG STDMETHODCALLTYPE HookRelease(IDirect3DDevice9* device)
{
	const ULONG left = gRelease.original[I](device);
	if (left == 0u || Inside::Now() || device != gCopier.Device() || left != gCopier.Refs())
		return left;
	Inside inside;
	OnLeave(device);
	std::scoped_lock lock(gMutex);
	gCopier.Forget(); // the next device may have the same address
	return 0u;
}

template <class Fn>
bool Learn(Twice<Fn>& known, void* object, size_t index, Fn first, Fn second, const char* name) noexcept
{
	void* const function = Method(object, index);
	for (int i = 0; function && i < 2; ++i)
	{
		if (known.at[i] == function)
			return true;
		if (known.at[i])
			continue;
		known.at[i] = function;
		return HookFunction(function, i ? second : first, known.original[i], name);
	}
	return false;
}

// IDirect3DDevice9: Release 2, Reset 16, Present 17. IDirect3DDevice9Ex: PresentEx 121, ResetEx 132. IDirect3DSwapChain9: Present 3
void LearnDevice(IDirect3DDevice9* device) noexcept
{
	Inside inside; // what is released here isn't the game's
	ComPtr<IDirect3DDevice9Ex> ex;
	ComPtr<IDirect3DSwapChain9> chain;
	device->QueryInterface(IID_PPV_ARGS(&ex));
	device->GetSwapChain(0u, &chain);
	std::scoped_lock lock(gLearning);
	bool ok = Learn(gPresent, device, 17u, &HookPresent<0>, &HookPresent<1>, "Direct3D 9's Present") &&
		Learn(gReset, device, 16u, &HookReset<0>, &HookReset<1>, "Direct3D 9's Reset") && Learn(gRelease, device, 2u, &HookRelease<0>, &HookRelease<1>, "Direct3D 9's Release");
	if (chain)
		ok = Learn(gChainPresent, chain.Get(), 3u, &HookChainPresent<0>, &HookChainPresent<1>, "the Direct3D 9 swap chain's Present") && ok;
	if (ex)
		ok = Learn(gPresentEx, ex.Get(), 121u, &HookPresentEx<0>, &HookPresentEx<1>, "Direct3D 9's PresentEx") &&
			Learn(gResetEx, ex.Get(), 132u, &HookResetEx<0>, &HookResetEx<1>, "Direct3D 9's ResetEx") && ok;
	static bool said = false;
	if (!said)
		FrontLog("Direct3D 9: %s", ok ? "ready" : "not all hooks are in");
	said = true;
}

// IDirect3D9: CreateDevice 16. IDirect3D9Ex: CreateDeviceEx 20
void LearnParent(IDirect3D9* parent, IDirect3D9Ex* ex) noexcept
{
	std::scoped_lock lock(gLearning);
	Learn(gCreateDevice, parent, 16u, &HookCreateDevice<0>, &HookCreateDevice<1>, "Direct3D 9's CreateDevice");
	if (ex)
		Learn(gCreateDeviceEx, ex, 20u, &HookCreateDeviceEx<0>, &HookCreateDeviceEx<1>, "Direct3D 9's CreateDeviceEx");
}

IDirect3D9* WINAPI HookCreate(UINT version)
{
	IDirect3D9* const parent = gCreate(version);
	if (parent)
		LearnParent(parent, nullptr);
	return parent;
}
HRESULT WINAPI HookCreateEx(UINT version, IDirect3D9Ex** parent)
{
	const HRESULT hr = gCreateEx(version, parent);
	if (SUCCEEDED(hr) && parent && *parent)
		LearnParent(*parent, *parent);
	return hr;
}
IDirect3D9* WINAPI HookCreateOn12(UINT version, void* overrides, UINT count)
{
	IDirect3D9* const parent = gCreateOn12(version, overrides, count);
	if (parent)
		LearnParent(parent, nullptr);
	return parent;
}
HRESULT WINAPI HookCreateOn12Ex(UINT version, void* overrides, UINT count, IDirect3D9Ex** parent)
{
	const HRESULT hr = gCreateOn12Ex(version, overrides, count, parent);
	if (SUCCEEDED(hr) && parent && *parent)
		LearnParent(*parent, *parent);
	return hr;
}

// The game may have its device already. A small one of the front's own has the same functions. It draws nothing, so it needs no driver
void Probe() noexcept
{
	ProbeWindow window;
	ComPtr<IDirect3D9> parent;
	ComPtr<IDirect3D9Ex> parentEx;
	parent.Attach(gCreate ? gCreate(D3D_SDK_VERSION) : nullptr);
	if (gCreateEx)
		gCreateEx(D3D_SDK_VERSION, &parentEx);
	for (const D3DDEVTYPE type : { D3DDEVTYPE_NULLREF, D3DDEVTYPE_HAL })
	{
		D3DPRESENT_PARAMETERS p{};
		p.BackBufferWidth = p.BackBufferHeight = 64u;
		p.BackBufferFormat = D3DFMT_X8R8G8B8;
		p.BackBufferCount = 1u;
		p.SwapEffect = D3DSWAPEFFECT_DISCARD;
		p.hDeviceWindow = window;
		p.Windowed = TRUE;
		D3DPRESENT_PARAMETERS q = p;
		const DWORD flags = D3DCREATE_SOFTWARE_VERTEXPROCESSING | D3DCREATE_FPU_PRESERVE | D3DCREATE_NOWINDOWCHANGES;
		ComPtr<IDirect3DDevice9> device;
		ComPtr<IDirect3DDevice9Ex> deviceEx;
		const bool plain = parent && SUCCEEDED(parent->CreateDevice(D3DADAPTER_DEFAULT, type, window, flags, &p, &device));
		const bool ex = parentEx && SUCCEEDED(parentEx->CreateDeviceEx(D3DADAPTER_DEFAULT, type, window, flags, &q, nullptr, &deviceEx));
		if (plain)
			LearnDevice(device.Get());
		if (ex)
			LearnDevice(deviceEx.Get());
		Inside inside;
		device.Reset();
		deviceEx.Reset();
		if (plain || ex)
			break;
	}
	if (parent)
		LearnParent(parent.Get(), nullptr);
	if (parentEx)
		LearnParent(parentEx.Get(), parentEx.Get());
}
} // namespace

void InstallD3d9Front() noexcept
{
	const bool late = GetModuleHandleW(L"d3d9.dll") != nullptr;
	const HMODULE dll = SystemDll(L"d3d9.dll");
	if (!dll)
		return;
	HookFunction(reinterpret_cast<void*>(GetProcAddress(dll, "Direct3DCreate9")), &HookCreate, gCreate, "Direct3DCreate9");
	HookFunction(reinterpret_cast<void*>(GetProcAddress(dll, "Direct3DCreate9Ex")), &HookCreateEx, gCreateEx, "Direct3DCreate9Ex");
	if (void* const on12 = reinterpret_cast<void*>(GetProcAddress(dll, "Direct3DCreate9On12"))) // Windows 10 2004 and later
		HookFunction(on12, &HookCreateOn12, gCreateOn12, "Direct3DCreate9On12");
	if (void* const on12 = reinterpret_cast<void*>(GetProcAddress(dll, "Direct3DCreate9On12Ex")))
		HookFunction(on12, &HookCreateOn12Ex, gCreateOn12Ex, "Direct3DCreate9On12Ex");
	if (late)
		Probe();
}

} // namespace xemfg_standalone
