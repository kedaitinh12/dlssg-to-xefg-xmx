// SPDX-License-Identifier: GPL-3.0-or-later
//
// Direct3D 8: the picture is the first back buffer at Present, as in front/D3d9Front.cpp. Nothing of Direct3D 8 can be shared with another API and it has
// no signal for when a copy is done, so the picture goes through system memory, and reading it there waits for the graphics card. That is through with a
// game of that age in a moment. Windows has Direct3D 8 for 32-bit programs only. A game with a wrapper to a newer API beside it is that API's.
//
// FindInterface: the picture as it was before the interface is kept on the graphics card and comes back beside the finished one, so both are
// compared at once. InterfacePolicy.h says before which draw that is.

#include "Bridge11.h"
#include "Direct3D8.h"
#include "Hooks.h"
#include "OldPixels.h"
#include "../InterfacePolicy.h"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace xemfg_standalone
{
namespace
{
using namespace direct3d8;

using CreateDeviceFn = HRESULT(STDMETHODCALLTYPE*)(Direct3D*, UINT, DWORD, HWND, DWORD, PresentParameters*, Device**);
using ReleaseFn = ULONG(STDMETHODCALLTYPE*)(Device*);
using ResetFn = HRESULT(STDMETHODCALLTYPE*)(Device*, PresentParameters*);
using PresentFn = HRESULT(STDMETHODCALLTYPE*)(Device*, const RECT*, const RECT*, HWND, const RGNDATA*);
using ChainPresentFn = HRESULT(STDMETHODCALLTYPE*)(SwapChain*, const RECT*, const RECT*, HWND, const RGNDATA*);
using SetTargetFn = HRESULT(STDMETHODCALLTYPE*)(Device*, Surface*, Surface*);
using DrawFn = HRESULT(STDMETHODCALLTYPE*)(Device*, DWORD, UINT, UINT);
using DrawIndexedFn = HRESULT(STDMETHODCALLTYPE*)(Device*, DWORD, UINT, UINT, UINT, UINT);
using DrawUpFn = HRESULT(STDMETHODCALLTYPE*)(Device*, DWORD, UINT, const void*, UINT);
using DrawIndexedUpFn = HRESULT(STDMETHODCALLTYPE*)(Device*, DWORD, UINT, UINT, UINT, const void*, DWORD, const void*, UINT);

CreateFn gCreate = nullptr;
Twice<CreateDeviceFn> gCreateDevice;
Twice<ReleaseFn> gRelease;
Twice<ResetFn> gReset;
Twice<PresentFn> gPresent;
Twice<ChainPresentFn> gChainPresent;
// Only with FindInterface=1
Twice<SetTargetFn> gSetTarget;
Twice<DrawFn> gDraw;
Twice<DrawIndexedFn> gDrawIndexed;
Twice<DrawUpFn> gDrawUp;
Twice<DrawIndexedUpFn> gDrawIndexedUp;

std::mutex gLearning; // the ones above
std::mutex gMutex;    // what is below

OldPixels PixelsOf(DWORD format) noexcept
{
	switch (format)
	{
	case kA8R8G8B8:
	case kX8R8G8B8: return OldPixels::Bits32;
	case kR8G8B8: return OldPixels::Bits24;
	case kR5G6B5: return OldPixels::Bits565;
	case kX1R5G5B5:
	case kA1R5G5B5: return OldPixels::Bits555;
	default: return OldPixels::None;
	}
}

// What a device shows on. Direct3D 8 doesn't tell it afterwards
struct Shown
{
	Device* device = nullptr; // only compared
	HWND window = nullptr;
	bool windowed = true;
};
Shown gShown;

class Copier8
{
public:
	Device* Of() const noexcept { return device.load(std::memory_order_acquire); }
	ULONG Refs() const noexcept { return refs.load(std::memory_order_acquire); }
	uint64_t Taken() const noexcept { return bridge.Taken(); }
	void Drawn(uint64_t number, uint32_t ms) noexcept { bridge.Drawn(number, ms); }
	LUID Adapter() const noexcept { return bridge.Adapter(); }
	bool Prepare() noexcept { return bridge.Device() || bridge.Start(nullptr); }

	bool Open(Device* d, const SurfaceDesc& of, uint32_t w, uint32_t h, const Shared& s) noexcept
	{
		Drop();
		if (!bridge.Open(s))
			return false;
		const ULONG before = Count(d);
		width = w;
		height = h;
		pixels = PixelsOf(of.format);
		HRESULT hr = d->CreateImageSurface(w, h, of.format, &read);
		if (SUCCEEDED(hr) && s.without[0])
		{
			ComPtr<Surface> back, target;
			hr = d->GetBackBuffer(0u, 0u, &back);
			if (SUCCEEDED(hr))
				hr = d->CreateRenderTarget(w, h, of.format, 0u, FALSE, &kept);
			if (SUCCEEDED(hr))
				hr = d->CreateImageSurface(w, h, of.format, &readKept);
			picture = back.Get(); // only compared
			onPicture.store(SUCCEEDED(d->GetRenderTarget(&target)) && target.Get() == back.Get(), std::memory_order_relaxed);
			rule = {};
			said = Said::Nothing;
		}
		try
		{
			if (pixels != OldPixels::Bits32)
				wide.resize(static_cast<size_t>(w) * h);
		}
		catch (...)
		{
			hr = E_OUTOFMEMORY;
		}
		refs = Count(d) - before;
		device.store(d, std::memory_order_release);
		if (FAILED(hr))
		{
			FrontLog("Direct3D 8: surfaces for the copies: 0x%08lx", static_cast<unsigned long>(hr));
			Drop();
			return false;
		}
		FrontLog("Direct3D 8: the picture goes through system memory, %u bits a pixel", BytesOf(pixels) * 8u);
		return true;
	}

	// without: whether the picture as it was before its interface goes with it
	bool Copy(Device* d, Surface* back, const RECT* from, uint32_t slot, uint64_t number, bool& without) noexcept
	{
		const POINT corner{};
		if (FAILED(from ? d->CopyRects(back, from, 1u, read.Get(), &corner) : d->CopyRects(back, nullptr, 0u, read.Get(), nullptr)))
			return false;
		const bool had = kept && rule.Shown() && SUCCEEDED(d->CopyRects(kept.Get(), nullptr, 0u, readKept.Get(), nullptr));
		LockedRect r{}, k{};
		if (FAILED(read->LockRect(&r, nullptr, kReadOnly)))
			return false;
		if (had && SUCCEEDED(readKept->LockRect(&k, nullptr, kReadOnly)))
		{
			Compare(r, k);
			without = rule.Sure() && Write(k, [&](const void* rows, uint32_t pitch) { return bridge.WriteWithout(rows, pitch, slot); });
			readKept->UnlockRect();
			Say();
		}
		const bool given = Write(r, [&](const void* rows, uint32_t pitch) { return bridge.Write(rows, pitch, slot, number); });
		read->UnlockRect();
		return given;
	}

	// Everything of the device's: it is reset or goes away
	void Drop() noexcept
	{
		device.store(nullptr, std::memory_order_release);
		read.Reset();
		readKept.Reset();
		kept.Reset();
		picture = nullptr;
		bridge.Close();
		refs = 0u;
	}

	bool Watches(Device* d) const noexcept { return d == device.load(std::memory_order_acquire) && kept && onPicture.load(std::memory_order_relaxed); }
	void Target(Device* d, Surface* target) noexcept
	{
		if (target && d == device.load(std::memory_order_relaxed))
			onPicture.store(target == picture, std::memory_order_relaxed);
	}
	// Before a draw onto the picture
	void Draw(Device* d) noexcept
	{
		DWORD blend = FALSE, z = TRUE, compare = 0u;
		d->GetRenderState(kAlphaBlend, &blend);
		d->GetRenderState(kZEnable, &z);
		d->GetRenderState(kZFunc, &compare);
		if (rule.Draw(blend != FALSE && (z == FALSE || compare == 8u))) // D3DCMP_ALWAYS
			d->CopyRects(picture, nullptr, 0u, kept.Get(), nullptr);
	}

private:
	enum class Said : uint32_t { Nothing, Found, Never };

	static ULONG Count(Device* d) noexcept
	{
		d->AddRef();
		return d->Release();
	}
	template <class Give>
	bool Write(const LockedRect& r, const Give& give) noexcept
	{
		if (pixels == OldPixels::Bits32)
			return give(r.bits, static_cast<uint32_t>(r.pitch));
		for (uint32_t y = 0u; y < height; ++y)
			Widen(pixels, static_cast<const uint8_t*>(r.bits) + static_cast<ptrdiff_t>(r.pitch) * y, wide.data() + static_cast<size_t>(width) * y, width);
		return give(wide.data(), width * 4u);
	}
	void Compare(const LockedRect& r, const LockedRect& k) noexcept
	{
		const uint32_t bytes = BytesOf(pixels);
		InterfaceRule::Cells differ;
		for (uint32_t y = 0u; y < InterfaceRule::kDown; ++y)
			for (uint32_t x = 0u; x < InterfaceRule::kAcross; ++x)
			{
				const size_t px = (2u * x + 1u) * width / (2u * InterfaceRule::kAcross) * static_cast<size_t>(bytes);
				const ptrdiff_t py = (2u * y + 1u) * height / (2u * InterfaceRule::kDown);
				uint32_t a = 0u, b = 0u;
				Widen(pixels, static_cast<const uint8_t*>(r.bits) + py * r.pitch + px, &a, 1u);
				Widen(pixels, static_cast<const uint8_t*>(k.bits) + py * k.pitch + px, &b, 1u);
				for (uint32_t c = 0u; c < 24u; c += 8u)
					if (std::abs(static_cast<int>(a >> c & 255u) - static_cast<int>(b >> c & 255u)) > 10)
						differ.set(static_cast<size_t>(y) * InterfaceRule::kAcross + x);
			}
		rule.Compared(differ);
	}
	void Say() noexcept
	{
		const Said now = rule.GaveUp() ? Said::Never : rule.Sure() ? Said::Found : said;
		if (now == said)
			return;
		said = now;
		if (now == Said::Found)
			FrontLog("Direct3D 8: the picture without the interface is found, before draw %u over the scene", rule.Skipped() + 1u);
		else
			FrontLog("Direct3D 8: the interface isn't told apart from the scene");
	}

	std::atomic<Device*> device{ nullptr };
	std::atomic<ULONG> refs{ 0u }; // of the device, that what is below holds
	std::atomic<bool> onPicture{ false };
	uint32_t width = 0u, height = 0u;
	OldPixels pixels = OldPixels::None;
	ComPtr<Surface> read, kept, readKept;
	Surface* picture = nullptr; // the device's, as long as that isn't reset
	std::vector<uint32_t> wide;
	InterfaceRule rule;
	Said said = Said::Nothing;
	Bridge11 bridge;
};
Copier8& gCopier = *new Copier8; // the hooks may be called as long as the process is there

void Once(bool& said, const char* what) noexcept
{
	if (!std::exchange(said, true))
		FrontLog("Direct3D 8: %s", what);
}

void OnPresent(Device* device, SwapChain* chain, const RECT* from, HWND over) noexcept
{
	Front& front = Front::Get();
	if (!front.Active())
		return;
	CreationParameters c{};
	ComPtr<Surface> back;
	SurfaceDesc d{};
	if (FAILED(device->GetCreationParameters(&c)) || FAILED(chain ? chain->GetBackBuffer(0u, 0u, &back) : device->GetBackBuffer(0u, 0u, &back)) || FAILED(back->GetDesc(&d)))
		return;

	std::scoped_lock lock(gMutex);
	const bool known = gShown.device == device;
	Picture p{};
	p.api = Api::D3D8;
	p.window = over ? over : known && gShown.window ? gShown.window : c.focus;
	p.width = from ? static_cast<uint32_t>(from->right - from->left) : d.width;
	p.height = from ? static_cast<uint32_t>(from->bottom - from->top) : d.height;
	DWORD owner = 0;
	GetWindowThreadProcessId(p.window, &owner);
	if (!p.window || p.width < 320u || p.height < 200u || p.width > d.width || p.height > d.height || owner != GetCurrentProcessId() ||
		!front.Mine(device, p.api, p.window, p.width, p.height))
		return;
	static bool saidSamples = false, saidFormat = false;
	if (d.multiSample != 0u)
		return Once(saidSamples, "the picture can't be read while the game smooths its edges itself. Turn anti-aliasing off in the game, or in the graphics card's settings");
	if (PixelsOf(d.format) == OldPixels::None)
		return Once(saidFormat, "a picture of this format can't be read");
	if (!gCopier.Prepare())
		return;
	p.format = DXGI_FORMAT_B8G8R8A8_UNORM;
	p.colorSpace = DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
	p.adapter = gCopier.Adapter();
	p.exclusive = known && !gShown.windowed;
	p.flags = WantsInterface() && !from && !chain ? kRequestWithout : 0u;
	switch (front.Next(p, gCopier.Taken(), [](uint64_t number, uint32_t ms) { gCopier.Drawn(number, ms); }))
	{
	case Step::Open:
		front.Opened(gCopier.Open(device, d, p.width, p.height, front.Handles()));
		break;
	case Step::Copy:
	{
		bool without = false;
		if (gCopier.Of() == device && gCopier.Copy(device, back.Get(), from, front.Slot(), front.Number(), without))
		{
			front.Without(without);
			front.Handed();
		}
		break;
	}
	default:
		break;
	}
}

// Before a reset, which fails as long as anything is left in video memory, and when only the front still holds the device
void OnLeave(Device* device) noexcept
{
	Front& front = Front::Get();
	std::scoped_lock lock(gMutex);
	if (gCopier.Of() != device)
		return;
	if (front.IsMine(device))
		front.Leave();
	gCopier.Drop();
}

// Over exclusive fullscreen nothing can be shown, so the game gets a window that fills the screen. Direct3D 8 shows a window's picture only in the
// desktop's own format, which has 32 bits
bool MakeWindowed(Direct3D* parent, UINT adapter, DWORD type, PresentParameters& p) noexcept
{
	if (p.windowed || !parent || !Front::Get().Borderless())
		return false;
	if (p.format != kX8R8G8B8 && (p.format != kA8R8G8B8 || FAILED(parent->CheckDeviceType(adapter, type, kX8R8G8B8, p.format, TRUE))))
	{
		if ((p.flags & kLockableBackBuffer) != 0u && BytesOf(PixelsOf(p.format)) != 4u)
			return false; // it writes into it by itself, in its own format
		p.format = kX8R8G8B8;
	}
	p.windowed = TRUE;
	p.refreshRate = 0u;
	p.interval = 0u;
	return true;
}

void Remember(Device* device, HWND focus, const PresentParameters& p) noexcept
{
	std::scoped_lock lock(gMutex);
	gShown = { device, p.window ? p.window : focus, p.windowed != FALSE };
}
// What Direct3D filled in. That it is a window now stays between the two of us
void GiveBack(PresentParameters& game, const PresentParameters& mine) noexcept
{
	game.width = mine.width;
	game.height = mine.height;
	game.format = mine.format;
	game.count = mine.count;
}

void LearnDevice(Device* device) noexcept;

template <int I>
HRESULT STDMETHODCALLTYPE HookCreateDevice(Direct3D* parent, UINT adapter, DWORD type, HWND focus, DWORD behavior, PresentParameters* p, Device** device)
{
	if (Inside::Now() || !Front::Get().Active() || !p || !device)
		return gCreateDevice.original[I](parent, adapter, type, focus, behavior, p, device);
	Inside inside;
	PresentParameters mine = *p;
	const bool changed = MakeWindowed(parent, adapter, type, mine);
	// A pure device doesn't say what its states are
	HRESULT hr = gCreateDevice.original[I](parent, adapter, type, focus, WantsInterface() ? behavior & ~kPure : behavior, &mine, device);
	if (SUCCEEDED(hr))
	{
		GiveBack(*p, mine);
		Remember(*device, focus, mine);
		if (changed)
			MakeBorderless(mine.window ? mine.window : focus);
	}
	else if (SUCCEEDED(hr = gCreateDevice.original[I](parent, adapter, type, focus, behavior, p, device)))
		Remember(*device, focus, *p);
	if (SUCCEEDED(hr))
		LearnDevice(*device);
	return hr;
}

template <int I>
HRESULT STDMETHODCALLTYPE HookReset(Device* device, PresentParameters* p)
{
	if (Inside::Now() || !Front::Get().Active() || !p)
		return gReset.original[I](device, p);
	Inside inside;
	OnLeave(device);
	CreationParameters c{};
	device->GetCreationParameters(&c);
	PresentParameters mine = *p;
	bool changed = false;
	{
		ComPtr<Direct3D> parent;
		device->GetDirect3D(&parent);
		changed = MakeWindowed(parent.Get(), c.adapter, c.type, mine);
	}
	HRESULT hr = gReset.original[I](device, &mine);
	if (SUCCEEDED(hr))
	{
		GiveBack(*p, mine);
		Remember(device, c.focus, mine);
		if (changed)
			MakeBorderless(mine.window ? mine.window : c.focus);
	}
	else if (changed && SUCCEEDED(hr = gReset.original[I](device, p)))
		Remember(device, c.focus, *p);
	return hr;
}

template <int I>
HRESULT STDMETHODCALLTYPE HookPresent(Device* device, const RECT* from, const RECT* to, HWND over, const RGNDATA* dirty)
{
	if (Inside::Now())
		return gPresent.original[I](device, from, to, over, dirty);
	Inside inside;
	OnPresent(device, nullptr, from, over);
	return gPresent.original[I](device, from, to, over, dirty);
}

// A chain doesn't say whose it is, so its back buffer is asked: IDirect3DSurface8's GetDevice 3
template <int I>
HRESULT STDMETHODCALLTYPE HookChainPresent(SwapChain* chain, const RECT* from, const RECT* to, HWND over, const RGNDATA* dirty)
{
	if (Inside::Now())
		return gChainPresent.original[I](chain, from, to, over, dirty);
	Inside inside;
	{
		ComPtr<Surface> back;
		ComPtr<Device> device;
		if (over && SUCCEEDED(chain->GetBackBuffer(0u, 0u, &back)) &&
			SUCCEEDED(reinterpret_cast<HRESULT(STDMETHODCALLTYPE*)(Surface*, Device**)>(Method(back.Get(), 3u))(back.Get(), &device)))
			OnPresent(device.Get(), chain, from, over);
	}
	return gChainPresent.original[I](chain, from, to, over, dirty);
}

// The surfaces for the copies hold the device. When nobody else does any more, the game has let it go
template <int I>
ULONG STDMETHODCALLTYPE HookRelease(Device* device)
{
	const ULONG left = gRelease.original[I](device);
	if (left == 0u || Inside::Now() || device != gCopier.Of() || left != gCopier.Refs())
		return left;
	Inside inside;
	OnLeave(device);
	std::scoped_lock lock(gMutex);
	gShown = {}; // the next device may have the same address
	return 0u;
}

void OnDraw(Device* device) noexcept
{
	if (!gCopier.Watches(device) || Inside::Now())
		return;
	Inside inside;
	gCopier.Draw(device);
}
template <int I>
HRESULT STDMETHODCALLTYPE HookSetTarget(Device* device, Surface* target, Surface* depth)
{
	const HRESULT hr = gSetTarget.original[I](device, target, depth);
	if (SUCCEEDED(hr))
		gCopier.Target(device, target);
	return hr;
}
template <int I>
HRESULT STDMETHODCALLTYPE HookDraw(Device* device, DWORD type, UINT first, UINT count)
{
	OnDraw(device);
	return gDraw.original[I](device, type, first, count);
}
template <int I>
HRESULT STDMETHODCALLTYPE HookDrawIndexed(Device* device, DWORD type, UINT least, UINT vertices, UINT first, UINT count)
{
	OnDraw(device);
	return gDrawIndexed.original[I](device, type, least, vertices, first, count);
}
template <int I>
HRESULT STDMETHODCALLTYPE HookDrawUp(Device* device, DWORD type, UINT count, const void* data, UINT stride)
{
	OnDraw(device);
	return gDrawUp.original[I](device, type, count, data, stride);
}
template <int I>
HRESULT STDMETHODCALLTYPE HookDrawIndexedUp(Device* device, DWORD type, UINT least, UINT vertices, UINT count, const void* indices, DWORD format, const void* data, UINT stride)
{
	OnDraw(device);
	return gDrawIndexedUp.original[I](device, type, least, vertices, count, indices, format, data, stride);
}

// IDirect3DDevice8: Release 2, CreateAdditionalSwapChain 13, Reset 14, Present 15, SetRenderTarget 31, DrawPrimitive 70, DrawIndexedPrimitive 71,
// DrawPrimitiveUP 72, DrawIndexedPrimitiveUP 73. IDirect3DSwapChain8: Present 3
void LearnDevice(Device* device) noexcept
{
	Inside inside; // what is released here isn't the game's
	std::scoped_lock lock(gLearning);
	bool ok = Learn(gPresent, device, 15u, &HookPresent<0>, &HookPresent<1>, "Direct3D 8's Present") &&
		Learn(gReset, device, 14u, &HookReset<0>, &HookReset<1>, "Direct3D 8's Reset") && Learn(gRelease, device, 2u, &HookRelease<0>, &HookRelease<1>, "Direct3D 8's Release");
	if (WantsInterface())
		ok = Learn(gSetTarget, device, 31u, &HookSetTarget<0>, &HookSetTarget<1>, "Direct3D 8's SetRenderTarget") &&
			Learn(gDraw, device, 70u, &HookDraw<0>, &HookDraw<1>, "Direct3D 8's DrawPrimitive") &&
			Learn(gDrawIndexed, device, 71u, &HookDrawIndexed<0>, &HookDrawIndexed<1>, "Direct3D 8's DrawIndexedPrimitive") &&
			Learn(gDrawUp, device, 72u, &HookDrawUp<0>, &HookDrawUp<1>, "Direct3D 8's DrawPrimitiveUP") &&
			Learn(gDrawIndexedUp, device, 73u, &HookDrawIndexedUp<0>, &HookDrawIndexedUp<1>, "Direct3D 8's DrawIndexedPrimitiveUP") && ok;
	// A chain of its own, which only few games have: a small one shows where its function is
	PresentParameters p{};
	p.width = p.height = 64u;
	p.format = kX8R8G8B8;
	p.swapEffect = kSwapDiscard;
	p.windowed = TRUE;
	CreationParameters c{};
	device->GetCreationParameters(&c);
	p.window = c.focus;
	ComPtr<SwapChain> chain;
	if (!gChainPresent.at[0] && SUCCEEDED(device->CreateAdditionalSwapChain(&p, &chain)))
		ok = Learn(gChainPresent, chain.Get(), 3u, &HookChainPresent<0>, &HookChainPresent<1>, "the Direct3D 8 swap chain's Present") && ok;
	static bool said = false;
	Once(said, ok ? "ready" : "not all hooks are in");
}

Direct3D* WINAPI HookCreate(UINT version)
{
	Direct3D* const parent = gCreate(version);
	if (parent)
	{
		std::scoped_lock lock(gLearning);
		Learn(gCreateDevice, parent, 15u, &HookCreateDevice<0>, &HookCreateDevice<1>, "Direct3D 8's CreateDevice");
	}
	return parent;
}

// The game may have its device already. A small one of the front's own has the same functions
void Probe() noexcept
{
	ProbeWindow window;
	Inside inside;
	ComPtr<Direct3D> parent;
	parent.Attach(HookCreate(kSdkVersion));
	if (!parent)
		return;
	PresentParameters p{};
	p.width = p.height = 64u;
	p.format = kX8R8G8B8;
	p.count = 1u;
	p.swapEffect = kSwapDiscard;
	p.window = window;
	p.windowed = TRUE;
	ComPtr<Device> device;
	if (SUCCEEDED(parent->CreateDevice(0u, kHardware, window, kSoftwareVertices, &p, &device)))
		LearnDevice(device.Get());
}
} // namespace

void InstallD3d8Front() noexcept
{
	const bool late = GetModuleHandleW(L"d3d8.dll") != nullptr;
	const HMODULE dll = SystemDll(L"d3d8.dll"); // not there in 64-bit programs
	if (!dll || !HookFunction(reinterpret_cast<void*>(GetProcAddress(dll, "Direct3DCreate8")), &HookCreate, gCreate, "Direct3DCreate8"))
		return;
	if (late)
		Probe();
}

} // namespace xemfg_standalone
