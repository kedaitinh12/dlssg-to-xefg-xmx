// SPDX-License-Identifier: GPL-3.0-or-later
//
// src/host/HostHold.cpp by itself: a game that works ahead of a graphics card, a swap chain that lets it, and how old what the player did is once the
// card is through with it. The card is a thread here that lets the queue go on, so that a picture takes it as long as it should on any machine.
// Included by standalone_test.cpp, after upscale_checks.h.

#include "../../src/host/HostHold.h"
#include "../../src/host/ReflexQueue.h"
#include "../../src/standalone/AfterPresent.h"

#include <thread>

namespace hold_checks
{
using upscale_checks::Bench;

inline double Ms()
{
	LARGE_INTEGER t{}, f{};
	QueryPerformanceCounter(&t);
	QueryPerformanceFrequency(&f);
	return static_cast<double>(t.QuadPart) * 1000.0 / static_cast<double>(f.QuadPart);
}
// Not by Sleep(1): that is a whole tick of Windows' clock, 15.6 ms, where nobody has asked for a shorter one. The game's 12 ms were 15.6 then and the
// card's 20 were 29 or 31, by where in a tick they began, and the frame rates said more about that than about the hold
inline void Until(double at)
{
	struct Timer
	{
		HANDLE handle = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
		~Timer()
		{
			if (handle)
				CloseHandle(handle);
		}
	};
	thread_local const Timer timer;
	for (double left = at - Ms(); left > 1.0; left = at - Ms())
	{
		LARGE_INTEGER due{};
		due.QuadPart = -static_cast<LONGLONG>((left - 0.7) * 10'000.0); // of 100 ns
		if (!timer.handle || !SetWaitableTimer(timer.handle, &due, 0, nullptr, nullptr, FALSE) || WaitForSingleObject(timer.handle, 1000u) != WAIT_OBJECT_0)
			Sleep(1);
	}
	while (Ms() < at)
		YieldProcessor();
}

// Lets three pictures wait, as DXGI does
class Chain final : public IDXGISwapChain1
{
public:
	Chain(ID3D12Fence* of) : drawn(of) {}
	~Chain() { CloseHandle(event); }
	uint64_t shown = 0u;
	uint32_t calls1 = 0u;

	HRESULT STDMETHODCALLTYPE Present(UINT, UINT flags) override
	{
		if (flags & DXGI_PRESENT_TEST)
			return S_OK;
		if (++shown > 3u && drawn->GetCompletedValue() < shown - 3u && SUCCEEDED(drawn->SetEventOnCompletion(shown - 3u, event)))
			WaitForSingleObject(event, 2000u);
		return S_OK;
	}
	HRESULT STDMETHODCALLTYPE Present1(UINT interval, UINT flags, const DXGI_PRESENT_PARAMETERS*) override { ++calls1; return Present(interval, flags); }

	HRESULT STDMETHODCALLTYPE QueryInterface(REFIID, void**) override { return E_NOINTERFACE; }
	ULONG STDMETHODCALLTYPE AddRef() override { return 1u; }
	ULONG STDMETHODCALLTYPE Release() override { return 1u; }
	HRESULT STDMETHODCALLTYPE SetPrivateData(REFGUID, UINT, const void*) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE SetPrivateDataInterface(REFGUID, const IUnknown*) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE GetPrivateData(REFGUID, UINT*, void*) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE GetParent(REFIID, void**) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE GetDevice(REFIID, void**) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE GetBuffer(UINT, REFIID, void**) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE SetFullscreenState(BOOL, IDXGIOutput*) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE GetFullscreenState(BOOL*, IDXGIOutput**) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE GetDesc(DXGI_SWAP_CHAIN_DESC*) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE ResizeBuffers(UINT, UINT, UINT, DXGI_FORMAT, UINT) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE ResizeTarget(const DXGI_MODE_DESC*) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE GetContainingOutput(IDXGIOutput**) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE GetFrameStatistics(DXGI_FRAME_STATISTICS*) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE GetLastPresentCount(UINT*) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE GetDesc1(DXGI_SWAP_CHAIN_DESC1*) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE GetFullscreenDesc(DXGI_SWAP_CHAIN_FULLSCREEN_DESC*) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE GetHwnd(HWND*) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE GetCoreWindow(REFIID, void**) override { return E_NOTIMPL; }
	BOOL STDMETHODCALLTYPE IsTemporaryMonoSupported() override { return FALSE; }
	HRESULT STDMETHODCALLTYPE GetRestrictToOutput(IDXGIOutput**) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE SetBackgroundColor(const DXGI_RGBA*) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE GetBackgroundColor(DXGI_RGBA*) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE SetRotation(DXGI_MODE_ROTATION) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE GetRotation(DXGI_MODE_ROTATION*) override { return E_NOTIMPL; }

private:
	ID3D12Fence* const drawn;
	HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
};

// The drivers' and Intel's side of what a game can sleep by itself with
struct DECLSPEC_UUID("44085fbe-e839-40c5-bf38-0ebc5ab4d0a6") AntiLag : public IUnknown
{
	virtual HRESULT STDMETHODCALLTYPE UpdateAntiLagState(void* data) = 0;
};
struct AntiLagMode
{
	uint32_t size = sizeof(AntiLagMode), version = 1u, mode = 0u;
	const char* control = nullptr;
	uint32_t controlLength = 0u, mostFps = 0u;
};
class Radeon final : public AntiLag
{
public:
	uint32_t mode = 2u, waits = 0u;
	HRESULT STDMETHODCALLTYPE QueryInterface(REFIID, void**) override { return E_NOINTERFACE; }
	ULONG STDMETHODCALLTYPE AddRef() override { return 1u; }
	ULONG STDMETHODCALLTYPE Release() override { return 1u; }
	HRESULT STDMETHODCALLTYPE UpdateAntiLagState(void* data) override
	{
		if (data)
			mode = static_cast<const AntiLagMode*>(data)->mode;
		else if (++waits; mode == 1u)
			Until(Ms() + 1.0);
		return S_OK;
	}
};
inline Radeon gRadeon;
inline std::atomic_bool gReflex = false, gGameSleeps = false, gXeLL = false;
inline int gContext; // XeLL's
inline HRESULT __cdecl MakeAntiLag(IUnknown* device, REFIID id, void** out)
{
	*out = device && id == __uuidof(AntiLag) ? static_cast<AntiLag*>(&gRadeon) : nullptr;
	return *out ? S_OK : E_NOINTERFACE;
}
inline int32_t __cdecl SleepStatus(IUnknown*, uint32_t* status) // NV_GET_SLEEP_STATUS_PARAMS_V1
{
	if (status[0] != (140u | 1u << 16u))
		return -9; // NVAPI_INCOMPATIBLE_STRUCT_VERSION
	reinterpret_cast<uint8_t*>(status)[4] = gReflex;
	reinterpret_cast<uint8_t*>(status)[12] = gGameSleeps;
	return 0;
}
inline void* __cdecl QueryNvapi(uint32_t id) { return id == 0xaef96ca1u ? reinterpret_cast<void*>(&SleepStatus) : nullptr; }
inline int32_t __cdecl XeLLMode(void* context, uint32_t* mode)
{
	mode[1] = gXeLL ? 1u : 0u;
	return context == &gContext ? 0 : -1;
}
__declspec(noinline) inline int32_t __cdecl XeLLSleep(void* context, uint32_t)
{
	if (context == &gContext && gXeLL)
		Until(Ms() + 1.0);
	return context == &gContext ? 0 : -1;
}
inline void* Drivers(const wchar_t* module, const char* name) noexcept
{
	const std::wstring at = module;
	const std::string is = name;
	return is == "nvapi_QueryInterface" && at.starts_with(L"nvapi") ? reinterpret_cast<void*>(&QueryNvapi) :
		is == "xellGetSleepMode" && at == L"libxell.dll" ? reinterpret_cast<void*>(&XeLLMode) :
		is == "xellSleep" && at == L"libxell.dll" ? reinterpret_cast<void*>(&XeLLSleep) :
		is == "AmdExtD3DCreateInterface" && at.starts_with(L"amdxc") ? reinterpret_cast<void*>(&MakeAntiLag) : nullptr;
}

struct Played
{
	double fps = 0.0, delay = 0.0;
};
// thinks: the game's own time for a picture. draws: the graphics card's
inline Played Play(Bench& bench, IDXGISwapChain1& chain, ID3D12Fence* gate, ID3D12Fence* drawn, uint64_t& number, double thinks, double draws, int pictures, void (*reads)() = nullptr)
{
	const uint64_t first = number;
	std::vector<double> read(static_cast<size_t>(pictures), 0.0), through(read);
	std::atomic<uint64_t> sent = first;
	std::thread card([&] {
		double free = 0.0;
		for (int i = 0; i < pictures; ++i)
		{
			while (sent.load(std::memory_order_acquire) < first + static_cast<uint64_t>(i) + 1u)
				YieldProcessor();
			Until(free = (std::max)(free, Ms()) + draws);
			gate->Signal(first + static_cast<uint64_t>(i) + 1u);
			through[static_cast<size_t>(i)] = Ms();
		}
	});
	for (int i = 0; i < pictures; ++i)
	{
		if (reads) // what a game does just before
			reads();
		read[static_cast<size_t>(i)] = Ms();
		Until(Ms() + thinks);
		++number;
		bench.queue->Wait(gate, number);
		bench.queue->Signal(drawn, number);
		sent.store(number, std::memory_order_release);
		if (i % 2 != 0) // games call either
		{
			const DXGI_PRESENT_PARAMETERS p{};
			chain.Present1(0u, 0u, &p);
		}
		else
			chain.Present(0u, 0u);
	}
	card.join();
	Played p;
	const size_t from = static_cast<size_t>(pictures) / 3u, last = static_cast<size_t>(pictures) - 1u;
	for (size_t i = from; i <= last; ++i)
		p.delay += (through[i] - read[i]) / static_cast<double>(last - from + 1u);
	p.fps = static_cast<double>(last - from) * 1000.0 / (through[last] - through[from]);
	return p;
}

// NVIDIA's driver, as far as it's asked which queue shows generated frames
inline ID3D12CommandQueue* gTold = nullptr;
inline int32_t gInitialized = 0, gAnswers = 0, gKind = 0;
inline void* Nvapi(const wchar_t* module, const char* name) noexcept
{
	static const auto query = +[](uint32_t id) -> void* {
		if (id == 0x0150e828u)
			return reinterpret_cast<void*>(+[]() -> int32_t { ++gInitialized; return 0; });
		if (id == 0x03d6e8cbu)
			return reinterpret_cast<void*>(+[](ID3D12CommandQueue* queue, int32_t kind) -> int32_t { gTold = queue, gKind = kind; return gAnswers; });
		return nullptr;
	};
	return std::wstring(module) == L"nvapi64.dll" && std::string(name) == "nvapi_QueryInterface" ? reinterpret_cast<void*>(query) : nullptr;
}
inline void Presents(Bench& bench)
{
	using xemfg_reflex::Told;
	ComPtr<ID3D12CommandQueue> shows;
	const D3D12_COMMAND_QUEUE_DESC q{};
	if (FAILED(bench.device->CreateCommandQueue(&q, IID_PPV_ARGS(&shows))))
		return Check("Reflex: a second queue", false);
	int32_t error = 0;
	const bool games = xemfg_reflex::TellOfQueue(shows.Get(), shows.Get(), error, &Nvapi) == Told::GamesOwn && xemfg_reflex::TellOfQueue(nullptr, shows.Get(), error, &Nvapi) == Told::GamesOwn && !gTold;
	const bool told = xemfg_reflex::TellOfQueue(shows.Get(), bench.queue.Get(), error, &Nvapi) == Told::Yes && gTold == shows.Get() && gKind == 1 && gInitialized == 1 && error == 0;
	gAnswers = -3;
	const bool refused = xemfg_reflex::TellOfQueue(shows.Get(), bench.queue.Get(), error, &Nvapi) == Told::Refused && error == -3;
	const bool without = xemfg_reflex::TellOfQueue(shows.Get(), bench.queue.Get(), error, +[](const wchar_t*, const char*) noexcept -> void* { return nullptr; }) == Told::NotHere;
	Check("Reflex: only XeFG's own queue is said to show generated frames", games && told && refused && without, std::to_string(games) + std::to_string(told) + std::to_string(refused) + std::to_string(without));

	xemfg_standalone::AfterPresent after;
	const bool off = !after.On();
	after.Send(shows.Get(), 0u); // nothing yet
	bool sent = after.Make(bench.device.Get()) && after.On();
	ComPtr<ID3D12Fence> fence;
	sent = sent && SUCCEEDED(bench.device->CreateFence(0u, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
	for (uint64_t turn = 0u; sent && turn < 12u; ++turn)
	{
		if (turn >= after.kLists && fence->GetCompletedValue() < turn - after.kLists + 1u)
			sent = SUCCEEDED(fence->SetEventOnCompletion(turn - after.kLists + 1u, bench.event)) && WaitForSingleObject(bench.event, 5000u) == WAIT_OBJECT_0;
		after.Send(shows.Get(), turn);
		sent = sent && SUCCEEDED(shows->Signal(fence.Get(), turn + 1u));
	}
	sent = sent && SUCCEEDED(fence->SetEventOnCompletion(12u, bench.event)) && WaitForSingleObject(bench.event, 5000u) == WAIT_OBJECT_0 && SUCCEEDED(bench.device->GetDeviceRemovedReason());
	Check("A time stamp behind each present", off && sent);
}

inline void Run()
{
	Bench bench;
	ComPtr<ID3D12Fence> gate, drawn;
	if (!bench.Open() || FAILED(bench.device->CreateFence(0u, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gate))) || FAILED(bench.device->CreateFence(0u, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&drawn))))
	{
		Check("Low latency: the bench opens", false);
		return;
	}
	Presents(bench);
	Chain chain(drawn.Get());
	IDXGISwapChain1* volatile seen = &chain; // called through its table, as a game does
	uint64_t number = 0u;
	const auto play = [&](double thinks, double draws, int pictures) { return Play(bench, *seen, gate.Get(), drawn.Get(), number, thinks, draws, pictures); };
	const auto say = [](const Played& was, const Played& is) {
		char text[120];
		std::snprintf(text, sizeof(text), "%.1f fps with %.1f ms, %.1f with %.1f without", is.fps, is.delay, was.fps, was.delay);
		return std::string(text);
	};
	static int logged;
	xemfg_hold::Attach(&chain, &chain, bench.queue.Get(), nullptr, [](const char*) noexcept { ++logged; });
	const Played ahead = play(4.0, 20.0, 60);
	const bool nothing = xemfg_hold::HeldMs() < 0.0 && !xemfg_hold::Why();
	xemfg_hold::Want(true);
	const Played held = play(4.0, 20.0, 90);
	const double heldMs = xemfg_hold::HeldMs();
	Check("Low latency: a game that works ahead waits less for the graphics card", nothing && !xemfg_hold::Why() && heldMs > 5.0 && held.delay < ahead.delay * 0.6 && held.fps > ahead.fps * 0.93 && logged == 1,
		say(ahead, held) + ", held for " + std::to_string(heldMs) + " ms");
	const Played quick = play(12.0, 4.0, 90);
	xemfg_hold::Want(false);
	const uint32_t calls = chain.calls1;
	const Played own = play(12.0, 4.0, 60);
	Check("Low latency: off, the game's calls go through as they were", xemfg_hold::HeldMs() < 0.0 && chain.calls1 == calls + 30u && chain.shown == number);
	// Each twice, with, without, without, with: without it the delay was between 25.2 and 30.5 ms in twelve runs, so one time alone says little
	const Played ownAgain = play(12.0, 4.0, 60);
	xemfg_hold::Want(true);
	const Played quickAgain = play(12.0, 4.0, 90);
	xemfg_hold::Want(false);
	const auto both = [](const Played& a, const Played& b) { Played p; p.fps = (a.fps + b.fps) / 2.0; p.delay = (a.delay + b.delay) / 2.0; return p; };
	const Played wanted = both(quick, quickAgain), plain = both(own, ownAgain);
	Check("Low latency: it does nothing where the game itself is the slow one", wanted.fps > plain.fps * 0.95 && wanted.delay < plain.delay + 1.5, say(plain, wanted));

	// A graphics card that doesn't go on
	xemfg_hold::Want(true);
	play(1.0, 2.0, 6);
	const uint64_t still = number;
	const double began = Ms();
	for (int i = 0; i < 4; ++i)
	{
		bench.queue->Wait(gate.Get(), ++number);
		bench.queue->Signal(drawn.Get(), number);
		if (i == 3)
			gate->Signal(still + 1u); // the swap chain lets three wait, so the first of them goes. The one before the last is still not drawn
		seen->Present(0u, 0u);
	}
	const double took = Ms() - began;
	const bool waited = took > 250.0 && took < 900.0;
	const bool gaveUp = xemfg_hold::Why() != nullptr;
	gate->Signal(number);
	// Against itself without the box: how fast this machine is at the time says nothing
	const Played after = play(4.0, 10.0, 30);
	xemfg_hold::Want(false);
	const Played loose = play(4.0, 10.0, 30);
	Check("Low latency: a graphics card that stands still is waited for a while, and then not any more", waited && gaveUp && after.fps > loose.fps * 0.6,
		std::to_string(took) + " ms, " + (gaveUp ? "gave up, " : "didn't give up, ") + say(loose, after));
	xemfg_hold::Detach(&chain);

	// One that is only slow: the picture before the last but one is through while the last but one is waited for. That is no reason to go on, and
	// counts as waited for in vain too
	xemfg_hold::Attach(&chain, &chain, bench.queue.Get(), nullptr, nullptr);
	xemfg_hold::Want(true);
	play(1.0, 2.0, 6);
	const uint64_t slow = number;
	double lasted = 0.0;
	for (int i = 0; i < 4; ++i)
	{
		bench.queue->Wait(gate.Get(), ++number);
		bench.queue->Signal(drawn.Get(), number);
		if (i < 3)
		{
			seen->Present(0u, 0u);
			continue;
		}
		gate->Signal(slow + 1u); // so that the swap chain takes it
		std::thread later([&] {
			Until(Ms() + 40.0);
			gate->Signal(slow + 2u);
		});
		const double from = Ms();
		seen->Present(0u, 0u);
		lasted = Ms() - from;
		later.join();
	}
	const bool gone = xemfg_hold::Why() != nullptr;
	gate->Signal(number);
	xemfg_hold::Want(false);
	xemfg_hold::Detach(&chain);
	Check("Low latency: an older picture that is through late isn't taken for the one before", gone && lasted > 90.0, std::to_string(lasted) + " ms, " + (gone ? "gave up" : "didn't give up"));

	// A game that sleeps by itself, with each of the three. They're asked every half second, which is 25 pictures here
	const auto update = +[] {
		AntiLag* volatile const driver = &gRadeon;
		driver->UpdateAntiLagState(nullptr);
	};
	const auto turn = [](uint32_t mode) {
		AntiLag* volatile const driver = &gRadeon;
		AntiLagMode data;
		data.mode = mode;
		driver->UpdateAntiLagState(&data);
	};
	const auto rests = [&](const char* with, void (*reads)()) {
		Play(bench, *seen, gate.Get(), drawn.Get(), number, 4.0, 20.0, 45, reads);
		const char* const why = xemfg_hold::Why();
		return why && std::string(why).find(with) != std::string::npos && xemfg_hold::HeldMs() == 0.0;
	};
	const auto holds = [&](void (*reads)()) {
		Play(bench, *seen, gate.Get(), drawn.Get(), number, 4.0, 20.0, 60, reads);
		return !xemfg_hold::Why() && xemfg_hold::HeldMs() > 5.0;
	};
	turn(1u); // before anything listens
	xemfg_hold::Want(true);
	xemfg_hold::Attach(&chain, &chain, bench.queue.Get(), nullptr, nullptr, &Drivers);
	const bool before = rests("Anti-Lag 2", update);
	turn(2u);
	const bool without = holds(update);
	turn(1u);
	const bool with = rests("Anti-Lag 2", update);
	Sleep(1100u); // the game doesn't call it any more, as in a menu
	const bool stopped = holds(nullptr);
	Check("Low latency: it rests while the game's Anti-Lag 2 is on", before && without && with && stopped && gRadeon.waits >= 150u,
		std::to_string(before) + std::to_string(without) + std::to_string(with) + std::to_string(stopped));
	gReflex = true; // by the driver's own setting: the game doesn't sleep
	const bool driver = holds(nullptr);
	gGameSleeps = true;
	const bool reflex = rests("Reflex", nullptr);
	gReflex = false;
	const bool reflexOff = holds(nullptr);
	Check("Low latency: it rests while the game's Reflex is on", driver && reflex && reflexOff, std::to_string(driver) + std::to_string(reflex) + std::to_string(reflexOff));
	gXeLL = true;
	const auto sleep = +[] {
		static int32_t(__cdecl* volatile const call)(void*, uint32_t) = &XeLLSleep;
		call(&gContext, 0u);
	};
	const bool xellForXeFg = holds(nullptr); // XeFG wants it on. The game doesn't sleep
	const bool xell = rests("XeLL", sleep);
	gXeLL = false;
	Sleep(1100u);
	const bool xellOff = holds(sleep);
	Check("Low latency: it rests while the game's XeLL is on", xellForXeFg && xell && xellOff, std::to_string(xellForXeFg) + std::to_string(xell) + std::to_string(xellOff));
	xemfg_hold::Want(false);
	xemfg_hold::Detach(&chain);
	Check("Low latency: nothing is left of it", !xemfg_hold::Why() && xemfg_hold::HeldMs() < 0.0 && seen->Present(0u, DXGI_PRESENT_TEST) == S_OK);
	if (bench.fence && SUCCEEDED(bench.queue->Signal(bench.fence.Get(), ++bench.done)) && SUCCEEDED(bench.fence->SetEventOnCompletion(bench.done, bench.event)))
		WaitForSingleObject(bench.event, 5000u);
}
} // namespace hold_checks
