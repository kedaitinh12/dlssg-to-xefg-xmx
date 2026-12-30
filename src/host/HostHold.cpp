// SPDX-License-Identifier: GPL-3.0-or-later
#include "HostHold.h"

#include "../standalone/PacerPolicy.h"

#include <MinHook.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>

namespace xemfg_hold
{
namespace
{
using Microsoft::WRL::ComPtr;

constexpr DWORD kMostMs = 100u;     // that a picture before is waited for
constexpr uint32_t kLateMost = 3u;  // times in a row that this wasn't enough
constexpr size_t kPresent = 8u, kPresent1 = 22u;
constexpr size_t kPast = 8u;
constexpr double kAskSeconds = 0.5; // between two looks at whether the game sleeps by itself

int64_t Now() noexcept
{
	LARGE_INTEGER t{};
	QueryPerformanceCounter(&t);
	return t.QuadPart;
}
int64_t Second() noexcept
{
	static const int64_t f = [] { LARGE_INTEGER v{}; QueryPerformanceFrequency(&v); return v.QuadPart; }();
	return f;
}

struct Event
{
	HANDLE handle = CreateEventW(nullptr, FALSE, FALSE, nullptr);
	~Event()
	{
		if (handle)
			CloseHandle(handle);
	}
	Event() = default;
	Event(const Event&) = delete;
	Event& operator=(const Event&) = delete;
};

// To about a tenth of a millisecond, without keeping a processor busy for longer than that
void WaitUntil(int64_t at) noexcept
{
	thread_local const HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
	for (;;)
	{
		const int64_t left = (at - Now()) * 10'000'000 / Second(); // of 100 ns
		if (left <= 0)
			return;
		if (left < 2'000)
		{
			YieldProcessor();
			continue;
		}
		LARGE_INTEGER due{};
		due.QuadPart = -(std::min<int64_t>)(left - 1'000, 1'000'000);
		if (!timer || !SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE) || WaitForSingleObject(timer, 200u) != WAIT_OBJECT_0)
			Sleep(1);
	}
}

void* FindLoaded(const wchar_t* module, const char* name) noexcept
{
	const HMODULE at = GetModuleHandleW(module);
	return at ? reinterpret_cast<void*>(GetProcAddress(at, name)) : nullptr;
}

bool Put(void** slot, void* method) noexcept
{
	DWORD before = 0u;
	if (!VirtualProtect(slot, sizeof(void*), PAGE_READWRITE, &before))
		return false;
	InterlockedExchangePointer(slot, method);
	VirtualProtect(slot, sizeof(void*), before, &before);
	return true;
}

// Anti-Lag 2: the driver's object has one method, for what is to be on as for the wait itself, which is a call without data
struct DECLSPEC_UUID("44085fbe-e839-40c5-bf38-0ebc5ab4d0a6") RadeonAntiLag : public IUnknown
{
	virtual HRESULT STDMETHODCALLTYPE UpdateAntiLagState(void* data) = 0;
};
namespace lag
{
using UpdateFn = HRESULT(STDMETHODCALLTYPE*)(RadeonAntiLag*, void*);
struct Mode // APIData_v1
{
	uint32_t size, version, mode; // 1: on, 2: off
	const char* control;
	uint32_t controlLength, mostFps;
};
static_assert(sizeof(Mode) == 32u || sizeof(void*) != 8u);

constexpr uint32_t kTries = 3u;    // a driver that hasn't got it is asked this often
constexpr double kSleeps = 0.0003; // seconds a call has to take on average, to be a wait
std::atomic<UpdateFn> gUpdate = nullptr;
std::atomic<uint32_t> gTried = 0u;
std::atomic<uint32_t> gMode = 0u; // 0: the game hasn't said it since this listens
std::atomic<int64_t> gSlept = 0;
std::atomic<float> gTook = 0.0f;

HRESULT STDMETHODCALLTYPE Hook(RadeonAntiLag* self, void* data) noexcept
{
	const UpdateFn was = gUpdate.load(std::memory_order_acquire);
	if (data)
	{
		const HRESULT hr = was(self, data);
		const Mode& said = *static_cast<const Mode*>(data);
		if (SUCCEEDED(hr) && said.version == 1u && (said.mode == 1u || said.mode == 2u))
			gMode.store(said.mode, std::memory_order_relaxed);
		return hr;
	}
	const int64_t began = Now();
	const HRESULT hr = was(self, nullptr);
	const int64_t now = Now();
	const float took = gTook.load(std::memory_order_relaxed);
	gTook.store(took + (static_cast<float>(static_cast<double>(now - began) / static_cast<double>(Second())) - took) / 16.0f, std::memory_order_relaxed);
	gSlept.store(now, std::memory_order_relaxed);
	return hr;
}

// Once in a process, as the driver has one table for all of these objects
void Listen(ID3D12Device* device, FindFn find) noexcept
{
	if (gUpdate.load(std::memory_order_acquire))
		return;
	using Make = HRESULT(__cdecl*)(IUnknown*, REFIID, void**);
	const auto make = reinterpret_cast<Make>(find(sizeof(void*) == 8u ? L"amdxc64.dll" : L"amdxc32.dll", "AmdExtD3DCreateInterface"));
	ComPtr<RadeonAntiLag> one;
	if (!make || gTried.fetch_add(1u, std::memory_order_relaxed) >= kTries || FAILED(make(device, __uuidof(RadeonAntiLag), reinterpret_cast<void**>(one.GetAddressOf()))) || !one)
		return;
	void** const slot = *reinterpret_cast<void***>(one.Get()) + 3;
	gUpdate.store(reinterpret_cast<UpdateFn>(*slot), std::memory_order_release); // before the first call can come
	if (!Put(slot, reinterpret_cast<void*>(&Hook)))
		gUpdate.store(nullptr, std::memory_order_release);
}

bool On(int64_t now) noexcept
{
	const int64_t slept = gSlept.load(std::memory_order_relaxed);
	if (slept == 0 || now - slept > Second())
		return false;
	const uint32_t mode = gMode.load(std::memory_order_relaxed);
	return mode == 1u || (mode == 0u && gTook.load(std::memory_order_relaxed) > kSleeps);
}
} // namespace lag

// NvAPI_D3D_GetSleepStatus
bool ReflexOn(ID3D12Device* device, FindFn find) noexcept
{
	struct Status // NV_GET_SLEEP_STATUS_PARAMS_V1
	{
		uint32_t version;
		uint8_t lowLatency, fullscreenVrr, vsyncByDriver;
		uint32_t intervalUs;
		uint8_t gameSleeps;
		uint8_t rest[125]; // three newer flags and a number are in there
	};
	static_assert(sizeof(Status) == 140u);
	using Query = void*(__cdecl*)(uint32_t);
	using Get = int32_t(__cdecl*)(IUnknown*, Status*);
	const auto query = reinterpret_cast<Query>(find(sizeof(void*) == 8u ? L"nvapi64.dll" : L"nvapi.dll", "nvapi_QueryInterface"));
	const auto get = query ? reinterpret_cast<Get>(query(0xaef96ca1u)) : nullptr;
	Status status{};
	status.version = static_cast<uint32_t>(sizeof(Status)) | 1u << 16u;
	// The driver's own setting can turn it on without the game sleeping
	return get && get(device, &status) == 0 && status.lowLatency && status.gameSleeps;
}

namespace xell
{
using SleepFn = int32_t(__cdecl*)(void*, uint32_t);
struct Mode // xell_sleep_params_t
{
	uint32_t intervalUs, flags;
};
using ModeFn = int32_t(__cdecl*)(void*, Mode*);

constexpr uint32_t kTries = 3u;
std::atomic<SleepFn> gSleep = nullptr;
std::atomic<ModeFn> gMode = nullptr;
std::atomic<bool> gListens = false;
std::atomic<uint32_t> gTried = 0u;
std::atomic<int64_t> gSlept = 0; // with it on

int32_t __cdecl Hook(void* context, uint32_t picture) noexcept
{
	const int32_t result = gSleep.load(std::memory_order_acquire)(context, picture);
	Mode mode{};
	if (result == 0 && gMode.load(std::memory_order_relaxed)(context, &mode) == 0 && (mode.flags & 1u) != 0u)
		gSlept.store(Now(), std::memory_order_relaxed);
	return result;
}

// Once in a process, as the dll has one function for all contexts
void Listen(FindFn find) noexcept
{
	if (gListens.load(std::memory_order_acquire))
		return;
	void* const sleep = find(L"libxell.dll", "xellSleep");
	const auto mode = reinterpret_cast<ModeFn>(find(L"libxell.dll", "xellGetSleepMode"));
	if (!sleep || !mode || gTried.fetch_add(1u, std::memory_order_relaxed) >= kTries)
		return;
	void* was = nullptr;
	if (const MH_STATUS begun = MH_Initialize(); (begun != MH_OK && begun != MH_ERROR_ALREADY_INITIALIZED) || MH_CreateHook(sleep, reinterpret_cast<void*>(&Hook), &was) != MH_OK)
		return;
	gMode.store(mode, std::memory_order_relaxed);
	gSleep.store(reinterpret_cast<SleepFn>(was), std::memory_order_release); // before the first call can come
	if (MH_EnableHook(sleep) == MH_OK)
		gListens.store(true, std::memory_order_release);
	else
		MH_RemoveHook(sleep);
}

bool On(int64_t now) noexcept
{
	const int64_t slept = gSlept.load(std::memory_order_relaxed);
	return slept != 0 && now - slept <= Second();
}
} // namespace xell

// What a swap chain of the game's is held by. The hook and the thread below each keep it alive while they use it
class Hold
{
public:
	Hold(const void* of, IDXGISwapChain* chain, ID3D12CommandQueue* on, LogLine to, FindFn by) noexcept : key(of), shown(chain), queue(on), log(to), find(by ? by : &FindLoaded), holder(Second()) {}

	bool Start() noexcept
	{
		if (!queue || !ahead.handle || FAILED(queue->GetDevice(IID_PPV_ARGS(&device))) || FAILED(device->CreateFence(0u, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))))
			return false;
		lag::Listen(device.Get(), find);
		xell::Listen(find);
		return true;
	}

	// The game's call to show a picture came back. called: when it began
	void Shown(int64_t called, std::shared_ptr<Hold> self) noexcept
	{
		if (broken.load(std::memory_order_relaxed))
			return;
		if (!watching)
		{
			try
			{
				std::thread([self] { self->Watch(); }).detach();
				watching = true;
			}
			catch (...)
			{
				broken.store("no thread could be started", std::memory_order_release);
				return;
			}
		}
		if (FAILED(queue->Signal(fence.Get(), number + 1u)))
		{
			broken.store("the graphics card can't be followed", std::memory_order_release);
			return;
		}
		++number;
		{
			std::scoped_lock guard(mutex);
			last = number;
		}
		changed.notify_one();

		if (SleepsItself())
			return;

		// The game is one picture ahead at most
		if (number > 1u && fence->GetCompletedValue() < number - 1u)
		{
			ResetEvent(ahead.handle);
			if (SUCCEEDED(fence->SetEventOnCompletion(number - 1u, ahead.handle)) && !Reached(number - 1u))
			{
				if (++late >= kLateMost)
				{
					broken.store("the graphics card took too long, three times in a row", std::memory_order_release);
					Say();
					return;
				}
			}
			else
				late = 0u;
		}
		const uint64_t newest = through.load(std::memory_order_acquire);
		for (told = (std::max)(told + 1u, newest >= kPast ? newest - kPast + 1u : 0u); told <= newest; ++told)
			holder.Through(told, throughAt[told % kPast].load(std::memory_order_relaxed));
		told = newest;
		const int64_t now = Now(), at = holder.Next(number, called, now);
		if (at > now)
			WaitUntil(at);
		held.store(static_cast<float>(static_cast<double>(Now() - came) * 1000.0 / static_cast<double>(Second())), std::memory_order_relaxed);
	}
	void Came(int64_t at) noexcept { came = at; }

	void Stop() noexcept
	{
		{
			std::scoped_lock guard(mutex);
			over = true;
		}
		changed.notify_all();
	}
	void Say() noexcept
	{
		if (const char* const why = broken.load(std::memory_order_acquire); why && log)
		{
			char text[160]{};
			std::snprintf(text, sizeof(text), "host_hold \"state\":\"off\",\"why\":\"%s\"", why);
			log(text);
		}
	}

	const void* const key;
	IDXGISwapChain* const shown; // only compared
	std::atomic<float> held = -1.0f;
	std::atomic<const char*> broken = nullptr;
	std::atomic<const char*> rests = nullptr; // for as long as the game sleeps by itself

private:
	// The picture before is through, or it was waited for long enough. The event alone doesn't say: one that wasn't through in time still sets it later,
	// and that would be taken for this one
	bool Reached(uint64_t value) const noexcept
	{
		const int64_t until = Now() + Second() * kMostMs / 1000;
		for (;;)
		{
			const int64_t left = until - Now();
			WaitForSingleObject(ahead.handle, left > 0 ? static_cast<DWORD>((left * 1000 + Second() - 1) / Second()) : 0u);
			if (fence->GetCompletedValue() >= value)
				return true;
			if (left <= 0)
				return false;
		}
	}

	bool SleepsItself() noexcept
	{
		const char* const was = rests.load(std::memory_order_relaxed);
		const int64_t now = Now();
		if (asked != 0 && static_cast<double>(now - asked) < kAskSeconds * static_cast<double>(Second()))
			return was != nullptr;
		asked = now;
		lag::Listen(device.Get(), find); // the dlls can come late
		xell::Listen(find);
		const char* const is = ReflexOn(device.Get(), find) ? "the game's Reflex is on" :
			xell::On(now) ? "the game's XeLL is on" :
			lag::On(now) ? "the game's Anti-Lag 2 is on" : nullptr;
		if (is != was)
		{
			rests.store(is, std::memory_order_release);
			held.store(is ? 0.0f : -1.0f, std::memory_order_relaxed);
			if (!is) // what it knew is old
			{
				holder = xemfg_standalone::Holder(Second());
				told = through.load(std::memory_order_acquire);
				late = 0u;
			}
			if (log)
			{
				char text[120]{};
				std::snprintf(text, sizeof(text), "host_hold \"state\":\"rests\",\"why\":\"%s\"", is ? is : "");
				log(is ? text : "host_hold \"state\":\"on\"");
			}
		}
		return is != nullptr;
	}

	// When the graphics card is through with each picture
	void Watch() noexcept
	{
		SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
		const Event done;
		for (uint64_t next = 1u; done.handle; ++next)
		{
			{
				std::unique_lock guard(mutex);
				changed.wait(guard, [&] { return over || last >= next; });
				if (over)
					return;
			}
			while (fence->GetCompletedValue() < next)
			{
				if (FAILED(fence->SetEventOnCompletion(next, done.handle)))
					return;
				if (WaitForSingleObject(done.handle, 1000u) == WAIT_OBJECT_0)
					continue;
				std::scoped_lock guard(mutex);
				if (over)
					return;
			}
			throughAt[next % kPast].store(Now(), std::memory_order_relaxed);
			through.store(next, std::memory_order_release);
		}
	}

	const ComPtr<ID3D12CommandQueue> queue;
	const LogLine log;
	const FindFn find;
	ComPtr<ID3D12Device> device;
	ComPtr<ID3D12Fence> fence;
	Event ahead;
	xemfg_standalone::Holder holder;
	uint64_t number = 0u, told = 0u; // these are the game's thread's
	int64_t came = 0, asked = 0;
	uint32_t late = 0u;
	bool watching = false;

	std::mutex mutex;
	std::condition_variable changed;
	uint64_t last = 0u; // these two are guarded
	bool over = false;
	std::array<std::atomic<int64_t>, kPast> throughAt{};
	std::atomic<uint64_t> through = 0u;
};

using PresentFn = HRESULT(STDMETHODCALLTYPE*)(IDXGISwapChain*, UINT, UINT);
using Present1Fn = HRESULT(STDMETHODCALLTYPE*)(IDXGISwapChain1*, UINT, UINT, const DXGI_PRESENT_PARAMETERS*);

std::mutex gMutex; // never held around a call of the swap chain's, nor while waiting
std::shared_ptr<Hold> gHold;
struct Attached
{
	const void* key = nullptr;
	IDXGISwapChain* shown = nullptr;
	ComPtr<ID3D12CommandQueue> queue;
	HMODULE of = nullptr;
	LogLine log = nullptr;
	FindFn find = nullptr;
} gAttached;
// Whose methods are changed, and what was there. They stay: another swap chain can have the same table. A dll that is loaded again has another
struct Table
{
	std::atomic<void**> at = nullptr;
	PresentFn present = nullptr;
	Present1Fn present1 = nullptr;
};
std::array<Table, 8> gTables;
std::atomic_bool gWanted = false;
std::atomic<const char*> gWhy = nullptr;
thread_local uint32_t tInside = 0u; // Present can call Present1

// The newest first: an address can come again
const Table* Of(void* chain) noexcept
{
	void** const at = *static_cast<void***>(chain);
	for (size_t i = gTables.size(); i-- > 0u;)
		if (gTables[i].at.load(std::memory_order_acquire) == at)
			return &gTables[i];
	return nullptr;
}

std::shared_ptr<Hold> HoldOf(const IDXGISwapChain* chain) noexcept
{
	if (!gWanted.load(std::memory_order_relaxed))
		return nullptr;
	std::scoped_lock guard(gMutex);
	return gHold && gHold->shown == chain ? gHold : nullptr;
}

template <class Call>
HRESULT Show(IDXGISwapChain* chain, UINT flags, Call&& call) noexcept
{
	const int64_t called = Now();
	++tInside;
	const HRESULT hr = call();
	--tInside;
	if (tInside == 0u && hr == S_OK && (flags & DXGI_PRESENT_TEST) == 0u)
		if (const auto hold = HoldOf(chain))
		{
			hold->Came(Now());
			hold->Shown(called, hold);
		}
	return hr;
}

HRESULT STDMETHODCALLTYPE HookPresent(IDXGISwapChain* chain, UINT interval, UINT flags) noexcept
{
	const Table* const was = Of(chain);
	return was ? Show(chain, flags, [&] { return was->present(chain, interval, flags); }) : DXGI_ERROR_INVALID_CALL;
}
HRESULT STDMETHODCALLTYPE HookPresent1(IDXGISwapChain1* chain, UINT interval, UINT flags, const DXGI_PRESENT_PARAMETERS* p) noexcept
{
	const Table* const was = Of(chain);
	return was ? Show(chain, flags, [&] { return was->present1(chain, interval, flags, p); }) : DXGI_ERROR_INVALID_CALL;
}

bool In(HMODULE module, const void* method) noexcept
{
	HMODULE is = nullptr;
	return !module || (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, static_cast<LPCWSTR>(method), &is) && is == module);
}

// gMutex is held
void Take() noexcept
{
	if (gHold || !gAttached.shown)
		return;
	void** const table = *reinterpret_cast<void***>(gAttached.shown);
	if (table[kPresent] != reinterpret_cast<void*>(&HookPresent))
	{
		// Another mod's methods in there are left alone: they'd be called around ours in an order that nobody has looked at
		if (!In(gAttached.of, table[kPresent]) || !In(gAttached.of, table[kPresent1]))
		{
			gWhy.store("another mod has taken over Intel's swap chain", std::memory_order_release);
			return;
		}
		const auto place = std::find_if(gTables.begin(), gTables.end(), [&](const Table& t) { return !t.at.load(std::memory_order_relaxed); });
		if (place == gTables.end())
		{
			gWhy.store("Intel's swap chain was loaded too often", std::memory_order_release);
			return;
		}
		place->present = reinterpret_cast<PresentFn>(table[kPresent]);
		place->present1 = reinterpret_cast<Present1Fn>(table[kPresent1]);
		place->at.store(table, std::memory_order_release); // before the first call can come
		if (!Put(&table[kPresent1], reinterpret_cast<void*>(&HookPresent1)) || !Put(&table[kPresent], reinterpret_cast<void*>(&HookPresent)))
		{
			gWhy.store("Intel's swap chain can't be hooked", std::memory_order_release);
			return;
		}
	}
	try
	{
		auto hold = std::make_shared<Hold>(gAttached.key, gAttached.shown, gAttached.queue.Get(), gAttached.log, gAttached.find);
		if (!hold->Start())
		{
			gWhy.store("no fence could be made", std::memory_order_release);
			return;
		}
		gHold = std::move(hold);
		gWhy.store(nullptr, std::memory_order_release);
		if (gAttached.log)
			gAttached.log("host_hold \"state\":\"on\"");
	}
	catch (...)
	{
		gWhy.store("out of memory", std::memory_order_release);
	}
}
} // namespace

void Attach(const void* key, IDXGISwapChain* shown, ID3D12CommandQueue* queue, HMODULE of, LogLine log, FindFn find) noexcept
{
	if (!shown || !queue)
		return;
	std::scoped_lock guard(gMutex);
	if (gHold)
		gHold->Stop();
	gHold.reset();
	gWhy.store(nullptr, std::memory_order_release);
	gAttached = { key, shown, queue, of, log, find };
	if (gWanted.load(std::memory_order_relaxed))
		Take();
}

void Detach(const void* key) noexcept
{
	std::scoped_lock guard(gMutex);
	if (gAttached.key != key)
		return;
	if (gHold)
		gHold->Stop();
	gHold.reset();
	gAttached = {};
}

void Want(bool on) noexcept
{
	if (gWanted.exchange(on, std::memory_order_relaxed) == on)
		return;
	std::scoped_lock guard(gMutex);
	if (on)
	{
		gWhy.store(nullptr, std::memory_order_release);
		Take();
	}
	else if (gHold) // begun anew when it is wanted again: what it knows is old by then
	{
		gHold->Stop();
		gHold.reset();
	}
}

double HeldMs() noexcept
{
	std::scoped_lock guard(gMutex);
	return gHold ? gHold->held.load(std::memory_order_relaxed) : -1.0;
}

const char* Why() noexcept
{
	std::scoped_lock guard(gMutex);
	if (!gWanted.load(std::memory_order_relaxed))
		return nullptr;
	if (gHold)
	{
		const char* const broken = gHold->broken.load(std::memory_order_acquire);
		return broken ? broken : gHold->rests.load(std::memory_order_acquire);
	}
	return gAttached.shown ? gWhy.load(std::memory_order_acquire) : nullptr;
}
} // namespace xemfg_hold
