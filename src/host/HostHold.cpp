// SPDX-License-Identifier: GPL-3.0-or-later
#include "HostHold.h"

#include "../standalone/PacerPolicy.h"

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

// What a swap chain of the game's is held by. The hook and the thread below each keep it alive while they use it
class Hold
{
public:
	Hold(const void* of, IDXGISwapChain* chain, ID3D12CommandQueue* on, LogLine to) noexcept : key(of), shown(chain), queue(on), log(to), holder(Second()) {}

	bool Start() noexcept
	{
		ComPtr<ID3D12Device> device;
		if (!queue || !ahead.handle || FAILED(queue->GetDevice(IID_PPV_ARGS(&device))) || FAILED(device->CreateFence(0u, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))))
			return false;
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

		// The game is one picture ahead at most
		if (number > 1u && fence->GetCompletedValue() < number - 1u)
		{
			ResetEvent(ahead.handle);
			if (SUCCEEDED(fence->SetEventOnCompletion(number - 1u, ahead.handle)) && WaitForSingleObject(ahead.handle, kMostMs) != WAIT_OBJECT_0)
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

private:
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
	ComPtr<ID3D12Fence> fence;
	Event ahead;
	xemfg_standalone::Holder holder;
	uint64_t number = 0u, told = 0u; // these are the game's thread's
	int64_t came = 0;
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
bool Put(void** slot, void* method) noexcept
{
	DWORD before = 0u;
	if (!VirtualProtect(slot, sizeof(void*), PAGE_READWRITE, &before))
		return false;
	InterlockedExchangePointer(slot, method);
	VirtualProtect(slot, sizeof(void*), before, &before);
	return true;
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
		auto hold = std::make_shared<Hold>(gAttached.key, gAttached.shown, gAttached.queue.Get(), gAttached.log);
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

void Attach(const void* key, IDXGISwapChain* shown, ID3D12CommandQueue* queue, HMODULE of, LogLine log) noexcept
{
	if (!shown || !queue)
		return;
	std::scoped_lock guard(gMutex);
	if (gHold)
		gHold->Stop();
	gHold.reset();
	gWhy.store(nullptr, std::memory_order_release);
	gAttached = { key, shown, queue, of, log };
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
		return gHold->broken.load(std::memory_order_acquire);
	return gAttached.shown ? gWhy.load(std::memory_order_acquire) : nullptr;
}
} // namespace xemfg_hold
