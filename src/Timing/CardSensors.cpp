// SPDX-License-Identifier: GPL-3.0-or-later

#include "CardSensors.h"

#include <winternl.h>
#include <d3dkmthk.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>

namespace xefg_card
{
namespace
{
constexpr DWORD kEvery = 1000u; // milliseconds
double MovedOff(const LUID& card, HANDLE process) noexcept;

template <class F>
F OfWindows(const char* name) noexcept
{
	return reinterpret_cast<F>(reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(L"gdi32.dll"), name)));
}

// ---- Windows ---------------------------------------------------------------------------------------------------------------------------

class Card
{
public:
	explicit Card(const LUID& which) noexcept : luid(which)
	{
		D3DKMT_OPENADAPTERFROMLUID a{};
		a.AdapterLuid = luid;
		if (const auto open = OfWindows<LONG(APIENTRY*)(D3DKMT_OPENADAPTERFROMLUID*)>("D3DKMTOpenAdapterFromLuid"); open && ask && open(&a) >= 0)
			handle = a.hAdapter;
	}
	~Card()
	{
		const D3DKMT_CLOSEADAPTER c{ handle };
		if (const auto close = OfWindows<LONG(APIENTRY*)(const D3DKMT_CLOSEADAPTER*)>("D3DKMTCloseAdapter"); close && handle)
			close(&c);
	}
	Card(const Card&) = delete;
	Card& operator=(const Card&) = delete;

	// False: the card isn't there any more, or never was
	bool Read(HANDLE game, Reading& r) noexcept
	{
		D3DKMT_ADAPTERADDRESS where{};
		if (!handle || !Ask(KMTQAITYPE_ADAPTERADDRESS, where))
			return false;
		bus = where;
		D3DKMT_ADAPTER_PERFDATA all{};
		if (Ask(KMTQAITYPE_ADAPTERPERFDATA, all))
		{
			r.memoryMHz = Megahertz(all.MemoryFrequency);
			r.powerPercent = Percent(all.Power);
			r.celsius = Celsius(all.Temperature);
		}
		if (!looked)
			Look();
		D3DKMT_NODE_PERFDATA one{};
		one.NodeOrdinal = node;
		if (Ask(KMTQAITYPE_NODEPERFDATA, one))
			r.clockMHz = Megahertz(one.Frequency);

		D3DKMT_QUERYVIDEOMEMORYINFO m{};
		m.hProcess = game;
		m.hAdapter = handle;
		m.MemorySegmentGroup = D3DKMT_MEMORY_SEGMENT_GROUP_LOCAL;
		static const auto memory = OfWindows<LONG(APIENTRY*)(D3DKMT_QUERYVIDEOMEMORYINFO*)>("D3DKMTQueryVideoMemoryInfo");
		if (memory && memory(&m) >= 0 && m.Budget != 0u)
		{
			r.gameMB = Megabytes(m.CurrentUsage);
			r.gameMayMB = Megabytes(m.Budget);
		}
		r.inRamMB = MovedOff(luid, game);
		return true;
	}
	D3DKMT_ADAPTERADDRESS bus{};

private:
	template <class T>
	bool Ask(KMTQUERYADAPTERINFOTYPE type, T& data) const noexcept
	{
		D3DKMT_QUERYADAPTERINFO q{};
		q.hAdapter = handle;
		q.Type = type;
		q.pPrivateDriverData = &data;
		q.PrivateDriverDataSize = sizeof(data);
		return ask(&q) >= 0;
	}
	// The part of the card that draws. Video, copies and the display have clocks of their own
	void Look() noexcept
	{
		looked = true;
		for (UINT n = 0u; n < 32u; ++n)
		{
			D3DKMT_NODEMETADATA d{};
			d.NodeOrdinalAndAdapterIndex = n;
			if (!Ask(KMTQAITYPE_NODEMETADATA, d))
				return;
			if (d.NodeData.EngineType == DXGK_ENGINE_TYPE_3D)
			{
				node = n;
				return;
			}
		}
	}

	LONG(APIENTRY* ask)(const D3DKMT_QUERYADAPTERINFO*) = OfWindows<LONG(APIENTRY*)(const D3DKMT_QUERYADAPTERINFO*)>("D3DKMTQueryAdapterInfo");
	LUID luid;
	D3DKMT_HANDLE handle = 0u;
	UINT node = 0u;
	bool looked = false;
};

// ---- NVIDIA's driver -------------------------------------------------------------------------------------------------------------------

// Never shut down: that can hang after the card went away, and the process' end does it
struct Nvml
{
	using Init = int(*)();
	using ByBus = int(*)(const char*, void**);
	using Reasons = int(*)(void*, unsigned long long*);
	Reasons reasons = nullptr;
	void* device = nullptr;
	D3DKMT_ADAPTERADDRESS of{};
};
std::mutex gNvmlMutex;
Nvml gNvml;
bool gNvmlTried = false, gNvmlOver = false; // over: for this process

// Its own functions, as __try has none of C++'s objects beside it
template <class F, class... A>
int Guarded(F f, A... a) noexcept
{
	__try
	{
		return f(a...);
	}
	__except (EXCEPTION_EXECUTE_HANDLER)
	{
		return 1;
	}
}

void AskNvml(const D3DKMT_ADAPTERADDRESS& bus, Reading& r) noexcept
{
	const std::scoped_lock lock(gNvmlMutex);
	if (gNvmlOver)
		return;
	if (!gNvmlTried)
	{
		gNvmlTried = true;
		if (const HMODULE dll = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32))
		{
			const auto of = [&](const char* name) { return reinterpret_cast<void*>(GetProcAddress(dll, name)); };
			const auto init = reinterpret_cast<Nvml::Init>(of("nvmlInit_v2"));
			const auto byBus = reinterpret_cast<Nvml::ByBus>(of("nvmlDeviceGetHandleByPciBusId_v2"));
			char id[32]{};
			std::snprintf(id, sizeof(id), "00000000:%02X:%02X.%X", bus.BusNumber, bus.DeviceNumber, bus.FunctionNumber);
			if (init && byBus && Guarded(init) == 0 && Guarded(byBus, static_cast<const char*>(id), &gNvml.device) == 0 && gNvml.device)
			{
				gNvml.reasons = reinterpret_cast<Nvml::Reasons>(of("nvmlDeviceGetCurrentClocksThrottleReasons"));
				gNvml.of = bus;
			}
		}
	}
	if (!gNvml.reasons || std::memcmp(&gNvml.of, &bus, sizeof(bus)) != 0)
		return;
	unsigned long long why = 0u;
	const int answer = Guarded(gNvml.reasons, gNvml.device, &why);
	if (answer == 0)
		r.slowed = SlowedBy(why);
	else if (NvmlIsOver(answer))
		gNvmlOver = true;
}
void NvmlIsGone() noexcept
{
	const std::scoped_lock lock(gNvmlMutex);
	gNvmlOver = true;
}

Promise Promised() noexcept
{
	MEMORYSTATUSEX m{ .dwLength = sizeof(m) };
	if (!GlobalMemoryStatusEx(&m))
		return {};
	return { Megabytes(m.ullTotalPhys), Megabytes(m.ullTotalPageFile), Megabytes(m.ullAvailPageFile) }; // Windows' names for them mislead
}

// The last question, in ms of Sensors::Now(). While there is no answer yet it lasts for ever
std::atomic<double> gAskedFrom{ 0.0 }, gAskedTo{ 0.0 };
struct Asks
{
	Asks() noexcept
	{
		gAskedFrom.store(Sensors::Now(), std::memory_order_relaxed);
		gAskedTo.store((std::numeric_limits<double>::max)(), std::memory_order_release);
	}
	~Asks() { gAskedTo.store(Sensors::Now(), std::memory_order_release); }
	Asks(const Asks&) = delete;
	Asks& operator=(const Asks&) = delete;
};

// How much of the process' memory should be on the card and had to go into the main memory, in MB
double MovedOff(const LUID& card, HANDLE process) noexcept
{
	D3DKMT_QUERYSTATISTICS q{};
	q.Type = D3DKMT_QUERYSTATISTICS_PROCESS_SEGMENT_GROUP;
	q.AdapterLuid = card;
	q.hProcess = process ? process : GetCurrentProcess();
	q.QueryProcessSegmentGroup = D3DKMT_MEMORY_SEGMENT_GROUP_LOCAL;
	static const auto statistics = OfWindows<LONG(APIENTRY*)(const D3DKMT_QUERYSTATISTICS*)>("D3DKMTQueryStatistics");
	if (!statistics || statistics(&q) < 0)
		return kUnknown;
	uint64_t demoted = 0u;
	for (const UINT64 d : q.QueryResult.ProcessSegmentGroupInformation.Demoted)
		demoted = d > UINT64_MAX - demoted ? UINT64_MAX : demoted + d;
	return Megabytes(demoted);
}
} // namespace

// ---- The thread ------------------------------------------------------------------------------------------------------------------------

// The thread's and the owner's: the last one deletes it
struct Sensors::Shared
{
	std::atomic<uint32_t> users{ 2u };
	std::atomic<bool> over{ false };
	HANDLE wake = CreateEventW(nullptr, TRUE, FALSE, nullptr);
	LUID card{};
	uint32_t process = 0u;
	Ask what = Ask::All;
	std::mutex mutex;
	Reading last;
	uint64_t answers = 0u;

	~Shared()
	{
		if (wake)
			CloseHandle(wake);
	}
	void Leave() noexcept
	{
		if (users.fetch_sub(1u) == 1u)
			delete this;
	}
	static DWORD WINAPI Run(void* self) noexcept
	{
		Shared& s = *static_cast<Shared*>(self);
		SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
		const HANDLE game = s.process != 0u && s.process != GetCurrentProcessId() ? OpenProcess(PROCESS_QUERY_INFORMATION, FALSE, s.process) : nullptr;
		const bool may = game || s.process == 0u || s.process == GetCurrentProcessId();
		if (s.what == Ask::Memory)
			while (may && s.wake && !s.over.load(std::memory_order_acquire))
			{
				double off = kUnknown;
				{
					const Asks asks;
					off = MovedOff(s.card, game);
				}
				const Promise promise = Promised();
				{
					const std::scoped_lock lock(s.mutex);
					s.last.inRamMB = off;
					s.last.promise = promise;
					++s.answers;
				}
				WaitForSingleObject(s.wake, 2u * kEvery);
			}
		else
		{
			Card card(s.card);
			bool was = false;
			while (!s.over.load(std::memory_order_acquire))
			{
				Reading r;
				bool there = false;
				{
					const Asks asks;
					there = card.Read(game, r);
					if (there)
						AskNvml(card.bus, r);
				}
				if (!may) // it would be this process' memory
					r.gameMB = r.gameMayMB = r.inRamMB = kUnknown;
				if (!there && was)
					NvmlIsGone(); // switched off, or its driver was: the same card has another LUID then
				was = there;
				{
					const std::scoped_lock lock(s.mutex);
					s.last = r;
					++s.answers;
				}
				if (!there || !s.wake)
					break;
				WaitForSingleObject(s.wake, kEvery);
			}
		}
		if (game)
			CloseHandle(game);
		s.Leave();
		return 0u;
	}
};

double Sensors::Now() noexcept
{
	return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

double Sensors::Asking(double from, double to) noexcept
{
	const double until = gAskedTo.load(std::memory_order_acquire); // first: with a new end comes the beginning that belongs to it
	return Overlap(from, to, gAskedFrom.load(std::memory_order_relaxed), until);
}

void Sensors::Start(const LUID& card, uint32_t process, Ask what) noexcept
{
	if (shared && shared->process == process && std::memcmp(&shared->card, &card, sizeof(card)) == 0)
		return;
	Stop();
	auto* const s = new (std::nothrow) Shared;
	if (!s)
		return;
	s->card = card;
	s->process = process;
	s->what = what;
	const HANDLE thread = CreateThread(nullptr, 0u, &Shared::Run, s, 0u, nullptr);
	if (!thread)
	{
		delete s;
		return;
	}
	CloseHandle(thread);
	shared = s;
}

void Sensors::Stop() noexcept
{
	if (!shared)
		return;
	shared->over.store(true, std::memory_order_release);
	if (shared->wake)
		SetEvent(shared->wake);
	shared->Leave();
	shared = nullptr;
}

uint64_t Sensors::Latest(Reading& r) const noexcept
{
	r = {};
	if (!shared)
		return 0u;
	const std::scoped_lock lock(shared->mutex);
	r = shared->last;
	return shared->answers;
}

} // namespace xefg_card
