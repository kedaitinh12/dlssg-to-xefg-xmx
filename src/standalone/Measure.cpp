// SPDX-License-Identifier: GPL-3.0-or-later

#include "Measure.h"

#include "../../third_party/presentmon_provider/PresentMonProvider.h"

#include <winternl.h>
#include <d3dkmthk.h>

#include <algorithm>
#include <cstring>
#include <cwchar>
#include <iterator>
#include <share.h>

namespace xemfg_standalone
{
namespace
{
int64_t TicksPerSecond() noexcept
{
	static const int64_t f = [] { LARGE_INTEGER v{}; QueryPerformanceFrequency(&v); return v.QuadPart; }();
	return f;
}
int64_t Now() noexcept
{
	LARGE_INTEGER t{};
	QueryPerformanceCounter(&t);
	return t.QuadPart;
}
} // namespace

double CardLoad::Next(const LUID& adapter, int64_t now) noexcept
{
	if (failed || (asked != 0 && now - asked < TicksPerSecond()))
		return busy;
	using Ask = LONG(APIENTRY*)(const D3DKMT_QUERYSTATISTICS*);
	static const auto ask = reinterpret_cast<Ask>(reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(L"gdi32.dll"), "D3DKMTQueryStatistics")));
	D3DKMT_QUERYSTATISTICS q{};
	if (nodes == 0u)
	{
		q.Type = D3DKMT_QUERYSTATISTICS_ADAPTER;
		q.AdapterLuid = adapter;
		if (!ask || ask(&q) < 0 || q.QueryResult.AdapterInformation.NodeCount == 0u)
		{
			failed = true;
			return busy;
		}
		nodes = (std::min)(static_cast<uint32_t>(q.QueryResult.AdapterInformation.NodeCount), EngineLoad::kEngines);
	}
	std::array<uint64_t, EngineLoad::kEngines> ran;
	ran.fill(EngineLoad::kSilent);
	for (uint32_t i = 0u; i < nodes; ++i)
	{
		q = {};
		q.Type = D3DKMT_QUERYSTATISTICS_NODE;
		q.AdapterLuid = adapter;
		q.QueryNode.NodeId = i;
		if (ask(&q) >= 0)
			ran[i] = static_cast<uint64_t>(q.QueryResult.NodeInformation.GlobalInformation.RunningTime.QuadPart);
	}
	asked = now;
	return busy = engines.Next(ran, now, TicksPerSecond());
}

void CardLoad::Reset() noexcept { *this = {}; }

Meter::Meter() noexcept : numbers(TicksPerSecond())
{
	try
	{
		provider = PresentMonProvider_Initialize();
	}
	catch (...)
	{
	}
}

Meter::~Meter()
{
	Stop();
	if (provider)
		PresentMonProvider_ShutDown(provider);
}

void Meter::Tell(uint64_t picture, bool generated) noexcept
{
	if (provider)
		PresentMonProvider_PresentFrameType(provider, static_cast<uint32_t>(picture), generated ? PresentMonProvider_FrameType_Intel_XEFG : PresentMonProvider_FrameType_Original);
}

void Meter::Want(bool table, bool wants, bool test, const wchar_t* ini, uint32_t process) noexcept
{
	const bool was = On(), is = table || wants || test;
	if (table == on && wants == wantsFile && is == was)
		return;
	on = table;
	if (wants != wantsFile)
	{
		wantsFile = wants;
		if (file)
			std::fclose(file);
		file = nullptr;
		name[0] = 0;
	}
	if (is && !was)
	{
		numbers.Reset();
		display.Reset();
		told = 0;
		text[0] = 0;
	}
	any.store(is, std::memory_order_relaxed);
	if (!is)
		Rest();
	if (!wantsFile || file)
		return;
	try
	{
		wchar_t path[MAX_PATH]{};
		DWORD length = MAX_PATH;
		if (const HANDLE game = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, process); game)
		{
			if (QueryFullProcessImageNameW(game, 0, path, &length))
			{
				const wchar_t* const slash = std::wcsrchr(path, L'\\');
				char exe[MAX_PATH * 3]{};
				if (WideCharToMultiByte(CP_UTF8, 0, slash ? slash + 1 : path, -1, exe, static_cast<int>(sizeof(exe)), nullptr, nullptr) > 0)
					source.application = exe;
				std::replace(source.application.begin(), source.application.end(), ',', '_'); // one column
			}
			CloseHandle(game);
		}
		source.process = process;
		SYSTEMTIME t{};
		GetLocalTime(&t);
		std::snprintf(name, sizeof(name), "XeMFG-Measurements-%04u%02u%02u-%02u%02u%02u.csv", t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond);
		std::wstring full = ini ? ini : L"";
		full.resize(full.find_last_of(L"\\/") == std::wstring::npos ? 0u : full.find_last_of(L"\\/") + 1u);
		full.append(name, name + std::strlen(name));
		file = _wfsopen(full.c_str(), L"w", _SH_DENYWR); // it can be read while it is written
	}
	catch (...)
	{
	}
	if (file)
		std::fprintf(file, "%s\n", Measurements::Header());
	else
		std::snprintf(name, sizeof(name), "The file couldn't be made");
}

void Meter::Arrived(const GamePicture& p) noexcept
{
	if (!On())
		return;
	try
	{
		std::scoped_lock guard(mutex);
		if (arrived.size() < 64u) // nothing is shown for now
			arrived.push_back(p);
	}
	catch (...)
	{
	}
}

void Meter::Look(const LUID& adapter, uint32_t process) noexcept
{
	busy.store(load.Next(adapter, Now()), std::memory_order_relaxed);
	std::scoped_lock guard(mutex);
	if (!On())
		return;
	sensors.Start(adapter, process);
	if (xefg_card::Spills(source.card.inRamMB))
		xefg_card::AskForHolders(adapter, process);
}

void Meter::Rest() noexcept
{
	std::scoped_lock guard(mutex);
	sensors.Stop();
	source.card = {};
}

void Meter::Click(int64_t at) noexcept
{
	if (!On())
		return;
	try
	{
		numbers.Click(at);
	}
	catch (...)
	{
	}
}

void Meter::Frame(ShownFrame f, IDXGISwapChain3* surface, bool vsync) noexcept
{
	if (!On())
		return;
	try
	{
		{
			std::scoped_lock guard(mutex);
			for (const GamePicture& p : arrived)
				numbers.Picture(p);
			arrived.clear();
			sensors.Latest(source.card);
		}
		UINT present = 0u;
		f.present = SUCCEEDED(surface->GetLastPresentCount(&present)) ? present : 0u;
		numbers.Frame(f);
		DXGI_FRAME_STATISTICS s{};
		const HRESULT hr = surface->GetFrameStatistics(&s);
		if (hr == DXGI_ERROR_FRAME_STATISTICS_DISJOINT) // another display, or another mode
			display.Reset();
		else if (SUCCEEDED(hr) && s.SyncQPCTime.QuadPart != 0)
		{
			if (const auto refreshes = static_cast<int32_t>(s.SyncRefreshCount - lastRefresh); lastSync != 0 && refreshes > 0 && refreshes < 1000 && s.SyncQPCTime.QuadPart > lastSync)
				perRefresh = static_cast<double>(s.SyncQPCTime.QuadPart - lastSync) / refreshes;
			lastRefresh = s.SyncRefreshCount;
			lastSync = s.SyncQPCTime.QuadPart;
			display.Next(s.PresentCount, s.PresentRefreshCount, s.SyncRefreshCount, s.SyncQPCTime.QuadPart, perRefresh,
				[&](uint32_t n, int64_t at) { numbers.Displayed(n, at); });
		}
		source.chain = reinterpret_cast<uintptr_t>(surface);
		source.vsync = vsync;
		numbers.Lines(source, [&](const std::string& line) {
			if (file)
				std::fwrite(line.data(), 1u, line.size(), file);
		});
		if (file && f.shown - flushed > TicksPerSecond())
		{
			flushed = f.shown;
			std::fflush(file);
		}
	}
	catch (...)
	{
	}
}

const char* Meter::Text(double makeMs, uint32_t frames, double waitsMs, double waitsMostMs) noexcept
{
	if (!on)
		return nullptr;
	const int64_t now = Now();
	if (told != 0 && now - told < TicksPerSecond() / 2)
		return text[0] ? text : nullptr;
	told = now;
	try
	{
		const Measurements::Table t = numbers.Now();
		if (t.frames < 8u)
			return text[0] ? text : nullptr;
		const auto fps = [](double ms) { return ms > 0.0 ? 1000.0 / ms : 0.0; };
		size_t used = 0u;
		const auto line = [&](const char* format, auto... v) {
			const int n = std::snprintf(text + used, sizeof(text) - used, format, v...);
			used = (std::min)(sizeof(text) - 1u, used + static_cast<size_t>((std::max)(n, 0)));
		};
		const double card = busy.load(std::memory_order_relaxed);
		const HeldBy held = WhatHolds(t, card);
		if (t.gameMs > 0.0)
		{
			line("Game  %.1f FPS, 1 %% low %.1f\n", fps(t.gameMs), fps(t.slowMs));
			line("   processor %.1f ms, in the call that shows it %.1f ms\n", t.busyMs, t.waitMs);
			if (held != HeldBy::Unknown)
				line("   held up by the %s\n", held == HeldBy::Display ? "limit set here (for the display, or room for the graphics card)" : held == HeldBy::GraphicsCard ? "graphics card" : "processor or a limit");
		}
		if (t.drawnMs > 0.0)
			line("   drawn %.1f ms after that call\n", t.drawnMs);
		line("Shown  %.1f FPS, 1 %% low %.1f\n", fps(t.shownMs), fps(t.slowShownMs));
		line("   motion off by %.2f ms, %.1f ms from the game's start of a picture to the %s\n", t.errorMs, t.latencyMs, t.display ? "display" : "call that shows it");
		if (t.clicks != 0u)
			line("   mouse click to %s %.0f ms, %zu clicks\n", t.display ? "display" : "the call that shows it", t.clickMs, t.clicks);
		if (makeMs > 0.0 && frames != 0u)
			line("   %u generated in %.1f ms\n", frames, makeMs);
		if (waitsMs >= 0.0)
			line("   turned %.2f ms after the mouse was read, %.2f ms one time in ten\n", waitsMs, waitsMostMs);
		line("%s", CardLines(card, source.card, xefg_card::HoldersText()).c_str());
		if (used != 0u && text[used - 1u] == '\n')
			text[used - 1u] = 0;
	}
	catch (...)
	{
	}
	return text[0] ? text : nullptr;
}

void Meter::Stop() noexcept
{
	if (file)
		std::fclose(file);
	file = nullptr;
	on = wantsFile = false;
	any.store(false, std::memory_order_relaxed);
	Rest();
	name[0] = 0;
}

} // namespace xemfg_standalone
