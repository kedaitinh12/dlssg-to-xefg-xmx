// SPDX-License-Identifier: GPL-3.0-or-later

#include "CardHolders.h"

#include <pdh.h>
#include <pdhmsg.h>

#include <atomic>
#include <mutex>
#include <cstddef>
#include <new>

namespace xefg_card
{
namespace
{
constexpr uint64_t kEvery = 60'000u, kOld = 90'000u; // ms

struct Question
{
	LUID card{};
	DWORD game = 0u;
	SayHolders say = nullptr;
};
std::atomic<uint64_t> gAsked{ 0u };
std::mutex gMutex;
std::string gText; // and when it was found
uint64_t gFound = 0u;

// The name of a program that the player can close. Empty: one of Windows' own, which all keep a little and whose counters have shared pictures more than once, or one that may not be asked
std::string ProgramOf(DWORD process)
{
	wchar_t path[MAX_PATH * 2]{}, windows[MAX_PATH]{};
	DWORD n = static_cast<DWORD>(std::size(path));
	const HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, process);
	if (!h)
		return {};
	const bool known = QueryFullProcessImageNameW(h, 0u, path, &n) != FALSE;
	CloseHandle(h);
	const UINT folder = GetSystemWindowsDirectoryW(windows, static_cast<UINT>(std::size(windows)));
	if (!known || (folder != 0u && folder < std::size(windows) && n > folder && path[folder] == L'\\' && CompareStringOrdinal(path, static_cast<int>(folder), windows, static_cast<int>(folder), TRUE) == CSTR_EQUAL))
		return {};
	const std::wstring_view whole(path, n);
	const std::wstring_view name = whole.substr(whole.find_last_of(L'\\') + 1u); // npos + 1 is 0
	char text[MAX_PATH * 3]{};
	const int bytes = WideCharToMultiByte(CP_UTF8, 0, name.data(), static_cast<int>(name.size()), text, static_cast<int>(sizeof(text)), nullptr, nullptr);
	return { text, static_cast<size_t>((std::max)(bytes, 0)) };
}

HolderList Look(const Question& q)
{
	HolderList list;
	const HMODULE pdh = LoadLibraryExW(L"pdh.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
	if (!pdh)
		return list;
	const auto of = [pdh]<class F>(F& f, const char* name) { return (f = reinterpret_cast<F>(reinterpret_cast<void*>(GetProcAddress(pdh, name)))) != nullptr; };
	decltype(&PdhOpenQueryW) open = nullptr;
	decltype(&PdhAddEnglishCounterW) add = nullptr;
	decltype(&PdhCollectQueryData) collect = nullptr;
	decltype(&PdhGetFormattedCounterArrayW) read = nullptr;
	decltype(&PdhCloseQuery) close = nullptr;
	PDH_HQUERY query = nullptr;
	PDH_HCOUNTER counter = nullptr;
	if (of(open, "PdhOpenQueryW") && of(add, "PdhAddEnglishCounterW") && of(collect, "PdhCollectQueryData") && of(read, "PdhGetFormattedCounterArrayW") && of(close, "PdhCloseQuery") &&
		open(nullptr, 0u, &query) == ERROR_SUCCESS)
	{
		DWORD bytes = 0u, items = 0u;
		if (add(query, L"\\GPU Process Memory(*)\\Dedicated Usage", 0u, &counter) == ERROR_SUCCESS && collect(query) == ERROR_SUCCESS &&
			read(counter, PDH_FMT_LARGE, &bytes, &items, nullptr) == static_cast<PDH_STATUS>(PDH_MORE_DATA) && bytes < 1u << 24)
		{
			bytes += 4096u; // programs come and go
			std::vector<std::max_align_t> memory(bytes / sizeof(std::max_align_t) + 1u);
			auto* const all = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W*>(memory.data());
			if (read(counter, PDH_FMT_LARGE, &bytes, &items, all) == ERROR_SUCCESS)
				for (DWORD i = 0u; i < items; ++i)
				{
					const auto& v = all[i].FmtValue;
					if (!all[i].szName || (v.CStatus != PDH_CSTATUS_VALID_DATA && v.CStatus != PDH_CSTATUS_NEW_DATA) || v.largeValue < 1 << 20)
						continue;
					if (const DWORD process = ProcessOf(all[i].szName, static_cast<uint32_t>(q.card.HighPart), q.card.LowPart); process != 0u && process != q.game && process != GetCurrentProcessId())
						list.Add(ProgramOf(process), static_cast<double>(v.largeValue) / 1048576.0);
				}
		}
		close(query);
	}
	FreeLibrary(pdh);
	return list;
}

DWORD WINAPI Run(void* p) noexcept
{
	auto* const q = static_cast<Question*>(p);
	SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
	try
	{
		const HolderList list = Look(*q);
		std::string text = list.Text();
		const auto [programs, mb] = list.Sum();
		static std::atomic<bool> said{ false };
		if (q->say && programs != 0u && !said.exchange(true))
			q->say(programs, mb);
		const std::scoped_lock lock(gMutex);
		gText = std::move(text);
		gFound = GetTickCount64();
	}
	catch (...) // no memory: nobody is named
	{
	}
	delete q;
	return 0u;
}
} // namespace

void AskForHolders(const LUID& card, uint32_t game, SayHolders say) noexcept
{
	const uint64_t now = GetTickCount64();
	uint64_t last = gAsked.load(std::memory_order_relaxed);
	if ((last != 0u && now - last < kEvery) || !gAsked.compare_exchange_strong(last, now, std::memory_order_relaxed))
		return;
	auto* const q = new (std::nothrow) Question{ card, game, say };
	if (!q)
		return;
	if (const HANDLE thread = CreateThread(nullptr, 0u, &Run, q, 0u, nullptr))
		CloseHandle(thread);
	else
		delete q;
}

std::string HoldersText() noexcept
{
	try
	{
		const std::scoped_lock lock(gMutex);
		return gFound != 0u && GetTickCount64() - gFound < kOld ? gText : std::string{};
	}
	catch (...)
	{
		return {};
	}
}
} // namespace xefg_card
