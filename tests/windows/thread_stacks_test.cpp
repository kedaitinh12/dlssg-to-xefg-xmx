// SPDX-License-Identifier: GPL-3.0-or-later
//
// src/ThreadStacks.h and the watchdog that asks for it: threads of this program stand in functions that are known, and the report has to say so
#include "../../src/StallWatchdog.h"
#include "../../src/ThreadStacks.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

namespace
{
int failed = 0;
void Check(const char* what, bool ok, const std::string& how = {})
{
	std::printf("%-88s %s%s%s\n", what, ok ? "passed" : "FAILED", how.empty() ? "" : ": ", how.c_str());
	failed += !ok;
}

HANDLE go = CreateEventW(nullptr, TRUE, FALSE, nullptr);
std::atomic<uint64_t> turns{ 0u };
volatile int kept = 0;

__declspec(noinline) void StandsHere()
{
	WaitForSingleObject(go, INFINITE);
	kept = kept + 1; // so that the call above isn't the function's last
}
__declspec(noinline) void CallsIt()
{
	StandsHere();
	kept = kept + 1;
}
void Runs()
{
	while (WaitForSingleObject(go, 0) != WAIT_OBJECT_0)
		turns.fetch_add(1u);
}

// The place in this program that a line names after `from`, as far behind a function's beginning. -1: none
long long Behind(const std::string& line, const void* function)
{
	char path[MAX_PATH]{};
	GetModuleFileNameA(nullptr, path, MAX_PATH);
	const std::string name = std::string(path).substr(std::string(path).find_last_of('\\') + 1u) + "+0x";
	const long long begins = reinterpret_cast<const char*>(function) - reinterpret_cast<const char*>(GetModuleHandleW(nullptr));
	long long nearest = -1;
	for (size_t at = line.find(name); at != std::string::npos; at = line.find(name, at + 1u))
	{
		const long long off = static_cast<long long>(std::strtoull(line.c_str() + at + name.size(), nullptr, 16)) - begins;
		if (off > 0 && (nearest < 0 || off < nearest))
			nearest = off;
	}
	return nearest;
}

std::vector<std::string> log;
std::atomic<int> logged{ 0 }, asked{ 0 };
} // namespace

int main()
{
	const uint8_t direct[8] = { 0, 0, 0, 0xE8, 1, 2, 3, 4 }, inMemory[8] = { 0, 0, 0xFF, 0x15, 1, 2, 3, 4 }, inRegister[8] = { 0, 0, 0, 0, 0, 0, 0xFF, 0xD0 }, none[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
	Check("what a call looks like", ThreadStacks::AfterCall(direct + 8) && ThreadStacks::AfterCall(inMemory + 8) && ThreadStacks::AfterCall(inRegister + 8) && !ThreadStacks::AfterCall(none + 8));
	using ThreadStacks::detail::SameButForLeftovers;
	Check("what an old call left on the stack doesn't make it another place", SameButForLeftovers({ 1, 2, 3, 4 }, { 1, 9, 2, 3, 8, 4 }) && SameButForLeftovers({ 1, 9, 2 }, { 1, 2 }) &&
		!SameButForLeftovers({ 1, 2, 3 }, { 1, 3, 2, 5 }) && !SameButForLeftovers({ 1, 2 }, { 5, 2 }) && !SameButForLeftovers({ 1 }, { 1, 2 }) && !SameButForLeftovers({ 1, 2 }, { 1, 3, 4, 5, 6, 7, 2 }));

	ThreadStacks::Prepare();
	std::vector<std::thread> threads;
	for (int i = 0; i < 3; ++i)
		threads.emplace_back(&CallsIt);
	SetThreadDescription(threads.front().native_handle(), L"the first one");
	threads.emplace_back(&Runs);
	Sleep(300);
	const auto began = std::chrono::steady_clock::now();
	const std::vector<std::string> lines = ThreadStacks::Take();
	const double took = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count();
	for (const std::string& line : lines)
		std::printf("  %s\n", line.c_str());
	std::string mine;
	for (const std::string& line : lines)
		if (line.find("the first one") != std::string::npos)
			mine = line;
	const long long here = Behind(mine, reinterpret_cast<const void*>(&StandsHere)), caller = Behind(mine, reinterpret_cast<const void*>(&CallsIt));
	Check("where a thread waits, and who called that", here > 0 && here < 64 && caller > 0 && caller < 64 && mine.find("ntdll.dll+0x") != std::string::npos, std::to_string(here) + " and " + std::to_string(caller) + " bytes behind the two functions' beginnings");
	Check("three at the same place are in one line", std::count(mine.begin(), mine.end(), ',') >= 3);
	const uint64_t before = turns.load();
	Sleep(50);
	Check("every thread goes on", turns.load() > before);
	Check("it doesn't take long", took < 2000.0, std::to_string(took) + " ms");
	Check("no window of this program hangs", !ThreadStacks::WindowHangs());

	// The watchdog asks again until it's told that it needn't, and not once frames come again
	StallWatchdog::SetStacksCallback([](const char* stage) noexcept { return ++asked >= 3 && std::string(stage) == "evaluate"; });
	StallWatchdog::OnContextReady([](const std::string& json) noexcept { std::printf("  stall %s\n", json.c_str()); ++logged; }, []() noexcept -> const char* { return "test"; }, [] { return std::string("none"); });
	{
		const StallWatchdog::ScopedEvaluate inside;
		Sleep(static_cast<DWORD>(StallWatchdog::kInCallStallMs + 5u * StallWatchdog::kPollIntervalMs));
	}
	Check("a stall is logged once and its threads are asked for until they are there", logged == 1 && asked == 3, std::to_string(logged) + " and " + std::to_string(asked));

	SetEvent(go);
	for (std::thread& t : threads)
		t.join();
	std::printf("== %d failed\n", failed);
	return failed ? 1 : 0;
}
