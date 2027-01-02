// SPDX-License-Identifier: GPL-3.0-or-later
//
// src/StackRoom.h: work that takes more of the stack than a game's thread has left. Each thread and fiber here has a stack of a known size, and the work
// uses a known part of one.
//
//   stack_room_test [0 | 1]     the value that XEFG_STACK_ROOM has in the environment, which is read once: a run each

#include "../../src/StackRoom.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>

namespace
{
int gFailed = 0;
void Check(bool ok, const char* what)
{
	std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
	gFailed += !ok;
}

// So much of the stack, a page after the other as the compiler's own frames go. What is done with the page after the call keeps the compiler from making a
// loop of it
__declspec(noinline) size_t Use(size_t kilobytes)
{
	volatile char page[4096];
	page[0] = 1;
	const size_t below = kilobytes <= 4u ? 0u : Use(kilobytes - 4u);
	page[4095] = page[0];
	return below + static_cast<size_t>(page[4095]);
}

DWORD gWorkedOn = 0u;
size_t gTold = 0u, gToldLeft = 0u, gToldUsed = 0u;
DWORD gToldOn = 0u;
std::string gToldWhat;
void Tell(const char* what, size_t left, size_t used) noexcept
{
	++gTold;
	gToldWhat = what;
	gToldLeft = left;
	gToldUsed = used;
	gToldOn = GetCurrentThreadId();
}

constexpr DWORD kReserve = 0x00010000u; // STACK_SIZE_PARAM_IS_A_RESERVATION
void OnThread(size_t kilobytes, const std::function<void()>& what)
{
	const HANDLE t = CreateThread(nullptr, kilobytes * 1024u, [](void* p) -> DWORD { (*static_cast<const std::function<void()>*>(p))(); return 0u; },
		const_cast<std::function<void()>*>(&what), kReserve, nullptr);
	if (!t) { Check(false, "CreateThread"); return; }
	WaitForSingleObject(t, INFINITE);
	CloseHandle(t);
}
// As the job systems of some games do
void OnFiber(size_t kilobytes, const std::function<void()>& what)
{
	OnThread(1024u, [&] {
		struct Both { void* back; const std::function<void()>* what; } both{ ConvertThreadToFiber(nullptr), &what };
		void* const fiber = CreateFiberEx(0u, kilobytes * 1024u, 0u, [](void* p) {
			auto& b = *static_cast<Both*>(p);
			(*b.what)();
			SwitchToFiber(b.back);
		}, &both);
		if (!both.back || !fiber) { Check(false, "CreateFiberEx"); return; }
		SwitchToFiber(fiber);
		DeleteFiber(fiber);
		ConvertFiberToThread();
	});
}

struct Result { bool moved; size_t left; };
Result Work(size_t kilobytes)
{
	Result r{};
	r.left = stack_room::Left();
	gWorkedOn = 0u;
	const size_t made = stack_room::Do("the test's work", [&] { gWorkedOn = GetCurrentThreadId(); return Use(kilobytes); });
	r.moved = gWorkedOn != GetCurrentThreadId();
	if (made != kilobytes / 4u) Check(false, "what the work returns");
	return r;
}
} // namespace

int main(int argc, char** argv)
{
	setvbuf(stdout, nullptr, _IONBF, 0);
	const char mode = argc > 1 ? argv[1][0] : 'n'; // as needed
	if (mode != 'n') SetEnvironmentVariableA("XEFG_STACK_ROOM", argv[1]);
	stack_room::gTell = &Tell;

	if (mode == '0')
	{
		OnThread(192u, [] { Check(!Work(64u).moved, "XEFG_STACK_ROOM=0: nothing goes to another thread"); });
		return gFailed;
	}
	if (mode == '1')
	{
		OnThread(4096u, [] { Check(Work(64u).moved, "XEFG_STACK_ROOM=1: everything does"); });
		return gFailed;
	}

	// How much is left, against what is known of each
	for (const size_t kb : { size_t(192), size_t(512), size_t(2048) })
	{
		const auto fits = [&](const char* of) {
			const size_t left = stack_room::Left() / 1024u;
			Check(left <= kb && left + 48u >= kb, (std::string(of) + " of " + std::to_string(kb) + " KB has " + std::to_string(left) + " KB left").c_str());
		};
		OnThread(kb, [&] { fits("a thread"); });
		OnFiber(kb, [&] { fits("a fiber"); });
	}

	// The work takes more than all of the small stacks
	const uint32_t before = stack_room::gMoved;
	OnThread(192u, [] { const Result r = Work(1500u); Check(r.moved && gToldWhat == "the test's work", "a thread of 192 KB: the work takes 1500 KB on another"); });
	Check(gTold == 1u && gToldLeft < 192u * 1024u && gToldLeft > 128u * 1024u, "the log is told how much was left");
	std::printf("     it took %zu KB\n", gToldUsed / 1024u);
	Check(gToldUsed >= 1500u * 1024u && gToldUsed < 1700u * 1024u, "and how much it took");
	Check(gToldOn != 0u && gToldOn == gWorkedOn, "on the thread that has the room");
	OnFiber(128u, [] { Check(Work(1500u).moved, "a fiber of 128 KB: the same"); });
	OnThread(2048u, [] { Check(!Work(1000u).moved, "a thread of 2 MB: the work is done where it's called"); });
	OnFiber(2048u, [] { Check(!Work(1000u).moved, "a fiber of 2 MB: the same"); });
	Check(stack_room::gMoved == before + 2u, "counted");
	// A large stack with little left
	OnThread(2048u, [] {
		struct Deep { static __declspec(noinline) bool Down() {
			volatile char page[4096]; page[0] = 1;
			return stack_room::Left() > 150u * 1024u ? Down() && page[0] == 1 : Work(1500u).moved && page[0] == 1; } };
		Check(Deep::Down(), "a thread of 2 MB that has used nearly all of it");
	});

	// Work within work, as XeFG's start makes pipelines
	OnThread(192u, [] {
		DWORD outer = 0u, inner = 0u;
		stack_room::Do("the outer", [&] { outer = GetCurrentThreadId(); stack_room::Do("the inner", [&] { inner = GetCurrentThreadId(); }); });
		Check(outer == inner && outer != GetCurrentThreadId(), "work within work stays on the thread that was made");
	});

	// What the work throws, what it returns, and how the thread is
	OnThread(192u, [] {
		bool caught = false;
		try { stack_room::Do("a throw", [] { Use(1000u); throw std::runtime_error("as told"); }); }
		catch (const std::runtime_error& e) { caught = std::strcmp(e.what(), "as told") == 0; }
		Check(caught, "what it throws arrives where it was asked for");
		struct Whole { int a; std::string b; };
		const Whole w = stack_room::Do("a result", [] { return Whole{ 7, std::string(100, 'x') }; });
		Check(w.a == 7 && w.b == std::string(100, 'x'), "what it returns as well");
		SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
		_mm_setcsr(_mm_getcsr() | 0x8040u); // denormal numbers as zero
		int priority = 0;
		unsigned floats = 0u;
		stack_room::Do("how it is", [&] { priority = GetThreadPriority(GetCurrentThread()); floats = _mm_getcsr(); });
		Check(priority == THREAD_PRIORITY_ABOVE_NORMAL, "the thread has the priority of the game's");
		Check((floats & 0x8040u) == 0x8040u, "and its way with very small numbers");
	});
	return gFailed;
}
