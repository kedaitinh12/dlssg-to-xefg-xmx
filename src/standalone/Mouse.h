#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// What the mouse does, count by count, as the game gets it and not where the cursor is, and where a gamepad's right stick is (XInput). A process has one registration for that ("raw
// input"), and in the game's it is the game's. So XeMFG-Host.exe listens: in a 32-bit game it is the host's process anyway, for a 64-bit
// one it is started for this alone, as XeMFG-Host.exe --mouse <ring> <game> <quit>, and it ends with the game.

#include <Windows.h>

#include <atomic>
#include <cstdint>
#include <thread>

namespace xemfg_warp { class MouseTrack; class StickTrack; }

namespace xemfg_standalone
{

struct MouseRing
{
	static constexpr uint32_t kEvents = 1024u, kSticks = 256u, kStarting = 0u, kListening = 1u, kFailed = 2u;
	struct Event
	{
		int64_t at; // QueryPerformanceCounter
		int32_t x, y;
	};
	struct Stick
	{
		int64_t at;
		float x, y; // to the right and down, from -1 to 1
	};
	std::atomic<uint64_t> count; // so far, event n is in n % kEvents
	std::atomic<uint32_t> state;
	uint32_t error; // why it failed, or while it listens why Windows doesn't hand over every report
	std::atomic<int64_t> click; // when a button went down last
	std::atomic<uint64_t> stickCount; // while it is pushed, and once when it was let go
	Event events[kEvents];
	Stick sticks[kSticks];
};
static_assert(sizeof(MouseRing::Event) == 16u && sizeof(MouseRing::Stick) == 16u && sizeof(MouseRing) == 32u + 16u * (MouseRing::kEvents + MouseRing::kSticks));

// Until one of the handles is signalled. In a process of the mod's own only
void ListenToMouse(MouseRing& ring, const HANDLE* quit, uint32_t quits) noexcept;

class Mouse
{
public:
	~Mouse() { Stop(); }
	// own: this is the mod's own process, not the game's. ini: the full path of XeMFG-Standalone.ini, the exe is beside it
	bool Start(const wchar_t* ini, bool own) noexcept;
	void Read(xemfg_warp::MouseTrack& track, xemfg_warp::StickTrack& stick) noexcept; // what is new
	int64_t Clicked() noexcept; // when a button went down, once for each. 0: none did since the last time
	void Stop() noexcept;
	bool Listening() const noexcept { return ring && ring->state.load(std::memory_order_acquire) == MouseRing::kListening; }
	bool InSums() const noexcept { return Listening() && ring->error != 0u; } // of what the mouse reports, by Windows
	uint32_t Error() const noexcept { return failed ? failed : ring && ring->state.load(std::memory_order_acquire) == MouseRing::kFailed ? ring->error : 0u; }

private:
	MouseRing* ring = nullptr;
	HANDLE mapping = nullptr, quit = nullptr, process = nullptr;
	std::thread thread;
	uint64_t read = 0u, readSticks = 0u;
	int64_t lastClick = 0;
	uint32_t failed = 0u;
};

} // namespace xemfg_standalone
