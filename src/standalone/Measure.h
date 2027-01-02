#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// "Measurements" in the menu: a table on the screen and a file with PresentMon's columns, from what the host sees by itself (MeasurePolicy.h),
// without an administrator's rights. And every frame says what it is to a PresentMon that is running.

#include "MeasurePolicy.h"
#include "../Timing/CardHolders.h"
#include "../Timing/CardSensors.h"

#include <dxgi1_4.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <vector>

struct PresentMonProvider;

namespace xemfg_standalone
{

// The share of its time that the busiest part of a graphics card works, as the Task Manager has it: all programs together
class CardLoad
{
public:
	double Next(const LUID& adapter, int64_t now) noexcept; // below 0 when it isn't known. Asks once a second
	void Reset() noexcept;

private:
	int64_t asked = 0;
	EngineLoad engines;
	uint32_t nodes = 0u;
	double busy = -1.0;
	bool failed = false;
};

class Meter
{
public:
	Meter() noexcept;
	~Meter();
	Meter(const Meter&) = delete;
	Meter& operator=(const Meter&) = delete;

	bool On() const noexcept { return any.load(std::memory_order_relaxed); }

	// ---- On the thread that makes the frames
	void Arrived(const GamePicture& p) noexcept; // every picture that gets to the host, also one that nothing is shown of
	void Look(const LUID& adapter, uint32_t process) noexcept; // what the graphics card does, and the game's memory on it

	// ---- On the thread that shows them
	// Right before a frame's Present, on the same thread: what it is
	void Tell(uint64_t picture, bool generated) noexcept;

	// What the menu asks for. test: the display's times are needed for the latency test. ini: the file goes beside it. process: the game's
	void Want(bool table, bool file, bool test, const wchar_t* ini, uint32_t process) noexcept;
	// After its Present
	void Frame(ShownFrame f, IDXGISwapChain3* surface, bool vsync) noexcept;
	void Click(int64_t at) noexcept;
	void Broke() noexcept { display.Reset(); } // the surface has another size: DXGI counts anew

	// The table, null while there is nothing to tell. waits: how long Frame Warp's turn is old when the graphics card uses it (QueueWait.h), below 0: not known
	const char* Text(double makeMs, uint32_t frames, double waitsMs, double waitsMostMs) noexcept;
	double ToDisplayMs() const noexcept { return numbers.ToDisplayMs(); } // from our Present on, 0 while it isn't known
	const char* File() const noexcept { return name; }         // that is being written, for the menu. Empty: none
	// For "Record a test" (TestRunPolicy.h)
	void Restart(size_t kept) { numbers.Restart(kept); }
	Measurements::Table Numbers() const { return numbers.Now(); }
	const xefg_card::Reading& Card() const noexcept { return source.card; }
	double Busy() const noexcept { return busy.load(std::memory_order_relaxed); }
	const std::string& Game() const noexcept { return source.application; }
	void Stop() noexcept;

private:
	void Rest() noexcept; // nobody asks the graphics card any more

	PresentMonProvider* provider = nullptr;
	std::atomic<bool> any{ false };
	std::mutex mutex; // the pictures that arrived and the sensors
	std::vector<GamePicture> arrived;
	xefg_card::Sensors sensors;
	CardLoad load;
	std::atomic<double> busy{ -1.0 };

	Measurements numbers;
	DisplayTimes display;
	MeasureSource source;
	std::FILE* file = nullptr;
	bool on = false, wantsFile = false;
	char name[80]{}, text[1100]{};
	double perRefresh = 0.0;
	uint32_t lastRefresh = 0u;
	int64_t lastSync = 0, told = 0, flushed = 0;
};

} // namespace xemfg_standalone
