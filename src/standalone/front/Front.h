#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The standalone's part in the game, the same for every API: it starts the host, keeps the block they share, puts the host's surface over
// the game's window and decides which pictures are handed over. An API's own file only copies. 32 and 64-bit.

#include "../PacerPolicy.h"
#include "../Protocol.h"

#include <Windows.h>

#include <mutex>
#include <string>

struct IDCompositionDevice;
struct IDCompositionTarget;
struct IDCompositionVisual;

namespace xemfg_standalone
{

void FrontLog(const char* format, ...) noexcept; // XeMFG-Standalone.log, next to the dll

struct Picture
{
	Api api = Api::None;
	HWND window = nullptr;
	uint32_t width = 0u, height = 0u;
	uint32_t format = 0u;     // DXGI_FORMAT
	uint32_t colorSpace = 0u; // DXGI_COLOR_SPACE_TYPE
	uint32_t flags = 0u;      // kRequestBottomUp
	LUID adapter{};
	bool exclusive = false; // the display is the game's alone: nothing can be put over it
};

// What an API's file opens from the host's answer. The handles in it are the front's to close after that
struct Shared
{
	HANDLE slot[kSlots]{};
	uint64_t slotBytes[kSlots]{};
	HANDLE readyFence = nullptr, takenFence = nullptr;
};

enum class Step : uint32_t
{
	Nothing, // the game goes on as it would
	Open,    // open what Shared() has, then answer with Opened()
	Copy,    // copy the picture into slot(), signal number() behind it, then Handed()
};

class Front
{
public:
	static Front& Get() noexcept;

	bool Start(HMODULE self) noexcept; // reads the ini, false: stay out of this game
	bool Active() const noexcept { return active; }

	// In the game's call that shows a picture, before it goes through. taken: the value of the fence that was opened, 0 without one.
	// May wait: this is where the game is held back to what the display can show
	Step Next(const Picture& picture, uint64_t taken) noexcept;
	const Shared& Handles() const noexcept { return shared; }
	void Opened(bool ok) noexcept;
	uint32_t Slot() const noexcept { return static_cast<uint32_t>(number % kSlots); }
	uint64_t Number() const noexcept { return number; }
	void Handed() noexcept;

	// The host's surface covers the window: the game's own picture isn't seen, and needn't wait for the display
	bool Covered() const noexcept { return covered; }
	bool Borderless() const noexcept { return active && borderless; } // exclusive fullscreen is made a window as large as the screen
	void Leave() noexcept; // the device or the window goes away
	void Stop() noexcept;

	const std::wstring& Folder() const noexcept { return folder; }

private:
	Front() = default;
	bool StartHost() noexcept;
	bool LeaveOut() noexcept;
	void Guard(bool on) noexcept;
	void Cover(bool on, HWND window) noexcept;
	HRESULT Fit() noexcept;
	void TakeHandles() noexcept;
	void DropSurface() noexcept;
	void CloseShared() noexcept;
	bool OtherHostHere() const noexcept;

	std::mutex mutex;
	std::wstring folder, ini;
	bool active = false, started = false, covered = false, broken = false, borderless = true;
	bool inGame = true; // 64-bit: the host is a thread here

	HANDLE mapping = nullptr, wake = nullptr, hostProcess = nullptr, hostThread = nullptr;
	Block* block = nullptr;
	Picture asked{};
	uint32_t opened = 0u;  // the generation whose handles are open
	uint32_t handled = 0u; // the last one whose handles were taken over
	uint64_t number = 0u, firstOfGeneration = 1u;
	Shared shared{};

	HWND coveredWindow = nullptr;
	IDCompositionDevice* composition = nullptr;
	IDCompositionTarget* target = nullptr;
	IDCompositionVisual* visual = nullptr;
	HANDLE surface = nullptr;
	bool surfaceFailed = false, saidExclusive = false;
	LONG fitted[4]{}; // the window's and the surface's size that the visual was scaled for

	bool guarded = false;
	uint32_t pictures = 0u;
	Limiter limiter;
	uint64_t lastBeat = 0u;
	int64_t lastBeatAt = 0;
	uint32_t lastState = 0xFFFFFFFFu;
};

void WatchInput(HWND window, Block* block) noexcept; // Input.cpp, with every picture
void MakeBorderless(HWND window) noexcept;

// One file per API. Each installs its hooks when the game has loaded the API's dll
void InstallDxgiFront() noexcept;

} // namespace xemfg_standalone
