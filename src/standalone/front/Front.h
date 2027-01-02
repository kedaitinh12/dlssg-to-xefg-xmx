#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The standalone's part in the game, the same for every API: it starts the host, keeps the block they share, puts the host's surface over
// the game's window and decides which pictures are handed over. An API's own file only copies. 32 and 64-bit.

#include "../PacerPolicy.h"
#include "../Protocol.h"

#include <Windows.h>

#include <atomic>
#include <mutex>
#include <optional>
#include <string>

struct IDCompositionDevice;
struct IDCompositionTarget;
struct IDCompositionVisual;

namespace xemfg_standalone
{

void FrontLog(const char* format, ...) noexcept; // XeMFG-Standalone.log, next to the dll

// A fence of Direct3D 11 or 12 reaches a value, or the time is over
template <class Fence>
void WaitForFence(Fence* fence, uint64_t value, uint32_t ms) noexcept
{
	if (!fence || fence->GetCompletedValue() >= value)
		return;
	static thread_local const HANDLE e = CreateEventW(nullptr, FALSE, FALSE, nullptr); // for as long as the game's thread lives
	ResetEvent(e);
	if (e && SUCCEEDED(fence->SetEventOnCompletion(value, e)))
		WaitForSingleObject(e, ms);
}

struct Picture
{
	Api api = Api::None;
	HWND window = nullptr;
	uint32_t width = 0u, height = 0u;
	uint32_t format = 0u;     // DXGI_FORMAT
	uint32_t colorSpace = 0u; // DXGI_COLOR_SPACE_TYPE
	uint32_t flags = 0u;      // kRequestBottomUp, kRequestWithout
	LUID adapter{};
	bool exclusive = false; // the display is the game's alone: nothing can be put over it
	// From outside the game (kRequestOutside)
	uint32_t process = 0u; // the game's
	int64_t at = 0;        // when Windows had the picture, in QueryPerformanceCounter ticks
};

// What an API's file opens from the host's answer. The handles in it are the front's to close after that
struct Shared
{
	HANDLE slot[kSlots]{};
	uint64_t slotBytes[kSlots]{};
	HANDLE without[kSlots]{}; // for the pictures without the game's interface, with kRequestWithout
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
	int64_t LastCall() const noexcept { return cameBack.load(std::memory_order_relaxed); } // when the game last showed a picture, 0: never

	bool Start(HMODULE self, bool fromOutside = false) noexcept; // reads the ini, false: stay out of this game
	bool Active() const noexcept { return active; }

	// Whether this one's pictures are taken: a swap chain, a device or a window that shows one of this size now, only compared. The one with
	// the most pixels is the game, so a launcher's or a tool's window stays as it is
	bool Mine(const void* who, Api api, HWND window, uint32_t width, uint32_t height) noexcept;
	bool IsMine(const void* who) const noexcept { return source.load(std::memory_order_acquire) == who; }

	// In the game's call that shows a picture, before it goes through. taken: the value of the fence that was opened, 0 without one.
	// drawn: waits, not longer than that, until the graphics card is through with that picture and its copy.
	// May wait: this is where the game is held back to what the display can show, and from working ahead of the graphics card
	Step Next(const Picture& picture, uint64_t taken, void (*drawn)(uint64_t number, uint32_t ms)) noexcept;
	const Shared& Handles() const noexcept { return shared; }
	void Opened(bool ok) noexcept;
	uint32_t Slot() const noexcept { return static_cast<uint32_t>(number % kSlots); }
	uint64_t Number() const noexcept { return number; }
	void Without(bool there) noexcept { block->pictureWithout[Slot()].store(there ? 1u : 0u, std::memory_order_relaxed); } // before Handed(), with kRequestWithout
	void Handed() noexcept;
	static void CallIsOver() noexcept; // on every thread, behind each hooked call: the game goes on

	// The host's surface covers the window: the game's own picture isn't seen, and needn't wait for the display
	bool Covered() const noexcept { return covered; }
	bool Taking() const noexcept { return taking; } // after Next(): the host is there and wants pictures, if not this one
	// A game that waits for its own pictures is to have one more on its way, as it is held back (OneMore). On the thread that shows them
	bool WantsOneMore() const noexcept { return covered && givesOneMore; }
	bool SaysWaits() const noexcept { return waitsChanged.load(std::memory_order_relaxed) < 40u; } // into the log: it can go to and fro for hours
	void Waits(uint32_t how) noexcept // for the menu: kWaits...
	{
		waitsChanged.fetch_add(1u, std::memory_order_relaxed);
		if (block)
			block->gameWaits.store(how, std::memory_order_relaxed);
	}
	Block& Shares() const noexcept { return *block; }
	bool WantsScene() const noexcept { return scene; } // Scene.h
	bool Borderless() const noexcept { return active && borderless; } // exclusive fullscreen is made a window as large as the screen
	void Leave() noexcept; // the device or the window goes away
	void Hide() noexcept;  // takes the surface off the window until the next picture
	bool Broken() const noexcept { return broken; } // for good
	void Stop() noexcept;
	void End(uint32_t ms) noexcept; // from outside: waits for the host, not longer than that

	const std::wstring& Folder() const noexcept { return folder; }

private:
	Front() = default;
	bool StartHost() noexcept;
	bool LeaveOut(bool& hadScene) noexcept;
	void Guard(bool on) noexcept;
	void Cover(bool on, HWND window) noexcept;
	HRESULT Fit() noexcept;
	void TakeHandles() noexcept;
	void DropSurface() noexcept;
	void CloseShared() noexcept;
	void LeaveLocked() noexcept;
	int64_t GoesOn() noexcept;
	bool OtherHostHere() const noexcept;

	std::mutex mutex;
	std::wstring folder, ini;
	bool active = false, started = false, covered = false, broken = false, borderless = true, taking = false, scene = false;
	bool inGame = true; // 64-bit: the host is a thread here
	bool outside = false;

	HANDLE mapping = nullptr, wake = nullptr, hostProcess = nullptr, hostThread = nullptr;
	Block* block = nullptr;
	Picture asked{};
	uint32_t opened = 0u;  // the generation whose handles are open
	uint32_t handled = 0u; // the last one whose handles were taken over
	uint64_t number = 0u, firstOfGeneration = 1u;
	std::atomic<int64_t> cameBack{ 0 }; // the game's last call that showed a picture
	int64_t began = 0, called = 0;
	uint32_t calls = 0u;
	std::optional<Holder> holder; // with LowLatency
	uint64_t through = 0u;        // the last picture that it knows of that the graphics card is through with it
	bool handed = false;          // a picture, in the call that isn't over yet
	Shared shared{};

	HWND coveredWindow = nullptr;
	IDCompositionDevice* composition = nullptr;
	IDCompositionTarget* target = nullptr;
	IDCompositionVisual* visual = nullptr;
	HANDLE surface = nullptr;
	bool surfaceFailed = false, saidExclusive = false;
	LONG fitted[4]{}; // the window's and the surface's size that the visual was scaled for

	std::atomic<const void*> source{ nullptr };
	Api sourceApi = Api::None;
	HWND sourceWindow = nullptr;
	uint64_t sourcePixels = 0u;
	int64_t sourceAt = 0;

	bool guarded = false;
	uint32_t pictures = 0u;
	Limiter limiter;
	std::optional<LimitStart> limitStart; // in the limiter's place, with limitAtStart
	int64_t startHeld = 0;                // how long the game was held at the start of this picture
	std::optional<Evener> evener; // with the first picture that is to be evened out
	OneMore oneMore;
	bool givesOneMore = false;
	std::atomic<uint32_t> waitsChanged{ 0u };
	Thinner thinner;
	uint64_t lastBeat = 0u;
	int64_t lastBeatAt = 0;
	uint32_t lastState = 0xFFFFFFFFu;
};

void WatchInput(HWND window, Block* block) noexcept; // Input.cpp, with every picture
void MakeBorderless(HWND window) noexcept;
bool KeepShared(HWND window) noexcept; // true: the window has another size soon

// FindInterface, as it was when the game started: for the APIs whose front looks for the interface by itself
inline bool WantsInterface() noexcept
{
	static const bool wants = GetPrivateProfileIntW(L"Standalone", L"FindInterface", 0, (Front::Get().Folder() + L"XeMFG-Standalone.ini").c_str()) != 0;
	return wants;
}

// One file per API
void InstallD3d8Front() noexcept;
void InstallD3d9Front() noexcept;
void InstallDxgiFront() noexcept; // Direct3D 10, 11 and 12
void InstallOpenGlFront() noexcept;
void InstallVulkanFront() noexcept;

} // namespace xemfg_standalone
