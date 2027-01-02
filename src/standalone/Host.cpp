// SPDX-License-Identifier: GPL-3.0-or-later
//
// The standalone host: takes the game's pictures out of the shared slots, estimates the motion between them, has the frames between
// made, and shows all of them at the times the pacer gives. See Protocol.h.
//
// Two queues and two threads. The worker records everything that makes frames on a compute queue. The other thread owns the surface: it
// waits on the CPU for a frame to be done, until its time has come, then copies and presents it on a direct queue of its own. No queue ever
// waits for another one on the GPU, and never for the game's.
//
// Both are on the card that the game draws with. With FramesOn they can be on another one, and the pictures go there first (TwoCards.h).

#include "Host.h"

#include "AfterPresent.h"
#include "AntiLag.h"
#include "Dx12.h"
#include "Edges.h"
#include "Generator.h"
#include "HostSettings.h"
#include "Measure.h"
#include "Menu.h"
#include "MenuPad.h"
#include "Movers.h"
#include "PacerPolicy.h"
#include "PictureMotion.h"
#include "PluginBridge.h"
#include "QuietQueue.h"
#include "SceneTally.h"
#include "TargetMemory.h"
#include "TestRunPolicy.h"
#include "TwoCards.h"
#include "Warp.h"
#include "../DriverEvents.h"
#include "../WineCompat.h"
#include "../warp/QueueWait.h"

#include <d3d12.h>
#include <dcomp.h>
#include <dwmapi.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <share.h>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "XemfgTake.h"
#include "XemfgSame.h"
#include "XemfgMotion.h"
#include "XemfgSceneMotion.h"
#include "XemfgMoverPrepareCS.h"
#include "XemfgMoverJudgeCS.h"
#include "XemfgMoverSeekCS.h"
#include "XemfgMoverSpreadCS.h"
#include "XemfgMoverSettleCS.h"
#include "XemfgMoverTakeCS.h"
#include "XemfgMoverFillCS.h"
#include "XemfgMoverPickCS.h"
#include "XemfgMoverTidyCS.h"
#include "XemfgMoverApplyCS.h"
#include "XemfgShowVs.h"
#include "XemfgShowPs.h"
#include "XemfgShowEasuPs.h"
#include "XemfgShowRcasPs.h"
#include "XemfgShowMakoPs.h"

using Microsoft::WRL::ComPtr;

namespace xemfg_standalone
{
namespace
{
constexpr uint32_t kGroups = 2u;      // one is shown while the next is made
constexpr uint32_t kTimes = 4u;       // of a group's work: from 0 to 1, less the wait from 2 to 3 for the comparison of two pictures
constexpr uint32_t kBackBuffers = 3u;
constexpr DWORD kGpuTimeoutMs = 2000u;
constexpr double kStillMs = 200.0; // a picture is shown at least so often while nothing moves
constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr auto kWrite = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
constexpr auto kCommon = D3D12_RESOURCE_STATE_COMMON;

int64_t Now() noexcept
{
	LARGE_INTEGER t{};
	QueryPerformanceCounter(&t);
	return t.QuadPart;
}

int64_t TicksPerSecond() noexcept
{
	static const int64_t f = [] { LARGE_INTEGER v{}; QueryPerformanceFrequency(&v); return v.QuadPart; }();
	return f;
}

// The picture as the host works on it: 8 bits, 10 bits or half floats. UNKNOWN for a format that isn't taken
DXGI_FORMAT WorkFormat(DXGI_FORMAT f) noexcept
{
	switch (f)
	{
	case DXGI_FORMAT_R8G8B8A8_UNORM:
	case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
	case DXGI_FORMAT_R8G8B8A8_TYPELESS:
	case DXGI_FORMAT_B8G8R8A8_UNORM:
	case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
	case DXGI_FORMAT_B8G8R8A8_TYPELESS:
	case DXGI_FORMAT_B8G8R8X8_UNORM:
	case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
	case DXGI_FORMAT_B8G8R8X8_TYPELESS:
		return DXGI_FORMAT_R8G8B8A8_UNORM;
	case DXGI_FORMAT_R10G10B10A2_UNORM:
	case DXGI_FORMAT_R10G10B10A2_TYPELESS:
		return DXGI_FORMAT_R10G10B10A2_UNORM;
	case DXGI_FORMAT_R16G16B16A16_FLOAT:
	case DXGI_FORMAT_R16G16B16A16_TYPELESS:
		return DXGI_FORMAT_R16G16B16A16_FLOAT;
	default:
		return DXGI_FORMAT_UNKNOWN;
	}
}

// What a slot is read as: the picture's values as they are, without an sRGB conversion
DXGI_FORMAT ReadFormat(DXGI_FORMAT f) noexcept
{
	switch (f)
	{
	case DXGI_FORMAT_B8G8R8A8_UNORM:
	case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
	case DXGI_FORMAT_B8G8R8A8_TYPELESS:
		return DXGI_FORMAT_B8G8R8A8_UNORM;
	case DXGI_FORMAT_B8G8R8X8_UNORM:
	case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
	case DXGI_FORMAT_B8G8R8X8_TYPELESS:
		return DXGI_FORMAT_B8G8R8X8_UNORM;
	default:
		return WorkFormat(f);
	}
}

HostSettings ReadSettings(const wchar_t* ini) noexcept
{
	HostSettings s{};
	if (!ini || !*ini)
		return s;
	const auto number = [ini](const wchar_t* key, int fallback) noexcept {
		return static_cast<int>(GetPrivateProfileIntW(L"Standalone", key, fallback, ini));
	};
	s.multiplier = static_cast<uint32_t>((std::max)(number(L"Multiplier", static_cast<int>(s.multiplier)), 0));
	s.targetFps = static_cast<uint32_t>((std::max)(number(L"TargetFps", static_cast<int>(s.targetFps)), 0));
	s.leastFps = static_cast<uint32_t>((std::max)(number(L"LeastFps", static_cast<int>(s.leastFps)), 0));
	s.skipRepeats = number(L"SkipRepeats", s.skipRepeats) != 0;
	s.notices = number(L"Notices", s.notices) != 0;
	s.limitToDisplay = number(L"LimitToDisplay", s.limitToDisplay) != 0;
	s.copyAhead = number(L"CopyAhead", s.copyAhead) != 0;
	s.paceByGame = number(L"PaceByGame", s.paceByGame) != 0;
	s.evenPictures = number(L"EvenPictures", s.evenPictures) != 0;
	s.easeOff = number(L"EaseOff", s.easeOff) != 0;
	s.limitAtStart = number(L"LimitAtStart", s.limitAtStart) != 0;
	s.mendEdges = number(L"MendEdges", s.mendEdges) != 0;
	s.madeBy = static_cast<MadeBy>((std::max)(number(L"Generator", 0), 0));
	s.vMotion = number(L"VMotion", s.vMotion) != 0;
	s.frayxelPairs = static_cast<uint32_t>((std::max)(number(L"FrayxelPairs", static_cast<int>(s.frayxelPairs)), 0));
	s.lowLatency = number(L"LowLatency", s.lowLatency) != 0;
	s.oneMore = number(L"OneMorePicture", s.oneMore) != 0;
	s.antiLagNotice = number(L"AntiLagNotice", s.antiLagNotice) != 0;
	s.presentMark = number(L"PresentMark", s.presentMark);
	s.catchUp = number(L"CatchUp", s.catchUp) != 0;
	s.upscale = number(L"Upscale", s.upscale) != 0;
	s.scaler = static_cast<Scaler>((std::max)(number(L"Scaler", 0), 0));
	s.sharpness = number(L"Sharpness", s.sharpness);
	s.vsync = number(L"VSync", s.vsync) != 0;
	s.framesOn = static_cast<uint32_t>((std::max)(number(L"FramesOn", static_cast<int>(s.framesOn)), 0));
	s.sceneData = number(L"SceneData", s.sceneData) != 0;
	s.findInterface = number(L"FindInterface", s.findInterface) != 0;
	s.findMovers = number(L"FindMovers", s.findMovers) != 0;
	s.twoMotions = number(L"TwoMotions", s.twoMotions) != 0;
	s.superResolution = static_cast<uint32_t>((std::max)(number(L"SuperResolution", static_cast<int>(s.superResolution)), 0));
	s.dlssPreset = static_cast<uint32_t>((std::max)(number(L"DlssPreset", static_cast<int>(s.dlssPreset)), 0));
	s.fsrShaders = static_cast<uint32_t>((std::max)(number(L"FsrShaders", static_cast<int>(s.fsrShaders)), 0));
	s.srSharpness = number(L"SrSharpness", s.srSharpness);
	s.srTrails = number(L"SrTrails", s.srTrails) != 0;
	s.light = { number(L"Ssgi", s.light.on) != 0, number(L"SsgiLight", s.light.light), number(L"SsgiShade", s.light.shade),
		number(L"SsgiReach", s.light.reach), number(L"SsgiQuality", s.light.quality), number(L"SsgiShow", s.light.show),
		number(L"Ssr", s.light.mirrors) != 0, number(L"SsrStrength", s.light.strength), number(L"SsrBlur", s.light.blur),
		number(L"SsgiRelief", s.light.relief), number(L"SsgiNormals", s.light.own) != 0,
		number(L"SsgiAway", s.light.away), number(L"SsgiMost", s.light.most), number(L"SsgiBright", s.light.bright) != 0 };
	s.srSteady = number(L"SrSteady", s.srSteady);
	s.sharperTextures = number(L"SharperTextures", s.sharperTextures) != 0;
	wchar_t mode[24]{};
	GetPrivateProfileStringW(L"SceneFeed", L"DlssMode", L"", mode, static_cast<DWORD>(std::size(mode)), ini);
	for (uint32_t i = 0u; i < std::size(kSuperModes); ++i)
		if (_wcsicmp(mode, kSuperModes[i]) == 0)
			s.superMode = i;
	GetPrivateProfileStringW(L"SceneFeed", L"GameTaa", L"", mode, static_cast<DWORD>(std::size(mode)), ini);
	for (const wchar_t* const off : { L"0", L"false", L"off" }) // as the scene feed reads it (scene/shim/ui_host.h)
		s.gameTaa = s.gameTaa && _wcsicmp(mode, off) != 0;
	s.warp = number(L"FrameWarp", s.warp) != 0;
	s.warpStrength = number(L"WarpStrength", s.warpStrength);
	s.warpMost = number(L"WarpMost", s.warpMost);
	s.warpNear = number(L"WarpNear", s.warpNear);
	s.warpLate = number(L"WarpLate", s.warpLate) != 0;
	s.measure = number(L"Measurements", s.measure) != 0;
	s.measureFile = number(L"MeasurementsFile", s.measureFile) != 0;
	s.latencyKey = static_cast<uint32_t>((std::max)(number(L"LatencyKey", static_cast<int>(s.latencyKey)), 0));
	s.testKey = static_cast<uint32_t>((std::max)(number(L"TestKey", static_cast<int>(s.testKey)), 0));
	s.toggleKey = static_cast<uint32_t>((std::max)(number(L"ToggleKey", static_cast<int>(s.toggleKey)), 0));
	s.menuKey = static_cast<uint32_t>((std::max)(number(L"MenuKey", static_cast<int>(s.menuKey)), 0));
	s.menuPad = number(L"MenuPad", s.menuPad) != 0;
	return Clamped(s);
}

// What the menu changes. off: with generated frames off, which is a multiplier of 1 in the file
bool WriteSettings(const wchar_t* ini, const HostSettings& s, bool off) noexcept
{
	if (!ini || !*ini)
		return false;
	const auto number = [ini](const wchar_t* key, int value) noexcept {
		wchar_t text[16]{};
		_itow_s(value, text, 10);
		return WritePrivateProfileStringW(L"Standalone", key, text, ini) != FALSE;
	};
	return number(L"Measurements", s.measure) && number(L"Multiplier", off ? 1 : static_cast<int>(s.multiplier)) && number(L"TargetFps", static_cast<int>(s.targetFps)) && number(L"LeastFps", static_cast<int>(s.leastFps)) &&
		number(L"SkipRepeats", s.skipRepeats) && number(L"Notices", s.notices) && number(L"MenuPad", s.menuPad) && number(L"LimitToDisplay", s.limitToDisplay) &&
		number(L"EvenPictures", s.evenPictures) && number(L"EaseOff", s.easeOff) && number(L"LimitAtStart", s.limitAtStart) && number(L"CopyAhead", s.copyAhead) && number(L"PaceByGame", s.paceByGame) && number(L"MendEdges", s.mendEdges) && number(L"Generator", static_cast<int>(s.madeBy)) && number(L"VMotion", s.vMotion) && number(L"FrayxelPairs", static_cast<int>(s.frayxelPairs)) &&
		number(L"LowLatency", s.lowLatency) && number(L"OneMorePicture", s.oneMore) && number(L"AntiLagNotice", s.antiLagNotice) && number(L"Upscale", s.upscale) && number(L"Scaler", static_cast<int>(s.scaler)) && number(L"Sharpness", s.sharpness) && number(L"VSync", s.vsync) && number(L"FramesOn", static_cast<int>(s.framesOn)) &&
		number(L"SceneData", s.sceneData) && number(L"FindInterface", s.findInterface) && number(L"FindMovers", s.findMovers) && number(L"TwoMotions", s.twoMotions) && number(L"SuperResolution", static_cast<int>(s.superResolution)) && number(L"DlssPreset", static_cast<int>(s.dlssPreset)) && number(L"FsrShaders", static_cast<int>(s.fsrShaders)) &&
		number(L"SrSharpness", s.srSharpness) && number(L"SrTrails", s.srTrails) && number(L"SrSteady", s.srSteady) && number(L"SharperTextures", s.sharperTextures) &&
		number(L"Ssgi", s.light.on) && number(L"SsgiLight", s.light.light) && number(L"SsgiShade", s.light.shade) && number(L"SsgiReach", s.light.reach) &&
		number(L"SsgiQuality", s.light.quality) && number(L"SsgiShow", s.light.show) && number(L"Ssr", s.light.mirrors) && number(L"SsrStrength", s.light.strength) &&
		number(L"SsrBlur", s.light.blur) && number(L"SsgiRelief", s.light.relief) && number(L"SsgiNormals", s.light.own) &&
		number(L"SsgiAway", s.light.away) && number(L"SsgiMost", s.light.most) && number(L"SsgiBright", s.light.bright) &&
		WritePrivateProfileStringW(L"SceneFeed", L"DlssMode", kSuperModes[s.superMode], ini) != FALSE &&
		WritePrivateProfileStringW(L"SceneFeed", L"GameTaa", s.gameTaa ? L"1" : L"0", ini) != FALSE && number(L"FrameWarp", s.warp) && number(L"WarpNear", s.warpNear) && number(L"WarpLate", s.warpLate) && number(L"WarpMost", s.warpMost) && number(L"WarpStrength", s.warpStrength);
}

double RefreshRate(HWND window) noexcept
{
	MONITORINFOEXW info{};
	info.cbSize = sizeof(info);
	DEVMODEW mode{};
	mode.dmSize = sizeof(mode);
	if (!GetMonitorInfoW(MonitorFromWindow(window, MONITOR_DEFAULTTONEAREST), &info) ||
		!EnumDisplaySettingsW(info.szDevice, ENUM_CURRENT_SETTINGS, &mode) || mode.dmDisplayFrequency <= 1u)
		return 0.0;
	return static_cast<double>(mode.dmDisplayFrequency);
}

// Sleeps to just before a time and spins the rest
class Clock
{
public:
	Clock() noexcept
	{
		timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
		if (!timer)
		{
			timer = CreateWaitableTimerExW(nullptr, nullptr, 0, TIMER_ALL_ACCESS);
			coarse = true;
		}
	}
	~Clock()
	{
		if (timer)
			CloseHandle(timer);
	}
	// sooner: an event that ends the wait before. A timeout in milliseconds would be up to 16 of them late
	void Until(int64_t at, HANDLE sooner = nullptr) noexcept
	{
		const int64_t spin = TicksPerSecond() / (coarse ? 500 : 1250); // 2 ms, or 0.8 ms with the fine timer
		const int64_t left = at - Now() - spin;
		if (left > 0 && timer)
		{
			LARGE_INTEGER due{};
			due.QuadPart = -static_cast<LONGLONG>(static_cast<double>(left) * 1e7 / static_cast<double>(TicksPerSecond()));
			if (due.QuadPart < 0 && SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE))
			{
				const HANDLE either[] = { timer, sooner };
				if (WaitForMultipleObjects(sooner ? 2u : 1u, either, FALSE, 1000) == WAIT_OBJECT_0 + 1u)
					return;
			}
		}
		while (Now() < at)
			YieldProcessor();
	}

private:
	HANDLE timer = nullptr;
	bool coarse = false;
};

class Host
{
public:
	Host(const HostStart& s, HostLogFn l) noexcept : start(s), block(*s.block), log(l) {}
	~Host() { Stop(); }

	bool Run() noexcept
	{
		settings = ReadSettings(start.ini);
		block.hostPid = GetCurrentProcessId();
		on = settings.multiplier != 1u;
		if (!on)
			settings.multiplier = 2u; // what the key turns on
		saved = settings;
		savedOn = on;
		working = on;
		Say("info", "host: %ux%s, limit to display %d, upscale %d (scaler %u, sharpness %d), keys 0x%02X and 0x%02X (menu)", on ? settings.multiplier : 1u,
			settings.multiplier == 0u ? " (automatic)" : "", settings.limitToDisplay, settings.upscale, static_cast<unsigned>(settings.scaler), settings.sharpness,
			settings.toggleKey, settings.menuKey);
		SetState(working ? HostState::Starting : HostState::Passing);
		// What Windows' log has of the graphics driver from before: a game that hung the card seldom lived long enough to say so
		try
		{
			eventsThread = std::thread([this] {
				for (const std::string& line : DriverEvents::Recent(DriverEvents::kBefore))
					Say("warn", "host: Windows' log, graphics driver, within the 30 minutes before this start: %s", line.c_str());
			});
		}
		catch (...) // no thread: nobody is told
		{
		}
		Follow();
		for (const uint32_t key : { settings.toggleKey, settings.latencyKey, settings.testKey, settings.menuKey })
			(void)GetAsyncKeyState(static_cast<int>(key)); // what was pressed before says nothing
		try
		{
			keysThread = std::thread([this] {
				for (; !keysEnd.load(std::memory_order_relaxed); Sleep(10))
					LookAtKeys();
			});
		}
		catch (...) // no thread: Keys looks, once a picture
		{
		}

		bool ok = true;
		while (!Stopping())
		{
			HANDLE handles[2] = { start.wake, start.game };
			const DWORD woke = WaitForMultipleObjects(start.game ? 2u : 1u, handles, FALSE, 50u);
			if (woke == WAIT_OBJECT_0 + 1u)
				break; // the game is gone
			if (failed)
				continue; // the front shows the game's own frames from here on
			Messages();
			Keys();
			Follow();
			if (failed)
				continue;
			const uint32_t wanted = block.request.generation.load(std::memory_order_acquire);
			if (wanted != 0u && wanted != generation && !Rebuild(wanted))
			{
				ok = false;
				continue;
			}
			if (!working || generation == 0u)
				continue;
			const uint64_t newest = block.picture.load(std::memory_order_acquire);
			if (newest == last)
				continue;
			if (last != 0u && newest > last + 1u)
				block.skipped.fetch_add(newest - last - 1u, std::memory_order_relaxed);
			Take(newest);
			last = newest;
		}
		Stop();
		return ok;
	}

private:
	struct Frame
	{
		ID3D12Resource* what = nullptr;
		double share = 1.0; // of the way from the picture before to this group's
		int64_t due = 0;    // 0: the pacer says when
		uint64_t done = 0u; // of the work fence
	};
	struct Group
	{
		ComPtr<ID3D12Resource> picture;
		ComPtr<ID3D12Resource> made[kMaxMultiplier - 1u];
		ComPtr<ID3D12CommandAllocator> allocators[kMaxMultiplier];
		Frame list[kMaxMultiplier]; // in the order they're shown. The picture itself can only be the last
		uint32_t frames = 0u;       // of them. 0: this picture falls between two frames
		uint64_t done[kMaxMultiplier - 1u]{}; // of the work fence: when each of made is there. Two that are made together come at once
		uint64_t first = 0u;        // of the work fence: the first list, with everything that is needed to go on
		uint64_t last = 0u;         // of the work fence: the last list. Its allocators can't be used again before
		bool steady = false;        // the frames have their times
		bool compared = false;      // with the picture before, so all four times are there
		uint32_t timed = 0u;        // how many frames were made, once the graphics card's time for them can be read. 0: not timed
		GamePicture game;                 // for the measurements
		int64_t moment = 0, momentBefore = 0; // of the game's own time: this picture's, and the one's that the frames before it come from
		int64_t at = 0, before = 0; // when the game showed the picture and the one that its motion goes to. before is 0 when there is none
		uint64_t number = 0u;
		bool busy = false; // waiting to be shown, or being shown
	};

	bool Stopping() const noexcept { return block.stop.load(std::memory_order_acquire) != 0u; }

	void Say(const char* level, const char* format, ...) noexcept
	{
		if (!log)
			return;
		char text[512];
		va_list args;
		va_start(args, format);
		std::vsnprintf(text, sizeof(text), format, args);
		va_end(args);
		log(level, text);
	}

	void SetState(HostState s) noexcept { block.state.store(static_cast<uint32_t>(s), std::memory_order_release); }

	bool Fail(Reason r, HRESULT hr, const char* where) noexcept
	{
		if (failed)
			return false;
		failed = true;
		block.reason.store(static_cast<uint32_t>(r), std::memory_order_release);
		SetState(HostState::Failed);
		Say("error", "host: off for this session: %s at %s (0x%08x). The game shows its own frames", ReasonName(r), where, static_cast<unsigned>(hr));
		if (r == Reason::DeviceLost)
			for (const std::string& line : DriverEvents::Recent(DriverEvents::kJustNow))
				Say("error", "host: Windows' log, graphics driver: %s", line.c_str());
		return false;
	}

	// What the debug layer has against this file, when it is on
	void Messages() noexcept
	{
		for (; messages && message < messages->GetNumStoredMessages(); ++message)
		{
			SIZE_T bytes = 0;
			messages->GetMessage(message, nullptr, &bytes);
			std::vector<char> data(bytes);
			auto* m = reinterpret_cast<D3D12_MESSAGE*>(data.data());
			if (bytes != 0 && SUCCEEDED(messages->GetMessage(message, m, &bytes)) && m->Severity <= D3D12_MESSAGE_SEVERITY_ERROR)
				Say("error", "debug layer: %s", m->pDescription);
		}
	}

	HostSettings Settings() const noexcept
	{
		std::scoped_lock guard(settingsMutex);
		return settings;
	}

	// later: seconds since the last look
	bool Pressed(uint32_t key, KeyWatch& watch, double later) const noexcept
	{
		if (key == 0u)
			return false;
		const SHORT state = GetAsyncKeyState(static_cast<int>(key));
		return watch.Pressed((state & 0x8000) != 0, (state & 1) != 0, later) && InFront(); // not what is typed into another window
	}

	bool InFront() const noexcept
	{
		const HWND front = GetForegroundWindow();
		return front == nullptr || GetAncestor(front, GA_ROOT) == GetAncestor(GamesWindow(), GA_ROOT);
	}

	// On a thread of its own: a picture can take longer than two taps, or the menu's first one, and then the second tap can't be told from a key that is held (KeyWatch)
	void LookAtKeys() noexcept
	{
		const HostSettings s = Settings();
		const int64_t look = Now();
		const double later = keysAt != 0 ? static_cast<double>(look - keysAt) / static_cast<double>(TicksPerSecond()) : 0.0;
		keysAt = look;
		const uint32_t which[] = { s.toggleKey, s.latencyKey, s.testKey, s.menuKey };
		static_assert(std::size(which) == std::extent_v<decltype(keyTimes)>);
		for (size_t i = 0u; i < std::size(which); ++i)
			if (Pressed(which[i], keyWatches[i], later))
				keyTimes[i].fetch_add(1u, std::memory_order_relaxed);
	}

	void Keys() noexcept
	{
		if (!keysThread.joinable())
			LookAtKeys();
		const auto pressed = [this](size_t i) { // one at a time, the next one with the next look
			const bool is = keyTimes[i].load(std::memory_order_relaxed) != 0u;
			if (is)
				keyTimes[i].fetch_sub(1u, std::memory_order_relaxed);
			return is;
		};
		const HostSettings s = Settings();
		if (pressed(0u))
			on = !on;
		if (pressed(1u))
			TestLatency();
		if (pressed(2u))
			RecordTest();
		const uint32_t times = block.menuAsked.load(std::memory_order_acquire);
		const bool asked = times != menuAsked;
		menuAsked = times;
		pad.Want(menuOpen, s.menuPad && !Outside());
		const bool sticks = pad.Asked() && InFront();
		if (!(Outside() ? asked : pressed(3u) || sticks))
			return;
		const bool open = !menuOpen;
		menuOpen = open;
		block.menuOpen.store(open ? 1u : 0u, std::memory_order_release);
		Say("info", "host: menu %s", open ? "open" : "closed");
		if (open)
			return;
		SavePluginSettings();
		if (std::memcmp(&s, &saved, sizeof(s)) == 0 && savedOn == on)
			return;
		saved = s;
		savedOn = on;
		if (!WriteSettings(start.ini, s, !on))
			Say("warn", "host: XeMFG-Standalone.ini couldn't be written");
	}

	// What the keys and the menu ask for. The menu is drawn over the frames, so they're shown while it is open, generated or not
	void Follow() noexcept
	{
		const HostSettings s = Settings();
		if (generation != 0u) // made, and its route can change while the game runs
		{
			// Another one was picked in the menu, or XeFG can't go on
			if ((s.madeBy != madeByAsked || (xefgBroke && madeBy == MadeBy::XeFg)) && !StartGenerator(s.madeBy, false))
				return;
			const char* const why = generator->OnlyEvenSteps();
			if (why && s.targetFps != 0u && (why != evenSteps || target == 0u))
				Say("warn", "host: %s, so the multiplier is automatic instead of a steady rate", why);
			evenSteps = why;
		}
		const uint32_t test = testAsks.load(std::memory_order_relaxed); // "Record a test" goes before all of them
		const bool asksRate = on && s.targetFps != 0u && !evenSteps && test == 0u;
		if (!asksRate || s.targetFps != target)
			ownPace.Reset();
		const bool byItself = asksRate && ownPace.Alone() && !s.warp && !latencyOn.load(std::memory_order_relaxed), rate = asksRate && !byItself;
		const uint32_t asked = s.targetFps != 0u ? 0u : s.multiplier, wanted = test != 0u ? test : !on || byItself ? 1u : rate ? 2u : asked == 0u ? automatic.Current() : asked;
		block.oneAhead.store(s.lowLatency ? 1u : 0u, std::memory_order_relaxed);
		block.even.store(s.evenPictures && on ? 1u : 0u, std::memory_order_relaxed);
		block.limitAtStart.store(s.limitAtStart && on ? 1u : 0u, std::memory_order_relaxed);
		block.oneMore.store(s.oneMore && on ? 1u : 0u, std::memory_order_relaxed);
		if (s.targetFps != target)
		{
			target = s.targetFps;
			limitStale = true;
		}
		if (wanted != multiplier || rate != steady)
		{
			if (byItself != passes)
				Say("info", byItself ? "host: the game reaches the rate by itself, no frames are made" : "host: the game doesn't reach the rate any more");
			passes = byItself;
			if (multiplier != 0u && rate)
				Say("info", s.targetFps == 1u ? "host: as many frames a second as the display shows" : "host: %u frames a second", s.targetFps);
			else if (multiplier != 0u)
				Say("info", "host: %ux%s", wanted, test != 0u ? " for the test" : on && asked == 0u ? " (automatic)" : "");
			steady = rate;
			steadyPacer.Reset();
			overload.Reset();
			multiplier = wanted;
			block.multiplier.store(wanted, std::memory_order_release);
			limitStale = restart = true; // the generator hasn't seen the last pictures, or makes another number of frames
		}
		const bool work = on || menuOpen || test != 0u;
		if (work == working)
			return;
		working = work;
		restart = true;
		SetState(work ? HostState::Starting : HostState::Passing);
		Say("info", "host: turned %s", work ? "on" : "off");
	}

	HWND Window() const noexcept { return reinterpret_cast<HWND>(static_cast<uintptr_t>(block.request.window)); }
	bool Outside() const noexcept { return (block.request.flags & kRequestOutside) != 0u; } // in a process with the front, and with no game in it
	bool OwnProcess() const noexcept { return start.game != nullptr || Outside(); }
	// The one that the game gets the keyboard and the mouse with. From outside it is whatever has them while the front's window is there
	HWND GamesWindow() const noexcept { return !Outside() ? Window() : IsWindowVisible(Window()) ? GetForegroundWindow() : nullptr; }

	// ---- What lives as long as the host ------------------------------------------------------------------------------------------

	bool EnsureDevice() noexcept
	{
		if (device)
			return true;
		ComPtr<IDXGIFactory4> factory;
		HRESULT hr = CreateDXGIFactory2(0, IID_PPV_ARGS(&factory));
		if (FAILED(hr))
			return Fail(Reason::NoAdapter, hr, "CreateDXGIFactory2");
		// By name. d3d12.lib has these two by ordinal, which isn't the same function in every d3d12.dll a game may have beside it
		const HMODULE d3d12 = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
		const auto createDevice = d3d12 ? reinterpret_cast<PFN_D3D12_CREATE_DEVICE>(GetProcAddress(d3d12, "D3D12CreateDevice")) : nullptr;
		const auto debugInterface = d3d12 ? reinterpret_cast<PFN_D3D12_GET_DEBUG_INTERFACE>(GetProcAddress(d3d12, "D3D12GetDebugInterface")) : nullptr;
		if (!createDevice)
			return Fail(Reason::NoDevice, E_NOINTERFACE, "d3d12.dll");
		wchar_t text[8]{};
		const bool test = GetEnvironmentVariableW(L"XEMFG_STANDALONE_TEST", text, 8u) == 1u && text[0] >= L'1' && text[0] <= L'3';
		blend = test && text[0] == L'1'; // 2 and 3: XeFG, which isn't in the test's dll and fails (tests/standalone/Stubs.cpp)
		if (test && OwnProcess() && debugInterface) // in the game's process the test's game has done it
		{
			ComPtr<ID3D12Debug> debug;
			if (SUCCEEDED(debugInterface(IID_PPV_ARGS(&debug))))
				debug->EnableDebugLayer();
		}
		LUID luid{ block.request.luidLow, block.request.luidHigh };
		ComPtr<IDXGIAdapter1> adapter;
		hr = factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter));
		if (FAILED(hr))
			return Fail(Reason::NoAdapter, hr, "EnumAdapterByLuid");
		hr = createDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&gamesCard));
		if (FAILED(hr))
			return Fail(Reason::NoDevice, hr, "D3D12CreateDevice");
		device = gamesCard;
		// For a test: the way to another card, which ends on the same one
		const bool there = test && GetEnvironmentVariableW(L"XEMFG_STANDALONE_TWO_CARDS", text, 8u) == 1u && text[0] == L'1';
		if (const auto wanted = static_cast<FramesOn>(Settings().framesOn); there || wanted != FramesOn::Game)
		{
			const ComPtr<IDXGIAdapter1> other = there ? adapter : CardForFrames(factory.Get(), luid, GamesWindow(), wanted);
			if (!other)
				Say("info", wanted == FramesOn::Display ? "host: the display is connected to the game's graphics card, or Windows doesn't say to which: the frames are made there" :
					"host: there is no other graphics card, the game's makes the frames");
			else
			{
				ComPtr<ID3D12Device> second;
				if (SUCCEEDED(hr = createDevice(other.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&second))))
					hr = across.Start(gamesCard.Get(), second.Get());
				if (SUCCEEDED(hr))
				{
					DXGI_ADAPTER_DESC1 games{};
					adapter->GetDesc1(&games);
					Say("info", "host: the game is on %ls, the frames are made on another graphics card", games.Description);
					device = second;
					adapter = other;
				}
				else
					Say("warn", "host: the frames stay on the game's graphics card, its pictures can't go to the other one: 0x%08x", static_cast<unsigned>(hr));
			}
		}
		DXGI_ADAPTER_DESC1 ad{};
		adapter->GetDesc1(&ad);
		dxgi = factory;
		if (SUCCEEDED(device.As(&messages))) // only with the debug layer
			Say("info", "host: Direct3D 12's debug layer is on");

		D3D12_COMMAND_QUEUE_DESC q{};
		q.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
		q.Priority = D3D12_COMMAND_QUEUE_PRIORITY_HIGH;
		if (FAILED(hr = device->CreateCommandQueue(&q, IID_PPV_ARGS(&workQueue))))
			return Fail(Reason::NoDevice, hr, "the compute queue");
		q.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
		if (FAILED(hr = device->CreateCommandQueue(&q, IID_PPV_ARGS(&showQueue))))
			return Fail(Reason::NoDevice, hr, "the direct queue");
		workQueue->SetName(L"XeMFG standalone, frames");
		showQueue->SetName(L"XeMFG standalone, showing");
		if (FAILED(hr = device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&workFence))) ||
			FAILED(hr = device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&showFence))) ||
			FAILED(hr = device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&copyFence))))
			return Fail(Reason::NoDevice, hr, "the fences");
		wait.Make(device.Get(), showQueue.Get());
		workEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
		slotEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
		showEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
		copyEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
		frameEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
		if (!workEvent || !slotEvent || !showEvent || !copyEvent || !frameEvent)
			return Fail(Reason::NoDevice, HRESULT_FROM_WIN32(GetLastError()), "the events");

		for (auto& g : groups)
			for (auto& a : g.allocators)
				if (FAILED(hr = device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&a))))
					return Fail(Reason::NoDevice, hr, "the allocators");
		for (auto& a : showAllocators)
			if (FAILED(hr = device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&a))))
				return Fail(Reason::NoDevice, hr, "the allocators");
		if (FAILED(hr = device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, groups[0].allocators[0].Get(), nullptr, IID_PPV_ARGS(&workList))) ||
			FAILED(hr = device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, showAllocators[0].Get(), nullptr, IID_PPV_ARGS(&showList))))
			return Fail(Reason::NoDevice, hr, "the command lists");
		workList->Close();
		showList->Close();
		if (!MakePipelines())
			return false;
#define XEMFG_PROGRAM(name) { g_Xemfg##name, sizeof(g_Xemfg##name) }
		static const D3D12_SHADER_BYTECODE programs[] = { XEMFG_PROGRAM(MoverPrepareCS), XEMFG_PROGRAM(MoverJudgeCS), XEMFG_PROGRAM(MoverSeekCS), XEMFG_PROGRAM(MoverSpreadCS),
			XEMFG_PROGRAM(MoverSettleCS), XEMFG_PROGRAM(MoverTakeCS), XEMFG_PROGRAM(MoverFillCS), XEMFG_PROGRAM(MoverPickCS), XEMFG_PROGRAM(MoverTidyCS), XEMFG_PROGRAM(MoverApplyCS) };
#undef XEMFG_PROGRAM
		static_assert(std::size(programs) == scene_feed::movers::Stage::kCodes); // in the order of its kEntries
		movers.Offer(device.Get(), kGroups, programs); // they are made when a game first needs them
		MakeTimers();
		std::string why;
		if (!flow.Init(device.Get(), why))
		{
			Say("error", "host: optical flow: %s", flow.Error().c_str());
			return Fail(Reason::NoDevice, E_FAIL, "the optical flow");
		}
		if (!why.empty())
			Say("warn", "host: V Motion can't be made here, so Optical F5Low or Frayxel searches for the motion: %s", why.c_str());

		{
			char text[200]{}, name[160]{};
			LARGE_INTEGER v{};
			WideCharToMultiByte(CP_UTF8, 0, ad.Description, -1, name, static_cast<int>(sizeof(name)), nullptr, nullptr);
			std::snprintf(text, sizeof(text), "%s (0x%04X:0x%04X)", name, ad.VendorId, ad.DeviceId);
			cardName = text;
			if (SUCCEEDED(adapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &v)))
			{
				std::snprintf(text, sizeof(text), "%u.%u.%u.%u", HIWORD(v.HighPart), LOWORD(v.HighPart), HIWORD(v.LowPart), LOWORD(v.LowPart));
				driverName = text;
			}
		}
		radeon = ad.VendorId == 0x1002u && !WineCompat::IsWineOrProton(); // Wine's driver has no Anti-Lag of its own
		Say("info", "host: on %ls (0x%04x:0x%04x), %s process", ad.Description, ad.VendorId, ad.DeviceId, OwnProcess() ? "own" : "the game's");
		static_assert(AfterPresent::kLists == std::extent_v<decltype(showAllocators)>);
		if (const int asked = Settings().presentMark; (asked == 2 || (asked == 1 && ad.VendorId == 0x10DEu && !WineCompat::IsWineOrProton())) && afterPresent.Make(device.Get()))
			Say("info", "host: a time stamp goes behind each present");
		return true;
	}

	// What makes the frames, for pictures of this size, in place of what did. Frayxel takes over where XeFG can't run. flat: the depth is new, too
	bool StartGenerator(MadeBy wanted, bool flat) noexcept
	{
		if (!WaitWork(workDone))
			return Fail(Reason::DeviceLost, device->GetDeviceRemovedReason(), "waiting for the last frames");
		if (generator)
			generator->Destroy();
		if (wanted != madeByAsked)
			xefgBroke = false;
		madeByAsked = wanted;
		standsIn = false;
		const auto ini = [this](const wchar_t* name) { return GetPrivateProfileIntW(L"Standalone", name, 1, start.ini) != 0; };
		for (MadeBy next = xefgBroke ? MadeBy::Frayxel : wanted;; next = MadeBy::Frayxel)
		{
			if (!generator || next != madeBy)
				generator = next == MadeBy::Frayxel ? MakeFrayxelGenerator(device.Get(), ini(L"FrayxelRails"), ini(L"FrayxelParts"), ini(L"FrayxelSharp"), ini(L"FrayxelStill"), ini(L"FrayxelRank")) : blend ? MakeTestGenerator(device.Get()) : MakeXeFgGenerator();
			madeBy = next;
			std::string error = "no command list";
			bool made = Begin(groups[0], 0u);
			if (made)
			{
				if (flat)
					ClearDepth();
				flat = false;
				made = generator->Create(workList.Get(), width, height, error);
				workList->Close();
				groups[0].last = ExecuteWork();
			}
			if (made)
				break;
			Say(next == MadeBy::Frayxel ? "error" : "warn", "host: %s: %s", generator->Name(), error.c_str());
			if (next == MadeBy::Frayxel || !WaitWork(workDone))
				return Fail(Reason::NoGenerator, E_FAIL, generator->Name());
			generator->Destroy();
		}
		standsIn = madeBy != wanted;
		generatorName.store(generator->Name(), std::memory_order_relaxed); // they are literals
		Say(standsIn ? "warn" : "info", standsIn ? "host: XeFG can't make the frames here, %s does" : "host: %s makes the frames", generator->Name());
		failures = 0u;
		restart = true;
		return true;
	}

	bool RootSignature(ComPtr<ID3D12RootSignature>& out, uint32_t constants, uint32_t srvs, uint32_t uavs) noexcept
	{
		const HRESULT hr = MakeRootSignature(device.Get(), constants, srvs, uavs, out);
		return SUCCEEDED(hr) || Fail(Reason::NoDevice, hr, "a root signature");
	}

	bool MakePipelines() noexcept
	{
		if (!RootSignature(computeRoot, 4u, 2u, 1u) || !RootSignature(sceneRoot, 24u, 5u, 2u) || !RootSignature(drawRoot, 24u, 1u, 0u))
			return false;
		HRESULT hr = S_OK;
		const auto compute = [&](const void* code, size_t bytes, ComPtr<ID3D12PipelineState>& out, ID3D12RootSignature* root) {
			D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
			d.pRootSignature = root;
			d.CS = { code, bytes };
			return SUCCEEDED(hr = device->CreateComputePipelineState(&d, IID_PPV_ARGS(&out)));
		};
		if (!compute(g_XemfgTake, sizeof(g_XemfgTake), takePso, computeRoot.Get()) || !compute(g_XemfgSame, sizeof(g_XemfgSame), samePso, computeRoot.Get()) ||
			!compute(g_XemfgMotion, sizeof(g_XemfgMotion), motionPso, computeRoot.Get()) || !compute(g_XemfgSceneMotion, sizeof(g_XemfgSceneMotion), scenePso, sceneRoot.Get()))
			return Fail(Reason::NoDevice, hr, "a compute pipeline");

		if (FAILED(hr = MakeResource(device.Get(), BufferDesc(sizeof(uint32_t), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_NONE,
				kCommon, other)) ||
			FAILED(hr = MakeResource(device.Get(), BufferDesc(sizeof(uint32_t), D3D12_RESOURCE_FLAG_NONE), D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_FLAG_NONE,
				D3D12_RESOURCE_STATE_COPY_DEST, otherRead)))
			return Fail(Reason::NoDevice, hr, "a buffer");

		D3D12_DESCRIPTOR_HEAP_DESC h{};
		h.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
		h.NumDescriptors = kWorkDescriptors;
		h.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
		if (FAILED(hr = device->CreateDescriptorHeap(&h, IID_PPV_ARGS(&workHeap))))
			return Fail(Reason::NoDevice, hr, "a descriptor heap");
		h.NumDescriptors = kShowDescriptors;
		if (FAILED(hr = device->CreateDescriptorHeap(&h, IID_PPV_ARGS(&showHeap))))
			return Fail(Reason::NoDevice, hr, "a descriptor heap");
		h = {};
		h.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
		h.NumDescriptors = kBackBuffers + 1u;
		if (FAILED(hr = device->CreateDescriptorHeap(&h, IID_PPV_ARGS(&targetHeap))))
			return Fail(Reason::NoDevice, hr, "a descriptor heap");
		viewSize = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
		targetSize = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
		return true;
	}

	// How long the graphics card is busy with a group, for the automatic multiplier. It goes without if there is no such thing
	void MakeTimers() noexcept
	{
		D3D12_QUERY_HEAP_DESC q{};
		q.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
		q.Count = kGroups * kTimes;
		D3D12_HEAP_PROPERTIES heap{};
		heap.Type = D3D12_HEAP_TYPE_READBACK;
		D3D12_RESOURCE_DESC d{};
		d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
		d.Width = kGroups * kTimes * sizeof(uint64_t);
		d.Height = d.DepthOrArraySize = d.MipLevels = 1;
		d.SampleDesc.Count = 1;
		d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
		if (FAILED(workQueue->GetTimestampFrequency(&timesPerSecond)) || timesPerSecond == 0u || FAILED(device->CreateQueryHeap(&q, IID_PPV_ARGS(&timers))) ||
			FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&times))))
			timers.Reset();
	}

	void Stamp(const Group& g, uint32_t which) noexcept
	{
		if (timers)
			workList->EndQuery(timers.Get(), D3D12_QUERY_TYPE_TIMESTAMP, static_cast<UINT>(&g - groups.data()) * kTimes + which);
	}

	// Of a group that has been shown, so the graphics card is through with it. 0: not known
	double WorkMs(Group& g) noexcept
	{
		if (!timers || g.timed == 0u)
			return 0.0;
		const size_t at = static_cast<size_t>(&g - groups.data()) * kTimes;
		const D3D12_RANGE range{ at * sizeof(uint64_t), (at + kTimes) * sizeof(uint64_t) }, nothing{};
		void* data = nullptr;
		if (FAILED(times->Map(0, &range, &data)))
			return 0.0;
		uint64_t t[kTimes]{};
		std::memcpy(t, static_cast<const uint64_t*>(data) + at, (g.compared ? kTimes : 2u) * sizeof(t[0]));
		times->Unmap(0, &nothing);
		const uint64_t all = t[1] - t[0], idle = t[3] - t[2];
		return t[1] > t[0] && idle < all ? static_cast<double>(all - idle) * 1000.0 / static_cast<double>(timesPerSecond) : 0.0;
	}

	bool MakeDrawPipelines(DXGI_FORMAT format) noexcept
	{
		if (drawFormat == format)
			return true;
		HRESULT hr = S_OK;
		const auto draw = [&](const void* code, size_t bytes, ComPtr<ID3D12PipelineState>& out) {
			return SUCCEEDED(hr = MakeDrawPipeline(device.Get(), drawRoot.Get(), { g_XemfgShowVs, sizeof(g_XemfgShowVs) }, { code, bytes }, format, out));
		};
		if (!draw(g_XemfgShowPs, sizeof(g_XemfgShowPs), copyPso) || !draw(g_XemfgShowEasuPs, sizeof(g_XemfgShowEasuPs), easuPso) ||
			!draw(g_XemfgShowRcasPs, sizeof(g_XemfgShowRcasPs), rcasPso) || !draw(g_XemfgShowMakoPs, sizeof(g_XemfgShowMakoPs), makoPso))
			return Fail(Reason::NoDevice, hr, "a graphics pipeline");
		drawFormat = format;
		return true;
	}

	// ---- What goes with the size and format of the game's picture ------------------------------------------------------------------

	ComPtr<ID3D12Resource> Texture(uint32_t w, uint32_t h, DXGI_FORMAT f, D3D12_RESOURCE_FLAGS flags, D3D12_HEAP_FLAGS heapFlags,
		D3D12_RESOURCE_STATES state, HRESULT& hr) noexcept
	{
		ComPtr<ID3D12Resource> r;
		hr = MakeResource(device.Get(), TextureDesc(w, h, f, flags), D3D12_HEAP_TYPE_DEFAULT, heapFlags, state, r);
		return r;
	}

	// One that the front writes the game's picture to, on the game's card, and its handle. bytes: the size of its memory
	HRESULT Slot(ComPtr<ID3D12Resource>& slot, uint64_t& theirs, uint64_t* bytes = nullptr) noexcept
	{
		// Direct3D 11 only opens one that can be drawn to. Nobody draws to it, and it may take more memory (TargetMemory.h)
		const auto drawn = block.api == Api::D3D12 ? D3D12_RESOURCE_FLAG_NONE : D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
		const D3D12_RESOURCE_DESC d = TextureDesc(width, height, readFormat, D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS | drawn);
		HANDLE handle = nullptr;
		HRESULT hr = MakeResource(gamesCard.Get(), d, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_SHARED, kCommon, slot);
		if (SUCCEEDED(hr))
			hr = gamesCard->CreateSharedHandle(slot.Get(), nullptr, GENERIC_ALL, nullptr, &handle);
		if (FAILED(hr))
			return hr;
		if (bytes)
			*bytes = gamesCard->GetResourceAllocationInfo(0, 1, &d).SizeInBytes;
		theirs = Give(handle);
		return S_OK;
	}

	// Once, with the first picture of a format that a display takes: what such a texture takes on this card, and whether the host's own go into heaps
	void LookAtTargets() noexcept
	{
		ComPtr<IDXGIAdapter3> adapter;
		if (targetsSeen || !ForDisplays(workFormat) || !dxgi || FAILED(dxgi->EnumAdapterByLuid(device->GetAdapterLuid(), IID_PPV_ARGS(&adapter))))
			return;
		targetsSeen = true;
		const TargetMemory t = SeeTargets(device.Get(), adapter.Get(), width, height, workFormat);
		const auto mb = [](uint64_t bytes) { return static_cast<double>(bytes) / 1048576.0; };
		if (t.seen)
			Say("info", "host: a texture of %ux%u, format %u, should take %.1f MB. It takes %.1f to be read, %.1f to be drawn to, %.1f in a heap of its own, and shared %.1f and %.1f (0: not seen)",
				width, height, static_cast<uint32_t>(workFormat), mb(t.asked), mb(t.plain), mb(t.target), mb(t.heap), mb(t.shared), mb(t.sharedTarget));
		wchar_t text[8]{};
		const bool test = GetEnvironmentVariableW(L"XEMFG_STANDALONE_HEAP_TARGETS", text, 8u) == 1u && text[0] == L'1';
		warp.heapTarget = heapTargets = test || LessMemory(t.heap, t.target, t.asked);
		if (heapTargets)
			Say("info", "host: what it draws to goes into heaps of its own%s", test ? ", for a test" : "");
	}

	// A handle for the front. In the game's process it is the handle itself, which the front closes
	uint64_t Give(HANDLE own) noexcept
	{
		if (!own)
			return 0u;
		if (!start.game)
			return reinterpret_cast<uint64_t>(own);
		HANDLE theirs = nullptr;
		if (!DuplicateHandle(GetCurrentProcess(), own, start.game, &theirs, 0, FALSE, DUPLICATE_SAME_ACCESS))
			theirs = nullptr;
		CloseHandle(own);
		return reinterpret_cast<uint64_t>(theirs);
	}

	bool Rebuild(uint32_t wanted) noexcept
	{
		const Request& r = block.request;
		const uint32_t w = r.width, h = r.height;
		const auto format = static_cast<DXGI_FORMAT>(r.format);
		const DXGI_FORMAT work = WorkFormat(format);
		Say("info", "host: picture %ux%u, format %u, colour space %u, api %u", w, h, r.format, r.colorSpace, static_cast<uint32_t>(block.api));
		block.reply.ok = 0u;
		StopShowing();
		if (work == DXGI_FORMAT_UNKNOWN || w < 64u || h < 64u || w > 16384u || h > 16384u)
			return Fail(Reason::Format, E_INVALIDARG, "the picture's format");
		if (!EnsureDevice())
			return false;
		if (!WaitWork(workDone) || !Idle())
			return Fail(Reason::DeviceLost, device->GetDeviceRemovedReason(), "waiting for the last size");

		width = w;
		height = h;
		workFormat = work;
		readFormat = ReadFormat(format);
		colorSpace = static_cast<DXGI_COLOR_SPACE_TYPE>(r.colorSpace);
		bottomUp = (r.flags & kRequestBottomUp) != 0u;
		LookAtTargets();
		HRESULT hr = S_OK;
		Reply& reply = block.reply;
		for (uint32_t i = 0; i < kSlots; ++i)
		{
			if (FAILED(hr = Slot(slots[i], reply.slot[i], &reply.slotBytes[i])))
				return Fail(Reason::NoShared, hr, "a slot");
			landed[i] = 0u;
			withouts[i].Reset();
			block.slotWithout[i] = 0u;
			block.pictureWithout[i].store(0u, std::memory_order_relaxed);
			if ((r.flags & kRequestWithout) == 0u)
				continue;
			if (FAILED(hr = Slot(withouts[i], block.slotWithout[i])))
				return Fail(Reason::NoShared, hr, "a slot for the picture without the interface");
		}
		if (across.On() && (FAILED(hr = across.Take(TwoCards::kPicture, slots)) || FAILED(hr = across.Take(TwoCards::kWithout, withouts))))
			return Fail(Reason::NoShared, hr, "the way to the other graphics card");
		HANDLE ready = nullptr, taken = nullptr;
		readyFence.Reset();
		takenFence.Reset();
		if (FAILED(hr = gamesCard->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&readyFence))) ||
			FAILED(hr = gamesCard->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&takenFence))) ||
			FAILED(hr = gamesCard->CreateSharedHandle(readyFence.Get(), nullptr, GENERIC_ALL, nullptr, &ready)) ||
			FAILED(hr = gamesCard->CreateSharedHandle(takenFence.Get(), nullptr, GENERIC_ALL, nullptr, &taken)))
			return Fail(Reason::NoShared, hr, "a shared fence");
		reply.readyFence = Give(ready);
		reply.takenFence = Give(taken);

		motionWidth = (w + 1u) / 2u;
		motionHeight = (h + 1u) / 2u;
		for (auto& g : groups)
		{
			g.picture = Texture(w, h, work, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_HEAP_FLAG_NONE, kCommon, hr);
			for (auto& m : g.made)
				m.Reset(); // made when the multiplier asks for them
			if (FAILED(hr))
				return Fail(Reason::DeviceLost, hr, "the frames' textures");
			g.busy = false;
		}
		hudless.Reset();
		hudlessFailed = saidWithout = false;
		kept.Reset();
		keptAt = 0u;
		repeats.Reset();
		motion = Texture(motionWidth, motionHeight, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_HEAP_FLAG_NONE,
			D3D12_RESOURCE_STATE_COPY_DEST, hr);
		if (SUCCEEDED(hr))
			depth = Texture(motionWidth, motionHeight, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_HEAP_FLAG_NONE, kWrite, hr);
		if (FAILED(hr))
			return Fail(Reason::DeviceLost, hr, "motion and depth");

		if (!MakeDrawPipelines(work) || !EnsureSurface())
			return false;

		warp.Reset();
		if (!StartGenerator(Settings().madeBy, true))
			return false;
		flow.Reset();
		restart = true;
		pictures = 0u;
		last = block.picture.load(std::memory_order_acquire); // the ones before are of another size
		generation = wanted;
		reply.ok = 1u;
		reply.generation.store(wanted, std::memory_order_release);
		StartShowing();
		return true;
	}

	// Nothing says how far away things are, so everything is equally far
	void ClearDepth() noexcept
	{
		ID3D12DescriptorHeap* heaps[] = { workHeap.Get() };
		workList->SetDescriptorHeaps(1, heaps);
		if (!clearHeap)
		{
			D3D12_DESCRIPTOR_HEAP_DESC h{};
			h.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
			h.NumDescriptors = 1u;
			if (FAILED(device->CreateDescriptorHeap(&h, IID_PPV_ARGS(&clearHeap))))
				return;
		}
		const uint32_t at = NextWork(1u);
		device->CreateUnorderedAccessView(depth.Get(), nullptr, nullptr, WorkCpu(at));
		device->CreateUnorderedAccessView(depth.Get(), nullptr, nullptr, clearHeap->GetCPUDescriptorHandleForHeapStart());
		const float value[4] = { 0.5f, 0.5f, 0.5f, 0.5f };
		workList->ClearUnorderedAccessViewFloat(WorkGpu(at), clearHeap->GetCPUDescriptorHandleForHeapStart(), depth.Get(), value, 0, nullptr);
		const auto b = Transition(depth.Get(), kWrite, D3D12_RESOURCE_STATE_COPY_DEST);
		workList->ResourceBarrier(1, &b);
		depthFlat = true;
	}

	// ---- Making frames -------------------------------------------------------------------------------------------------------------

	uint32_t NextWork(uint32_t count) noexcept
	{
		if (workCursor + count > kWorkDescriptors)
			workCursor = 0u;
		const uint32_t at = workCursor;
		workCursor += count;
		return at;
	}
	D3D12_CPU_DESCRIPTOR_HANDLE WorkCpu(uint32_t i) const noexcept
	{
		D3D12_CPU_DESCRIPTOR_HANDLE h = workHeap->GetCPUDescriptorHandleForHeapStart();
		h.ptr += static_cast<SIZE_T>(i) * viewSize;
		return h;
	}
	D3D12_GPU_DESCRIPTOR_HANDLE WorkGpu(uint32_t i) const noexcept
	{
		D3D12_GPU_DESCRIPTOR_HANDLE h = workHeap->GetGPUDescriptorHandleForHeapStart();
		h.ptr += static_cast<UINT64>(i) * viewSize;
		return h;
	}

	void Pass(ID3D12PipelineState* pso, ID3D12Resource* in, DXGI_FORMAT inFormat, ID3D12Resource* out, const uint32_t (&constants)[4], uint32_t w, uint32_t h,
		ID3D12Resource* second = nullptr, const D3D12_UNORDERED_ACCESS_VIEW_DESC* view = nullptr) noexcept
	{
		ID3D12DescriptorHeap* heaps[] = { workHeap.Get() };
		workList->SetDescriptorHeaps(1, heaps);
		workList->SetComputeRootSignature(computeRoot.Get());
		workList->SetPipelineState(pso);
		workList->SetComputeRoot32BitConstants(0, 4, constants, 0);
		const uint32_t at = NextWork(3u);
		D3D12_SHADER_RESOURCE_VIEW_DESC s{};
		s.Format = inFormat;
		s.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
		s.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
		s.Texture2D.MipLevels = 1;
		device->CreateShaderResourceView(in, &s, WorkCpu(at));
		device->CreateShaderResourceView(second, &s, WorkCpu(at + 1u));
		device->CreateUnorderedAccessView(out, nullptr, view, WorkCpu(at + 2u));
		workList->SetComputeRootDescriptorTable(1, WorkGpu(at));
		workList->Dispatch((w + 7u) / 8u, (h + 7u) / 8u, 1);
	}

	// ---- The game's own depth and motion vectors (front/Scene.h) ------------------------------------------------------------------

	// Whenever the front has made others, even if this picture has none: it can't make the next ones before these are opened
	void OpenScene() noexcept
	{
		SceneTextures& shared = block.sceneTextures;
		const uint32_t made = shared.generation.load(std::memory_order_acquire);
		if (made == sceneGeneration)
			return;
		WaitWork(workDone); // it may still read the last ones
		sceneGeneration = made;
		HRESULT hr = S_OK;
		const auto open = [&](uint64_t handle, auto& out) {
			out.Reset();
			HANDLE theirs = reinterpret_cast<HANDLE>(static_cast<uintptr_t>(handle)), mine = nullptr;
			if (start.game && SUCCEEDED(hr) && !DuplicateHandle(start.game, theirs, GetCurrentProcess(), &mine, 0, FALSE, DUPLICATE_SAME_ACCESS))
				hr = HRESULT_FROM_WIN32(GetLastError());
			if (SUCCEEDED(hr))
				hr = gamesCard->OpenSharedHandle(start.game ? mine : theirs, IID_PPV_ARGS(&out));
			if (mine)
				CloseHandle(mine);
		};
		for (uint32_t i = 0; i < kSlots; ++i)
		{
			open(shared.depth[i], sceneDepth[i]);
			open(shared.motion[i], sceneMotion[i]);
			sceneHudless[i].Reset();
			if (shared.hudless[i] != 0u)
				open(shared.hudless[i], sceneHudless[i]);
		}
		open(shared.fence, sceneFence);
		if (across.On() && SUCCEEDED(hr) && SUCCEEDED(hr = across.Take(TwoCards::kDepth, sceneDepth)) && SUCCEEDED(hr = across.Take(TwoCards::kMotion, sceneMotion)))
			hr = across.Take(TwoCards::kHudless, sceneHudless);
		sceneWidth = shared.width;
		sceneHeight = shared.height;
		if (FAILED(hr))
			sceneFence.Reset();
		shared.opened.store(made, std::memory_order_release);
		Say(FAILED(hr) ? "warn" : "info", "host: the game's depth and motion vectors, %ux%u: 0x%08x", sceneWidth, sceneHeight, static_cast<unsigned>(hr));
		// Its values have to mean what the picture's do
		hudlessRead = static_cast<DXGI_FORMAT>(shared.hudlessFormat);
		if (sceneHudless[0] && SUCCEEDED(hr))
		{
			const D3D12_RESOURCE_DESC d = sceneHudless[0]->GetDesc();
			const bool fits = WorkFormat(hudlessRead) == workFormat && d.Width == width && d.Height == height;
			Say("info", "host: the picture without the interface, %llux%u in format %u: %s", static_cast<unsigned long long>(d.Width), d.Height, shared.hudlessFormat,
				fits ? "for the generator" : "not used, the game's picture is another one");
		}
	}
	// The picture without the game's interface, for the generator. Null: there is none
	ID3D12Resource* TakeHudless(const SceneFrame& scene, uint32_t slot) noexcept
	{
		// The front of an API without a scene feed has it in a slot of its own
		const bool beside = withoutThere;
		ID3D12Resource* const from = beside ? withouts[slot].Get() : (scene.flags & kSceneHudless) != 0u ? sceneHudless[slot].Get() : nullptr;
		const DXGI_FORMAT read = beside ? readFormat : hudlessRead;
		if (!from || hudlessFailed || WorkFormat(read) != workFormat)
			return nullptr;
		if (beside && !saidWithout)
			Say("info", "host: the picture without the interface, %ux%u in format %u: for the generator", width, height, static_cast<uint32_t>(read));
		saidWithout |= beside;
		const D3D12_RESOURCE_DESC d = from->GetDesc();
		if (d.Width != width || d.Height != height)
			return nullptr;
		if (!hudless)
		{
			HRESULT hr = S_OK;
			hudless = Texture(width, height, workFormat, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_HEAP_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, hr);
			if (!hudless)
			{
				hudlessFailed = true;
				Say("warn", "host: no texture for the picture without the interface: 0x%08x", static_cast<unsigned>(hr));
				return nullptr;
			}
		}
		D3D12_RESOURCE_BARRIER b[2] = { Transition(from, kCommon, kRead), Transition(hudless.Get(), D3D12_RESOURCE_STATE_COPY_DEST, kWrite) };
		workList->ResourceBarrier(2, b);
		const uint32_t take[4] = { width, height, (beside ? bottomUp : (scene.flags & kSceneHudlessBottomUp) != 0u) ? 1u : 0u, 0u };
		Pass(takePso.Get(), from, read, hudless.Get(), take, width, height);
		for (auto& t : b)
			std::swap(t.Transition.StateBefore, t.Transition.StateAfter);
		workList->ResourceBarrier(2, b);
		return hudless.Get();
	}

	// What there is for this picture. Its motion vectors go to the one handed over before it, which has to be the last one made here
	SceneFrame SceneOf(uint64_t number, uint32_t slot, bool first) noexcept
	{
		OpenScene();
		SceneFrame s = block.scene[slot];
		const bool given = s.flags != 0u;
		if (s.flags != 0u && (multiplier == 1u || s.generation != sceneGeneration || !sceneFence || !Wait(sceneFence.Get(), number, slotEvent, 100u)))
			s.flags = 0u;
		// For a test (standalone_test.cpp): a game that has no motion vectors, but a camera, which goes sideways by so many pixels with every picture
		static const int pan = [] {
			wchar_t text[16]{};
			return GetEnvironmentVariableW(L"XEMFG_STANDALONE_PAN", text, 16) != 0u ? _wtoi(text) : 0;
		}();
		if (pan != 0 && (s.flags & kSceneMotion) != 0u)
		{
			s.flags = (s.flags & ~kSceneMotion) | kSceneCamera;
			for (int i = 0; i < 16; ++i)
				s.clipToPrevClip[i] = i % 5 == 0 ? 1.0f : 0.0f;
			s.clipToPrevClip[12] = -2.0f * static_cast<float>(pan) / static_cast<float>(width);
		}
		const bool leftOut = !first && number != last + 1u;
		if (multiplier != 1u && !first)
		{
			const uint32_t f = leftOut ? s.flags & ~(kSceneMotion | kSceneCamera) : s.flags;
			sceneTally.Count((f & kSceneMotion) != 0u ? SceneTally::kVectors : (f & kSceneCamera) != 0u ? SceneTally::kCamera : (f & kSceneDepth) != 0u ? SceneTally::kDepth : SceneTally::kNothing,
				given && s.flags == 0u, leftOut && f != s.flags);
			if (const char* const line = sceneTally.Line(static_cast<double>(Now()) / static_cast<double>(TicksPerSecond())); *line)
				Say("info", "host: %s", line);
		}
		if (first || number != last + 1u)
			s.flags &= ~(kSceneMotion | kSceneCamera);
		const uint32_t kind = s.flags & (kSceneDepth | kSceneMotion);
		if (kind != sceneKind && !first)
		{
			sceneKind = kind;
			if (++sceneChanges <= 20u)
				Say("info", "host: motion is %s", (kind & kSceneMotion) ? "the game's" : kind ? "estimated from the picture and the game's depth" : "estimated from the picture");
		}
		return s;
	}

	enum : uint32_t { kFlow = 1u, kDepth = 2u, kVectors = 4u, kReversed = 8u, kCamera = 16u, kBefore = 32u, kHalves = 64u, kSearched = 128u, kCameraFar = 256u }; // of SceneMotion.hlsl

	// One run of SceneMotion.hlsl. from: the size of near and vectors. toPicture: from vectors to pixels of the picture. rest: how both that it writes
	// are found, and left
	void SceneShader(uint32_t flags, const SceneFrame& s, ID3D12Resource* nearness, ID3D12Resource* vectors, uint32_t fromWidth, uint32_t fromHeight, float toPictureX, float toPictureY,
		ID3D12Resource* motionOut, ID3D12Resource* depthOut, D3D12_RESOURCE_STATES rest) noexcept
	{
		struct Constants
		{
			uint32_t size[2], sceneSize[2];
			float toPicture[2];
			uint32_t flags, unused;
			float clipToPrevClip[16];
		} c{ { motionWidth, motionHeight }, { fromWidth, fromHeight }, { toPictureX, toPictureY }, flags, 0u, {} };
		static_assert(sizeof(Constants) == 96u);
		std::memcpy(c.clipToPrevClip, s.clipToPrevClip, sizeof(c.clipToPrevClip));

		ID3D12DescriptorHeap* heaps[] = { workHeap.Get() };
		workList->SetDescriptorHeaps(1, heaps);
		workList->SetComputeRootSignature(sceneRoot.Get());
		workList->SetPipelineState(scenePso.Get());
		workList->SetComputeRoot32BitConstants(0, sizeof(c) / 4u, &c, 0);
		const uint32_t at = NextWork(7u);
		struct
		{
			ID3D12Resource* resource;
			DXGI_FORMAT format;
		} const in[5] = { { (flags & kFlow) != 0u ? flow.Flow() : nullptr, DXGI_FORMAT_R16G16B16A16_FLOAT }, { nearness, DXGI_FORMAT_R32_FLOAT }, { vectors, DXGI_FORMAT_R16G16_FLOAT },
			{ flow.LumaOfLastFrame(), flow.LumaFormat() }, { flow.LumaOfFrameBefore(), flow.LumaFormat() } };
		for (uint32_t i = 0; i < 5u; ++i)
		{
			D3D12_SHADER_RESOURCE_VIEW_DESC v{};
			v.Format = in[i].format;
			v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
			v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
			v.Texture2D.MipLevels = 1;
			device->CreateShaderResourceView(in[i].resource, &v, WorkCpu(at + i));
		}
		device->CreateUnorderedAccessView(motionOut, nullptr, nullptr, WorkCpu(at + 5u));
		device->CreateUnorderedAccessView(depthOut, nullptr, nullptr, WorkCpu(at + 6u));
		workList->SetComputeRootDescriptorTable(1, WorkGpu(at));
		D3D12_RESOURCE_BARRIER b[2] = { Transition(motionOut, rest, kWrite), Transition(depthOut, rest, kWrite) };
		workList->ResourceBarrier(2, b);
		workList->Dispatch((motionWidth + 7u) / 8u, (motionHeight + 7u) / 8u, 1);
		b[0] = Transition(motionOut, kWrite, rest);
		b[1] = Transition(depthOut, kWrite, rest);
		workList->ResourceBarrier(2, b);
	}

	// flowed: the optical flow holds this picture's motion. first: there is no picture before it
	// alone: the scene is there without the interface, too, so the generator doesn't have to be told where that is
	// moversFind: the picture is for the search for what moves by itself (Movers.h). camera: it is searched for here, with this model of the camera.
	// Without, the picture is only kept for the next one's search
	void ScenePass(const SceneFrame& s, uint32_t slot, bool flowed, bool first, bool alone, bool moversFind, const float (*camera)[11], uint32_t group) noexcept
	{
		const bool here = (s.flags & kSceneDepth) != 0u;
		const auto flag = [&](uint32_t scene, uint32_t shader) { return here && (s.flags & scene) != 0u ? shader : 0u; };
		const uint32_t scene = flag(kSceneDepth, kDepth) | flag(kSceneReversed, kReversed), before = first || alone ? 0u : kBefore;
		ID3D12Resource* const z = here ? sceneDepth[slot].Get() : nullptr;
		if (moversFind)
		{
			// The camera's motion, and what the search writes over it
			SceneShader(scene | kHalves | (camera ? kCamera : 0u), s, z, nullptr, sceneWidth, sceneHeight, 0.0f, 0.0f, movers.Motion(), movers.Near(), Movers::kRest);
			movers.Record(workList.Get(), group, pictures + 1u, camera != nullptr, flow.LumaOfLastFrame(), flow.LumaFormat(), camera);
		}
		if (camera)
			SceneShader(kDepth | kReversed | kVectors | kSearched | ((s.flags & kSceneReversed) != 0u ? 0u : kCameraFar) | before, s, movers.Near(), movers.Motion(), motionWidth, motionHeight, 2.0f, 2.0f, motion.Get(), depth.Get(),
				D3D12_RESOURCE_STATE_COPY_DEST);
		else
			SceneShader((flowed ? kFlow : 0u) | scene | flag(kSceneMotion, kVectors) | flag(kSceneCamera, kCamera) | before, s, z, here ? sceneMotion[slot].Get() : nullptr, sceneWidth,
				sceneHeight, here ? s.motionScale[0] * static_cast<float>(width) / static_cast<float>(sceneWidth) : 0.0f,
				here ? s.motionScale[1] * static_cast<float>(height) / static_cast<float>(sceneHeight) : 0.0f, motion.Get(), depth.Get(), D3D12_RESOURCE_STATE_COPY_DEST);
		depthFlat = !here;
	}

	uint64_t ExecuteWork() noexcept
	{
		ID3D12CommandList* lists[] = { workList.Get() };
		workQueue->ExecuteCommandLists(1, lists);
		workQueue->Signal(workFence.Get(), ++workDone);
		return workDone;
	}

	static bool Wait(ID3D12Fence* fence, uint64_t value, HANDLE event, DWORD ms) noexcept
	{
		if (fence->GetCompletedValue() >= value)
			return true;
		ResetEvent(event);
		if (FAILED(fence->SetEventOnCompletion(value, event)))
			return false;
		WaitForSingleObject(event, ms);
		return fence->GetCompletedValue() >= value;
	}
	// Late isn't lost: a machine that is out of breath, or a game that builds its shaders, can hold it up for longer than two seconds. Windows takes a
	// graphics card that really hangs away by itself, and every fence is through then
	bool WaitWork(uint64_t value) noexcept
	{
		for (int times = 1; workFence && !Wait(workFence.Get(), value, workEvent, kGpuTimeoutMs); ++times)
		{
			if (times == 5 || Stopping() || FAILED(device->GetDeviceRemovedReason()))
				return false;
			Say("warn", "host: the graphics card has been busy with one picture for %u ms", kGpuTimeoutMs * static_cast<unsigned>(times));
		}
		return true;
	}

	// Whether the picture that was just taken is the one before it once more. The answer has to be there before anything is made of it, so this
	// closes the list, waits, and opens another. more: what else is in the slot is only read when the frames are made, so the front can't have
	// it back yet. False: off for this session
	bool Compare(Group& g, uint64_t number, bool more, bool& same) noexcept
	{
		const uint32_t c[4] = { width, height, ++mark, 0u };
		D3D12_UNORDERED_ACCESS_VIEW_DESC view{};
		view.Format = DXGI_FORMAT_R32_UINT;
		view.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
		view.Buffer.NumElements = 1u;
		auto b = Transition(other.Get(), kCommon, kWrite);
		workList->ResourceBarrier(1, &b);
		Pass(samePso.Get(), g.picture.Get(), workFormat, other.Get(), c, (width + 1u) / 2u, (height + 1u) / 2u, kept.Get(), &view);
		b = Transition(other.Get(), kWrite, D3D12_RESOURCE_STATE_COPY_SOURCE);
		workList->ResourceBarrier(1, &b);
		workList->CopyBufferRegion(otherRead.Get(), 0, other.Get(), 0, sizeof(uint32_t));
		b = Transition(other.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, kCommon);
		workList->ResourceBarrier(1, &b);
		Stamp(g, 2u);
		workList->Close();
		const uint64_t done = ExecuteWork();
		if (!more)
			Free(number);
		const D3D12_RANGE all{ 0, sizeof(uint32_t) }, nothing{};
		void* data = nullptr;
		uint32_t found = mark;
		if (!WaitWork(done) || FAILED(otherRead->Map(0, &all, &data)))
			return Fail(Reason::DeviceLost, device->GetDeviceRemovedReason(), "comparing two pictures");
		std::memcpy(&found, data, sizeof(found));
		otherRead->Unmap(0, &nothing);
		same = found != mark;
		if (!Begin(g, 0u))
			return Fail(Reason::DeviceLost, device->GetDeviceRemovedReason(), "a command list");
		Stamp(g, 3u);
		return true;
	}

	// The next picture is compared with this one
	void Remember(const Group& g) noexcept
	{
		HRESULT hr = S_OK;
		if (!kept)
			kept = Texture(width, height, workFormat, D3D12_RESOURCE_FLAG_NONE, D3D12_HEAP_FLAG_NONE, kRead, hr);
		if (FAILED(hr))
			return;
		D3D12_RESOURCE_BARRIER b[2] = { Transition(g.picture.Get(), kRead, D3D12_RESOURCE_STATE_COPY_SOURCE), Transition(kept.Get(), kRead, D3D12_RESOURCE_STATE_COPY_DEST) };
		workList->ResourceBarrier(2, b);
		workList->CopyResource(kept.Get(), g.picture.Get());
		for (auto& t : b)
			std::swap(t.Transition.StateBefore, t.Transition.StateAfter);
		workList->ResourceBarrier(2, b);
		keptAt = pictures + 1u;
	}

	// How much of the time between two pictures the front held the game back
	double HeldMs() const noexcept
	{
		return static_cast<double>(block.held.load(std::memory_order_relaxed)) * repeats.Times() * 1000.0 / static_cast<double>(TicksPerSecond());
	}

	// From one frame to the next for a steady rate, in ticks. flash: a moment at which the display takes one, when it is the display's rate
	double Step(const HostSettings& s, int64_t& flash) const noexcept
	{
		const double second = static_cast<double>(TicksPerSecond());
		const bool known = refreshHz >= 20.0 && refreshHz <= 1000.0;
		const double wanted = s.targetFps > 1u ? second / static_cast<double>(s.targetFps) : 0.0;
		double display = second / (known ? refreshHz : 60.0);
		if (wanted != 0.0 && (!s.limitToDisplay || !known || wanted >= display))
			return wanted;
		// The compositor has the display's own clock, which is only nearly a whole number of hertz
		static const auto timing = [] {
			const HMODULE dwm = LoadLibraryExW(L"dwmapi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
			return dwm ? reinterpret_cast<decltype(&DwmGetCompositionTimingInfo)>(GetProcAddress(dwm, "DwmGetCompositionTimingInfo")) : nullptr;
		}();
		DWM_TIMING_INFO t{};
		t.cbSize = sizeof(t);
		if (known && timing && SUCCEEDED(timing(nullptr, &t)) && t.qpcRefreshPeriod != 0u && std::fabs(static_cast<double>(t.qpcRefreshPeriod) / display - 1.0) < 0.02)
		{
			display = static_cast<double>(t.qpcRefreshPeriod);
			flash = static_cast<int64_t>(t.qpcVBlank);
		}
		return display;
	}

	// The front may write to this picture's slot again, once the queue is through with what it has. On the game's card it was free when the picture had left it
	void Free(uint64_t number) noexcept
	{
		if (across.On())
			across.Free(takenFence.Get(), number);
		else
			workQueue->Signal(takenFence.Get(), number);
	}

	// What the slot has for this picture to the card that makes the frames, as far as the computer's memory. kinds: for Land(). False: it didn't get there
	bool Carry(uint64_t number, uint32_t slot, const SceneFrame& scene, uint32_t& kinds) noexcept
	{
		kinds = 1u << TwoCards::kPicture | (withoutThere ? 1u << TwoCards::kWithout : 0u) | ((scene.flags & kSceneDepth) != 0u ? 1u << TwoCards::kDepth : 0u) |
			((scene.flags & kSceneMotion) != 0u ? 1u << TwoCards::kMotion : 0u) | ((scene.flags & kSceneHudless) != 0u && !withoutThere ? 1u << TwoCards::kHudless : 0u);
		// The memory is still the picture's that was in this slot before
		const HRESULT hr = WaitWork(landed[slot]) ? across.Carry(slot, kinds, takenFence.Get(), number) : DXGI_ERROR_DEVICE_HUNG;
		if (FAILED(hr))
		{
			Say("warn", "host: a picture didn't get to the other graphics card: 0x%08x", static_cast<unsigned>(hr));
			return false;
		}
		acrossMs.store(static_cast<float>(across.Ms()), std::memory_order_relaxed);
		if (++carried == 120u)
			Say("info", "host: a picture's way to the other graphics card: %.1f MB in %.2f ms, as far as the computer's memory", static_cast<double>(across.Bytes(kinds)) / 1048576.0, across.Ms());
		return true;
	}

	void Take(uint64_t number) noexcept
	{
		const uint32_t slot = static_cast<uint32_t>(number % kSlots);
		if (block.pictureGeneration[slot].load(std::memory_order_acquire) != generation)
			return;
		const int64_t at = block.pictureTime[slot].load(std::memory_order_acquire);
		// The game's queue is behind its copy when this passes. Not waited for on the GPU: a game that never gets there must not hold it
		const bool drawing = readyFence->GetCompletedValue() < number;
		if (!Wait(readyFence.Get(), number, slotEvent, 250u))
		{
			block.late.fetch_add(1u, std::memory_order_relaxed);
			restart = true;
			Free(number);
			return;
		}
		if (readyFence->GetCompletedValue() == UINT64_MAX || FAILED(device->GetDeviceRemovedReason()))
		{
			Fail(Reason::DeviceLost, device->GetDeviceRemovedReason(), "the game's picture");
			return;
		}

		GamePicture game{ number, block.pictureCalls[slot], block.pictureBegan[slot], block.pictureCalled[slot], 0, block.held.load(std::memory_order_relaxed) };
		if (const int64_t t = Now(); drawing || t - at < TicksPerSecond() / 1000) // else it was so before anybody looked
			game.drawn = t;
		block.throughAt[slot].store(game.drawn, std::memory_order_relaxed);
		block.through.store(number, std::memory_order_release);
		measure.Arrived(game);
		if (measure.On())
		{
			warp.Listen(start.ini, OwnProcess());
			measure.Look(LUID{ block.request.luidLow, block.request.luidHigh }, block.gamePid);
		}

		Group* group = nullptr;
		{
			// The other group may still be on its way to the display. That's what keeps the game from running ahead
			std::unique_lock guard(groupMutex);
			Group& next = groups[pictures % kGroups];
			if (!groupFree.wait_for(guard, std::chrono::milliseconds(500), [&] { return !next.busy || quitShowing; }) || quitShowing)
			{
				restart = true;
				Free(number);
				return;
			}
			group = &next;
		}
		Group& g = *group;
		// A generator that was only just made has used the first group's list, and a frame that couldn't be shown isn't waited for
		if (!WaitWork(g.last))
		{
			restart = true;
			Free(number);
			return;
		}
		const HostSettings now = Settings();
		const bool first = restart || pictures == 0u;
		const double sinceLast = lastAt != 0 && at > lastAt ? static_cast<double>(at - lastAt) * 1000.0 / static_cast<double>(TicksPerSecond()) : 0.0;
		const SceneFrame scene = SceneOf(number, slot, first);
		// Asked once, while the slot is certainly this picture's: when nothing else is in it, Compare() gives it back, and what the front says of it then
		// is about a picture of three later
		withoutThere = withouts[slot] && block.pictureWithout[slot].load(std::memory_order_relaxed) != 0u;

		uint32_t kinds = 0u;
		if (across.On() && !Carry(number, slot, scene, kinds))
		{
			if (FAILED(gamesCard->GetDeviceRemovedReason()))
				Fail(Reason::DeviceLost, gamesCard->GetDeviceRemovedReason(), "the game's picture on its way");
			restart = true;
			Free(number);
			return;
		}

		// The picture out of its slot, which is free again when this is done
		if (!Begin(g, 0u))
		{
			Fail(Reason::DeviceLost, device->GetDeviceRemovedReason(), "a command list");
			return;
		}
		Stamp(g, 0u);
		if (kinds != 0u)
		{
			across.Land(workList.Get(), slot, kinds);
			landed[slot] = workDone + 1u; // this list
		}
		D3D12_RESOURCE_BARRIER b[2] = { Transition(g.picture.Get(), kCommon, kWrite), Transition(slots[slot].Get(), kCommon, kRead) };
		workList->ResourceBarrier(2, b);
		const uint32_t take[4] = { width, height, bottomUp ? 1u : 0u, 0u };
		Pass(takePso.Get(), slots[slot].Get(), readFormat, g.picture.Get(), take, width, height);
		b[0] = Transition(g.picture.Get(), kWrite, kRead);
		b[1] = Transition(slots[slot].Get(), kRead, kCommon);
		workList->ResourceBarrier(2, b);

		bool still = false; // the same picture again, shown because it's time
		bool compared = false;
		if (now.skipRepeats && multiplier > 1u && !first)
		{
			bool same = false;
			compared = repeats.Looks() && keptAt == pictures;
			const bool more = scene.flags != 0u || withoutThere;
			if (compared && !Compare(g, number, more, same))
				return;
			// Frame Warp turns a view that stands still, too: only what the game shows more often than once all the time is left out with it
			const bool turned = (now.warp || latencyOn.load(std::memory_order_relaxed)) && skipped + 1u >= repeats.Times();
			// Something has to be shown now and then while nothing moves, or the front takes the surface away, and always while the menu is open
			const bool skip = same && !turned && sinceLast < kStillMs && !menuOpen && block.state.load(std::memory_order_acquire) == static_cast<uint32_t>(HostState::Showing);
			repeats.Next(same);
			still = same && !skip && !turned;
			if (skip)
			{
				++skipped;
				repeated.fetch_add(1u, std::memory_order_relaxed);
				b[0] = Transition(g.picture.Get(), kRead, kCommon);
				workList->ResourceBarrier(1, b);
				workList->Close();
				if (!WaitWork(ExecuteWork())) // the next picture uses the same list
					Fail(Reason::DeviceLost, device->GetDeviceRemovedReason(), "a picture that is the one before");
				Free(number);
				return;
			}
			if (repeats.Looks())
				Remember(g);
		}

		// Behind another window a game may be slow on purpose. That says nothing about how it is in front of it, so nothing is learned there and all
		// of it begins anew once the player is back
		if (const bool front = InFront(); front != wasInFront)
		{
			wasInFront = front;
			hitch.Reset();
			catchUp.Reset();
			crawl.Reset();
			overload.Reset();
			budget.Reset();
		}
		const bool late = !still && hitch.Is(sinceLast), slow = !still && crawl.Is(sinceLast, now.leastFps);
		const uint64_t newest = block.picture.load(std::memory_order_acquire); // at a steady rate there is always a newer one: what is shown is from between two
		const bool behind = now.catchUp && !still && !steady && multiplier > 1u && catchUp.Is(newest > number ? static_cast<uint32_t>((std::min)(newest - number, uint64_t{ 8u })) : 0u);
		if (behind && caughtUp++ == 0u)
			Say("info", "host: the game is ahead, so picture %llu is shown without frames. Others like it aren't in the log", static_cast<unsigned long long>(number));
		const bool alone = still || late || slow || behind;
		if (late)
			hitches.fetch_add(1u, std::memory_order_relaxed);
		const double usual = !still && skipped <= repeats.Times() ? sinceLast : 0.0; // not one in which the game stood still
		skipped = 0u;
		if (g.timed != 0u && multiplier > 1u && wasInFront) // of the last time these textures were used
		{
			const double work = WorkMs(g);
			makeMs.store(static_cast<float>(work), std::memory_order_relaxed);
			makeFrames.store(g.timed, std::memory_order_relaxed);
			budget.Next(usual, work, g.timed);
			if (!steady && g.timed + 1u == multiplier && (now.multiplier == 0u || now.targetFps != 0u))
				automatic.Next(usual, HeldMs(), work, refreshHz, now.limitToDisplay);
			if (overload.Next(usual, work))
			{
				Say("warn", "host: the graphics card is at the frames for %.0f %% of the time between two pictures. Fewer frames, lower settings or a limit to the game's "
					"rate make room", overload.Share() * 100.0);
				noticeAsked = now.notices;
			}
			tooMuch = overload.Is();
		}
		g.timed = 0u;
		g.compared = compared;

		// What is to be made: shares of the way from the last picture to this one. 0: even steps
		SteadyPacer::Plan plan{};
		float wanted[kMaxMultiplier - 1u]{};
		uint32_t count = multiplier - 1u;
		if (steady)
		{
			int64_t flash = 0;
			step = Step(now, flash);
			plan = steadyPacer.Next(at, firstReady.load(std::memory_order_relaxed), step, budget.Most(), flash, first || alone);
			count = 0u;
			for (uint32_t i = 0u; i < plan.count; ++i)
				if (plan.frames[i].share < 1.0)
					wanted[count++] = static_cast<float>(plan.frames[i].share);
		}
		if (alone || (count == 0u && multiplier > 1u))
			count = 1u; // the generator has to see every picture, also where nothing of it is shown
		for (uint32_t i = 0u; i < count; ++i)
		{
			HRESULT hr = S_OK;
			if (!g.made[i])
				g.made[i] = Texture(width, height, workFormat, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_HEAP_FLAG_NONE, kCommon, hr);
			if (FAILED(hr))
			{
				workList->Close();
				Fail(Reason::DeviceLost, hr, "the frames' textures");
				return;
			}
		}

		uint32_t made = 0u;
		if (multiplier == 1u)
		{
			warp.Forget(static_cast<uint32_t>(group - groups.data()), pictures + 1u);
			b[0] = Transition(g.picture.Get(), kRead, kCommon);
			workList->ResourceBarrier(1, b);
			workList->Close();
			g.first = ExecuteWork();
			Free(number);
		}
		else if (!Make(g, number, scene, slot, first, alone, wanted, count, made))
			return;

		// After a cut or a pause there is nothing between the pictures: the newer one stands alone
		const bool between = made == count && !first && !alone;
		g.steady = steady;
		g.frames = 0u;
		if (!steady)
			for (uint32_t i = 0u; between && i < made; ++i)
				g.list[g.frames++] = { g.made[i].Get(), static_cast<double>(i + 1u) / static_cast<double>(multiplier), 0, g.done[i] };
		else
			for (uint32_t i = 0u; between && i < plan.count; ++i)
				if (plan.frames[i].share < 1.0)
				{
					g.list[g.frames] = { g.made[g.frames].Get(), plan.frames[i].share, plan.frames[i].due, g.done[g.frames] };
					++g.frames;
				}
		if (!steady || (plan.count != 0u && (!between || plan.frames[plan.count - 1u].share >= 1.0)))
			g.list[g.frames++] = { g.picture.Get(), 1.0, steady ? plan.frames[plan.count - 1u].due : 0, workDone };
		g.last = workDone;
		g.at = at;
		g.before = first ? 0 : lastAt;
		g.game = game;
		g.moment = game.began != 0 ? game.began : at;
		g.momentBefore = first ? 0 : lastMoment;
		lastMoment = g.moment;
		g.number = number;
		restart = false;
		++pictures;
		{
			std::scoped_lock guard(groupMutex);
			g.busy = true;
			waiting.push_back(&g);
		}
		groupReady.notify_one();
		// Room for a graphics card that is full
		double wide = 0.0;
		if (now.easeOff && multiplier > 1u && wasInFront && !Outside())
			wide = easeOff.Next(usual, cardLoad.Next(LUID{ block.request.luidLow, block.request.luidHigh }, Now()));
		else
			easeOff.Reset();
		if (wide != easedMs)
		{
			Say("info", wide > 0.0 ? "host: the graphics card is full or was: the game is held to %.1f pictures a second" : "host: the game has all of its pictures again",
				1000.0 / (std::max)(wide, 0.001));
			easedMs = wide;
			eased.store(wide > 0.0 ? static_cast<float>(1000.0 / wide) : 0.0f, std::memory_order_relaxed);
			limitStale = true;
		}
		Measure(usual);
		lastAt = at;
	}

	// The frames from the picture before to this one, behind it in the open list. alone: the generator sees the picture, but nothing is shown
	// between the two. wanted: count shares, 0 for even steps. made: how many of them there are, 0 when nothing is known about the motion.
	// False: off for this session
	bool Make(Group& g, uint64_t number, const SceneFrame& scene, uint32_t slot, bool first, bool alone, const float* wanted, uint32_t count, uint32_t& made) noexcept
	{
		// What finds the motion by itself needs none here, unless something else does. But it can have the game's beside its own
		const bool both = Settings().twoMotions && (scene.flags & kSceneMotion) != 0u;
		const bool finds = generator->FindsMotion(), moves = !finds || both || Settings().warp || latencyOn.load(std::memory_order_relaxed) || Settings().mendEdges;
		// Frayxel's frames go by V Motion's vectors, too, in place of a search of its own
		const bool quick = flow.Use(Settings().vMotion) && flow.IsVMotion(), gives = finds && quick, looks = moves || gives;
		if (static_cast<int>(quick) != quickWas)
		{
			quickWas = quick;
			if (++quickTimes <= 5u)
				Say("info", "host: the motion is searched for by %s", quick ? "V Motion" : "Optical F5Low, and by Frayxel for its own frames");
		}
		if (first || !looks)
			flow.Reset();
		const bool sceneHere = moves && (scene.flags & kSceneDepth) != 0u, vectors = moves && (scene.flags & kSceneMotion) != 0u;
		gamesOwn.store((sceneHere ? 1u : 0u) | (vectors ? 2u : 0u), std::memory_order_relaxed);
		ID3D12Resource* const without = finds ? nullptr : TakeHudless(scene, slot);
		D3D12_RESOURCE_BARRIER s[2]{};
		if (sceneHere)
		{
			s[0] = Transition(sceneDepth[slot].Get(), kCommon, kRead);
			s[1] = Transition(sceneMotion[slot].Get(), kCommon, kRead);
			workList->ResourceBarrier(2, s);
		}
		// What moves by itself, where the game has the rest. The search needs the picture before as it left it: behind a pause the flow has the word once more
		const bool moversFind = sceneHere && !vectors && Settings().findMovers && movers.Ensure(motionWidth, motionHeight);
		float model[11];
		const bool searched = moversFind && !first && (scene.flags & kSceneCamera) != 0u && moversAt == pictures &&
			CameraModel(scene.clipToPrevClip, (scene.flags & kSceneReversed) != 0u, model);
		if (moversFind != moversOn)
		{
			moversOn = moversFind;
			if (moversFind && ++moversTimes <= 5u)
				Say("info", "host: what moves by itself is searched for in the pictures");
		}
		if (movers.Failed() && !moversFailed)
		{
			moversFailed = true;
			Say("warn", "host: the search for what moves by itself can't be made here, the optical flow does it");
		}
		// Both are better than it. The picture is kept for the one after a frame without. But the game's vectors can be checked by it (SceneMotion.hlsl), unless the
		// generator has a motion of its own for that
		const bool checks = both && !finds, keeps = (vectors && !checks) || searched;
		flow.KeepOnly(keeps && !gives);
		flow.Want(moves && !keeps, gives);
		if (both != bothOn)
		{
			bothOn = both;
			if (both && ++bothTimes <= 5u)
				Say("info", "host: the game's motion vectors are compared with what %s", finds ? "Frayxel finds" : "is found in the pictures");
		}
		const auto encoding = workFormat == DXGI_FORMAT_R16G16B16A16_FLOAT ? OpticalFlowDx12::Encoding::ScRgb :
			colorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020 ? OpticalFlowDx12::Encoding::Pq : OpticalFlowDx12::Encoding::Srgb;
		// What is found in the pictures is of the scene, as the vectors are, where the scene is known without the interface
		ID3D12Resource* const seen = checks && without ? without : g.picture.Get();
		D3D12_RESOURCE_BARRIER bare = Transition(seen, D3D12_RESOURCE_STATE_COPY_DEST, kRead);
		if (seen == without)
			workList->ResourceBarrier(1, &bare);
		const bool dispatched = looks && flow.Dispatch(workList.Get(), seen, workFormat, sceneHere ? sceneDepth[slot].Get() : nullptr,
			sceneHere ? DXGI_FORMAT_R32_FLOAT : DXGI_FORMAT_UNKNOWN, !sceneHere || (scene.flags & kSceneReversed) != 0u, encoding);
		if (seen == without)
		{
			std::swap(bare.Transition.StateBefore, bare.Transition.StateAfter);
			workList->ResourceBarrier(1, &bare);
		}
		const bool flowed = moves && !keeps && dispatched && flow.FlowValid(), known = flowed || (dispatched && (vectors || searched)), valid = finds || known;
		D3D12_RESOURCE_BARRIER b{};
		if (moves && (sceneHere || !depthFlat) && dispatched)
		{
			ScenePass(scene, slot, flowed, first, without != nullptr, moversFind, searched ? &model : nullptr, static_cast<uint32_t>(&g - groups.data()));
			moversAt = moversFind ? pictures + 1u : 0u;
		}
		else if (moves)
		{
			b = Transition(motion.Get(), D3D12_RESOURCE_STATE_COPY_DEST, kWrite);
			workList->ResourceBarrier(1, &b);
			const uint32_t move[4] = { motionWidth, motionHeight, flowed ? 1u : 0u, 0u };
			Pass(motionPso.Get(), flowed ? flow.Flow() : g.picture.Get(), flowed ? DXGI_FORMAT_R16G16B16A16_FLOAT : workFormat, motion.Get(), move, motionWidth, motionHeight);
			b = Transition(motion.Get(), kWrite, D3D12_RESOURCE_STATE_COPY_DEST);
			workList->ResourceBarrier(1, &b);
		}
		if (sceneHere)
		{
			for (auto& t : s)
				std::swap(t.Transition.StateBefore, t.Transition.StateAfter);
			workList->ResourceBarrier(2, s);
		}

		const auto index = static_cast<uint32_t>(&g - groups.data());
		warp.Forget(index, pictures + 1u);
		if ((Settings().warp || latencyOn.load(std::memory_order_relaxed)) && !warpFailed)
		{
			if (warp.Prepare(device.Get(), start.ini, OwnProcess(), width, height, motionWidth, motionHeight, workFormat))
			{
				warp.Copy(workList.Get(), g.picture.Get(), pictures + 1u);
				if (known && !first)
					warp.Keep(workList.Get(), index, motion.Get(), sceneHere ? scene.verticalFov : 0.0f, sceneHere ? depth.Get() : nullptr,
						xemfg_warp::NearerThan(sceneHere ? Settings().warpNear / 100.0 : 0.0, xemfg_warp::PlanesOf(scene.nearPlane, scene.farPlane), true));
			}
			else
			{
				warpFailed = true;
				Say("warn", "host: Frame Warp is off, what it needs couldn't be made: 0x%08x", static_cast<unsigned>(warp.Failed()));
			}
		}

		if (Settings().mendEdges && !edgesFailed && !(edgesOn = edges.Prepare(device.Get(), width, height, motionWidth, motionHeight, workFormat)))
		{
			edgesFailed = true;
			Say("warn", "host: the frames' edges stay as they are, what filling them in needs couldn't be made: 0x%08x", static_cast<unsigned>(edges.Failed()));
		}
		edgesOn &= Settings().mendEdges;
		if (!edgesOn || first)
			edges.Forget();

		GeneratorInputs in{};
		in.picture = g.picture.Get();
		in.motion = motion.Get();
		in.depth = depth.Get();
		in.hudless = without;
		in.width = width;
		in.height = height;
		in.motionWidth = motionWidth;
		in.motionHeight = motionHeight;
		in.restart = first;
		in.games = both && vectors && dispatched && !first;
		in.found = gives && dispatched && !first ? flow.Pairs() : nullptr;
		in.pq = encoding == OpticalFlowDx12::Encoding::Pq;
		if (sceneHere)
		{
			in.nearPlane = scene.nearPlane;
			in.farPlane = scene.farPlane;
			in.verticalFov = scene.verticalFov;
		}

		// Each frame has a list of its own, so the first can be shown while the others are made. Two that are made in one pass share one
		const uint32_t steps = steady ? count : multiplier - 1u, pairs = generator->MakesPairs() && !steady && count == steps ? Settings().frayxelPairs : 0u;
		uint32_t last = count; // the list that ends the picture
		while (last > 1u && PartnerOf(count + 1u - last, count, pairs) == last)
			--last;
		uint32_t passes = 0u;
		for (uint32_t i = 1u; i <= count; ++i)
			passes += PartnerOf(count + 1u - i, count, pairs) != i;
		if (passes != count && !std::exchange(saidPairs, true))
			Say("info", "host: %s makes %u frames in %u passes", generator->Name(), count, passes);
		for (uint32_t i = 1u; i <= last; ++i)
		{
			const uint32_t other = PartnerOf(i, count, pairs);
			if (i * 2u > count + 1u && PartnerOf(count + 1u - i, count, pairs) == i)
				continue; // it was made with an earlier one
			if (i > 1u && !Begin(g, i - 1u))
			{
				Fail(Reason::DeviceLost, device->GetDeviceRemovedReason(), "a command list");
				return false;
			}
			ID3D12Resource* frame = g.made[i - 1u].Get();
			D3D12_RESOURCE_BARRIER f[2] = { Transition(frame, kCommon, kWrite), other ? Transition(g.made[other - 1u].Get(), kCommon, kWrite) : D3D12_RESOURCE_BARRIER{} };
			workList->ResourceBarrier(other ? 2u : 1u, f);
			const bool ok = other ? generator->MakePair(workList.Get(), in, frame, g.made[other - 1u].Get(), i, steps) : generator->Make(workList.Get(), in, frame, i, steps, wanted[i - 1u]);
			for (const uint32_t m : { i, other })
				if (ok && known && !first && !alone && m != 0u)
					Mend(g, m, wanted[m - 1u] > 0.0f ? wanted[m - 1u] : static_cast<float>(m) / static_cast<float>(steps + 1u), !vectors);
			if (edgesOn && (i == last || !ok))
				edges.Keep(workList.Get(), g.picture.Get());
			for (auto& back : f)
				std::swap(back.Transition.StateBefore, back.Transition.StateAfter);
			workList->ResourceBarrier(other ? 2u : 1u, f);
			if (i == last || !ok)
			{
				b = Transition(g.picture.Get(), kRead, kCommon);
				workList->ResourceBarrier(1, &b);
				Stamp(g, 1u);
				if (timers)
				{
					const UINT at = static_cast<UINT>(&g - groups.data()) * kTimes;
					workList->ResolveQueryData(timers.Get(), D3D12_QUERY_TYPE_TIMESTAMP, at, g.compared ? kTimes : 2u, times.Get(), at * sizeof(uint64_t));
					g.timed = ok && !first && !alone ? count : 0u;
				}
			}
			workList->Close();
			const uint64_t done = ExecuteWork();
			g.done[i - 1u] = done;
			if (other)
				g.done[other - 1u] = done;
			if (i == 1u)
			{
				g.first = done;
				Free(number);
			}
			if (!ok)
			{
				if (++failures < 8u)
					break;
				if (madeBy == MadeBy::XeFg && !blend)
				{
					Say("warn", "host: XeFG failed on %u pictures in a row", failures);
					xefgBroke = true; // Follow() puts Frayxel in its place
					break;
				}
				Fail(Reason::Generation, E_FAIL, generator->Name());
				return false;
			}
			failures = 0u;
			made += other ? 2u : 1u;
		}
		if (!valid)
			made = 0u;
		return true;
	}

	// Edges.h, behind a frame that was made. Without the switch and where there is nothing between the two pictures the frame stays as it is
	void Mend(const Group& g, uint32_t i, float share, bool estimated) noexcept
	{
		static_assert(kGroups * (kMaxMultiplier - 1u) <= Edges::kSlots);
		if (edgesOn)
			edges.Mend(workList.Get(), static_cast<uint32_t>(&g - groups.data()) * (kMaxMultiplier - 1u) + i - 1u, g.picture.Get(), motion.Get(), g.made[i - 1u].Get(), share, estimated);
	}

	bool Begin(Group& g, uint32_t list) noexcept
	{
		return SUCCEEDED(g.allocators[list]->Reset()) && SUCCEEDED(workList->Reset(g.allocators[list].Get(), nullptr));
	}

	void Measure(double ms) noexcept
	{
		if (ms > 0.0 && ms < 250.0)
		{
			gameMs = gameMs == 0.0 ? ms : gameMs + (ms - gameMs) * 0.05;
			const double own = (std::max)(ms - HeldMs(), 1.0);
			ownMs = ownMs == 0.0 ? own : ownMs + (own - ownMs) * 0.05;
		}
		block.gameMs.store(static_cast<float>(gameMs), std::memory_order_relaxed);
		if ((pictures & 63u) == 1u || limitStale)
			refreshHz = RefreshRate(Window());
		else if (!steady && !passes && repeats.Times() == repeatTimes)
			return;
		const double toMs = 1000.0 / static_cast<double>(TicksPerSecond());
		int64_t flash = 0;
		const double wanted = steady || passes ? Step(Settings(), flash) : 0.0;
		if (wanted > 0.0)
		{
			const double own = (std::max)(ms - HeldMs(), 1.0);
			const bool was = ownPace.Alone();
			if (!ownPace.Next(ownMs, wanted * toMs, ms, own) && was)
				ownMs = (std::max)(ownMs, own); // the average would take seconds to get there, and say until then that the game is quick
		}
		limitStale = false;
		repeatTimes = repeats.Times();
		int64_t least = 0;
		if (Settings().limitToDisplay && multiplier > 1u)
			least = !steady ? MinimumInterval(refreshHz, multiplier, TicksPerSecond()) :
				step > 0.0 ? static_cast<int64_t>(SteadyInterval(step, ownMs * static_cast<double>(TicksPerSecond()) / 1000.0)) : 0;
		else if (Settings().limitToDisplay && passes)
			least = static_cast<int64_t>(wanted); // it may not be quicker than the rate, as before
		least = (std::max)(least, static_cast<int64_t>(easedMs * static_cast<double>(TicksPerSecond()) / 1000.0));
		block.minimumInterval.store(least / static_cast<int64_t>(repeatTimes), std::memory_order_release);
	}

	// ---- Showing them --------------------------------------------------------------------------------------------------------------

	bool EnsureSurface() noexcept
	{
		WantedSurface(surfaceWidth, surfaceHeight);
		HRESULT hr = S_OK;
		if (surface)
		{
			ReleaseBackBuffers();
			measure.Broke();
			quiet.reset();
			hr = surface->ResizeBuffers(kBackBuffers, surfaceWidth, surfaceHeight, workFormat, 0);
			if (FAILED(hr))
				return Fail(Reason::NoSurface, hr, "ResizeBuffers");
		}
		else
		{
			const HMODULE dcomp = LoadLibraryExW(L"dcomp.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
			const auto createHandle = dcomp ? reinterpret_cast<decltype(&DCompositionCreateSurfaceHandle)>(GetProcAddress(dcomp, "DCompositionCreateSurfaceHandle")) : nullptr;
			ComPtr<IDXGIFactoryMedia> media;
			if (!createHandle || FAILED(hr = dxgi.As(&media)))
				return Fail(Reason::NoSurface, hr, "DirectComposition");
			HANDLE handle = nullptr;
			if (FAILED(hr = createHandle(COMPOSITIONOBJECT_ALL_ACCESS, nullptr, &handle)))
				return Fail(Reason::NoSurface, hr, "DCompositionCreateSurfaceHandle");
			DXGI_SWAP_CHAIN_DESC1 d{};
			d.Width = surfaceWidth;
			d.Height = surfaceHeight;
			d.Format = workFormat;
			d.SampleDesc.Count = 1;
			d.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
			d.BufferCount = kBackBuffers;
			d.Scaling = DXGI_SCALING_STRETCH;
			d.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
			d.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
			ComPtr<IDXGISwapChain1> chain;
			hr = media->CreateSwapChainForCompositionSurfaceHandle(showQueue.Get(), handle, &d, nullptr, &chain);
			if (SUCCEEDED(hr))
				hr = chain.As(&surface);
			if (FAILED(hr))
			{
				CloseHandle(handle);
				return Fail(Reason::NoSurface, hr, "CreateSwapChainForCompositionSurfaceHandle");
			}
			block.reply.surface = Give(handle);
		}
		block.surfaceWidth.store(surfaceWidth, std::memory_order_release);
		block.surfaceHeight.store(surfaceHeight, std::memory_order_release);
		UINT support = 0u;
		if (SUCCEEDED(surface->CheckColorSpaceSupport(colorSpace, &support)) && (support & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT) != 0u)
			surface->SetColorSpace1(colorSpace);
		// In the game's process an overlay may look for the game's queue
		if (!OwnProcess() && !quiet && GetPrivateProfileIntW(L"Standalone", L"HideQueue", 0, start.ini) != 0)
		{
			quiet.emplace(showQueue.Get());
			Say("info", "host: the queue that shows the frames %s", quiet->Quiet() ? "says that it is one for compute, for the game's overlays" : "stays as it is: its methods aren't known");
		}
		return MakeTargets();
	}

	// The window's size when it is filled here, else the picture's, which the compositor stretches
	void WantedSurface(uint32_t& w, uint32_t& h) const noexcept
	{
		const uint32_t cw = block.clientWidth.load(std::memory_order_acquire), ch = block.clientHeight.load(std::memory_order_acquire);
		const bool larger = Settings().upscale && cw >= width && ch >= height && cw <= width * 4u && ch <= height * 4u;
		w = larger ? cw : width;
		h = larger ? ch : height;
	}

	void ReleaseBackBuffers() noexcept
	{
		for (auto& b : backBuffers)
			b.Reset();
		scaled.Reset();
	}

	bool MakeTargets() noexcept
	{
		HRESULT hr = S_OK;
		D3D12_CPU_DESCRIPTOR_HANDLE at = targetHeap->GetCPUDescriptorHandleForHeapStart();
		for (uint32_t i = 0; i < kBackBuffers; ++i, at.ptr += targetSize)
		{
			if (FAILED(hr = surface->GetBuffer(i, IID_PPV_ARGS(&backBuffers[i]))))
				return Fail(Reason::NoSurface, hr, "GetBuffer");
			device->CreateRenderTargetView(backBuffers[i].Get(), nullptr, at);
		}
		if (surfaceWidth != width || surfaceHeight != height)
		{
			hr = MakeTarget(device.Get(), TextureDesc(surfaceWidth, surfaceHeight, workFormat, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
				D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, heapTargets, scaled);
			if (FAILED(hr))
				return Fail(Reason::NoSurface, hr, "the scaled picture");
			device->CreateRenderTargetView(scaled.Get(), nullptr, at);
		}
		return true;
	}

	bool Idle() noexcept
	{
		return !showFence || showEvent == nullptr || Wait(showFence.Get(), showDone, showEvent, kGpuTimeoutMs);
	}

	void StartShowing() noexcept
	{
		quitShowing = false;
		waiting.clear();
		try
		{
			showing = std::thread([this] { Show(); });
		}
		catch (...)
		{
			Fail(Reason::NoSurface, E_FAIL, "the showing thread");
		}
	}

	void StopShowing() noexcept
	{
		{
			std::scoped_lock guard(groupMutex);
			quitShowing = true;
		}
		groupReady.notify_all();
		groupFree.notify_all();
		if (showing.joinable())
			showing.join();
		waiting.clear();
		for (auto& g : groups)
			g.busy = false;
	}

	void Show() noexcept
	{
		SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
		Clock clock;
		CopyRoom room(TicksPerSecond());
		Pacer pacer(TicksPerSecond());
		MomentPacer moments(TicksPerSecond());
		for (;;)
		{
			Group* g = nullptr;
			{
				std::unique_lock guard(groupMutex);
				groupReady.wait(guard, [&] { return quitShowing || !waiting.empty(); });
				if (quitShowing)
					return;
				g = waiting.front();
				waiting.erase(waiting.begin());
			}
			bool shownAny = false;
			const HostSettings now = Settings();
			const bool testing = testOn.load(std::memory_order_acquire);
			measure.Want(now.measure, now.measureFile || testing, latencyOn.load(std::memory_order_relaxed) || testing, start.ini, block.gamePid);
			if (!testing)
				testFileIsOver.store(true, std::memory_order_release);
			if (const int64_t click = measure.On() ? warp.Clicked() : 0; click != 0)
				measure.Click(click);
			const bool early = workFence->GetCompletedValue() < g->first; // this thread is here before the graphics card
			if (Wait(workFence.Get(), g->steady || g->frames == 0u ? g->first : g->list[0].done, frameEvent, kGpuTimeoutMs))
			{
				const int64_t ready = Now(), took = ready - g->at;
				if (early || took < firstReady.load(std::memory_order_relaxed))
					firstReady.store(took, std::memory_order_relaxed);
				warp.Next(static_cast<uint32_t>(g - groups.data()), g->before, g->at);
				if (g->frames == 0u && warp.Seen().known) // the next picture that something is shown of has this turn as well
				{
					unshown[0] += warp.Seen().right;
					unshown[1] += warp.Seen().down;
				}
				const bool byGame = now.paceByGame && !g->steady && g->frames > 1u && g->game.began != 0 && g->momentBefore != 0;
				if (g->frames == 1u || g->steady || byGame)
					pacer.Reset();
				if (!byGame)
					moments.Reset();
				const GroupPlan plan = g->steady ? GroupPlan{} : byGame ? moments.Plan(g->momentBefore, g->moment, ready, g->frames) : pacer.Plan(g->at, ready, g->frames, early || !now.catchUp);
				for (uint32_t i = 0; i < g->frames && !quitShowing; ++i)
				{
					const Frame& f = g->list[i];
					const int64_t due = g->steady ? f.due : plan.first + plan.step * static_cast<int64_t>(i);
					if (!Wait(workFence.Get(), f.done, frameEvent, kGpuTimeoutMs))
						break;
					// Frame Warp turns the frame by the mouse as it is at the last moment
					const bool ahead = now.copyAhead && !now.warp;
					clock.Until(ahead ? due - room.Get() : due);
					const int64_t began = Now();
					measure.Tell(g->number, f.share < 1.0);
					if (!Draw(f.what, f.share))
						break;
					if (ahead)
					{
						ResetEvent(copyEvent);
						if (SUCCEEDED(showQueue->Signal(copyFence.Get(), ++copies)) && copyFence->GetCompletedValue() < copies &&
							SUCCEEDED(copyFence->SetEventOnCompletion(copies, copyEvent)))
							clock.Until(due, copyEvent);
						room.Took(Now() - began, copyFence->GetCompletedValue() >= copies);
						clock.Until(due);
					}
					if (now.antiLagNotice && radeon)
						TellAntiLag(g->frames);
					if (!HandOver())
						break;
					const int64_t shown = Now();
					Record(*g, i, due, ready);
					const int64_t moment = f.share >= 1.0 || g->momentBefore == 0 ? g->moment :
						g->momentBefore + static_cast<int64_t>(static_cast<double>(g->moment - g->momentBefore) * f.share);
					measure.Frame({ g->number, f.share < 1.0, i + 1u == g->frames, moment, shown, 0u, 0 }, surface.Get(), now.vsync);
					if (testing)
						WatchTest(g->frames, shown);
					if (i == 0u && latencyOn.load(std::memory_order_relaxed))
						WatchLatency(g->game.called != 0 ? g->game.called : g->at, shown);
					shownAny = true;
				}
				block.gpuMs.store(static_cast<float>(static_cast<double>(ready - g->at) * 1000.0 / static_cast<double>(TicksPerSecond())), std::memory_order_relaxed);
			}
			else
				Say("warn", "host: picture %llu took the GPU over %u ms", static_cast<unsigned long long>(g->number), kGpuTimeoutMs);
			// Its textures are written again after this. Two seconds aren't always enough: the display may be asleep
			while (!Idle() && !quitShowing && SUCCEEDED(device->GetDeviceRemovedReason()))
				Say("warn", "host: the display is over %u ms behind", kGpuTimeoutMs);
			{
				std::scoped_lock guard(groupMutex);
				g->busy = false;
			}
			groupFree.notify_all();
			// Unless it was turned off meanwhile
			uint32_t starting = static_cast<uint32_t>(HostState::Starting);
			if (shownAny && !failed && block.state.compare_exchange_strong(starting, static_cast<uint32_t>(HostState::Showing), std::memory_order_acq_rel))
			{
				if (g->steady)
					Say("info", "host: showing at a steady rate");
				else
					Say("info", "host: showing, %u frames for a picture", g->frames);
			}
		}
	}

	// ---- From the mouse to the display (LatencyTest) --------------------------------------------------------------------------------
	void TestLatency() noexcept
	{
		if (latencyOn.exchange(true)) // again: that ends it
		{
			latencyQuit = true;
			return;
		}
		if (latencyThread.joinable())
			latencyThread.join();
		latencyQuit = false;
		try
		{
			latencyThread = std::thread([this] { MoveTheMouse(); });
		}
		catch (...)
		{
			latencyOn = false;
		}
	}

	// On a thread of its own: what the thread that shows the frames does goes by the game's pictures, and the moves mustn't
	void MoveTheMouse() noexcept
	{
		{
			std::scoped_lock guard(latencyMutex);
			std::snprintf(latencyText, sizeof(latencyText), "The latency is tested once the menu is closed");
		}
		while (menuOpen && !latencyQuit && !Stopping()) // it has the mouse
			Sleep(100);
		{
			std::scoped_lock guard(latencyMutex);
			latency.Start(Now());
			toDisplay = 0.0;
			displays = 0;
		}
		Say("info", "host: the latency is being tested");
		while (!latencyQuit && !Stopping() && !failed)
		{
			Sleep(1);
			std::scoped_lock guard(latencyMutex);
			if (const int counts = latency.Move(Now()); counts != 0)
			{
				INPUT i{};
				i.type = INPUT_MOUSE;
				i.mi.dwFlags = MOUSEEVENTF_MOVE;
				i.mi.dx = counts;
				const int64_t at = Now();
				if (SendInput(1, &i, sizeof(i)) == 1u)
					latency.Sent(at);
			}
			const int samples = latency.Get().samples;
			std::snprintf(latencyText, sizeof(latencyText), "Testing the latency, leave the mouse alone: %d of %d", samples, LatencyTest::kSamples);
			if (!latency.Running())
				break;
		}
		std::scoped_lock guard(latencyMutex);
		const auto r = latency.Get();
		if (latency.Now() == LatencyTest::State::Done)
		{
			const double on = displays > 0 ? toDisplay / displays : 0.0;
			std::snprintf(latencyText, sizeof(latencyText), "Latency %.0f ms from the mouse to the %s, %.0f to %.0f in %d moves. The game shows the picture after %.0f ms%s", r.mean + on,
				displays > 0 ? "display" : "call that shows it", r.least + on, r.most + on, r.samples, r.game, Settings().warp ? ". Without what Frame Warp takes off" : "");
			Say("info", "host: latency %.1f ms from the mouse to our call for the first frame with it, %.1f to %.1f, %d moves. %.1f ms to the game's call, %.1f ms from ours to the display",
				r.mean, r.least, r.most, r.samples, r.game, on);
		}
		else if (latency.Now() == LatencyTest::State::Failed)
		{
			std::snprintf(latencyText, sizeof(latencyText), "The latency can't be tested here: %s", r.samples == 0 ? "the view has to stand still and to follow the mouse" : "the view stopped following the mouse");
			Say("warn", "host: the latency couldn't be tested, %d moves were seen", r.samples);
		}
		else
			latencyText[0] = 0;
		latency.Stop();
		latencyUntil = Now() + TicksPerSecond() * 20;
		latencyOn = false;
	}

	// ---- "Record a test" (TestRunPolicy.h) -------------------------------------------------------------------------------------------
	void RecordTest() noexcept
	{
		if (testAlive.exchange(true)) // again: that ends it
		{
			testQuit = true;
			return;
		}
		if (testThread.joinable())
			testThread.join();
		testQuit = false;
		try
		{
			testThread = std::thread([this] {
				try
				{
					RunTest();
				}
				catch (...)
				{
					Say("warn", "host: the test ended for want of memory");
				}
				testAsks = 0u;
				testOn = testNews = testAlive = false;
			});
		}
		catch (...)
		{
			testAlive = false;
		}
	}

	void TellOfTest(const char* format, ...) noexcept
	{
		std::scoped_lock guard(latencyMutex);
		va_list args;
		va_start(args, format);
		std::vsnprintf(latencyText, sizeof(latencyText), format, args);
		va_end(args);
	}

	// On a thread of its own: it says what is wanted next, and writes the file
	void RunTest()
	{
		testNews = true;
		TellOfTest("The test begins once the menu is closed");
		while ((menuOpen || latencyOn) && !testQuit && !Stopping())
			Sleep(50);
		if (testQuit || Stopping())
			return;
		wchar_t text[16]{}; // for the tests: a part of the time
		const double part = GetEnvironmentVariableW(L"XEMFG_STANDALONE_TEST_TIME", text, 16u) != 0u ? _wtof(text) : 1.0;
		{
			std::scoped_lock guard(latencyMutex);
			test.Start(Now(), TicksPerSecond(), part);
			testCsv.clear();
		}
		SYSTEMTIME began{};
		GetLocalTime(&began);
		testFileIsOver = false;
		testAsks = test.Multiplier();
		testOn.store(true, std::memory_order_release);
		Say("info", "host: a test is being recorded");
		const char* why = nullptr;
		for (int away = 0; !why;)
		{
			Sleep(20);
			std::scoped_lock guard(latencyMutex);
			if (test.Over())
				break;
			testAsks = test.Multiplier();
			away = InFront() ? 0 : away + 1;
			why = Stopping() ? "the game ended" : testQuit || menuOpen ? "it was stopped" : failed ? "the host failed" : away > 150 ? "the game wasn't in front" :
				test.Stands(Now()) ? "the game showed nothing" : nullptr;
			// Nothing is drawn over the frames that are measured
			testNews = !test.Measuring();
			std::snprintf(latencyText, sizeof(latencyText), "Recording a test, %u of %u: %s, %.0f seconds left. Look around slowly. The menu ends it", static_cast<unsigned>(test.At() + 1u),
				static_cast<unsigned>(TestRun::kOrder.size()), test.Multiplier() == 1u ? "without generated frames" : test.Multiplier() == 2u ? "2x" : test.Multiplier() == 3u ? "3x" : "4x", test.Left(Now()));
		}
		testAsks = 0u;
		testOn = false;
		if (!why)
		{
			testNews = true;
			TellOfTest("The test is being written");
			for (int i = 0; i < 150 && !testFileIsOver && !Stopping(); ++i) // the thread that shows the frames closes it
				Sleep(20);
			char file[80]{};
			std::snprintf(file, sizeof(file), "XeMFG-Test-%04u%02u%02u-%02u%02u%02u.zip", began.wYear, began.wMonth, began.wDay, began.wHour, began.wMinute, began.wSecond);
			if (WriteTest(file, began))
			{
				TellOfTest("The test is in %s beside XeMFG-Standalone.ini. That is the file to send", file);
				Say("info", "host: the test is in %s", file);
			}
			else
			{
				TellOfTest("The test couldn't be written into the folder of XeMFG-Standalone.ini");
				Say("warn", "host: the test couldn't be written, error %lu", GetLastError());
			}
		}
		else
		{
			TellOfTest("The test is over before its end: %s", why);
			Say("info", "host: the test is over before its end: %s", why);
		}
		latencyUntil = Now() + TicksPerSecond() * 20;
		// With the frames off the game shows itself, and nobody would see that
		testNews = false;
		if (!on)
			testAsks = 1u;
		for (int i = 0; i < 400 && !on && !menuOpen && !testQuit && !Stopping(); ++i)
			Sleep(20);
	}

	// On the thread that shows the frames, after each of them
	void WatchTest(uint32_t frames, int64_t shown) noexcept
	{
		std::scoped_lock guard(latencyMutex);
		try
		{
			switch (test.Next(shown, frames))
			{
			case TestRun::Do::Restart:
				measure.Restart(TestRun::kNumbers);
				testCard = {};
				testBusy = {};
				testCsv = measure.File();
				testGame = measure.Game();
				testSame = { repeated.load(std::memory_order_relaxed), block.picture.load(std::memory_order_relaxed) };
				break;
			case TestRun::Do::Take:
			{
				TestRun::Step s;
				s.t = measure.Numbers();
				if (const uint64_t pictures = block.picture.load(std::memory_order_relaxed) - testSame.second; pictures != 0u)
					s.same = (std::min)(static_cast<double>(repeated.load(std::memory_order_relaxed) - testSame.first) / static_cast<double>(pictures), 1.0);
				s.makeMs = frames > 1u ? makeMs.load(std::memory_order_relaxed) : 0.0;
				s.busy = testBusy.Now();
				s.card = measure.Card();
				s.card.clockMHz = testCard.clock.Now();
				s.card.powerPercent = testCard.power.Now();
				s.card.celsius = testCard.heat.Now();
				s.card.inRamMB = testCard.inRamMB;
				Say("info", "host: test, %ux: %.1f frames shown and %.1f pictures of the game a second", test.Multiplier(), s.t.shownMs > 0.0 ? 1000.0 / s.t.shownMs : 0.0,
					s.t.gameMs > 0.0 ? 1000.0 / s.t.gameMs : 0.0);
				test.Took(shown, s);
				measure.Restart(Spread::kUsual);
				break;
			}
			default:
				testCard.Add(measure.Card());
				testBusy.Add(measure.Busy());
				break;
			}
		}
		catch (...)
		{
			testQuit = true;
		}
	}

	bool WriteTest(const char* name, const SYSTEMTIME& began)
	{
		const std::wstring ini = start.ini ? start.ini : L"";
		const std::wstring folder = ini.substr(0u, ini.find_last_of(L"\\/") == std::wstring::npos ? 0u : ini.find_last_of(L"\\/") + 1u);
		const auto utf8 = [](const std::wstring& w) {
			std::string s(w.size() * 3u, '\0');
			s.resize(static_cast<size_t>((std::max)(WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), s.data(), static_cast<int>(s.size()), nullptr, nullptr), 0)));
			return s;
		};
		// The end of a file that somebody may still be writing
		const auto read = [](const std::wstring& path, size_t most) {
			std::string s;
			const HANDLE f = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr);
			if (f == INVALID_HANDLE_VALUE)
				return s;
			LARGE_INTEGER size{};
			if (GetFileSizeEx(f, &size) && size.QuadPart > 0)
			{
				const LARGE_INTEGER from{ .QuadPart = (std::max)(size.QuadPart - static_cast<LONGLONG>(most), 0ll) };
				s.resize(static_cast<size_t>(size.QuadPart - from.QuadPart));
				DWORD got = 0;
				if (!SetFilePointerEx(f, from, nullptr, FILE_BEGIN) || !ReadFile(f, s.data(), static_cast<DWORD>(s.size()), &got, nullptr))
					got = 0;
				s.resize(got);
			}
			CloseHandle(f);
			return s;
		};
		std::vector<std::string> names;
		for (const wchar_t* const of : { L"USERNAME", L"COMPUTERNAME", L"USERPROFILE" })
		{
			wchar_t v[MAX_PATH]{};
			if (GetEnvironmentVariableW(of, v, MAX_PATH) - 1u < MAX_PATH - 1u)
			{
				const wchar_t* const slash = std::wcsrchr(v, L'\\');
				names.push_back(utf8(slash ? slash + 1 : v));
			}
		}

		TestHead head;
		char text[400]{};
		std::snprintf(text, sizeof(text), "%04u-%02u-%02u %02u:%02u", began.wYear, began.wMonth, began.wDay, began.wHour, began.wMinute);
		head.when = text;
		head.card = cardName;
		head.driver = driverName;
		const HostSettings s = Settings();
		std::vector<TestRun::Step> steps;
		std::string csv;
		{
			std::scoped_lock guard(latencyMutex);
			steps = test.Steps();
			csv = testCsv;
			head.game = testGame + (Outside() ? ", from outside" : sizeof(void*) == 8u ? "" : ", 32-bit");
		}
		std::snprintf(text, sizeof(text), "%u x %u, shown at %u x %u, %.0f Hz%s", width, height, surfaceWidth, surfaceHeight, RefreshRate(Window()),
			workFormat == DXGI_FORMAT_R16G16B16A16_FLOAT ? ", HDR (half floats)" : colorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020 ? ", HDR10" : "");
		head.display = text;
		head.frames = std::string(generatorName.load(std::memory_order_relaxed)) + (gamesOwn == 3u ? ", by the game's own depth and motion" : gamesOwn == 1u ? ", by the game's own depth" : ", by the motion found in the pictures");
		const uint32_t waits = block.gameWaits.load(std::memory_order_relaxed);
		std::snprintf(text, sizeof(text), "v-sync %d, limited to the display %d, low latency %d, one more picture %d (%s), Frame Warp %d, super resolution %u, upscale %d, copy ahead %d, by the game's pace %d, multiplier %u, steady rate %u", s.vsync,
			s.limitToDisplay, s.lowLatency, s.oneMore, waits == kWaitsOneMore ? "in use" : waits == kWaitsItsOwn ? "not in use" : "the game doesn't wait", s.warp, s.superResolution, s.upscale, s.copyAhead, s.paceByGame, s.multiplier, s.targetFps);
		head.settings = text;

		Zip zip;
		zip.Add("test.txt", WithoutNames(TestReport(head, steps), names));
		if (const std::string frames = csv.empty() ? std::string() : read(folder + std::wstring(csv.begin(), csv.end()), 64u << 20u); !frames.empty())
			zip.Add("frames.csv", WithoutNames(frames, names));
		if (const std::string settings = read(ini, 1u << 20u); !settings.empty())
			zip.Add("XeMFG-Standalone.ini", WithoutNames(settings, names));
		// The logs: the front's with the host's lines in it, and the mod's own newest. Those of the time before go with them
		std::vector<std::wstring> logs;
		for (const wchar_t* const pattern : { L"XeMFG-Standalone.log", L"XeMFG-Standalone.previous.log", L"XeMFG-Outside.log", L"XeMFG-Outside.previous.log",
				 L"dlssg_to_xefg*.log", L"dlssg_to_xefg*.previous.log" })
		{
			WIN32_FIND_DATAW found{}, newest{};
			const HANDLE find = FindFirstFileW((folder + pattern).c_str(), &found);
			if (find == INVALID_HANDLE_VALUE)
				continue;
			do
				if (CompareFileTime(&found.ftLastWriteTime, &newest.ftLastWriteTime) > 0)
					newest = found;
			while (FindNextFileW(find, &found));
			FindClose(find);
			if (std::find(logs.begin(), logs.end(), newest.cFileName) != logs.end())
				continue;
			logs.push_back(newest.cFileName);
			if (const std::string log = read(folder + newest.cFileName, 4u << 20u); !log.empty())
				zip.Add(utf8(newest.cFileName), WithoutNames(log, names));
		}
		const std::string all = zip.Finish();
		const std::string plain = name;
		std::FILE* const f = _wfsopen((folder + std::wstring(plain.begin(), plain.end())).c_str(), L"wb", _SH_DENYWR);
		if (!f)
			return false;
		const bool written = std::fwrite(all.data(), 1u, all.size(), f) == all.size();
		const bool closed = std::fclose(f) == 0;
		if (written && closed && !csv.empty() && !s.measureFile) // it's in there
			DeleteFileW((folder + std::wstring(csv.begin(), csv.end())).c_str());
		return written && closed;
	}

	void WatchLatency(int64_t called, int64_t shown) noexcept
	{
		const xemfg_warp::Turn& turn = warp.Seen();
		const double right = turn.right + unshown[0], down = turn.down + unshown[1];
		unshown[0] = unshown[1] = 0.0;
		const double wait = measure.ToDisplayMs();
		std::scoped_lock guard(latencyMutex);
		if (wait > 0.0)
		{
			toDisplay += wait;
			++displays;
		}
		try
		{
			latency.Frame(std::hypot(right, down), turn.known, called, shown);
		}
		catch (...)
		{
		}
	}

	void Record(const Group& g, uint32_t index, int64_t due, int64_t ready) noexcept
	{
		const int64_t now = Now();
		block.beat.fetch_add(1u, std::memory_order_acq_rel);
		block.shown.fetch_add(1u, std::memory_order_relaxed);
		if (g.list[index].share < 1.0)
			block.generated.fetch_add(1u, std::memory_order_relaxed);
		const double toMs = 1000.0 / static_cast<double>(TicksPerSecond());
		if (lastShown != 0)
		{
			const double ms = static_cast<double>(now - lastShown) * toMs;
			if (ms < 250.0)
			{
				shownMs = shownMs == 0.0 ? ms : shownMs + (ms - shownMs) * 0.02;
				const double off = std::fabs(ms - shownMs) / (shownMs > 0.0 ? shownMs : 1.0) * 100.0;
				uneven += (off - uneven) * 0.02;
			}
		}
		lastShown = now;
		block.shownMs.store(static_cast<float>(shownMs), std::memory_order_relaxed);
		block.unevenPercent.store(static_cast<float>(uneven), std::memory_order_relaxed);

		// XEMFG_STANDALONE_RECORD: every frame with its times, for the tests and for a report about stutter
		if (!recordChecked)
		{
			recordChecked = true;
			wchar_t path[MAX_PATH]{};
			const DWORD n = GetEnvironmentVariableW(L"XEMFG_STANDALONE_RECORD", path, MAX_PATH);
			if (n > 0u && n < MAX_PATH && (record = _wfsopen(path, L"w", _SH_DENYWR)) != nullptr) // it's read while it is written
				std::fprintf(record, "picture,frame,frames,game_ms,ready_ms,due_ms,shown_ms,turned_right,turned_down,view_right,view_down,share\n");
		}
		if (record)
		{
			double right = warp.Last().right, down = warp.Last().down;
			if (warp.FollowsLast() && Wait(showFence.Get(), showDone, showEvent, kGpuTimeoutMs)) // only for this file: what the graphics card took is known behind the list
			{
				const xemfg_warp::LateTurn::Cell& took = warp.Late().Took(static_cast<uint32_t>((showDone - 1u) % std::size(showAllocators)));
				right = took.right;
				down = took.down;
			}
			std::fprintf(record, "%llu,%u,%u,%.4f,%.4f,%.4f,%.4f,%.6f,%.6f,%.6f,%.6f,%.4f\n", static_cast<unsigned long long>(g.number), index + 1u, g.frames,
				static_cast<double>(g.at) * toMs, static_cast<double>(ready) * toMs, static_cast<double>(due) * toMs, static_cast<double>(now) * toMs, right, down,
				warp.Seen().right, warp.Seen().down, g.list[index].share);
			std::fflush(record);
		}
	}

	// share: of the way from the picture before to the newer one, where the frame is
	bool Draw(ID3D12Resource* frame, double share) noexcept
	{
		const HostSettings now = Settings();
		// The window may have another size by now
		uint32_t w = 0u, h = 0u;
		WantedSurface(w, h);
		if (w != surfaceWidth || h != surfaceHeight)
		{
			if (!Idle() || !EnsureSurface())
				return false;
		}
		const uint32_t turn = static_cast<uint32_t>(showDone % std::size(showAllocators));
		if (showDone >= std::size(showAllocators) && !Wait(showFence.Get(), showDone - std::size(showAllocators) + 1u, showEvent, kGpuTimeoutMs))
			return SUCCEEDED(device->GetDeviceRemovedReason()) ? false : Fail(Reason::DeviceLost, device->GetDeviceRemovedReason(), "showing");
		if (FAILED(showAllocators[turn]->Reset()) || FAILED(showList->Reset(showAllocators[turn].Get(), nullptr)))
			return Fail(Reason::DeviceLost, device->GetDeviceRemovedReason(), "showing");

		const UINT index = surface->GetCurrentBackBufferIndex();
		ID3D12Resource* back = backBuffers[index].Get();
		static_assert(std::extent_v<decltype(showAllocators)> == Warp::kSlots && kGroups == Warp::kGroups);
		static_assert(std::extent_v<decltype(showAllocators)> <= xemfg_warp::QueueWait::kSlots);
		wait.Read(showQueue.Get(), showFence->GetCompletedValue());
		wait.Begin(showList.Get(), turn);
		ID3D12Resource* const straight = frame;
		frame = warp.Draw(showList.Get(), turn, frame, share, GamesWindow(), now.warp && on && !menuOpen, now.warpStrength, now.warpMost, now.warpLate);
		const bool turned = frame != straight;
		if (!waitTold && turned && ++turnedFrames >= 600u && wait.Usual() >= 0.0)
		{
			waitTold = true;
			Say("info", "host: the graphics card turns a frame %.2f ms after it's told to, %.2f ms one time in ten", wait.Usual(), wait.Most());
		}
		xemfg_warp::LateTurn& late = warp.Late();
		late.Read(showFence->GetCompletedValue());
		if (!lateTold && late.Usual() >= 0.0)
		{
			lateTold = true;
			Say("info", "host: the graphics card takes the turn by itself, %.2f ms newer than when it's told to turn a frame, %.2f ms one time in ten", late.Usual(), late.Most());
		}
		if (const char* news = warp.News())
			Say("info", "host: %s", news);
		if (!scaled)
		{
			D3D12_RESOURCE_BARRIER b[2] = { Transition(back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST),
				Transition(frame, kCommon, D3D12_RESOURCE_STATE_COPY_SOURCE) };
			showList->ResourceBarrier(2, b);
			showList->CopyResource(back, frame);
			b[0] = Transition(back, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT);
			b[1] = Transition(frame, D3D12_RESOURCE_STATE_COPY_SOURCE, kCommon);
			showList->ResourceBarrier(2, b);
		}
		else if (now.scaler == Scaler::Mako || workFormat == DXGI_FORMAT_R16G16B16A16_FLOAT) // FSR 1 is made for values from 0 to 1
		{
			D3D12_RESOURCE_BARRIER b[2] = { Transition(frame, kCommon, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
				Transition(back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET) };
			showList->ResourceBarrier(2, b);
			DrawPass(makoPso.Get(), frame, index, turn * 2u, now.sharpness);
			std::swap(b[0].Transition.StateBefore, b[0].Transition.StateAfter);
			std::swap(b[1].Transition.StateBefore, b[1].Transition.StateAfter);
			showList->ResourceBarrier(2, b);
		}
		else
		{
			D3D12_RESOURCE_BARRIER b[2] = { Transition(frame, kCommon, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
				Transition(scaled.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET) };
			showList->ResourceBarrier(2, b);
			if (heapTargets)
				showList->DiscardResource(scaled.Get(), nullptr); // all of it is drawn anew
			DrawPass(easuPso.Get(), frame, kBackBuffers, turn * 2u, 0);
			b[0] = Transition(scaled.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
			b[1] = Transition(back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET);
			showList->ResourceBarrier(2, b);
			DrawPass(now.sharpness > 0 ? rcasPso.Get() : copyPso.Get(), scaled.Get(), index, turn * 2u + 1u, now.sharpness);
			b[0] = Transition(back, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT);
			b[1] = Transition(frame, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, kCommon);
			showList->ResourceBarrier(2, b);
		}
		if (noticeAsked.exchange(false) && noticeUntil == 0) // once a session
			noticeUntil = Now() + TicksPerSecond() * 10;
		const char* const table = measure.Text(makeMs.load(std::memory_order_relaxed), makeFrames.load(std::memory_order_relaxed), now.warp ? TurnsAge(wait.Usual(), late.Usual(), now.warpLate) : -1.0, TurnsAge(wait.Most(), late.Most(), now.warpLate));
		if (menuOpen || Now() < noticeUntil || table || LatencyNews())
			DrawMenu(back, index, table);
		showList->Close();
		ID3D12CommandList* lists[] = { showList.Get() };
		if (turned)
			wait.Sent(turn, showDone + 1u);
		showQueue->ExecuteCommandLists(1, lists);
		if (turned)
			warp.Follow(showFence.Get(), showDone + 1u);
		return true;
	}

	// How old Frame Warp's turn is when the graphics card uses it. waits: since it was told to turn the frame. newer: by how much what it took is
	static double TurnsAge(double waits, double newer, bool late) noexcept { return late && waits >= 0.0 && newer >= 0.0 ? (std::max)(waits - newer, 0.0) : waits; }

	void TellAntiLag(uint32_t frames) noexcept
	{
		const bool refused = antiLag.Refused();
		if (antiLag.Tell(device.Get(), frames))
			Say("info", "host: the driver's Anti-Lag is told of the generated frames");
		else if (!refused && antiLag.Refused())
			Say("info", "host: the driver has no Anti-Lag to tell of the generated frames");
	}

	bool HandOver() noexcept
	{
		const HRESULT hr = surface->Present(Settings().vsync ? 1u : 0u, 0u);
		afterPresent.Send(showQueue.Get(), showDone);
		showQueue->Signal(showFence.Get(), ++showDone);
		if (FAILED(hr))
			return Fail(Reason::DeviceLost, hr, "Present");
		return true;
	}

	bool LatencyNews() const noexcept { return latencyOn || testNews || Now() < latencyUntil; } // or the test's

	void DrawMenu(ID3D12Resource* back, uint32_t index, const char* table) noexcept
	{
		D3D12_CPU_DESCRIPTOR_HANDLE rtv = targetHeap->GetCPUDescriptorHandleForHeapStart();
		rtv.ptr += static_cast<SIZE_T>(index) * targetSize;
		auto b = Transition(back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET);
		showList->ResourceBarrier(1, &b);
		const MenuColors colors = workFormat == DXGI_FORMAT_R16G16B16A16_FLOAT ? MenuColors::ScRgb :
			colorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020 ? MenuColors::Pq : MenuColors::Srgb;
		HostSettings s = Settings();
		bool generated = on;
		const bool before = generated;
		MenuNews news{};
		news.open = menuOpen;
		news.pad = &pad;
		news.warp = warp.State();
		news.tooMuch = tooMuch;
		news.easedTo = eased.load(std::memory_order_relaxed);
		news.evenSteps = evenSteps;
		news.byItself = passes;
		news.standsIn = standsIn;
		news.repeated = repeated.load(std::memory_order_relaxed);
		news.notice = Now() < noticeUntil ? "XeMFG: the graphics card can't make the frames in time. Fewer frames, lower settings or a limit to the game's frame rate help" : nullptr;
		news.table = table;
		news.file = measure.File();
		if (LatencyNews())
		{
			std::scoped_lock guard(latencyMutex);
			std::memcpy(latencySays, latencyText, sizeof(latencySays));
			news.latency = latencySays[0] ? latencySays : nullptr;
		}
		news.testing = latencyOn;
		news.recording = testAlive;
		news.radeon = radeon;
		news.twoCards = across.On();
		news.acrossMs = acrossMs.load(std::memory_order_relaxed);
		menu.Draw(device.Get(), showQueue.Get(), showList.Get(), rtv, workFormat, surfaceWidth, surfaceHeight, colors, block, s, generated, news);
		if (generated != before)
			on = generated;
		if (menu.WantsLatency())
			TestLatency();
		if (menu.WantsTest())
			RecordTest();
		{
			std::scoped_lock guard(settingsMutex);
			settings = Clamped(s);
		}
		b = Transition(back, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT);
		showList->ResourceBarrier(1, &b);
	}

	void DrawPass(ID3D12PipelineState* pso, ID3D12Resource* in, uint32_t target, uint32_t view, int sharpness) noexcept
	{
		struct Constants
		{
			float easu[16];
			float rcas[4];
			float toShare[2];
			float mako;
			uint32_t halfFloats;
		} c{};
		static_assert(sizeof(Constants) == 96u);
		const float iw = static_cast<float>(width), ih = static_cast<float>(height), ow = static_cast<float>(surfaceWidth), oh = static_cast<float>(surfaceHeight);
		// FsrEasuCon and FsrRcasCon of third_party/fsr1/ffx_fsr1.h
		const float easu[16] = { iw / ow, ih / oh, 0.5f * iw / ow - 0.5f, 0.5f * ih / oh - 0.5f, 1.0f / iw, 1.0f / ih, 1.0f / iw, -1.0f / ih,
			-1.0f / iw, 2.0f / ih, 1.0f / iw, 2.0f / ih, 0.0f, 4.0f / ih, 0.0f, 0.0f };
		std::memcpy(c.easu, easu, sizeof(easu));
		c.rcas[0] = std::exp2f(-2.0f * (1.0f - static_cast<float>(sharpness) / 100.0f));
		c.toShare[0] = 1.0f / ow;
		c.toShare[1] = 1.0f / oh;
		c.mako = static_cast<float>(sharpness) / 100.0f;
		c.halfFloats = workFormat == DXGI_FORMAT_R16G16B16A16_FLOAT ? 1u : 0u;

		D3D12_CPU_DESCRIPTOR_HANDLE rtv = targetHeap->GetCPUDescriptorHandleForHeapStart();
		rtv.ptr += static_cast<SIZE_T>(target) * targetSize;
		const D3D12_VIEWPORT viewport{ 0.0f, 0.0f, ow, oh, 0.0f, 1.0f };
		const D3D12_RECT rect{ 0, 0, static_cast<LONG>(surfaceWidth), static_cast<LONG>(surfaceHeight) };
		D3D12_SHADER_RESOURCE_VIEW_DESC s{};
		s.Format = workFormat;
		s.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
		s.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
		s.Texture2D.MipLevels = 1;
		D3D12_CPU_DESCRIPTOR_HANDLE cpu = showHeap->GetCPUDescriptorHandleForHeapStart();
		cpu.ptr += static_cast<SIZE_T>(view) * viewSize;
		D3D12_GPU_DESCRIPTOR_HANDLE gpu = showHeap->GetGPUDescriptorHandleForHeapStart();
		gpu.ptr += static_cast<UINT64>(view) * viewSize;
		device->CreateShaderResourceView(in, &s, cpu);
		ID3D12DescriptorHeap* heaps[] = { showHeap.Get() };
		showList->SetDescriptorHeaps(1, heaps);
		showList->SetGraphicsRootSignature(drawRoot.Get());
		showList->SetPipelineState(pso);
		showList->SetGraphicsRoot32BitConstants(0, 24, &c, 0);
		showList->SetGraphicsRootDescriptorTable(1, gpu);
		showList->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
		showList->RSSetViewports(1, &viewport);
		showList->RSSetScissorRects(1, &rect);
		showList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
		showList->DrawInstanced(3, 1, 0, 0);
	}

	void Stop() noexcept
	{
		if (stopped)
			return;
		stopped = true;
		latencyQuit = testQuit = true;
		StopShowing();
		if (latencyThread.joinable())
			latencyThread.join();
		if (testThread.joinable())
			testThread.join();
		if (eventsThread.joinable())
			eventsThread.join();
		keysEnd.store(true, std::memory_order_relaxed);
		if (keysThread.joinable())
			keysThread.join();
		const bool idle = WaitWork(workDone) && Idle();
		if (generator)
			generator->Destroy();
		movers.Destroy();
		warp.Stop(idle);
		measure.Stop();
		menu.Stop();
		if (record)
			std::fclose(record);
		record = nullptr;
		Say("info", "host: stopped after %llu frames (%llu generated, %u hitches, %llu repeated pictures), GPU idle %d", static_cast<unsigned long long>(block.shown.load()),
			static_cast<unsigned long long>(block.generated.load()), hitches.load(), static_cast<unsigned long long>(repeated.load()), idle ? 1 : 0);
		for (HANDLE* e : { &workEvent, &slotEvent, &showEvent, &copyEvent, &frameEvent })
		{
			if (*e)
				CloseHandle(*e);
			*e = nullptr;
		}
	}

	static constexpr uint32_t kWorkDescriptors = 256u; // a group takes under 32
	static constexpr uint32_t kShowDescriptors = 16u;

	HostStart start;
	Block& block;
	HostLogFn log;
	mutable std::mutex settingsMutex;
	HostSettings settings{}, saved{}; // the menu changes the first one, on the thread that shows
	std::atomic<bool> on{ false }, menuOpen{ false }, failed{ false };
	bool working = false, savedOn = false, limitStale = true, restart = true, stopped = false;
	KeyWatch keyWatches[4]; // the generated frames' key, the latency test's, the test's and the menu's
	std::atomic<uint32_t> keyTimes[4]{}; // pressed, and not yet seen to
	MenuPad pad;
	int64_t keysAt = 0;
	std::atomic_bool keysEnd = false;
	std::thread keysThread;
	uint32_t menuAsked = 0u; // of the block's, answered
	uint32_t multiplier = 0u; // of the next picture. 1: nothing is generated. 2 at a steady rate, where the number changes
	uint32_t generation = 0u, failures = 0u;
	Menu menu;
	uint64_t last = 0u, pictures = 0u;

	ComPtr<IDXGIFactory4> dxgi;
	ComPtr<ID3D12Device> gamesCard, device; // where the front's textures are, and where the frames are made. Nearly always the same one
	TwoCards across;                        // from the first to the second. Off when they are the same
	uint64_t landed[kSlots]{};              // of the work fence: when the second is through with what it got by this slot
	uint64_t carried = 0u;
	std::atomic<float> acrossMs{ 0.0f }; // for the menu
	ComPtr<ID3D12InfoQueue> messages;
	UINT64 message = 0u;
	ComPtr<ID3D12CommandQueue> workQueue, showQueue;
	std::optional<QuietQueue> quiet; // of showQueue. Goes after the swap chain, further down, and before the queue
	ComPtr<ID3D12Fence> workFence, showFence, copyFence, readyFence, takenFence;
	xemfg_warp::QueueWait wait; // before a frame is turned
	uint32_t turnedFrames = 0u;
	bool lateTold = false;
	bool waitTold = false;
	uint64_t copies = 0u; // the shown frames' copies, the showing thread's
	HANDLE workEvent = nullptr, slotEvent = nullptr, showEvent = nullptr, copyEvent = nullptr, frameEvent = nullptr;
	uint64_t workDone = 0u, showDone = 0u;
	ComPtr<ID3D12GraphicsCommandList> workList, showList;
	ComPtr<ID3D12CommandAllocator> showAllocators[4];
	ComPtr<ID3D12RootSignature> computeRoot, sceneRoot, drawRoot;
	ComPtr<ID3D12PipelineState> takePso, motionPso, scenePso, copyPso, easuPso, rcasPso, makoPso;
	ComPtr<ID3D12QueryHeap> timers;
	ComPtr<ID3D12Resource> times;
	uint64_t timesPerSecond = 0u;
	DXGI_FORMAT drawFormat = DXGI_FORMAT_UNKNOWN;
	ComPtr<ID3D12DescriptorHeap> workHeap, showHeap, targetHeap, clearHeap;
	uint32_t viewSize = 0u, targetSize = 0u, workCursor = 0u;

	uint32_t width = 0u, height = 0u, motionWidth = 0u, motionHeight = 0u;
	DXGI_FORMAT workFormat = DXGI_FORMAT_UNKNOWN, readFormat = DXGI_FORMAT_UNKNOWN;
	DXGI_COLOR_SPACE_TYPE colorSpace = DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
	bool bottomUp = false;
	ComPtr<ID3D12Resource> slots[kSlots], withouts[kSlots], motion, depth;
	bool depthFlat = true; // nothing but one value in it
	ComPtr<ID3D12Resource> sceneDepth[kSlots], sceneMotion[kSlots], sceneHudless[kSlots], hudless;
	DXGI_FORMAT hudlessRead = DXGI_FORMAT_UNKNOWN;
	bool hudlessFailed = false, saidWithout = false, withoutThere = false; // the last: with the picture that is worked on
	ComPtr<ID3D12Fence> sceneFence;
	uint32_t sceneGeneration = 0u, sceneWidth = 0u, sceneHeight = 0u, sceneKind = 0u, sceneChanges = 0u;
	SceneTally sceneTally;
	PictureMotion flow;
	int quickWas = -1; // V Motion, as the log has it
	uint32_t quickTimes = 0u;
	Movers movers;
	uint64_t moversAt = 0u; // pictures, when the last one it has seen is the last one there was. 0: none
	uint32_t moversTimes = 0u;
	bool moversOn = false, moversFailed = false;
	uint32_t bothTimes = 0u; // TwoMotions
	bool bothOn = false;
	std::unique_ptr<Generator> generator;
	MadeBy madeBy = MadeBy::XeFg, madeByAsked = MadeBy::XeFg;
	bool blend = false, xefgBroke = false;
	std::atomic<bool> standsIn{ false }; // Frayxel makes the frames because XeFG can't

	ComPtr<IDXGISwapChain3> surface;
	ComPtr<ID3D12Resource> backBuffers[kBackBuffers], scaled;
	bool targetsSeen = false, heapTargets = false; // LookAtTargets
	uint32_t surfaceWidth = 0u, surfaceHeight = 0u;

	std::array<Group, kGroups> groups;
	std::mutex groupMutex;
	std::condition_variable groupReady, groupFree;
	std::vector<Group*> waiting;
	std::atomic<bool> quitShowing{ false };
	std::thread showing;

	Warp warp;
	Edges edges;
	bool edgesOn = false, edgesFailed = false, saidPairs = false;
	bool warpFailed = false;
	bool wasInFront = true;
	Hitch hitch;
	CatchUp catchUp;
	uint64_t caughtUp = 0u; // pictures
	EaseOff easeOff;
	CardLoad cardLoad;    // for it
	double easedMs = 0.0; // what it asks for
	AntiLagNotice antiLag; // for the thread that shows
	bool radeon = false;
	AfterPresent afterPresent;
	Crawl crawl;
	AutoMultiplier automatic;
	Overload overload;
	FrameBudget budget;
	std::atomic<bool> tooMuch{ false }, noticeAsked{ false };
	int64_t noticeUntil = 0;

	// Frames at a steady rate
	SteadyPacer steadyPacer{ TicksPerSecond() };
	bool steady = false;
	OwnPace ownPace;
	bool passes = false; // the game reaches the rate by itself
	std::atomic<const char*> evenSteps{ nullptr }; // why the generator can't make a frame for any share
	uint32_t target = 0u;
	double step = 0.0, ownMs = 0.0; // ownMs: what the game needs for a picture when nothing holds it back
	std::atomic<int64_t> firstReady{ 0 }; // how long after the game's picture the first frame of a group is there

	// Pictures that the game shows more than once
	RepeatWatch repeats;
	ComPtr<ID3D12PipelineState> samePso;
	ComPtr<ID3D12Resource> kept, other, otherRead; // other: a number, the mark when two pictures aren't the same
	uint64_t keptAt = 0u; // pictures, when what is kept is the last one
	uint32_t mark = 0u, repeatTimes = 1u, skipped = 0u; // skipped: since the last one that was shown
	std::atomic<uint64_t> repeated{ 0u };
	std::atomic<uint32_t> hitches{ 0u };
	double refreshHz = 0.0;
	int64_t lastAt = 0, lastShown = 0;
	double gameMs = 0.0, shownMs = 0.0, uneven = 0.0;
	Meter measure;
	std::atomic<float> makeMs{ 0.0f };
	std::atomic<float> eased{ 0.0f }; // pictures a second, for the menu
	std::atomic<uint32_t> makeFrames{ 0u };
	int64_t lastMoment = 0;
	double unshown[2]{};
	std::atomic<bool> latencyOn{ false }, latencyQuit{ false };
	std::atomic<int64_t> latencyUntil{ 0 };
	std::thread latencyThread, eventsThread;
	std::mutex latencyMutex; // the next ones, but for latencySays
	LatencyTest latency{ TicksPerSecond() };
	double toDisplay = 0.0;
	int displays = 0;
	char latencyText[240]{}, latencySays[240]{};
	// "Record a test"
	std::atomic<uint32_t> testAsks{ 0u }; // frames for a picture that it wants now. 0: it isn't at work
	std::atomic<bool> testAlive{ false }, testOn{ false }, testQuit{ false }, testNews{ false }, testFileIsOver{ false };
	std::atomic<const char*> generatorName{ "" };
	std::atomic<uint32_t> gamesOwn{ 0u }; // 1: its depth, 2: its motion vectors. Of the last picture
	std::thread testThread;
	std::string cardName, driverName; // made once, before anything is shown
	TestRun test;                     // the next ones with latencyMutex
	xefg_card::Side testCard;
	xefg_card::Side::Mean testBusy;
	std::string testCsv, testGame;
	std::pair<uint64_t, uint64_t> testSame{}; // repeated pictures and all of them when the step began
	bool recordChecked = false;
	std::FILE* record = nullptr;
};
} // namespace

bool RunHost(const HostStart& start, HostLogFn log) noexcept
{
	if (start.bytes != sizeof(HostStart) || !start.block || !start.wake || start.block->magic != kMagic || start.block->version != kVersion ||
		start.block->bytes != sizeof(Block))
		return false;
	try
	{
		StartPluginBridge(start.ini);
		auto host = std::make_unique<Host>(start, log);
		return host->Run();
	}
	catch (...)
	{
		start.block->reason.store(static_cast<uint32_t>(Reason::NoDevice), std::memory_order_release);
		start.block->state.store(static_cast<uint32_t>(HostState::Failed), std::memory_order_release);
		return false;
	}
}

} // namespace xemfg_standalone
