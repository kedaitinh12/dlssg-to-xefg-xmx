// SPDX-License-Identifier: GPL-3.0-or-later
#include "Front.h"

#include "../Host.h"
#include "../../ShortFreeze.h"
#include "../../ThreadStacks.h"
#include "../../WhyNotLoaded.h"
#include "../../loader/SessionMarkerWin.h"

#include <dcomp.h>
#include <psapi.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cwchar>
#include <iterator>
#include <share.h>
#include <string_view>

namespace xemfg_standalone
{
namespace
{
std::mutex gLogMutex;
std::FILE* gLog = nullptr;

thread_local bool gShowing = false; // in a call that shows a picture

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

const char* ApiName(Api a) noexcept
{
	switch (a)
	{
	case Api::D3D11: return "Direct3D 11";
	case Api::D3D12: return "Direct3D 12";
	case Api::D3D8: return "Direct3D 8";
	case Api::D3D9: return "Direct3D 9";
	case Api::D3D10: return "Direct3D 10";
	case Api::OpenGL: return "OpenGL";
	case Api::Vulkan: return "Vulkan";
	default: return "?";
	}
}

// The log of the time before stays beside the new one: after a game went down it is often started again before anyone asks for the log. Not one with
// only a line or two, of a launcher in whose process there was nothing to do: it would take the place of the game's
void KeepLog(const std::wstring& log, const std::wstring& previous) noexcept
{
	WIN32_FILE_ATTRIBUTE_DATA a{};
	if (GetFileAttributesExW(log.c_str(), GetFileExInfoStandard, &a) && (a.nFileSizeHigh != 0u || a.nFileSizeLow >= 1024u))
		MoveFileExW(log.c_str(), previous.c_str(), MOVEFILE_REPLACE_EXISTING);
}

// A game whose window doesn't answer any more, or that shows no picture for a moment: what each of its threads is doing goes into the log, when that is
// wanted (the mod's tab, "Log every thread when the game freezes"). ini: XeMFG-Standalone.ini
DWORD WINAPI WatchFreezes(void* ini)
{
	ThreadStacks::Prepare();
	ShortFreeze moment;
	std::vector<std::string> kept;
	const auto look = [&] {
		const auto ms = [](int64_t ticks) { return ticks > 0 ? static_cast<uint64_t>(ticks / (TicksPerSecond() / 1000)) : 0u; };
		switch (moment.Look(ms(Now()), ms(Front::Get().LastCall())))
		{
		case ShortFreeze::Do::Take:
			kept = ThreadStacks::Take();
			break;
		case ShortFreeze::Do::Tell:
			FrontLog("the game showed nothing for about %llu ms and went on. After %llu ms of them:", static_cast<unsigned long long>(moment.Stood()),
				static_cast<unsigned long long>(moment.Into()));
			for (const std::string& line : kept)
				FrontLog("%s", line.c_str());
			[[fallthrough]];
		case ShortFreeze::Do::Drop:
			kept.clear();
			break;
		default:
			break;
		}
	};
	bool wants = false;
	for (int taken = 0; taken < 4;)
	{
		for (uint32_t waited = 0u; waited < 1000u; waited += wants ? ShortFreeze::kLook : 1000u)
		{
			Sleep(wants ? ShortFreeze::kLook : 1000u);
			if (wants)
				try
				{
					look();
				}
				catch (...)
				{
				}
		}
		wchar_t wanted[8]{};
		GetPrivateProfileStringW(L"XeMFG XMX", L"FreezeStacks", L"false", wanted, static_cast<DWORD>(std::size(wanted)), static_cast<const wchar_t*>(ini));
		wants = _wcsicmp(wanted, L"true") == 0 || std::wcscmp(wanted, L"1") == 0;
		if (!wants || !ThreadStacks::WindowHangs())
			continue;
		++taken;
		try
		{
			FrontLog("the game's window doesn't answer");
			for (const std::string& line : ThreadStacks::Take())
				FrontLog("%s", line.c_str());
		}
		catch (...)
		{
		}
		while (ThreadStacks::WindowHangs())
			Sleep(1000);
	}
	return 0;
}

void WaitUntil(int64_t at) noexcept
{
	static thread_local HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
	const int64_t left = at - Now() - TicksPerSecond() / 1000;
	if (left > 0)
	{
		LARGE_INTEGER due{};
		due.QuadPart = -static_cast<LONGLONG>(static_cast<double>(left) * 1e7 / static_cast<double>(TicksPerSecond()));
		if (timer && due.QuadPart < 0 && SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE))
			WaitForSingleObject(timer, 200);
	}
	while (Now() < at)
		YieldProcessor();
}
} // namespace

void FrontLog(const char* format, ...) noexcept
{
	std::scoped_lock lock(gLogMutex);
	if (!gLog)
		return;
	SYSTEMTIME t{};
	GetLocalTime(&t);
	std::fprintf(gLog, "[%02u:%02u:%02u.%03u] ", t.wHour, t.wMinute, t.wSecond, t.wMilliseconds);
	va_list args;
	va_start(args, format);
	std::vfprintf(gLog, format, args);
	va_end(args);
	std::fputc('\n', gLog);
	std::fflush(gLog);
}

Front& Front::Get() noexcept
{
	static Front& front = *new Front; // the game may show a picture while the process ends
	return front;
}

// OptiScaler has its own swap chain and frame generation, and this mod is its plugin there. It can have the name of many a dll, so it's told
// by its version resource
bool Front::OtherHostHere() const noexcept
{
	static constexpr std::wstring_view kName = L"OptiScaler";
	HMODULE modules[1024]{};
	DWORD bytes = 0;
	if (!K32EnumProcessModules(GetCurrentProcess(), modules, sizeof(modules), &bytes))
		return GetModuleHandleW(L"OptiScaler.dll") != nullptr;
	const DWORD count = (std::min)(static_cast<DWORD>(bytes / sizeof(HMODULE)), static_cast<DWORD>(std::size(modules)));
	for (DWORD m = 0; m < count; ++m)
	{
		const HRSRC found = FindResourceW(modules[m], MAKEINTRESOURCEW(1), MAKEINTRESOURCEW(16)); // RT_VERSION
		const HGLOBAL loaded = found ? LoadResource(modules[m], found) : nullptr;
		const auto* text = loaded ? static_cast<const wchar_t*>(LockResource(loaded)) : nullptr;
		if (text && std::wstring_view(text, SizeofResource(modules[m], found) / sizeof(wchar_t)).find(kName) != std::wstring_view::npos)
			return true;
	}
	return false;
}

namespace
{
// Anti-cheat beside the game or in it. A hook in such a game can cost the player the account. The names are MFG-Unlocker's
// (source/native/scene_feed/census_policy.h, dashdogy, MIT)
const wchar_t* AntiCheat(bool filesToo) noexcept
{
	for (const wchar_t* m : { L"EasyAntiCheat_x64.dll", L"EasyAntiCheat_x86.dll", L"EasyAntiCheat_EOS.dll", L"EasyAntiCheat.dll", L"BEClient_x64.dll", L"BEClient.dll" })
		if (GetModuleHandleW(m))
			return m;
	wchar_t path[MAX_PATH]{};
	const DWORD n = GetModuleFileNameW(nullptr, path, MAX_PATH);
	if (!filesToo || n == 0u || n >= MAX_PATH)
		return nullptr;
	std::wstring folder(path, n);
	for (int up = 0; up < 3; ++up)
	{
		const size_t slash = folder.find_last_of(L"\\/");
		if (slash == std::wstring::npos)
			break;
		folder.resize(slash);
		for (const wchar_t* f : { L"EasyAntiCheat", L"EasyAntiCheat_EOS", L"BattlEye", L"start_protected_game.exe", L"BEService_x64.exe",
				 L"EasyAntiCheat_EOS_Setup.exe", L"GameGuard", L"XIGNCODE", L"PnkBstrA.exe" })
			if (GetFileAttributesW((folder + L"\\" + f).c_str()) != INVALID_FILE_ATTRIBUTES)
				return f;
	}
	return nullptr;
}
} // namespace

// A game that stops before it has shown anything would stop at every start, and the ini is all there is to turn this off with. So a file
// says that a start is under way until the game has drawn for a moment. Still there at the next start: that one goes without the
// standalone, or only without the scene's data if it had that on. The idea is MFG Unlock's (start_guard.hpp, ImDreamt, MIT)
bool Front::LeaveOut(bool& hadScene) noexcept
{
	const std::wstring file = folder + L"XeMFG-Standalone.starting";
	std::FILE* f = nullptr;
	if (_wfopen_s(&f, file.c_str(), L"r") != 0 || !f)
		return false;
	unsigned long pid = 0ul;
	int withScene = 0;
	const bool read = fscanf_s(f, "%lu %d", &pid, &withScene) >= 1;
	hadScene = withScene != 0;
	std::fclose(f);
	if (read && pid != 0ul && pid != GetCurrentProcessId())
	{
		const HANDLE process = OpenProcess(SYNCHRONIZE, FALSE, pid);
		const bool alive = process ? WaitForSingleObject(process, 0) == WAIT_TIMEOUT : GetLastError() == ERROR_ACCESS_DENIED;
		if (process)
			CloseHandle(process);
		if (alive)
			return false; // another one of the game's processes
	}
	DeleteFileW(file.c_str());
	return true;
}

void Front::Guard(bool on) noexcept
{
	if (on == guarded)
		return;
	guarded = on;
	const std::wstring file = folder + L"XeMFG-Standalone.starting";
	std::FILE* f = nullptr;
	if (!on)
		DeleteFileW(file.c_str());
	else if (_wfopen_s(&f, file.c_str(), L"w") == 0 && f)
	{
		std::fprintf(f, "%lu %d", GetCurrentProcessId(), scene ? 1 : 0);
		std::fclose(f);
	}
}

bool Front::Start(HMODULE self, bool fromOutside) noexcept
{
	outside = fromOutside;
	wchar_t path[MAX_PATH]{};
	const DWORD n = GetModuleFileNameW(self, path, MAX_PATH);
	if (n == 0u || n >= MAX_PATH)
		return false;
	folder.assign(path, n);
	folder.resize(folder.find_last_of(L"\\/") + 1u);
	ini = folder + L"XeMFG-Standalone.ini";
	if (!outside && EarlyLoader::IsCurrentProcessHelper())
		return false; // a crash reporter or a web helper beside the game
	if (!outside && GetPrivateProfileIntW(L"Standalone", L"Enabled", 1, ini.c_str()) == 0)
		return false;
	borderless = GetPrivateProfileIntW(L"Standalone", L"Borderless", 1, ini.c_str()) != 0;
	{
		std::scoped_lock lock(gLogMutex);
		const std::wstring log = folder + (outside ? L"XeMFG-Outside" : L"XeMFG-Standalone");
		KeepLog(log + L".log", log + L".previous.log");
		gLog = _wfsopen((log + L".log").c_str(), L"w", _SH_DENYWR); // to be read while the game runs
	}
	if (outside) // nothing is hooked here, and none of what follows is about this process
	{
		FrontLog("XeMFG standalone from outside the game");
		active = true;
		return true;
	}
	wchar_t game[MAX_PATH]{};
	GetModuleFileNameW(nullptr, game, MAX_PATH);
	FrontLog("XeMFG standalone, %d-bit, in %ls", static_cast<int>(sizeof(void*) * 8u), game);
	// Before anything is hooked, and once more at the first picture: it may be loaded after this
	if (OtherHostHere())
	{
		FrontLog("off: OptiScaler is in this game and does the frame generation");
		return false;
	}
	if (const wchar_t* found = AntiCheat(GetPrivateProfileIntW(L"Standalone", L"BesideAntiCheat", 0, ini.c_str()) == 0))
	{
		FrontLog("off: anti-cheat (%ls). This isn't for games with anti-cheat", found);
		return false;
	}
	scene = GetPrivateProfileIntW(L"Standalone", L"SceneData", 0, ini.c_str()) != 0 || GetPrivateProfileIntW(L"Standalone", L"SuperResolution", 0, ini.c_str()) != 0;
	bool hadScene = false;
	if (LeaveOut(hadScene))
	{
		FrontLog("%s for this start: the last one ended before the game had drawn. The next start tries again; %s in the ini turns it off",
			hadScene ? "SceneData is off" : "off", hadScene ? "SceneData=0 and SuperResolution=0" : "Enabled=0");
		if (!hadScene)
			return false;
		scene = false;
	}
	inGame = sizeof(void*) == 8u;
	active = true;
	return true;
}

bool Front::StartHost() noexcept
{
	if (started)
		return block != nullptr;
	started = true;
	SECURITY_ATTRIBUTES inherit{ sizeof(inherit), nullptr, TRUE };
	mapping = CreateFileMappingW(INVALID_HANDLE_VALUE, &inherit, PAGE_READWRITE, 0, sizeof(Block), nullptr);
	wake = CreateEventW(&inherit, FALSE, FALSE, nullptr);
	block = mapping ? static_cast<Block*>(MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(Block))) : nullptr;
	if (!block || !wake)
	{
		FrontLog("the shared block couldn't be made (%lu)", GetLastError());
		block = nullptr;
		return false;
	}
	block->magic = kMagic;
	block->version = kVersion;
	block->bytes = sizeof(Block);
	block->gamePid = GetCurrentProcessId();
	block->multiplier.store(1u, std::memory_order_release);
	if (!outside)
		if (const HANDLE watch = CreateThread(nullptr, 0, &WatchFreezes, const_cast<wchar_t*>(ini.c_str()), 0, nullptr))
			CloseHandle(watch);

	// The mod's dll, beside this one or where the package has it for OptiScaler
	std::wstring dll = folder + L"dlssg_to_xefg_intel_is_better.dll";
	if (GetFileAttributesW(dll.c_str()) == INVALID_FILE_ATTRIBUTES)
		dll = folder + L"custom\\XeMFG XMX\\dlssg\\dlssg_to_xefg_intel_is_better.dll";
	if (inGame)
	{
		const HMODULE host = LoadLibraryW(dll.c_str());
		const DWORD error = GetLastError();
		const auto run = host ? reinterpret_cast<LPTHREAD_START_ROUTINE>(GetProcAddress(host, "XeMFG_StandaloneHost")) : nullptr;
		if (!run)
		{
			FrontLog("%ls: %s (%lu)", dll.c_str(), host ? "an older build, without a standalone host" : WhyNotLoaded::Text(error), error);
			return false;
		}
		static HostStart start{};
		start.bytes = sizeof(HostStart);
		start.block = block;
		start.wake = wake;
		start.game = nullptr;
		start.ini = ini.c_str();
		hostThread = CreateThread(nullptr, 0, run, &start, 0, nullptr);
		return hostThread != nullptr;
	}

	// 32-bit: libxess_fg.dll only exists for 64. The three handles are inherited, their values are the same over there
	HANDLE game = nullptr;
	DuplicateHandle(GetCurrentProcess(), GetCurrentProcess(), GetCurrentProcess(), &game, PROCESS_DUP_HANDLE | SYNCHRONIZE, TRUE, 0);
	const std::wstring exe = folder + L"XeMFG-Host.exe";
	wchar_t line[2048]{};
	std::swprintf(line, std::size(line), L"\"%ls\" %lu %lu %lu \"%ls\" \"%ls\"", exe.c_str(), static_cast<unsigned long>(HandleToULong(mapping)),
		static_cast<unsigned long>(HandleToULong(wake)), static_cast<unsigned long>(HandleToULong(game)), ini.c_str(), dll.c_str());
	HANDLE pass[3] = { mapping, wake, game };
	SIZE_T bytes = 0;
	InitializeProcThreadAttributeList(nullptr, 1, 0, &bytes);
	std::string storage(bytes, '\0');
	STARTUPINFOEXW si{};
	si.StartupInfo.cb = sizeof(si);
	si.StartupInfo.dwFlags = STARTF_FORCEOFFFEEDBACK; // no busy cursor over the game
	si.lpAttributeList = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage.data());
	PROCESS_INFORMATION pi{};
	bool ok = game && InitializeProcThreadAttributeList(si.lpAttributeList, 1, 0, &bytes) &&
		UpdateProcThreadAttribute(si.lpAttributeList, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, pass, sizeof(pass), nullptr, nullptr);
	DWORD error = GetLastError();
	if (ok)
	{
		ok = CreateProcessW(exe.c_str(), line, nullptr, nullptr, TRUE, EXTENDED_STARTUPINFO_PRESENT | CREATE_NO_WINDOW | ABOVE_NORMAL_PRIORITY_CLASS, nullptr,
			folder.c_str(), &si.StartupInfo, &pi) != FALSE;
		error = GetLastError();
		DeleteProcThreadAttributeList(si.lpAttributeList);
	}
	if (!ok)
	{
		FrontLog("%ls didn't start (%lu): %s", exe.c_str(), error, WhyNotLoaded::Text(error));
		if (game)
			CloseHandle(game);
		return false;
	}
	CloseHandle(game);
	CloseHandle(pi.hThread);
	hostProcess = pi.hProcess;
	return true;
}

// A window that the mouse goes through isn't the game's but another mod's, which lays its menu over the game, and it is often as large as the display. While
// that menu is open it takes the mouse, so it is known again by its transparency. With the front's mutex held
static bool LaidOver(HWND window) noexcept
{
	static std::array<HWND, 8> known{};
	static size_t next = 0u;
	const HWND root = window ? GetAncestor(window, GA_ROOT) : nullptr;
	const LONG_PTR style = root ? GetWindowLongPtrW(root, GWL_EXSTYLE) : 0;
	const bool before = std::find(known.begin(), known.end(), root) != known.end();
	if ((style & WS_EX_TRANSPARENT) == 0)
		return root && before && (style & WS_EX_LAYERED) != 0;
	if (!before)
	{
		known[next++ % known.size()] = root;
		FrontLog("a window that the mouse goes through is laid over the game by another mod. Its pictures are left alone");
	}
	return true;
}

bool Front::Mine(const void* who, Api api, HWND window, uint32_t width, uint32_t height) noexcept
{
	std::scoped_lock lock(mutex);
	if (LaidOver(window))
		return false;
	const uint64_t pixels = static_cast<uint64_t>(width) * height;
	const int64_t now = Now();
	if (source != who)
	{
		// The game has made itself a new one. Of the same API: a driver can show OpenGL's and Vulkan's pictures through DXGI, which isn't one
		const bool successor = api == sourceApi && window == sourceWindow;
		if (source && !successor && pixels <= sourcePixels && now - sourceAt < TicksPerSecond() * 2) // one that shows nothing any more has left
			return false;
		LeaveLocked();
		source = who;
		sourceApi = api;
		sourceWindow = window;
	}
	sourcePixels = pixels;
	sourceAt = now;
	return true;
}

Step Front::Next(const Picture& picture, uint64_t taken, void (*drawn)(uint64_t number, uint32_t ms)) noexcept
{
	std::scoped_lock lock(mutex);
	taking = false;
	began = outside ? 0 : cameBack.load(std::memory_order_relaxed);
	called = picture.at != 0 ? picture.at : Now();
	++calls;
	gShowing = true;
	if (!active || broken || !picture.window || picture.width == 0u || picture.height == 0u)
		return Step::Nothing;
	if (!started)
	{
		if (OtherHostHere())
		{
			FrontLog("off: OptiScaler is in this game and does the frame generation");
			active = false;
			return Step::Nothing;
		}
		FrontLog("%s, %ux%u, format %u", outside ? "the window's picture" : ApiName(picture.api), picture.width, picture.height, picture.format);
		if (!outside)
			Guard(true);
		if (!StartHost())
		{
			broken = true;
			return Step::Nothing;
		}
	}
	if (guarded && ++pictures >= 240u)
		Guard(false);
	if ((hostProcess && WaitForSingleObject(hostProcess, 0) == WAIT_OBJECT_0) || (hostThread && WaitForSingleObject(hostThread, 0) == WAIT_OBJECT_0))
	{
		FrontLog("the host ended: %s", ReasonName(static_cast<Reason>(block->reason.load())));
		Cover(false, picture.window);
		broken = true;
		return Step::Nothing;
	}

	RECT client{};
	const bool visible = GetClientRect(picture.window, &client) && !IsIconic(picture.window) && (!outside || IsWindowVisible(picture.window));
	block->clientWidth.store(visible ? static_cast<uint32_t>(client.right - client.left) : 0u, std::memory_order_release);
	block->clientHeight.store(visible ? static_cast<uint32_t>(client.bottom - client.top) : 0u, std::memory_order_release);

	const uint32_t state = block->state.load(std::memory_order_acquire);
	if (state != lastState)
	{
		FrontLog("host: %s%s%s", state == static_cast<uint32_t>(HostState::Showing) ? "showing" : state == static_cast<uint32_t>(HostState::Passing) ? "turned off" :
			state == static_cast<uint32_t>(HostState::Failed) ? "failed, " : "starting", "",
			state == static_cast<uint32_t>(HostState::Failed) ? ReasonName(static_cast<Reason>(block->reason.load())) : "");
		lastState = state;
	}

	// The host's surface is over the window only while frames keep coming: whatever goes wrong there, the game is seen again
	const int64_t now = Now();
	const uint64_t beat = block->beat.load(std::memory_order_acquire);
	if (beat != lastBeat || lastBeatAt == 0)
	{
		lastBeat = beat;
		lastBeatAt = now;
	}
	const bool alive = now - lastBeatAt < TicksPerSecond() / 2;
	if (picture.exclusive && !saidExclusive)
	{
		saidExclusive = true;
		FrontLog("the game has the display for itself (exclusive fullscreen), nothing can be shown over it. Use borderless or windowed, or Borderless=1 in the ini");
	}
	Cover(state == static_cast<uint32_t>(HostState::Showing) && alive && visible && !picture.exclusive, picture.window);
	if (!covered)
	{
		oneMore = {};
		givesOneMore = false;
	}
	WatchInput(picture.window, block);

	if (state == static_cast<uint32_t>(HostState::Failed) || state == static_cast<uint32_t>(HostState::Passing) || !visible || picture.exclusive)
		return Step::Nothing;
	taking = true;

	const bool same = asked.api == picture.api && asked.window == picture.window && asked.width == picture.width && asked.height == picture.height &&
		asked.format == picture.format && asked.colorSpace == picture.colorSpace && asked.flags == picture.flags &&
		asked.adapter.LowPart == picture.adapter.LowPart && asked.adapter.HighPart == picture.adapter.HighPart;
	const uint32_t answer = block->reply.generation.load(std::memory_order_acquire);
	if (answer != block->request.generation.load(std::memory_order_acquire))
		return Step::Nothing; // one at a time: the host is still at the last one
	if (!same)
	{
		TakeHandles(); // of an answer that came too late
		CloseShared();
		asked = picture;
		Request& r = block->request;
		block->api = picture.api;
		if (picture.process != 0u)
			block->gamePid = picture.process;
		r.width = picture.width;
		r.height = picture.height;
		r.format = picture.format;
		r.colorSpace = picture.colorSpace;
		r.flags = picture.flags;
		r.luidLow = picture.adapter.LowPart;
		r.luidHigh = picture.adapter.HighPart;
		r.window = reinterpret_cast<uintptr_t>(picture.window);
		r.generation.fetch_add(1u, std::memory_order_acq_rel);
		SetEvent(wake);
		return Step::Nothing;
	}
	if (answer == 0u || block->reply.ok == 0u)
		return Step::Nothing;
	if (opened != answer)
	{
		TakeHandles();
		opened = answer;
		firstOfGeneration = block->picture.load(std::memory_order_acquire) + 1u;
		return Step::Open;
	}

	const uint64_t last = block->picture.load(std::memory_order_acquire);
	// The game can't be held back from outside: what comes sooner than the display can show is left out
	if (outside && !thinner.Take(called, covered ? block->minimumInterval.load(std::memory_order_acquire) : 0))
		return Step::Nothing;
	const bool low = !outside && block->oneAhead.load(std::memory_order_relaxed) != 0u;
	if (low && last >= firstOfGeneration)
		drawn(last, 100u);
	if (!low)
		holder.reset();
	else if (!holder)
	{
		holder.emplace(TicksPerSecond());
		through = block->through.load(std::memory_order_acquire);
	}

	int64_t held = 0;
	if (covered && !outside)
	{
		const int64_t minimum = block->minimumInterval.load(std::memory_order_acquire);
		if (block->limitAtStart.load(std::memory_order_relaxed) == 0u)
			limitStart.reset();
		else if (!limitStart)
			limitStart.emplace(TicksPerSecond());
		const int64_t ready = Now();
		int64_t at = limitStart ? limitStart->Shown(ready, minimum) : limiter.Next(ready, minimum);
		oneMore.Next(minimum > 0, at <= ready, low);
		givesOneMore = oneMore.Wanted() && block->oneMore.load(std::memory_order_relaxed) != 0u;
		if (block->even.load(std::memory_order_relaxed) != 0u)
		{
			if (!evener)
				evener.emplace(TicksPerSecond());
			at = evener->Next(at);
		}
		else
			evener.reset();
		held = (std::max)(at - Now(), int64_t{ 0 });
		if (held > 0)
			WaitUntil(at);
	}
	else
		limitStart.reset();
	block->held.store(held + startHeld, std::memory_order_relaxed);
	startHeld = 0;

	// The slot is written again only when the host is done with what was in it
	const uint64_t next = last + 1u;
	if (next >= firstOfGeneration + kSlots && taken < next - kSlots)
		return Step::Nothing;
	number = next;
	return Step::Copy;
}

void Front::TakeHandles() noexcept
{
	const Reply& reply = block->reply;
	const uint32_t answer = reply.generation.load(std::memory_order_acquire);
	if (answer == 0u || answer == handled || reply.ok == 0u)
		return;
	CloseShared();
	handled = answer;
	for (uint32_t i = 0; i < kSlots; ++i)
	{
		shared.slot[i] = reinterpret_cast<HANDLE>(static_cast<uintptr_t>(reply.slot[i]));
		shared.slotBytes[i] = reply.slotBytes[i];
		shared.without[i] = reinterpret_cast<HANDLE>(static_cast<uintptr_t>(block->slotWithout[i]));
	}
	shared.readyFence = reinterpret_cast<HANDLE>(static_cast<uintptr_t>(reply.readyFence));
	shared.takenFence = reinterpret_cast<HANDLE>(static_cast<uintptr_t>(reply.takenFence));
	if (!surface && reply.surface)
		surface = reinterpret_cast<HANDLE>(static_cast<uintptr_t>(reply.surface));
}

void Front::Opened(bool ok) noexcept
{
	std::scoped_lock lock(mutex);
	CloseShared();
	if (!ok)
	{
		FrontLog("the host's textures couldn't be opened: %s", ReasonName(Reason::NoShared));
		broken = true;
		Cover(false, asked.window);
	}
}

void Front::CallIsOver() noexcept
{
	if (!gShowing)
		return;
	gShowing = false;
	Front& front = Get();
	const int64_t at = front.GoesOn();
	if (at != 0)
		WaitUntil(at);
	front.cameBack.store(Now(), std::memory_order_relaxed);
}

// When the game may go on with its next picture. 0: at once
int64_t Front::GoesOn() noexcept
{
	std::scoped_lock lock(mutex);
	if (!handed)
		return 0;
	handed = false;
	const int64_t now = Now(), start = limitStart ? limitStart->GoesOn(now) : now;
	startHeld = start - now;
	if (!holder)
		return start > now ? start : 0;
	const uint64_t newest = block->through.load(std::memory_order_acquire);
	for (through = (std::max)(through + 1u, newest >= kSlots ? newest - kSlots + 1u : 0u); through <= newest; ++through)
		holder->Through(through, block->throughAt[through % kSlots].load(std::memory_order_relaxed));
	through = newest;
	const int64_t at = holder->Next(number, called, start);
	return at > now ? at : 0;
}

void Front::Handed() noexcept
{
	const uint32_t slot = Slot();
	block->pictureBegan[slot] = began;
	block->pictureCalled[slot] = called;
	block->pictureCalls[slot] = calls;
	block->pictureTime[slot].store(outside ? called : Now(), std::memory_order_relaxed);
	block->pictureGeneration[slot].store(opened, std::memory_order_relaxed);
	block->picture.store(number, std::memory_order_release);
	SetEvent(wake);
	handed = true;
}

void Front::CloseShared() noexcept
{
	for (HANDLE& h : shared.slot)
	{
		if (h)
			CloseHandle(h);
		h = nullptr;
	}
	for (HANDLE& h : shared.without)
	{
		if (h)
			CloseHandle(h);
		h = nullptr;
	}
	for (HANDLE* h : { &shared.readyFence, &shared.takenFence })
	{
		if (*h)
			CloseHandle(*h);
		*h = nullptr;
	}
}

// The surface as a visual over everything the window has. It belongs to the window: it moves, hides and minimizes with it, and the mouse and
// the keyboard don't know about it
void Front::Cover(bool on, HWND window) noexcept
{
	if (covered && coveredWindow != window)
		DropSurface();
	if (on && covered && FAILED(Fit()))
		DropSurface();
	if (on == covered || (on && (surfaceFailed || !surface)))
		return;
	if (!on)
	{
		if (visual)
			visual->SetContent(nullptr);
		if (composition)
			composition->Commit();
		covered = false;
		return;
	}
	HRESULT hr = S_OK;
	if (!composition)
	{
		const HMODULE dll = LoadLibraryExW(L"dcomp.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
		const auto create = dll ? reinterpret_cast<HRESULT(WINAPI*)(IDXGIDevice*, REFIID, void**)>(GetProcAddress(dll, "DCompositionCreateDevice")) : nullptr;
		hr = create ? create(nullptr, __uuidof(IDCompositionDevice), reinterpret_cast<void**>(&composition)) : E_NOTIMPL;
	}
	IUnknown* content = nullptr;
	if (SUCCEEDED(hr) && !target)
		hr = composition->CreateTargetForHwnd(window, TRUE, &target);
	if (SUCCEEDED(hr) && !visual)
		hr = composition->CreateVisual(&visual);
	if (SUCCEEDED(hr))
		hr = composition->CreateSurfaceFromHandle(surface, &content);
	if (SUCCEEDED(hr))
		hr = visual->SetContent(content);
	coveredWindow = window;
	for (LONG& f : fitted)
		f = 0;
	if (SUCCEEDED(hr))
		hr = visual->SetBitmapInterpolationMode(DCOMPOSITION_BITMAP_INTERPOLATION_MODE_LINEAR);
	if (SUCCEEDED(hr))
		hr = target->SetRoot(visual);
	if (SUCCEEDED(hr))
		hr = Fit();
	if (SUCCEEDED(hr))
		hr = composition->Commit();
	if (content)
		content->Release();
	if (FAILED(hr))
	{
		FrontLog("the frames can't be put over the window (0x%08lx). In exclusive fullscreen nothing can: use borderless or windowed", static_cast<unsigned long>(hr));
		surfaceFailed = true;
		DropSurface();
		return;
	}
	covered = true;
}

// The surface fills the window, whatever size either has
HRESULT Front::Fit() noexcept
{
	RECT client{};
	GetClientRect(coveredWindow, &client);
	const LONG size[4] = { client.right, client.bottom, static_cast<LONG>(block->surfaceWidth.load(std::memory_order_acquire)),
		static_cast<LONG>(block->surfaceHeight.load(std::memory_order_acquire)) };
	if (std::equal(std::begin(size), std::end(size), std::begin(fitted)) || size[0] <= 0 || size[1] <= 0 || size[2] <= 0 || size[3] <= 0)
		return S_OK;
	const D2D_MATRIX_3X2_F m = { static_cast<float>(size[0]) / static_cast<float>(size[2]), 0.0f, 0.0f, static_cast<float>(size[1]) / static_cast<float>(size[3]), 0.0f, 0.0f };
	HRESULT hr = visual->SetTransform(m);
	if (SUCCEEDED(hr))
		hr = composition->Commit();
	if (SUCCEEDED(hr))
		std::copy(std::begin(size), std::end(size), std::begin(fitted));
	return hr;
}

void MakeBorderless(HWND window) noexcept
{
	MONITORINFO info{};
	info.cbSize = sizeof(info);
	if (!window || !GetMonitorInfoW(MonitorFromWindow(window, MONITOR_DEFAULTTONEAREST), &info))
		return;
	const LONG_PTR style = GetWindowLongPtrW(window, GWL_STYLE);
	SetWindowLongPtrW(window, GWL_STYLE, (style & ~static_cast<LONG_PTR>(WS_OVERLAPPEDWINDOW)) | WS_POPUP | WS_VISIBLE);
	// Not waited for: the thread that owns the window may be the one that waits for this one
	SetWindowPos(window, HWND_TOP, info.rcMonitor.left, info.rcMonitor.top, info.rcMonitor.right - info.rcMonitor.left,
		info.rcMonitor.bottom - info.rcMonitor.top, SWP_FRAMECHANGED | SWP_ASYNCWINDOWPOS | SWP_SHOWWINDOW);
	FrontLog("exclusive fullscreen is a borderless window of %ldx%ld", info.rcMonitor.right - info.rcMonitor.left, info.rcMonitor.bottom - info.rcMonitor.top);
}

// A driver can give the whole display to an OpenGL window that covers it exactly, and then nothing is composed over it. A row more, above
// the display's first one, where OpenGL has nothing of the picture, keeps the window an ordinary one
bool KeepShared(HWND window) noexcept
{
	static std::atomic<int> tries{ 0 };
	MONITORINFO info{};
	info.cbSize = sizeof(info);
	RECT r{};
	if (GetAncestor(window, GA_ROOT) != window || !GetMonitorInfoW(MonitorFromWindow(window, MONITOR_DEFAULTTONEAREST), &info) || !GetWindowRect(window, &r) ||
		!EqualRect(&r, &info.rcMonitor) || tries >= 3) // a game that insists on its size keeps it
		return false;
	++tries;
	FrontLog("OpenGL: the window covers the display exactly, it gets one row more");
	return SetWindowPos(window, nullptr, r.left, r.top - 1, r.right - r.left, r.bottom - r.top + 1, SWP_NOZORDER | SWP_NOACTIVATE | SWP_ASYNCWINDOWPOS) != FALSE;
}

void Front::DropSurface() noexcept
{
	if (target)
		target->Release();
	if (visual)
		visual->Release();
	if (composition)
	{
		composition->Commit();
		composition->Release();
	}
	target = nullptr;
	visual = nullptr;
	composition = nullptr;
	covered = false;
	coveredWindow = nullptr;
}

void Front::Hide() noexcept
{
	std::scoped_lock lock(mutex);
	if (covered)
		Cover(false, coveredWindow);
}

void Front::Leave() noexcept
{
	std::scoped_lock lock(mutex);
	LeaveLocked();
}

void Front::LeaveLocked() noexcept
{
	if (!started || broken)
		return;
	DropSurface();
	asked = {};
	opened = 0u;
}

void Front::Stop() noexcept
{
	// The process ends. Its other threads are gone, maybe with the lock
	active = false;
	Guard(false);
	if (block)
	{
		block->stop.store(1u, std::memory_order_release);
		SetEvent(wake);
	}
}

void Front::End(uint32_t ms) noexcept
{
	Stop();
	if (hostThread)
		WaitForSingleObject(hostThread, ms);
}

} // namespace xemfg_standalone
