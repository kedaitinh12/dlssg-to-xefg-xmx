#include "Log.h"
#include "BridgeFaultTest.h"
#include "QueueHooks.h"
#include "DlssgIdlePolicy.h"
#include "DriverEvents.h"
#include "LogDirPolicy.h"
#include "DredAttribution.h"
#include "OptiLogMirror.h"
#include "PeVersion.h"
#include "Plugin.h"
#include "RealVendorPolicy.h"
#include "Util.h"
#include "WineCompat.h"
#include "vulkan/Vkd3dInteropPolicy.h"
#include "MfgPort/Cuda/cuda_route.h"
#include "MfgPort/Dp4aPort.h"
#include "loader/SessionMarkerWin.h"

#include <Windows.h>
#include <DbgHelp.h>
#include <Psapi.h>
#include <d3d12.h>
#include <dxgi.h>
#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <cwctype>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <vector>

namespace
{
	std::atomic_bool gLoggingEnabled{ true };
	std::atomic_bool gCrashMiniDumpEnabled{ false };
	std::atomic_bool gDredEnabled{ false };
	std::atomic_bool gSessionReady{ false };
	std::atomic_bool gPreviousSessionUnclean{ false };
	std::atomic_flag gHandlingCrash = ATOMIC_FLAG_INIT;
	std::atomic_flag gChainedToFirstPrev = ATOMIC_FLAG_INIT;
	std::atomic_flag gDumpAttempted = ATOMIC_FLAG_INIT;
	std::atomic_flag gDredDumpAttempted = ATOMIC_FLAG_INIT;
	std::atomic_flag gHangDumpAttempted = ATOMIC_FLAG_INIT;
	std::atomic_flag gOtherDiagDumpAttempted = ATOMIC_FLAG_INIT;
	std::atomic<LPTOP_LEVEL_EXCEPTION_FILTER> gFirstPrevExceptionFilter{};
	std::atomic<LPTOP_LEVEL_EXCEPTION_FILTER> gPrevExceptionFilter{};
	using MiniDumpWriteDumpFn = decltype(&MiniDumpWriteDump);
	constexpr auto kMiniDumpType = static_cast<MINIDUMP_TYPE>(MiniDumpWithUnloadedModules | MiniDumpWithThreadInfo);

	const Log::ResolvedLogDir& CachedResolvedLogDir() noexcept
	{
		static const auto* resolved = new Log::ResolvedLogDir(Log::ResolveLogDir(ThisModulePath()));
		return *resolved;
	}

	std::atomic<bool> gFallbackLogDirMirrored{ false };

	struct CrashDumpWriter
	{
		MiniDumpWriteDumpFn write{};
		std::filesystem::path dir;
		std::filesystem::path path;
		DWORD pid{};

		CrashDumpWriter()
		{
			dir = CachedResolvedLogDir().dir;
			pid = GetCurrentProcessId();
			if (!dir.empty())
				path = dir / (L"dlssg_to_xefg_crash_" + std::to_wstring(pid) + L".dmp");
			if (HMODULE dbghelp = LoadLibraryExW(L"dbghelp.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32))
			{
				write = reinterpret_cast<MiniDumpWriteDumpFn>(GetProcAddress(dbghelp, "MiniDumpWriteDump"));
				if (!write)
					FreeLibrary(dbghelp);
			}
		}
	};

	std::atomic<const CrashDumpWriter*> gCrashDumpWriter{};
	const std::filesystem::path* gCrashLogPath{};

	// The normal logger may already hold its mutex on the crashing thread.
	void AppendCrashLog(const char* message) noexcept
	{
		if (!gLoggingEnabled.load(std::memory_order_relaxed) || !gCrashLogPath)
			return;
		HANDLE file = CreateFileW(gCrashLogPath->c_str(), FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE,
			nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
		if (file != INVALID_HANDLE_VALUE)
		{
			DWORD written{};
			WriteFile(file, message, static_cast<DWORD>(std::char_traits<char>::length(message)), &written, nullptr);
			CloseHandle(file);
		}
	}

	void WriteCrashMiniDump(EXCEPTION_POINTERS* ep) noexcept
	{
		if (!ep || !gCrashMiniDumpEnabled.load(std::memory_order_acquire) ||
			gDumpAttempted.test_and_set(std::memory_order_relaxed))
			return;
		const auto* writer = gCrashDumpWriter.load(std::memory_order_acquire);
		if (!writer || !writer->write)
		{
			AppendCrashLog("[warn] Crash minidump unavailable: MiniDumpWriteDump was not loaded.\n");
			return;
		}
		HANDLE file = CreateFileW(writer->path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
			FILE_ATTRIBUTE_NORMAL, nullptr);
		DWORD error{};
		if (file == INVALID_HANDLE_VALUE)
			error = GetLastError();
		else
		{
			MINIDUMP_EXCEPTION_INFORMATION info{ GetCurrentThreadId(), ep, FALSE };
			const BOOL ok = writer->write(GetCurrentProcess(), GetCurrentProcessId(), file, kMiniDumpType, &info, nullptr, nullptr);
			if (!ok)
				error = GetLastError();
			CloseHandle(file);
			if (!ok)
				DeleteFileW(writer->path.c_str());
			else
			{
				AppendCrashLog("[error] Crash minidump written next to the mod.\n");
				return;
			}
		}
		char note[100]{};
		std::snprintf(note, sizeof(note), "[warn] Crash minidump failed (win32 error 0x%08lX)\n", error);
		AppendCrashLog(note);
	}

	struct RtlOsVersionInfoW
	{
		ULONG dwOSVersionInfoSize;
		ULONG dwMajorVersion;
		ULONG dwMinorVersion;
		ULONG dwBuildNumber;
		ULONG dwPlatformId;
		WCHAR szCSDVersion[128];
	};


	int32_t ReadTdrDword(const wchar_t* valueName) noexcept
	{
		DWORD val = 0u;
		DWORD sz = sizeof(val);
		const LSTATUS st = RegGetValueW(
			HKEY_LOCAL_MACHINE,
			L"SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers",
			valueName,
			RRF_RT_REG_DWORD,
			nullptr,
			&val,
			&sz);
		return (st == ERROR_SUCCESS) ? static_cast<int32_t>(val) : -1;
	}

	std::string FormatWindowsVersion() noexcept
	{
		using RtlGetVersionFn = LONG(NTAPI*)(RtlOsVersionInfoW*);
		if (HMODULE ntdll = GetModuleHandleW(L"ntdll.dll"))
		{
			if (auto fn = reinterpret_cast<RtlGetVersionFn>(GetProcAddress(ntdll, "RtlGetVersion")))
			{
				RtlOsVersionInfoW vi{};
				vi.dwOSVersionInfoSize = sizeof(vi);
				if (fn(&vi) == 0)
					return std::format("Windows {}.{} (build {})", vi.dwMajorVersion, vi.dwMinorVersion, vi.dwBuildNumber);
			}
		}
		return "Windows (version unknown)";
	}

	std::string NarrowModuleName(HMODULE mod) noexcept
	{
		try
		{
			const std::wstring wide = EarlyLoader::ModulePathW(mod);
			if (wide.empty())
				return "<unknown>";
			const std::wstring_view fileName = EarlyLoader::detail::FileNameOf(wide);
			std::string utf8 = EarlyLoader::NarrowForCompare(std::wstring(fileName));
			return utf8.empty() ? "<unknown>" : utf8;
		}
		catch (...)
		{
			return "<unknown>";
		}
	}

	const char* ExceptionCodeName(DWORD code) noexcept
	{
		switch (code)
		{
		case EXCEPTION_ACCESS_VIOLATION: return "ACCESS_VIOLATION";
		case EXCEPTION_ILLEGAL_INSTRUCTION: return "ILLEGAL_INSTRUCTION";
		case EXCEPTION_INT_DIVIDE_BY_ZERO: return "INT_DIVIDE_BY_ZERO";
		case EXCEPTION_STACK_OVERFLOW: return "STACK_OVERFLOW";
		case EXCEPTION_PRIV_INSTRUCTION: return "PRIV_INSTRUCTION";
		case EXCEPTION_IN_PAGE_ERROR: return "IN_PAGE_ERROR";
		case 0xE06D7363u: return "CXX_EXCEPTION";
		default: return "EXCEPTION";
		}
	}

	void WriteLineLocked(std::ofstream& file, std::string_view level, std::string_view message) noexcept
	{
		try
		{
			SYSTEMTIME now{};
			GetLocalTime(&now);
			auto line = std::format("[{:02}:{:02}:{:02}.{:03}] [{}] {}\n", now.wHour, now.wMinute, now.wSecond,
				now.wMilliseconds, level, message);

			if (IsDebuggerPresent())
				OutputDebugStringA(line.c_str());

			if (file.is_open())
			{
				file.write(line.data(), static_cast<std::streamsize>(line.size()));
				file.flush();
			}
		}
		catch (...)
		{
		}
	}

	LONG WINAPI CrashLogFilter(EXCEPTION_POINTERS* ep) noexcept
	{
		if (gHandlingCrash.test_and_set(std::memory_order_acq_rel))
		{
			// Re-entered via a game handler that chained back to us after ReinstallCrashFilter():
			// forward once to the original pre-mod handler P0 so Steam/UE/other crash reporters still run.
			const auto first = gFirstPrevExceptionFilter.load(std::memory_order_acquire);
			const auto currentPrev = gPrevExceptionFilter.load(std::memory_order_acquire);
			if (first && first != CrashLogFilter && first != currentPrev &&
				!gChainedToFirstPrev.test_and_set(std::memory_order_acq_rel))
			{
				const LONG chained = first(ep);
				if (chained == EXCEPTION_CONTINUE_EXECUTION)
					gChainedToFirstPrev.clear(std::memory_order_release);
				return chained;
			}
			return EXCEPTION_CONTINUE_SEARCH;
		}
		WriteCrashMiniDump(ep);
		if (ep && ep->ExceptionRecord && gLoggingEnabled.load(std::memory_order_relaxed))
		{
			const auto* rec = ep->ExceptionRecord;
			HMODULE crashMod = nullptr;
			std::string modName = "<unknown>";
			uintptr_t rva = 0;
			if (GetModuleHandleExW(
				GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
				reinterpret_cast<LPCWSTR>(rec->ExceptionAddress), &crashMod) && crashMod)
			{
				modName = NarrowModuleName(crashMod);
				rva = reinterpret_cast<uintptr_t>(rec->ExceptionAddress) - reinterpret_cast<uintptr_t>(crashMod);
			}

			char msg[384]{};
			if (rec->ExceptionCode == EXCEPTION_ACCESS_VIOLATION && rec->NumberParameters >= 2)
			{
				const char* op = rec->ExceptionInformation[0] == 0 ? "read" : (rec->ExceptionInformation[0] == 1 ? "write" : "exec");
				std::snprintf(msg, sizeof(msg),
					"Unhandled exception %s (0x%08lX) at %s+0x%llX (%s addr 0x%llX, tid %lu)",
					ExceptionCodeName(rec->ExceptionCode), rec->ExceptionCode, modName.c_str(),
					static_cast<unsigned long long>(rva), op,
					static_cast<unsigned long long>(rec->ExceptionInformation[1]), GetCurrentThreadId());
			}
			else
			{
				std::snprintf(msg, sizeof(msg),
					"Unhandled exception %s (0x%08lX) at %s+0x%llX (tid %lu)",
					ExceptionCodeName(rec->ExceptionCode), rec->ExceptionCode, modName.c_str(),
					static_cast<unsigned long long>(rva), GetCurrentThreadId());
			}
			AppendCrashLog(msg);
			AppendCrashLog("\n");
		}
		const auto previous = gPrevExceptionFilter.load(std::memory_order_acquire);
		const LONG result = previous ? previous(ep) : EXCEPTION_CONTINUE_SEARCH;
		if (result == EXCEPTION_CONTINUE_EXECUTION)
		{
			gChainedToFirstPrev.clear(std::memory_order_release);
			gHandlingCrash.clear(std::memory_order_release);
		}
		return result;
	}

	// Immortal singleton: survives process shutdown so ~LogSession() can safely mirror "Session end".
	OptiLogMirror::Dispatcher* OptiMirror() noexcept
	{
		static OptiLogMirror::Dispatcher* const dispatcher = []() noexcept -> OptiLogMirror::Dispatcher* {
			auto* d = new (std::nothrow) OptiLogMirror::Dispatcher();
			if (!d)
				return nullptr;
			wchar_t flag[32]{};
			const DWORD len = GetEnvironmentVariableW(L"XEFG_OPTI_LOG_MIRROR", flag, static_cast<DWORD>(std::size(flag)));
			if (len > 0 && len < std::size(flag))
			{
				char narrow[32]{};
				for (DWORD i = 0; i < len; ++i)
					narrow[i] = flag[i] < 0x80 ? static_cast<char>(flag[i]) : '?';
				d->SetEnabled(OptiLogMirror::ParseEnvEnabled(std::string_view(narrow, len)));
			}
			return d;
		}();
		return dispatcher;
	}

	struct DlssgIdleRuntime
	{
		std::mutex mutex;
		dlssg_idle::State state{};
		PTP_TIMER timer = nullptr;
	};

	// Immortal singleton: avoids static-destructor order races with an in-flight threadpool timer callback.
	DlssgIdleRuntime& DlssgIdle()
	{
		static auto* rt = new DlssgIdleRuntime();
		return *rt;
	}

	VOID CALLBACK DlssgIdleTimerCallback(PTP_CALLBACK_INSTANCE, PVOID, PTP_TIMER) noexcept
	{
		if (Log::IsProcessShuttingDown())
			return;
		uint64_t checkpointS = 0u;
		{
			auto& rt = DlssgIdle();
			std::scoped_lock lock(rt.mutex);
			checkpointS = dlssg_idle::ClaimDueCheckpoint(rt.state, GetTickCount64());
			if (rt.timer && (rt.state.featureCreated || rt.state.hostActive || dlssg_idle::AllCheckpointsLogged(rt.state)))
				SetThreadpoolTimer(rt.timer, nullptr, 0, 0);
		}
		if (checkpointS != 0u)
			Log::Info("dlssg_idle {}", dlssg_idle::FormatJson(checkpointS, "timer"));
	}

	// waitCallbacks: only from NVSDK_NGX_D3D12_Shutdown, a normal call outside the loader lock. OptiScaler can
	// FreeLibrary this dll after Shutdown (switching FG providers), so a callback still queued then would run in
	// unmapped code. Never true on the DllMain / ~LogSession path.
	void StopDlssgIdleTimer(bool waitCallbacks) noexcept
	{
		PTP_TIMER timer = nullptr;
		{
			auto& rt = DlssgIdle();
			std::scoped_lock lock(rt.mutex);
			timer = rt.timer;
			rt.timer = nullptr;
			if (timer)
				SetThreadpoolTimer(timer, nullptr, 0, 0);
		}
		if (timer)
		{
			if (waitCallbacks)
				WaitForThreadpoolTimerCallbacks(timer, TRUE);
			CloseThreadpoolTimer(timer);
		}
	}

	bool ConsumeDlssgIdleExit(uint64_t& outSinceInitS) noexcept
	{
		StopDlssgIdleTimer(/*waitCallbacks=*/false);
		auto& rt = DlssgIdle();
		std::scoped_lock lock(rt.mutex);
		if (!dlssg_idle::ShouldLogAtExit(rt.state))
			return false;
		rt.state.exitLogged = true;
		outSinceInitS = dlssg_idle::ElapsedSeconds(rt.state, GetTickCount64());
		return true;
	}

	struct LogSession
	{
		std::mutex mutex;
		std::ofstream file;
		std::filesystem::path sessionMarkerPath;

		LogSession()
		{
			// Crash reporters and web helpers beside the game's exe can load this DLL too. They write nothing: no log,
			// no marker, so the game's log header and its unclean-exit detection survive them.
			if (EarlyLoader::IsCurrentProcessHelper())
			{
				gLoggingEnabled.store(false, std::memory_order_release);
				return;
			}

			const auto& resolved = CachedResolvedLogDir();
			if (resolved.choice == log_dir::Choice::Off)
			{
				gLoggingEnabled.store(false, std::memory_order_release);
				return;
			}
			const auto& logPath = resolved.logPath;
			const auto& markerPath = resolved.sessionPath;
			wchar_t flag[8]{};
			const DWORD len = GetEnvironmentVariableW(L"XEFG_EARLY_LOG_INITIALIZED", flag, 8);
			const bool appended = (len > 0 && len < 8 && flag[0] == L'1');
			if (appended)
				SetEnvironmentVariableW(L"XEFG_EARLY_LOG_INITIALIZED", nullptr);

			// Previous-session unclean exit detection (0% gameplay overhead: 1 read/write on DLL init, 1 delete on clean
			// exit). A marker whose process is still running belongs to that process (the game, seen from some other
			// program loading this DLL): it is not an unclean exit, and neither the marker nor the log is ours to reset.
			const DWORD selfPid = GetCurrentProcessId();
			const auto marker = EarlyLoader::ReadSessionMarker(markerPath);
			const auto decision = EarlyLoader::DecideSession(marker.pid, EarlyLoader::IsMarkerOwnerAlive(marker),
				selfPid, appended);
			if (decision.truncateLog)
				log_dir::StartLog(logPath);
			file.open(logPath, std::ios::app);
			SetEnvironmentVariableW(L"XEFG_LOG_SESSION_OPEN", L"1");
			const std::string previousUnclean = decision.reportPreviousUnclean ? marker.line : std::string();
			gPreviousSessionUnclean.store(!previousUnclean.empty(), std::memory_order_release);

			const std::string exeName = NarrowModuleName(nullptr);
			const std::string modName = EarlyLoader::PathToUtf8(ThisModulePath().filename());
			if (decision.takeMarker)
			{
				sessionMarkerPath = markerPath;
				std::ofstream markerOut(sessionMarkerPath, std::ios::trunc);
				if (markerOut.is_open())
				{
					markerOut << "pid=" << selfPid << " exe=" << exeName
						<< " build=" << __DATE__ << " " << __TIME__ << "\n";
				}
			}

			if (gLoggingEnabled.load(std::memory_order_relaxed))
			{
				const bool isFallback = (resolved.choice == log_dir::Choice::Fallback);
				WriteLineLocked(file, "info", std::format("log_dir {}",
					log_dir::FormatLogDirJson(isFallback, EarlyLoader::PathToUtf8(logPath))));
				WriteLineLocked(file, "info", std::format(
					"Session: build {} {}, pid {}, exe {}, module {}, {}",
					__DATE__, __TIME__, GetCurrentProcessId(), exeName, modName, FormatWindowsVersion()));
				if (!WineCompat::IsWineOrProton())
				{
					const int32_t tdrLevel = ReadTdrDword(L"TdrLevel");
					const int32_t tdrDelay = ReadTdrDword(L"TdrDelay");
					const int32_t tdrDdiDelay = ReadTdrDword(L"TdrDdiDelay");
					WriteLineLocked(file, "info", Vkd3dInteropPolicy::FormatTdrLog(tdrLevel, tdrDelay, tdrDdiDelay));
					if (const char* tdrWarn = Vkd3dInteropPolicy::DescribeTdrLevelWarning(tdrLevel))
						WriteLineLocked(file, "warn", tdrWarn);
				}
				if (!previousUnclean.empty())
				{
					WriteLineLocked(file, "warn", std::format(
						"Previous session ended uncleanly (no clean exit): {}", previousUnclean));
				}
			}

			// Windows cannot atomically remove a filter from a chain owned by other DLLs.
			// Keep this callback mapped if another component saves it as its predecessor.
			HMODULE pinned{};
			if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
				reinterpret_cast<LPCWSTR>(&CrashLogFilter), &pinned))
			{
				gCrashLogPath = new std::filesystem::path(logPath);
				const auto prev = SetUnhandledExceptionFilter(CrashLogFilter);
				if (prev && prev != CrashLogFilter)
				{
					gFirstPrevExceptionFilter.store(prev, std::memory_order_release);
					gPrevExceptionFilter.store(prev, std::memory_order_release);
				}
			}
			if (Log::CrashMiniDumpRequestedByEnvironment())
			{
				Log::SetCrashMiniDumpEnabled(true);
				if (gLoggingEnabled.load(std::memory_order_relaxed))
				{
					const auto* writer = gCrashDumpWriter.load(std::memory_order_acquire);
					if (writer && writer->write)
						WriteLineLocked(file, "info", std::format("Crash minidump enabled via env (target: {}, dbghelp: ready)", EarlyLoader::PathToUtf8(writer->path.filename())));
					else
						WriteLineLocked(file, "warn", "Crash minidump enabled via env, but System32 dbghelp.dll MiniDumpWriteDump could not be loaded");
				}
			}
			gSessionReady.store(true, std::memory_order_release);
		}

		~LogSession()
		{
			xefg_cuda::NotifyCleanExit();
			xefg_dp4a_perf::NotifyCleanExit();
			// Only our own marker: another process may have taken it over since (it found ours gone, or never had it)
			if (!sessionMarkerPath.empty() &&
				EarlyLoader::ShouldDeleteMarkerAtExit(EarlyLoader::ReadSessionMarker(sessionMarkerPath).pid,
					GetCurrentProcessId()))
				DeleteFileW(sessionMarkerPath.c_str());
			BridgeFaultTest::Shutdown(/*waitCallbacks=*/false);
			QueueHooks::ShutdownOverlap(/*waitThread=*/false);
			uint64_t idleExitS = 0u;
			const bool logIdleExit = ConsumeDlssgIdleExit(idleExitS);
			if (gLoggingEnabled.load(std::memory_order_relaxed))
			{
				// Not mirrored: this runs during static destruction / DLL detach, when OptiScaler (and the logger behind
				// api->Log) may already be gone
				std::scoped_lock lock(mutex);
				if (logIdleExit)
					WriteLineLocked(file, "info", std::format("dlssg_idle {}", dlssg_idle::FormatJson(idleExitS, "exit")));
				WriteLineLocked(file, "info", "Session end (clean exit)");
			}
		}
	};

	LogSession& Session()
	{
		static LogSession session;
		return session;
	}
} // namespace

void Log::SetEnabled(bool enabled) noexcept
{
	gLoggingEnabled.store(enabled, std::memory_order_release);
}

bool Log::IsEnabled() noexcept
{
	return gLoggingEnabled.load(std::memory_order_relaxed);
}

void Log::DriverEventsBefore() noexcept
{
	static std::atomic_flag asked = ATOMIC_FLAG_INIT;
	if (!Log::IsEnabled() || Log::IsProcessShuttingDown() || asked.test_and_set(std::memory_order_acq_rel))
		return;
	// The dll stays where it is for as long as the thread has to do with it, and longer
	HMODULE self = nullptr;
	if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN, reinterpret_cast<LPCWSTR>(&Log::DriverEventsNow), &self))
		return;
	const auto look = [](PTP_CALLBACK_INSTANCE, void*) {
		const std::vector<std::string> lines = DriverEvents::Recent(DriverEvents::kBefore);
		if (lines.empty())
			return;
		Log::Warn("Windows' log has messages of the graphics driver from the last 30 minutes, newest first. The game before this one may have ended by it:");
		for (const std::string& line : lines)
			Log::Warn("  {}", line);
	};
	TrySubmitThreadpoolCallback(look, nullptr, nullptr);
}

void Log::DriverEventsNow() noexcept
{
	static std::atomic_flag asked = ATOMIC_FLAG_INIT;
	if (!Log::IsEnabled() || Log::IsProcessShuttingDown() || asked.test_and_set(std::memory_order_acq_rel))
		return;
	for (const std::string& line : DriverEvents::Recent(DriverEvents::kJustNow))
		Log::Error("Windows' log, graphics driver: {}", line);
}

void Log::NotifyDlssgIdleInit() noexcept
{
	if (Log::IsProcessShuttingDown())
		return;
	auto& rt = DlssgIdle();
	std::scoped_lock lock(rt.mutex);
	if (!rt.state.initSeen)
	{
		rt.state.initSeen = true;
		rt.state.initMs = GetTickCount64();
	}
	if (rt.state.featureCreated || rt.state.hostActive || dlssg_idle::AllCheckpointsLogged(rt.state))
		return;
	if (!rt.timer)
	{
		rt.timer = CreateThreadpoolTimer(&DlssgIdleTimerCallback, nullptr, nullptr);
		if (rt.timer)
		{
			constexpr DWORD kDlssgIdlePeriodMs = 10000u;
			ULARGE_INTEGER due{};
			due.QuadPart = static_cast<ULONGLONG>(-static_cast<LONGLONG>(kDlssgIdlePeriodMs) * 10000LL);
			FILETIME ft{};
			ft.dwLowDateTime = due.LowPart;
			ft.dwHighDateTime = due.HighPart;
			SetThreadpoolTimer(rt.timer, &ft, kDlssgIdlePeriodMs, 250u);
		}
	}
}

void Log::NotifyDlssgIdleFeatureCreated() noexcept
{
	auto& rt = DlssgIdle();
	std::scoped_lock lock(rt.mutex);
	rt.state.featureCreated = true;
	if (rt.timer)
		SetThreadpoolTimer(rt.timer, nullptr, 0, 0);
}

void Log::NotifyDlssgIdleHostActive() noexcept
{
	auto& rt = DlssgIdle();
	std::scoped_lock lock(rt.mutex);
	rt.state.hostActive = true;
	if (rt.timer)
		SetThreadpoolTimer(rt.timer, nullptr, 0, 0);
}

void Log::ShutdownDlssgIdleTimer() noexcept
{
	StopDlssgIdleTimer(/*waitCallbacks=*/true);
}

bool Log::PreviousSessionUnclean() noexcept
{
	return gPreviousSessionUnclean.load(std::memory_order_acquire);
}

bool Log::CrashMiniDumpRequestedByEnvironment() noexcept
{
	wchar_t flag[16]{};
	const DWORD len = GetEnvironmentVariableW(L"XEFG_CRASH_MINIDUMP", flag, static_cast<DWORD>(std::size(flag)));
	return len > 0 && len < std::size(flag) &&
		(_wcsicmp(flag, L"1") == 0 || _wcsicmp(flag, L"on") == 0 ||
		 _wcsicmp(flag, L"true") == 0 || _wcsicmp(flag, L"yes") == 0);
}

void Log::SetCrashMiniDumpEnabled(bool enabled) noexcept
{
	const CrashDumpWriter* writer = nullptr;
	if (enabled)
	{
		try
		{
			// These objects must survive shutdown while the process filter can still run.
			static const auto* sWriter = new CrashDumpWriter;
			writer = sWriter;
			gCrashDumpWriter.store(writer, std::memory_order_release);
		}
		catch (...)
		{
		}
	}
	const bool wasEnabled = gCrashMiniDumpEnabled.exchange(enabled, std::memory_order_acq_rel);
	if (enabled && gSessionReady.load(std::memory_order_acquire))
	{
		ReinstallCrashFilter();
		if (!wasEnabled)
		{
			if (writer && writer->write)
				Log::Info("Crash minidump enabled (target: {}, dbghelp: ready)", Log::PathToUtf8(writer->path.filename()));
			else
				Log::Warn("Crash minidump enabled, but System32 dbghelp.dll MiniDumpWriteDump could not be loaded");
		}
	}
}

void Log::ReinstallCrashFilter() noexcept
{
	const bool loggingOn = gLoggingEnabled.load(std::memory_order_acquire);
	const bool dumpOn = gCrashMiniDumpEnabled.load(std::memory_order_acquire);
	if (!loggingOn && !dumpOn)
		return;
	if (!gSessionReady.load(std::memory_order_acquire))
		return;
	static const bool pinned = []() noexcept {
		HMODULE mod = nullptr;
		return GetModuleHandleExW(
			GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
			reinterpret_cast<LPCWSTR>(&CrashLogFilter), &mod) != 0;
	}();
	if (!pinned)
		return;
	const auto prev = SetUnhandledExceptionFilter(CrashLogFilter);
	if (prev && prev != CrashLogFilter)
	{
		gPrevExceptionFilter.store(prev, std::memory_order_release);
		static std::atomic_flag sLoggedRearm = ATOMIC_FLAG_INIT;
		if (gSessionReady.load(std::memory_order_acquire) && !sLoggedRearm.test_and_set(std::memory_order_acq_rel))
			Log::Info("Crash exception filter re-armed ahead of game handler (chained)");
	}
}

const char* Log::DeviceRemovedName(uint32_t hresult) noexcept
{
	switch (static_cast<HRESULT>(hresult))
	{
	case DXGI_ERROR_DEVICE_HUNG: return "DXGI_ERROR_DEVICE_HUNG";
	case DXGI_ERROR_DEVICE_REMOVED: return "DXGI_ERROR_DEVICE_REMOVED";
	case DXGI_ERROR_DEVICE_RESET: return "DXGI_ERROR_DEVICE_RESET";
	case DXGI_ERROR_DRIVER_INTERNAL_ERROR: return "DXGI_ERROR_DRIVER_INTERNAL_ERROR";
	case DXGI_ERROR_INVALID_CALL: return "DXGI_ERROR_INVALID_CALL";
	default: return "HRESULT";
	}
}

void Log::WarnForeignFgMods(bool isVulkan, bool usingExternalVulkanProvider, uint32_t adapterVendorId) noexcept
{
	static std::atomic_flag scanned = ATOMIC_FLAG_INIT;
	if (scanned.test_and_set(std::memory_order_acq_rel))
		return;
	DriverEventsBefore();

	try
	{
		std::vector<HMODULE> modules(1024);
		DWORD needed = 0;
		if (!EnumProcessModules(GetCurrentProcess(), modules.data(),
			static_cast<DWORD>(modules.size() * sizeof(HMODULE)), &needed))
			return;

		modules.resize(std::min<size_t>(modules.size(), needed / sizeof(HMODULE)));
		HMODULE self = nullptr;
		GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
			reinterpret_cast<LPCWSTR>(&Log::WarnForeignFgMods), &self);

		auto toLower = [](std::wstring s) {
			for (wchar_t& c : s)
				c = static_cast<wchar_t>(std::towlower(c));
			return s;
		};

		std::string runtimeVersions;

		for (HMODULE mod : modules)
		{
			if (!mod || mod == self)
				continue;

			const std::filesystem::path p = ModulePath(mod);
			if (p.empty())
				continue;

			const auto filename = p.filename().u8string();
			const std::string displayName(filename.begin(), filename.end());
			const std::wstring name = toLower(p.filename().wstring());
			if (name == L"sl.dlss_g.dll" || name == L"sl.interposer.dll" ||
				name == L"nvngx_dlssg.dll" || name == L"libxess_fg.dll")
			{
				if (!runtimeVersions.empty())
					runtimeVersions += ", ";
				runtimeVersions += displayName + "=" + PeVersion::QueryModuleFileVersionString(mod);
			}

			const char* kind = nullptr;

			if (name.ends_with(L".addon64") &&
				(name.find(L"mfgunlock") != std::wstring::npos || name.find(L"mfg_unlock") != std::wstring::npos))
				kind = "reshade_fg_addon";
			else if (name.find(L"dlssg-transfusion") != std::wstring::npos ||
				name.find(L"rtx-encore") != std::wstring::npos || name.find(L"rtx_encore") != std::wstring::npos)
				kind = "rtx_encore";
			else if (name.find(L"mfgunlocker") != std::wstring::npos)
			{
				if (!(isVulkan && usingExternalVulkanProvider))
					kind = "mfg_unlocker";
			}
			else if (name.find(L"dlssg_to_fsr3") != std::wstring::npos)
				kind = "dlssg_to_fsr3";
			else if (name.find(L"sm86_backend") != std::wstring::npos || name.find(L"dlssg_sm86") != std::wstring::npos)
				kind = "dlssg_sm86";
			else if (name.find(L"dlssg_to_xefg_intel_is_better") != std::wstring::npos)
				kind = "duplicate_xefg_mod";
			else if (name == L"d4r.asi" || (name == L"nvngx.dll" && toLower(p.parent_path().filename().wstring()) == L"d4r"))
			{
				// No other frame generation at the same time: OptiScaler asks the one in FGNvngxReplacement, and that is this mod here
				Info("d4r is in the game ({}, PE FileVersion={}): its DLSS and ray reconstruction run beside this mod, which makes the frames. Both put work on the graphics card, so a report says that it was there",
					displayName, PeVersion::QueryModuleFileVersionString(mod));
				continue;
			}
			else if (name == L"otterrr.asi")
			{
				Info("OtterRR is in the game ({}, PE FileVersion={}): its ray reconstruction runs beside this mod, which makes the frames. This mod's own ways of ray reconstruction are best left off then. Both put work on the graphics card, so a report says that it was there",
					displayName, PeVersion::QueryModuleFileVersionString(mod));
				continue;
			}
			else if (name.find(L"rtsshooks") != std::wstring::npos)
			{
				const uint32_t resolvedVendor = (adapterVendorId != 0u)
					? adapterVendorId
					: Plugin::gpuVendorId.load(std::memory_order_relaxed);
				const bool amdDllLoaded = (GetModuleHandleW(L"amdxc64.dll") != nullptr ||
					GetModuleHandleW(L"amdvlk64.dll") != nullptr);
				if (RealVendorPolicy::ShouldWarnRtssOnAmd(resolvedVendor, amdDllLoaded))
				{
					Warn("overlay_warning: {} detected on AMD GPU (vendor=0x{:04X}) — RTSS overlay hooks can cause XeFG crashes in some titles (e.g. Crimson Desert); disable RTSS overlay for this game if unstable",
						displayName, resolvedVendor);
				}
				else
					Warn("overlay_warning: {} is in the game: RTSS can hold generated frames back (stutter, fewer real frames)", displayName);
				continue;
			}

			if (kind)
			{
				Warn("foreign_fg_mod detected: {} ({}, PE FileVersion={}) — running two frame generation mods together can cause hook conflicts or prevent frame generation",
					displayName, kind, PeVersion::QueryModuleFileVersionString(mod));
			}
		}

		if (!runtimeVersions.empty())
			Info("Runtime DLL PE versions: {}", runtimeVersions);
	}
	catch (...)
	{
	}
}

bool Log::EnableDred() noexcept
{
	static std::atomic_bool sEnabled{ false };
	if (sEnabled.load(std::memory_order_acquire))
		return true;

	try
	{
		HMODULE d3d12 = GetModuleHandleW(L"d3d12.dll");
		if (!d3d12)
			d3d12 = LoadLibraryW(L"d3d12.dll");
		if (!d3d12)
			return false;

		using GetDebugIfaceFn = HRESULT(WINAPI*)(REFIID, void**);
		auto getDebugIface = reinterpret_cast<GetDebugIfaceFn>(GetProcAddress(d3d12, "D3D12GetDebugInterface"));
		if (!getDebugIface)
			return false;

		Microsoft::WRL::ComPtr<ID3D12DeviceRemovedExtendedDataSettings1> dred1;
		if (SUCCEEDED(getDebugIface(IID_PPV_ARGS(&dred1))) && dred1)
		{
			dred1->SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
			dred1->SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
			dred1->SetBreadcrumbContextEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
			gDredEnabled.store(true, std::memory_order_release);
			if (!sEnabled.exchange(true, std::memory_order_acq_rel))
				Info("DRED crash diagnostics enabled (AutoBreadcrumbs + PageFault + Context forced on)");
			return true;
		}

		Microsoft::WRL::ComPtr<ID3D12DeviceRemovedExtendedDataSettings> dred0;
		if (SUCCEEDED(getDebugIface(IID_PPV_ARGS(&dred0))) && dred0)
		{
			dred0->SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
			dred0->SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
			gDredEnabled.store(true, std::memory_order_release);
			if (!sEnabled.exchange(true, std::memory_order_acq_rel))
				Info("DRED crash diagnostics enabled (AutoBreadcrumbs + PageFault forced on)");
			return true;
		}
	}
	catch (...)
	{
	}
	return false;
}

bool Log::IsDredEnabled() noexcept
{
	return gDredEnabled.load(std::memory_order_acquire);
}

Log::ScopedDredEvent::ScopedDredEvent(ID3D12GraphicsCommandList* cmdList, const wchar_t* label) noexcept
{
	if (!cmdList || !label || !gDredEnabled.load(std::memory_order_relaxed))
		return;
	const size_t chars = std::wcslen(label);
	if (chars == 0)
		return;
	cmdList_ = cmdList;
	// PIX_EVENT_UNICODE_VERSION = 0: D3D12 DRED captures UTF-16 event strings in BreadcrumbContexts.
	cmdList_->BeginEvent(0u, label, static_cast<UINT>((chars + 1u) * sizeof(wchar_t)));
}

Log::ScopedDredEvent::~ScopedDredEvent() noexcept
{
	if (cmdList_)
		cmdList_->EndEvent();
}

namespace
{
	const char* DredBreadcrumbOpName(D3D12_AUTO_BREADCRUMB_OP op) noexcept
	{
		switch (op)
		{
		case D3D12_AUTO_BREADCRUMB_OP_SETMARKER: return "SetMarker";
		case D3D12_AUTO_BREADCRUMB_OP_BEGINEVENT: return "BeginEvent";
		case D3D12_AUTO_BREADCRUMB_OP_ENDEVENT: return "EndEvent";
		case D3D12_AUTO_BREADCRUMB_OP_DRAWINSTANCED: return "DrawInstanced";
		case D3D12_AUTO_BREADCRUMB_OP_DRAWINDEXEDINSTANCED: return "DrawIndexed";
		case D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT: return "ExecuteIndirect";
		case D3D12_AUTO_BREADCRUMB_OP_DISPATCH: return "Dispatch";
		case D3D12_AUTO_BREADCRUMB_OP_COPYBUFFERREGION: return "CopyBufferRegion";
		case D3D12_AUTO_BREADCRUMB_OP_COPYTEXTUREREGION: return "CopyTextureRegion";
		case D3D12_AUTO_BREADCRUMB_OP_COPYRESOURCE: return "CopyResource";
		case D3D12_AUTO_BREADCRUMB_OP_COPYTILES: return "CopyTiles";
		case D3D12_AUTO_BREADCRUMB_OP_RESOLVESUBRESOURCE: return "ResolveSubresource";
		case D3D12_AUTO_BREADCRUMB_OP_CLEARRENDERTARGETVIEW: return "ClearRTV";
		case D3D12_AUTO_BREADCRUMB_OP_CLEARUNORDEREDACCESSVIEW: return "ClearUAV";
		case D3D12_AUTO_BREADCRUMB_OP_CLEARDEPTHSTENCILVIEW: return "ClearDSV";
		case D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER: return "ResourceBarrier";
		case D3D12_AUTO_BREADCRUMB_OP_EXECUTEBUNDLE: return "ExecuteBundle";
		case D3D12_AUTO_BREADCRUMB_OP_PRESENT: return "Present";
		case D3D12_AUTO_BREADCRUMB_OP_RESOLVEQUERYDATA: return "ResolveQueryData";
		case D3D12_AUTO_BREADCRUMB_OP_BEGINSUBMISSION: return "BeginSubmission";
		case D3D12_AUTO_BREADCRUMB_OP_ENDSUBMISSION: return "EndSubmission";
		case D3D12_AUTO_BREADCRUMB_OP_BUILDRAYTRACINGACCELERATIONSTRUCTURE: return "BuildRTAS";
		case D3D12_AUTO_BREADCRUMB_OP_DISPATCHRAYS: return "DispatchRays";
		default: return nullptr;
		}
	}

	bool IsProcessShuttingDownImpl() noexcept
	{
		using RtlDllShutdownInProgressFn = BOOLEAN(NTAPI*)();
		static const auto fn = []() noexcept -> RtlDllShutdownInProgressFn {
			HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
			return ntdll
				? reinterpret_cast<RtlDllShutdownInProgressFn>(GetProcAddress(ntdll, "RtlDllShutdownInProgress"))
				: nullptr;
		}();
		return fn && fn() != 0;
	}

	struct DredWatchdogState
	{
		Microsoft::WRL::ComPtr<ID3D12Device> device;
		Microsoft::WRL::ComPtr<ID3D12Fence> fence;
		HANDLE eventHandle = nullptr;
		HANDLE waitHandle = nullptr;
		std::atomic_bool cancelled{ false };
	};

	void CALLBACK DredWatchdogCallback(PVOID parameter, BOOLEAN timerOrWaitFired) noexcept
	{
		try
		{
			auto* state = static_cast<DredWatchdogState*>(parameter);
			if (!state || timerOrWaitFired || state->cancelled.load(std::memory_order_acquire) || !state->device)
				return;
			const HRESULT removed = state->device->GetDeviceRemovedReason();
			if (SUCCEEDED(removed))
				return;
			Log::Error("D3D12 device removed detected by watchdog: {} ({:#010x})",
				Log::DeviceRemovedName(static_cast<uint32_t>(removed)),
				static_cast<uint32_t>(removed));
			Log::DumpDred(state->device.Get());
			Log::WriteDiagnosticMiniDump("dred");
		}
		catch (...)
		{
		}
	}
} // namespace

void Log::WriteDiagnosticMiniDump(const char* tag) noexcept
{
	if (!gCrashMiniDumpEnabled.load(std::memory_order_acquire) || IsProcessShuttingDownImpl())
		return;
	std::atomic_flag& attemptFlag = (tag && std::strcmp(tag, "dred") == 0)
		? gDredDumpAttempted
		: ((tag && std::strcmp(tag, "hang") == 0) ? gHangDumpAttempted : gOtherDiagDumpAttempted);
	if (attemptFlag.test_and_set(std::memory_order_acq_rel))
		return;
	const auto* writer = gCrashDumpWriter.load(std::memory_order_acquire);
	if (!writer || !writer->write)
	{
		Log::Warn("Diagnostic minidump unavailable: MiniDumpWriteDump was not loaded");
		return;
	}
	try
	{
		std::string safeTag;
		if (tag)
		{
			for (const char* p = tag; *p && safeTag.size() < 24; ++p)
			{
				const unsigned char c = static_cast<unsigned char>(*p);
				if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_')
					safeTag.push_back(static_cast<char>(c));
			}
		}
		if (safeTag.empty())
			safeTag = "diag";
		std::wstring wtag(safeTag.begin(), safeTag.end());
		const auto outPath = writer->dir / (L"dlssg_to_xefg_" + wtag + L"_" + std::to_wstring(writer->pid) + L".dmp");
		HANDLE file = CreateFileW(outPath.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
		DWORD error{};
		if (file == INVALID_HANDLE_VALUE)
		{
			error = GetLastError();
		}
		else
		{
			const BOOL ok = writer->write(GetCurrentProcess(), writer->pid, file, kMiniDumpType, nullptr, nullptr, nullptr);
			if (!ok)
				error = GetLastError();
			CloseHandle(file);
			if (!ok)
				DeleteFileW(outPath.c_str());
			else
			{
				Log::Error("Diagnostic minidump ({}) written next to the mod: {}", safeTag, Log::PathToUtf8(outPath.filename()));
				return;
			}
		}
		Log::Warn("Diagnostic minidump ({}) failed (win32 error 0x{:08X})", safeTag, static_cast<unsigned long>(error));
	}
	catch (...)
	{
	}
}

Log::DredWatchdog::DredWatchdog(ID3D12Device* device) noexcept
{
	Arm(device);
}

Log::DredWatchdog::~DredWatchdog() noexcept
{
	Disarm();
}

Log::DredWatchdog::DredWatchdog(DredWatchdog&& other) noexcept
	: state_(other.state_)
{
	other.state_ = nullptr;
}

Log::DredWatchdog& Log::DredWatchdog::operator=(DredWatchdog&& other) noexcept
{
	if (this != &other)
	{
		Disarm();
		state_ = other.state_;
		other.state_ = nullptr;
	}
	return *this;
}

void Log::DredWatchdog::Arm(ID3D12Device* device) noexcept
{
	Disarm();
	if (!device)
		return;

	try
	{
		const HRESULT alreadyRemoved = device->GetDeviceRemovedReason();
		if (FAILED(alreadyRemoved))
		{
			Log::Error("D3D12 device already removed while arming watchdog: {} ({:#010x})",
				Log::DeviceRemovedName(static_cast<uint32_t>(alreadyRemoved)),
				static_cast<uint32_t>(alreadyRemoved));
			Log::DumpDred(device);
			return;
		}

		// Pin this DLL so the threadpool callback code cannot be unmapped while a wait is registered.
		static const bool pinned = []() noexcept {
			HMODULE mod = nullptr;
			return GetModuleHandleExW(
				GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
				reinterpret_cast<LPCWSTR>(&DredWatchdogCallback), &mod) != 0;
		}();
		if (!pinned)
			return;

		auto state = std::make_unique<DredWatchdogState>();
		state->device = device;
		if (FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&state->fence))) || !state->fence)
			return;

		state->eventHandle = CreateEventW(nullptr, TRUE, FALSE, nullptr);
		if (!state->eventHandle)
			return;

		// Per D3D12 spec, device removal (TDR) immediately signals all pending fence completion events.
		if (FAILED(state->fence->SetEventOnCompletion(UINT64_MAX, state->eventHandle)))
		{
			CloseHandle(state->eventHandle);
			state->eventHandle = nullptr;
			return;
		}

		if (!RegisterWaitForSingleObject(&state->waitHandle, state->eventHandle, DredWatchdogCallback,
			state.get(), INFINITE, WT_EXECUTEONLYONCE))
		{
			CloseHandle(state->eventHandle);
			state->eventHandle = nullptr;
			return;
		}

		state_ = state.release();
		Log::Info("D3D12 device-removed DRED watchdog armed");
	}
	catch (...)
	{
	}
}

void Log::DredWatchdog::Disarm() noexcept
{
	auto* state = static_cast<DredWatchdogState*>(state_);
	if (!state)
		return;
	state_ = nullptr;
	state->cancelled.store(true, std::memory_order_release);

	// Never block on UnregisterWaitEx during DLL_PROCESS_DETACH / process shutdown (loader lock).
	if (IsProcessShuttingDownImpl())
		return;

	if (state->waitHandle)
	{
		UnregisterWaitEx(state->waitHandle, INVALID_HANDLE_VALUE);
		state->waitHandle = nullptr;
	}
	if (state->eventHandle)
	{
		CloseHandle(state->eventHandle);
		state->eventHandle = nullptr;
	}
	delete state;
}

void Log::DumpDred(ID3D12Device* device) noexcept
{
	static std::atomic<uintptr_t> sDumpedDevice{ 0 };
	if (!device || SUCCEEDED(device->GetDeviceRemovedReason()))
		return;
	const auto devKey = reinterpret_cast<uintptr_t>(device);
	uintptr_t prev = sDumpedDevice.load(std::memory_order_acquire);
	if (prev == devKey)
		return;
	if (!sDumpedDevice.compare_exchange_strong(prev, devKey, std::memory_order_acq_rel))
		return;
	DriverEventsNow();

	try
	{
		auto formatObjName = [](const wchar_t* w, const char* a) -> std::string {
			if (a && *a)
				return std::string(a);
			if (w && *w)
			{
				const int needed = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
				if (needed > 1)
				{
					std::string out(static_cast<size_t>(needed - 1), '\0');
					WideCharToMultiByte(CP_UTF8, 0, w, -1, out.data(), needed, nullptr, nullptr);
					return out;
				}
			}
			return "(unnamed)";
		};

		Microsoft::WRL::ComPtr<ID3D12DeviceRemovedExtendedData1> dred1;
		if (SUCCEEDED(device->QueryInterface(IID_PPV_ARGS(&dred1))) && dred1)
		{
			D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT1 crumbs{};
			if (SUCCEEDED(dred1->GetAutoBreadcrumbsOutput1(&crumbs)))
			{
				int shown = 0;
				for (auto* n = crumbs.pHeadAutoBreadcrumbNode; n != nullptr && shown < 24; n = n->pNext)
				{
					const UINT last = n->pLastBreadcrumbValue ? *n->pLastBreadcrumbValue : 0u;
					if (last >= n->BreadcrumbCount)
						continue;
					++shown;
					std::string ops;
					const UINT start = (last > 3u) ? (last - 3u) : 0u;
					const UINT end = std::min<UINT>(n->BreadcrumbCount, last + 4u);
					if (n->pCommandHistory)
					{
						for (UINT i = start; i < end; ++i)
						{
							if (i == last) ops += '[';
							const auto op = n->pCommandHistory[i];
							if (const char* name = DredBreadcrumbOpName(op))
								ops += name;
							else
								ops += std::to_string(static_cast<int>(op));
							ops += (i == last) ? "] " : " ";
						}
					}
					std::string ctxSuffix;
					if (n->BreadcrumbContextsCount > 0 && n->pBreadcrumbContexts)
					{
						std::vector<DredAttribution::ContextEntry> entries;
						entries.reserve(n->BreadcrumbContextsCount);
						const wchar_t* bestCtx = nullptr;
						UINT bestIdx = 0;
						for (UINT c = 0; c < n->BreadcrumbContextsCount; ++c)
						{
							const auto& ctx = n->pBreadcrumbContexts[c];
							entries.push_back({ ctx.BreadcrumbIndex, ctx.pContextString, nullptr });
							if (ctx.pContextString && ctx.BreadcrumbIndex <= last &&
								(!bestCtx || ctx.BreadcrumbIndex >= bestIdx))
							{
								bestCtx = ctx.pContextString;
								bestIdx = ctx.BreadcrumbIndex;
							}
						}
						const auto attr = DredAttribution::Classify(
							last, n->BreadcrumbCount, entries.data(), entries.size());
						if (attr.hasXefgSpan)
						{
							ctxSuffix += std::format("; where={} xefg=[{}..{}]",
								DredAttribution::LocationName(attr.location), attr.xefgBegin, attr.xefgEnd);
							if (attr.activeStageW)
								ctxSuffix += std::format(" stage='{}'@{}", formatObjName(attr.activeStageW, nullptr), attr.activeStageIndex);
						}
						if (bestCtx)
							ctxSuffix += std::format("; ctx='{}'@{}", formatObjName(bestCtx, nullptr), bestIdx);
						std::string ctxList;
						const UINT maxList = std::min<UINT>(n->BreadcrumbContextsCount, 8u);
						for (UINT c = 0; c < maxList; ++c)
						{
							const auto& ctx = n->pBreadcrumbContexts[c];
							if (!ctx.pContextString)
								continue;
							if (!ctxList.empty())
								ctxList += ", ";
							ctxList += std::format("{}:'{}'", ctx.BreadcrumbIndex, formatObjName(ctx.pContextString, nullptr));
						}
						if (!ctxList.empty())
							ctxSuffix += std::format("; contexts({}): [{}]", n->BreadcrumbContextsCount, ctxList);
					}
					else if (shown <= 2)
					{
						ctxSuffix += "; contexts=0";
					}
					Error("DRED unfinished list '{}' on queue '{}': {}/{} ops done; ops {}{}",
						formatObjName(n->pCommandListDebugNameW, n->pCommandListDebugNameA),
						formatObjName(n->pCommandQueueDebugNameW, n->pCommandQueueDebugNameA),
						last, n->BreadcrumbCount, ops, ctxSuffix);
				}
				if (shown == 0)
					Info("DRED: every recorded command list had finished");
			}
			else
			{
				Info("DRED: no breadcrumbs (enable 'Force DRED crash diagnostics (DX12)' in OptiScaler menu or set XEFG_FORCE_DRED=1 and restart)");
			}

			D3D12_DRED_PAGE_FAULT_OUTPUT1 fault{};
			if (SUCCEEDED(dred1->GetPageFaultAllocationOutput1(&fault)) && fault.PageFaultVA != 0)
			{
				std::string existing, freed;
				// Both lists only hold allocations whose range covered the faulting VA
				for (auto* a = fault.pHeadExistingAllocationNode; a != nullptr && existing.size() < 1200; a = a->pNext)
					existing += formatObjName(a->ObjectNameW, a->ObjectNameA) + std::format(" (type {}); ", static_cast<int>(a->AllocationType));
				for (auto* a = fault.pHeadRecentFreedAllocationNode; a != nullptr && freed.size() < 1200; a = a->pNext)
					freed += formatObjName(a->ObjectNameW, a->ObjectNameA) + std::format(" (type {}); ", static_cast<int>(a->AllocationType));
				Error("DRED page fault VA={:#018x}; existing: [{}] recently freed: [{}]",
					static_cast<uint64_t>(fault.PageFaultVA), existing, freed);
			}
			return;
		}

		Microsoft::WRL::ComPtr<ID3D12DeviceRemovedExtendedData> dred0;
		if (SUCCEEDED(device->QueryInterface(IID_PPV_ARGS(&dred0))) && dred0)
		{
			D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT crumbs{};
			if (SUCCEEDED(dred0->GetAutoBreadcrumbsOutput(&crumbs)))
			{
				int shown = 0;
				for (auto* n = crumbs.pHeadAutoBreadcrumbNode; n != nullptr && shown < 24; n = n->pNext)
				{
					const UINT last = n->pLastBreadcrumbValue ? *n->pLastBreadcrumbValue : 0u;
					if (last >= n->BreadcrumbCount)
						continue;
					++shown;
					Error("DRED unfinished list '{}' on queue '{}': {}/{} ops done",
						formatObjName(n->pCommandListDebugNameW, n->pCommandListDebugNameA),
						formatObjName(n->pCommandQueueDebugNameW, n->pCommandQueueDebugNameA),
						last, n->BreadcrumbCount);
				}
				if (shown == 0)
					Info("DRED: every recorded command list had finished");
			}
			else
			{
				Info("DRED: no breadcrumbs (enable 'Force DRED crash diagnostics (DX12)' in OptiScaler menu or set XEFG_FORCE_DRED=1 and restart)");
			}
			return;
		}

		Info("DRED: interface not available on this D3D12 runtime");
	}
	catch (...)
	{
	}
}

std::filesystem::path Log::ResolveLogDir() noexcept
{
	return CachedResolvedLogDir().dir;
}

void Log::SetOptiScalerLogSink(const OptiPluginApi* optiApi, OptiPlugin* plugin) noexcept
{
	if (auto* m = OptiMirror())
		m->SetSink(optiApi, plugin);
	if (optiApi && plugin && !IsProcessShuttingDownImpl())
	{
		const auto& resolved = CachedResolvedLogDir();
		if (resolved.choice == log_dir::Choice::Fallback &&
			!gFallbackLogDirMirrored.exchange(true, std::memory_order_acq_rel))
		{
			Log::Info("log_dir {}", log_dir::FormatLogDirJson(true, EarlyLoader::PathToUtf8(resolved.logPath)));
		}
	}
}

void Log::Write(std::string_view level, std::string_view message)
{
	if (!gLoggingEnabled.load(std::memory_order_relaxed))
		return;

	{
		auto& s = Session();
		std::scoped_lock lock(s.mutex);
		WriteLineLocked(s.file, level, message);
	}
	// Never call into OptiScaler while the process is tearing down: its module or logger may already be unloaded
	if (IsProcessShuttingDownImpl())
		return;
	if (auto* m = OptiMirror())
		m->TryMirror(level, message, GetTickCount64());
}

bool Log::IsProcessShuttingDown() noexcept
{
	return IsProcessShuttingDownImpl();
}
