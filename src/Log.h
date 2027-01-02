#pragma once

#include <cstdint>
#include <filesystem>
#include <format>
#include <string>
#include <string_view>

struct ID3D12Device;
struct ID3D12GraphicsCommandList;
struct OptiPluginApi;
struct OptiPlugin;

// Appends to dlssg_to_xefg_intel_is_better.log next to the dll and to OutputDebugString
namespace Log
{
	void Write(std::string_view level, std::string_view message);
	std::filesystem::path ResolveLogDir() noexcept;
	void SetEnabled(bool enabled) noexcept;
	bool IsEnabled() noexcept;
	// Registers OptiScaler's plugin log sink after OptiPluginInit (opt-out via XEFG_OPTI_LOG_MIRROR=0).
	void SetOptiScalerLogSink(const OptiPluginApi* optiApi, OptiPlugin* plugin) noexcept;
	// True while the Windows loader is tearing down the process (DLL_PROCESS_DETACH / RtlDllShutdownInProgress).
	bool IsProcessShuttingDown() noexcept;
	// Lossless UTF-8 path formatting (avoids CP_ACP std::filesystem::path::string() 0xe06d7363 crashes on non-ASCII paths).
	inline std::string PathToUtf8(const std::filesystem::path& path) noexcept
	{
		try
		{
			const auto u8 = path.u8string();
			return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
		}
		catch (...)
		{
			return "<non-utf8-path>";
		}
	}
	// True if the previous session left a stale .session marker (unclean exit / crash / freeze).
	bool PreviousSessionUnclean() noexcept;
	// Opt-in lightweight crash minidump (.dmp via System32 dbghelp.dll on unhandled exception).
	void SetCrashMiniDumpEnabled(bool enabled) noexcept;
	bool CrashMiniDumpRequestedByEnvironment() noexcept;
	// Re-arms the top-level exception filter ahead of any game crash handler (chaining back to it).
	void ReinstallCrashFilter() noexcept;
	// Opt-in diagnostic minidump for non-SEH failures (e.g. GPU TDR / DRED or in-flight hang watchdog).
	void WriteDiagnosticMiniDump(const char* tag) noexcept;
	const char* DeviceRemovedName(uint32_t hresult) noexcept;
	// Opt-in DX12 DRED (Device Removed Extended Data): enables AutoBreadcrumbs + PageFault before D3D12CreateDevice.
	bool EnableDred() noexcept;
	bool IsDredEnabled() noexcept;
	// Zero-overhead RAII DRED stage marker: emits BeginEvent/EndEvent ONLY when DRED is enabled.
	struct ScopedDredEvent
	{
		ScopedDredEvent(ID3D12GraphicsCommandList* cmdList, const wchar_t* label) noexcept;
		~ScopedDredEvent() noexcept;
		ScopedDredEvent(const ScopedDredEvent&) = delete;
		ScopedDredEvent& operator=(const ScopedDredEvent&) = delete;

	private:
		ID3D12GraphicsCommandList* cmdList_ = nullptr;
	};
	// One-shot DRED dump on DX12 device loss (TDR): logs unfinished command lists and GPU page-fault allocations.
	void DumpDred(ID3D12Device* device) noexcept;
	// RAII D3D12 device-removed watchdog: arms an ID3D12Fence(UINT64_MAX) + threadpool wait so GPU TDRs are logged
	// and DRED-dumped immediately even if the game exits or stalls before calling XeFG::Execute again.
	struct DredWatchdog
	{
		DredWatchdog() noexcept = default;
		explicit DredWatchdog(ID3D12Device* device) noexcept;
		~DredWatchdog() noexcept;
		DredWatchdog(const DredWatchdog&) = delete;
		DredWatchdog& operator=(const DredWatchdog&) = delete;
		DredWatchdog(DredWatchdog&& other) noexcept;
		DredWatchdog& operator=(DredWatchdog&& other) noexcept;

		void Arm(ID3D12Device* device) noexcept;
		void Disarm() noexcept;
		bool IsArmed() const noexcept { return state_ != nullptr; }

	private:
		void* state_ = nullptr;
	};
	// One-shot startup scan after first CreateFeature: logs competing FG mods/ReShade FG add-ons without blocking.
	void WarnForeignFgMods(bool isVulkan, bool usingExternalVulkanProvider, uint32_t adapterVendorId = 0u) noexcept;
	// What Windows' own log says of the graphics driver (DriverEvents.h). Before: once, for the last half hour, by a thread of its own: a game that hung the card
	// seldom lived long enough to say so itself. Now: the card was lost
	void DriverEventsBefore() noexcept;
	void DriverEventsNow() noexcept;
	// v17r123: Diagnostic log if NGX Init succeeded but DLSS-G CreateFeature was never called.
	void NotifyDlssgIdleInit() noexcept;
	void NotifyDlssgIdleFeatureCreated() noexcept;
	void NotifyDlssgIdleHostActive() noexcept;
	void ShutdownDlssgIdleTimer() noexcept;

	template <class... Args> void Debug(std::format_string<Args...> format, Args&&... args)
	{
		if (IsEnabled())
			Write("debug", std::format(format, std::forward<Args>(args)...));
	}

	template <class... Args> void Info(std::format_string<Args...> format, Args&&... args)
	{
		if (IsEnabled())
			Write("info", std::format(format, std::forward<Args>(args)...));
	}

	template <class... Args> void Warn(std::format_string<Args...> format, Args&&... args)
	{
		if (IsEnabled())
			Write("warn", std::format(format, std::forward<Args>(args)...));
	}

	template <class... Args> void Error(std::format_string<Args...> format, Args&&... args)
	{
		if (IsEnabled())
			Write("error", std::format(format, std::forward<Args>(args)...));
	}
} // namespace Log
