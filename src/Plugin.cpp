#include "Plugin.h"
#include "CurvedFrames.h"
#include "SharperEdge.h"
#include "StillShadows.h"
#include "FineFlow.h"
#include "GamePause.h"
#include "PerfOptions.h"
#include "MfgPort/OpticalD3d12.h"
#include "MfgPort/Dp4aNetworkPort.h"
#include "MfgPort/WarpTimes.h"
#include "MfgPort/SplatPaddedPolicy.h"
#include "MfgPort/Dp4aPort.h"
#include "PluginDiagnostics.h"
#include "EnvOverridePolicy.h"
#include "OverlapPolicy.h"
#include "QueueHooks.h"
#include "PluginStatusPolicy.h"
#include "MfgKernels.h"
#include "D3D12VulkanWmma.h"
#include "MfgPort/Wmma/BarrierCount.h"
#include "MfgPort/Wmma/wmma_route.h"
#include "MfgPort/Cuda/cuda_route.h"
#include "MfgPort/Wmma/MfgUNetChainPolicy.h"
#include "HudGrain.h"
#include "HudTierPolicy.h"
#include "HudByAlpha.h"
#include "CleanTrails.h"
#include "HudPanels.h"
#include "hudless/FindHudless.h"
#include "InterfaceShown.h"
#include "SceneCut.h"
#include "StallWatchdog.h"
#include "HudlessMatch.h"
#include "MvEdgeFixPolicy.h"
#include "AmdFlipMeterReg.h"
#include "AmdLinAlgUnlock.h"
#include "DisableSentinel.h"
#include "WineCompat.h"
#include "Log.h"
#include "Util.h"
#include "WhyNotLoaded.h"
#include "VulkanPrograms.h"
#include "VulkanProvider.h"
#include "VulkanRuntime.h"
#include "Timing/FeatureMeasure.h"
#include "Timing/MfgOutputsPolicy.h"
#include "XeFG.h"
#include "host/XeFgHost.h"
#include "ngx/nv_dlss.h"
#include "recording/Recording.h"
#include "report/Report.h"
#include "pacing/HostPresentWait.h"
#include "loader/EarlyLoaderCore.h"
#include "loader/SessionMarkerWin.h"
#include "optiscaler_plugin.h"
#include "TranslatedApi.h"
#include "rr/OpenRr.h"
#include "rr/OwnRr.h"
#include "rr/RayReconstruction.h"
#include "ssgi/SsgiRoute.h"
#include "vulkan/VulkanPolicy.h"
#include "host/HostHold.h"
#include "warp/HostWarp.h"
#include "xmx/XmxPasses.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <format>
#include <mutex>
#include <thread>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace
{
	const OptiPluginApi* api = nullptr;
	OptiPlugin* self = nullptr;

	bool inOptiScalersFont = false; // and not in the standalone's menu, which picks a font for its language itself

	// The tab's language, with the letters that the menu's font has (MenuLanguage.h). OptiScaler doesn't say which font it is, but its ini does
	void StartMenuLanguage(const std::string& code)
	{
		try
		{
			auto menu = EarlyLoader::ParseIniSection(EarlyLoader::ResolveOptiScalerIniFromMainDll(ThisModulePath()), "Menu");
			const auto is = [&menu](const char* key, std::string_view value) {
				const std::string& own = menu.entries[key];
				return std::equal(own.begin(), own.end(), value.begin(), value.end(), [](char a, char b) { return std::tolower(static_cast<unsigned char>(a)) == b; });
			};
			const std::string& file = menu.entries["ttffontpath"];
			menu_language::Ranges letters;
			if (is("usehqfont", "false"))
				letters = menu_language::LettersOfImGui();
			else if (!file.empty() && !is("ttffontpath", "auto") && !is("theme", "modern")) // which has a font of its own
				letters = menu_language::LettersOfFile(std::filesystem::path(std::u8string(file.begin(), file.end())));
			inOptiScalersFont = menu_language::Start(ThisModulePath().parent_path() / L"languages", code, letters.empty() ? menu_language::LettersOfHack() : std::move(letters));
			if (!code.empty())
				Log::Info("menu_language \"chosen\":\"{}\",\"lines\":{},\"font\":{}", menu_language::Chosen(), menu_language::Lines(), static_cast<int>(menu_language::FontSays()));
		}
		catch (...)
		{
		}
	}

	std::mutex amdFlipMeterMutex;
	AmdFlipMeterReg::ScanResult amdFlipMeterState;
	bool amdFlipMeterScanned = false;

	struct CachedUiDiagnostics
	{
		PluginDiagnostics::ShaderSetCount amdExt{};
		PluginDiagnostics::ShaderSetCount amdExtRdna3{};
		PluginDiagnostics::ShaderSetCount linAlg{};
		std::string conflictWarning;
		bool programsBuildMismatch = false;
	};

	const CachedUiDiagnostics& GetUiDiagnostics()
	{
		static const CachedUiDiagnostics cached = []
		{
			CachedUiDiagnostics d{};
			const auto wmmaDir = MfgKernels::ProgramsDirectory() / L"wmma";
			d.amdExt = PluginDiagnostics::CountNativeWmmaShaders(wmmaDir / L"amd_ext");
			d.amdExtRdna3 = PluginDiagnostics::CountNativeWmmaShaders(wmmaDir / L"amd_ext_rdna3");
			d.linAlg = PluginDiagnostics::CountNativeWmmaShaders(wmmaDir / L"linalg");

			const auto conflicts = PluginDiagnostics::DetectConflictingFgMods(
				[](const wchar_t* moduleName) noexcept { return GetModuleHandleW(moduleName) != nullptr; });
			d.conflictWarning = PluginDiagnostics::FormatConflictWarning(conflicts);
			if (!d.conflictWarning.empty())
				Log::Warn("{}", d.conflictWarning);
			d.programsBuildMismatch =
				(MfgKernels::CheckProgramsBuildStamp().state == PluginDiagnostics::BuildStampState::Mismatch);
			return d;
		}();
		return cached;
	}

	void RefreshAmdFlipMeterState(bool tryAutoApply) noexcept
	{
		try
		{
			if (WineCompat::IsWineOrProton())
			{
				std::scoped_lock lock(amdFlipMeterMutex);
				if (!amdFlipMeterScanned)
				{
					Log::Info("AMD RDNA 4 FlipMeter: skipped under Wine/Proton (Windows Adrenalin registry only)");
					amdFlipMeterScanned = true;
				}
				return;
			}

			auto scan = AmdFlipMeterReg::ScanRdna4Adapters();
			if (tryAutoApply && !scan.rdna4Adapters.empty() && !scan.allConfigured)
			{
				if (AmdFlipMeterReg::TryDirectApply(scan, false))
				{
					scan = AmdFlipMeterReg::ScanRdna4Adapters();
					scan.appliedThisSession = true;
					scan.rebootRecommended = true;
					Log::Info("AMD RDNA 4 FlipMeter: auto-applied Gmx_DriverFramePacingMaxGenFrames=5 (6x) to {} RDNA 4 adapter(s); restart Windows to activate",
						scan.rdna4Adapters.size());
				}
				else
				{
					for (const auto& a : scan.rdna4Adapters)
					{
						if (!a.valuePresent || a.currentValue < AmdFlipMeterReg::kTargetMaxGenFrames)
						{
							Log::Info("AMD RDNA 4 FlipMeter: detected {} at registry subkey {} (Gmx_DriverFramePacingMaxGenFrames={}); click 'Apply 6x FlipMeter (Admin)' in OptiScaler menu or run tools/ApplyAmdRdna4FlipMeter.ps1",
								a.driverDesc, a.subkeyUtf8, a.valuePresent ? std::to_string(a.currentValue) : std::string("default(1/2x)"));
						}
					}
				}
			}
			else if (tryAutoApply && !scan.rdna4Adapters.empty() && scan.allConfigured)
			{
				for (const auto& a : scan.rdna4Adapters)
				{
					Log::Info("AMD RDNA 4 FlipMeter: {} at subkey {} already configured (Gmx_DriverFramePacingMaxGenFrames={})",
						a.driverDesc, a.subkeyUtf8, a.currentValue);
				}
			}

			std::scoped_lock lock(amdFlipMeterMutex);
			const bool prevReboot = amdFlipMeterState.rebootRecommended;
			const bool prevApplied = amdFlipMeterState.appliedThisSession;
			amdFlipMeterState = std::move(scan);
			if (!tryAutoApply)
			{
				amdFlipMeterState.rebootRecommended = prevReboot || amdFlipMeterState.rebootRecommended;
				amdFlipMeterState.appliedThisSession = prevApplied || amdFlipMeterState.appliedThisSession;
			}
			amdFlipMeterScanned = true;
		}
		catch (...)
		{
		}
	}

	std::mutex mutex;
	Plugin::Status status;
	ULONGLONG reportedAt = 0;

	// No real frame for this long and frame generation is off
	constexpr ULONGLONG IdleAfterMs = 1000;

	void Green(const char* text) { api->TextColored(0.45f, 0.85f, 0.45f, 1.0f, text); }
	void Yellow(const char* text) { api->TextColored(1.0f, 0.80f, 0.30f, 1.0f, text); }
	void Red(const char* text) { api->TextColored(1.0f, 0.45f, 0.4f, 1.0f, text); }
	bool CopyToClipboard(const std::string& text)
	{
		const int chars = MultiByteToWideChar(CP_UTF8, 0, text.c_str(), -1, nullptr, 0); // with the 0 at its end
		HGLOBAL block = chars > 0 ? GlobalAlloc(GMEM_MOVEABLE, static_cast<size_t>(chars) * sizeof(wchar_t)) : nullptr;
		if (!block)
			return false;
		bool taken = false;
		if (auto* const wide = static_cast<wchar_t*>(GlobalLock(block)))
		{
			MultiByteToWideChar(CP_UTF8, 0, text.c_str(), -1, wide, chars);
			GlobalUnlock(block);
			if (OpenClipboard(nullptr))
			{
				taken = EmptyClipboard() && SetClipboardData(CF_UNICODETEXT, block) != nullptr;
				CloseClipboard();
			}
		}
		if (!taken) // or else it's the clipboard's
			GlobalFree(block);
		return taken;
	}

	void HelpMarker(const char* text)
	{
		api->SameLine();
		api->TextDisabled("(?)");
		api->ItemTooltip(text);
	}

	// The same for a setting in the table of PerfOptions.h, with what it does to the frame rate as the last line
	void HelpFor(const char* key, std::string_view text)
	{
		std::string all(text);
		if (const xefg_perf::Setting* s = xefg_perf::Find(key); s != nullptr && s->speed != nullptr)
			all.append("\n").append(s->speed).append(".");
		HelpMarker(all.c_str());
	}

	bool Group(const char* id, const char* title, bool defaultOpen)
	{
		static std::unordered_map<std::string, bool> groupOpen;
		auto [it, inserted] = groupOpen.emplace(id, defaultOpen);
		(void)inserted;
		const std::string label = std::format("{}  {}##grp_{}", it->second ? "v" : ">", menu_language::Words(title), id);
		if (api->Button(label.c_str()))
			it->second = !it->second;
		return it->second;
	}

	struct ScopedDisable
	{
		bool active = false;
		explicit ScopedDisable(bool disabled) noexcept : active(disabled && OPTI_API_HAS(api, Disabled))
		{
			if (active)
				api->Disabled(true);
		}
		~ScopedDisable() noexcept
		{
			if (active)
				api->Disabled(false);
		}
	};

	bool initialVkWmmaBridge = true;
	int32_t initialD3D12NativeWmmaMode = -1;
	int32_t initialWmmaQueueMode = 0;
	bool initialWmmaGpuBench = false;
	bool initialCoopLayerBench = false;
	bool initialVkWmmaCaptured = false;

	enum class NoticeKind
	{
		None,
		LiveSaved,
		LiveTemp,
		RestartGame,
		RestartPc,
	};

	NoticeKind lastNoticeKind = NoticeKind::None;
	std::string lastNoticeFeature;
	bool unsavedSettings = false;
	bool rayReconstructionOffered = false; // to this OptiScaler, since the game's start
	bool openRrOffered = false;            // the same for OpenRR
	bool ownRrOffered = false;             // and for the mod's own

	// NVIDIA's DLSS by the settings. The first time it's on, loading libraries and NVIDIA's runtime are hooked
	void ApplyNvDlss()
	{
		NvDlss::Choice c;
		c.on = Plugin::options.nvDlss.load(std::memory_order_relaxed);
		c.ownDlls = Plugin::options.nvDlssDlls.load(std::memory_order_relaxed);
		c.sr = static_cast<uint32_t>(Plugin::options.nvDlssPreset.load(std::memory_order_relaxed));
		c.rr = static_cast<uint32_t>(Plugin::options.nvDlssdPreset.load(std::memory_order_relaxed));
		static std::atomic<bool> started{ false };
		if (c.on && !started.exchange(true))
		{
			NvDlss::Start(ThisModulePath().parent_path(), [](bool warning, const std::string& text) {
				if (warning)
					Log::Warn("nv_dlss: {}", text);
				else
					Log::Info("nv_dlss: {}", text);
			});
			std::string why;
			if (!AmdLinAlgUnlock::RegisterLoadLibraryObserver([](LPCWSTR name, HMODULE module) { NvDlss::Loaded(name, module); }, why) ||
				!AmdLinAlgUnlock::SetLoadLibraryRedirect([](LPCWSTR name) { return NvDlss::Instead(name); }, why))
				Log::Warn("nv_dlss: {}", why);
		}
		NvDlss::Choose(c);
	}

	void DrawLanguage()
	{
		if (menu_language::Languages().size() < 2u)
			return; // no files: there is nothing to pick
		const std::vector<std::string> names = menu_language::Names();
		std::vector<const char*> shown;
		for (const std::string& name : names)
			shown.push_back(name.c_str());
		int32_t chosen = menu_language::ChosenIndex();
		if (api->Combo("Language", &chosen, shown.data(), static_cast<int32_t>(shown.size()), nullptr))
		{
			menu_language::Choose(menu_language::Languages()[static_cast<size_t>(chosen)].code);
			if (menu_language::Chosen().empty())
				api->ResetValue(self, "Language");
			else
				api->SetString(self, "Language", menu_language::Chosen().c_str());
			unsavedSettings = true;
		}
		HelpMarker("Of this tab. What a language's file doesn't have stays in English. The files are in the folder languages beside the mod's dll, and\n"
				   "README.txt there says how to add one. 'Save Settings' keeps the choice.");
		if (inOptiScalersFont && menu_language::FontSays() != menu_language::Font::Fits)
			api->TextDisabled("OptiScaler's menu font lacks letters of this language. To see all of them, set TTFFontPath=C:\\Windows\\Fonts\\segoeui.ttf under [Menu] in OptiScaler.ini and "
							  "restart the game.");
	}

	// What of the mod's ran in the XMX network's last frame, and why something didn't
	std::string XmxPassesLine(const XmxPasses::Status& passes)
	{
		std::string line;
		const auto add = [&line](std::string_view what, const char* between = ", ") {
			if (!what.empty())
				line.append(line.empty() ? "" : between).append(what);
		};
		if (passes.ran & XmxPasses::RanScaled)
			add(passes.ran & XmxPasses::RanShared ? "motion once for a pair" : "motion scaled to each frame");
		if (passes.ran & XmxPasses::RanSplat)
			add("edges padded");
		add(passes.why, "; ");
		return line.empty() ? "XeFG's own passes run" : line;
	}

	std::string NvDlssLine(int kind, const NvDlss::State& state)
	{
		const NvDlss::Dll& dll = state.dll[kind];
		const auto& feature = kind == 0 ? state.features.primary : state.features.rrPrimary;
		const char* const name = kind == 0 ? "Super Resolution" : "Ray Reconstruction";
		if (dll.running.empty())
			return std::format("{}: the game hasn't started it", name);
		std::string line = std::format("{}: {}, {}", name, dll.running, dll.ours ? "from the mod's folder" : "the game's or the driver's");
		if (!feature.valid)
			return line;
		const auto letter = [](uint32_t preset) { return preset != 0u && preset < 26u ? std::string(1u, static_cast<char>('A' + preset - 1u)) : std::string("NVIDIA's choice"); };
		line += feature.activePreset != 0u ? std::format(", preset {}", letter(feature.activePreset)) : std::format(", the game's preset ({})", letter(feature.gameHint));
		switch (feature.unavailable)
		{
		case dlss_sr::Unavailable::eParameters: return line + ". The new one comes with the next change of resolution or the next start of the game";
		case dlss_sr::Unavailable::eCreateFailed: return line + ". NVIDIA's dll refused the new one";
		case dlss_sr::Unavailable::eDriverOverride: return line + ". The NVIDIA app sets one, so the new one comes with the next start of the game";
		case dlss_sr::Unavailable::eCapacity: return line + ". Too many changes at once, pick it again";
		default: return line;
		}
	}

	void NotifySettingChanged(NoticeKind kind, const char* featureName)
	{
		lastNoticeKind = kind;
		lastNoticeFeature = featureName ? featureName : "";
		if (kind == NoticeKind::LiveSaved || kind == NoticeKind::RestartGame)
			unsavedSettings = true;
	}

	const char* NetworkName(Plugin::Network network)
	{
		switch (network)
		{
		case Plugin::Network::XmxNative:
			return "XMX";
		case Plugin::Network::XmxPort:
			return "XMX Port";
		case Plugin::Network::Cuda:
			return "CUDA";
		case Plugin::Network::Wmma:
			return "WMMA";
		case Plugin::Network::Fallback:
			return "Fallback (DP4a)";
		case Plugin::Network::Dp4aPerformance:
			return "DP4A Performance";
		default:
			return "Unknown";
		}
	}

	void DrawStatus()
	{
		Plugin::Status current;
		bool active;
		{
			std::scoped_lock lock(mutex);
			current = status;
			active = reportedAt != 0 && GetTickCount64() - reportedAt < IdleAfterMs;
		}

		const auto state = XeFG::State();
		auto logTooltip = [] { api->ItemTooltip(Log::PathToUtf8(ThisModulePath().replace_extension(L".log")).c_str()); };

		api->Section("Status");

		if (state == XeFG::LoadState::Failed)
		{
			Red("No compatible libxess_fg.dll");
			if (const std::string diag = XeFG::LoadDiagnostic(); !diag.empty())
				api->Text(diag.c_str());
			logTooltip();
		}
		else if (active && current.failed && current.fp16)
		{
			Red("16-bit HDR couldn't be converted");
			api->Text("XeFG only takes SDR and HDR10, switch the game to one of them");
			logTooltip();
		}
		else if (active && current.failed)
		{
			Red("XeFG couldn't start (duplicating real frames)");
			api->Text("No interpolation active; FPS overlay counts duplicated real frames. Check log for details");
			logTooltip();
		}
		else if (active)
		{
			if (current.vramGuarded && current.requestedFrames > current.generatedFrames)
			{
				Yellow(std::format("Generating {}x (VRAM guard, requested {}x)",
					current.generatedFrames + 1, current.requestedFrames + 1).c_str());
				if (current.vramBudgetMiB > 0)
				{
					Yellow(std::format("VRAM near limit ({} / {} MiB) \xC2\xB7 MFG clamped to {}x",
						current.vramUsageMiB, current.vramBudgetMiB, current.generatedFrames + 1).c_str());
				}
				else
				{
					Yellow(std::format("VRAM near limit \xC2\xB7 MFG clamped to {}x",
						current.generatedFrames + 1).c_str());
				}
				api->ItemTooltip(
					"Local VRAM usage reached the Adaptive VRAM guard threshold (budget - 200 MiB).\n"
					"Multi-Frame Generation is temporarily stepped down to prevent VRAM swap stutter.\n"
					"Turn off 'Adaptive VRAM guard' below or reduce VRAM usage to restore the full multiplier.");
			}
			else if (current.requestedFrames > current.generatedFrames)
			{
				Yellow(std::format("Generating {}x (context cap, requested {}x)",
					current.generatedFrames + 1, current.requestedFrames + 1).c_str());
				api->ItemTooltip(
					"The active XeFG context was initialized with a lower max-frame cap (e.g. via XEFG_INTEL_NATIVE_MAX_FRAMES).\n"
					"Extra requested frames duplicate the real frame.");
			}
			else
			{
				Green(std::format("Generating {}x", current.generatedFrames + 1).c_str());
			}
			const char* hudLabel = current.hudTier > 0
				? HudTier::ActiveTierShortName(static_cast<HudTier::ActiveTier>(current.hudTier))
				: (current.hudless ? "HUD T1: Native" : "UI interpolated");
			auto hudLine = std::format("{}x{} \xC2\xB7 {}", current.width, current.height, hudLabel);
			if (current.toneMapActiveMode == 1)
				hudLine += " \xC2\xB7 Tone-Map: 1D LUT";
			else if (current.toneMapActiveMode == 2)
				hudLine += " \xC2\xB7 Tone-Map: 3D Bilateral";
			const bool hdr16 = GetTickCount64() - Plugin::hdr16AtMs.load(std::memory_order_relaxed) < IdleAfterMs;
			if (hdr16)
				hudLine += " \xC2\xB7 16-bit HDR";
			api->Text(hudLine.c_str());
			if (hdr16)
				api->ItemTooltip("XeFG gets 16-bit HDR as HDR10 and its frames are converted back.\nReal frames stay as the game made them.");
			if (current.profilerActive)
			{
				api->Text(std::format("GPU: {:.2f} ms total (Interp {:.2f} ms \xC2\xB7 HUD {:.2f} ms)",
					current.totalGpuMs, current.interpGpuMs, current.hudGpuMs).c_str());
				if (current.cadenceActive && current.baseFrameMs > 0.0f)
				{
					api->Text(std::format("Cadence: {:.2f} ms base ({:.1f} FPS, wait-filtered)",
						current.baseFrameMs, current.baseFps).c_str());
				}
			}
		}
		else
		{
			const auto hs = XeFgHost::GetStatusSnapshot();
			const auto ps = Pacing::HostPresentWait::GetStatusSnapshot();
			const uint64_t execCount = XeFgHost::GetHostExecuteCount();
			static uint64_t sLastHostExecCount = 0;
			static ULONGLONG sLastHostExecTick = 0;
			const ULONGLONG now = GetTickCount64();
			if (execCount > sLastHostExecCount)
			{
				sLastHostExecCount = execCount;
				sLastHostExecTick = now;
			}
			const bool hostExecuting = sLastHostExecTick != 0 && (now - sLastHostExecTick) < IdleAfterMs;

			PluginStatusPolicy::HostStatusInput input{};
			input.hostActive = hs.active;
			input.hostPoisoned = hs.poisoned;
			input.route = hs.execRoute;
			input.model = hs.activeModel;
			input.fgFactor = ps.installed ? ps.fgFactor : 0u;
			input.executing = hostExecuting;

			const auto hostDisplay = PluginStatusPolicy::EvaluateHostStatus(input);
			if (hostDisplay.kind == PluginStatusPolicy::HostStatusKind::Active)
				Green(hostDisplay.text.c_str());
			else if (hostDisplay.kind == PluginStatusPolicy::HostStatusKind::Ready)
				api->TextDisabled(hostDisplay.text.c_str());
			else if (hostDisplay.kind == PluginStatusPolicy::HostStatusKind::Poisoned)
				Red(hostDisplay.text.c_str());
			else
				api->TextDisabled("Idle");
		}

		if (state != XeFG::LoadState::Loaded)
			return;

		const auto& library = XeFG::Library();
		auto line = std::format("XeFG {}.{}.{}", library.major, library.minor, library.patch);

		if (active && !current.failed)
		{
			std::string pathSuffix;
			if (current.network == Plugin::Network::Wmma)
			{
				const auto backend = VulkanPolicy::ResolveWmmaD3D12Backend(
					true,
					xefg_wmma::NativeWmmaActive(),
					xefg_wmma::UsesD3D12Dot4Override(),
					D3D12VulkanWmma::Active());
				if (backend == VulkanPolicy::WmmaD3D12Backend::NativeWmma)
				{
					if (xefg_wmma::UNetChainActive())
						pathSuffix = " (D3D12 native + U-Net chain, CoopMat)";
					else if (xefg_wmma::UNetChainState() == static_cast<uint8_t>(xefg_unet_chain::ChainInstallState::Compiling) &&
					         xefg_wmma::UNetChainKernelsTotal() > 1u)
						pathSuffix = std::format(" (D3D12 native, CoopMat, chain compiling {}/{})",
							xefg_wmma::UNetChainKernelsDone(), xefg_wmma::UNetChainKernelsTotal());
					else
						pathSuffix = " (D3D12 native, CoopMat)";
				}
				else if (backend == VulkanPolicy::WmmaD3D12Backend::VulkanBridge)
				{
					pathSuffix = " (Vulkan bridge fallback, CoopMat)";
				}
				else if (backend == VulkanPolicy::WmmaD3D12Backend::Dot4)
				{
					pathSuffix = xefg_wmma::Rdna2DefaultStockActive()
						? " (stock: rdna2_default; XEFG_RDNA2_DOT4=1 to enable dot4)"
						: " (D3D12 DP4a/dot4, no CoopMat)";
				}
			}
			line += std::format(" \xC2\xB7 Path: {}{}", NetworkName(current.network), pathSuffix);
		}

		api->Text(line.c_str());
		api->ItemTooltip(std::format(
			"{}\n{}\n"
			"Path shows which AI mode is currently running on your graphics card.\n"
			"If a game freezes, switch 'Network path' below to 'Fallback (DP4a)'.",
			Log::PathToUtf8(library.path),
			library.knownBuild ? "Known build" : "Functions found by scanning").c_str());

		if (!library.path.empty())
		{
			const auto compactDll = PluginDiagnostics::CompactDllDisplayPath(library.path);
			api->Text(std::format("XeFG DLL: {}", compactDll).c_str());
			api->ItemTooltip(Log::PathToUtf8(library.path).c_str());
		}

		if (const auto warp = xefg_cuda::GetDeltaWarpD3d12Status(); warp.evaluated)
		{
			api->Text(VulkanPolicy::DeltaWarpUiLabel(warp.active));
			if (!warp.reason.empty())
			{
				const auto tip = std::format("D3D12 4d0dee8a warp shader ({})", warp.reason);
				api->ItemTooltip(tip.c_str());
			}
		}

		const auto& uiDiag = GetUiDiagnostics();
		if (uiDiag.programsBuildMismatch)
		{
			Red("xefg_mfg_programs is from another build, copy the whole folder");
		}
		if (!uiDiag.conflictWarning.empty())
		{
			Yellow(uiDiag.conflictWarning.c_str());
			api->ItemTooltip(
				"Another DLSS Frame Generation mod is loaded in this game process.\n"
				"Running two FG hook mods together can cause black frames, stutter, or crashes.\n"
				"Remove or disable the other FG mod if Frame Generation does not work.");
		}

		if (Log::PreviousSessionUnclean())
		{
			Yellow("Notice: last game session did not close cleanly.");
			api->ItemTooltip(
				"This appears if the game crashed, froze, or was force-closed last time\n"
				"(some games also close fast and trigger this harmlessly).\n"
				"If the game froze while playing:\n"
				"1. Switch 'Network path' below to 'Fallback (DP4a)' (no need to rename or delete folders).\n"
				"2. On AMD DX12 games, you can also turn OFF 'Hardware WMMA acceleration (D3D12)' and restart.");
		}
	}

	const char* HooksText(const VulkanRuntime::Status& host)
	{
		if (!host.enabled)
			return "off";

		switch (host.hooks)
		{
		case VulkanRuntime::Hooks::Waiting:
			return "waiting for vulkan-1.dll";
		case VulkanRuntime::Hooks::Installed:
			return "installed";
		case VulkanRuntime::Hooks::Failed:
			return "failed";
		default:
			return "not started";
		}
	}

	// What the tensor-core route (src/vulkan/VulkanTensor.h) is doing for the ported model's int8 layers: on an NVIDIA RTX GPU
	// they run as CUDA kernels in the game's command buffers. Nothing is drawn until a Vulkan game gave the runtime a
	// device, most games are DX12 ones and those have a tensor-core route of their own
	void DrawVulkanTensor()
	{
		using State = VulkanRuntime::TensorState;

		const auto tensor = VulkanRuntime::GetTensorStatus();

		if (tensor.state == State::NotAttempted && (tensor.reason.empty() || tensor.reason == "not_attempted"))
			return;

		const auto why = VulkanPolicy::DescribeTensor(tensor.reason);

		if (tensor.state == State::Active)
		{
			const auto architecture = std::format("sm_{}{}", tensor.major, tensor.minor);

			if (tensor.replacing)
			{
				// Green once a layer has run there. Selected and installed is all that can be said before that: no frame
				// was generated yet, or no program of this XeFG build is one of the route's layers (its table is of
				// libxess_fg.dll 1.3.1, XeSS SDK 3.0.2, whose 13 Intel programs 1.3.4.95 has byte for byte too,
				// tools/CheckXeFgBuild.py) and the SPIR-V programs run everything
				if (tensor.launches)
					Green(std::format("Tensor cores: on \xC2\xB7 {}", architecture).c_str());
				else
					api->Text(std::format("Tensor cores: idle \xC2\xB7 {}", architecture).c_str());

				api->ItemTooltip(std::format("The ported model's int8 layers run as CUDA kernels on this GPU's tensor cores, in the\n"
					"game's own command buffers.\n"
					"Layers launched on the tensor cores: {}\n"
					"Layers left to their SPIR-V program: {}\n"
					"A layer the route doesn't take (a shape or an image view it doesn't know) keeps its SPIR-V program in the same\n"
					"frame, the log says which. While both counts are 0 no layer has gone through the route yet: no frame was\n"
					"generated, or none of this XeFG build's programs is in the route's layer table (the same in libxess_fg.dll\n"
					"1.3.1 and 1.3.4.95; another build may not have them).\n"
					"XEFG_TENSOR_CORES=off in the environment turns the route off.",
					tensor.launches, tensor.fallbacks).c_str());
			}
			else
			{
				api->Text(std::format("Tensor cores: ready \xC2\xB7 {}", architecture).c_str());
				api->ItemTooltip("Installed on this GPU, but the layers run as SPIR-V programs now: the XMX Port or Fallback (DP4a)\n"
								 "network path is selected. The CUDA path (and XMX (native), which runs as CUDA on Vulkan) puts them on the\n"
								 "tensor cores.");
			}

			return;
		}

		if (tensor.state == State::NotAttempted)
		{
			// The route reports nothing for a GPU it was never an option for
			api->TextDisabled("Tensor cores: NVIDIA RTX GPUs only");
			api->ItemTooltip(why.c_str());
			return;
		}

		// The driver crashing under the route is no matter of this GPU not having it, the log has the details
		const bool faulted = tensor.reason.ends_with("_fault");

		if (faulted)
			Red("Tensor cores: the driver faulted");
		else
			api->TextDisabled(tensor.state == State::Disabled ? "Tensor cores: off" : "Tensor cores: unavailable");

		api->ItemTooltip(std::format("{}\nThe layers run as SPIR-V programs instead.", why).c_str());
	}

	// What the VK_KHR_cooperative_matrix route (src/vulkan/VulkanCoopMat.h) is doing on AMD RDNA3/RDNA4 (WMMA) and Intel Arc (XMX)
	void DrawVulkanCoopMat()
	{
		using State = VulkanRuntime::TensorState;

		const auto coop = VulkanRuntime::GetCoopMatrixStatus();

		if (coop.state == State::NotAttempted && (coop.reason.empty() || coop.reason == "not_attempted" || coop.reason == "no_extensions"))
			return;

		const auto why = VulkanPolicy::DescribeCoopMatrix(coop.reason);

		if (coop.state == State::Active)
		{
			const auto shape = std::format("{}x{}x{}", coop.tileM, coop.tileN, coop.tileK);

			if (coop.replacing)
			{
				if (coop.launches)
					Green(std::format("Coop matrix (WMMA/XMX): on \xC2\xB7 {}", shape).c_str());
				else
					api->Text(std::format("Coop matrix (WMMA/XMX): idle \xC2\xB7 {}", shape).c_str());

				api->ItemTooltip(std::format("The ported model's int8 layers run on VK_KHR_cooperative_matrix hardware units\n"
					"(AMD RDNA3/RDNA4 WMMA or Intel Arc/Battlemage XMX) in the game's command buffers.\n"
					"Layers launched on cooperative matrix: {}\n"
					"Layers left to their DP4a SPIR-V program: {}\n"
					"XEFG_COOP_MATRIX=off in the environment turns the route off.",
					coop.launches, coop.fallbacks).c_str());
			}
			else
			{
				api->Text(std::format("Coop matrix (WMMA/XMX): ready \xC2\xB7 {}", shape).c_str());
				api->ItemTooltip("Installed on this GPU, ready for the WMMA, XMX Port and XMX (native) paths.");
			}

			return;
		}

		api->TextDisabled(coop.state == State::Disabled ? "Coop matrix: off" : "Coop matrix: unavailable");
		api->ItemTooltip(std::format("{}\nThe layers run as DP4a SPIR-V programs instead.", why).c_str());
	}

	// Vulkan games run on the runtime built into this dll: MFG-Unlocker's D3D12-on-Vulkan layer and the models of
	// xefg_mfg_programs\vulkan (src/VulkanRuntime.h)
	void DrawVulkanRuntime()
	{
		const auto info = VulkanProvider::Query();
		const auto host = VulkanRuntime::GetStatus();
		const bool ready = info.state == VulkanProvider::State::Ready;
		const bool initialized = VulkanProvider::initialized.load();
		const bool running = VulkanProvider::liveFeatures.load() != 0;

		if (!ready && initialized)
		{
			// A Vulkan game asked for frame generation and it can't have it
			Red("Unavailable");
			api->Text(info.reason.c_str());
		}
		else if (!ready)
		{
			// Most games aren't Vulkan games, what keeps this from running there isn't news
			api->TextDisabled("Idle");
			api->ItemTooltip(info.reason.c_str());
		}
		else if (running)
		{
			Green("Active");
		}
		else if (initialized)
		{
			Green("Ready");
		}
		else
		{
			api->TextDisabled("Idle");
			api->ItemTooltip("Waiting for a Vulkan game to start frame generation. DX12 games don't use this.");
		}

		if (ready)
		{
			auto line = std::format("Up to {}x", info.maxFrames + 1);

			if (const auto model = VulkanProvider::ModelName(); !model.empty())
				line += std::format(" \xC2\xB7 {} model", model);

			api->Text(line.c_str());
			api->ItemTooltip("port / WMMA: the ported MFG model, the WMMA, XMX Port, XMX (native) and CUDA network paths\n"
							 "DP4a: XeFG's own model, the Fallback (DP4a) network path\n"
							 "XeFG's own XMX network isn't used on Vulkan, XMX (native) and WMMA run the port. The WMMA path puts the port's\n"
							 "int8 layers on VK_KHR_cooperative_matrix (AMD RDNA 4 / RDNA 3 WMMA), CUDA puts them on NVIDIA tensor cores.");
		}

		DrawVulkanTensor();
		DrawVulkanCoopMat();
		if (const auto warp = VulkanRuntime::GetDeltaWarpStatus(); warp.evaluated)
		{
			const auto opt = VulkanRuntime::GetOpticalComposeStatus();
			const bool opticalCommitting = opt.evaluated && opt.active && opt.committed > 0;
			api->Text(VulkanPolicy::OpticalComposeUiLabel(opticalCommitting, warp.active));
			if (opt.evaluated && (opt.active || !opt.reason.empty()))
			{
				const std::string tip = std::format(
					"Program 7423 warp shader ({})\n"
					"OpticalCompose: {} (path: {}, compose: {}, last_flush: {})\n"
					"Most pixels are identical or within 1/1023; on RDNA 2 a few pixels on high-contrast edges can differ by up to 4/1023.",
					warp.reason.empty() ? "unknown" : warp.reason,
					opt.active ? "on" : (opt.reason.empty() ? "off" : opt.reason),
					opt.path.empty() ? "-" : opt.path,
					opt.compose.empty() ? "-" : opt.compose,
					opt.lastFlush.empty() ? "-" : opt.lastFlush);
				api->ItemTooltip(tip.c_str());
			}
			else if (!warp.reason.empty())
			{
				const auto tip = std::format("Program 7423 warp shader ({})", warp.reason);
				api->ItemTooltip(tip.c_str());
			}
		}

		auto hooks = std::format("Hooks: {}", HooksText(host));

		if (host.devices)
			hooks += std::format(" \xC2\xB7 {} of {} devices prepared", host.prepared, host.devices);

		api->Text(hooks.c_str());

		std::string tip = "The hooks add what XeFG's programs need (Vulkan 1.3 features, VK_KHR_push_descriptor) to the game's\n"
			"VkDevice when it creates it. They have to be in before that: with this dll as an .asi in OptiScaler's\n"
			"plugins folder (see the README), or a game that creates its device after OptiScaler loaded this dll.";

		if (!host.detail.empty())
			tip += "\n" + host.detail;

		if (!host.refusal.empty())
			tip += "\nLast device turned down: " + VulkanPolicy::Describe(host.refusal);

		api->ItemTooltip(tip.c_str());

		bool hooksOn = host.enabled;

		const bool vkHooksDisabled = Plugin::activeApi.load(std::memory_order_acquire) == Plugin::ActiveApi::D3D12;
		{
			ScopedDisable dis(vkHooksDisabled);
			if (api->Checkbox("Vulkan hooks", &hooksOn))
			{
				VulkanRuntime::SetHooksEnabled(hooksOn);
				api->SetBool(self, "VulkanHooks", hooksOn);
				NotifySettingChanged(NoticeKind::RestartGame, "Vulkan hooks");
			}
		}
		HelpMarker("Enables or disables Vulkan frame generation hooks (Vulkan games only).\n"
				   "Off: leaves the game's Vulkan device untouched (no Vulkan FG).\n"
				   "Requires clicking 'Save Settings' and restarting the game when changing.");
	}

	// A build without the Vulkan headers has no runtime of its own: Vulkan games run through MFG-Unlocker's XeMFG provider
	// (MFGUnlocker.asi), the Vulkan models are its own. The choice between them is the asi's, not the network path
	void DrawVulkanProvider()
	{
		const auto info = VulkanProvider::Query();

		if (info.state == VulkanProvider::State::NotLoaded)
		{
			api->TextDisabled("MFGUnlocker.asi isn't loaded");
			api->ItemTooltip("This build of the dll has no Vulkan runtime, Vulkan games need MFG-Unlocker's MFGUnlocker.asi, it\n"
							 "runs XeFG on Vulkan. DX12 games don't need it.");
			return;
		}

		if (info.state == VulkanProvider::State::Blocked)
		{
			Red("Unavailable");
			api->ItemTooltip(info.module.c_str());
			api->Text(info.reason.c_str());
			return;
		}

		const bool running = VulkanProvider::liveFeatures.load() != 0;

		if (running)
			Green("Active");
		else if (VulkanProvider::initialized.load())
			Green("Ready");
		else
			api->TextDisabled("Idle");

		auto line = std::format("Up to {}x", info.maxFrames + 1);

		if (const auto model = VulkanProvider::ModelName(); !model.empty())
			line += std::format(" \xC2\xB7 {} model", model);

		api->Text(line.c_str());
		api->ItemTooltip(std::format("{}\n"
			"port: the ported MFG model, used unless XeFGModel says otherwise\n"
			"2X: XeFG's own 2x model, XeFGModel = default\n"
			"CUDA-port: the port with its int8 layers on tensor cores, XeFGTensorCores = off turns it off\n"
			"XeFGModel is in [XeFG] of OptiScaler.ini, restart the game after changing it.",
			info.module).c_str());
	}

	void DrawVulkanModels();

	void DrawVulkan()
	{
		if (!Group("vulkan", "Vulkan", false))
			return;

		if (VulkanRuntime::Built())
			DrawVulkanRuntime();
		else
			DrawVulkanProvider();
		DrawVulkanModels();
	}

	// The Vulkan models in xefg_mfg_programs\vulkan, lazily loaded when vulkan-1.dll or the WMMA bridge is used
	void DrawVulkanModels()
	{
		const auto* set = VulkanPrograms::Loaded();

		if (!set)
		{
			api->TextDisabled("Vulkan models: deferred (loads on demand)");
			api->ItemTooltip(
				"Vulkan models are only read and verified when vulkan-1.dll or the D3D12-Vulkan WMMA bridge is used.\n"
				"Pure DX12 games skip loading them to avoid start-up I/O overhead.");
			return;
		}

		if (!set->present)
		{
			api->TextDisabled("Vulkan models: not installed");
			api->ItemTooltip(std::format("{}\n"
				"The models XeFG runs on Vulkan. tools/ExtractXeFgVulkanPrograms.py makes this folder from MFGUnlocker.asi.\n"
				"DX12 games don't need it.",
				VulkanPrograms::PathText(set->directory)).c_str());
			return;
		}

		if (!set->Usable())
		{
			std::string problems;

			for (const auto& problem : set->problems)
				problems += "\n" + problem;

			Red("Vulkan models: can't be used");
			api->ItemTooltip(std::format("{}{}", VulkanPrograms::PathText(set->directory), problems).c_str());
			return;
		}

		api->Text(std::format("Vulkan models: {} programs", set->programs.size()).c_str());
		api->ItemTooltip(std::format("{}\n{}\n"
			"Every program was checked against its SHA-256 when loaded.{}",
			VulkanPrograms::Summary(*set), VulkanPrograms::PathText(set->directory),
			VulkanRuntime::Built() ? " Vulkan games run them on this dll's own D3D12-on-Vulkan layer."
			                       : " Running them takes the D3D12 layer of MFGUnlocker.asi (this build has none of its own).")
				.c_str());
	}

	xefg_perf::PerfOptions ReadPerfOptions() noexcept
	{
		xefg_perf::PerfOptions o{};
		o.overlapMode = Plugin::options.overlapMode.load(std::memory_order_relaxed);
		o.rewrittenWarp = Plugin::options.rewrittenWarp.load(std::memory_order_relaxed);
		o.rewrittenWarpD3d12 = Plugin::options.rewrittenWarpD3d12.load(std::memory_order_relaxed);
		o.opticalCompose = Plugin::options.opticalCompose.load(std::memory_order_relaxed);
		o.opticalComposeD3d12 = Plugin::options.opticalComposeD3d12.load(std::memory_order_relaxed);
		o.skipWaits = Plugin::options.skipWaits.load(std::memory_order_relaxed);
		o.fastNetworks = Plugin::options.fastNetworks.load(std::memory_order_relaxed);
		o.columnSplat = Plugin::options.columnSplat.load(std::memory_order_relaxed);
		o.columnSplatD3d12 = Plugin::options.columnSplatD3d12.load(std::memory_order_relaxed);
		return o;
	}

	// The one place the menu stores these options. Only what changed is written, so a click never pins another option's
	// default in the ini.
	void StorePerfOptions(const xefg_perf::PerfOptions& next)
	{
		const auto cur = ReadPerfOptions();
		if (next.overlapMode != cur.overlapMode)
		{
			Plugin::options.overlapMode.store(next.overlapMode, std::memory_order_relaxed);
			api->SetInt(self, "Overlap", next.overlapMode);
		}
		if (next.rewrittenWarp != cur.rewrittenWarp)
		{
			Plugin::options.rewrittenWarp.store(next.rewrittenWarp, std::memory_order_relaxed);
			api->SetBool(self, "RewrittenWarp", next.rewrittenWarp);
		}
		if (next.rewrittenWarpD3d12 != cur.rewrittenWarpD3d12)
		{
			Plugin::options.rewrittenWarpD3d12.store(next.rewrittenWarpD3d12, std::memory_order_relaxed);
			api->SetBool(self, "RewrittenWarpD3D12", next.rewrittenWarpD3d12);
		}
		if (next.opticalCompose != cur.opticalCompose)
		{
			Plugin::options.opticalCompose.store(next.opticalCompose, std::memory_order_relaxed);
			api->SetBool(self, "OpticalCompose", next.opticalCompose);
		}
		if (next.opticalComposeD3d12 != cur.opticalComposeD3d12)
		{
			Plugin::options.opticalComposeD3d12.store(next.opticalComposeD3d12, std::memory_order_relaxed);
			api->SetBool(self, "OpticalComposeD3D12", next.opticalComposeD3d12);
		}
		if (next.skipWaits != cur.skipWaits)
		{
			Plugin::options.skipWaits.store(next.skipWaits, std::memory_order_relaxed);
			xefg_barriers::gOn.store(next.skipWaits, std::memory_order_relaxed);
			api->SetBool(self, "SkipWaits", next.skipWaits);
		}
		if (next.fastNetworks != cur.fastNetworks)
		{
			Plugin::options.fastNetworks.store(next.fastNetworks, std::memory_order_relaxed);
			api->SetBool(self, "FastNetworks", next.fastNetworks);
		}
		if (next.columnSplat != cur.columnSplat)
		{
			Plugin::options.columnSplat.store(next.columnSplat, std::memory_order_relaxed);
			api->SetBool(self, "ColumnSplat", next.columnSplat);
		}
		if (next.columnSplatD3d12 != cur.columnSplatD3d12)
		{
			Plugin::options.columnSplatD3d12.store(next.columnSplatD3d12, std::memory_order_relaxed);
			api->SetBool(self, "ColumnSplatD3D12", next.columnSplatD3d12);
		}
	}

	// Every setting of the mod's, by its key in the ini
	static const char* const kAllKeys[] = {
		"AcoUNet", "AcoCompose", // on a line of its own: the others are changed often
		"NetworkPath", "UNetScale", "UNetSideHalf", "DeepReuse", "CoarseReuse", "Model16UNet", "HudlessUi", "CameraCutDetection", "VramGuard", "AutoVrrPacing", "VulkanSourcePacing", "VkAmdAntiLag", "RemixFrames", "VkRayQueryWave32",
		"D3D12VulkanWmmaBridge", "D3D12NativeWmma", "D3D12VulkanWmmaQueue", "UiTransitionCooldown", "GhostBuster", "CleanTrails", "PacingSpinlockSleep",
		"DepthInvertedOverride", "JitteredMvOverride", "MvEdgeFixMode", "UiAlphaMode", "HudTierMode", "HudTierModeVersion", "HudTier4Auto", "CleanerUiLayer", "HudAlphaComposite", "HudGrain", "HudByAlpha", "FindHudless", "HudPanels",
		"ToneMapMatchMode", "IgnoreGameReset", "PauseInMenus", "Logging", "CrashMiniDump", "FreezeStacks", "ForceDRED", "WmmaGpuBench", "CoopLayerBench",
		"RayReconstruction", "RayReconstructionStability", "RayReconstructionDetail", "RayReconstructionMarked", "RayReconstructionDiffuse", "RayReconstructionReflections", "RayReconstructionParticles", "OwnRr", "OpenRr", "OpenRrMode", "OpenRrMarked", "OpenRrSkin", "OpenRrEven", "Ssgi", "SsgiLight", "SsgiShade", "SsgiReach", "SsgiQuality", "SsgiShow", "SsgiStates", "SsgiRelief", "SsgiAway", "SsgiMost", "SsgiBright", "Ssr", "SsrStrength", "SsrBlur", "NvDlss", "NvDlssDlls", "NvDlssPreset", "NvDlssdPreset",
		"XeFgHostMode", "HostPacingMode", "HostFlipMetering", "HalfInputs", "CoopRdna3RegMode", "CoopMatTune", "ShareFlows", "ComposeIntoOutput", "ComposeIntoOutputVulkan", "MfgDirectOutput", "Overlap", "OverlapPacing", "RewrittenWarp", "VulkanWarpAnyAmd", "RewrittenWarpD3D12", "RewrittenWarpAll", "WarpConstantWeights", "OpticalCompose", "OpticalComposeD3D12", "HostLowLatency", "XmxPasses", "HostXmxPasses", "HostFrameWarp", "HostWarpMost", "HostWarpNear", "HostWarpWeapon", "HostWarpOrbit", "HostWarpLate", "HostWarpMemory", "HostPacingYields", "HostSteadyFrameTime", "ColumnSplatD3D12", "ComposeWave32", "FastNetworksD3D12", "SharpMotion", "SharpMotionOnAmd", "FineFlow", "CurvedFrames", "StillShadows", "SharperEdge", "SkipWaits", "FastNetworks", "ColumnSplat", "CudaChain"
	};

	// "Default Settings", before it turns on what the table in PerfOptions.h says. Nothing is written into the ini file
	void ResetEverything(bool isD3D12)
	{
		for (const char* key : kAllKeys)
			api->ResetValue(self, key);
		api->SetInt(self, "HudTierModeVersion", HudTier::kHudTierModeVersion); // or a Tier 4 chosen next would be taken for the old Off

		Plugin::ClearPathFallback();
		Plugin::options.pathExplicit = false;
		Plugin::options.shareFlows = true;
		Plugin::options.shareFlowsExplicit = false;
		Plugin::options.composeIntoOutput = true;
		Plugin::options.composeIntoOutputVulkan = false;
		Plugin::options.mfgDirectOutput = false;
		Plugin::options.path = Plugin::PreferredPathForGpu(
			Plugin::gpuVendorId.load(std::memory_order_relaxed),
			Plugin::xmxSupport.load() == Plugin::XmxSupport::Supported,
			Plugin::cudaSupport.load() == Plugin::CudaSupport::Supported,
			Plugin::wmmaSupport.load() == Plugin::WmmaSupport::Supported,
			true,
			xefg_wmma::IsRdna2(),
			isD3D12);
		Plugin::options.hudlessUi = true;
		Plugin::ApplyBrokenHudlessQuirkOnce();
		Plugin::options.cameraCutDetection = true;
		Plugin::options.vramGuard = true;
		Plugin::options.autoVrrPacing = false;
		Plugin::options.vkSourcePacing = false;
		Plugin::options.vkAmdAntiLag = false;
		Plugin::options.remixFrames = false;
		Plugin::options.vkRayQueryWave32 = false;
		Plugin::options.d3d12VulkanWmmaBridge = true;
		Plugin::options.overlapMode = 2;
		Plugin::options.overlapPacing = false;
		Plugin::options.rewrittenWarp = true;
		Plugin::options.vulkanWarpAnyAmd = false;
		Plugin::options.rewrittenWarpD3d12 = false;
		Plugin::options.rewrittenWarpAll = false;
		Plugin::options.warpConstantWeights = true;
		Plugin::options.opticalCompose = false;
		Plugin::options.opticalComposeD3d12 = false;
		Plugin::options.xefgHostMode = 0;
		Plugin::options.hostPacingMode = 0;
		Plugin::options.nvFlipMeteringMode = 0;
		Pacing::HostPresentWait::RefreshPolicy();
		Plugin::options.hostLowLatency = false;
		Plugin::options.xmxPasses = true;
		Plugin::options.hostXmxPasses = false;
		Plugin::options.hostFrameWarp = false;
		Plugin::options.hostWarpMost = xemfg_warp::kFirstTurn;
		Plugin::options.hostWarpNear = 0;
		Plugin::options.hostWarpMemory = false;
		Plugin::options.hostWarpWeapon = false;
		Plugin::options.hostWarpOrbit = false;
		Plugin::options.hostWarpLate = false;
		Plugin::options.hostPacingYields = false;
		Plugin::options.hostSteadyFrameTime = false;
		Plugin::options.nvDlss = false;
		Plugin::options.nvDlssDlls = true;
		Plugin::options.nvDlssPreset = 0;
		Plugin::options.nvDlssdPreset = 0;
		ApplyNvDlss();
		Plugin::options.columnSplatD3d12 = false;
		Plugin::options.composeWave32 = false;
		Plugin::options.unetScale = 0;
		Plugin::options.unetSideHalf = false;
		Plugin::options.deepReuse = 0;
		Plugin::options.coarseReuse = 0;
		Plugin::options.model16UNet = true;
		xefg_dp4a_port::SetUNetScale(0);
		xefg_dp4a_port::SetUNetSideHalf(false);
		xefg_dp4a_port::SetDeepReuse(1);
		xefg_dp4a_port::SetCoarseReuse(1);
		Plugin::options.fastNetworksD3d12 = true;
		xefg_dp4a_port::ConfigureFastNetworks(true, {});
		Plugin::options.cudaChain = false;
		Plugin::options.acoUNet = false;
		xefg_wmma::SetAcoUNet(false);
		xefg_dp4a_port::SetAcoKernels(false);
		Plugin::options.acoCompose = false;
		xefg_wmma::SetAcoCompose(false);
		Plugin::options.sharpMotion = false;
		Plugin::options.sharpMotionOnAmd = false;
		Plugin::options.fineFlow = false;
		CurvedFrames::gOn = false;
		StillShadows::gOn = false;
		SharperEdge::gOn = true;
		Plugin::options.halfInputs = false;
		Plugin::options.skipWaits = false;
		xefg_barriers::gOn = false;
		Plugin::options.fastNetworks = true;
		Plugin::options.columnSplat = false;
		Plugin::options.d3d12NativeWmmaMode.store(-1, std::memory_order_relaxed);
		Plugin::options.wmmaQueueMode.store(0, std::memory_order_relaxed);
		Plugin::options.wmmaLdsStride.store(0, std::memory_order_relaxed);
		VulkanPolicy::SetWmmaLdsStrideMode(0);
		Plugin::options.uiTransitionCooldown = false;
		Plugin::options.ghostBuster = false;
		Plugin::options.cleanTrails = false;
		Plugin::options.ghostBusterShow = 0;
		Plugin::options.pacingSpinlockSleep = false;
		Plugin::options.depthInvertedOverride = 0;
		Plugin::options.jitteredMvOverride = 0;
		Plugin::options.mvEdgeFixMode = 0;
		Plugin::options.uiAlphaMode = 0;
		Plugin::options.hudTierMode = 0;
		Plugin::options.hudTier4Auto = true;
		Plugin::options.cleanerUiLayer = true;
		Plugin::options.toneMapMatchMode = 0;
		Plugin::options.ignoreGameReset = false;
		Plugin::options.pauseInMenus = true;
		Plugin::options.logging = true;
		Plugin::options.forceDred = false;
		Plugin::options.crashMiniDump = false;
		Plugin::options.freezeStacks = false;
		Log::SetEnabled(true);
		Log::SetCrashMiniDumpEnabled(false);
		Plugin::options.hudAlphaComposite = false;
		Plugin::options.hudGrain = true;
		Plugin::options.hudByAlpha = false;
		Plugin::options.findHudless = false;
		Plugin::options.hudPanels = false;
		Plugin::options.hudDebugMagenta = false;
		Plugin::options.hudDebugAlphaGray = false;
		Plugin::options.debugHideHudless = false;
		Plugin::options.hudSplitCompare = false;
		Plugin::options.hudSplitPos = 0.5f;
		Plugin::options.gpuProfiler = false;
		Plugin::options.wmmaGpuBench = false;
		Plugin::options.coopLayerBench = false;
		Plugin::options.coopMatTune = false;
		Plugin::options.coopRdna3RegMode.store(0, std::memory_order_relaxed);
		Plugin::options.debugLines = false;
		rr::options.stability = rr::Options::kStability;
		rr::options.detail = 0;
		rr::options.marked = 0;
		rr::options.diffuse = rr::options.reflections = rr::options.particles = 0;
		open_rr::options.mode = 0;
		xemfg_ssgi::route::choice.store(xemfg_ssgi::Choice{}.Pack(), std::memory_order_relaxed);
		xemfg_ssgi::route::states.store(0, std::memory_order_relaxed);
		open_rr::options.marked = false;
		open_rr::options.skin = 0;
		open_rr::options.even = false;
	}

	// Those that are read while the game runs, and where. What the others say is in the ini alone
	template <class F>
	void EachOption(F&& f)
	{
		auto& o = Plugin::options;
		f("Overlap", o.overlapMode);
		f("OverlapPacing", o.overlapPacing);
		f("RewrittenWarp", o.rewrittenWarp);
		f("VulkanWarpAnyAmd", o.vulkanWarpAnyAmd);
		f("RewrittenWarpD3D12", o.rewrittenWarpD3d12);
		f("RewrittenWarpAll", o.rewrittenWarpAll);
		f("WarpConstantWeights", o.warpConstantWeights);
		f("OpticalCompose", o.opticalCompose);
		f("OpticalComposeD3D12", o.opticalComposeD3d12);
		f("ColumnSplat", o.columnSplat);
		f("ColumnSplatD3D12", o.columnSplatD3d12);
		f("ComposeWave32", o.composeWave32);
		f("HalfInputs", o.halfInputs);
		f("UNetScale", o.unetScale);
		f("UNetSideHalf", o.unetSideHalf);
		f("DeepReuse", o.deepReuse);
		f("CoarseReuse", o.coarseReuse);
		f("Model16UNet", o.model16UNet);
		f("CudaChain", o.cudaChain);
		f("AcoUNet", o.acoUNet);
		f("AcoCompose", o.acoCompose);
		f("SkipWaits", o.skipWaits);
		f("FastNetworks", o.fastNetworks);
		f("FastNetworksD3D12", o.fastNetworksD3d12);
		f("ShareFlows", o.shareFlows);
		f("ComposeIntoOutput", o.composeIntoOutput);
		f("ComposeIntoOutputVulkan", o.composeIntoOutputVulkan);
		f("MfgDirectOutput", o.mfgDirectOutput);
		f("XmxPasses", o.xmxPasses);
		f("HostXmxPasses", o.hostXmxPasses);
		f("VkRayQueryWave32", o.vkRayQueryWave32);
		f("SharpMotion", o.sharpMotion);
		f("SharpMotionOnAmd", o.sharpMotionOnAmd);
		f("FineFlow", o.fineFlow);
		f("GhostBuster", o.ghostBuster);
		f("MvEdgeFixMode", o.mvEdgeFixMode);
		f("CleanTrails", o.cleanTrails);
		f("GhostBusterShow", o.ghostBusterShow);
		f("CameraCutDetection", o.cameraCutDetection);
		f("DepthInvertedOverride", o.depthInvertedOverride);
		f("JitteredMvOverride", o.jitteredMvOverride);
		f("IgnoreGameReset", o.ignoreGameReset);
		f("PauseInMenus", o.pauseInMenus);
		f("HudlessUi", o.hudlessUi);
		f("HudTierMode", o.hudTierMode);
		f("HudTier4Auto", o.hudTier4Auto);
		f("CleanerUiLayer", o.cleanerUiLayer);
		f("HudAlphaComposite", o.hudAlphaComposite);
		f("HudGrain", o.hudGrain);
		f("HudByAlpha", o.hudByAlpha);
		f("FindHudless", o.findHudless);
		f("HudPanels", o.hudPanels);
		f("ToneMapMatchMode", o.toneMapMatchMode);
		f("UiAlphaMode", o.uiAlphaMode);
		f("UiTransitionCooldown", o.uiTransitionCooldown);
		f("XeFgHostMode", o.xefgHostMode);
		f("HostPacingMode", o.hostPacingMode);
		f("HostFlipMetering", o.nvFlipMeteringMode);
		f("HostPacingYields", o.hostPacingYields);
		f("HostSteadyFrameTime", o.hostSteadyFrameTime);
		f("HostLowLatency", o.hostLowLatency);
		f("HostFrameWarp", o.hostFrameWarp);
		f("HostWarpMost", o.hostWarpMost);
		f("HostWarpNear", o.hostWarpNear);
		f("HostWarpMemory", o.hostWarpMemory);
		f("HostWarpWeapon", o.hostWarpWeapon);
		f("HostWarpOrbit", o.hostWarpOrbit);
		f("HostWarpLate", o.hostWarpLate);
		f("AutoVrrPacing", o.autoVrrPacing);
		f("VulkanSourcePacing", o.vkSourcePacing);
		f("VkAmdAntiLag", o.vkAmdAntiLag);
		f("RemixFrames", o.remixFrames);
		f("PacingSpinlockSleep", o.pacingSpinlockSleep);
		f("VramGuard", o.vramGuard);
		f("D3D12VulkanWmmaBridge", o.d3d12VulkanWmmaBridge);
		f("D3D12NativeWmma", o.d3d12NativeWmmaMode);
		f("D3D12VulkanWmmaQueue", o.wmmaQueueMode);
		f("CoopRdna3RegMode", o.coopRdna3RegMode);
		f("CoopMatTune", o.coopMatTune);
		f("CoopLayerBench", o.coopLayerBench);
		f("WmmaGpuBench", o.wmmaGpuBench);
		f("NvDlss", o.nvDlss);
		f("NvDlssDlls", o.nvDlssDlls);
		f("NvDlssPreset", o.nvDlssPreset);
		f("NvDlssdPreset", o.nvDlssdPreset);
		f("Logging", o.logging);
		f("CrashMiniDump", o.crashMiniDump);
		f("FreezeStacks", o.freezeStacks);
		f("ForceDRED", o.forceDred);
		f("CurvedFrames", CurvedFrames::gOn);
		f("StillShadows", StillShadows::gOn);
		f("SharperEdge", SharperEdge::gOn);
		f("RayReconstructionStability", rr::options.stability);
		f("RayReconstructionDetail", rr::options.detail);
		f("RayReconstructionMarked", rr::options.marked);
		f("RayReconstructionDiffuse", rr::options.diffuse);
		f("RayReconstructionReflections", rr::options.reflections);
		f("RayReconstructionParticles", rr::options.particles);
		f("OpenRrMode", open_rr::options.mode);
		f("OpenRrMarked", open_rr::options.marked);
		f("OpenRrSkin", open_rr::options.skin);
		f("OpenRrEven", open_rr::options.even);
		f("SsgiStates", xemfg_ssgi::route::states);
		f("Light and reflections", xemfg_ssgi::route::choice); // all keys that begin with Ssgi and Ssr in one
	}

	// The switches that only the ini has
	constexpr const char* kIniSwitches[] = { "RayReconstruction", "OwnRr", "OpenRr" };

	// What the settings were, for Undo and for how many a button changed
	struct Before
	{
		struct Value { bool inIni = false, isSwitch = false; int32_t is = 0; };
		std::unordered_map<std::string, Value> ini;
		std::unordered_map<std::string, int64_t> live;
		Plugin::Path path = Plugin::Path::Fallback;
		bool pathExplicit = false, shareFlowsExplicit = false;
	};

	Before::Value ReadIni(const char* key, bool isSwitch)
	{
		Before::Value v;
		v.isSwitch = isSwitch;
		if (isSwitch)
		{
			v.is = api->GetBool(self, key, false) ? 1 : 0;
			v.inIni = api->GetBool(self, key, true) == (v.is != 0);
		}
		else
		{
			v.is = api->GetInt(self, key, -1000);
			v.inIni = v.is != -1000 || api->GetInt(self, key, -1001) == -1000;
		}
		return v;
	}

	Before TakeBefore()
	{
		Before b;
		std::unordered_set<std::string> switches{ "Ssgi", "Ssr", "D3D12NativeWmma" };
		for (const char* key : kIniSwitches)
		{
			switches.insert(key);
			b.live[key] = api->GetBool(self, key, false) ? 1 : 0;
		}
		EachOption([&](const char* key, auto& option) {
			const auto is = option.load(std::memory_order_relaxed);
			b.live[key] = static_cast<int64_t>(is);
			if constexpr (std::is_same_v<std::remove_cv_t<decltype(is)>, bool>)
				switches.insert(key);
		});
		b.path = Plugin::options.path.load();
		b.pathExplicit = Plugin::options.pathExplicit.load();
		b.shareFlowsExplicit = Plugin::options.shareFlowsExplicit.load();
		b.live["NetworkPath"] = b.pathExplicit ? static_cast<int64_t>(b.path) : -1;
		for (const char* key : kAllKeys)
			b.ini[key] = ReadIni(key, switches.contains(key));
		return b;
	}

	void PutIntoIni(const char* key, const Before::Value& v)
	{
		if (!v.inIni)
			api->ResetValue(self, key);
		else if (v.isSwitch)
			api->SetBool(self, key, v.is != 0);
		else
			api->SetInt(self, key, v.is);
	}

	void PutBack(const Before& b)
	{
		for (const auto& [key, value] : b.ini)
			PutIntoIni(key.c_str(), value);
		EachOption([&](const char* key, auto& option) {
			using T = std::remove_cv_t<decltype(option.load())>;
			option.store(static_cast<T>(b.live.at(key)), std::memory_order_relaxed);
		});
		Plugin::options.path = b.path;
		Plugin::options.pathExplicit = b.pathExplicit;
		Plugin::options.shareFlowsExplicit = b.shareFlowsExplicit;
	}

	// What has to be told of a change
	void TellOfOptions()
	{
		ApplyNvDlss();
		xefg_dp4a_port::SetUNetScale(Plugin::options.unetScale.load(std::memory_order_relaxed));
		xefg_dp4a_port::SetUNetSideHalf(Plugin::options.unetSideHalf.load(std::memory_order_relaxed));
		xefg_dp4a_port::SetDeepReuse(Plugin::options.deepReuse.load(std::memory_order_relaxed) + 1);
		xefg_dp4a_port::SetCoarseReuse(Plugin::options.coarseReuse.load(std::memory_order_relaxed) + 1);
		xefg_wmma::SetAcoUNet(Plugin::options.acoUNet.load(std::memory_order_relaxed));
		xefg_dp4a_port::SetAcoKernels(Plugin::options.acoUNet.load(std::memory_order_relaxed));
		xefg_wmma::SetAcoCompose(Plugin::options.acoCompose.load(std::memory_order_relaxed));
		xefg_dp4a_port::ConfigureFastNetworks(Plugin::options.fastNetworksD3d12.load(std::memory_order_relaxed), {});
		CurvedFrames::gCamera.store(CurvedFrames::Camera::Unknown, std::memory_order_relaxed);
		CurvedFrames::gFrames.store(0u, std::memory_order_relaxed);
		Pacing::HostPresentWait::RefreshPolicy();
		Log::SetEnabled(Plugin::options.logging.load(std::memory_order_relaxed));
		Log::SetCrashMiniDumpEnabled(Plugin::options.crashMiniDump.load(std::memory_order_relaxed));
	}

	// One of the three buttons, or Undo. The standalone's own settings go along (PerfOptions.h)
	void PressPreset(int pressed)
	{
		static Before undo;
		const bool isD3D12 = Plugin::activeApi.load(std::memory_order_acquire) != Plugin::ActiveApi::Vulkan;
		const Before before = TakeBefore();
		const bool back = pressed == xefg_perf::kUndoPreset;
		std::string locked;
		if (back)
			PutBack(undo);
		else
		{
			const auto preset = static_cast<xefg_perf::Preset>(pressed);
			if (preset == xefg_perf::Preset::Default)
				ResetEverything(isD3D12);
			EachOption([&](const char* key, auto& option) {
				const xefg_perf::Setting* const s = xefg_perf::Find(key);
				using T = std::remove_cv_t<decltype(option.load())>;
				// The standalone holds some keys at a value of its own, whatever is asked for (PluginBridge.cpp)
				const auto held = [&] {
					const auto was = before.ini.find(key);
					return was != before.ini.end() && was->second.inIni && ReadIni(key, was->second.isSwitch).inIni;
				};
				if (s == nullptr)
				{
					if (preset == xefg_perf::Preset::Default && held())
						option.store(static_cast<T>(before.live.at(key)), std::memory_order_relaxed);
					return;
				}
				if (s->variable != nullptr && GetEnvironmentVariableA(s->variable, nullptr, 0u) > 1u)
				{
					locked += (locked.empty() ? "" : ", ") + std::string(key);
					option.store(static_cast<T>(before.live.at(key)), std::memory_order_relaxed);
					PutIntoIni(key, before.ini.at(key));
					return;
				}
				const int32_t is = s->For(preset);
				if (is == xefg_perf::kKeep)
					return;
				option.store(static_cast<T>(is), std::memory_order_relaxed);
				PutIntoIni(key, { is != s->own, std::is_same_v<T, bool>, is });
				if (is == s->own && held())
					option.store(static_cast<T>(before.live.at(key)), std::memory_order_relaxed);
				if (std::string_view(key) == "ShareFlows")
					Plugin::options.shareFlowsExplicit = false;
			});
			api->SetInt(self, "HudTierModeVersion", HudTier::kHudTierModeVersion); // or a Tier 4 chosen next would be taken for the old Off
			undo = before;
		}
		TellOfOptions();

		xefg_perf::PresetCounts counts = xefg_perf::gPressHere != nullptr ? xefg_perf::gPressHere(pressed) : xefg_perf::PresetCounts{};
		const Before now = TakeBefore();
		for (const auto& [key, is] : now.live)
			if (is != before.live.at(key))
			{
				++counts.changed;
				counts.atStart += xefg_perf::WaitsForStart(key, isD3D12) ? 1u : 0u;
			}
		std::string news = std::format("{}: ", back ? "Undo" : xefg_perf::kPresetTexts[pressed].name);
		if (counts.changed == 0u)
			news += "nothing had to be changed.";
		else
		{
			news += std::format("{} setting{} changed. ", counts.changed, counts.changed == 1u ? "" : "s");
			news += xefg_perf::gPressHere != nullptr ? "Kept when you close this menu." :
				std::format("Click 'Save Settings' to keep {} for the next start of the game.", counts.changed == 1u ? "it" : "them");
			if (counts.atStart != 0u)
				news += std::format(" {} of them only count{} after a restart.", counts.atStart, counts.atStart == 1u ? "s" : "");
		}
		if (!locked.empty())
			news += std::format(" Left as they are, because environment variables set them: {}.", locked);
		xefg_perf::gPresetNews = std::move(news);
		xefg_perf::gPresetUndo = back ? nullptr : xefg_perf::kPresetTexts[pressed].name;
		unsavedSettings = unsavedSettings || counts.changed != 0u;
		lastNoticeKind = NoticeKind::None;
	}

	// What the Status section and Vulkan's say now, a line for each of their texts, for the report. They draw as ever, into an OptiScaler that writes it down
	std::string StatusAsText()
	{
		static std::string lines;
		static bool beside = false;
		static OptiPluginApi writer{}; // it stays: another thread may ask for a setting by it meanwhile
		static const auto text = [](const char* t) {
			lines.append(lines.empty() ? "" : beside ? " | " : "\n").append(t ? t : "");
			beside = false;
		};
		lines.clear();
		beside = false;
		std::memcpy(&writer, api, (std::min)(static_cast<size_t>(api->size), sizeof(writer))); // an older OptiScaler has a shorter one
		writer.Section = writer.Text = writer.TextDisabled = [](const char* t) { text(t); };
		writer.TextColored = [](float, float, float, float, const char* t) { text(t); };
		writer.Separator = writer.Spacing = [] {};
		writer.SameLine = [] { beside = true; };
		writer.Disabled = [](bool) {};
		writer.ItemTooltip = [](const char*) {};
		writer.Button = [](const char*) { return false; };
		writer.Checkbox = [](const char* label, bool* on) { text((std::string(label ? label : "") + (*on ? ": on" : ": off")).c_str()); return false; };
		{
			struct Drawing
			{
				const OptiPluginApi* const menu = std::exchange(api, &writer);
				~Drawing() { api = menu; }
			} drawing;
			DrawStatus();
			if (VulkanRuntime::Built() && Plugin::activeApi.load(std::memory_order_acquire) != Plugin::ActiveApi::D3D12)
				DrawVulkanRuntime();
		}
		if (unsavedSettings)
			text("Settings were changed in the menu and not saved, so the ini doesn't have them");
		return lines;
	}

	void DrawSettings()
	{
		const auto readEnvOverride = [](const wchar_t* name, int& outVal) noexcept -> bool {
			wchar_t buf[32]{};
			const DWORD len = GetEnvironmentVariableW(name, buf, static_cast<DWORD>(std::size(buf)));
			if (len == 0 || len >= std::size(buf))
				return false;
			const std::wstring_view sv(buf, len);
			if (sv == L"0" || sv == L"off" || sv == L"OFF" || sv == L"false" || sv == L"FALSE")
			{
				outVal = 0;
				return true;
			}
			if (sv == L"1" || sv == L"2" || sv == L"on" || sv == L"ON" || sv == L"true" || sv == L"TRUE")
			{
				outVal = (sv == L"2") ? 2 : 1;
				return true;
			}
			return false;
		};

		api->Section("Settings");
		DrawLanguage();

		const auto curApi = Plugin::activeApi.load(std::memory_order_acquire);
		const bool isD3D12 = (curApi == Plugin::ActiveApi::D3D12);
		const bool isVulkan = (curApi == Plugin::ActiveApi::Vulkan);

		// Immediate per-click notifications (OptiScaler-style):
		// - Live settings: confirm immediate change & remind to click 'Save Settings' for next launch
		// - Game-restart settings: remind to click 'Save Settings' and restart the game (both ON and OFF)
		// - PC-restart settings: remind to restart Windows
		const bool bridgeRestartNeeded = initialVkWmmaCaptured &&
			(Plugin::options.d3d12VulkanWmmaBridge.load(std::memory_order_relaxed) != initialVkWmmaBridge);
		const bool defaultNativeForGpu = xefg_wmma::IsRdna4() || (xefg_wmma::IsRdna3() && !xefg_wmma::IsRdna3Igpu());
		const int32_t curNativeMode = Plugin::options.d3d12NativeWmmaMode.load(std::memory_order_relaxed);
		const bool curNativeEff = (curNativeMode < 0) ? defaultNativeForGpu : (curNativeMode > 0);
		const bool initNativeEff = (initialD3D12NativeWmmaMode < 0) ? defaultNativeForGpu : (initialD3D12NativeWmmaMode > 0);
		const bool nativeWmmaRestartNeeded = initialVkWmmaCaptured && (curNativeEff != initNativeEff);
		const bool queueRestartNeeded = initialVkWmmaCaptured &&
			(Plugin::options.wmmaQueueMode.load(std::memory_order_relaxed) != initialWmmaQueueMode);
		const bool gpuBenchRestartNeeded = initialVkWmmaCaptured &&
			(Plugin::options.wmmaGpuBench.load(std::memory_order_relaxed) != initialWmmaGpuBench);
		const bool layerBenchRestartNeeded = initialVkWmmaCaptured &&
			(Plugin::options.coopLayerBench.load(std::memory_order_relaxed) != initialCoopLayerBench);
		const bool gameRestartNeeded = bridgeRestartNeeded || nativeWmmaRestartNeeded || queueRestartNeeded || gpuBenchRestartNeeded || layerBenchRestartNeeded;
		const bool showRestartGameNotice = gameRestartNeeded || lastNoticeKind == NoticeKind::RestartGame;
		bool pcRestartNeeded = false;
		{
			std::scoped_lock lock(amdFlipMeterMutex);
			pcRestartNeeded = amdFlipMeterState.rebootRecommended;
		}

		if (lastNoticeKind == NoticeKind::LiveSaved && !lastNoticeFeature.empty())
		{
			Green(std::format("{}: applied immediately! Click 'Save Settings' to keep for next launch.", lastNoticeFeature).c_str());
		}
		else if (lastNoticeKind == NoticeKind::LiveTemp && !lastNoticeFeature.empty())
		{
			Green(std::format("{}: applied immediately (temporary test mode, not saved).", lastNoticeFeature).c_str());
		}

		if (showRestartGameNotice)
		{
			const std::string restartLabel = (lastNoticeKind == NoticeKind::RestartGame && !lastNoticeFeature.empty())
				? lastNoticeFeature
				: (bridgeRestartNeeded ? std::string("Hardware WMMA acceleration (D3D12)")
				   : (nativeWmmaRestartNeeded ? std::string("D3D12 Native WMMA")
				      : (queueRestartNeeded ? std::string("WMMA GPU queue (D3D12)")
				      : (gpuBenchRestartNeeded ? std::string("WMMA GPU bench (log)")
				         : std::string("Per-layer AI timing (Benchmark)")))));
			Yellow(std::format("{}: click 'Save Settings' and restart the game to apply.", restartLabel).c_str());
		}
		if (pcRestartNeeded)
			Yellow("AMD RDNA 4 Flip Meter: updated — restart your PC (Windows) to activate.");

		static constexpr const char* PathNames[] = { "XMX Port", "CUDA", "Fallback (DP4a)", "XMX (native)", "WMMA", "DP4A Performance" };
		const bool cudaDisabled = Plugin::cudaSupport.load() == Plugin::CudaSupport::Unsupported;
		const bool xmxDisabled = Plugin::xmxSupport.load() != Plugin::XmxSupport::Supported;
		const bool wmmaDisabled = Plugin::wmmaSupport.load() == Plugin::WmmaSupport::Unsupported;

		int32_t path = (int32_t)Plugin::options.path.load();

		// A saved choice the GPU doesn't support runs something else; auto-switch to the fallback model and notify.
		// Never resolve or overwrite NetworkPath before frame generation has identified the active backend (Idle).
		const bool backendKnown = Plugin::MenuShouldResolvePath(curApi);
		const bool xmxReady = !xmxDisabled;
		const bool cudaReady = Plugin::cudaSupport.load() == Plugin::CudaSupport::Supported;
		const bool wmmaReady = Plugin::wmmaSupport.load() == Plugin::WmmaSupport::Supported;
		const bool pathExplicit = Plugin::options.pathExplicit.load(std::memory_order_relaxed);
		const auto vkDp4aState = Plugin::vulkanDp4aPerfState.load(std::memory_order_acquire);
		const bool autoRdna2 = !pathExplicit && isD3D12 && xefg_wmma::IsRdna2();
		if (backendKnown)
		{
			const auto resolvedPath = Plugin::ResolveMenuPath((Plugin::Path)path, curApi,
				Plugin::gpuVendorId.load(std::memory_order_relaxed), xmxReady, cudaReady, wmmaReady, true, autoRdna2, vkDp4aState);
			if ((int32_t)resolvedPath != path)
			{
				if (pathExplicit)
					Plugin::RecordPathFallback((Plugin::Path)path, resolvedPath);
				path = (int32_t)resolvedPath;
				Plugin::options.path = resolvedPath;
				// An Auto path is not the user's choice: storing it would make NetworkPath explicit after the next
				// "Save Settings" and turn the Auto rules (RDNA 2 DP4A Performance, no fallback notice) off for good.
				if (pathExplicit)
					api->SetInt(self, "NetworkPath", path);
			}
		}

		const auto uiVis = VulkanPolicy::ComputeUiFeatureVisibility(
			Plugin::gpuVendorId.load(std::memory_order_relaxed), isD3D12, isVulkan, wmmaDisabled, WineCompat::IsWineOrProton());
		const bool disabled[] = {
			Plugin::MenuPathDisabled(Plugin::Path::XmxPort, curApi, xmxDisabled, cudaDisabled, wmmaDisabled, vkDp4aState),
			Plugin::MenuPathDisabled(Plugin::Path::Cuda, curApi, xmxDisabled, cudaDisabled, wmmaDisabled, vkDp4aState),
			Plugin::MenuPathDisabled(Plugin::Path::Fallback, curApi, xmxDisabled, cudaDisabled, wmmaDisabled, vkDp4aState),
			Plugin::MenuPathDisabled(Plugin::Path::XmxNative, curApi, xmxDisabled, cudaDisabled, wmmaDisabled, vkDp4aState),
			Plugin::MenuPathDisabled(Plugin::Path::Wmma, curApi, xmxDisabled, cudaDisabled, wmmaDisabled, vkDp4aState),
			Plugin::MenuPathDisabled(Plugin::Path::Dp4aPerformance, curApi, xmxDisabled, cudaDisabled, wmmaDisabled, vkDp4aState),
		};

		// AMD RDNA 3/4 WMMA uses Stride 4 (16B aligned) exclusively; keep stride mode pinned to 0.
		if (Plugin::options.wmmaLdsStride.load(std::memory_order_relaxed) != 0)
		{
			Plugin::options.wmmaLdsStride.store(0, std::memory_order_relaxed);
			VulkanPolicy::SetWmmaLdsStrideMode(0);
			Plugin::options.coopFlowLdsMode.store(0, std::memory_order_relaxed);
			VulkanPolicy::SetFlowLdsMode(VulkanPolicy::FlowLdsMode::Double);
			Plugin::options.coopUpSkipCache.store(false, std::memory_order_relaxed);
			VulkanPolicy::SetUpSkipCacheEnabled(false);
		}

		bool vkWmmaBridge = Plugin::options.d3d12VulkanWmmaBridge;
		bool hudlessUi = Plugin::options.hudlessUi;

		if (Group("network", "Network & routes", true))
		{
			if (api->Combo("Network path", &path, PathNames, 6, disabled))
			{
				Plugin::ClearPathFallback();
				Plugin::options.path = (Plugin::Path)path;
				Plugin::options.pathExplicit = true;
				api->SetInt(self, "NetworkPath", path);
				NotifySettingChanged(NoticeKind::LiveSaved, "Network path");
			}
			if (!backendKnown)
				api->TextDisabled("Network path is checked when frame generation starts.");
			if (Plugin::options.pathExplicit.load(std::memory_order_relaxed))
			{
				const int32_t fbFrom = Plugin::fallbackFromPath.load(std::memory_order_relaxed);
				const int32_t fbTo = Plugin::fallbackToPath.load(std::memory_order_relaxed);
				if (fbFrom >= 0 && fbFrom < 6 && fbTo >= 0 && fbTo < 6 && fbFrom != fbTo)
				{
					Yellow(std::format("Model '{}' is not supported on this GPU; automatically switched to '{}'.",
						PathNames[fbFrom], PathNames[fbTo]).c_str());
				}
			}
			HelpMarker("Picks which AI engine on your graphics card creates extra frames.\n"
					   "- WMMA: Recommended on AMD. RDNA 3 & 4 use D3D12 Native WMMA (Cooperative Matrix cores: YES)\n"
					   "  with the Vulkan bridge as fallback; RDNA 2 uses D3D12 DP4a / dot4 (Cooperative Matrix cores: NO).\n"
					   "- CUDA: Fastest on NVIDIA RTX cards.\n"
					   "  WMMA on NVIDIA RTX: SM 6.10 LinAlg 16x32x8 (Cooperative Matrix cores: YES); needs Agility SDK 1.621+\n"
					   "  and a driver with LinAlg; used when chosen, or when CUDA is unavailable.\n"
					   "- XMX (native): Best on Intel Arc cards.\n"
					   "- Fallback (DP4a): Safest backup if a game freezes or crashes (no need to delete folders).\n"
					   "- XMX Port: Stock D3D12 DXIL ported model (original shaders, no WMMA or dot4 override).\n"
					   "- DP4A Performance: Model 18 with ShareFlows, FlowUp, and padded splat (no matrix cores; recommended for RDNA 2).");
			if (const auto* overlapHint = QueueHooks::OverlapLatchHint())
			{
				Yellow(overlapHint);
				if (api->Button("Retry next launch##OverlapRetry"))
					QueueHooks::RetryOverlapNextLaunch();
			}
			if (path == (int32_t)Plugin::Path::Dp4aPerformance)
			{
				const auto hint = xefg_dp4a_perf::GetMenuHint();
				if (!hint.empty())
					Yellow(hint.c_str());
				const auto dp4aSt = xefg_dp4a_perf::GetRuntimeStatus();
				if (dp4aSt.observed && !dp4aSt.paddedSplat && !xefg_dp4a_perf::IsLatchedOff() && !xefg_dp4a_perf::IsFallenBack())
				{
					std::string xefgVer;
					if (XeFG::State() == XeFG::LoadState::Loaded)
					{
						const auto& lib = XeFG::Library();
						xefgVer = std::format("{}.{}.{}", lib.major, lib.minor, lib.patch);
					}
					api->Text(xefg_dp4a_perf::FormatPaddedSplatUnavailableInfo(xefgVer).c_str());
				}
				if (const std::string speed = xefg_dp4a_port::GetUNetModel() == MfgKernels::Dp4aModel ? xefg_dp4a_port::GetPortSpeed() : ""; !speed.empty())
					api->Text(("DP4A networks: on" + speed).c_str());
				if (xefg_dp4a_perf::ShouldShowRetryButton(path, xefg_dp4a_perf::IsLatchedOff(), xefg_dp4a_perf::IsFallenBack()))
				{
					if (api->Button("Retry##Dp4aPerfRetry"))
					{
						xefg_dp4a_perf::RetryAfterLatch();
					}
					HelpMarker("Clears the DP4A Performance crash latch and retries immediately.\n"
							   "If the game crashes again within the first ~120 frames, it will pause again.");
				}
			}
			if (const std::string leftOut = xefg_dp4a_perf::KernelsLeftOut(); !leftOut.empty())
			{
				Yellow(std::format("The game closed while the driver was at these shaders, so they are left out: {}", leftOut).c_str());
				if (api->Button("Try them again at the next start##Dp4aKernels"))
					xefg_dp4a_perf::RetryKernels();
				HelpMarker("The rest of DP4A Performance runs. For what is left out, the usual shaders or XeFG's own do the work, with the same picture and a little slower.\n"
						   "After two starts without them the mod tries them again by itself, one at each start.");
			}
			if (!wmmaDisabled && isD3D12)
			{
				const auto wmmaBackend = VulkanPolicy::ResolveWmmaD3D12Backend(
					true,
					xefg_wmma::NativeWmmaActive(),
					xefg_wmma::UsesD3D12Dot4Override(),
					D3D12VulkanWmma::Active());
				if (wmmaBackend == VulkanPolicy::WmmaD3D12Backend::NativeWmma)
					api->Text("WMMA backend: D3D12 native primary (Cooperative Matrix cores: YES)");
				else if (wmmaBackend == VulkanPolicy::WmmaD3D12Backend::VulkanBridge)
					api->Text("WMMA backend: Vulkan bridge fallback (Cooperative Matrix cores: YES)");
				else if (wmmaBackend == VulkanPolicy::WmmaD3D12Backend::Dot4)
					api->Text(xefg_wmma::Rdna2DefaultStockActive()
						? "WMMA backend: stock (rdna2_default; XEFG_RDNA2_DOT4=1 to enable dot4)"
						: "WMMA backend: D3D12 DP4a / dot4 (Cooperative Matrix cores: NO)");
			}

			if (uiVis.showAmdWmmaD3D12)
			{
				{
					ScopedDisable dis(isVulkan);
					if (api->Checkbox("Hardware WMMA acceleration (D3D12)", &vkWmmaBridge))
					{
						Plugin::options.d3d12VulkanWmmaBridge = vkWmmaBridge;
						api->SetBool(self, "D3D12VulkanWmmaBridge", vkWmmaBridge);
						NotifySettingChanged(NoticeKind::RestartGame, "Hardware WMMA acceleration (D3D12)");
					}
				}
				HelpMarker("Lets DirectX 12 games use faster hardware AI acceleration (WMMA) on AMD cards.\n"
						   "Keep ON for best speed; turn OFF if a specific game freezes or crashes.\n"
						   "Requires clicking 'Save Settings' and restarting the game.");
				if (bridgeRestartNeeded)
				{
					api->SameLine();
					Yellow("(Save Settings & restart game)");
				}

				bool d3d12NativeWmma = curNativeEff;
				{
					ScopedDisable dis(isVulkan);
					if (api->Checkbox("D3D12 Native WMMA (RDNA 3 & 4 Default)", &d3d12NativeWmma))
					{
						Plugin::options.d3d12NativeWmmaMode.store(d3d12NativeWmma ? 1 : 0, std::memory_order_relaxed);
						api->SetBool(self, "D3D12NativeWmma", d3d12NativeWmma);
						NotifySettingChanged(NoticeKind::RestartGame, "D3D12 Native WMMA");
					}
				}
				HelpMarker("Primary WMMA backend on AMD RDNA 3 & RDNA 4 (ON by default, runs directly on D3D12).\n"
						   "RDNA 4: AMD Driver Ext (wmma\\amd_ext) -> SM 6.10 LinAlg (wmma\\linalg) -> Vulkan bridge fallback.\n"
						   "RDNA 3: AMD Driver Ext (wmma\\amd_ext_rdna3) -> Vulkan bridge fallback.\n"
						   "Turn OFF, 'Save Settings' and restart the game to force the Vulkan WMMA bridge fallback.");
				if (nativeWmmaRestartNeeded)
				{
					api->SameLine();
					Yellow("(Save Settings & restart game)");
				}
				// Only when native WMMA would actually run: AMD RDNA 4, or discrete RDNA 3 (iGPUs stay on dot4).
				const bool nativeArch = xefg_wmma::IsRdna4() || (xefg_wmma::IsRdna3() && !xefg_wmma::IsRdna3Igpu());
				if (!isVulkan && curNativeEff && nativeArch)
				{
					const auto& uiDiag = GetUiDiagnostics();
					const bool rdna4 = xefg_wmma::IsRdna4();
					const char* expectedSubdir = rdna4 ? "amd_ext" : "amd_ext_rdna3";
					const auto expectedCount = rdna4 ? uiDiag.amdExt : uiDiag.amdExtRdna3;
					// RDNA 4 still tries SM 6.10 LinAlg before the bridge when its 17 shaders are present.
					const char* fallback = (rdna4 && uiDiag.linAlg.Complete()) ? "SM 6.10 LinAlg, then Vulkan bridge" : "Vulkan bridge";
					if (!expectedCount.Complete())
					{
						const auto missingMsg = PluginDiagnostics::FormatMissingShadersWarning(expectedSubdir, expectedCount, fallback);
						Yellow(missingMsg.c_str());
						api->ItemTooltip(
							"Native D3D12 WMMA requires all 17 compiled layer shaders in xefg_mfg_programs\\wmma\\.\n"
							"Copy the matching amd_ext (RDNA 4) or amd_ext_rdna3 (RDNA 3) folder from the release zip.");
					}
				}

				static const char* const WmmaQueueNames[] = {
					"Auto (Recommended)",
					"Async Compute (Family 1)",
					"Graphics (Family 0)"
				};
				int32_t wmmaQueueMode = std::clamp(Plugin::options.wmmaQueueMode.load(std::memory_order_relaxed), 0, 2);
				{
					ScopedDisable dis(isVulkan || !vkWmmaBridge);
					if (api->Combo("WMMA GPU queue (D3D12)", &wmmaQueueMode, WmmaQueueNames, 3, nullptr))
					{
						Plugin::options.wmmaQueueMode.store(wmmaQueueMode, std::memory_order_relaxed);
						api->SetInt(self, "D3D12VulkanWmmaQueue", wmmaQueueMode);
						NotifySettingChanged(NoticeKind::RestartGame, "WMMA GPU queue (D3D12)");
					}
				}
				HelpMarker("Chooses which lane on your AMD graphics card runs the AI frames in DX12 games.\n"
						   "- Auto (Recommended): Picks the fastest tested setting for your GPU\n"
						   "  (Graphics on RX 9000 / RDNA 4; Async Compute on RX 7000 / RDNA 3).\n"
						   "- Async Compute (Family 1): Runs AI work on a separate background lane.\n"
						   "- Graphics (Family 0): Runs AI work on the main graphics lane (faster on some setups).\n"
						   "Requires clicking 'Save Settings' and restarting the game.");
				if (queueRestartNeeded)
				{
					api->SameLine();
					Yellow("(Save Settings & restart game)");
				}
			}

		}

		if (Group("perf_same_img", "Performance", false))
		{
			// 1. FG overlap (DX12)
			{
				int envOv = 0;
				const bool envLocked = readEnvOverride(L"XEFG_OVERLAP", envOv);
				bool ovOn = envLocked ? envOv != 0 : Plugin::options.overlapMode.load(std::memory_order_relaxed) != 0;
				{
					ScopedDisable dis(envLocked);
					if (api->Checkbox("FG overlap (DX12)", &ovOn))
					{
						auto next = ReadPerfOptions();
						next.overlapMode = ovOn ? 2 : 0;
						StorePerfOptions(next);
						NotifySettingChanged(NoticeKind::RestartGame, "FG overlap (DX12)");
					}
				}
				std::string ovReason;
				const bool ovActive = QueueHooks::IsOverlapRuntimeAvailable(/*isHost=*/true, ovReason) ||
					QueueHooks::IsOverlapRuntimeAvailable(/*isHost=*/false, ovReason);
				api->SameLine();
				api->Text(ovActive ? "on" : ("off: " + (ovReason.empty() ? "inactive" : ovReason)).c_str());
				HelpFor("Overlap", envLocked
					? "Overridden by XEFG_OVERLAP environment variable. Applies after game restart."
					: "Lets the game start its next frame while XeFG finishes generating the previous one (DX12). Applies after game restart.");

				// 1b. Its pacing (O1b)
				int envPace = 0;
				const bool paceLocked = readEnvOverride(L"XEFG_OVERLAP_PACING", envPace);
				bool paceOn = QueueHooks::IsOverlapPacingEnabled();
				{
					ScopedDisable dis(paceLocked || !ovOn);
					if (api->Checkbox("Even frame pacing with FG overlap (Experimental)", &paceOn))
					{
						Plugin::options.overlapPacing.store(paceOn, std::memory_order_relaxed);
						api->SetBool(self, "OverlapPacing", paceOn);
						NotifySettingChanged(NoticeKind::LiveSaved, "Even frame pacing with FG overlap");
					}
				}
				const auto paceSt = QueueHooks::GetOverlapPacingStatus();
				api->SameLine();
				api->Text(paceSt.active ? "on" : (paceSt.reason == "off" ? "off" : ("off: " + paceSt.reason).c_str()));
				HelpFor("OverlapPacing", paceLocked
					? "Overridden by XEFG_OVERLAP_PACING environment variable. Keeps the game from queueing more than one frame while FG overlap is on. Not tested in games yet."
					: "Keeps the game from queueing more than one frame while FG overlap is on. Smoother frame times, may cost a little FPS. Not tested in games yet.");
			}

			// 2. Rewritten warp (Vulkan)
			{
				int envW = 0;
				const bool envLocked = readEnvOverride(L"XEFG_DELTA_WARP", envW);
				bool wVk = envLocked ? envW != 0 : Plugin::options.rewrittenWarp.load(std::memory_order_relaxed);
				{
					ScopedDisable dis(envLocked);
					if (api->Checkbox("Rewritten warp (Vulkan)", &wVk))
					{
						auto next = ReadPerfOptions();
						next.rewrittenWarp = wVk;
						StorePerfOptions(next);
						NotifySettingChanged(NoticeKind::RestartGame, "Rewritten warp (Vulkan)");
					}
				}
				const auto wst = VulkanRuntime::GetDeltaWarpStatus();
				const std::string wLabel = wst.active ? "on" : ("off: " + (wst.reason.empty() ? "not_active" : wst.reason));
				api->SameLine();
				api->Text(wLabel.c_str());
				HelpFor("RewrittenWarp", envLocked
					? "Overridden by XEFG_DELTA_WARP environment variable. Applies after game restart."
					: "Replaces XeFG's warp in Vulkan games, DP4A models only. Measured on RDNA 2 on Linux (RADV); for Windows and\n"
					  "other GPUs also turn on the option below. Applies after game restart.");
			}

			// 2b. The Vulkan rewrites on any GPU and driver. The key and the variable are from when it was for AMD's only
			{
				int envAny = 0;
				const bool envLocked = readEnvOverride(L"XEFG_VK_WARP_ANY_AMD", envAny);
				bool anyAmd = envLocked ? envAny != 0 : Plugin::options.vulkanWarpAnyAmd.load(std::memory_order_relaxed);
				{
					ScopedDisable dis(envLocked);
					if (api->Checkbox("Vulkan warp options on any GPU (Experimental)", &anyAmd))
					{
						Plugin::options.vulkanWarpAnyAmd.store(anyAmd, std::memory_order_relaxed);
						api->SetBool(self, "VulkanWarpAnyAmd", anyAmd);
						NotifySettingChanged(NoticeKind::RestartGame, "Vulkan warp options on any GPU");
					}
				}
				HelpFor("VulkanWarpAnyAmd", "Lets \"Rewritten warp\", \"Warp colors in composition\" and \"Faster motion splat\" run in Vulkan games on\n"
					  "Windows and on GPUs other than the RX 6700 series, NVIDIA's and Intel's too. Nobody has tested or measured them there.\n"
					  "DP4A models only. If the game crashes, they stay off the next time. Applies after game restart.");
			}

			// 2b2. RTX Remix, which the mod leaves alone otherwise as every DXVK
			{
				int envRemix = 0;
				const bool envLocked = readEnvOverride(L"XEFG_REMIX_FRAMES", envRemix);
				bool remix = envLocked ? envRemix != 0 : Plugin::options.remixFrames.load(std::memory_order_relaxed);
				{
					ScopedDisable dis(envLocked);
					if (api->Checkbox("Frames in games with RTX Remix (Vulkan, Experimental)", &remix))
					{
						Plugin::options.remixFrames.store(remix, std::memory_order_relaxed);
						api->SetBool(self, "RemixFrames", remix);
						NotifySettingChanged(NoticeKind::RestartGame, "Frames in games with RTX Remix");
					}
				}
				HelpFor("RemixFrames", "RTX Remix (Portal with RTX, Half-Life 2 RTX) draws with Vulkan and asks for DLSS Frame Generation itself. The mod leaves it alone as it leaves\n"
						   "every DXVK alone; with this it gets ready for it as for a Vulkan game. Nobody has tried it in such a game yet, only with a made-up one.\n"
						   "If the game doesn't start any more, put RemixFrames=false into the ini file. Applies after game restart.");
			}

			// 2c. The game's own ray queries, not the frames
			if (uiVis.showVulkanAmdAntiLag)
			{
				int envRays = 0;
				const bool envLocked = readEnvOverride(L"XEFG_VK_RT_WAVE32", envRays);
				bool rays = envLocked ? envRays != 0 : Plugin::options.vkRayQueryWave32.load(std::memory_order_relaxed);
				{
					ScopedDisable dis(envLocked);
					if (api->Checkbox("Game's ray queries 32 lanes wide (Vulkan, AMD, Experimental)", &rays))
					{
						Plugin::options.vkRayQueryWave32.store(rays, std::memory_order_relaxed);
						api->SetBool(self, "VkRayQueryWave32", rays);
						NotifySettingChanged(NoticeKind::RestartGame, "Ray queries 32 lanes wide");
					}
				}
				HelpFor("VkRayQueryWave32", "For Vulkan games with ray tracing in compute shaders, on RX 5000 and newer. The picture is the same; whether it is faster depends on\n"
						   "the game: most new ones run that way already. Compare the frame rate with and without it.\n"
						   "In games with RTX Remix (Portal with RTX) it lets Remix trace rays for only a part of the pixels, as on RTX cards: faster. Far textures\n"
						   "that are black on Radeon are repaired too. Not tried with this mod yet. Applies after game restart.");
			}

			// 3. Rewritten warp (DX12, AMD)
			{
				int envW12 = 0;
				const bool envLocked = readEnvOverride(L"XEFG_DELTA_WARP", envW12);
				bool w12 = envLocked ? envW12 != 0 : Plugin::options.rewrittenWarpD3d12.load(std::memory_order_relaxed);
				{
					ScopedDisable dis(envLocked);
					if (api->Checkbox("Rewritten warp (DX12, AMD)", &w12))
					{
						auto next = ReadPerfOptions();
						next.rewrittenWarpD3d12 = w12;
						StorePerfOptions(next);
						NotifySettingChanged(NoticeKind::RestartGame, "Rewritten warp (DX12)");
					}
				}
				const auto wst = xefg_cuda::GetDeltaWarpD3d12Status();
				const std::string times = xefg_warp_times::Says();
				const std::string wLabel = wst.active || !times.empty() || xefg_warp_times::Seen() ? "on" + times : ("off: " + (wst.reason.empty() ? "not_active" : wst.reason));
				api->SameLine();
				api->Text(wLabel.c_str());
				HelpFor("RewrittenWarpD3D12", envLocked
					? "Overridden by XEFG_DELTA_WARP environment variable. (new, untested) Applies after game restart."
					: "XeFG's pass that moves both pictures to the time of the frame, written anew. In the first seconds the mod times it against XeFG's own\n"
					  "in the game, and the one that takes less time stays. With the DP4A models on AMD a pixel in 250 is another, nearly always by 1 of 1023:\n"
					  "nobody sees that. With the CUDA, WMMA and XMX Port models it runs on AMD and NVIDIA, in games with a 10-bit picture: same image.\n"
					  "Applies after game restart.");
			}

			// 3a. Rewritten warp for all models (Experimental) (W16)
			{
				int envWAll = 0;
				const bool envLocked = readEnvOverride(L"XEFG_DELTA_WARP_ALL", envWAll);
				bool wAll = envLocked ? envWAll != 0 : Plugin::options.rewrittenWarpAll.load(std::memory_order_relaxed);
				{
					ScopedDisable dis(envLocked);
					if (api->Checkbox("Rewritten warp for all models (Experimental)", &wAll))
					{
						Plugin::options.rewrittenWarpAll.store(wAll, std::memory_order_relaxed);
						api->SetBool(self, "RewrittenWarpAll", wAll);
						NotifySettingChanged(NoticeKind::RestartGame, "Rewritten warp for all models");
					}
				}
				HelpFor("RewrittenWarpAll", envLocked
					? "Overridden by XEFG_DELTA_WARP_ALL environment variable. Applies after game restart."
					: "Also replaces XeFG's warp in games with an 8-bit picture and, with the DP4A models, in those with a standard depth. In Vulkan games also in the CUDA and WMMA\n"
					  "models. Nearly the same image. New, untested. In DX12 games the mod times it as the one above and keeps the faster one; in Vulkan games it may not be faster.\n"
					  "Applies after game restart.");
			}

			// 3a2. The rewritten warp with constant weights (MfgPort/WarpTimes.h)
			{
				int envConstant = 0;
				const bool envLocked = readEnvOverride(L"XEFG_WARP_CONSTANT_WEIGHTS", envConstant);
				bool constant = envLocked ? envConstant != 0 : Plugin::options.warpConstantWeights.load(std::memory_order_relaxed);
				{
					ScopedDisable dis(envLocked);
					if (api->Checkbox("Constant warp weights (DX12, RTX, Experimental)", &constant))
					{
						Plugin::options.warpConstantWeights.store(constant, std::memory_order_relaxed);
						api->SetBool(self, "WarpConstantWeights", constant);
						NotifySettingChanged(NoticeKind::RestartGame, "Constant warp weights (DX12)");
					}
				}
				api->SameLine();
				api->Text(constant ? xefg_warp_times::SaysConstant().c_str() : "off");
				HelpFor("WarpConstantWeights", envLocked
					? "Overridden by XEFG_WARP_CONSTANT_WEIGHTS environment variable. Applies after game restart."
					: "Tells NVIDIA's driver that the weights of the rewritten warp never change, so that it can build them into the program. The same image.\n"
					  "It needs one of the two settings above, and that one's warp to be on. New, not tried on an RTX card yet. The mod times it in the game\n"
					  "against the warp that runs otherwise, and the one that takes less time stays. Applies after game restart.");
			}

			// 3b. Warp colors in composition (DX12) (W1d)
			{
				int envOpt12 = 0;
				const bool envLocked = readEnvOverride(L"XEFG_OPTICAL_COMPOSE_D3D12", envOpt12);
				bool opt12On = envLocked ? envOpt12 != 0 : Plugin::options.opticalComposeD3d12.load(std::memory_order_relaxed);
				{
					ScopedDisable dis(envLocked);
					if (api->Checkbox("Warp colors in composition (DX12)", &opt12On))
					{
						auto next = ReadPerfOptions();
						next.opticalComposeD3d12 = opt12On;
						StorePerfOptions(next);
						NotifySettingChanged(NoticeKind::RestartGame, "Warp colors in composition (DX12)");
					}
				}
				const auto opt12 = xefg_optical_d3d12::GetStatus();
				std::string o12Label;
				if (opt12.heldBack)
					o12Label = "off: only on where Cleaner UI needs it";
				else if (opt12.enabled && !opt12.stockWarpReason.empty())
					o12Label = "off: " + opt12.stockWarpReason;
				else if (opt12.active && opt12.committed > 0)
					o12Label = opt12.onlyForCleanerUi ? "on for Cleaner UI (map, quads)" : "on (map, quads)";
				else if (opt12.enabled || (opt12On && opt12.reason == "off_in_menu"))
					o12Label = "waiting";
				else
					o12Label = "off: " + (opt12.reason.empty() ? "not_active" : opt12.reason);
				api->SameLine();
				api->Text(o12Label.c_str());
				std::string o12Help = envLocked ? "Overridden by XEFG_OPTICAL_COMPOSE_D3D12 environment variable. " : "";
				o12Help += "Moves the colors of the game's two frames in the last pass, instead of storing them for it. Cleaner UI (Tier 4) turns it on "
					"for itself, where it runs, even if this is off. For all DX12 models, "
					"8-bit and 10-bit output, any GPU. New, untested. Most pixels match or differ by 1/1023. Up to 4/1023 was seen on a few "
					"high-contrast edges on RDNA 2. Other GPUs have not been measured. Applies after game restart.";
				if (opt12.warpProgram != 0u)
					o12Help += "\nXeFG's warp: " + std::to_string(opt12.warpProgram) + ".";
				HelpFor("OpticalComposeD3D12", o12Help.c_str());
			}

			// 3c. Faster motion splat (DX12, DP4A models) (DX-C)
			{
				int envCol12 = 0;
				const bool envLocked = readEnvOverride(L"XEFG_COLUMN_SPLAT_D3D12", envCol12);
				bool col12On = envLocked ? envCol12 != 0 : Plugin::options.columnSplatD3d12.load(std::memory_order_relaxed);
				{
					ScopedDisable dis(envLocked);
					if (api->Checkbox("Faster motion splat (DX12, DP4A models)", &col12On))
					{
						auto next = ReadPerfOptions();
						next.columnSplatD3d12 = col12On;
						StorePerfOptions(next);
						NotifySettingChanged(NoticeKind::RestartGame, "Faster motion splat (DX12)");
					}
				}
				const auto st12 = xefg_optical_d3d12::GetStatus();
				std::string col12Label;
				if (col12On && Plugin::options.halfInputs.load(std::memory_order_relaxed) && Plugin::halfInputsUsable.load(std::memory_order_relaxed))
					col12Label = "rests while Half-res MVs and depth runs"; // FrameGenerator.cpp: its splat has to be padded
				else if (st12.columnSplatActive && st12.columnSplatColumns > 0)
					col12Label = "on";
				else if (st12.columnSplatLearning)
					col12Label = "learning";
				else if (st12.columnSplatActive && st12.columnSplatStock > 0 && st12.columnSplatReason != "ok" && st12.columnSplatReason != "none")
					col12Label = "off: " + st12.columnSplatReason; // it could, but XeFG's splat isn't one that it goes in place of
				else if (st12.columnSplatEnabled || (col12On && st12.columnSplatReason == "off"))
					col12Label = "waiting";
				else
					col12Label = "off: " + (st12.columnSplatReason.empty() ? "off" : st12.columnSplatReason);
				api->SameLine();
				api->Text(col12Label.c_str());
				HelpFor("ColumnSplatD3D12", envLocked
					? "Overridden by XEFG_COLUMN_SPLAT_D3D12 environment variable. Writes half as many motion cells. Quicker, but the edges of what moves are less clean: they get no padding. Needs \"Warp colors in composition (DX12)\" and DP4A models. New, untested. Applies after game restart."
					: "Writes half as many motion cells. Quicker, but the edges of what moves are less clean: they get no padding. Needs \"Warp colors in composition (DX12)\" and DP4A models. New, untested. Applies after game restart.");
			}

			// 3d. Composition in waves of 32 (DX12, RDNA 2) (DX-W)
			if (isD3D12 && xefg_wmma::IsRdna2())
			{
				int envWave = 0;
				const bool envLocked = readEnvOverride(L"XEFG_COMPOSE_WAVE32", envWave);
				bool waveOn = envLocked ? envWave != 0 : Plugin::options.composeWave32.load(std::memory_order_relaxed);
				{
					ScopedDisable dis(envLocked);
					if (api->Checkbox("Composition in waves of 32 (DX12, RDNA 2)", &waveOn))
					{
						Plugin::options.composeWave32.store(waveOn, std::memory_order_relaxed);
						api->SetBool(self, "ComposeWave32", waveOn);
						NotifySettingChanged(NoticeKind::RestartGame, "Composition in waves of 32 (DX12)");
					}
				}
				const auto st12 = xefg_optical_d3d12::GetStatus();
				api->SameLine();
				api->Text(st12.composeWave32Usable ? "on" : (st12.composeWave32Reason == "disabled" ? "off" : ("off: " + st12.composeWave32Reason).c_str()));
				HelpFor("ComposeWave32", envLocked
					? "Overridden by XEFG_COMPOSE_WAVE32 environment variable. Same image. Only for Sharper motion and Tier 4. Faster on Vulkan in Delta-FG's tests, not measured on DX12. Applies after game restart."
					: "Same image. Only for Sharper motion and Tier 4. Faster on Vulkan in Delta-FG's tests, not measured on DX12. Applies after game restart.");
			}

			// 3f. The U-Net of model 16 as one chain on tensor cores (DX12, RTX)
			if (isD3D12 && Plugin::cudaSupport.load(std::memory_order_relaxed) == Plugin::CudaSupport::Supported)
			{
				int envChain = 0;
				const bool envLocked = readEnvOverride(L"XEFG_CUDA_CHAIN", envChain);
				bool chainOn = envLocked ? envChain != 0 : Plugin::options.cudaChain.load(std::memory_order_relaxed);
				{
					ScopedDisable dis(envLocked);
					if (api->Checkbox("Network in one chain (DX12, RTX, Experimental)", &chainOn))
					{
						Plugin::options.cudaChain.store(chainOn, std::memory_order_relaxed);
						api->SetBool(self, "CudaChain", chainOn);
						NotifySettingChanged(NoticeKind::LiveSaved, "Network in one chain (DX12)");
					}
				}
				api->SameLine();
				api->Text(xefg_cuda::ChainStatus().c_str());
				HelpFor("CudaChain", envLocked
					? "Overridden by XEFG_CUDA_CHAIN environment variable."
					: "For the CUDA path. The largest part of the network goes from layer to layer in memory of its own instead of XeFG's\n"
					  "textures. Same image: your card's result is compared first, and if one pixel differs it stays off. Needs more\n"
					  "memory: 42 MB at 1080p, 71 at 1440p, 158 at 4K. Not measured on any card yet: compare FPS with it on and off. Applies at once.");
			}

			const auto keepAco = [&](bool on) { // one option for all cards: RX 6000 has its line below
				Plugin::options.acoUNet.store(on, std::memory_order_relaxed);
				xefg_wmma::SetAcoUNet(on, true);
				xefg_dp4a_port::SetAcoKernels(on);
				api->SetBool(self, "AcoUNet", on);
			};

			// 3f2. The same U-Net on machine code that ACO has made (RX 7000 and 9000, on Vulkan with AMD's own driver alone)
			if ((isD3D12 && xefg_wmma::HasAmdMatrixCores()) || (isVulkan && xefg_wmma::AcoVulkanHere()))
			{
				int envAco = 0;
				const bool envLocked = readEnvOverride(L"XEFG_ACO_UNET", envAco);
				bool acoOn = envLocked ? envAco != 0 : Plugin::options.acoUNet.load(std::memory_order_relaxed);
				{
					ScopedDisable dis(envLocked);
					if (api->Checkbox(isVulkan ? "Network by ACO's kernels (Vulkan, RX 7000/9000, Experimental)" : "Network by ACO's kernels (DX12, RX 7000/9000, Experimental)", &acoOn))
					{
						keepAco(acoOn);
						NotifySettingChanged(NoticeKind::LiveSaved, isVulkan ? "Network by ACO's kernels (Vulkan)" : "Network by ACO's kernels (DX12)");
					}
				}
				api->SameLine();
				api->Text(xefg_wmma::AcoUNetStatus().c_str());
				HelpFor("AcoUNet", envLocked
					? "Overridden by XEFG_ACO_UNET environment variable."
					: isVulkan
					? "For the XMX model in a Vulkan game with AMD's own driver for Windows. The largest part of the network runs on machine code that ACO, the\n"
					  "compiler of Linux' driver, has made for these cards: the driver compiles a small shader, and the mod puts that code in its place. Same image:\n"
					  "the mod compares what each step writes with what the usual one writes before it uses it, and now and then after that. Then both take turns for\n"
					  "about 10 seconds, while the frame rate says nothing yet, and the mod keeps the quicker one. Nobody has tried it on a card yet: if the game\n"
					  "crashes, it stays off the next time. Turned on in a running game, it begins with the next start of the game."
					: "For the XMX model on matrix cores without Vulkan. The largest part of the network runs on machine code that ACO, the compiler of Linux' driver,\n"
					  "has made for these cards, and AMD's own compiler is left out. Same image: the mod compares what each step writes with what the usual\n"
					  "one writes before it uses it, and now and then after that. Then both take turns for about 10 seconds, while the frame rate says nothing yet, and\n"
					  "the mod keeps the quicker one. Integrated chips of RDNA 3 and 3.5 (780M, 880M, 890M, 8060S) have kernels, too, if AMD's driver gives Direct3D 12 their\n"
					  "matrix cores. Nobody has tried it on a card yet: if the game crashes, it stays off the next time. Applies at once.");

				if (isD3D12)
				{
					int envBoth = 0;
					const bool bothLocked = readEnvOverride(L"XEFG_ACO_COMPOSE", envBoth);
					bool bothOn = bothLocked ? envBoth != 0 : Plugin::options.acoCompose.load(std::memory_order_relaxed);
					{
						ScopedDisable dis(bothLocked || !acoOn);
						if (api->Checkbox("Its last step with the composition (DX12, RX 7000/9000, Experimental)", &bothOn))
						{
							Plugin::options.acoCompose.store(bothOn, std::memory_order_relaxed);
							xefg_wmma::SetAcoCompose(bothOn, true);
							api->SetBool(self, "AcoCompose", bothOn);
							NotifySettingChanged(NoticeKind::LiveSaved, "Last step with the composition (DX12)");
						}
					}
					api->SameLine();
					api->Text(xefg_wmma::AcoComposeStatus().c_str());
					HelpFor("AcoCompose", bothLocked
						? "Overridden by XEFG_ACO_COMPOSE environment variable."
						: "Needs the option above and Warp colors in composition (DX12). One of ACO's kernels does the network's last step and puts the picture together, instead\n"
						  "of two passes with a texture in between. It doesn't run with Cleaner UI, Sharper motion or the smaller network. Nearly the same image: the mod first\n"
						  "compares pieces of it with the usual one, and it stays off if they are apart by more than 5 of 1023. Then both take turns out of sight for about\n"
						  "10 seconds, in which the frame rate is lower, and the mod keeps the quicker one. Nobody has tried it on a card yet: if the game crashes, it stays off\n"
						  "the next time. Applies at once.");
				}
			}

			// 3e. Faster networks (DX12): other kernels and waves of 64 on RDNA 2, waves of 64 on RDNA 3
			const bool fnOthers = xefg_dp4a_port::AreFastNetworksForOthers(); // only once these networks run
			if (isD3D12 && (xefg_wmma::IsRdna2() || xefg_wmma::IsRdna3() || xefg_dp4a_port::IsTestingFastNetworks() || fnOthers))
			{
				const bool wide = xefg_dp4a_port::AreFastNetworksWide() || xefg_wmma::IsRdna3();
				int envFn = 0;
				const bool envLocked = readEnvOverride(L"XEFG_FAST_NETWORKS_D3D12", envFn);
				bool fnOn = envLocked ? envFn != 0 : Plugin::options.fastNetworksD3d12.load(std::memory_order_relaxed);
				{
					ScopedDisable dis(envLocked);
					if (api->Checkbox(fnOthers ? "Faster networks (DX12)" : wide ? "Faster networks (DX12, RDNA 3)" : "Faster networks (DX12, RDNA 2)", &fnOn))
					{
						Plugin::options.fastNetworksD3d12.store(fnOn, std::memory_order_relaxed);
						xefg_dp4a_port::ConfigureFastNetworks(fnOn, {});
						api->SetBool(self, "FastNetworksD3D12", fnOn);
						NotifySettingChanged(NoticeKind::LiveSaved, "Faster networks (DX12)");
					}
				}
				const auto fnSt = xefg_dp4a_port::GetFastNetworksStatus();
				std::string fnLabel = "on, same image" + xefg_dp4a_port::GetFastNetworksSpeed();
				if (fnSt.reason == "comparing_with_the_usual_shaders")
					fnLabel = "on, being compared with the usual shaders";
				else if (!fnSt.usable)
				{
					const bool notAsked = fnSt.reason == "off_in_menu"; // no DP4A Performance frame since the switch
					fnLabel = !notAsked ? "off: " + fnSt.reason : fnOn ? "off: needs_dp4a_performance" : "off";
				}
				api->SameLine();
				api->Text(fnLabel.c_str());
				HelpFor("FastNetworksD3D12", envLocked
					? "Overridden by XEFG_FAST_NETWORKS_D3D12 environment variable. Same image. Applies immediately."
					: fnOthers
					? "For DP4A Performance, and for the XMX model with the setting below. The same networks in the shapes that were made for the RX 6000. The frames\n"
					  "stay the same: the mod compares what each shader writes with what the usual one writes, before it uses it. Then it times them in the game and\n"
					  "keeps the quickest, for each of the three networks. Nobody has measured them on a card like this yet. Applies immediately."
					: wide
					? "For DP4A Performance, and for the XMX model with the setting below where these cards run it by DP4A. The same shaders with 64 pixels side\n"
					  "by side instead of 32, and those that were made for the RX 6000. The frames stay the same: the mod compares what they write before it uses\n"
					  "them. Then it times them in the game and keeps the quickest, for each of the three networks. Applies immediately."
					: "For DP4A Performance, and for the XMX model with the setting below. The frames stay the same: the mod compares what each shader writes with\n"
					  "what the usual one writes, before it uses it. Then it times them in the game and keeps the quickest, for each of the three networks: the\n"
					  "usual ones, Valarck's, and the usual ones with 64 pixels side by side (lanes) instead of 32. Applies immediately.");

				if (xefg_wmma::IsRdna2() || (xefg_dp4a_port::IsTestingFastNetworks() && !fnOthers))
				{
					int envAco = 0;
					const bool acoLocked = readEnvOverride(L"XEFG_ACO_UNET", envAco);
					bool acoOn = acoLocked ? envAco != 0 : Plugin::options.acoUNet.load(std::memory_order_relaxed);
					{
						ScopedDisable dis(acoLocked || !fnOn);
						if (api->Checkbox("Networks by ACO's kernels (DX12, RX 6000, Experimental)", &acoOn))
						{
							keepAco(acoOn);
							NotifySettingChanged(NoticeKind::LiveSaved, "Networks by ACO's kernels (DX12)");
						}
					}
					api->SameLine();
					api->Text(xefg_dp4a_port::GetAcoStatus().c_str());
					HelpFor("AcoUNet", acoLocked
						? "Overridden by XEFG_ACO_UNET environment variable."
						: "Needs the faster networks above, and takes part in what they do. All three networks also come as machine code that ACO, the compiler of Linux'\n"
						  "driver, has made for the RX 6000 and the graphics of processors with RDNA 2, and AMD's own compiler is left out. Same image: the mod compares what\n"
						  "they write with what the usual ones write before it uses them. Then they are timed like the others, and each network keeps the quickest. Nobody has\n"
						  "tried it on a card yet: if the game crashes with one of them, that one stays off the next time. Applies at once.");
				}
			}

			// 3e2. RDNA 3's matrix chain through Vulkan: each layer's sums in registers or in shared memory
			if (isD3D12 && xefg_wmma::IsRdna3())
			{
				constexpr int32_t kMeasured = static_cast<int32_t>(VulkanPolicy::Rdna3RegMode::Measured);
				bool measured = Plugin::options.coopRdna3RegMode.load(std::memory_order_relaxed) == kMeasured;
				if (api->Checkbox("Time both matrix shaders (RX 7000)", &measured))
				{
					Plugin::options.coopRdna3RegMode.store(measured ? kMeasured : 0, std::memory_order_relaxed);
					api->SetInt(self, "CoopRdna3RegMode", measured ? kMeasured : 0);
					NotifySettingChanged(NoticeKind::RestartGame, "Time both matrix shaders");
				}
				if (const uint32_t came = VulkanPolicy::gRdna3Measured.load(std::memory_order_relaxed); measured && came != 0u)
				{
					api->SameLine();
					api->Text(((came & 0xffu) == 17u ? "timed: " + std::to_string(came >> 8u) + " of 17 layers run the other one"
						: "timing, " + std::to_string(came & 0xffu) + " of 17 layers done").c_str());
				}
				HelpMarker("Same image. For the XMX model by matrix cores through Vulkan. Each of the network's 17 layers has two shaders, one that adds up in\n"
						   "registers and one that does it in shared memory. Which is quicker differs between an RX 7000 and the chips of handhelds. The mod compares\n"
						   "what both write, times them in the game and keeps the quicker one for each layer. Off: registers. Nobody has tried it on a card yet.\n"
						   "Counts from the next start.");
			}

			// 3f. Model 16's networks by DP4A Performance's kernels
			{
				bool unet16 = Plugin::options.model16UNet.load(std::memory_order_relaxed);
				if (api->Checkbox("Faster networks for the XMX model", &unet16))
				{
					Plugin::options.model16UNet.store(unet16, std::memory_order_relaxed);
					api->SetBool(self, "Model16UNet", unet16);
					NotifySettingChanged(NoticeKind::LiveSaved, "Faster networks for the XMX model");
				}
				api->SameLine();
				api->Text(!unet16 ? "off" : xefg_dp4a_port::GetUNetModel() == xefg_network_port::kPortedXmxModel ? ((xefg_dp4a_port::PortedParts() == 3u ? "on" : "on, the U-Net alone") + xefg_dp4a_port::GetPortSpeed()).c_str()
					: isD3D12 && xefg_wmma::MatrixNetworksRun() ? "off: amd_unet_chain" : !isD3D12 && xefg_cuda::CoopMatrixActive() ? "off: matrix_cores" : "off: no frame yet, or this graphics card can't");
				HelpFor("Model16UNet", "Same image. For the paths that run XeFG's XMX model (16) on RX 6000, RTX and other graphics cards: its two motion networks and\n"
						   "its U-Net go through buffers, by the kernels that DP4A Performance has, instead of XeFG's 34 steps through textures. The\n"
						   "mod times each of the three in the game against the way without them and keeps the quicker one. A smaller U-Net (below) always\n"
						   "runs by them. RX 7000 and 9000 cards have their own, and so has every card with matrix cores on Vulkan. The integrated graphics\n"
						   "of handhelds (780M, Z1 Extreme) don't on DX12, and take these. Applies at once.");
			}

			// 3g. The U-Net at a part of its size (dot product kernels on both APIs, and on DX12 the chains for model 16)
			if (isD3D12 || isVulkan)
			{
				static const char* const ScaleNames[] = { "Whole", "3/4", "1/2" };
				int32_t scale = std::clamp(Plugin::options.unetScale.load(std::memory_order_relaxed), 0, 2);
				if (api->Combo(isD3D12 ? "Size of the U-Net (DX12)" : "Size of the U-Net (Vulkan)", &scale, ScaleNames, 3, nullptr))
				{
					Plugin::options.unetScale = std::clamp(scale, 0, 2);
					xefg_dp4a_port::SetUNetScale(scale);
					api->SetInt(self, "UNetScale", std::clamp(scale, 0, 2));
					NotifySettingChanged(NoticeKind::LiveSaved, "Size of the U-Net");
				}
				if (const auto ran = xefg_dp4a_port::GetUNetSizes(); scale != 0)
				{
					api->SameLine();
					api->Text(ran.width == 0u ? (isD3D12 ? "off: needs_dp4a_performance_or_the_one_above" : "off: needs_dp4a_performance") : ran.width == ran.fullWidth && ran.height == ran.fullHeight ? "off: whole on this path"
						: std::format("on: {}x{} of {}x{}", ran.width, ran.height, ran.fullWidth, ran.fullHeight).c_str());
				}
				HelpFor("UNetScale", isVulkan
						 ? "For DP4A Performance. The largest part of the network, which puts the two moved pictures together, runs on a smaller\n"
						   "picture: at 3/4 it has about half the pixels, at 1/2 a quarter. For slow graphics cards, in games that give a picture\n"
						   "without their interface (Cleaner UI's line says so). In others thin lines and letters of the interface waver.\n"
						   "Cards that run the XMX model by matrix cores can't use it on Vulkan yet. Nobody has tried it in a game yet. Applies at once."
						 : "For DP4A Performance, and for the XMX model: on RX 7000 and 9000, on RTX with Network in one chain, and on other cards with the setting above. The largest part of the network, which puts the two moved pictures together, runs on a\n"
						   "smaller picture: at 3/4 it has about half the pixels, at 1/2 a quarter. For slow graphics cards, in\n"
						   "games that give a picture without their interface (Cleaner UI's line says so): the frames stay as good at 3/4 there.\n"
						   "In others thin lines and letters of the interface waver. Applies at once.");

				bool sides = Plugin::options.unetSideHalf.load(std::memory_order_relaxed);
				{
					ScopedDisable dis(scale == 2);
					if (api->Checkbox(isD3D12 ? "Side frames' U-Net at 1/2 (DX12, 3x and up)" : "Side frames' U-Net at 1/2 (Vulkan, 3x and up)", &sides))
					{
						Plugin::options.unetSideHalf.store(sides, std::memory_order_relaxed);
						xefg_dp4a_port::SetUNetSideHalf(sides);
						api->SetBool(self, "UNetSideHalf", sides);
						NotifySettingChanged(NoticeKind::LiveSaved, "Side frames' U-Net at 1/2");
					}
				}
				const auto side = xefg_dp4a_port::GetUNetSideSizes();
				api->SameLine();
				api->Text(scale == 2 ? "off: all of them are at 1/2" : !sides ? "off" : side.width == 0u ? "off: at 2x, or where the setting above can't run either"
					: side.width == side.fullWidth && side.height == side.fullHeight ? "off: whole on this path" : std::format("on: {}x{} of {}x{}", side.width, side.height, side.fullWidth, side.fullHeight).c_str());
				HelpFor("UNetSideHalf", "As the setting above, but only for some of the frames between two of the game's: at 4x and up those further from the middle,\n"
						   "which are nearer to one of the game's frames, and at 3x the second one. The one in the middle keeps the size above.\n"
						   "Less work than \"Whole\", and a better picture than 1/2 for all of them. Only for games that give a picture without their interface, too:\n"
						   "in others its lines and letters are sharp in one frame and not in the next. Applies at once.");
			}
			{
				static const char* const ReuseNames[] = { "For every picture", "For every 2nd", "For every 3rd", "For every 4th", "For every 5th", "For every 6th" };
				static_assert(std::size(ReuseNames) >= xefg_deep_reuse::kMostOf && std::size(ReuseNames) >= xefg_deep_reuse::kMostOfCoarse);
				const auto reuseText = [&](int32_t reuse, const xefg_dp4a_port::DeepReuseCounts& counts) {
					if (reuse == 0)
						return;
					api->SameLine();
					api->Text(counts.taken + counts.made == 0u ? "off: as the size of the U-Net above, it can't run on this path" : std::format("on: left out in {} of {} frames", counts.taken, counts.taken + counts.made).c_str());
				};
				int32_t reuse = std::clamp(Plugin::options.deepReuse.load(std::memory_order_relaxed), 0, xefg_deep_reuse::kMostOf - 1);
				if (api->Combo(isD3D12 ? "The U-Net's inner layers (DX12)" : "The U-Net's inner layers (Vulkan)", &reuse, ReuseNames, xefg_deep_reuse::kMostOf, nullptr))
				{
					reuse = std::clamp(reuse, 0, xefg_deep_reuse::kMostOf - 1);
					Plugin::options.deepReuse = reuse;
					xefg_dp4a_port::SetDeepReuse(reuse + 1);
					api->SetInt(self, "DeepReuse", reuse);
					NotifySettingChanged(NoticeKind::LiveSaved, "The U-Net's inner layers");
				}
				reuseText(reuse, xefg_dp4a_port::GetDeepReuse());
				HelpFor("DeepReuse", "On the same paths as the two settings above. Five of the U-Net's twelve layers see the picture at a quarter of its width and less, and what they\n"
						   "find there hardly changes from one of the game's pictures to the next. \"For every 2nd\" lets them run for every other picture: the frames of the one between\n"
						   "go by what the frame of the same place found before. That is 15 % less arithmetic for the U-Net, 23 % with \"For every 4th\".\n"
						   "They always run when the scene changes and when the camera begins or ends a turn. The frames differ a little from the usual ones, and\n"
						   "in made-up scenes they were about as good. Nobody has tried it in a game yet. Applies at once.");
				int32_t coarse = std::clamp(Plugin::options.coarseReuse.load(std::memory_order_relaxed), 0, xefg_deep_reuse::kMostOfCoarse - 1);
				if (api->Combo(isD3D12 ? "The coarse motion network (DX12)" : "The coarse motion network (Vulkan)", &coarse, ReuseNames, xefg_deep_reuse::kMostOfCoarse, nullptr))
				{
					coarse = std::clamp(coarse, 0, xefg_deep_reuse::kMostOfCoarse - 1);
					Plugin::options.coarseReuse = coarse;
					xefg_dp4a_port::SetCoarseReuse(coarse + 1);
					api->SetInt(self, "CoarseReuse", coarse);
					NotifySettingChanged(NoticeKind::LiveSaved, "The coarse motion network");
				}
				reuseText(coarse, xefg_dp4a_port::GetCoarseReuse());
				HelpFor("CoarseReuse", "Where the port runs XeFG's motion networks by dot products (DP4A Performance, and model 16 where they're the faster ones). The first of the two\n"
						   "looks for motion at a 64th of the picture's width, and the second one corrects what it finds. \"For every 2nd\" lets the first one run for every other\n"
						   "picture, and the one between goes by the motion before. Made for 2x and 3x: with more frames the two networks are a smaller part of the work.\n"
						   "It always runs when the scene changes, when the camera begins or ends a turn, and where each frame has motion of its own (Share flows off).\n"
						   "On another mod's RX 6600 \"For every 6th\" took half a millisecond off. Nobody has tried it here in a game yet. Applies at once.");
			}

			// 4. Warp colors in composition (Vulkan)
			{
				int envOpt = 0;
				const bool envLocked = readEnvOverride(L"XEFG_OPTICAL_COMPOSE", envOpt);
				bool optOn = envLocked ? envOpt != 0 : Plugin::options.opticalCompose.load(std::memory_order_relaxed);
				{
					ScopedDisable dis(envLocked);
					if (api->Checkbox("Warp colors in composition (Vulkan)", &optOn))
					{
						auto next = ReadPerfOptions();
						next.opticalCompose = optOn;
						StorePerfOptions(next);
						NotifySettingChanged(NoticeKind::RestartGame, "Warp colors in composition");
					}
				}
				const auto opt = VulkanRuntime::GetOpticalComposeStatus();
				const std::string oLabel = opt.active ? "on" : ("off: " + (opt.reason.empty() ? "not_active" : opt.reason));
				api->SameLine();
				api->Text(oLabel.c_str());
				HelpFor("OpticalCompose", envLocked
					? "Overridden by XEFG_OPTICAL_COMPOSE environment variable. (new, untested) Most pixels match or are within 1/1023; on RDNA 2 a few high-contrast edge pixels can differ by up to 4/1023. Applies after game restart."
					: "Skips the warp's images and samples the frames in the composition instead. All models, 8-bit and 10-bit output.\n"
					  "Cleaner UI (Tier 4) goes in it: it's on for that one even if this is off.\n"
					  "RX 6700 series on Linux; elsewhere also turn on \"Vulkan warp options on any GPU\". (new, untested)\n"
					  "Most pixels match or are within 1/1023; on RDNA 2 a few high-contrast edge pixels can differ by up to 4/1023.\n"
					  "Applies after game restart.");
			}

			// 4b. Faster motion splat (Vulkan)
			{
				int envCol = 0;
				const bool envLocked = readEnvOverride(L"XEFG_COLUMN_SPLAT", envCol);
				bool colOn = envLocked ? envCol != 0 : Plugin::options.columnSplat.load(std::memory_order_relaxed);
				const auto opt = VulkanRuntime::GetOpticalComposeStatus();
				int envOpt = 0;
				const bool optEnvLocked = readEnvOverride(L"XEFG_OPTICAL_COMPOSE", envOpt);
				const bool optMenuOn = optEnvLocked ? envOpt != 0 : Plugin::options.opticalCompose.load(std::memory_order_relaxed);
				const bool w1cOff = !(optMenuOn || opt.active) || (!opt.active && opt.reason != "no_device" && !opt.reason.empty());
				{
					ScopedDisable dis(envLocked || w1cOff);
					if (api->Checkbox("Faster motion splat (Vulkan)", &colOn))
					{
						auto next = ReadPerfOptions();
						next.columnSplat = colOn;
						StorePerfOptions(next);
						NotifySettingChanged(NoticeKind::LiveSaved, "Faster motion splat");
					}
				}
				api->SameLine();
				{
					const auto cs = VulkanRuntime::GetColumnSplatStatus();
					if (cs.active)
						api->Text(std::format("on ({}x{})", cs.gridW, cs.gridH).c_str());
					else
						api->Text(std::format("off: {}", cs.reason.empty() ? "off" : cs.reason).c_str());
				}
				HelpFor("ColumnSplat", envLocked
					? "Overridden by XEFG_COLUMN_SPLAT environment variable. Moves the game's motion vectors with half the writes. Quicker, but the edges of what moves are less clean: they get no padding. Helps most when the camera moves. DP4A models. Needs \"Rewritten warp\" and \"Warp colors in composition\"."
					: "Moves the game's motion vectors with half the writes. Quicker, but the edges of what moves are less clean: they get no padding. Helps most when the camera moves. DP4A models. Needs \"Rewritten warp\" and \"Warp colors in composition\".");
			}

			// 5. Skip unneeded waits
			{
				int envSw = 0;
				const bool envLocked = readEnvOverride(L"XEFG_SKIP_WAITS", envSw);
				bool swOn = envLocked ? envSw != 0 : Plugin::options.skipWaits.load(std::memory_order_relaxed);
				{
					ScopedDisable dis(envLocked);
					if (api->Checkbox(isD3D12 ? "Skip unneeded waits (DX12)" : "Skip unneeded waits (Vulkan)", &swOn))
					{
						auto next = ReadPerfOptions();
						next.skipWaits = swOn;
						StorePerfOptions(next);
						NotifySettingChanged(NoticeKind::LiveSaved, isD3D12 ? "Skip unneeded waits (DX12)" : "Skip unneeded waits (Vulkan)");
					}
				}
				api->SameLine();
				{
					const auto swSt = VulkanRuntime::GetSkipWaitsStatus();
					const uint32_t asked = xefg_barriers::gAsked.load(std::memory_order_relaxed), made = xefg_barriers::gRecorded.load(std::memory_order_relaxed);
					if (swSt.active)
						api->Text(std::format("on ({} passes per recording)", swSt.lastSkipped).c_str());
					else if (swOn && asked)
						api->Text(std::format("on ({} waits a frame in place of {})", made, asked).c_str());
					else
						api->Text(swOn ? "off: waiting for a network path that it knows" : "off: off_in_menu");
				}
				HelpFor("SkipWaits", envLocked
					? "Overridden by XEFG_SKIP_WAITS environment variable. (new, untested) Applies immediately."
					: "XeFG lets the graphics card wait about twice for each of its passes. In Direct3D 12 this puts the two together, and in Vulkan\n"
					  "it leaves out those that no later pass needs. Same picture. In Direct3D 12 with DP4A and WMMA. Made to be faster, not\n"
					  "measured on a card. Applies immediately.");
			}

			// The generated frames go into the game's picture at once (Vulkan)
			{
				bool into = Plugin::options.composeIntoOutputVulkan.load(std::memory_order_relaxed);
				if (api->Checkbox("Skip the last copy of generated frames (Vulkan, Experimental)", &into))
				{
					Plugin::options.composeIntoOutputVulkan.store(into, std::memory_order_relaxed);
					api->SetBool(self, "ComposeIntoOutputVulkan", into);
					NotifySettingChanged(NoticeKind::LiveSaved, "Skip the last copy of generated frames (Vulkan)");
				}
				const std::string reason = xefg_mfg_outputs::gVulkanReason.load(std::memory_order_relaxed);
				const uint64_t frames = xefg_mfg_outputs::gVulkanFrames.load(std::memory_order_relaxed);
				api->SameLine();
				api->Text(!into ? "off" : reason == "not_run" || reason == "off_in_menu" ? "waiting" : reason != "ok" ? ("off: " + reason).c_str() :
					frames == 0u ? "waiting for the mod's own composition" : std::format("on, {} frames without the copy", frames).c_str());
				HelpFor("ComposeIntoOutputVulkan", "Same image. Where the mod does the last step itself (Cleaner UI and \"Warp colors in composition\"), that step writes into the\n"
					"game's picture at once and nothing has to be copied. Every other frame is copied as before. Turn it off if the game\n"
					"crashes or its picture stays black: only the game says whether its picture can be written to. Not tried in a game\n"
					"yet. Applies immediately.");
			}

			// 6. Faster networks (Vulkan)
			{
				const auto fnHere = VulkanRuntime::GetFastNetworksStatus();
				int envFn = 0;
				const bool envLocked = readEnvOverride(L"XEFG_FAST_NETWORKS", envFn);
				bool fnOn = envLocked ? envFn != 0 : Plugin::options.fastNetworks.load(std::memory_order_relaxed);
				{
					ScopedDisable dis(envLocked);
					if (api->Checkbox(fnHere.others ? "Faster networks (Vulkan)" : "Faster networks (Vulkan, RDNA 2)", &fnOn))
					{
						auto next = ReadPerfOptions();
						next.fastNetworks = fnOn;
						StorePerfOptions(next);
						NotifySettingChanged(NoticeKind::LiveSaved, "Faster networks");
					}
				}
				api->SameLine();
				{
					const auto& fnSt = fnHere;
					if (fnSt.active)
					{
						const auto kernels = xefg_dp4a_port::GetVulkanFastKernels();
						api->Text(kernels == xefg_dp4a_port::VulkanFastKernels::Compared ? "on, being compared with the usual shaders"
							: ((kernels == xefg_dp4a_port::VulkanFastKernels::InUse ? "on, same image" : "on, same image, fewer products in the U-Net") + xefg_dp4a_port::GetFastNetworksSpeed()).c_str());
					}
					else if (fnOn && fnSt.reason == "off_in_menu") // nothing has asked for the kernels yet
						api->Text("off: needs_dp4a_performance");
					else
						api->Text(std::format("off: {}", fnSt.reason).c_str());
				}
				HelpFor("FastNetworks", envLocked
					? "Overridden by XEFG_FAST_NETWORKS environment variable. (new, untested) Applies immediately."
					: fnHere.others
					? "For DP4A Performance. The networks' shaders in the shapes that Valarck measured as the fastest on RDNA 2 on Linux. The frames stay the same: the mod\n"
						"compares what each shader writes with what the usual one writes, before it uses it. Then it times both in the game and keeps the quicker ones.\n"
						"Nobody has measured them on a card like this yet. Applies immediately."
					: "RDNA 2 on Linux (RADV): the networks' shaders in the shapes that Valarck measured as the fastest there. The frames stay the same: the mod compares\n"
						"what each shader writes with what the usual one writes, before it uses it. Then it times both in the game and keeps the quicker ones.\n(new, untested) Applies immediately.");
			}

			bool shareFlows = Plugin::options.shareFlows;
			if (api->Checkbox("Share flow nets between fake frames", &shareFlows))
			{
				Plugin::options.shareFlows = shareFlows;
				Plugin::options.shareFlowsExplicit = true;
				api->SetBool(self, "ShareFlows", shareFlows);
				NotifySettingChanged(NoticeKind::LiveSaved, "Share flow nets");
			}
			HelpFor("ShareFlows", "On DX12 Fallback (model 18) at 3x+ frame generation, runs the optical flow\n"
					   "networks once at t=0.5 on generated frame 1 and reuses the scaled flows for\n"
					   "frames 2..N instead of recomputing them. Boosts 3x/4x FPS; no effect on 2x.\n"
					   "XMX (native) goes by it too, with the box below on.");

			// Where the generated frames are written from 3x on (DX12). Over vkd3d-proton neither of the two counts
			if (const std::string intoReason = xefg_mfg_outputs::gReason.load(std::memory_order_relaxed); !isVulkan && intoReason != "vulkan")
			{
				int envInto = 0;
				const bool intoLocked = readEnvOverride(L"XEFG_COMPOSE_INTO_OUTPUT", envInto);
				bool into = intoLocked ? envInto != 0 : Plugin::options.composeIntoOutput.load(std::memory_order_relaxed);
				{
					ScopedDisable dis(intoLocked);
					if (api->Checkbox("Skip the last copy of generated frames (DX12, 3x and up)", &into))
					{
						Plugin::options.composeIntoOutput.store(into, std::memory_order_relaxed);
						api->SetBool(self, "ComposeIntoOutput", into);
						NotifySettingChanged(NoticeKind::LiveSaved, "Skip the last copy of generated frames");
					}
				}
				const uint64_t intoFrames = xefg_optical_d3d12::GetStatus().composedIntoOutput;
				api->SameLine();
				api->Text(!into ? "off" : intoReason == "not_run" ? "waiting" : intoReason != "ok" ? ("off: " + intoReason).c_str() :
					intoFrames == 0u ? "waiting for the mod's own composition" : std::format("on, {} frames without the copy", intoFrames).c_str());
				HelpFor("ComposeIntoOutput", intoLocked
					? "Overridden by XEFG_COMPOSE_INTO_OUTPUT environment variable. Same image. Applies immediately."
					: "Same image. XeFG always writes into a picture of the mod's own. Where the mod does the last step itself (Cleaner UI and \"Warp colors in\n"
					  "composition\"), that step writes into the game's picture at once and nothing has to be copied. Every other frame is copied as before.\n"
					  "Turn it off if old pictures flash between the new ones. Not tried in a game yet. Applies immediately.");

				int envDirect = 0;
				const bool directLocked = readEnvOverride(L"XEFG_MFG_DIRECT_OUTPUT", envDirect);
				bool direct = directLocked ? envDirect != 0 : Plugin::options.mfgDirectOutput.load(std::memory_order_relaxed);
				{
					ScopedDisable dis(directLocked);
					if (api->Checkbox("XeFG writes the first generated frame into the game's picture (DX12, 3x and up)", &direct))
					{
						Plugin::options.mfgDirectOutput.store(direct, std::memory_order_relaxed);
						api->SetBool(self, "MfgDirectOutput", direct);
						NotifySettingChanged(NoticeKind::LiveSaved, "XeFG writes the first generated frame into the game's picture");
					}
				}
				HelpFor("MfgDirectOutput", directLocked
					? "Overridden by XEFG_MFG_DIRECT_OUTPUT environment variable. Same image. Applies immediately."
					: "How this mod did it until now. Same image, and one copy less, but nothing tells whether XeFG has written the frame: where it hasn't, an old\n"
					  "picture stays on the screen. Another mod turned it off because a player saw that in a game from 3x on. Only to compare the two.\n"
					  "Applies immediately.");
			}

			if (Plugin::xmxSupport.load() == Plugin::XmxSupport::Supported || XmxPasses::StandIn())
			{
				bool xmxPasses = Plugin::options.xmxPasses.load(std::memory_order_relaxed);
				if (api->Checkbox("Faster 3x and 4x, cleaner edges (XMX native)", &xmxPasses))
				{
					Plugin::options.xmxPasses.store(xmxPasses, std::memory_order_relaxed);
					api->SetBool(self, "XmxPasses", xmxPasses);
					NotifySettingChanged(NoticeKind::LiveSaved, "XMX passes");
				}
				HelpFor("XmxPasses", "Intel Arc cards on the network path XMX (native), DirectX 12. XeFG's motion networks run once for two real frames, and each generated\n"
						   "frame takes its share of the motion they found. Where the game renders below the output's size, the edges of what moves are padded.\n"
						   "Where XeFG does something that the mod doesn't know, XeFG's own passes run. Turn it off if the picture or the driver misbehaves.");
				if (xmxPasses)
				{
					const auto passes = XmxPasses::Last();
					if (passes.ran & (XmxPasses::RanScaled | XmxPasses::RanSplat) || !passes.why.empty())
						api->TextDisabled(std::format("XMX native: {}", XmxPassesLine(passes)).c_str());
				}
			}

			bool halfInputs = Plugin::options.halfInputs;
			if (api->Checkbox("Half-res MVs and depth", &halfInputs))
			{
				Plugin::options.halfInputs = halfInputs;
				api->SetBool(self, "HalfInputs", halfInputs);
				NotifySettingChanged(NoticeKind::LiveSaved, "Half-res MVs and depth");
			}
			HelpFor("HalfInputs", "For games without an upscaler, or with one that renders at more than half the output's\n"
					   "size per axis (Quality, Balanced): gives XeFG depth and motion vectors of half the output's\n"
					   "size (~10% faster at native size). Requires padded splat on the active route;\n"
					   "automatically stays off otherwise. Faster motion splat (DX12) rests while this runs.");
		}

		if (Group("hud", "HUD & UI", false))
		{
			if (api->Checkbox("HUDless UI", &hudlessUi))
			{
				Plugin::options.hudlessUi = hudlessUi;
				api->SetBool(self, "HudlessUi", hudlessUi);
				NotifySettingChanged(NoticeKind::LiveSaved, "HUDless UI");
			}
			HelpMarker("Keeps on-screen menus, health bars, and crosshairs sharp instead of blurry.\n"
					   "Turn OFF only if FPS feels stuck or the HUD looks glitched.");

			static const char* const HudTierNames[] = {
				"Auto (3-Tier)", "Tier 1 (Native HUDless)", "Tier 2 (HUD-Diff Composite)", "Tier 3 (Hybrid: Tone-Match + Static)", "Tier 4 (Cleaner UI, Experimental)", "Off (Pure XeFG / Max FPS)"
			};
			int32_t hudTierMode = std::clamp(Plugin::options.hudTierMode.load(), 0, HudTier::kHudTierModeMax);
			if (api->Combo("HUD protection tier", &hudTierMode, HudTierNames, HudTier::kHudTierModeMax + 1, nullptr))
			{
				Plugin::options.hudTierMode = hudTierMode;
				api->SetInt(self, "HudTierMode", hudTierMode);
				NotifySettingChanged(NoticeKind::LiveSaved, "HUD protection tier");
			}
			HelpMarker("Controls how the mod keeps your crosshair and game HUD clean:\n"
					   "- Auto (3-Tier): Recommended. Uses Tier 4. If that can't run, or is turned\n"
					   "  off for Auto below: fast Tier 1 where the game gives a picture without\n"
					   "  its HUD (zero extra cost), and Tier 3 where it doesn't.\n"
					   "- Tier 1: Uses only the game's built-in HUD data.\n"
					   "- Tier 2: Separates HUD manually (helps if Tier 1 flickers).\n"
					   "- Tier 3 (Hybrid): Combines Tone-Map Matching (fixes HDR/dynamic UI)\n"
					   "  with Static Mask (protects fixed crosshairs & text) on DX12 & Vulkan.\n"
					   "- Tier 4 (Cleaner UI): stops the game's HUD from being dragged along with\n"
					   "  the scene. It turns on \"Warp colors in composition\" for itself. All\n"
					   "  models. In Vulkan games on the RX 6700 series on Linux, and elsewhere\n"
					   "  with \"Vulkan warp options on any GPU\". Falls back to Tier 3 when it\n"
					   "  can't run.\n"
					   "- Off (Pure XeFG / Max FPS): Disables all extra HUD compute passes\n"
					   "  for maximum DX12/Vulkan FPS and lowest frametime overhead.");

			bool hudTier4Auto = Plugin::options.hudTier4Auto.load(std::memory_order_relaxed);
			if (api->Checkbox("Allow Tier 4 in Auto (Experimental)", &hudTier4Auto))
			{
				Plugin::options.hudTier4Auto.store(hudTier4Auto, std::memory_order_relaxed);
				api->SetBool(self, "HudTier4Auto", hudTier4Auto);
				NotifySettingChanged(NoticeKind::LiveSaved, "Allow Tier 4 in Auto (Experimental)");
			}
			{
				const auto optSt = xefg_optical_d3d12::GetStatus();
				const auto vkSt = isVulkan ? VulkanRuntime::GetSharpUiStatus() : VulkanRuntime::SharpUiStatus{};
				int32_t tierNow = 0;
				{
					std::scoped_lock lock(mutex);
					tierNow = status.hudTier;
				}
				std::string badge;
				if (tierNow == static_cast<int32_t>(HudTier::ActiveTier::Tier1Native) && hudTierMode == static_cast<int32_t>(HudTier::Mode::Auto) && hudTier4Auto)
					badge = !isVulkan && optSt.cleanerUiCompiling ? "waiting" : "off: XeFG goes by the game's picture without HUD itself";
				else if (!Plugin::CleanerUiMayRun())
					badge = "off";
				else if (isVulkan)
					badge = vkSt.cleanerUiRuns || (vkSt.cleanerUiUsable && vkSt.cleanerUiBy == HudTier::CleanerUiBy::Looking) ?
						HudTier::CleanerUiOnText(vkSt.cleanerUiBy) : vkSt.cleanerUiUsable && vkSt.cleanerUiFrames == 0u ? "waiting" :
						"off: " + (vkSt.cleanerUiReason.empty() ? std::string("unavailable") : vkSt.cleanerUiReason);
				else if (!optSt.enabled && optSt.reason == "off_in_menu")
					badge = "off: restart the game"; // it was started without it, so the composition is XeFG's
				else if (optSt.cleanerUiActive)
					badge = HudTier::CleanerUiOnText(optSt.cleanerUiBy);
				else if (optSt.cleanerUiCompiling)
					badge = "waiting";
				else if (optSt.cleanerUiEnabled && optSt.cleanerUiReason == "waiting")
					badge = "waiting";
				else
					badge = "off: " + (optSt.cleanerUiReason.empty() ? std::string("unavailable") : optSt.cleanerUiReason);
				api->SameLine();
				api->TextDisabled(("[" + badge + "]").c_str());
				if (!isVulkan && optSt.cleanerUiActive && xefg_optical_d3d12::CleanerUiColors().Failed())
				{
					if (const auto mods = HudlessMatch::Mods(); !mods.empty())
						api->TextDisabled(("The game's picture without HUD doesn't match the frame, maybe because of " + mods).c_str());
				}
			}
			HelpMarker("On by default: Auto uses Tier 4 (Cleaner UI) instead of Tier 1 and Tier 3. It stops the HUD from being\n"
					   "dragged along with the scene, and turns on \"Warp colors in composition\" for itself.\n"
					   "Where the game gives a picture without its HUD, it looks at that one first, while the camera moves. If it's a\n"
					   "good one, the HUD is found by it, and a HUD that sways with the camera moves at the full frame rate too.\n"
					   "If not, what is next to the option says why, and the HUD is found without it, by a picture without HUD that\n"
					   "this mod makes from what it has seen in the frames before. A picture that the game gives to nvngx itself is\n"
					   "the only one that is used: while it isn't of use, nothing is cleaned. With OptiScaler's HUDfix: if\n"
					   "the picture lacks a part of the scene try a higher HUDFix Limit, and a lower one if it has the HUD in it.\n"
					   "It takes GPU time: up to 0.9 ms per real frame at 1440p on an RX 6700M in Delta-FG's tests, not measured in\n"
					   "this mod. If the game crashes while it's in use, it stays off the next time. Turned on after the game was\n"
					   "started without it, it needs a game restart.");

			bool findHudless = Plugin::options.findHudless;
			if (api->Checkbox("Find the picture without HUD (experimental)", &findHudless))
			{
				Plugin::options.findHudless = findHudless;
				api->SetBool(self, "FindHudless", findHudless);
			}
			if (findHudless)
			{
				api->SameLine();
				api->TextDisabled(("[" + find_hudless::Says() + "]").c_str());
			}
			HelpFor("FindHudless", "Off by default. For games that give no picture without their HUD: it's looked for in what the game draws, as what was\n"
					   "there before the HUD, or a picture that the game finished just before. It is compared with the frames until it's\n"
					   "known to be the right one, which takes a moment of moving around. From then on it's used as if the game gave it:\n"
					   "by Cleaner UI, the other HUD protections and the networks. Until then, and where there's none, all is as without it.\n"
					   "Best turned on before the game starts: what the game has made before that isn't seen. It copies one picture per real\n"
					   "frame, up to four while it looks. For DirectX 12, Vulkan, and DirectX 11 games that OptiScaler shows with DirectX 12.\n"
					   "Not with OptiScaler's FG Output = XeFG. In Vulkan only where the game draws its HUD in a pass of its own.\n"
					   "Turn it off if the game or another mod misbehaves.");

			bool hudByAlpha = Plugin::options.hudByAlpha;
			const bool byAlphaDisabled = !Plugin::CleanerUiMayRun();
			{
				ScopedDisable dis(byAlphaDisabled);
				if (api->Checkbox(byAlphaDisabled ? "HUD by the frame's alpha (experimental) (needs Cleaner UI)"
					: "HUD by the frame's alpha (experimental)", &hudByAlpha))
				{
					Plugin::options.hudByAlpha = hudByAlpha;
					api->SetBool(self, "HudByAlpha", hudByAlpha);
				}
			}
			if (hudByAlpha && !byAlphaDisabled)
			{
				const int32_t base = HudByAlpha::Base();
				api->SameLine();
				api->TextDisabled(base == -2 ? "[waiting: only for a game that gives no picture without HUD]" : base == -1 ? "[the alpha doesn't tell where the HUD is]" :
					"[the alpha tells where the HUD is]");
			}
			HelpFor("HudByAlpha", "Off by default. For games that give no picture without their HUD: some, as many with Unreal Engine, leave in\n"
					   "the frame's alpha how much of each pixel the HUD covers. Cleaner UI then finds the HUD by that, once it has seen\n"
					   "that it's right, and what is next to the option above says so. It costs a bit more GPU time per real frame.\n"
					   "Where the alpha doesn't tell, Cleaner UI goes on as without it.");

			bool hudPanels = Plugin::options.hudPanels;
			{
				if (api->Checkbox("HUD panels that slide (experimental)", &hudPanels))
				{
					Plugin::options.hudPanels = hudPanels;
					api->SetBool(self, "HudPanels", hudPanels);
				}
			}
			if (hudPanels)
			{
				const uint64_t frames = HudPanels::Frames();
				api->SameLine();
				switch (HudPanels::Now())
				{
				case HudPanels::State::Waiting: api->TextDisabled("[waiting for the game's frames]"); break;
				case HudPanels::State::NotHere: api->TextDisabled("[not needed or not possible here]"); break;
				case HudPanels::State::Unreadable: api->TextDisabled("[off: the game's pictures have a format it can't read]"); break;
				case HudPanels::State::Failed: api->TextDisabled("[off: it couldn't be created, the log says more]"); break;
				default: api->TextDisabled(frames == 0u ? "[no panel slid yet]" : ("[panels slid in " + std::to_string(frames) + " frames]").c_str()); break;
				}
			}
			HelpFor("HudPanels", "Off by default. For games that give no picture without their HUD: a panel of a menu that slides in is torn in\n"
					   "generated frames otherwise, as the game's motion vectors know nothing of it. This finds solid panels that slide and\n"
					   "moves them as a whole, if they go by whole pixels, up to 40 in a frame. Panels that the scene shows through, or\n"
					   "that fade or grow, stay as they are without it. A thin crosshair that stays meanwhile is drawn from the real frames.\n"
					   "Not needed, and not used, where Cleaner UI goes by the game's picture without HUD: that moves them already.\n"
					   "It costs GPU time per real frame, more in fast scenes, so none of the three buttons turns it on.");

			bool hudAlpha = Plugin::options.hudAlphaComposite;
			const bool hudAlphaDisabled = !hudlessUi;
			{
				ScopedDisable dis(hudAlphaDisabled);
				if (api->Checkbox(hudAlphaDisabled
					? "HUD alpha blending (experimental) (needs HUDless UI)"
					: "HUD alpha blending (experimental)", &hudAlpha))
				{
					Plugin::options.hudAlphaComposite = hudAlpha;
					api->SetBool(self, "HudAlphaComposite", hudAlpha);
					NotifySettingChanged(NoticeKind::LiveSaved, "HUD alpha blending");
				}
			}
			if (hudAlpha && !hudAlphaDisabled)
			{
				const char* const why = HudTier::gHudAlphaOffReason.load(std::memory_order_relaxed);
				const bool asked = GetTickCount64() - HudTier::gHudAlphaAskedAtMs.load(std::memory_order_relaxed) < 2000u;
				api->SameLine();
				api->TextDisabled(!asked ? "not used: needs Tier 2, and the game's picture without its HUD" :
					why ? (std::string("off: ") + why).c_str() : "on");
			}
			HelpFor("HudAlphaComposite", "For games that give a picture without their HUD. What is behind a translucent panel, a vignette or a glow of\n"
					   "the HUD stands still in the generated frames otherwise, and only moves with the game's own ones: with this\n"
					   "it moves in all of them. Auto uses Tier 2 for it then, and there's no fringe of old picture around the HUD.\n"
					   "Off by default (XEFG_HUD_ALPHA=1). New, not tried in a game yet.");

			bool hudGrain = Plugin::options.hudGrain;
			{
				ScopedDisable dis(!hudlessUi);
				if (api->Checkbox(!hudlessUi ? "Film grain isn't HUD (needs HUDless UI)" : "Film grain isn't HUD", &hudGrain))
				{
					Plugin::options.hudGrain = hudGrain;
					api->SetBool(self, "HudGrain", hudGrain);
					NotifySettingChanged(NoticeKind::LiveSaved, "Film grain isn't HUD");
				}
			}
			if (hudGrain && hudlessUi)
			{
				const bool now = GetTickCount64() - HudTier::gHudGrainAtMs.load(std::memory_order_relaxed) < 2000u;
				api->SameLine();
				api->TextDisabled(now ? std::format("[on: the game has a grain of up to {} steps]", HudTier::gHudGrainSteps.load(std::memory_order_relaxed)).c_str() :
					"[waiting: only for a game with film grain over its picture without HUD]");
			}
			HelpFor("HudGrain", "On by default. For games that give a picture without their HUD, and add film grain or dithering after it. Tier 2 and\n"
					   "Tier 3 take those small differences for HUD otherwise, and the generated frames are dotted with pixels of the\n"
					   "old one. Cleaner UI (Tier 4) can't use the picture at all then. With this they move along with the scene, and only what\n"
					   "differs more stays as HUD. It looks for a grain all over the picture first, and without one nothing changes. A very\n"
					   "faint HUD goes by it too, and may shimmer a little. Turn it off if parts of the HUD get see-through (XEFG_HUD_GRAIN=0).");

			bool hudDebug = Plugin::options.hudDebugMagenta;
			const bool hudDebugDisabled = !hudlessUi;
			{
				ScopedDisable dis(hudDebugDisabled);
				if (api->Checkbox(hudDebugDisabled
					? "HUD mask debug (magenta) (needs HUDless UI)"
					: "HUD mask debug (magenta)", &hudDebug))
				{
					Plugin::options.hudDebugMagenta = hudDebug;
					if (hudDebug)
						Plugin::options.hudDebugAlphaGray = false;
					NotifySettingChanged(NoticeKind::LiveTemp, "HUD mask debug");
				}
			}
			HelpMarker("Test mode: highlights detected HUD areas in bright pink so you can\n"
					   "check if Tier 2 or Tier 3 is protecting your crosshair and UI accurately.");

			bool hudAlphaGray = Plugin::options.hudDebugAlphaGray;
			const bool hudAlphaGrayDisabled = !hudlessUi || !Plugin::options.hudAlphaComposite.load(std::memory_order_relaxed);
			{
				ScopedDisable dis(hudAlphaGrayDisabled);
				if (api->Checkbox(hudAlphaGrayDisabled
					? "HUD alpha debug (grayscale) (needs HUD alpha)"
					: "HUD alpha debug (grayscale)", &hudAlphaGray))
				{
					Plugin::options.hudDebugAlphaGray = hudAlphaGray;
					if (hudAlphaGray)
						Plugin::options.hudDebugMagenta = false;
					NotifySettingChanged(NoticeKind::LiveTemp, "HUD alpha debug");
				}
			}
			HelpMarker("Test mode: shows how opaque the HUD is taken for with HUD alpha blending\n"
					   "(black = no HUD, gray = translucent, white = opaque).");

			bool uiCooldown = Plugin::options.uiTransitionCooldown;
			if (api->Checkbox("UI / HUDless transition guard (10 frames)", &uiCooldown))
			{
				Plugin::options.uiTransitionCooldown = uiCooldown;
				api->SetBool(self, "UiTransitionCooldown", uiCooldown);
				NotifySettingChanged(NoticeKind::LiveSaved, "UI transition guard");
			}
			HelpFor("UiTransitionCooldown", "Opt-in (OFF by default for max smoothness): briefly pauses extra frames\n"
					   "when opening or closing in-game menus if the screen flashes or glitches.");

			static const char* const UiAlphaNames[] = { "Auto", "Straight", "Premultiplied" };
			int32_t uiAlpha = std::clamp(Plugin::options.uiAlphaMode.load(), 0, 2);
			{
				ScopedDisable dis(isD3D12);
				if (api->Combo("UI alpha mode", &uiAlpha, UiAlphaNames, 3, nullptr))
				{
					Plugin::options.uiAlphaMode = uiAlpha;
					api->SetInt(self, "UiAlphaMode", uiAlpha);
					NotifySettingChanged(NoticeKind::LiveSaved, "UI alpha mode");
				}
			}
			HelpMarker("Fixes dark borders or glowing halos around HUD icons in HDR Vulkan games.\n"
					   "Leave on 'Auto' unless HUD edges look dark or washed out.");

			static const char* const ToneMapNames[] = { "Auto (1D -> 3D Bilateral)", "1D LUT (Fastest)", "3D Bilateral Grid (Local)" };
			int32_t tmMode = std::clamp(Plugin::options.toneMapMatchMode.load(), 0, 2);
			if (api->Combo("Tone-Map Matcher", &tmMode, ToneMapNames, 3, nullptr))
			{
				Plugin::options.toneMapMatchMode = tmMode;
				api->SetInt(self, "ToneMapMatchMode", tmMode);
				NotifySettingChanged(NoticeKind::LiveSaved, "Tone-Map Matcher");
			}
			HelpMarker("Matches HUD-less colors to HDR/ReShade/RenoDX backbuffers when Tier 4 activates.\n"
					   "Auto starts with the fast 1D LUT and promotes asynchronously to 3D Bilateral Grid\n"
					   "(amortized every 4 frames) if spatial vignette/local exposure mismatch persists.");

			bool hideHudless = Plugin::options.debugHideHudless;
			if (api->Checkbox("Hide HUD-less (diagnostic)", &hideHudless))
			{
				Plugin::options.debugHideHudless = hideHudless;
				NotifySettingChanged(NoticeKind::LiveTemp, "Hide HUD-less");
			}
			HelpMarker("Diagnostic toggle (not saved): temporarily hides the game's HUD-less texture\n"
					   "from Frame Generation to isolate pre-FG judder vs HUD-less compositing issues.");
		}

		if (Group("quality", "Image quality", false))
		{
			static constexpr const char* TriStateNames[] = { "Auto (Game)", "Force Off", "Force On" };

			// Sharper motion (DX-D), in the compositions of both APIs
			{
				int envSharp = 0;
				const bool envLocked = readEnvOverride(L"XEFG_SHARP_MOTION", envSharp);
				bool sharpOn = envLocked ? envSharp != 0 : Plugin::options.sharpMotion.load(std::memory_order_relaxed);
				{
					ScopedDisable dis(envLocked);
					if (api->Checkbox("Sharper motion", &sharpOn))
					{
						Plugin::options.sharpMotion.store(sharpOn, std::memory_order_relaxed);
						api->SetBool(self, "SharpMotion", sharpOn);
						NotifySettingChanged(isVulkan ? NoticeKind::LiveSaved : NoticeKind::RestartGame, "Sharper motion");
					}
				}
				const auto st12 = xefg_optical_d3d12::GetStatus();
				const auto stVk = isVulkan ? VulkanRuntime::GetSharpUiStatus() : VulkanRuntime::SharpUiStatus{};
				const auto stXmx = isVulkan ? XmxPasses::Status{} : XmxPasses::Last();
				std::string sharpLabel;
				if (stXmx.sharp)
					sharpLabel = stXmx.ran & XmxPasses::RanSharp ? "on" : stXmx.sharpWhy.empty() ? "waiting" : "off: " + stXmx.sharpWhy;
				else if (isVulkan)
					sharpLabel = stVk.sharpActive ? stVk.sharpStraight ? "on, in the form for AMD's Windows driver" : "on" : stVk.sharpUsable && stVk.sharpFrames == 0u ? "waiting" :
						"off: " + (stVk.sharpReason.empty() ? std::string("off") : stVk.sharpReason);
				else if (st12.sharpMotionActive && st12.sharpMotionColumns > 0)
					sharpLabel = "on";
				else if (st12.sharpMotionEnabled && st12.sharpMotionReason != "waiting" && st12.sharpMotionReason != "compiling" && st12.sharpMotionReason != "ok")
					sharpLabel = "off: " + st12.sharpMotionReason;
				else if (st12.sharpMotionEnabled || (sharpOn && st12.sharpMotionReason == "off"))
					sharpLabel = "waiting";
				else
					sharpLabel = "off: " + (st12.sharpMotionReason.empty() ? "off" : st12.sharpMotionReason);
				api->SameLine();
				api->Text(sharpLabel.c_str());
				HelpFor("SharpMotion", envLocked
					? "Overridden by XEFG_SHARP_MOTION environment variable. Keeps moving textures sharper, with HUDless UI as well. All models. Changes the image and costs GPU time (about 0.5 ms per real frame at 4x, 1440p on an RX 6700M in Delta-FG's Vulkan version). Needs \"Warp colors in composition\", but not on XMX (native). In Vulkan games it stays off with AMD's Windows driver, which leaves columns of black pixels with it (amd_driver)."
					: "Keeps moving textures sharper, with HUDless UI as well. All models. Changes the image and costs GPU time (about 0.5 ms per real frame at 4x, 1440p on an RX 6700M in Delta-FG's Vulkan version). Needs \"Warp colors in composition\", but not on XMX (native). In Vulkan games it stays off with AMD's Windows driver, which leaves columns of black pixels with it (amd_driver).");
			}

			// Only where it matters: Vulkan and AMD's Windows driver
			bool sharpOnAmd = Plugin::options.sharpMotionOnAmd.load(std::memory_order_relaxed);
			if (isVulkan && (sharpOnAmd || VulkanRuntime::GetSharpUiStatus().sharpReason == "amd_driver"))
			{
				if (api->Checkbox("Sharper motion with AMD's Windows driver (experimental)", &sharpOnAmd))
				{
					Plugin::options.sharpMotionOnAmd.store(sharpOnAmd, std::memory_order_relaxed);
					api->SetBool(self, "SharpMotionOnAmd", sharpOnAmd);
					NotifySettingChanged(NoticeKind::LiveSaved, "Sharper motion with AMD's Windows driver");
				}
				HelpFor("SharpMotionOnAmd", "Sharper motion's shaders in another form, after FakeMichau's own pass, because the usual one leaves columns of black pixels with this "
					"driver. Not seen in a game yet: turn it off if there are black pixels where something moves.");
			}

			bool sharperEdge = SharperEdge::gOn.load(std::memory_order_relaxed);
			if (api->Checkbox("Sharper edge", &sharperEdge))
			{
				SharperEdge::gOn.store(sharperEdge, std::memory_order_relaxed);
				api->SetBool(self, "SharperEdge", sharperEdge);
				NotifySettingChanged(NoticeKind::LiveSaved, "Sharper edge");
			}
			HelpFor("SharperEdge", "Where the scene goes fast, the generated frames are softer and full of specks near the edges of the screen. This keeps them clear\n"
					   "there. The line where the picture ends can be easier to see then. Only with \"Warp colors in composition\", for all models but\n"
					   "XMX (native). Costs nothing. Not tried in a game yet.");

			bool stillShadows = StillShadows::gOn.load(std::memory_order_relaxed);
			if (api->Checkbox("Shadows that stand still (Sharper motion, experimental)", &stillShadows))
			{
				StillShadows::gOn.store(stillShadows, std::memory_order_relaxed);
				api->SetBool(self, "StillShadows", stillShadows);
				NotifySettingChanged(NoticeKind::LiveSaved, "Shadows that stand still");
			}
			if (stillShadows && !Plugin::options.sharpMotion.load(std::memory_order_relaxed))
			{
				api->SameLine();
				api->TextDisabled("off: Sharper motion is off");
			}
			HelpFor("StillShadows", "The shadow of a car that the camera follows stands still on the screen while the road goes through under it, and the generated\n"
					   "frames have its edge twice. This puts the edge where the game's own frames have it, only where the picture goes fast. In a\n"
					   "test scene the edge comes out 15 to 24 % nearer to the real picture. A scene without such a shadow is 3 to 4 % farther off,\n"
					   "but not with \"GhostBuster\" beside it. Only with \"Sharper motion\". Not tried in a game yet.");

			bool curved = CurvedFrames::gOn.load(std::memory_order_relaxed);
			if (api->Checkbox("Generated frames along the camera's turn (experimental)", &curved))
			{
				CurvedFrames::gOn.store(curved, std::memory_order_relaxed);
				CurvedFrames::gCamera.store(CurvedFrames::Camera::Unknown, std::memory_order_relaxed);
				CurvedFrames::gFrames.store(0u, std::memory_order_relaxed);
				api->SetBool(self, "CurvedFrames", curved);
				NotifySettingChanged(NoticeKind::LiveSaved, "Generated frames along the camera's turn");
			}
			if (curved)
			{
				api->SameLine();
				api->TextDisabled(CurvedFrames::gCamera.load(std::memory_order_relaxed) == CurvedFrames::Camera::None ? (CurvedFrames::gWrong.load(std::memory_order_relaxed)
					? "off: the camera that the game gives turns otherwise than its picture" : "off: the game doesn't give its camera") :
					CurvedFrames::gFrames.load(std::memory_order_relaxed) != 0u ? "on" : "waiting for the camera to turn");
			}
			HelpFor("CurvedFrames", "While the camera turns, the scene moves along curves, but XeFG goes in straight lines from one real frame to the next one.\n"
					   "With 90 degrees of view and 6 degrees a frame that is 2 pixels at 1080p, between the middle and the edge: the generated\n"
					   "frames seem to shake against the real ones. This puts them on the curve. Only while the camera turns, and only with\n"
					   "\"Warp colors in composition\". A game that doesn't give its camera stays as it is, and so does one\n"
					   "whose camera doesn't fit the motion in its picture: that is looked at now and then. Not tried in a game yet.");

			bool fineFlow = Plugin::options.fineFlow;
			if (api->Checkbox("Finer optical flow (DP4A models)", &fineFlow))
			{
				Plugin::options.fineFlow = fineFlow;
				api->SetBool(self, "FineFlow", fineFlow);
				NotifySettingChanged(NoticeKind::LiveSaved, "Finer optical flow");
			}
			if (const int32_t model = FineFlow::gModel.load(std::memory_order_relaxed); fineFlow && model != 0)
			{
				api->SameLine();
				api->TextDisabled(model == FineFlow::kModel ? "on" : "off: other_model");
			}
			HelpFor("FineFlow", "XeFG looks for motion at half of the picture's size instead of a quarter: for small and thin things that move\n"
					   "by themselves, which the game's motion vectors miss. Only with the network paths \"Fallback (DP4a)\" and\n"
					   "\"DP4A Performance\", on all APIs: the model of the other paths doesn't have the choice. In a test scene the\n"
					   "generated frames got about a fifth closer to the real ones, for half as much more work on the networks.\n"
					   "\"Measure in game\" says what it costs here.");

			// Two settings of one thing. Their keys are older than that: CleanTrails is the item itself, GhostBuster what it does after a very quick turn
			bool cleanTrails = Plugin::options.cleanTrails;
			if (api->Checkbox("GhostBuster (experimental)", &cleanTrails))
			{
				Plugin::options.cleanTrails = cleanTrails;
				api->SetBool(self, "CleanTrails", cleanTrails);
				NotifySettingChanged(NoticeKind::LiveSaved, "GhostBuster");
			}
			if (cleanTrails)
			{
				api->SameLine();
				switch (CleanTrails::Now())
				{
				case CleanTrails::State::Waiting: api->TextDisabled("[waiting for the game's frames]"); break;
				case CleanTrails::State::NotHere: api->TextDisabled("[not possible here]"); break;
				case CleanTrails::State::Unreadable: api->TextDisabled("[off: the game's pictures have a format it can't read]"); break;
				case CleanTrails::State::Failed: api->TextDisabled("[off: it couldn't be created, the log says more]"); break;
				default: api->TextDisabled("[on]"); break;
				}
			}
			HelpFor("CleanTrails", "Off by default. For the blurred trail behind something that moves in front of a scene, as a car on a road,\n"
					   "and for the picture's edges while the camera turns. Only one of the two real frames has what is there: this\n"
					   "takes it from that one, by the game's depth and motion vectors, instead of a blend of both.\n"
					   "Each place is held against the two real frames first: where the game's motion vectors don't fit them, it\n"
					   "stays as it was. No frame is left out for it.\n"
					   "Where a game's motion vectors are wrong at the rim of what moves, 'MV edge fix' below mends them for it.\n"
					   "If the HUD gets torn near a moving object, turn it off: a see-through HUD can't be told from the scene in a\n"
					   "game that gives no picture without it. New, not tried in a game yet.");
			bool ghostBuster = Plugin::options.ghostBuster;
			if (cleanTrails)
			{
				static const char* const ShowNames[] = { "Nothing", "What is mended, in color", "Only the right half is mended" };
				int32_t show = std::clamp(Plugin::options.ghostBusterShow.load(std::memory_order_relaxed), 0, 2);
				if (api->Combo("GhostBuster: show", &show, ShowNames, 3, nullptr)) // not kept for the next start
					Plugin::options.ghostBusterShow.store(show, std::memory_order_relaxed);
				HelpMarker("To see what it does. In color: red is what it mends behind something that moves, blue at the picture's edges,\n"
						   "and yellow is where it does nothing, as the game's motion vectors don't fit the pictures there.\n"
						   "Off again at the game's next start. A screenshot with the colors helps when you report a game.");
			}
			// What it mends by is the game's motion vectors. This mends those, before XeFG reads them
			if (int32_t mvEdgeFix = std::clamp(Plugin::options.mvEdgeFixMode.load(), 0, MvEdgeFixPolicy::kNever); cleanTrails || mvEdgeFix != 0)
			{
				const char* const MvEdgeFixNames[] = { cleanTrails ? "1, with GhostBuster" : "Off", "1 (Edge-only)", "2 (Dilate 3x3 + Edge)", "Never" };
				{
					ScopedDisable dis(!isD3D12 && !isVulkan);
					if (api->Combo("MV edge fix", &mvEdgeFix, MvEdgeFixNames, 4, nullptr))
					{
						Plugin::options.mvEdgeFixMode = mvEdgeFix;
						api->SetInt(self, "MvEdgeFixMode", mvEdgeFix);
						NotifySettingChanged(NoticeKind::LiveSaved, "MV edge fix");
					}
				}
				HelpFor("MvEdgeFixMode", "Repairs missing or background-bleeding motion vectors at foreground silhouettes\n"
						   "(e.g. car trails or ghosting behind fast-moving objects over scrolling roads/backgrounds).\n"
						   "GhostBuster brings the first one with it, as it goes by these vectors. In this mod's own test what was\n"
						   "left beside a car halved again with both. Where a game's vectors are right it changes nothing.\n"
						   "  - 1 (Edge-only): cleans silhouette edge pixels only.\n"
						   "  - 2 (Dilate 3x3 + Edge): dilates foreground MVs across a 3x3 neighborhood first;\n"
						   "    try if mode 1 still leaves faint trails, though it can over-dilate thin details.\n"
						   "XEFG_MV_EDGE_FIX overrides this at startup.");
			}
			if (cleanTrails || ghostBuster)
			{
				if (api->Checkbox("GhostBuster: start anew after a very quick turn", &ghostBuster))
				{
					Plugin::options.ghostBuster = ghostBuster;
					api->SetBool(self, "GhostBuster", ghostBuster);
					NotifySettingChanged(NoticeKind::LiveSaved, "GhostBuster: start anew after a very quick turn");
				}
				HelpFor("GhostBuster", "Off by default. When the camera turns by more than 45 degrees within a frame (30 where the game's motion\n"
						   "vectors leave the camera out), or a scope zooms by more than 14 degrees, one frame isn't generated\n"
						   "instead of a smeared one. Not for shooters: quick flicks and scopes would stutter each time.");
			}

			bool cameraCut = Plugin::options.cameraCutDetection;
			if (api->Checkbox("Camera cut detection", &cameraCut))
			{
				Plugin::options.cameraCutDetection = cameraCut;
				api->SetBool(self, "CameraCutDetection", cameraCut);
				NotifySettingChanged(NoticeKind::LiveSaved, "Camera cut detection");
			}
			if (cameraCut)
			{
				const uint64_t cuts = SceneCut::Cuts();
				switch (SceneCut::Now())
				{
				case SceneCut::State::CameraTells: api->SameLine(); api->TextDisabled("[by the game's camera]"); break;
				case SceneCut::State::Looking: api->SameLine(); api->TextDisabled(("[by the picture, cuts so far: " + std::to_string(cuts) + "]").c_str()); break;
				default: break;
				}
			}
			HelpMarker("Stops brief image smearing or warping when a cutscene switches\n"
					   "camera angles or when your character teleports.\n"
					   "In games that don't tell where their camera is, cuts are seen in the picture.");

			int32_t depthOv = Plugin::options.depthInvertedOverride.load();
			if (api->Combo("Depth inverted", &depthOv, TriStateNames, 3, nullptr))
			{
				Plugin::options.depthInvertedOverride = depthOv;
				api->SetInt(self, "DepthInvertedOverride", depthOv);
				NotifySettingChanged(NoticeKind::LiveSaved, "Depth inverted");
			}
			HelpMarker("Fixes broken background/foreground blurring if a game sends depth backwards.\n"
					   "Leave on 'Auto (Game)' unless generated frames look heavily distorted.");

			int32_t jitterOv = Plugin::options.jitteredMvOverride.load();
			if (api->Combo("Jittered motion vectors", &jitterOv, TriStateNames, 3, nullptr))
			{
				Plugin::options.jitteredMvOverride = jitterOv;
				api->SetInt(self, "JitteredMvOverride", jitterOv);
				NotifySettingChanged(NoticeKind::LiveSaved, "Jittered motion vectors");
			}
			HelpMarker("Fixes shaky or vibrating edges in games that send jittered motion data.\n"
					   "Leave on 'Auto (Game)' unless thin edges shimmer during motion.");

			bool ignoreReset = Plugin::options.ignoreGameReset;
			if (api->Checkbox("Ignore game Reset signals", &ignoreReset))
			{
				Plugin::options.ignoreGameReset = ignoreReset;
				api->SetBool(self, "IgnoreGameReset", ignoreReset);
				NotifySettingChanged(NoticeKind::LiveSaved, "Ignore game Reset signals");
			}
			HelpMarker("Fixes rare games where frame generation stutters or turns itself off\n"
					   "every frame because the game keeps sending false reset signals.");

			bool pauseInMenus = Plugin::options.pauseInMenus;
			if (api->Checkbox("No generated frames in the game's menus", &pauseInMenus))
			{
				Plugin::options.pauseInMenus = pauseInMenus;
				api->SetBool(self, "PauseInMenus", pauseInMenus);
				NotifySettingChanged(NoticeKind::LiveSaved, "No generated frames in the game's menus");
			}
			if (pauseInMenus)
			{
				api->SameLine();
				api->TextDisabled(game_pause::gPaused.load(std::memory_order_relaxed) ? "[the game is in one now]"
					: game_pause::gNotGoneBy.load(std::memory_order_relaxed) ? "[this game always says so, not gone by]" : "[on]");
			}
			HelpMarker("On by default. Many games tell DLSS when they show a menu or a film instead of their own frames. Nothing is\n"
					   "generated then: the pointer and the text stay sharp, and the graphics card has less to do.\n"
					   "Turn it off if a game's films or menus should run with generated frames. Without effect in games that say nothing.");
		}

		if (Group("rr", "Ray reconstruction", false))
		{
			bool ownRr = api->GetBool(self, "OwnRr", false);
			if (api->Checkbox("Open Image Denoise (Experimental, DX12, any newer card)", &ownRr))
			{
				api->SetBool(self, "OwnRr", ownRr);
				NotifySettingChanged(NoticeKind::RestartGame, "Open Image Denoise");
			}
			HelpMarker("For games with DLSS Ray Reconstruction: the network of Intel's Open Image Denoise 3.0 takes the noise out and\n"
					   "upscales, with kernels for any card that has Shader Model 6.4. All of it is in the package. Turn ray\n"
					   "reconstruction on in the game, and pick Open Image Denoise (dlssg-to-xefg) in OptiScaler. It takes about\n"
					   "0.3 GB of video memory at 1080p, 0.6 GB at 1440p and 1.3 GB at 4K, and nobody has measured how long a\n"
					   "picture takes: the time is here once it runs. (new, never run on a graphics card)");
			if (ownRrOffered)
			{
				const auto now = own_rr::GetStatus();
				if (!now.why.empty())
					Yellow(("Off: " + now.why).c_str());
				else if (now.width == 0u)
					api->Text("Waiting for a game with ray reconstruction");
				else if (!now.ready)
					Yellow("Only made larger so far: the driver is at the network's kernels");
				else
					api->Text(std::format("{}x{} to {}x{}: {:.2f} ms, {} MB{}{}", now.width, now.height, now.outWidth, now.outHeight, now.ms, now.megabytes, now.waves.empty() ? "" : ", ", now.waves).c_str());
			}
			else if (ownRr)
				api->Text(OPTI_API_HAS(api, RegisterProvider) ? "Off: restart the game" : "Off: this OptiScaler doesn't take ray reconstruction from a plugin, it needs a newer one");

			bool on = api->GetBool(self, "RayReconstruction", false);
			if (api->Checkbox("FSR Ray Regeneration (Experimental, DX12, RX 9000)", &on))
			{
				api->SetBool(self, "RayReconstruction", on);
				if (on)
					rr::TryAgain();
				NotifySettingChanged(NoticeKind::RestartGame, "FSR Ray Regeneration");
			}
			HelpMarker("For games with DLSS Ray Reconstruction: AMD's FSR Ray Regeneration takes the noise out, then FSR upscales.\n"
					   "Needs amd_fidelityfx_denoiser_dx12.dll and amd_fidelityfx_upscaler_dx12.dll from AMD's FidelityFX SDK, in a\n"
					   "folder rr beside this mod's dll. The package has them. AMD offers the denoiser for the RX 9000 series only.\n"
					   "Turn ray reconstruction on in the game as well. (new, never run on such a card)");
			if (rayReconstructionOffered)
			{
				const auto now = rr::GetStatus();
				if (now.width == 0u)
					api->Text(now.why.empty() ? "Waiting for a game with ray reconstruction" : ("Off: " + now.why).c_str());
				else
				{
					api->Text(std::format("{}x{} to {}x{}: {}, {}", now.width, now.height, now.outWidth, now.outHeight, now.denoiser.empty() ? "not denoised" : now.denoiser,
						now.upscaler.empty() ? "not upscaled" : now.upscaler).c_str());
					if (!now.why.empty())
						Yellow(("Only upscaled: " + now.why).c_str());
				}
				int32_t stability = rr::options.stability.load(std::memory_order_relaxed);
				if (api->SliderInt("The denoiser's stability", &stability, -1, 100, stability < 0 ? "AMD's own" : "%d %%"))
					rr::options.stability = std::clamp(stability, -1, 100);
				if (api->ItemDeactivatedAfterEdit())
				{
					api->SetInt(self, "RayReconstructionStability", rr::options.stability.load(std::memory_order_relaxed));
					NotifySettingChanged(NoticeKind::LiveSaved, "Ray reconstruction's stability");
				}
				HelpMarker("How much the denoiser holds on to what was there before. 50 % by default. All the way left: AMD's own\n"
						   "choice, 100 %, with which moving signs and changing light lag behind. Lower keeps reflections and fine\n"
						   "detail sharper, higher flickers less.");
				int32_t detail = rr::options.detail.load(std::memory_order_relaxed);
				if (api->SliderInt("Detail that isn't denoised", &detail, 0, 50, "%d %%"))
					rr::options.detail = std::clamp(detail, 0, 50);
				if (api->ItemDeactivatedAfterEdit())
				{
					api->SetInt(self, "RayReconstructionDetail", rr::options.detail.load(std::memory_order_relaxed));
					NotifySettingChanged(NoticeKind::LiveSaved, "Ray reconstruction's detail");
				}
				HelpMarker("A share of the light goes round the denoiser: hair, foliage and ripples stay, and so does some noise.");
				int32_t marked = rr::options.marked.load(std::memory_order_relaxed);
				if (api->SliderInt("Rain and sparks that aren't denoised (Experimental)", &marked, 0, 100, marked ? "%d %%" : "Off"))
					rr::options.marked = std::clamp(marked, 0, 100);
				if (api->ItemDeactivatedAfterEdit())
				{
					api->SetInt(self, "RayReconstructionMarked", rr::options.marked.load(std::memory_order_relaxed));
					NotifySettingChanged(NoticeKind::LiveSaved, "Rain and sparks that aren't denoised");
				}
				HelpMarker("Games can mark rain, sparks and textures that move for DLSS. That much of them goes round the denoiser, which\n"
						   "would drag them along, and it gets the light from beside them. Some noise stays there. Off by default, and\n"
						   "without effect in games that mark nothing. (new, never run on such a card)");
				const auto chose = [&](const char* label, std::atomic<int>& of, const char* const* names, int32_t count, const char* help) {
					int32_t v = std::clamp(of.load(std::memory_order_relaxed), 0, count - 1);
					const bool now = api->Combo(label, &v, names, count, nullptr);
					if (now)
					{
						of = v;
						NotifySettingChanged(NoticeKind::LiveSaved, std::string(label, std::string_view(label).find("##")).c_str());
					}
					HelpMarker(help);
					return now;
				};
				static const char* const kDiffuse[] = { "Auto", "As direct light", "Estimated ray lengths" };
				static const char* const kReflections[] = { "Auto", "Without their ray lengths" };
				static const char* const kParticles[] = { "Auto", "Use the game's", "Don't use it" };
				if (chose("Diffuse light##Rr", rr::options.diffuse, kDiffuse, 3,
					"How the denoiser takes light that isn't a reflection. Auto goes by whether the game gives the lengths of its rays.\n"
					"Estimated: for games with path tracing that give none, as Cyberpunk 2077. Try the others if this light stays noisy\n"
					"or is smeared. It costs nothing. (new, never run on such a card)"))
					api->SetInt(self, "RayReconstructionDiffuse", rr::options.diffuse.load(std::memory_order_relaxed));
				if (chose("Reflections##Rr", rr::options.reflections, kReflections, 2,
					"Some games give lengths of the reflections' rays that are all 0. Without them the denoiser takes reflections as\n"
					"direct light. Auto does that in Cyberpunk 2077. Try it if reflections lag behind or are noisy.\n"
					"It costs nothing. (new, never run on such a card)"))
					api->SetInt(self, "RayReconstructionReflections", rr::options.reflections.load(std::memory_order_relaxed));
				if (chose("The game's picture before particles##Rr", rr::options.particles, kParticles, 3,
					"With it smoke and sparks go round the denoiser. In Cyberpunk 2077 it is much darker than the finished picture, and\n"
					"all of the noise would stay: Auto doesn't use it there. Choose \"Don't use it\" if the whole picture stays noisy.\n"
					"It costs nothing. (new, never run on such a card)"))
					api->SetInt(self, "RayReconstructionParticles", rr::options.particles.load(std::memory_order_relaxed));
				if (!now.guides.empty())
					api->TextDisabled(now.guides.c_str());
				if (now.mended != 0u)
					api->Text(std::format("Points mended after the denoiser: {}, its history begun anew {} times", now.mended, now.resets).c_str());
			}
			else if (on)
				api->Text(OPTI_API_HAS(api, RegisterProvider) ? "Off: restart the game" : "Off: this OptiScaler doesn't take ray reconstruction from a plugin, it needs a newer one");

			bool openRr = api->GetBool(self, "OpenRr", false);
			if (api->Checkbox("OpenRR (Experimental, RX 9000 and RX 7000)", &openRr))
			{
				api->SetBool(self, "OpenRr", openRr);
				if (openRr)
					open_rr::TryAgain();
				NotifySettingChanged(NoticeKind::RestartGame, "OpenRR");
			}
			HelpMarker("For games with DLSS Ray Reconstruction: OpenRR runs NVIDIA's own network on the Radeon. It does the upscaling too.\n"
					   "Needs OpenNrRrRuntime.dll and the folder opennr-rr from OpenRR's release, in a folder rr beside this mod's dll, and an\n"
					   "nvngx_dlssd.dll that it takes (310.7.128, 310.9.0, 310.9.1 or 310.9.16), the game's own or one beside the mod.\n"
					   "The package has the first two. The first start makes the network ready for the graphics card, which can take a while.\n"
					   "Then pick OpenRR (dlssg-to-xefg) in OptiScaler.\n"
					   "Direct3D 12 and Vulkan. In a Vulkan game it needs one of the driver's queues for itself. The mod asks for it when the game\n"
					   "starts, so dlssg_to_xefg_loader.asi has to be in OptiScaler's folder plugins, with LoadAsiPlugins=true. If the game takes\n"
					   "them all, it says so here. (new, never run on such a card)");
			if (openRrOffered)
			{
				const auto now = open_rr::GetStatus();
				if (!now.why.empty())
					Yellow(("Off: " + now.why).c_str());
				else if (now.width == 0u && !now.vulkan.empty())
					Yellow(("Not on this game's Vulkan device: " + now.vulkan).c_str());
				else if (now.width == 0u)
					api->Text("Waiting for a game with ray reconstruction");
				else if (now.ready)
					api->Text(std::format("{}x{} to {}x{}: {:.2f} ms", now.width, now.height, now.outWidth, now.outHeight, now.ms).c_str());
				else
					Yellow(("Only upscaled so far: " + now.doing).c_str());
				static const char* const ModeNames[] = { "New", "Fast (experimental)", "Legacy" };
				int32_t mode = std::clamp(open_rr::options.mode.load(std::memory_order_relaxed), 0, 2);
				if (api->Combo("OpenRR's kernels", &mode, ModeNames, 3, nullptr))
				{
					open_rr::options.mode = std::clamp(mode, 0, 2);
					api->SetInt(self, "OpenRrMode", std::clamp(mode, 0, 2));
					NotifySettingChanged(NoticeKind::LiveSaved, "OpenRR's kernels");
				}
				HelpMarker("OpenRR's own choice. New: quick, and the default. Fast: quicker still, with more loss in motion and on very\n"
						   "bright points. Legacy: the closest to NVIDIA's, and the slowest.");
				bool marked = open_rr::options.marked.load(std::memory_order_relaxed);
				if (api->Checkbox("The game's mask for rain and sparks (Experimental)", &marked))
				{
					open_rr::options.marked = marked;
					api->SetBool(self, "OpenRrMarked", marked);
					NotifySettingChanged(NoticeKind::LiveSaved, "The game's mask for rain and sparks");
				}
				HelpMarker("Games can mark what changes fast, and the network holds on to it for a shorter time then. OpenRR has it off by\n"
						   "default as well. Without effect in games that mark nothing. (new, never run on such a card)");
				static const char* const SkinNames[] = { "As the game has it", "Nothing under 0", "From 0 to 1" };
				int32_t skin = std::clamp(open_rr::options.skin.load(std::memory_order_relaxed), 0, 2);
				if (api->Combo("The game's guide for skin (Experimental)", &skin, SkinNames, 3, nullptr))
				{
					skin = std::clamp(skin, 0, 2);
					open_rr::options.skin = skin;
					api->SetInt(self, "OpenRrSkin", skin);
					NotifySettingChanged(NoticeKind::LiveSaved, "The game's guide for skin");
				}
				HelpMarker("Some games write more than skin into it: Resident Evil Requiem has values under 0 on glass, and the network makes noise\n"
						   "of them there and in reflections. Nothing under 0 makes it weaker. As the game has it is what DLSS does, and the default.\n"
						   "(new, never run on such a card)");
				bool even = open_rr::options.even.load(std::memory_order_relaxed);
				if (api->Checkbox("Less slow flicker (Experimental)", &even))
				{
					open_rr::options.even = even;
					api->SetBool(self, "OpenRrEven", even);
					NotifySettingChanged(NoticeKind::LiveSaved, "Less slow flicker");
				}
				HelpMarker("Path traced light that wanders over walls and floors for a few frames is evened out before the network sees it: each\n"
						   "8x8 pixels are compared with themselves in up to 14 frames before. Light that really changes comes a frame later.\n"
						   "Turn it off if signs or screens that move lag behind. Direct3D 12 only. (new, never run on such a card)");
			}
			else if (openRr)
				api->Text(OPTI_API_HAS(api, RegisterProvider) ? "Off: restart the game" : "Off: this OptiScaler doesn't take ray reconstruction from a plugin, it needs a newer one");
		}

		if (Group("ssgi", "Light and reflections (SSRTGI, SSR)", false))
		{
			auto light = xemfg_ssgi::Choice::Unpack(xemfg_ssgi::route::choice.load(std::memory_order_relaxed));
			const auto now = xemfg_ssgi::route::Read();
			const auto keep = [&] { xemfg_ssgi::route::choice.store(light.Pack(), std::memory_order_relaxed); };
			if (api->Checkbox("Light and shade between what is on the screen (Experimental)", &light.on))
			{
				keep();
				api->SetBool(self, "Ssgi", light.on);
				NotifySettingChanged(now.followed ? NoticeKind::LiveSaved : NoticeKind::RestartGame, "Light from surface to surface");
			}
			HelpMarker("For games without ray tracing: a lit red wall makes the floor beside it red, and corners get darker. It is found in the picture\n"
					   "and its depth, right before the game's DLSS, FSR or XeSS gets them, on any graphics card. Only what is on the screen gives\n"
					   "light. Fog and glass get the light of what is behind them (see Less of it in the distance). It takes the graphics card's time for every pixel that the game draws.\n"
					   "Turn ambient occlusion off in the game, or the shade down here, if corners get too dark. (new, no game has been tried with it)");
			if (api->Checkbox("Reflections on level ground (SSR, experimental)", &light.mirrors))
			{
				keep();
				api->SetBool(self, "Ssr", light.mirrors);
				NotifySettingChanged(now.followed ? NoticeKind::LiveSaved : NoticeKind::RestartGame, "Reflections on level ground");
			}
			HelpMarker("Floors, streets and still water mirror what stands on them, as if they were wet. A game doesn't say how smooth its surfaces are,\n"
					   "so whatever is flat and faces up does it. Only what is on the screen is mirrored. Turn it off where the ground is meant to be dry.\n"
					   "(new, no game has been tried with it)");
			if (light.Any() && !now.followed)
				api->Text(now.why.empty() ? "Off: restart the game" : ("Off: " + now.why).c_str());
			else if (light.Any())
			{
				if (!now.why.empty())
					Yellow(("Without it: " + now.why).c_str());
				else if (now.width == 0u)
					api->Text("Waiting for a Direct3D 12 game's DLSS, FSR or XeSS");
				else
					api->Text(std::format("{}x{}{}", now.width, now.height, now.unreal ? ", an Unreal game" : "").c_str());
				// Both true when there is something to save
				const auto slider = [&](const char* name, int& value, int least, int most, const char* help) {
					int32_t v = value;
					if (api->SliderInt(name, &v, least, most, "%d %%"))
					{
						value = std::clamp(v, least, most);
						keep();
					}
					const bool done = api->ItemDeactivatedAfterEdit();
					if (done)
						NotifySettingChanged(NoticeKind::LiveSaved, name);
					HelpMarker(help);
					return done;
				};
				const auto combo = [&](const char* name, int& value, const char* const* names, int count, const char* help) {
					int32_t v = value;
					const bool done = api->Combo(name, &v, names, count, nullptr);
					if (done)
					{
						value = std::clamp(v, 0, count - 1);
						keep();
						NotifySettingChanged(NoticeKind::LiveSaved, name);
					}
					HelpMarker(help);
					return done;
				};
				static const char* const Much[] = { "Little (fast)", "Usual", "Much (slow)" };
				static const char* const Shown[] = { "The picture", "Only the shade", "Only the light", "Only the reflections", "Which way everything faces" };
				static const char* const States[] = { "Auto", "Readable", "As Unreal does" };
				if (light.on)
				{
					if (slider("Light", light.light, 0, 200, "How much of the light that comes from other surfaces is added. 100 %: as much as would come."))
						api->SetInt(self, "SsgiLight", light.light);
					if (slider("Shade", light.shade, 0, 100, "How dark corners get."))
						api->SetInt(self, "SsgiShade", light.shade);
					if (slider("How far it looks", light.reach, 5, 100, "In parts of the picture's height."))
						api->SetInt(self, "SsgiReach", light.reach);
					if (slider("Less of it in the distance", light.away, 0, 100, "For fog, which gets the light of what is behind it: the more, the nearer it ends. 0 %: it is the same everywhere."))
						api->SetInt(self, "SsgiAway", light.away);
					static const char* const Most[] = { "Whatever comes", "1 x its own", "2 x", "3 x", "4 x", "5 x", "6 x", "7 x", "8 x", "9 x", "10 x" };
					if (combo("Most light that a surface gets", light.most, Most, 11, "In times of its own color. For dark things that look veiled beside something bright."))
						api->SetInt(self, "SsgiMost", light.most);
					if (api->Checkbox("No shade on what is bright", &light.bright))
					{
						keep();
						api->SetBool(self, "SsgiBright", light.bright);
						NotifySettingChanged(NoticeKind::LiveSaved, "No shade on what is bright");
					}
					HelpMarker("Lamps, and what the sun shines on.");
				}
				if (light.mirrors)
				{
					if (slider("How strong the reflections are", light.strength, 0, 200, "100 %: as much as water does, which is little from above and a lot far away."))
						api->SetInt(self, "SsrStrength", light.strength);
					if (slider("How blurred the reflections are", light.blur, 0, 100, "0 %: as a mirror."))
						api->SetInt(self, "SsrBlur", light.blur);
				}
				if (combo("How much it looks", light.quality, Much, 3, "More has less noise."))
					api->SetInt(self, "SsgiQuality", light.quality);
				if (slider("Relief", light.relief, 0, 100,
						"Joints between bricks, grain and folds, which the depth doesn't have: light and reflections go by them, too. It is guessed from the\n"
						"picture, where darker counts as deeper, so painted patterns get a little of it as well. 0 %: off."))
					api->SetInt(self, "SsgiRelief", light.relief);
				if (combo("Show", light.show, Shown, 5, "To see what it does by itself."))
					api->SetInt(self, "SsgiShow", light.show);
				int states = std::clamp(xemfg_ssgi::route::states.load(std::memory_order_relaxed), 0, 2);
				if (combo("How the game leaves its textures", states, States, 3,
						"Leave it on Auto unless blocks or wrong colors show up with the light on: then try the others. Auto takes an Unreal game by its\n"
						"file's name."))
				{
					xemfg_ssgi::route::states.store(states, std::memory_order_relaxed);
					api->SetInt(self, "SsgiStates", states);
				}
			}
		}

		if (Group("pacing", "Pacing & latency", false))
		{
			// Stored values: 0 = Auto, 1 = Off (as before v17r75), 2 = On.
			static const char* const HostModeNames[] = { "Auto", "Off", "On" };
			int32_t hostMode = std::clamp(Plugin::options.xefgHostMode.load(std::memory_order_relaxed), 0, 2);
			if (api->Combo("XeFG output host", &hostMode, HostModeNames, 3, nullptr))
			{
				Plugin::options.xefgHostMode.store(hostMode, std::memory_order_relaxed);
				api->SetInt(self, "XeFgHostMode", hostMode);
				NotifySettingChanged(NoticeKind::RestartGame, "XeFG output host");
			}
			HelpMarker("Automatically attaches to Intel's libxess_fg.dll when OptiScaler uses FGOutput=XeFG (no XeFGPath needed),\n"
					   "and also supports [Libraries] XeFGPath proxy mode. Unlocks MFG + model 16 + CUDA/WMMA on non-Intel GPUs\n"
					   "and yields to foreign FG mods. Off takes effect after restarting the game. Overridden by XEFG_HOST.");
			{
				const auto hs = XeFgHost::GetStatusSnapshot();
				if (hs.poisoned)
				{
					Red("XeFG host: poisoned (restart game)");
				}
				else if (hs.active)
				{
					const char* label = (hs.attachMode == "proxy") ? "proxy" : "active (auto)";
					const std::string line = hs.execRoute.empty()
						? std::format("XeFG host: {} (v{}, unlock: {}, model {}, contexts: {})",
							label, hs.version.empty() ? "?" : hs.version, hs.unlockState, hs.activeModel, hs.activeContexts)
						: std::format("XeFG host: {} (v{}, unlock: {}, model {}, route: {}, contexts: {})",
							label, hs.version.empty() ? "?" : hs.version, hs.unlockState, hs.activeModel, hs.execRoute, hs.activeContexts);
					Green(line.c_str());
					if (hs.shownOf != 0u)
					{
						const std::string shown = std::format("Shown by Intel's swap chain: {:.2f}x{}", hs.shownEach,
							hs.shownAlone ? std::format(", {} of {} pictures without a generated frame", hs.shownAlone, hs.shownOf) : "");
						if (hs.shownAlone * 10u >= hs.shownOf)
							Yellow(shown.c_str());
						else
							api->Text(shown.c_str());
					}
				}
				else if (hs.state == "intel_native")
				{
					const std::string line = std::format("XeFG host: intel_native (v{}, contexts: {})",
						hs.version.empty() ? "?" : hs.version, hs.activeContexts);
					Green(line.c_str());
				}
				else if (hs.armed)
				{
					const std::string line = std::format("XeFG host: armed (auto, v{})",
						hs.version.empty() ? "?" : hs.version);
					api->TextDisabled(line.c_str());
				}
				else if (hs.state == "off")
				{
					api->TextDisabled("XeFG host: off");
				}
				else if (hs.state == "skipped" || hs.state == "late" || hs.state == "rolled_back")
				{
					const std::string line = hs.attachReason.empty()
						? std::format("XeFG host: {}", hs.state)
						: std::format("XeFG host: {} ({})", hs.state, hs.attachReason);
					Yellow(line.c_str());
				}
				else if (hs.state != "inactive" && !hs.state.empty())
				{
					const std::string line = std::format("XeFG host: {} (unlock: {})", hs.state, hs.unlockState);
					Yellow(line.c_str());
				}
				else
				{
					api->TextDisabled("XeFG host: inactive (nvngx route)");
				}

				static const char* const HostPacingNames[] = { "Auto (HostPresentWait)", "XeFG Native" };
				int32_t hostPacing = std::clamp(Plugin::options.hostPacingMode.load(std::memory_order_relaxed), 0, 1);
				if (api->Combo("Host pacing", &hostPacing, HostPacingNames, 2, nullptr))
				{
					Plugin::options.hostPacingMode.store(hostPacing, std::memory_order_relaxed);
					api->SetInt(self, "HostPacingMode", hostPacing);
					Pacing::HostPresentWait::RefreshPolicy();
				}
				HelpMarker("Controls frame pacing on the DX12 XeFG host route (3x+; 2x uses XeFG native pacing).\n"
						   "Overridden by XEFG_PACING_MODE=auto|hostwait|xefg.");

				static const char* const FlipMeterNames[] = { "Auto", "On", "Off" };
				int32_t flipMeter = std::clamp(Plugin::options.nvFlipMeteringMode.load(std::memory_order_relaxed), 0, 2);
				if (api->Combo("Host NV flip metering", &flipMeter, FlipMeterNames, 3, nullptr))
				{
					Plugin::options.nvFlipMeteringMode.store(flipMeter, std::memory_order_relaxed);
					api->SetInt(self, "HostFlipMetering", flipMeter);
					Pacing::HostPresentWait::RefreshPolicy();
				}
				HelpMarker("Uses NVIDIA NvAPI_D3D12_SetFlipConfig on the DX12 host route when available.\n"
						   "Overridden by XEFG_FLIP_METERING=auto|on|off.");

				const auto ps = Pacing::HostPresentWait::GetStatusSnapshot();
				bool hostYields = Plugin::options.hostPacingYields.load(std::memory_order_relaxed);
				if (api->Checkbox("Don't hold the game back (3x and more, experimental)", &hostYields))
				{
					Plugin::options.hostPacingYields.store(hostYields, std::memory_order_relaxed);
					api->SetBool(self, "HostPacingYields", hostYields);
					NotifySettingChanged(NoticeKind::LiveSaved, "Host pacing");
				}
				HelpMarker("XeFG makes a picture's frames only after the last frame before it was shown. Where the graphics card needs longer for the first one\n"
						   "than one frame's share, even spacing slows the game itself down. With this the frames follow each other a little quicker then:\n"
						   "the game keeps its rate, and one gap in each group is a little longer. Not with NVIDIA's flip metering.");
				bool steadyTime = Plugin::options.hostSteadyFrameTime.load(std::memory_order_relaxed);
				if (api->Checkbox("Tell XeFG a steady frame time (experimental)", &steadyTime))
				{
					Plugin::options.hostSteadyFrameTime.store(steadyTime, std::memory_order_relaxed);
					api->SetBool(self, "HostSteadyFrameTime", steadyTime);
					NotifySettingChanged(NoticeKind::LiveSaved, "Steady frame time");
				}
				HelpMarker("Where XeFG spaces the frames itself (2x, or \"XeFG Native\"), it goes by the time that the game took for its last picture on cards\n"
						   "that aren't Intel's, so one hitch puts the frames after it out of step. With this it's told that time without the hitches.\n"
						   "It does nothing while the host pacing above spaces the frames, or where OptiScaler is set to say no frame time.");
				bool lowLatency = Plugin::options.hostLowLatency.load(std::memory_order_relaxed);
				if (api->Checkbox("Keep the game from working ahead (experimental)", &lowLatency))
				{
					Plugin::options.hostLowLatency.store(lowLatency, std::memory_order_relaxed);
					api->SetBool(self, "HostLowLatency", lowLatency);
					NotifySettingChanged(NoticeKind::LiveSaved, "Low latency");
				}
				HelpMarker("Where the graphics card is the slow part, a game works up to three pictures ahead of it, and what you did waits in between. With this\n"
						   "the game begins its next picture only when that picture is about to be needed. It helps games without Reflex, XeLL or Anti-Lag 2;\n"
						   "next to one of those there's nothing left for it to do. DirectX 12, with OptiScaler's FGOutput = XeFG. The frame rate can drop a little.");
				if (lowLatency && hs.attached)
				{
					const double held = xemfg_hold::HeldMs();
					const char* const why = xemfg_hold::Why();
					api->TextDisabled(why ? std::format("Low latency: off, {}", why).c_str() : held < 0.0 ? "Low latency: waits for the game's next picture" :
						std::format("Low latency: the game was held for {:.1f} ms", held).c_str());
				}
				if (hs.state == "intel_native" || XmxPasses::StandIn())
				{
					bool hostPasses = Plugin::options.hostXmxPasses.load(std::memory_order_relaxed);
					if (api->Checkbox("The mod's passes in XeFG's XMX network (experimental)", &hostPasses))
					{
						Plugin::options.hostXmxPasses.store(hostPasses, std::memory_order_relaxed);
						api->SetBool(self, "HostXmxPasses", hostPasses);
						NotifySettingChanged(NoticeKind::LiveSaved, "XMX passes");
					}
					HelpMarker("Intel Arc cards with XMX: at 3x and 4x XeFG's motion networks run once for two real frames, the edges of what moves are padded where the\n"
							   "game renders below the output's size, and Sharper motion works where it's on. As with DLSS-G games, but here nobody has tried it on a card\n"
							   "yet. Where XeFG does something that the mod doesn't know, XeFG's own passes run. If it was off when the game started, restart the game.");
					if (hostPasses && hs.attached)
						api->TextDisabled(std::format("XMX network: {}", XmxPassesLine(XmxPasses::Last())).c_str());
				}
				bool hostWarp = Plugin::options.hostFrameWarp.load(std::memory_order_relaxed);
				if (api->Checkbox("Turn the frames with the mouse (Frame Warp, experimental)", &hostWarp))
				{
					Plugin::options.hostFrameWarp.store(hostWarp, std::memory_order_relaxed);
					api->SetBool(self, "HostFrameWarp", hostWarp);
					NotifySettingChanged(NoticeKind::LiveSaved, "Frame Warp");
				}
				HelpMarker("Every frame, the game's own and the generated ones, is turned to where the mouse points right before XeFG shows it, so looking around\n"
						   "feels like the higher frame rate. Moving and shooting get no quicker. It needs OptiScaler's FGOutput = XeFG and XeMFG-Host.exe (in the\n"
						   "package's folder \"standalone\"), and finds out by itself how the view follows the mouse. A gamepad's right stick works as well (XInput).\n"
						   "If it was off when the game started, restart the game.");
				if (hostWarp)
				{
					static constexpr auto kLimits = xemfg_warp::kNearLimits;
					static const std::array<std::string, kLimits.size()> kNames = [] {
						std::array<std::string, kLimits.size()> names{ "Off" };
						for (size_t i = 1u; i < kLimits.size(); ++i)
							names[i] = std::format("{:g}", kLimits[i] / 100.0);
						return names;
					}();
					static const std::array<const char*, kLimits.size()> kItems = [] {
						std::array<const char*, kLimits.size()> items{};
						for (size_t i = 0u; i < items.size(); ++i)
							items[i] = kNames[i].c_str();
						return items;
					}();
					int32_t most = Plugin::options.hostWarpMost.load(std::memory_order_relaxed);
					if (api->SliderInt("A frame is turned by at most", &most, xemfg_warp::kLeastTurn, xemfg_warp::kFurthestTurn, "%d degrees"))
						Plugin::options.hostWarpMost.store(xemfg_warp::ClampedTurn(most), std::memory_order_relaxed);
					if (api->ItemDeactivatedAfterEdit())
					{
						api->SetInt(self, "HostWarpMost", Plugin::options.hostWarpMost.load(std::memory_order_relaxed));
						NotifySettingChanged(NoticeKind::LiveSaved, "Frame Warp, the furthest turn");
					}
					HelpMarker("In a quick turn a frame would have to be turned further than there is picture for. More follows the hand closer then, and shows more of\n"
							   "the edge that the turn goes to stretched, as the game hasn't drawn that yet. 15 is the usual one. Slow turns are the same with every one.");
					if (bool memory = Plugin::options.hostWarpMemory.load(std::memory_order_relaxed); api->Checkbox("Remember what was at the edges (experimental)", &memory))
					{
						Plugin::options.hostWarpMemory.store(memory, std::memory_order_relaxed);
						api->SetBool(self, "HostWarpMemory", memory);
						NotifySettingChanged(NoticeKind::LiveSaved, "Frame Warp, what was at the edges");
					}
					HelpMarker("When the view turns back, the edge of a frame is filled with what the game showed there in the last second, where it would be stretched\n"
							   "otherwise. It takes 32 MB of video memory.");
					const int limit = Plugin::options.hostWarpNear.load(std::memory_order_relaxed);
					int32_t at = static_cast<int32_t>(std::lower_bound(kLimits.begin(), kLimits.end() - 1, limit) - kLimits.begin());
					if (api->Combo("What is nearer than this stays still", &at, kItems.data(), static_cast<int32_t>(kItems.size()), nullptr))
					{
						const int now = kLimits[static_cast<size_t>(std::clamp<int32_t>(at, 0, static_cast<int32_t>(kLimits.size()) - 1))];
						Plugin::options.hostWarpNear.store(now, std::memory_order_relaxed);
						api->SetInt(self, "HostWarpNear", now);
						NotifySettingChanged(NoticeKind::LiveSaved, "Frame Warp, what is near");
					}
					HelpMarker("For a weapon or hands that come along when the view turns, as they sway: Frame Warp sees by itself only what stands still on the screen.\n"
							   "It is in the game's own unit. Most engines count in meters, where 0.75 is a good start, Unreal Engine in centimeters, where it is 75.\n"
							   "A wall that is as near stays still as well.");
					if (bool measure = Plugin::options.hostWarpWeapon.load(std::memory_order_relaxed); api->Checkbox("Measure how near the weapon is (experimental)", &measure))
					{
						Plugin::options.hostWarpWeapon.store(measure, std::memory_order_relaxed);
						api->SetBool(self, "HostWarpWeapon", measure);
						NotifySettingChanged(NoticeKind::LiveSaved, "Frame Warp, the weapon's distance");
					}
					HelpMarker("Finds that limit by itself: while the view turns, a weapon or hands go along with the screen and are nearer than all of the scene. It\n"
							   "takes a second or two of looking around, and follows when the weapon is another one. Where nothing is found, the limit above counts.");
					if (Plugin::options.hostWarpWeapon.load(std::memory_order_relaxed) && hs.attached)
					{
						const double ends = xemfg_warp::host::WeaponEnds();
						api->TextDisabled(ends > 0.0 ? std::format("Something that stands still ends before {:.3g}", ends).c_str() : "No weapon found so far");
					}
					if (bool orbit = Plugin::options.hostWarpOrbit.load(std::memory_order_relaxed); api->Checkbox("Turn around the hero in third-person games (experimental)", &orbit))
					{
						Plugin::options.hostWarpOrbit.store(orbit, std::memory_order_relaxed);
						api->SetBool(self, "HostWarpOrbit", orbit);
						NotifySettingChanged(NoticeKind::LiveSaved, "Frame Warp, around the hero");
					}
					HelpMarker("Where the camera is behind the hero, it goes around the hero with the mouse, and what is near moves less than what is far away. With this\n"
							   "each place of a frame is turned by as much as it is far away. It takes a second or two of looking around until it's found what the camera\n"
							   "goes around, and needs the game's depth. In first-person games nothing changes. \"Remember what was at the edges\" rests while it is used.");
					if (Plugin::options.hostWarpOrbit.load(std::memory_order_relaxed) && hs.attached)
					{
						const double ahead = xemfg_warp::host::OrbitAhead();
						api->TextDisabled(ahead > 0.0 ? std::format("The camera goes around something {:.3g} ahead of it", ahead).c_str() :
							xemfg_warp::host::Begins() == 0.0 ? "The game doesn't say how far away things are, so this does nothing" : "Nothing found so far that the camera goes around");
					}
					if (bool late = Plugin::options.hostWarpLate.load(std::memory_order_relaxed); api->Checkbox("Read the mouse as late as possible (experimental)", &late))
					{
						Plugin::options.hostWarpLate.store(late, std::memory_order_relaxed);
						api->SetBool(self, "HostWarpLate", late);
						NotifySettingChanged(NoticeKind::LiveSaved, "Frame Warp, the mouse as late as possible");
					}
					HelpMarker("A frame may wait for the graphics card after its turn was worked out: the line below says how long. With this the turn is kept new until\n"
							   "the graphics card gets to the frame, which then takes the newest one. It gains that wait and nothing else. Under half a millisecond\n"
							   "there is nothing to gain.");
					if (const double begins = xemfg_warp::host::Begins(); limit != 0 && hs.attached && begins >= 0.0)
						api->TextDisabled(begins > 0.0 ? std::format("The game's picture begins at {:.3g}", begins).c_str() : "The game doesn't say how far away things are, so this does nothing");
				}
				if (hostWarp && hs.attached)
				{
					const char* const says = xemfg_warp::host::State();
					api->TextDisabled(std::format("Frame Warp: {}", says ? says : ps.installed ? "waits for generated frames" : "this version of XeFG isn't known").c_str());
					if (const double waits = xemfg_warp::host::QueueWaitMs(false); waits >= 0.0)
						api->TextDisabled(std::format("The graphics card turns a frame {:.2f} ms after it's told to, {:.2f} ms one time in ten", waits, xemfg_warp::host::QueueWaitMs(true)).c_str());
					if (const double newer = xemfg_warp::host::LateMs(false); newer >= 0.0 && Plugin::options.hostWarpLate.load(std::memory_order_relaxed))
						api->TextDisabled(std::format("It takes the turn by itself, {:.2f} ms newer than that, {:.2f} ms one time in ten", newer, xemfg_warp::host::LateMs(true)).c_str());
				}

				if (ps.active)
				{
					const std::string pLine = std::format("Host pacing: {} ({}x, rate {:.2f} ms, p50/p95 {:.2f}/{:.2f} ms, late {}{})",
						ps.state, ps.fgFactor, ps.rateMs, ps.p50Ms, ps.p95Ms, ps.lateFrames, hostYields ? std::format(", step {:.0f} %", ps.stepShare * 100.0) : "");
					Green(pLine.c_str());
				}
				else if (ps.poisoned)
				{
					Red("Host pacing: poisoned (restart game)");
				}
				else if (hs.attached)
				{
					const std::string pLine = std::format("Host pacing: {}", ps.state);
					Yellow(pLine.c_str());
				}
			}
			if (GetModuleHandleW(L"RTSSHooks64.dll"))
				api->TextDisabled("RivaTuner (RTSS) is in this game. It can hold generated frames back: close it if they come unevenly");

			if (uiVis.showVulkanPacing)
			{
				bool autoVrr = Plugin::options.autoVrrPacing;
				{
					ScopedDisable dis(isD3D12);
					if (api->Checkbox("Auto VRR pacing (Hz - 3)", &autoVrr))
					{
						Plugin::options.autoVrrPacing = autoVrr;
						api->SetBool(self, "AutoVrrPacing", autoVrr);
						NotifySettingChanged(NoticeKind::LiveSaved, "Auto VRR pacing");
					}
				}
				HelpMarker("Keeps Vulkan frame pacing just under your monitor refresh rate (Hz - 3)\n"
						   "so FreeSync / G-Sync stays smooth without V-Sync input lag.\n"
						   "Avoid combining with RTSS / NVCP / AMD Chill FPS caps to prevent double-limiting stutter.");

				bool vkSourcePacing = Plugin::options.vkSourcePacing;
				{
					ScopedDisable dis(isD3D12);
					if (api->Checkbox("Vulkan MFG 3x+ source pacing", &vkSourcePacing))
					{
						Plugin::options.vkSourcePacing = vkSourcePacing;
						api->SetBool(self, "VulkanSourcePacing", vkSourcePacing);
						NotifySettingChanged(NoticeKind::LiveSaved, "Vulkan MFG 3x+ source pacing");
					}
				}
				HelpMarker("Opt-in (OFF by default, Vulkan only): gently pads the short half of persistent\n"
						   "short/long source-frame alternation at 3x-6x MFG (<= 4% FPS budget, <= 2.5 ms).\n"
						   "Stays idle on steady frames, 2x FG, V-Sync FIFO, hitches, and D3D12.");
			}

			if (uiVis.showVulkanAmdAntiLag)
			{
				bool vkAmdAntiLag = Plugin::options.vkAmdAntiLag;
				{
					ScopedDisable dis(isD3D12);
					if (api->Checkbox("AMD Anti-Lag 2 (Vulkan, experimental)", &vkAmdAntiLag))
					{
						Plugin::options.vkAmdAntiLag = vkAmdAntiLag;
						api->SetBool(self, "VkAmdAntiLag", vkAmdAntiLag);
						NotifySettingChanged(NoticeKind::RestartGame, "AMD Anti-Lag 2 (Vulkan)");
					}
				}
				HelpMarker("Opt-in (OFF by default; requires game restart): enables VK_AMD_anti_lag\n"
						   "on AMD GPUs in Vulkan games to reduce input latency during Frame Generation.\n"
						   "On Linux with Mesa's RADV it rests while frames are generated: RADV takes each of\n"
						   "them for a frame of the game's, and would wait for the wrong time.\n"
						   "WARNING: Keep OFF if the game or OptiScaler already enables Anti-Lag 2 or\n"
						   "Reflex, as running two low-latency pacers together can cause stutter or hangs.");
				if (vkAmdAntiLag && !isD3D12 && VulkanRuntime::AntiLagRests())
					api->TextDisabled("Anti-Lag 2 rests while frames are generated (RADV)");
			}

			if (uiVis.showVulkanPacing)
			{
				bool spinSleep = Plugin::options.pacingSpinlockSleep;
				{
					ScopedDisable dis(isD3D12);
					if (api->Checkbox("Pacing spinlock sleep (lower CPU)", &spinSleep))
					{
						Plugin::options.pacingSpinlockSleep = spinSleep;
						api->SetBool(self, "PacingSpinlockSleep", spinSleep);
						NotifySettingChanged(NoticeKind::LiveSaved, "Pacing spinlock sleep");
					}
				}
				HelpMarker("Lets your processor rest briefly between frames on Vulkan games to reduce\n"
						   "CPU usage and heat. Turn OFF if frame timing feels less steady.");
			}

			bool vramGuard = Plugin::options.vramGuard;
			if (api->Checkbox("Adaptive VRAM guard", &vramGuard))
			{
				Plugin::options.vramGuard = vramGuard;
				api->SetBool(self, "VramGuard", vramGuard);
				NotifySettingChanged(NoticeKind::LiveSaved, "Adaptive VRAM guard");
			}
			HelpMarker("Watches your graphics card memory. When memory is almost full,\n"
					   "it temporarily lowers 3x-6x down to 2x to prevent heavy stuttering.\n"
					   "Clicking on another screen doesn't count: Windows promises the game less then.");

			// AMD RDNA 4+ Flip Meter (6x) multi-GPU registry section (shown only on AMD D3D12 when an RDNA 4+ GPU is detected)
			if (uiVis.showAmdFlipMeter)
			{
				static bool flipMeterRecheck = false;
				AmdFlipMeterReg::ScanResult snap;
				bool scanned = false;
				{
					std::scoped_lock lock(amdFlipMeterMutex);
					snap = amdFlipMeterState;
					scanned = amdFlipMeterScanned;
				}
				if (!scanned)
				{
					RefreshAmdFlipMeterState(false);
					std::scoped_lock lock(amdFlipMeterMutex);
					snap = amdFlipMeterState;
				}
				if (!snap.rdna4Adapters.empty())
				{
					api->Section("AMD RDNA 4 Flip Meter");
					// OptiScaler lets a plugin write its own section only, so this is said and not set
					static bool routeRead = false;
					static std::array<AmdFlipMeterReg::RouteStep, 4> route{};
					if (!std::exchange(routeRead, true) || flipMeterRecheck)
					{
						flipMeterRecheck = false;
						try
						{
							const auto ini = EarlyLoader::ParseOptiScalerIni(EarlyLoader::ResolveOptiScalerIniFromMainDll(ThisModulePath()));
							const std::string own = Log::PathToUtf8(ThisModulePath().parent_path().parent_path().filename());
							route = AmdFlipMeterReg::RouteSteps(ini.fgInput, ini.fgOutput, ini.fgNvngxReplacement, ini.lowLatencyOutput, own);
						}
						catch (...)
						{
							route = AmdFlipMeterReg::RouteSteps({}, {}, {}, {}, {});
						}
						Log::Info("flip_meter_route \"input\":{},\"output\":{},\"replacement\":{},\"latency\":{}", route[0].set, route[1].set, route[2].set, route[3].set);
					}
					if (std::all_of(route.begin(), route.end(), [](const auto& step) { return step.set; }))
						Green("AMD's driver is to time the frames. OptiScaler's Flip Meter Settings say whether it does");
					else
					{
						api->Text("AMD's driver can time the frames. Choose in OptiScaler, save and restart the game:");
						for (const auto& step : route)
							(step.set ? Green : Yellow)(std::format("  {} {}", step.set ? "[x]" : "[ ]", step.choose).c_str());
					}
					HelpMarker("The driver of an RX 9000 can hold each frame until its time. In d4r's author's measurements at 2x on an\n"
							   "RX 9070 XT the frames were 2 % off even in place of 13 to 15 %, and 8 ms sooner on the screen, at the same\n"
							   "frame rate. For games with their own DLSS Frame Generation, in full screen or borderless, with V-Sync off and\n"
							   "no overlay over the game: otherwise the driver shows the game's own frames only. Take FSR Anti-Lag 2.0, with\n"
							   "LatencyFleX the delay was twice as long. 3x and more need the setting below. (this mod hasn't been measured with it)");
					for (const auto& a : snap.rdna4Adapters)
					{
						const bool ok = a.valuePresent && a.currentValue >= AmdFlipMeterReg::kTargetMaxGenFrames;
						const auto line = std::format("{} [{}] \xC2\xB7 {}",
							a.driverDesc, a.subkeyUtf8,
							ok ? std::format("6x unlocked ({})", a.currentValue)
							   : (a.valuePresent ? std::format("value={} (below 5)", a.currentValue) : std::string("2x default")));
						if (ok)
							Green(line.c_str());
						else
							Yellow(line.c_str());
					}
					if (snap.rebootRecommended)
						Yellow("Restart your PC (Windows) so the AMD driver activates this change.");

					if (!snap.allConfigured)
					{
						{
							ScopedDisable dis(isVulkan);
							if (api->Button("Apply 6x FlipMeter (Admin)"))
							{
								if (AmdFlipMeterReg::LaunchElevatedApply(snap, false))
								{
									Sleep(250);
									RefreshAmdFlipMeterState(false);
									std::scoped_lock lock(amdFlipMeterMutex);
									amdFlipMeterState.appliedThisSession = true;
									amdFlipMeterState.rebootRecommended = true;
									NotifySettingChanged(NoticeKind::RestartPc, "AMD RDNA 4 Flip Meter");
								}
							}
						}
						HelpMarker("2x needs none of this. Unlocks 3x-6x for the Flip Meter of the AMD driver for your RX 9000 card.\n"
								   "Automatically selects your AMD RDNA 4 card and ignores integrated graphics.\n"
								   "Requires Admin permission and restarting Windows afterwards.");
					}
					else
					{
						{
							ScopedDisable dis(isVulkan);
							if (api->Button("Revert to 2x default (Admin)"))
							{
								if (AmdFlipMeterReg::LaunchElevatedApply(snap, true))
								{
									Sleep(250);
									RefreshAmdFlipMeterState(false);
									std::scoped_lock lock(amdFlipMeterMutex);
									amdFlipMeterState.rebootRecommended = true;
									NotifySettingChanged(NoticeKind::RestartPc, "AMD RDNA 4 Flip Meter");
								}
							}
						}
						HelpMarker("Restores the AMD driver's original 2x frame pacing limit on your RX 9000 card.\n"
								   "Requires Admin permission and restarting Windows afterwards.");
					}
					api->SameLine();
					if (api->Button("Recheck##AmdFlipMeter"))
					{
						RefreshAmdFlipMeterState(false);
						flipMeterRecheck = true;
					}
					HelpMarker("Checks Windows' settings and what is saved in OptiScaler.ini again.");
				}
			}
		}

		if (constexpr uint32_t kNvidia = 0x10DEu, kUnknown = 0u; (Plugin::gpuVendorId.load(std::memory_order_relaxed) == kNvidia ||
			Plugin::gpuVendorId.load(std::memory_order_relaxed) == kUnknown) && Group("nvdlss", "NVIDIA DLSS: dll and presets", false))
		{
			bool on = Plugin::options.nvDlss.load(std::memory_order_relaxed);
			if (api->Checkbox("Change the game's DLSS (experimental)", &on))
			{
				Plugin::options.nvDlss.store(on, std::memory_order_relaxed);
				api->SetBool(self, "NvDlss", on);
				ApplyNvDlss();
				NotifySettingChanged(NoticeKind::RestartGame, "NVIDIA DLSS");
			}
			HelpMarker("For NVIDIA cards, in games that have DLSS Super Resolution or Ray Reconstruction. If it was off when the game started, restart the game\n"
					   "once. Games with an online anti-cheat may not allow a changed dll.");
			ScopedDisable off(!on);
			bool own = Plugin::options.nvDlssDlls.load(std::memory_order_relaxed);
			if (api->Checkbox("Use the newer dll from the mod's folder", &own))
			{
				Plugin::options.nvDlssDlls.store(own, std::memory_order_relaxed);
				api->SetBool(self, "NvDlssDlls", own);
				ApplyNvDlss();
				NotifySettingChanged(NoticeKind::RestartGame, "NVIDIA DLSS dll");
			}
			HelpMarker("Put nvngx_dlss.dll (Super Resolution) or nvngx_dlssd.dll (Ray Reconstruction) beside dlssg_to_xefg_intel_is_better.dll. Each is used when it\n"
					   "is newer than the game's and signed by NVIDIA. This mod brings none. It counts from the next start of the game.");
			const auto preset = [&](const char* label, const char* const* names, const int32_t* values, int32_t count, std::atomic_int32_t& option) {
				const int32_t now = option.load(std::memory_order_relaxed);
				int32_t at = 0;
				for (int32_t i = 0; i < count; ++i)
					if (values[i] == now)
						at = i;
				if (!api->Combo(label, &at, names, count, nullptr))
					return false;
				option.store(values[std::clamp(at, 0, count - 1)], std::memory_order_relaxed);
				ApplyNvDlss();
				NotifySettingChanged(NoticeKind::LiveSaved, label);
				return true;
			};
			static const char* const SrNames[] = { "The game's", "J", "K", "L", "M" };
			static const char* const RrNames[] = { "The game's", "D", "E", "F" };
			static constexpr int32_t SrValues[] = { 0, 10, 11, 12, 13 }, RrValues[] = { 0, 4, 5, 6 };
			if (preset("Super Resolution preset", SrNames, SrValues, 5, Plugin::options.nvDlssPreset))
				api->SetInt(self, "NvDlssPreset", Plugin::options.nvDlssPreset.load(std::memory_order_relaxed));
			if (preset("Ray Reconstruction preset", RrNames, RrValues, 4, Plugin::options.nvDlssdPreset))
				api->SetInt(self, "NvDlssdPreset", Plugin::options.nvDlssdPreset.load(std::memory_order_relaxed));
			HelpMarker("The networks of NVIDIA's dll. Which ones it has depends on its version: one that is missing leaves the game's. A change counts at once in\n"
					   "most games.\n\n"
					   "Ray reconstruction: if a car or a figure that the camera follows leaves a ghost behind it, try D or F. Tequila measured that on an RTX 4080 with a\n"
					   "made-up road: E kept 55 % of the vehicle where it had been, F 2.5 % and D 0.3 %.");
			if (on)
			{
				const NvDlss::State state = NvDlss::Read();
				if (!state.problem.empty())
					Yellow(state.problem.c_str());
				else if (!state.runtime)
					api->TextDisabled("NVIDIA's DLSS runtime isn't there yet: the game starts it with DLSS");
				for (int kind = 0; kind < 2; ++kind)
				{
					api->TextDisabled(NvDlssLine(kind, state).c_str());
					if (own && !state.dll[kind].why.empty())
						api->TextDisabled(std::format("  The one in the mod's folder ({}) isn't used: {}", state.dll[kind].own.empty() ? "?" : state.dll[kind].own, state.dll[kind].why).c_str());
				}
			}
		}

		if (Group("diag", "Diagnostics", false))
		{
			{
				ScopedDisable dis(report::Busy());
				if (api->Button("Make a report to send##Report"))
					report::Start(StatusAsText());
			}
			HelpMarker("For a bug report: one zip with the logs of this start and of the one before, OptiScaler's log and ini, the newest crash\n"
					   "dumps, your graphics card and driver, and the version and checksum of the mod's files and of what is loaded in the game.\n"
					   "Your name and the computer's are taken out. A dump has pieces of the game's memory: your name is written over in it,\n"
					   "but something else of yours can still be in there, as the name of an account.");
			if (const std::string file = report::File(); !file.empty())
			{
				api->SameLine();
				if (api->Button("Copy where it is##Report"))
					CopyToClipboard(file);
			}
			if (const std::string says = report::Status(); !says.empty())
				api->TextDisabled(says.c_str());

			bool debugLines = Plugin::options.debugLines;
			if (api->Checkbox("Debug lines", &debugLines))
			{
				Plugin::options.debugLines = debugLines;
				NotifySettingChanged(NoticeKind::LiveTemp, "Debug lines");
			}
			HelpMarker("Test mode: draws Intel's built-in indicator lines on generated frames\n"
					   "so you can visually confirm frame generation is running.\n"
					   "Only XeFG's own last pass draws them, so while this is on that one makes the frames, without Cleaner UI, Sharper motion and\n"
					   "Warp colors in composition.");

			bool loggingOn = Plugin::options.logging;
			if (api->Checkbox("Enable logging", &loggingOn))
			{
				Plugin::options.logging = loggingOn;
				Log::SetEnabled(loggingOn);
				api->SetBool(self, "Logging", loggingOn);
				NotifySettingChanged(NoticeKind::LiveSaved, "Enable logging");
			}
			HelpMarker("Writes startup diagnostics, HUD tier switches, and crash/TDR records to\n"
					   "dlssg_to_xefg_intel_is_better.log. Turn OFF for zero disk I/O.");

			bool crashDump = Plugin::options.crashMiniDump;
			if (api->Checkbox("Crash minidump (.dmp)", &crashDump))
			{
				Plugin::options.crashMiniDump = crashDump;
				Log::SetCrashMiniDumpEnabled(crashDump);
				api->SetBool(self, "CrashMiniDump", crashDump);
				NotifySettingChanged(NoticeKind::LiveSaved, "Crash minidump");
			}
			HelpMarker("Off by default. Writes a compact .dmp next to the mod on unhandled crash,\n"
					   "DX12 TDR/DRED, or in-flight hang (or set XEFG_CRASH_MINIDUMP=1).\n"
					   "For fastfails/external hangs that skip app filters, use Windows WER LocalDumps.");

			bool freezeStacks = Plugin::options.freezeStacks;
			if (api->Checkbox("Log every thread when the game freezes", &freezeStacks))
			{
				Plugin::options.freezeStacks = freezeStacks;
				api->SetBool(self, "FreezeStacks", freezeStacks);
				NotifySettingChanged(NoticeKind::LiveSaved, "Log every thread when the game freezes");
			}
			HelpMarker("Off by default. For a game that stops, for good or for a moment of a fifth of a second and more: the log then says where each of\n"
					   "its threads was, in the game, a driver, OptiScaler or this mod. Each thread is held for a moment for that. Leave it off in games\n"
					   "with anti-cheat.");

			{
				const auto mSt = xefg_measure::GetUiStatus();
				if (mSt.running)
				{
					if (api->Button("Stop##FeatureMeasure"))
						xefg_measure::StopFromMenu();
					api->SameLine();
					if (mSt.inDelay)
					{
						char buf[96]{};
						std::snprintf(buf, sizeof(buf), "Starting in %.0fs... (close menu, stand still)", mSt.delayRemainingSec);
						api->Text(buf);
					}
					else
					{
						char buf[128]{};
						std::snprintf(buf, sizeof(buf), "Measuring %s (%.0f%%)",
							mSt.activeFeature.empty() ? "..." : mSt.activeFeature.c_str(),
							mSt.progress01 * 100.0);
						api->Text(buf);
					}
				}
				else
				{
					ScopedDisable dis(mSt.routeAbBlocking);
					if (api->Button("Measure features (about 1 minute)##FeatureMeasure"))
						xefg_measure::StartFromMenu();
				}
				HelpMarker(mSt.routeAbBlocking
					? "Disabled while route A/B (dlssg_to_xefg_ab.txt) is active."
					: "Measures each active feature in-game (off-on-on-off, 16 pairs).\n"
					  "Starts after a 5-second countdown so you can close the menu.\n"
					  "Stand still and turn OFF V-Sync and any FPS cap.\n"
					  "Results are written to dlssg_to_xefg_measure_result.txt.");

				for (const auto& r : mSt.results)
				{
					char line[256]{};
					if (r.status == "ok")
					{
						const std::string clocks = r.Clocks() == xefg_card::Clocks::Unknown ? std::string() :
							" [" + xefg_card::Number(r.cardOff.clock.Now(), "%.0f") + " and " + xefg_card::Number(r.cardOn.clock.Now(), "%.0f") + " MHz]";
						std::snprintf(line, sizeof(line), "%s: %+.3f +/- %.3f ms (%s%s)%s%s",
							r.name.c_str(), r.deltaMs, r.stderrMs,
							xefg_ab::FeatureVerdict(r),
							xefg_ab::FeaturePaceText(r),
							clocks.c_str(),
							r.possibleFpsCap ? " [possible FPS cap]" : "");
						if (xefg_card::Spills((std::max)(r.cardOff.inRamMB, r.cardOn.inRamMB)))
						{
							api->Text(line);
							std::snprintf(line, sizeof(line), "   the graphics card's memory is full: %.0f MB of the game went into RAM, which stutters",
								(std::max)(r.cardOff.inRamMB, r.cardOn.inRamMB));
						}
					}
					else
					{
						std::snprintf(line, sizeof(line), "%s: %s (%s)",
							r.name.c_str(), r.status.c_str(),
							r.reason.empty() ? "-" : r.reason.c_str());
					}
					api->Text(line);
				}

				if (!mSt.shareLine.empty())
				{
					static std::string copied;
					if (api->Button("Copy the results##FeatureMeasure") && CopyToClipboard(mSt.shareLine))
						copied = mSt.shareLine;
					if (copied == mSt.shareLine)
					{
						api->SameLine();
						api->Text("Copied");
					}
					HelpMarker("One line with the graphics card, the driver and the results, to paste in a message.");
				}
			}

			if (uiVis.showD3D12Diagnostics)
			{
				bool forceDred = Plugin::options.forceDred;
				{
					ScopedDisable dis(isVulkan);
					if (api->Checkbox("Force DRED crash diagnostics (DX12)", &forceDred))
					{
						Plugin::options.forceDred = forceDred;
						api->SetBool(self, "ForceDRED", forceDred);
						NotifySettingChanged(NoticeKind::RestartGame, "Force DRED crash diagnostics");
					}
				}
				HelpMarker("DirectX 12 only (opt-in; 0% overhead when OFF): enables D3D12 DRED\n"
						   "AutoBreadcrumbs + GPU Page Fault tracking so TDR crashes log the exact\n"
						   "unfinished command list and faulting resource. Adds slight GPU overhead\n"
						   "while ON; click 'Save Settings' and restart the game to apply.");
			}

			bool gpuProf = Plugin::options.gpuProfiler;
			if (api->Checkbox("Per-stage GPU profiler", &gpuProf))
			{
				Plugin::options.gpuProfiler = gpuProf;
				NotifySettingChanged(NoticeKind::LiveTemp, "Per-stage GPU profiler");
			}
			HelpMarker("Measures real GPU time per stage (Total / Interp / HUD) in Status above.\n"
					   "Set XEFG_GPU_PROFILER=1 to log 60-frame averages (D3D12, native Vulkan, and vkd3d interop).\n"
					   "Zero overhead when OFF (allocates no query heap or readback buffer).");

			if (uiVis.showAmdWmmaTuning)
			{
				bool wmmaBench = Plugin::options.wmmaGpuBench;
				{
					ScopedDisable dis(!isVulkan && !isD3D12);
					if (api->Checkbox("WMMA GPU bench (log)", &wmmaBench))
					{
						Plugin::options.wmmaGpuBench = wmmaBench;
						api->SetBool(self, "WmmaGpuBench", wmmaBench);
						NotifySettingChanged(isVulkan ? NoticeKind::LiveSaved : NoticeKind::RestartGame, "WMMA GPU bench (log)");
					}
				}
				HelpMarker("For testing & A/B benchmarks (OFF by default; 0% overhead when OFF).\n"
						   "Logs periodic GPU batch timing (exec_p50 / stall) to the log file.\n"
						   "On the native D3D12 route it times each XeFG::Execute on the game's queue\n"
						   "(same wmma_gpu_bench line, with \"route\" and \"queue\" fields).\n"
						   "Applies live on Vulkan and native D3D12; on DX12->Vulkan WMMA click 'Save Settings' and restart.");
				if (gpuBenchRestartNeeded)
				{
					api->SameLine();
					Yellow("(Save Settings & restart game)");
				}
			}

			if (uiVis.showAmdWmmaD3D12)
			{
				bool layerBench = Plugin::options.coopLayerBench;
				{
					ScopedDisable dis(isVulkan || !vkWmmaBridge);
					if (api->Checkbox("Per-layer AI timing (Benchmark)", &layerBench))
					{
						Plugin::options.coopLayerBench = layerBench;
						api->SetBool(self, "CoopLayerBench", layerBench);
						NotifySettingChanged(NoticeKind::RestartGame, "Per-layer AI timing (Benchmark)");
					}
				}
				HelpMarker("For testing & bug reports only (OFF by default; 0% performance cost when OFF).\n"
						   "Logs how fast each step of the AMD AI model runs so developers can tune your GPU.\n"
						   "Leave OFF for normal gaming. Click 'Save Settings' and restart the game to apply.");
				if (layerBenchRestartNeeded)
				{
					api->SameLine();
					Yellow("(Save Settings & restart game)");
				}
			}

			bool splitCmp = Plugin::options.hudSplitCompare;
			if (api->Checkbox("Split-screen compare", &splitCmp))
			{
				Plugin::options.hudSplitCompare = splitCmp;
				NotifySettingChanged(NoticeKind::LiveTemp, "Split-screen compare");
			}
			HelpMarker("Debug split view: left = original real frame, right = generated/HUD-protected output.\n"
					   "Zero overhead when OFF.");
			if (splitCmp)
			{
				float splitPos = Plugin::options.hudSplitPos.load();
				if (api->SliderFloat("Split position", &splitPos, 0.05f, 0.95f, "%.2f"))
				{
					Plugin::options.hudSplitPos = splitPos;
					NotifySettingChanged(NoticeKind::LiveTemp, "Split position");
				}
				HelpMarker("Moves the vertical split divider between the original frame (left)\n"
						   "and the generated/HUD-protected output (right). Applies immediately.");
			}

			{
				ScopedDisable dis((!isD3D12 && !isVulkan) || recording::Busy());
				if (api->Button("Record 8 frames##Recording"))
					recording::Start();
			}
			HelpMarker("For bug reports: keeps eight of the game's frames in a row with everything the game gives\n"
					   "frame generation (pictures, interface, depth, motion vectors, camera), without loss.\n"
					   "They can be replayed outside of the game to compare two versions on the same frames.\n"
					   "The game stutters for a moment, and at 4K the folder is a few hundred MB.");
			if (recording::RayReconstructionRuns())
			{
				{
					ScopedDisable dis(recording::Busy());
					if (api->Button("Record 8 frames of ray reconstruction##RecordingRr"))
						recording::Start(recording::What::RayReconstruction);
				}
				HelpMarker("The same with what the game gives ray reconstruction: the noisy picture, depth, motion vectors, normals,\n"
						   "how rough and of what color everything is. For bug reports about ray reconstruction.");
			}
			if (const std::string says = recording::Status(); !says.empty())
				api->TextDisabled(says.c_str());

			{
				bool showsInterface = InterfaceShown::gOn.load(std::memory_order_relaxed);
				ScopedDisable dis(!isVulkan && (!isD3D12 || vkWmmaBridge));
				if (api->Checkbox("Color what Cleaner UI takes for interface", &showsInterface))
				{
					InterfaceShown::gOn.store(showsInterface, std::memory_order_relaxed);
					NotifySettingChanged(NoticeKind::LiveTemp, "Color what Cleaner UI takes for interface");
				}
				HelpMarker("For a screenshot in a bug report, only until the game ends. On the generated frames:\n"
						   "green is interface that stays, yellow is interface that changes or moves, and violet is what\n"
						   "the game draws over the scene in both of its pictures, as the lines of a scope.\n"
						   "Only while Status says HUD T4: Cleaner UI, and in DirectX 12 without the Vulkan WMMA bridge.");
				if (showsInterface)
					api->TextDisabled("Color what Cleaner UI takes for interface: on, until the game ends");
			}
		}

		if (uiVis.showAmdWmmaTuning && Group("dev_ab", "Developer A/B", false))
		{
			static const char* const FlowLdsModeNames[] = {
				"Auto / Double (Default)",
				"Single Window (~12.1 KB)",
				"Single Weight (~10.4 KB)",
				"Single Both (~7.5 KB)"
			};
			int32_t flowLdsMode = static_cast<int32_t>(VulkanPolicy::GetFlowLdsMode());
			{
				ScopedDisable dis(!isVulkan && !vkWmmaBridge);
				if (api->Combo("Flow LDS buffering (A/B test)", &flowLdsMode, FlowLdsModeNames, 4, nullptr))
				{
					flowLdsMode = std::clamp(flowLdsMode, 0, 3);
					Plugin::options.coopFlowLdsMode.store(flowLdsMode, std::memory_order_relaxed);
					VulkanPolicy::SetFlowLdsMode(static_cast<VulkanPolicy::FlowLdsMode>(flowLdsMode));
					NotifySettingChanged(NoticeKind::LiveTemp, "Flow LDS buffering (A/B test)");
				}
			}
			HelpMarker("Session-only A/B toggle for AMD WMMA Flow layers.\n"
					   "Auto uses Double for IN=14 and Single Both for IN=4 on RDNA 3 dGPU, and Double elsewhere.\n"
					   "Switches live without restarting the game. Not saved across restarts.");

			bool upSkipCache = VulkanPolicy::GetUpSkipCacheEnabled();
			{
				ScopedDisable dis(!isVulkan && !vkWmmaBridge);
				if (api->Checkbox("UpSkip 10x10 LDS cache (A/B test)", &upSkipCache))
				{
					Plugin::options.coopUpSkipCache.store(upSkipCache, std::memory_order_relaxed);
					VulkanPolicy::SetUpSkipCacheEnabled(upSkipCache);
					NotifySettingChanged(NoticeKind::LiveTemp, "UpSkip 10x10 LDS cache (A/B test)");
				}
			}
			HelpMarker("Session-only A/B toggle (default OFF): caches 10x10 half-res inputs in 1.6 KB LDS\n"
					   "for UpSkip decoders 3ed03daf (IN=1) and cb391582 (IN=2) to cut redundant VMEM fetches.\n"
					   "Switches live without restarting. Not saved across restarts.");
		}

		api->Spacing();
		api->Separator();
		if (api->Button("Save Settings"))
		{
			if (api->SaveSettings(self))
			{
				unsavedSettings = false;
				lastNoticeKind = NoticeKind::None;
				xefg_perf::gPresetNews.clear();
			}
		}
		api->SameLine();
		if (const char* const pressed = xefg_perf::gPresetUndo) // Undo itself leaves none
		{
			api->SameLine();
			if (api->Button("Undo##Presets"))
				PressPreset(xefg_perf::kUndoPreset);
			api->ItemTooltip(std::format("Puts back what the settings were before \"{}\".", pressed).c_str());
		}
		if (unsavedSettings)
		{
			api->SameLine();
			Yellow("(Unsaved)");
		}
		for (int i = 0; i < xefg_perf::kPresets; ++i)
		{
			if (api->Button(xefg_perf::kPresetTexts[i].name))
				PressPreset(i);
			api->SameLine();
			api->Text(xefg_perf::kPresetTexts[i].says);
		}
		if (!xefg_perf::gPresetNews.empty())
			Green(xefg_perf::gPresetNews.c_str());
	}

	void DrawTab(void*)
	{
		Plugin::NoteTabDrawn();
		DrawStatus();
		DrawVulkan();
		DrawSettings();
	}

	// A copy of this dll renamed to .asi, in OptiScaler's plugins folder. See InitializeASI
	bool IsEarlyCopy()
	{
		return _wcsicmp(ThisModulePath().extension().c_str(), L".asi") == 0;
	}

	// Lazily pre-read and validate xefg_mfg_programs\vulkan on a background thread only when
	// vulkan-1.dll is already loaded in the process. Pure DX12 games skip the disk I/O and SHA-256
	// verification completely at start-up; Vulkan games that load vulkan-1.dll dynamically trigger
	// VulkanPrograms::PreloadAsync() from VulkanHost::InstallFromLoad(), and the D3D12-Vulkan WMMA
	// bridge loads on demand via VulkanPrograms::Installed().
	void PreloadVulkanModelsIfLoaded() noexcept
	{
		if (GetModuleHandleW(L"vulkan-1.dll") != nullptr)
			VulkanPrograms::PreloadAsync();
	}

	// Legacy fallback when a user manually copies the main DLL as .asi into plugins\.
	// Uses EarlyLoaderCore so OptiScaler.ini FGNvngxReplacement and PE export verification apply here too.
	std::filesystem::path FindMainDll()
	{
		try
		{
			const auto self = ThisModulePath();
			const auto optiRoot = self.parent_path().parent_path();
			const auto ini = EarlyLoader::ParseOptiScalerIni(EarlyLoader::ResolveOptiScalerIniPath(optiRoot));
			const auto selected = EarlyLoader::SelectMainDll(optiRoot, ini, Log::PathToUtf8(self.stem()));
			return selected.path;
		}
		catch (...)
		{
		}

		return {};
	}

	std::once_flag asiStartOnce;

	void StartFromAsiImpl()
	{
		// Crash reporters and web helpers beside the game's exe: no hooks, no runtime (see EarlyLoaderCore.h)
		if (EarlyLoader::IsCurrentProcessHelper())
			return;

		const auto self = ThisModulePath();
		Log::Info("InitializeASI, {}", Log::PathToUtf8(self));

		// The dll itself, started by OptiScaler as a plugin or by its early loader
		if (!IsEarlyCopy())
		{
			XeFgHost::StartAutoAttach("InitializeASI");
			VulkanRuntime::Start("InitializeASI");
			PreloadVulkanModelsIfLoaded();
			return;
		}

		// The copy has no settings, no models and no menu of its own, those are the main dll's. It only gets that one
		// loaded now, so that its Vulkan hooks are in before the game creates its instance and device
		const auto main = FindMainDll();

		if (main.empty())
		{
			Log::Warn("This copy of the dll is a plugin, but there is no matching main dll in custom\\<name>\\dlssg next to the plugins "
				"folder to start");
			return;
		}

		HMODULE module = LoadLibraryW(main.c_str());

		if (!module)
		{
			const DWORD error = GetLastError();
			Log::Error("Can't load {} ({}): {}", Log::PathToUtf8(main), error, WhyNotLoaded::Text(error));
			return;
		}

		using BootstrapFn = void (*)(const char*);
		if (const auto bootstrap = reinterpret_cast<BootstrapFn>(GetProcAddress(module, EarlyLoader::kBootstrapExportName)))
		{
			Log::Info("Starting {} via {}", Log::PathToUtf8(main), EarlyLoader::kBootstrapExportName);
			bootstrap("InitializeASI (early copy)");
			return;
		}

		const auto start = reinterpret_cast<void (*)()>(GetProcAddress(module, "InitializeASI"));

		if (!start)
		{
			Log::Error("{} has no InitializeASI, it isn't a build this copy can start", Log::PathToUtf8(main));
			return;
		}

		Log::Info("Starting {}", Log::PathToUtf8(main));
		start();
	}

	void StartFromAsi()
	{
		std::call_once(asiStartOnce, StartFromAsiImpl);
	}
} // namespace

Plugin::Path Plugin::PreferredPathForGpu(uint32_t vendorId, bool xmxReady, bool cudaReady, bool wmmaReady, bool portReady, bool isRdna2, bool dp4aPerfReady) noexcept
{
	return PreferredPathForGpuInline(vendorId, xmxReady, cudaReady, wmmaReady, portReady, isRdna2, dp4aPerfReady);
}

Plugin::Path Plugin::ResolveEffectivePath(Path requested, uint32_t vendorId, bool xmxReady, bool cudaReady, bool wmmaReady, bool portReady, bool dp4aPerfReady, bool isRdna2) noexcept
{
	return ResolveEffectivePathInline(requested, vendorId, xmxReady, cudaReady, wmmaReady, portReady, dp4aPerfReady, isRdna2);
}

const char* Plugin::PathName(Path path)
{
	switch (path)
	{
	case Path::XmxPort:
		return "XMX Port";
	case Path::Cuda:
		return "CUDA";
	case Path::Fallback:
		return "Fallback (DP4a)";
	case Path::XmxNative:
		return "XMX (native)";
	case Path::Wmma:
		return "WMMA";
	case Path::Dp4aPerformance:
		return "DP4A Performance";
	default:
		return "Unknown";
	}
}

void Plugin::CheckNgxOtaOverrideOnce() noexcept
{
	static std::atomic<bool> sChecked{ false };
	if (sChecked.exchange(true, std::memory_order_relaxed))
		return;
	try
	{
		const auto info = PluginDiagnostics::DetectNgxOtaOverride([](const wchar_t* moduleName) -> std::wstring {
			HMODULE h = GetModuleHandleW(moduleName);
			if (!h)
				return {};
			wchar_t buf[MAX_PATH * 2]{};
			const DWORD len = GetModuleFileNameW(h, buf, static_cast<DWORD>(std::size(buf)));
			if (len == 0 || len >= std::size(buf))
				return {};
			return std::wstring(buf, len);
		});
		if (info.detected)
			Log::Warn("{}", PluginDiagnostics::FormatNgxOtaOverrideLogWarning(info));
	}
	catch (...)
	{
	}
}

void Plugin::NoteTabDrawn() noexcept
{
	hudTabDrawnAtMs.store(GetTickCount64(), std::memory_order_relaxed);
}

bool Plugin::HudTimingWanted() noexcept
{
	return xefg_splat_policy::HudTimingWanted(GetTickCount64(), hudTabDrawnAtMs.load(std::memory_order_relaxed));
}

void Plugin::Report(const Status& reported)
{
	std::scoped_lock lock(mutex);
	status = reported;
	reportedAt = GetTickCount64();
}

static std::string DetectBrokenHudlessExeName() noexcept
{
	try
	{
		wchar_t path[MAX_PATH]{};
		const DWORD len = GetModuleFileNameW(nullptr, path, MAX_PATH);
		if (len == 0 || len >= MAX_PATH)
			return {};

		std::filesystem::path exePath(path);
		std::wstring name = exePath.filename().wstring();
		for (wchar_t& ch : name)
		{
			if (ch >= L'A' && ch <= L'Z')
				ch = static_cast<wchar_t>(ch - L'A' + L'a');
		}

		static constexpr std::wstring_view kBrokenHudlessExes[] = {
			L"spider-man2.exe",
			L"tlou-i.exe",
			L"tlou-i-l.exe",
		};

		for (const auto known : kBrokenHudlessExes)
		{
			if (name == known)
				return Log::PathToUtf8(exePath.filename());
		}
	}
	catch (...)
	{
	}

	return {};
}

bool Plugin::IsKnownBrokenHudlessGame() noexcept
{
	static const bool known = !DetectBrokenHudlessExeName().empty();
	return known;
}

bool Plugin::HudlessFromNvngx(const void* clipToPrevious, const void* previousToClip) noexcept
{
	// OptiScaler doesn't change its input while the game runs
	static const std::string input = []() -> std::string
	{
		try
		{
			auto ini = EarlyLoader::ParseOptiScalerIni(EarlyLoader::ResolveOptiScalerIniFromMainDll(ThisModulePath()));
			if (ini.found)
				Log::Info("OptiScaler's frame generation input is {}", ini.fgInput.empty() ? "auto" : ini.fgInput);
			return ini.fgInput;
		}
		catch (...)
		{
			return {};
		}
	}();
	return EarlyLoader::HudlessFromNvngx(input, clipToPrevious && clipToPrevious == previousToClip);
}

void Plugin::ApplyBrokenHudlessQuirkOnce() noexcept
{
	static std::once_flag once;
	std::call_once(once, []
	{
		const std::string exeName = DetectBrokenHudlessExeName();
		if (!exeName.empty())
		{
			Plugin::options.hudlessUi.store(false, std::memory_order_relaxed);
			Log::Info("Known broken HUD-less buffer in {}: disabling HUDless UI by default to prevent XeFG UI-mask overwrite (toggle HUDless UI in menu to override)",
				exeName);
		}
	});
}

// OptiScaler's ASI plugin entry point: with LoadAsiPlugins=true it loads every .asi in its plugins folder at start-up and
// calls this right away, long before a game creates its Vulkan instance and device. The dll OptiScaler uses is loaded
// later, when the game asks for DLSS Frame Generation, which for a Vulkan game is after the device exists and too late
// for the Vulkan hooks. So for Vulkan games this dll is also copied to OptiScaler's plugins folder renamed to .asi: that
// copy loads the real one from custom\<name>\dlssg here, and the real one installs the hooks.
// Dedicated handshake entry point called by dlssg_to_xefg_loader.asi before the game creates its Vulkan device.
// Exporting this unique symbol also lets the loader identify this mod's DLL via its PE export table without running DllMain.
extern "C" __declspec(dllexport) void XeFgEarlyBootstrap(const char* caller)
{
	try
	{
		if (EarlyLoader::IsCurrentProcessHelper())
			return;

		const char* tag = (caller && *caller) ? caller : "XeFgEarlyBootstrap";
		Log::Info("XeFgEarlyBootstrap ({}), {}", tag, Log::PathToUtf8(ThisModulePath()));
		{
			wchar_t envBuf[16]{};
			const DWORD envLen = GetEnvironmentVariableW(L"XEFG_FORCE_DRED", envBuf, static_cast<DWORD>(std::size(envBuf)));
			if (envLen > 0 && envLen < std::size(envBuf) &&
				(envBuf[0] == L'1' || _wcsicmp(envBuf, L"true") == 0 || _wcsicmp(envBuf, L"on") == 0))
			{
				Log::EnableDred();
			}
		}
		AmdLinAlgUnlock::Start(tag);
		XeFgHost::StartAutoAttach(tag);
		VulkanRuntime::Start(tag);
		PreloadVulkanModelsIfLoaded();
	}
	catch (const std::exception& error)
	{
		Log::Error("XeFgEarlyBootstrap: {}", error.what());
	}
	catch (...)
	{
		Log::Error("XeFgEarlyBootstrap failed");
	}
}

extern "C" __declspec(dllexport) void InitializeASI()
{
	if (DisableSentinel::IsDisabled())
	{
		static std::atomic<bool> sLogged{ false };
		if (!sLogged.exchange(true, std::memory_order_relaxed))
			Log::Info("dlssg_to_xefg.disabled detected beside DLL; InitializeASI skipped");
		return;
	}
	try
	{
		StartFromAsi();
	}
	catch (const std::exception& error)
	{
		Log::Error("InitializeASI: {}", error.what());
	}
	catch (...)
	{
		Log::Error("InitializeASI failed");
	}
}

void Plugin::ApplyEnvOverrides() noexcept
{
	auto readEnvAscii = [](const wchar_t* name, std::string& out) -> bool
	{
		wchar_t buf[128]{};
		const DWORD len = GetEnvironmentVariableW(name, buf, static_cast<DWORD>(std::size(buf)));
		if (len == 0 || len >= std::size(buf))
			return false;
		out.clear();
		out.reserve(len);
		for (DWORD i = 0; i < len; ++i)
			out.push_back(buf[i] < 0x80 ? static_cast<char>(buf[i]) : '?');
		return true;
	};

	std::string summary;
	std::string invalidList;
	auto appendField = [&](std::string_view key, std::string_view val)
	{
		if (!summary.empty())
			summary.push_back(',');
		summary.push_back('"');
		summary.append(key);
		summary.append("\":\"");
		summary.append(val);
		summary.push_back('"');
	};
	auto appendInvalid = [&](std::string_view name, std::string_view raw)
	{
		if (!invalidList.empty())
			invalidList.push_back(',');
		invalidList.append(name);
		invalidList.push_back('=');
		invalidList.append(EnvOverridePolicy::SanitizeForLog(raw));
	};

	std::string raw;
	if (readEnvAscii(L"XEFG_NETWORK_PATH", raw))
	{
		bool invalid = false;
		const auto parsed = EnvOverridePolicy::ParseNetworkPathEnv(raw, &invalid);
		if (parsed.has_value())
		{
			Plugin::options.path.store(*parsed, std::memory_order_relaxed);
			Plugin::options.pathExplicit.store(true, std::memory_order_relaxed);
			appendField("network_path", EnvOverridePolicy::NetworkPathEnvName(*parsed));
		}
		else if (invalid)
		{
			appendInvalid("XEFG_NETWORK_PATH", raw);
		}
		else if (!EnvOverridePolicy::TrimAscii(raw).empty())
		{
			appendField("network_path", "auto");
		}
	}

	if (readEnvAscii(L"XEFG_CLEAN_TRAILS", raw))
	{
		bool invalid = false;
		if (const auto parsed = EnvOverridePolicy::ParseBoolEnv(raw, &invalid); parsed.has_value())
		{
			Plugin::options.cleanTrails.store(*parsed, std::memory_order_relaxed);
			appendField("clean_trails", *parsed ? "on" : "off");
		}
		else if (invalid)
		{
			appendInvalid("XEFG_CLEAN_TRAILS", raw);
		}
	}

	// To look at only, so there is no key for it: the next start is without
	if (readEnvAscii(L"XEFG_GHOST_BUSTER_SHOW", raw))
	{
		if (raw == "0" || raw == "1" || raw == "2")
		{
			Plugin::options.ghostBusterShow.store(raw[0] - '0', std::memory_order_relaxed);
			appendField("ghost_buster_show", raw);
		}
		else
		{
			appendInvalid("XEFG_GHOST_BUSTER_SHOW", raw);
		}
	}

	if (readEnvAscii(L"XEFG_PAUSE_IN_MENUS", raw))
	{
		bool invalid = false;
		if (const auto parsed = EnvOverridePolicy::ParseBoolEnv(raw, &invalid); parsed.has_value())
		{
			Plugin::options.pauseInMenus.store(*parsed, std::memory_order_relaxed);
			appendField("pause_in_menus", *parsed ? "on" : "off");
		}
		else if (invalid)
		{
			appendInvalid("XEFG_PAUSE_IN_MENUS", raw);
		}
	}

	if (readEnvAscii(L"XEFG_COMPOSE_INTO_OUTPUT", raw))
	{
		bool invalid = false;
		if (const auto parsed = EnvOverridePolicy::ParseBoolEnv(raw, &invalid); parsed.has_value())
		{
			Plugin::options.composeIntoOutput.store(*parsed, std::memory_order_relaxed);
			appendField("compose_into_output", *parsed ? "on" : "off");
		}
		else if (invalid)
		{
			appendInvalid("XEFG_COMPOSE_INTO_OUTPUT", raw);
		}
	}

	if (readEnvAscii(L"XEFG_MFG_DIRECT_OUTPUT", raw))
	{
		bool invalid = false;
		if (const auto parsed = EnvOverridePolicy::ParseBoolEnv(raw, &invalid); parsed.has_value())
		{
			Plugin::options.mfgDirectOutput.store(*parsed, std::memory_order_relaxed);
			appendField("mfg_direct_output", *parsed ? "on" : "off");
		}
		else if (invalid)
		{
			appendInvalid("XEFG_MFG_DIRECT_OUTPUT", raw);
		}
	}

	if (readEnvAscii(L"XEFG_HUD_BY_ALPHA", raw))
	{
		bool invalid = false;
		if (const auto parsed = EnvOverridePolicy::ParseBoolEnv(raw, &invalid); parsed.has_value())
		{
			Plugin::options.hudByAlpha.store(*parsed, std::memory_order_relaxed);
			appendField("hud_by_alpha", *parsed ? "on" : "off");
		}
		else if (invalid)
		{
			appendInvalid("XEFG_HUD_BY_ALPHA", raw);
		}
	}

	if (readEnvAscii(L"XEFG_FIND_HUDLESS", raw))
	{
		bool invalid = false;
		if (const auto parsed = EnvOverridePolicy::ParseBoolEnv(raw, &invalid); parsed.has_value())
		{
			Plugin::options.findHudless.store(*parsed, std::memory_order_relaxed);
			appendField("find_hudless", *parsed ? "on" : "off");
		}
		else if (invalid)
		{
			appendInvalid("XEFG_FIND_HUDLESS", raw);
		}
	}

	if (readEnvAscii(L"XEFG_HUD_PANELS", raw))
	{
		bool invalid = false;
		if (const auto parsed = EnvOverridePolicy::ParseBoolEnv(raw, &invalid); parsed.has_value())
		{
			Plugin::options.hudPanels.store(*parsed, std::memory_order_relaxed);
			appendField("hud_panels", *parsed ? "on" : "off");
		}
		else if (invalid)
		{
			appendInvalid("XEFG_HUD_PANELS", raw);
		}
	}

	if (readEnvAscii(L"XEFG_HUD_ALPHA", raw))
	{
		bool invalid = false;
		if (const auto parsed = EnvOverridePolicy::ParseBoolEnv(raw, &invalid); parsed.has_value())
		{
			Plugin::options.hudAlphaComposite.store(*parsed, std::memory_order_relaxed);
			appendField("hud_alpha", *parsed ? "on" : "off");
		}
		else if (invalid)
		{
			appendInvalid("XEFG_HUD_ALPHA", raw);
		}
	}

	if (readEnvAscii(L"XEFG_HUD_GRAIN", raw))
	{
		bool invalid = false;
		if (const auto parsed = EnvOverridePolicy::ParseBoolEnv(raw, &invalid); parsed.has_value())
		{
			Plugin::options.hudGrain.store(*parsed, std::memory_order_relaxed);
			appendField("hud_grain", *parsed ? "on" : "off");
		}
		else if (invalid)
		{
			appendInvalid("XEFG_HUD_GRAIN", raw);
		}
	}

	if (readEnvAscii(L"XEFG_PACING_MODE", raw))
	{
		bool invalid = false;
		if (const auto parsed = EnvOverridePolicy::ParsePacingModeEnv(raw, &invalid); parsed.has_value())
		{
			Plugin::options.hostPacingMode.store(*parsed, std::memory_order_relaxed);
			appendField("pacing_mode", *parsed == 1 ? "xefg" : "auto");
		}
		else if (invalid)
		{
			appendInvalid("XEFG_PACING_MODE", raw);
		}
	}

	if (readEnvAscii(L"XEFG_FLIP_METERING", raw))
	{
		bool invalid = false;
		if (const auto parsed = EnvOverridePolicy::ParseFlipMeteringEnv(raw, &invalid); parsed.has_value())
		{
			Plugin::options.nvFlipMeteringMode.store(*parsed, std::memory_order_relaxed);
			const char* label = (*parsed == 1) ? "on" : (*parsed == 2 ? "off" : "auto");
			appendField("flip_metering", label);
		}
		else if (invalid)
		{
			appendInvalid("XEFG_FLIP_METERING", raw);
		}
	}

	if (readEnvAscii(L"XEFG_NETWORK_PORT_BACKEND", raw))
	{
		bool invalid = false;
		if (const auto parsed = EnvOverridePolicy::ParseNetworkPortBackendEnv(raw, &invalid); parsed.has_value())
		{
			Plugin::options.networkPortBackend.store(*parsed, std::memory_order_relaxed);
			appendField("network_port_backend",
				xefg_network_port::BackendPrefName(xefg_network_port::ClampBackendPref(*parsed)));
		}
		else if (invalid)
		{
			appendInvalid("XEFG_NETWORK_PORT_BACKEND", raw);
		}
	}

	auto readOptEnvAscii = [&](const wchar_t* name, std::string& storage) -> std::optional<std::string_view>
	{
		if (readEnvAscii(name, storage))
			return std::string_view(storage);
		return std::nullopt;
	};

	{
		std::string primaryRaw;
		std::string aliasRaw;
		const auto res = EnvOverridePolicy::ResolveAliasedBoolEnv(
			readOptEnvAscii(L"XEFG_SHARE_FLOWS", primaryRaw), "XEFG_SHARE_FLOWS",
			readOptEnvAscii(L"DLSSG_TO_XEFG_SHARE_FLOWS", aliasRaw), "DLSSG_TO_XEFG_SHARE_FLOWS");
		if (res.value.has_value())
		{
			Plugin::options.shareFlows.store(*res.value, std::memory_order_relaxed);
			Plugin::options.shareFlowsExplicit.store(true, std::memory_order_relaxed);
			appendField("share_flows", *res.value ? "on" : "off");
			if (res.usedAlias && res.source)
				appendField("share_flows_src", res.source);
		}
		else if (res.invalid)
		{
			appendInvalid("XEFG_SHARE_FLOWS", primaryRaw);
		}
	}

	{
		std::string primaryRaw;
		std::string aliasRaw;
		const auto res = EnvOverridePolicy::ResolveAliasedBoolEnv(
			readOptEnvAscii(L"XEFG_HALF_INPUTS", primaryRaw), "XEFG_HALF_INPUTS",
			readOptEnvAscii(L"DLSSG_TO_XEFG_HALF_INPUTS", aliasRaw), "DLSSG_TO_XEFG_HALF_INPUTS");
		if (res.value.has_value())
		{
			Plugin::options.halfInputs.store(*res.value, std::memory_order_relaxed);
			appendField("half_inputs", *res.value ? "on" : "off");
			if (res.usedAlias && res.source)
				appendField("half_inputs_src", res.source);
		}
		else if (res.invalid)
		{
			appendInvalid("XEFG_HALF_INPUTS", primaryRaw);
		}
	}

	{
		wchar_t mefEnv[16]{};
		const DWORD mefLen = GetEnvironmentVariableW(L"XEFG_MV_EDGE_FIX", mefEnv, static_cast<DWORD>(std::size(mefEnv)));
		if (mefLen > 0 && mefLen < std::size(mefEnv))
		{
			const int32_t mode = static_cast<int32_t>(MvEdgeFixPolicy::ParseModeWide(std::wstring_view(mefEnv, mefLen)));
			Plugin::options.mvEdgeFixMode.store(mode == 0 ? MvEdgeFixPolicy::kNever : mode, std::memory_order_relaxed);
			const char* label = (mode == 2) ? "dilate_edge" : (mode == 1 ? "edge" : "off");
			appendField("mv_edge_fix", label);
		}
	}

	if (readEnvAscii(L"XEFG_FORCE_DRED", raw))
	{
		bool invalid = false;
		if (const auto parsed = EnvOverridePolicy::ParseBoolEnv(raw, &invalid); parsed.has_value())
		{
			Plugin::options.forceDred.store(*parsed, std::memory_order_relaxed);
			if (*parsed)
				Log::EnableDred();
			appendField("force_dred", *parsed ? "on" : "off");
		}
		else if (invalid)
		{
			appendInvalid("XEFG_FORCE_DRED", raw);
		}
	}

	if (readEnvAscii(L"XEFG_OVERLAP", raw))
	{
		const int parsed = OverlapPolicy::ParseOverlapEnv(raw);
		if (parsed >= 0)
		{
			Plugin::options.overlapMode.store(parsed, std::memory_order_relaxed);
			appendField("overlap", parsed == 2 ? "all" : (parsed == 1 ? "host" : "off"));
		}
		else
		{
			appendInvalid("XEFG_OVERLAP", raw);
		}
	}
	if (readEnvAscii(L"XEFG_OVERLAP_DLSSG", raw))
	{
		bool invalid = false;
		if (const auto parsed = EnvOverridePolicy::ParseBoolEnv(raw, &invalid); parsed.has_value())
		{
			Plugin::options.overlapDlssgOverride.store(*parsed ? 1 : 0, std::memory_order_relaxed);
			appendField("overlap_dlssg", *parsed ? "on" : "off");
		}
		else if (invalid)
		{
			appendInvalid("XEFG_OVERLAP_DLSSG", raw);
		}
	}

	if (!invalidList.empty())
		appendField("invalid", invalidList);

	if (!summary.empty())
	{
		static std::atomic<bool> sLogged{ false };
		if (!sLogged.exchange(true, std::memory_order_relaxed))
			Log::Info("env_overrides {}", summary);
	}
}

extern "C" __declspec(dllexport) bool OptiPluginInit(const OptiPluginApi* optiApi, OptiPlugin* plugin)
{
	if (DisableSentinel::IsDisabled())
	{
		static std::atomic<bool> sLogged{ false };
		if (!sLogged.exchange(true, std::memory_order_relaxed))
			Log::Info("dlssg_to_xefg.disabled detected beside DLL; OptiPluginInit skipped");
		return false;
	}
	// The early copy has no menu or settings of its own; those belong to the main dll.
	// OptiScaler v10+ may invoke OptiPluginInit without calling InitializeASI when OptiPluginInit is exported,
	// so trigger StartFromAsi() here as well (idempotent via std::call_once).
	if (IsEarlyCopy())
	{
		try
		{
			StartFromAsi();
		}
		catch (const std::exception& error)
		{
			Log::Error("OptiPluginInit (early copy): {}", error.what());
		}
		catch (...)
		{
			Log::Error("OptiPluginInit (early copy) failed");
		}

		return false;
	}

	if (!optiApi || !plugin)
		return false;

	static std::atomic<bool> sPluginInitialized{ false };
	if (sPluginInitialized.exchange(true, std::memory_order_acq_rel))
	{
		Log::Info("plugin_api \"state\":\"duplicate_init\"");
		return false;
	}

	api = optiApi;
	api = menu_language::Translated(api);
	self = plugin;
	xefg_perf::gPress = PressPreset;
	Log::SetOptiScalerLogSink(api, self);

	Log::Info("OptiScaler plugin API version {}", api->version);

	// When forwarded from dlssg_to_xefg_loader.asi under FGOutput=XeFG, OptiScaler binds this plugin to
	// [Plugin.dlssg_to_xefg_loader]. Fall back read-only to [Plugin.XeMFG XMX] for any key not yet present
	// in the loader section so existing user settings still apply.
	EarlyLoader::IniSectionValues fallbackIni;
	{
		const auto iniPath = EarlyLoader::ResolveOptiScalerIniFromMainDll(ThisModulePath());
		const auto iniCfg = EarlyLoader::ParseOptiScalerIni(iniPath);
		if (iniCfg.found && EarlyLoader::IsXeFgOutput(iniCfg.fgOutput))
		{
			// custom\<provider>\dlssg\<dll>: OptiScaler names the provider's section after its folder, which users
			// may rename, so take it from the path instead of assuming "XeMFG XMX"
			std::string provider;
			try
			{
				provider = ThisModulePath().parent_path().parent_path().filename().string();
			}
			catch (...)
			{
				provider.clear();
			}
			if (provider.empty())
				provider = "XeMFG XMX";
			fallbackIni = EarlyLoader::ParseIniSection(iniPath, "Plugin." + provider);
			Log::Info("plugin_settings \"section\":\"dlssg_to_xefg_loader\",\"fallback\":\"{}\"", provider);
		}
	}

	auto getBoolSetting = [&](const char* key, bool defaultVal, bool* outExplicit = nullptr) -> bool
	{
		const bool ifTrue = api->GetBool(self, key, true);
		const bool ifFalse = api->GetBool(self, key, false);
		if (ifTrue == ifFalse)
		{
			if (outExplicit)
				*outExplicit = true;
			return ifTrue;
		}
		bool fbVal = defaultVal;
		if (fallbackIni.TryGetBool(key, fbVal))
		{
			if (outExplicit)
				*outExplicit = true;
			return fbVal;
		}
		if (outExplicit)
			*outExplicit = false;
		return defaultVal;
	};

	auto getIntSetting = [&](const char* key, int32_t defaultVal, bool* outExplicit = nullptr) -> int32_t
	{
		const int32_t ifA = api->GetInt(self, key, -1);
		const int32_t ifB = api->GetInt(self, key, -2);
		if (ifA == ifB)
		{
			if (outExplicit)
				*outExplicit = true;
			return ifA;
		}
		int32_t fbVal = defaultVal;
		if (fallbackIni.TryGetInt(key, fbVal))
		{
			if (outExplicit)
				*outExplicit = true;
			return fbVal;
		}
		if (outExplicit)
			*outExplicit = false;
		return defaultVal;
	};

	{
		bool pathExplicit = false;
		const int32_t pathVal = getIntSetting("NetworkPath", -1, &pathExplicit);
		if (pathExplicit && pathVal >= (int32_t)Plugin::Path::XmxPort && pathVal <= (int32_t)Plugin::Path::Dp4aPerformance)
		{
			Plugin::options.path = (Plugin::Path)pathVal;
			Plugin::options.pathExplicit = true;
		}
	}

	{
		char saved[32]{};
		std::string language;
		if (api->GetString(self, "Language", saved, sizeof(saved), ""))
			language = saved;
		else if (const auto it = fallbackIni.entries.find("language"); it != fallbackIni.entries.end())
			language = it->second;
		StartMenuLanguage(language);
	}

	Plugin::options.hudlessUi = getBoolSetting("HudlessUi", Plugin::options.hudlessUi);
	Plugin::ApplyBrokenHudlessQuirkOnce();
	Plugin::options.cameraCutDetection = getBoolSetting("CameraCutDetection", Plugin::options.cameraCutDetection);
	Plugin::options.vramGuard = getBoolSetting("VramGuard", Plugin::options.vramGuard);
	Plugin::options.autoVrrPacing = getBoolSetting("AutoVrrPacing", Plugin::options.autoVrrPacing);
	Plugin::options.vkSourcePacing = getBoolSetting("VulkanSourcePacing", Plugin::options.vkSourcePacing);
	Plugin::options.vkAmdAntiLag = getBoolSetting("VkAmdAntiLag", Plugin::options.vkAmdAntiLag);
	Plugin::options.remixFrames = getBoolSetting("RemixFrames", false);
	Plugin::options.vkRayQueryWave32 = getBoolSetting("VkRayQueryWave32", Plugin::options.vkRayQueryWave32);
	Plugin::options.d3d12VulkanWmmaBridge = getBoolSetting("D3D12VulkanWmmaBridge", Plugin::options.d3d12VulkanWmmaBridge);
	Plugin::options.rewrittenWarp = getBoolSetting("RewrittenWarp", Plugin::options.rewrittenWarp);
	Plugin::options.vulkanWarpAnyAmd = getBoolSetting("VulkanWarpAnyAmd", Plugin::options.vulkanWarpAnyAmd);
	Plugin::options.rewrittenWarpD3d12 = getBoolSetting("RewrittenWarpD3D12", Plugin::options.rewrittenWarpD3d12);
	Plugin::options.rewrittenWarpAll = getBoolSetting("RewrittenWarpAll", Plugin::options.rewrittenWarpAll);
	Plugin::options.warpConstantWeights = getBoolSetting("WarpConstantWeights", Plugin::options.warpConstantWeights);
	Plugin::options.opticalCompose = getBoolSetting("OpticalCompose", Plugin::options.opticalCompose);
	Plugin::options.opticalComposeD3d12 = getBoolSetting("OpticalComposeD3D12", Plugin::options.opticalComposeD3d12);
	Plugin::options.columnSplatD3d12 = getBoolSetting("ColumnSplatD3D12", Plugin::options.columnSplatD3d12);
	Plugin::options.composeWave32 = getBoolSetting("ComposeWave32", Plugin::options.composeWave32);
	Plugin::options.unetScale = std::clamp(getIntSetting("UNetScale", 0), 0, 2);
	Plugin::options.model16UNet = getBoolSetting("Model16UNet", Plugin::options.model16UNet);
	xefg_dp4a_port::SetUNetScale(Plugin::options.unetScale);
	Plugin::options.unetSideHalf = getBoolSetting("UNetSideHalf", false);
	xefg_dp4a_port::SetUNetSideHalf(Plugin::options.unetSideHalf);
	Plugin::options.deepReuse = std::clamp(getIntSetting("DeepReuse", 0), 0, xefg_deep_reuse::kMostOf - 1);
	xefg_dp4a_port::SetDeepReuse(Plugin::options.deepReuse + 1);
	Plugin::options.coarseReuse = std::clamp(getIntSetting("CoarseReuse", 0), 0, xefg_deep_reuse::kMostOfCoarse - 1);
	xefg_dp4a_port::SetCoarseReuse(Plugin::options.coarseReuse + 1);
	Plugin::options.fastNetworksD3d12 = getBoolSetting("FastNetworksD3D12", Plugin::options.fastNetworksD3d12);
	Plugin::options.cudaChain = getBoolSetting("CudaChain", Plugin::options.cudaChain);
	Plugin::options.acoUNet = getBoolSetting("AcoUNet", Plugin::options.acoUNet);
	xefg_wmma::SetAcoUNet(Plugin::options.acoUNet);
	xefg_dp4a_port::SetAcoKernels(Plugin::options.acoUNet);
	Plugin::options.acoCompose = getBoolSetting("AcoCompose", Plugin::options.acoCompose);
	xefg_wmma::SetAcoCompose(Plugin::options.acoCompose);
	Plugin::options.sharpMotion = getBoolSetting("SharpMotion", Plugin::options.sharpMotion);
	Plugin::options.sharpMotionOnAmd = getBoolSetting("SharpMotionOnAmd", Plugin::options.sharpMotionOnAmd);
	Plugin::options.fineFlow = getBoolSetting("FineFlow", Plugin::options.fineFlow);
	CurvedFrames::gOn = getBoolSetting("CurvedFrames", CurvedFrames::gOn);
	StillShadows::gOn = getBoolSetting("StillShadows", StillShadows::gOn);
	SharperEdge::gOn = getBoolSetting("SharperEdge", SharperEdge::gOn);
	if (wchar_t flowEnv[8]{}; GetEnvironmentVariableW(L"XEFG_FINE_FLOW", flowEnv, 8) == 1 && (flowEnv[0] == L'0' || flowEnv[0] == L'1'))
		Plugin::options.fineFlow = flowEnv[0] == L'1';
	Plugin::options.skipWaits = getBoolSetting("SkipWaits", Plugin::options.skipWaits);
	xefg_barriers::gOn = Plugin::options.skipWaits.load();
	Plugin::options.fastNetworks = getBoolSetting("FastNetworks", Plugin::options.fastNetworks);
	Plugin::options.columnSplat = getBoolSetting("ColumnSplat", Plugin::options.columnSplat);
	initialVkWmmaBridge = Plugin::options.d3d12VulkanWmmaBridge.load(std::memory_order_relaxed);
	{
		bool nativeExplicit = false;
		const bool nativeVal = getBoolSetting("D3D12NativeWmma", false, &nativeExplicit);
		const int32_t nativeMode = nativeExplicit ? (nativeVal ? 1 : 0) : -1;
		Plugin::options.d3d12NativeWmmaMode.store(nativeMode, std::memory_order_relaxed);
		initialD3D12NativeWmmaMode = nativeMode;
	}
	Plugin::options.wmmaQueueMode.store(std::clamp(getIntSetting("D3D12VulkanWmmaQueue", 0), 0, 2), std::memory_order_relaxed);
	initialWmmaQueueMode = Plugin::options.wmmaQueueMode.load(std::memory_order_relaxed);
	Plugin::options.driverOptimizes = getBoolSetting("DriverOptimizes", true);
	Plugin::options.wmmaGpuBench = getBoolSetting("WmmaGpuBench", false);
	initialWmmaGpuBench = Plugin::options.wmmaGpuBench.load(std::memory_order_relaxed);
	Plugin::options.coopLayerBench = getBoolSetting("CoopLayerBench", false);
	Plugin::options.coopMatTune = getBoolSetting("CoopMatTune", false);
	initialCoopLayerBench = Plugin::options.coopLayerBench.load(std::memory_order_relaxed);
	Plugin::options.coopRdna3RegMode.store(std::clamp(getIntSetting("CoopRdna3RegMode", 0), 0, VulkanPolicy::kRdna3RegModes - 1), std::memory_order_relaxed);
	// Diagnostic A/B toggle is session-only (never persisted across restarts so users cannot get stuck on Stride 5).
	Plugin::options.wmmaLdsStride.store(0, std::memory_order_relaxed);
	VulkanPolicy::SetWmmaLdsStrideMode(0);
	initialVkWmmaCaptured = true;
	Plugin::options.uiTransitionCooldown = getBoolSetting("UiTransitionCooldown", Plugin::options.uiTransitionCooldown);
	Plugin::options.ghostBuster = getBoolSetting("GhostBuster", Plugin::options.ghostBuster);
	Plugin::options.cleanTrails = getBoolSetting("CleanTrails", Plugin::options.cleanTrails);
	Plugin::options.xefgHostMode.store(std::clamp(getIntSetting("XeFgHostMode", 0), 0, 2), std::memory_order_relaxed);
	if (wchar_t hostEnv[16]{}; GetEnvironmentVariableW(L"XEFG_HOST", hostEnv, 16) > 0)
	{
		if (hostEnv[0] == L'0' || _wcsicmp(hostEnv, L"off") == 0 || _wcsicmp(hostEnv, L"false") == 0)
			Plugin::options.xefgHostMode.store(1, std::memory_order_relaxed);
		else if (hostEnv[0] == L'1' || _wcsicmp(hostEnv, L"on") == 0 || _wcsicmp(hostEnv, L"true") == 0)
			Plugin::options.xefgHostMode.store(2, std::memory_order_relaxed);
		else if (_wcsicmp(hostEnv, L"auto") == 0)
			Plugin::options.xefgHostMode.store(0, std::memory_order_relaxed);
	}
	Plugin::options.hostPacingMode.store(std::clamp(getIntSetting("HostPacingMode", 0), 0, 1), std::memory_order_relaxed);
	Plugin::options.nvFlipMeteringMode.store(std::clamp(getIntSetting("HostFlipMetering", 0), 0, 2), std::memory_order_relaxed);
	Plugin::options.hostLowLatency = getBoolSetting("HostLowLatency", false);
	Plugin::options.hostFrameWarp = getBoolSetting("HostFrameWarp", false);
	Plugin::options.hostWarpMost = xemfg_warp::ClampedTurn(getIntSetting("HostWarpMost", xemfg_warp::kFirstTurn));
	Plugin::options.hostWarpNear = xemfg_warp::ClampedNear(getIntSetting("HostWarpNear", 0));
	Plugin::options.hostWarpMemory = getBoolSetting("HostWarpMemory", false);
	Plugin::options.hostWarpWeapon = getBoolSetting("HostWarpWeapon", false);
	Plugin::options.hostWarpOrbit = getBoolSetting("HostWarpOrbit", false);
	Plugin::options.hostWarpLate = getBoolSetting("HostWarpLate", false);
	Plugin::options.hostPacingYields = getBoolSetting("HostPacingYields", false);
	Plugin::options.hostSteadyFrameTime = getBoolSetting("HostSteadyFrameTime", false);
	Plugin::options.nvDlss = getBoolSetting("NvDlss", false);
	Plugin::options.nvDlssDlls = getBoolSetting("NvDlssDlls", true);
	Plugin::options.nvDlssPreset = getIntSetting("NvDlssPreset", 0);
	Plugin::options.nvDlssdPreset = getIntSetting("NvDlssdPreset", 0);
	if (Plugin::options.nvDlss)
		ApplyNvDlss();
	{
		bool sfExplicit = false;
		const bool sfVal = getBoolSetting("ShareFlows", Plugin::options.shareFlows, &sfExplicit);
		if (sfExplicit)
		{
			Plugin::options.shareFlows = sfVal;
			Plugin::options.shareFlowsExplicit = true;
		}
	}
	Plugin::options.composeIntoOutput = getBoolSetting("ComposeIntoOutput", Plugin::options.composeIntoOutput);
	Plugin::options.composeIntoOutputVulkan = getBoolSetting("ComposeIntoOutputVulkan", Plugin::options.composeIntoOutputVulkan);
	Plugin::options.mfgDirectOutput = getBoolSetting("MfgDirectOutput", Plugin::options.mfgDirectOutput);
	Plugin::options.halfInputs = getBoolSetting("HalfInputs", Plugin::options.halfInputs);
	Plugin::options.networkPortBackend.store(
		std::clamp(getIntSetting("NetworkPortBackend", 0), 0, 3), std::memory_order_relaxed);
	Plugin::options.pacingSpinlockSleep = getBoolSetting("PacingSpinlockSleep", Plugin::options.pacingSpinlockSleep);
	Plugin::options.depthInvertedOverride = std::clamp(getIntSetting("DepthInvertedOverride", 0), 0, 2);
	Plugin::options.jitteredMvOverride = std::clamp(getIntSetting("JitteredMvOverride", 0), 0, 2);
	Plugin::options.xmxUploads = std::clamp(getIntSetting("XmxUploads", 2), 0, 3);
	Plugin::options.xmxPasses = getBoolSetting("XmxPasses", true);
	Plugin::options.hostXmxPasses = getBoolSetting("HostXmxPasses", false);
	Plugin::options.mvEdgeFixMode = std::clamp(getIntSetting("MvEdgeFixMode", 0), 0, MvEdgeFixPolicy::kNever);
	Plugin::options.uiAlphaMode = std::clamp(getIntSetting("UiAlphaMode", 0), 0, 2);
	{
		const int32_t rawHudTierMode = getIntSetting("HudTierMode", 0);
		const int32_t savedHudTierVer = getIntSetting("HudTierModeVersion", 0);
		bool hudTierMigrated = false;
		const int32_t effHudTierMode = HudTier::MigrateHudTierMode(rawHudTierMode, savedHudTierVer, hudTierMigrated);
		Plugin::options.hudTierMode = effHudTierMode;
		if (hudTierMigrated)
		{
			api->SetInt(self, "HudTierMode", effHudTierMode);
			Log::Info("hud_tier_migration {{\"from\":{},\"to\":{},\"version\":{}}}",
				rawHudTierMode, effHudTierMode, HudTier::kHudTierModeVersion);
		}
		if (savedHudTierVer < HudTier::kHudTierModeVersion)
			api->SetInt(self, "HudTierModeVersion", HudTier::kHudTierModeVersion);
	}
	Plugin::options.hudTier4Auto = getBoolSetting("HudTier4Auto", Plugin::options.hudTier4Auto);
	{
		bool cleanerUiLayer = getBoolSetting("CleanerUiLayer", true);
		wchar_t layerBuf[32]{};
		const DWORD layerLen = GetEnvironmentVariableW(L"XEFG_CLEANER_UI_LAYER", layerBuf, static_cast<DWORD>(std::size(layerBuf)));
		if (layerLen > 0u && layerLen < std::size(layerBuf))
		{
			const int sw = xefg_perf::ParseSwitch(std::wstring_view(layerBuf, layerLen));
			if (sw >= 0)
				cleanerUiLayer = (sw != 0);
		}
		Plugin::options.cleanerUiLayer = cleanerUiLayer;
	}
	Plugin::options.hudAlphaComposite = getBoolSetting("HudAlphaComposite", false);
	Plugin::options.hudGrain = getBoolSetting("HudGrain", true);
	Plugin::options.hudByAlpha = getBoolSetting("HudByAlpha", false);
	Plugin::options.findHudless = getBoolSetting("FindHudless", false);
	Plugin::options.hudPanels = getBoolSetting("HudPanels", false);
	Plugin::options.toneMapMatchMode = std::clamp(getIntSetting("ToneMapMatchMode", 0), 0, 2);
	Plugin::options.ignoreGameReset = getBoolSetting("IgnoreGameReset", Plugin::options.ignoreGameReset);
	Plugin::options.pauseInMenus = getBoolSetting("PauseInMenus", Plugin::options.pauseInMenus);
	{
		bool overlapIntExplicit = false;
		const int32_t ovInt = getIntSetting("Overlap", -1, &overlapIntExplicit);
		if (overlapIntExplicit)
			Plugin::options.overlapMode.store(std::clamp(ovInt, 0, 2), std::memory_order_relaxed);
		else
			Plugin::options.overlapMode.store(getBoolSetting("Overlap", true) ? 2 : 0, std::memory_order_relaxed);
		Plugin::options.overlapPacing = getBoolSetting("OverlapPacing", Plugin::options.overlapPacing);
		// The menu changes overlapMode only; frames in flight keep the mode the game started with.
		Plugin::options.overlapModeInUse.store(Plugin::options.overlapMode.load(std::memory_order_relaxed), std::memory_order_relaxed);
	}
	Plugin::options.logging = getBoolSetting("Logging", Plugin::options.logging);
	Log::SetEnabled(Plugin::options.logging);
	Plugin::options.crashMiniDump = Log::CrashMiniDumpRequestedByEnvironment() ||
		getBoolSetting("CrashMiniDump", false);
	Log::SetCrashMiniDumpEnabled(Plugin::options.crashMiniDump);
	Plugin::options.freezeStacks = getBoolSetting("FreezeStacks", false);
	ThreadStacks::WatchStalls();
	Plugin::options.forceDred = getBoolSetting("ForceDRED", Plugin::options.forceDred);
	// Apply option-modifying XEFG_* env overrides after reading OptiScaler.ini (priority: env > ini > Auto).
	Plugin::ApplyEnvOverrides();
	if (Plugin::options.forceDred)
		Log::EnableDred();
	RefreshAmdFlipMeterState(true);

	// Now, so that it's there when the game asks what there is
	if (getBoolSetting("RayReconstruction", false))
	{
		rr::options.stability = std::clamp(api->GetInt(self, "RayReconstructionStability", rr::Options::kStability), -1, 100);
		rr::options.detail = std::clamp(api->GetInt(self, "RayReconstructionDetail", 0), 0, 50);
		rr::options.marked = std::clamp(api->GetInt(self, "RayReconstructionMarked", 0), 0, 100);
		rr::options.diffuse = std::clamp(api->GetInt(self, "RayReconstructionDiffuse", 0), 0, 2);
		rr::options.reflections = std::clamp(api->GetInt(self, "RayReconstructionReflections", 0), 0, 1);
		rr::options.particles = std::clamp(api->GetInt(self, "RayReconstructionParticles", 0), 0, 2);
		rayReconstructionOffered = OPTI_API_HAS(api, RegisterProvider) && api->RegisterProvider(self, rr::kName, OptiProvider_Dlssd, &rr::GetProc, nullptr);
		Log::Info("Ray reconstruction: {}", rayReconstructionOffered ? "offered to OptiScaler" : "this OptiScaler doesn't take it from a plugin");
	}
	if (getBoolSetting("OpenRr", false))
	{
		open_rr::options.mode = std::clamp(api->GetInt(self, "OpenRrMode", 0), 0, 2);
		open_rr::options.marked = getBoolSetting("OpenRrMarked", false);
		open_rr::options.skin = std::clamp(api->GetInt(self, "OpenRrSkin", 0), 0, 2);
		open_rr::options.even = getBoolSetting("OpenRrEven", false);
		openRrOffered = OPTI_API_HAS(api, RegisterProvider) && api->RegisterProvider(self, open_rr::kName, OptiProvider_Dlssd, &open_rr::GetProc, nullptr);
		open_rr::options.offered = openRrOffered;
		Log::Info("OpenRR: {}", openRrOffered ? "offered to OptiScaler" : "this OptiScaler doesn't take it from a plugin");
	}
	else
		open_rr::options.offered = 0;

	if (getBoolSetting("OwnRr", false))
	{
		ownRrOffered = OPTI_API_HAS(api, RegisterProvider) && api->RegisterProvider(self, own_rr::kName, OptiProvider_Dlssd, &own_rr::GetProc, nullptr);
		Log::Info("Own ray reconstruction: {}", ownRrOffered ? "offered to OptiScaler" : "this OptiScaler doesn't take it from a plugin");
	}

	// Before the game makes its upscaler
	{
		const xemfg_ssgi::Choice usual;
		const xemfg_ssgi::Choice light{ getBoolSetting("Ssgi", false), api->GetInt(self, "SsgiLight", usual.light), api->GetInt(self, "SsgiShade", usual.shade),
			api->GetInt(self, "SsgiReach", usual.reach), api->GetInt(self, "SsgiQuality", usual.quality), api->GetInt(self, "SsgiShow", usual.show),
			getBoolSetting("Ssr", false), api->GetInt(self, "SsrStrength", usual.strength), api->GetInt(self, "SsrBlur", usual.blur),
			api->GetInt(self, "SsgiRelief", usual.relief), false, api->GetInt(self, "SsgiAway", usual.away), api->GetInt(self, "SsgiMost", usual.most),
			getBoolSetting("SsgiBright", false) };
		xemfg_ssgi::route::choice.store(light.Pack(), std::memory_order_relaxed);
		xemfg_ssgi::route::states.store(std::clamp(api->GetInt(self, "SsgiStates", 0), 0, 2), std::memory_order_relaxed);
		if (light.Any())
			xemfg_ssgi::route::Start(reinterpret_cast<const void*>(api->GetInt), [](bool warning, const std::string& text) {
				warning ? Log::Warn("{}", text) : Log::Info("{}", text);
			}, VulkanRuntime::ForLight());
	}

	// Off in OptiScaler.ini, the Vulkan hooks aren't installed. Said before they are, and a copy started by
	// InitializeASI that has installed them already only passes the game's calls on from here
	if (!getBoolSetting("VulkanHooks", true))
	{
		Log::Info("VulkanHooks is off in OptiScaler.ini, the game's Vulkan device is left alone");
		VulkanRuntime::SetHooksEnabled(false);
	}

	// Lazy-load Vulkan models: only kick off background verification if vulkan-1.dll is already in the process.
	// Dynamic vulkan-1.dll loads trigger VulkanPrograms::PreloadAsync() from VulkanHost, and the D3D12-Vulkan WMMA
	// bridge loads on demand via VulkanPrograms::Installed().
	PreloadVulkanModelsIfLoaded();

	// Late for a game that already created its Vulkan device, which the log says when it asks for frame generation. Not
	// from DllMain: that is why this is here and not there
	try
	{
		XeFgHost::StartAutoAttach("OptiPluginInit");
		VulkanRuntime::Start("OptiPluginInit");
	}
	catch (const std::exception& error)
	{
		Log::Warn("Vulkan hooks: {}", error.what());
	}

	return api->RegisterTab(self, "XeMFG XMX", "XeFG replacing DLSS Frame Generation", DrawTab, nullptr);
}
