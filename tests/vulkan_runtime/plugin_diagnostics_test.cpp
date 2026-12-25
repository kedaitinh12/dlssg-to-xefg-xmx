#include "PluginDiagnostics.h"
#include "OptiLogMirror.h"
#include "EnvOverridePolicy.h"
#include "PluginStatusPolicy.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

static int gChecks = 0;
static int gFails = 0;

#define CHECK(cond) do { ++gChecks; if (!(cond)) { ++gFails; std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); } } while (0)

int main()
{
	namespace fs = std::filesystem;
	const fs::path tmpDir = fs::temp_directory_path() / "xefg_plugin_diag_test";
	std::error_code ec;
	fs::remove_all(tmpDir, ec);
	fs::create_directories(tmpDir, ec);

	// 1. Empty directory -> 0/17
	{
		const auto c = PluginDiagnostics::CountNativeWmmaShaders(tmpDir);
		CHECK(c.found == 0u);
		CHECK(c.required == 17u);
		CHECK(!c.Complete());
		const auto msg = PluginDiagnostics::FormatMissingShadersWarning("amd_ext", c);
		CHECK(msg.find("0/17") != std::string::npos);
		CHECK(msg.find("amd_ext") != std::string::npos);
		CHECK(msg.find("falls back to Vulkan bridge") != std::string::npos);
		const auto msg2 = PluginDiagnostics::FormatMissingShadersWarning("amd_ext", c, "SM 6.10 LinAlg, then Vulkan bridge");
		CHECK(msg2.find("falls back to SM 6.10 LinAlg") != std::string::npos);
		bool ascii = true;
		for (const unsigned char ch : msg2) ascii = ascii && ch < 0x80u;
		CHECK(ascii);
	}

	// 2. Partial directory (empty 0-byte file must NOT count)
	{
		std::ofstream emptyFile(tmpDir / "aa016078.dxil", std::ios::binary);
		emptyFile.close();
		std::ofstream okFile(tmpDir / "3ed03daf.dxil", std::ios::binary);
		okFile << "DXBC";
		okFile.close();
		std::ofstream kernelFallback(tmpDir / "L_3452733.dxbc", std::ios::binary);
		kernelFallback << "DXBC";
		kernelFallback.close();

		const auto c = PluginDiagnostics::CountNativeWmmaShaders(tmpDir);
		CHECK(c.found == 2u);
		CHECK(!c.Complete());
	}

	// 3. Complete 17/17 directory
	{
		for (const auto& layer : PluginDiagnostics::kExpectedNativeWmmaLayers)
		{
			std::ofstream f(tmpDir / (std::string(layer.program) + ".dxil"), std::ios::binary);
			f << "DXIL";
		}
		const auto c = PluginDiagnostics::CountNativeWmmaShaders(tmpDir);
		CHECK(c.found == 17u);
		CHECK(c.Complete());
		CHECK(PluginDiagnostics::FormatMissingShadersWarning("amd_ext_rdna3", c).empty());
	}

	// 4. Conflicting FG mod detection (must NEVER flag OptiScaler.dll)
	{
		const auto none = PluginDiagnostics::DetectConflictingFgMods([](const wchar_t* name) {
			return std::wstring_view(name) == L"OptiScaler.dll";
		});
		CHECK(none.empty());
		CHECK(PluginDiagnostics::FormatConflictWarning(none).empty());

		const auto two = PluginDiagnostics::DetectConflictingFgMods([](const wchar_t* name) {
			std::wstring_view sv(name);
			return sv == L"dlssg_to_fsr3_amd_is_better.dll" || sv == L"OpenFgRuntime.dll";
		});
		CHECK(two.size() == 2u);
		const auto warn = PluginDiagnostics::FormatConflictWarning(two);
		CHECK(warn.find("dlssg-to-fsr3") != std::string::npos);
		CHECK(warn.find("OpenFG") != std::string::npos);
	}

	// 5. Compact DLL path formatting
	{
		CHECK(PluginDiagnostics::CompactDllDisplayPath(fs::path("C:/Games/NTE/OptiScaler/libxess_fg.dll")) == "OptiScaler/libxess_fg.dll");
		CHECK(PluginDiagnostics::CompactDllDisplayPath(fs::path("libxess_fg.dll")) == "libxess_fg.dll");
		CHECK(PluginDiagnostics::CompactDllDisplayPath(fs::path()).empty());
	}

	// 6. NVIDIA App / NGX OTA model-store override detection
	{
		CHECK(PluginDiagnostics::IsNgxOtaModelStorePath(L"C:\\ProgramData\\NVIDIA\\NGX\\models\\dlssg\\versions\\20318480\\files/160_E658703.bin"));
		CHECK(PluginDiagnostics::IsNgxOtaModelStorePath(L"C:\\ProgramData\\NVIDIA\\NGX\\models\\sl_dlss_g_0\\versions\\20318480\\files\\sl.dlss_g.dll"));
		CHECK(PluginDiagnostics::IsNgxOtaModelStorePath(L"c:/programdata/nvidia/ngx/models/sl_dlss_g_0/files/sl.dlss_g.dll"));
		CHECK(!PluginDiagnostics::IsNgxOtaModelStorePath(L"C:\\Games\\MHW\\OptiScaler\\streamline\\sl.dlss_g.dll"));
		CHECK(!PluginDiagnostics::IsNgxOtaModelStorePath(L"C:\\Windows\\System32\\DriverStore\\FileRepository\\nv_dispig.inf\\nvngx_dlssg.dll"));
		CHECK(!PluginDiagnostics::IsNgxOtaModelStorePath(L""));

		const auto clean = PluginDiagnostics::DetectNgxOtaOverride([](const wchar_t*) -> std::wstring {
			return L"C:\\Games\\MHW\\sl.dlss_g.dll";
		});
		CHECK(!clean.detected);
		CHECK(PluginDiagnostics::FormatNgxOtaOverrideLogWarning(clean).empty());

		const auto ota = PluginDiagnostics::DetectNgxOtaOverride([](const wchar_t* mod) -> std::wstring {
			if (std::wstring_view(mod) == L"sl.dlss_g.dll")
				return L"C:\\ProgramData\\NVIDIA\\NGX\\models\\sl_dlss_g_0\\versions\\20318480\\files\\sl.dlss_g.dll";
			return {};
		});
		CHECK(ota.detected);
		CHECK(ota.moduleName == "sl.dlss_g.dll");
		const auto msg = PluginDiagnostics::FormatNgxOtaOverrideLogWarning(ota);
		CHECK(msg.find("NVIDIA App / NGX OTA override detected") != std::string::npos);
		CHECK(msg.find("sl.dlss_g.dll") != std::string::npos);
		CHECK(msg.find("sl_dlss_g_0") != std::string::npos);
	}

	// 7. OptiScaler log mirroring: whitelist, env toggle, null/pre-init safety, rate limit, re-entrancy
	{
		// Whitelist checks
		CHECK(OptiLogMirror::ShouldMirror("warn", "anything at all"));
		CHECK(OptiLogMirror::ShouldMirror("error", "fatal failure"));
		CHECK(!OptiLogMirror::ShouldMirror("warn", ""));
		CHECK(!OptiLogMirror::ShouldMirror("debug", "xefg_host \"state\":\"active\""));
		CHECK(OptiLogMirror::ShouldMirror("info", "xefg_host \"state\":\"active\",\"mode\":\"auto\""));
		CHECK(OptiLogMirror::ShouldMirror("info", "xefg_host_init \"model\":16"));
		CHECK(OptiLogMirror::ShouldMirror("info", "plugin_api \"forward\":\"main_dll\""));
		CHECK(OptiLogMirror::ShouldMirror("info", "plugin_settings \"section\":\"dlssg_to_xefg_loader\""));
		// Session end is written during process teardown and is never mirrored
		CHECK(!OptiLogMirror::ShouldMirror("info", "Session end (clean exit)"));
		CHECK(OptiLogMirror::ShouldMirror("info", "cuda_route \"state\":\"active\""));
		CHECK(OptiLogMirror::ShouldMirror("info", "wmma_route \"state\":\"active\""));
		CHECK(OptiLogMirror::ShouldMirror("info", "MfgPort cuda_route \"state\":\"active\""));
		CHECK(OptiLogMirror::ShouldMirror("info", "MfgPort wmma_route \"state\":\"active\""));
		CHECK(OptiLogMirror::ShouldMirror("info", "MfgPort cuda_route_fault \"call\":\"x\""));
		CHECK(!OptiLogMirror::ShouldMirror("info", "host_pacing \"mode\":\"host_present_wait\""));
		CHECK(!OptiLogMirror::ShouldMirror("info", "half_inputs \"cuda_route\""));
		CHECK(!OptiLogMirror::ShouldMirror("info", "xefg_host \"attach\":\"ok\""));
		CHECK(!OptiLogMirror::ShouldMirror("info", "OptiScaler plugin API version 1"));

		// Level mapping
		CHECK(OptiLogMirror::MapLevel("error") == OptiLog_Error);
		CHECK(OptiLogMirror::MapLevel("warn") == OptiLog_Warn);
		CHECK(OptiLogMirror::MapLevel("info") == OptiLog_Info);
		CHECK(OptiLogMirror::MapLevel("debug") == OptiLog_Debug);

		// Env toggle parsing (XEFG_OPTI_LOG_MIRROR)
		CHECK(OptiLogMirror::ParseEnvEnabled(""));
		CHECK(OptiLogMirror::ParseEnvEnabled("1"));
		CHECK(OptiLogMirror::ParseEnvEnabled("true"));
		CHECK(!OptiLogMirror::ParseEnvEnabled("0"));
		CHECK(!OptiLogMirror::ParseEnvEnabled(" 0 "));
		CHECK(!OptiLogMirror::ParseEnvEnabled("false"));
		CHECK(!OptiLogMirror::ParseEnvEnabled("OFF"));
		CHECK(!OptiLogMirror::ParseEnvEnabled("No"));

		// Null / pre-init safety
		OptiLogMirror::Dispatcher dispatcher;
		CHECK(!dispatcher.HasSink());
		CHECK(!dispatcher.TryMirror("error", "before init", 1000u));

		struct MockLogCapture
		{
			int count = 0;
			OptiLogLevel lastLevel = OptiLog_Debug;
			std::string lastMessage;
			OptiLogMirror::Dispatcher* recursiveDispatcher = nullptr;
		};
		MockLogCapture cap{};

		auto mockLogFn = [](OptiPlugin* plug, OptiLogLevel lvl, const char* msg) {
			auto* c = reinterpret_cast<MockLogCapture*>(plug);
			++c->count;
			c->lastLevel = lvl;
			c->lastMessage = msg ? msg : "";
			if (c->recursiveDispatcher)
				c->recursiveDispatcher->TryMirror("error", "recursive", 5000u);
		};

		// Struct too small to contain Log field -> rejected by OPTI_API_HAS
		OptiPluginApi smallApi{};
		smallApi.size = offsetof(OptiPluginApi, Log);
		smallApi.version = OPTI_PLUGIN_API_VERSION;
		smallApi.Log = mockLogFn;
		dispatcher.SetSink(&smallApi, reinterpret_cast<OptiPlugin*>(&cap));
		CHECK(!dispatcher.HasSink());
		CHECK(!dispatcher.TryMirror("error", "too small api", 1000u));
		CHECK(cap.count == 0);

		// Null plugin or null Log function -> rejected
		OptiPluginApi validApi{};
		validApi.size = sizeof(OptiPluginApi);
		validApi.version = OPTI_PLUGIN_API_VERSION;
		validApi.Log = nullptr;
		dispatcher.SetSink(&validApi, reinterpret_cast<OptiPlugin*>(&cap));
		CHECK(!dispatcher.HasSink());
		validApi.Log = mockLogFn;
		dispatcher.SetSink(&validApi, nullptr);
		CHECK(!dispatcher.HasSink());

		// Valid sink + rate limit (20 lines / second)
		dispatcher.SetSink(&validApi, reinterpret_cast<OptiPlugin*>(&cap));
		CHECK(dispatcher.HasSink());

		// Non-whitelisted info does not consume rate-limit quota
		CHECK(!dispatcher.TryMirror("info", "host_pacing \"mode\":\"host_present_wait\"", 1000u));
		CHECK(cap.count == 0);

		for (int i = 0; i < 20; ++i)
			CHECK(dispatcher.TryMirror("warn", "burst line", 1000u + static_cast<uint64_t>(i)));
		CHECK(cap.count == 20);
		CHECK(cap.lastLevel == OptiLog_Warn);
		CHECK(cap.lastMessage == "burst line");

		// 21st line within the same 1-second window must be dropped
		CHECK(!dispatcher.TryMirror("error", "dropped 21st", 1999u));
		CHECK(cap.count == 20);

		// Next 1-second window opens at t=2000
		CHECK(dispatcher.TryMirror("info", "xefg_host_init \"model\":16", 2000u));
		CHECK(cap.count == 21);
		CHECK(cap.lastLevel == OptiLog_Info);
		CHECK(cap.lastMessage == "xefg_host_init \"model\":16");

		// Kill switch (XEFG_OPTI_LOG_MIRROR=0) disables mirroring
		dispatcher.SetEnabled(false);
		CHECK(!dispatcher.TryMirror("error", "suppressed", 3000u));
		CHECK(cap.count == 21);
		dispatcher.SetEnabled(true);

		// Re-entrancy guard prevents infinite recursion if OptiScaler Log re-enters
		cap.recursiveDispatcher = &dispatcher;
		CHECK(dispatcher.TryMirror("error", "outer", 5000u));
		CHECK(cap.count == 22);
		cap.recursiveDispatcher = nullptr;

		// Clearing sink returns to safe no-op
		dispatcher.SetSink(nullptr, nullptr);
		CHECK(!dispatcher.HasSink());
		CHECK(!dispatcher.TryMirror("error", "after clear", 6000u));
		CHECK(cap.count == 22);

		// Session cap: the last slot becomes the cap notice, then nothing more is mirrored
		{
			MockLogCapture capped{};
			OptiLogMirror::Dispatcher small(/*maxPerSecond=*/100u, /*sessionCap=*/3u);
			small.SetSink(&validApi, reinterpret_cast<OptiPlugin*>(&capped));
			CHECK(small.TryMirror("warn", "one", 1000u));
			CHECK(small.TryMirror("warn", "two", 1001u));
			CHECK(!small.TryMirror("warn", "three", 1002u));
			CHECK(capped.count == 3);
			CHECK(capped.lastLevel == OptiLog_Warn);
			CHECK(capped.lastMessage == OptiLogMirror::kCapNotice);
			CHECK(!small.TryMirror("error", "four", 5000u));
			CHECK(capped.count == 3);
			CHECK(small.MirroredCount() == 3u);
		}
		CHECK(OptiLogMirror::kDefaultSessionCap == 2000u);
	}

	// 8. PluginStatusPolicy: host-mode Status display when wrapper is idle
	{
		using PluginStatusPolicy::EvaluateHostStatus;
		using PluginStatusPolicy::HostStatusInput;
		using PluginStatusPolicy::HostStatusKind;

		// None -> keep wrapper Idle
		{
			const auto r = EvaluateHostStatus(HostStatusInput{});
			CHECK(r.kind == HostStatusKind::None);
			CHECK(r.text.empty());
		}

		// Ready (host active, not executing)
		{
			HostStatusInput in{};
			in.hostActive = true;
			in.route = "cuda";
			in.model = 16;
			in.fgFactor = 3;
			in.executing = false;
			const auto r = EvaluateHostStatus(in);
			CHECK(r.kind == HostStatusKind::Ready);
			CHECK(r.text == "XeFG output mode: ready (FG off)");
		}

		// Active with route and factors 0, 1, 2, 3, 6
		{
			HostStatusInput in{};
			in.hostActive = true;
			in.route = "cuda";
			in.model = 16;
			in.executing = true;

			in.fgFactor = 0;
			auto r = EvaluateHostStatus(in);
			CHECK(r.kind == HostStatusKind::Active);
			CHECK(r.text == "XeFG output mode: active (cuda)");

			in.fgFactor = 1;
			r = EvaluateHostStatus(in);
			CHECK(r.kind == HostStatusKind::Active);
			CHECK(r.text == "XeFG output mode: active (cuda)");

			in.fgFactor = 2;
			r = EvaluateHostStatus(in);
			CHECK(r.kind == HostStatusKind::Active);
			CHECK(r.text == "XeFG output mode: active (cuda, 2x)");

			in.fgFactor = 3;
			r = EvaluateHostStatus(in);
			CHECK(r.kind == HostStatusKind::Active);
			CHECK(r.text == "XeFG output mode: active (cuda, 3x)");

			in.fgFactor = 6;
			r = EvaluateHostStatus(in);
			CHECK(r.kind == HostStatusKind::Active);
			CHECK(r.text == "XeFG output mode: active (cuda, 6x)");
		}

		// Active with empty route falls back to "model N"
		{
			HostStatusInput in{};
			in.hostActive = true;
			in.route = "";
			in.model = 16;
			in.executing = true;

			in.fgFactor = 3;
			auto r = EvaluateHostStatus(in);
			CHECK(r.kind == HostStatusKind::Active);
			CHECK(r.text == "XeFG output mode: active (model 16, 3x)");

			in.fgFactor = 0;
			r = EvaluateHostStatus(in);
			CHECK(r.kind == HostStatusKind::Active);
			CHECK(r.text == "XeFG output mode: active (model 16)");
		}

		// Poisoned takes precedence over active (both executing and idle) and inactive
		{
			HostStatusInput in{};
			in.hostActive = true;
			in.hostPoisoned = true;
			in.route = "cuda";
			in.model = 16;
			in.fgFactor = 3;
			in.executing = true;
			auto r = EvaluateHostStatus(in);
			CHECK(r.kind == HostStatusKind::Poisoned);
			CHECK(r.text == "XeFG output mode: poisoned (restart game)");

			in.executing = false;
			r = EvaluateHostStatus(in);
			CHECK(r.kind == HostStatusKind::Poisoned);
			CHECK(r.text == "XeFG output mode: poisoned (restart game)");

			in.hostActive = false;
			r = EvaluateHostStatus(in);
			CHECK(r.kind == HostStatusKind::Poisoned);
			CHECK(r.text == "XeFG output mode: poisoned (restart game)");
		}
	}


	// v17r96: EnvOverridePolicy unit tests (ParseNetworkPathEnv, ParseBoolEnv, ParsePacingModeEnv, ParseFlipMeteringEnv)
	{
		using namespace EnvOverridePolicy;
		bool invalid = true;

		// All canonical names + numeric 0..5 + case-insensitive + whitespace trimming
		auto p = ParseNetworkPathEnv("xmx_port", &invalid);
		CHECK(p.has_value() && *p == Plugin::Path::XmxPort && !invalid);
		CHECK(std::string_view(NetworkPathEnvName(*p)) == "xmx_port");

		p = ParseNetworkPathEnv("0", &invalid);
		CHECK(p.has_value() && *p == Plugin::Path::XmxPort && !invalid);

		p = ParseNetworkPathEnv("  CUDA \t", &invalid);
		CHECK(p.has_value() && *p == Plugin::Path::Cuda && !invalid);
		CHECK(std::string_view(NetworkPathEnvName(*p)) == "cuda");

		p = ParseNetworkPathEnv("1", &invalid);
		CHECK(p.has_value() && *p == Plugin::Path::Cuda && !invalid);

		p = ParseNetworkPathEnv("Fallback", &invalid);
		CHECK(p.has_value() && *p == Plugin::Path::Fallback && !invalid);
		CHECK(std::string_view(NetworkPathEnvName(*p)) == "fallback");

		p = ParseNetworkPathEnv("2", &invalid);
		CHECK(p.has_value() && *p == Plugin::Path::Fallback && !invalid);

		p = ParseNetworkPathEnv("XMX_NATIVE", &invalid);
		CHECK(p.has_value() && *p == Plugin::Path::XmxNative && !invalid);
		CHECK(std::string_view(NetworkPathEnvName(*p)) == "xmx_native");

		p = ParseNetworkPathEnv("3", &invalid);
		CHECK(p.has_value() && *p == Plugin::Path::XmxNative && !invalid);

		p = ParseNetworkPathEnv(" wmma\r\n", &invalid);
		CHECK(p.has_value() && *p == Plugin::Path::Wmma && !invalid);
		CHECK(std::string_view(NetworkPathEnvName(*p)) == "wmma");

		p = ParseNetworkPathEnv(" 4 ", &invalid);
		CHECK(p.has_value() && *p == Plugin::Path::Wmma && !invalid);

		p = ParseNetworkPathEnv("  DP4A_PERF ", &invalid);
		CHECK(p.has_value() && *p == Plugin::Path::Dp4aPerformance && !invalid);
		CHECK(std::string_view(NetworkPathEnvName(*p)) == "dp4a_perf");

		p = ParseNetworkPathEnv("5", &invalid);
		CHECK(p.has_value() && *p == Plugin::Path::Dp4aPerformance && !invalid);

		// auto and empty -> nullopt, not invalid
		p = ParseNetworkPathEnv("auto", &invalid);
		CHECK(!p.has_value() && !invalid);
		p = ParseNetworkPathEnv("  AUTO\t", &invalid);
		CHECK(!p.has_value() && !invalid);
		p = ParseNetworkPathEnv("", &invalid);
		CHECK(!p.has_value() && !invalid);
		p = ParseNetworkPathEnv("   \t\r\n", &invalid);
		CHECK(!p.has_value() && !invalid);

		// Garbage / out-of-range -> nullopt + invalid = true
		for (const char* bad : { "6", "-1", "bogus", "dp4a", "xmx", "10" })
		{
			invalid = false;
			p = ParseNetworkPathEnv(bad, &invalid);
			CHECK(!p.has_value() && invalid);
		}

		// ParseBoolEnv
		for (const char* t : { "1", "on", "ON", "true", "True", "yes", " YES \t" })
		{
			invalid = true;
			auto b = ParseBoolEnv(t, &invalid);
			CHECK(b.has_value() && *b && !invalid);
		}
		for (const char* f : { "0", "off", "OFF", "false", "False", "no", " NO\r\n" })
		{
			invalid = true;
			auto b = ParseBoolEnv(f, &invalid);
			CHECK(b.has_value() && !*b && !invalid);
		}
		invalid = true;
		CHECK(!ParseBoolEnv("", &invalid).has_value() && !invalid);
		invalid = true;
		CHECK(!ParseBoolEnv("  ", &invalid).has_value() && !invalid);
		for (const char* bad : { "2", "maybe", "tru", "of" })
		{
			invalid = false;
			CHECK(!ParseBoolEnv(bad, &invalid).has_value() && invalid);
		}

		// ParsePacingModeEnv
		CHECK(ParsePacingModeEnv("xefg", &invalid) == 1 && !invalid);
		CHECK(ParsePacingModeEnv(" NATIVE ", &invalid) == 1 && !invalid);
		CHECK(ParsePacingModeEnv("0", &invalid) == 1 && !invalid);
		CHECK(ParsePacingModeEnv("auto", &invalid) == 0 && !invalid);
		CHECK(ParsePacingModeEnv("HostWait", &invalid) == 0 && !invalid);
		CHECK(ParsePacingModeEnv("host_present_wait", &invalid) == 0 && !invalid);
		CHECK(ParsePacingModeEnv("1", &invalid) == 0 && !invalid);
		CHECK(!ParsePacingModeEnv("bogus", &invalid).has_value() && invalid);

		// ParseFlipMeteringEnv
		CHECK(ParseFlipMeteringEnv("auto", &invalid) == 0 && !invalid);
		CHECK(ParseFlipMeteringEnv("on", &invalid) == 1 && !invalid);
		CHECK(ParseFlipMeteringEnv("TRUE", &invalid) == 1 && !invalid);
		CHECK(ParseFlipMeteringEnv("1", &invalid) == 1 && !invalid);
		CHECK(ParseFlipMeteringEnv("off", &invalid) == 2 && !invalid);
		CHECK(ParseFlipMeteringEnv("false", &invalid) == 2 && !invalid);
		CHECK(ParseFlipMeteringEnv("0", &invalid) == 2 && !invalid);
		CHECK(!ParseFlipMeteringEnv("2", &invalid).has_value() && invalid);

		// SanitizeForLog
		CHECK(SanitizeForLog("  bad\"val\\x\n") == "bad_val_x");

		// v17r98: Upstream DLSSG_TO_XEFG_* boolean alias parsing & precedence
		{
			// ParseUpstreamBoolEnv: empty/whitespace -> unset; first char != '0' -> true; '0' -> false
			CHECK(!ParseUpstreamBoolEnv("").has_value());
			CHECK(!ParseUpstreamBoolEnv("   \t\r\n").has_value());
			CHECK(ParseUpstreamBoolEnv("0") == false);
			CHECK(ParseUpstreamBoolEnv("  0 ") == false);
			CHECK(ParseUpstreamBoolEnv("0foo") == false);
			CHECK(ParseUpstreamBoolEnv("1") == true);
			CHECK(ParseUpstreamBoolEnv("yes") == true);
			CHECK(ParseUpstreamBoolEnv("  YES\t") == true);
			CHECK(ParseUpstreamBoolEnv("true") == true);
			CHECK(ParseUpstreamBoolEnv("2") == true);

			constexpr const char* kSharePri = "XEFG_SHARE_FLOWS";
			constexpr const char* kShareAli = "DLSSG_TO_XEFG_SHARE_FLOWS";
			constexpr const char* kHalfPri = "XEFG_HALF_INPUTS";
			constexpr const char* kHalfAli = "DLSSG_TO_XEFG_HALF_INPUTS";

			// 1) Alias only ("0", "1", "yes")
			auto r = ResolveAliasedBoolEnv(std::nullopt, kSharePri, "0", kShareAli);
			CHECK(r.value.has_value() && !*r.value && r.usedAlias && !r.invalid && std::string_view(r.source) == kShareAli);

			r = ResolveAliasedBoolEnv(std::nullopt, kSharePri, "1", kShareAli);
			CHECK(r.value.has_value() && *r.value && r.usedAlias && !r.invalid && std::string_view(r.source) == kShareAli);

			r = ResolveAliasedBoolEnv(std::nullopt, kHalfPri, "yes", kHalfAli);
			CHECK(r.value.has_value() && *r.value && r.usedAlias && !r.invalid && std::string_view(r.source) == kHalfAli);

			// 2) Alias empty / whitespace-only -> treated as unset
			r = ResolveAliasedBoolEnv(std::nullopt, kSharePri, "", kShareAli);
			CHECK(!r.value.has_value() && !r.usedAlias && !r.invalid && r.source == nullptr);

			r = ResolveAliasedBoolEnv(std::nullopt, kHalfPri, "  \t ", kHalfAli);
			CHECK(!r.value.has_value() && !r.usedAlias && !r.invalid && r.source == nullptr);

			// 3) Both set, valid XEFG_* with opposite alias -> XEFG_* wins
			r = ResolveAliasedBoolEnv("0", kSharePri, "1", kShareAli);
			CHECK(r.value.has_value() && !*r.value && !r.usedAlias && !r.invalid && std::string_view(r.source) == kSharePri);

			r = ResolveAliasedBoolEnv("on", kHalfPri, "0", kHalfAli);
			CHECK(r.value.has_value() && *r.value && !r.usedAlias && !r.invalid && std::string_view(r.source) == kHalfPri);

			// 4) Invalid XEFG_* + valid alias -> do NOT apply alias, report invalid on primary
			r = ResolveAliasedBoolEnv("bogus", kSharePri, "1", kShareAli);
			CHECK(!r.value.has_value() && !r.usedAlias && r.invalid && std::string_view(r.source) == kSharePri);

			r = ResolveAliasedBoolEnv("2", kHalfPri, "0", kHalfAli);
			CHECK(!r.value.has_value() && !r.usedAlias && r.invalid && std::string_view(r.source) == kHalfPri);

			// 5) Empty primary + valid alias -> primary treated as unset, alias applies
			r = ResolveAliasedBoolEnv("", kSharePri, "0", kShareAli);
			CHECK(r.value.has_value() && !*r.value && r.usedAlias && !r.invalid && std::string_view(r.source) == kShareAli);

			r = ResolveAliasedBoolEnv("  ", kHalfPri, "yes", kHalfAli);
			CHECK(r.value.has_value() && *r.value && r.usedAlias && !r.invalid && std::string_view(r.source) == kHalfAli);

			// 6) Neither set -> unset, not invalid
			r = ResolveAliasedBoolEnv(std::nullopt, kSharePri, std::nullopt, kShareAli);
			CHECK(!r.value.has_value() && !r.usedAlias && !r.invalid && r.source == nullptr);
		}
		// v17r101: XEFG_NETWORK_PORT_BACKEND env override parsing
		{
			bool inv = false;
			CHECK(!ParseNetworkPortBackendEnv("", &inv).has_value() && !inv);
			CHECK(ParseNetworkPortBackendEnv("auto", &inv) == 0 && !inv);
			CHECK(ParseNetworkPortBackendEnv("dot", &inv) == 1 && !inv);
			CHECK(ParseNetworkPortBackendEnv("linalg", &inv) == 2 && !inv);
			CHECK(ParseNetworkPortBackendEnv("off", &inv) == 3 && !inv);
			CHECK(ParseNetworkPortBackendEnv("none", &inv) == 3 && !inv);
			CHECK(!ParseNetworkPortBackendEnv("coopmat", &inv).has_value() && inv);
		}
	}

	fs::remove_all(tmpDir, ec);
	std::printf("plugin_diagnostics_test: %d checks, %d failed\n", gChecks, gFails);
	return gFails == 0 ? 0 : 1;
}
