#include "PluginDiagnostics.h"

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

	fs::remove_all(tmpDir, ec);
	std::printf("plugin_diagnostics_test: %d checks, %d failed\n", gChecks, gFails);
	return gFails == 0 ? 0 : 1;
}
