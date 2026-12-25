// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace PluginDiagnostics
{
	struct LayerShaderKey
	{
		const char* program;
		const char* kernel;
	};

	// Exact 17 XeFG ported INT8 layers (matching xefg_cuda::kLayers / wmma_route.cpp)
	inline constexpr std::array<LayerShaderKey, 17> kExpectedNativeWmmaLayers = { {
		{ "aa016078", "L_aa016078" },
		{ "198d6bf8", "L_198d6bf8" },
		{ "dcd8becf", "L_dcd8becf" },
		{ "efbe3788", "L_efbe3788" },
		{ "50f0c205", "L_50f0c205" },
		{ "a3c3caa1", "L_a3c3caa1" },
		{ "9481d452", "L_9481d452" },
		{ "06e97933", "L_06e97933" },
		{ "3ed03daf", "L_3ed03daf" },
		{ "748b0baf", "L_748b0baf" },
		{ "cb391582", "L_cb391582" },
		{ "fc1b8a04", "L_fc1b8a04" },
		{ "3459485",  "L_3459485"  },
		{ "3452733",  "L_3452733"  },
		{ "55e5d6b9", "L_flow16_acc17" },
		{ "34517926", "L_flow16_acc17" },
		{ "3453044",  "L_3453044"  },
	} };

	struct ShaderSetCount
	{
		uint32_t found = 0;
		uint32_t required = static_cast<uint32_t>(kExpectedNativeWmmaLayers.size());

		constexpr bool Complete() const noexcept { return found >= required; }
	};

	// Counts how many of the 17 required native WMMA layer shaders exist in `dir`
	// using the same filename lookup order as wmma_route.cpp (.dxil then .dxbc).
	inline ShaderSetCount CountNativeWmmaShaders(const std::filesystem::path& dir) noexcept
	{
		ShaderSetCount out{};
		std::error_code ec;
		if (dir.empty() || !std::filesystem::is_directory(dir, ec))
			return out;

		auto existsNonEmpty = [&](const std::filesystem::path& p) noexcept -> bool
		{
			std::error_code fec;
			const auto sz = std::filesystem::file_size(p, fec);
			return !fec && sz > 0;
		};

		for (const auto& layer : kExpectedNativeWmmaLayers)
		{
			if (existsNonEmpty(dir / (std::string(layer.program) + ".dxil")) ||
				existsNonEmpty(dir / (std::string(layer.kernel)  + ".dxil")) ||
				existsNonEmpty(dir / (std::string(layer.program) + ".dxbc")) ||
				existsNonEmpty(dir / (std::string(layer.kernel)  + ".dxbc")))
			{
				++out.found;
			}
		}
		return out;
	}

	struct ConflictingFgMod
	{
		const wchar_t* moduleName;
		const char* displayName;
	};

	// Competing DLSS-G / Frame-Generation hook DLLs (never lists OptiScaler.dll, which hosts this plugin).
	inline constexpr std::array<ConflictingFgMod, 5> kConflictingFgMods = { {
		{ L"dlssg_to_fsr3_amd_is_better.dll", "dlssg-to-fsr3" },
		{ L"nvngx_dlssg_nukem.dll",           "dlssg-to-fsr3 (legacy)" },
		{ L"dlss_enabler.dll",                "DLSS Enabler" },
		{ L"uniscaler.dll",                   "Uniscaler" },
		{ L"OpenFgRuntime.dll",               "OpenFG" },
	} };

	template <typename ModuleLoadedFn>
	inline std::vector<std::string> DetectConflictingFgMods(ModuleLoadedFn&& isLoaded)
	{
		std::vector<std::string> found;
		for (const auto& entry : kConflictingFgMods)
		{
			if (isLoaded(entry.moduleName))
				found.emplace_back(entry.displayName);
		}
		return found;
	}

	inline std::string CompactDllDisplayPath(const std::filesystem::path& fullPath)
	{
		if (fullPath.empty())
			return {};
		const auto fname = fullPath.filename().u8string();
		const auto parent = fullPath.parent_path().filename().u8string();
		std::string fn(reinterpret_cast<const char*>(fname.data()), fname.size());
		if (parent.empty())
			return fn;
		std::string par(reinterpret_cast<const char*>(parent.data()), parent.size());
		return par + "/" + fn;
	}

	inline std::string FormatConflictWarning(const std::vector<std::string>& mods)
	{
		if (mods.empty())
			return {};
		std::string list;
		for (size_t i = 0; i < mods.size(); ++i)
		{
			if (i > 0) list += ", ";
			list += mods[i];
		}
		return "Warning: other FG mod loaded (" + list + ")";
	}

	// Kept ASCII so the text renders with any ImGui font (no typographic dash glyph needed).
	inline std::string FormatMissingShadersWarning(std::string_view subdir, ShaderSetCount count, std::string_view fallback = "Vulkan bridge")
	{
		if (count.Complete())
			return {};
		return "Missing native WMMA shaders: wmma\\" + std::string(subdir) + " (" +
			std::to_string(count.found) + "/" + std::to_string(count.required) + " .dxil) - falls back to " + std::string(fallback);
	}

	struct NgxOtaOverrideInfo
	{
		bool detected = false;
		std::string moduleName;
		std::string loadedPath;
	};

	inline constexpr std::array<const wchar_t*, 2> kNgxOtaModules = { {
		L"sl.dlss_g.dll",
		L"nvngx_dlssg.dll",
	} };

	// Detects NVIDIA App ("DLSS Override - Frame Generation") / NGX OTA model-store DLL paths such as
	// C:\ProgramData\NVIDIA\NGX\models\sl_dlss_g_0\versions\... or ...\NGX\models\dlssg\versions\...
	inline bool IsNgxOtaModelStorePath(std::wstring_view path) noexcept
	{
		if (path.empty())
			return false;
		std::string norm;
		norm.reserve(path.size());
		for (wchar_t ch : path)
		{
			if (ch == L'/')
				norm.push_back('\\');
			else if (ch >= L'A' && ch <= L'Z')
				norm.push_back(static_cast<char>(ch - L'A' + L'a'));
			else if (ch >= 0 && ch < 0x80)
				norm.push_back(static_cast<char>(ch));
			else
				norm.push_back('?');
		}
		return norm.find("\\ngx\\models\\sl_dlss_g") != std::string::npos ||
		       norm.find("\\ngx\\models\\dlssg\\") != std::string::npos;
	}

	template <typename GetModulePathFn>
	inline NgxOtaOverrideInfo DetectNgxOtaOverride(GetModulePathFn&& getModulePath)
	{
		for (const wchar_t* mod : kNgxOtaModules)
		{
			const std::wstring path = getModulePath(mod);
			if (!IsNgxOtaModelStorePath(path))
				continue;
			NgxOtaOverrideInfo info{};
			info.detected = true;
			for (const wchar_t* p = mod; *p != L'\0'; ++p)
				info.moduleName.push_back((*p >= 0x20 && *p < 0x7f) ? static_cast<char>(*p) : '?');
			info.loadedPath.reserve(path.size());
			for (wchar_t ch : path)
				info.loadedPath.push_back((ch >= 0x20 && ch < 0x7f) ? static_cast<char>(ch) : '?');
			return info;
		}
		return {};
	}

	inline std::string FormatNgxOtaOverrideLogWarning(const NgxOtaOverrideInfo& info)
	{
		if (!info.detected)
			return {};
		return "NVIDIA App / NGX OTA override detected: " + info.moduleName +
			" loaded from model store (" + info.loadedPath +
			"). NVIDIA App's 'DLSS Override - Frame Generation' or an NGX OTA Streamline plugin can cap generated frames (2x-6x) independently of dlssg-to-xefg settings.";
	}

	enum class BuildStampState : uint8_t
	{
		Match = 0,
		Mismatch = 1,
		Unknown = 2,
	};

	struct BuildStampResult
	{
		BuildStampState state = BuildStampState::Unknown;
		std::string dllId;
		std::string programsId;
	};

	inline std::string_view TrimAsciiWhitespace(std::string_view sv) noexcept
	{
		const auto isSpace = [](char ch) noexcept {
			return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n';
		};
		while (!sv.empty() && isSpace(sv.front()))
			sv.remove_prefix(1);
		while (!sv.empty() && isSpace(sv.back()))
			sv.remove_suffix(1);
		return sv;
	}

	inline BuildStampResult CompareBuildStamp(std::string_view dllId, std::string_view fileText)
	{
		BuildStampResult out{};
		const std::string_view cleanDll = TrimAsciiWhitespace(dllId);
		const std::string_view cleanProg = TrimAsciiWhitespace(fileText);
		out.dllId.assign(cleanDll);
		out.programsId.assign(cleanProg);
		if (cleanDll.empty() || cleanDll == "local" || cleanProg.empty())
		{
			out.state = BuildStampState::Unknown;
			return out;
		}
		out.state = (cleanDll == cleanProg) ? BuildStampState::Match : BuildStampState::Mismatch;
		return out;
	}
}
