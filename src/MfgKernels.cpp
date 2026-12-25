#include "MfgKernels.h"
#include "Log.h"
#include "Util.h"
#include "MfgPort/ModelPort.h"
#include "MfgPort/RuntimePayload.h"
#include "MfgPort/RuntimeLayout.h"
#include "MfgPort/Sha256.h"
#include "MfgPort/ShaderPort.h"

#include <array>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>

#ifndef XEFG_BUILD_ID
#define XEFG_BUILD_ID "local"
#endif

namespace
{
	// The 16 reconstruction program pairs the ported model needs from the payload (MFG-Unlocker, xess_mod.cpp)
	constexpr const char* ReconstructionPrograms[] = {
		"3518243144275597942266", "3518243145375109570477", "3519166589661394643131", "3519166588561883014920",
		"3515873413746975655382", "3515873414846487283593", "35115408591383412559519", "35115408590283900931308",
		"35118300971948070613363", "35118300970848558985152", "351747859676298538780", "351747860775810166991",
		"3517111067725881270903", "3517111066626369642692", "35110677435103722760616", "35110677436203234388827",
	};

	// The port patches the library's code and tables process wide, so it lives as long as the process does
	struct State
	{
		std::once_flag once;
		std::once_flag mismatchWarnOnce;
		std::once_flag buildStampOnce;
		PluginDiagnostics::BuildStampResult buildStamp{};
		HMODULE installedModule = nullptr;
		bool active = false;
		std::unique_ptr<ShaderPort> shaders;
		std::unique_ptr<ModelPort> model;
	};

	State& Get()
	{
		static auto* state = new State;
		return *state;
	}

	// The PE header identifies the build; it stays behind when a dll is patched, so the file hash is logged too
	std::pair<uint32_t, uint32_t> ImageIdentity(HMODULE module) noexcept
	{
		const auto* base = reinterpret_cast<const unsigned char*>(module);
		const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);

		if (!base || dos->e_magic != IMAGE_DOS_SIGNATURE || dos->e_lfanew <= 0 || dos->e_lfanew > 0x1000)
			return {};

		const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);

		if (nt->Signature != IMAGE_NT_SIGNATURE)
			return {};

		return { static_cast<uint32_t>(nt->FileHeader.TimeDateStamp),
			static_cast<uint32_t>(nt->OptionalHeader.SizeOfImage) };
	}

	std::string FileHash(const std::filesystem::path& path) noexcept
	{
		try
		{
			std::ifstream file(path, std::ios::binary);

			if (!file)
				return {};

			sha256_util::Hasher hasher;
			std::array<char, 1 << 20> buffer;

			while (file)
			{
				file.read(buffer.data(), buffer.size());

				if (file.gcount() > 0 && !hasher.Update(buffer.data(), static_cast<size_t>(file.gcount())))
					return {};
			}

			sha256_util::Digest digest{};

			return hasher.Finish(digest) ? sha256_util::LowerHex(digest) : std::string{};
		}
		catch (...)
		{
			return {};
		}
	}

	std::string ReadBuildIdFile(const std::filesystem::path& root) noexcept
	{
		try
		{
			const auto stampPath = root / "build_id.txt";
			std::error_code ec;
			if (!std::filesystem::is_regular_file(stampPath, ec))
				return {};
			std::ifstream in(stampPath, std::ios::binary);
			if (!in)
				return {};
			std::string buf(64, '\0');
			in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
			buf.resize(static_cast<size_t>(in.gcount()));
			return buf;
		}
		catch (...)
		{
			return {};
		}
	}

	PluginDiagnostics::BuildStampResult EnsureBuildStampChecked(const std::filesystem::path& root)
	{
		auto& state = Get();
		std::call_once(state.buildStampOnce, [&state, &root] {
			const std::string fileText = ReadBuildIdFile(root);
			state.buildStamp = PluginDiagnostics::CompareBuildStamp(XEFG_BUILD_ID, fileText);
			switch (state.buildStamp.state)
			{
			case PluginDiagnostics::BuildStampState::Match:
				Log::Info("programs_build \"state\":\"match\",\"id\":\"{}\"", state.buildStamp.dllId);
				break;
			case PluginDiagnostics::BuildStampState::Mismatch:
				Log::Warn("programs_build_mismatch \"dll\":\"{}\",\"programs\":\"{}\"",
					state.buildStamp.dllId, state.buildStamp.programsId);
				break;
			case PluginDiagnostics::BuildStampState::Unknown:
			default:
				Log::Info("programs_build \"state\":\"unknown\"");
				break;
			}
		});
		return state.buildStamp;
	}

	// next to the dll (or XEFG_MFG_PROGRAMS_DIR for standalone tools), laid out flat or as MFG-Unlocker's build input
	std::filesystem::path FindPrograms()
	{
		wchar_t envBuf[MAX_PATH]{};
		const DWORD envLen = GetEnvironmentVariableW(L"XEFG_MFG_PROGRAMS_DIR", envBuf, static_cast<DWORD>(std::size(envBuf)));
		std::filesystem::path root = (envLen > 0 && envLen < std::size(envBuf))
			? std::filesystem::path(envBuf, envBuf + envLen)
			: (ThisModulePath().parent_path() / L"xefg_mfg_programs");

		if (!std::filesystem::exists(root / "programs.tsv") && std::filesystem::exists(root / "programs" / "programs.tsv"))
			root /= "programs";

		return root;
	}

	void TryInstall(HMODULE module, State& state)
	{
		if (GetUpstreamParityFlags().disableModelPort)
		{
			Log::Info("MfgPort disabled (XEFG_DISABLE_MODEL_PORT=1); XeFG keeps its DP4a model 18");
			return;
		}

		try
		{
			const auto root = FindPrograms();
			EnsureBuildStampChecked(root);

			if (!std::filesystem::exists(root / "programs.tsv"))
			{
				Log::Info("No ported XMX MFG program set in {}, XeFG keeps its DP4a model for every generated frame",
					Log::PathToUtf8(root));
				return;
			}

			// Decoder first: the model port makes XeFG ask for the ported programs right afterwards
			auto shaders = std::make_unique<ShaderPort>(module, root);

			for (const char* key : ReconstructionPrograms)
			{
				if (!shaders->hasProgram(key))
					throw std::runtime_error(std::string("missing reconstruction program ") + key);
			}

			auto model = std::make_unique<ModelPort>(module, true, true);

			state.shaders = std::move(shaders);
			state.model = std::move(model);
			state.installedModule = module;
			state.active = true;

			Log::Info("Ported XMX MFG model installed, one optical flow field per generated batch");
		}
		catch (const std::exception& error)
		{
			const auto path = ModulePath(module);
			const auto [timeDateStamp, sizeOfImage] = ImageIdentity(module);
			const auto hash = FileHash(path);

			Log::Warn("Ported XMX MFG model not installed ({}), XeFG keeps its DP4a model; module {} build {:08X}, image {:X}{}",
				error.what(), Log::PathToUtf8(path), timeDateStamp, sizeOfImage,
				hash.empty() ? std::string{} : ", file sha256 " + hash);
		}
	}
} // namespace

bool MfgKernels::Install(HMODULE module)
{
	if (!module)
		return false;

	auto& state = Get();

	std::call_once(state.once, [module, &state] { TryInstall(module, state); });

	if (!state.active)
		return false;

	if (state.installedModule != module)
	{
		std::call_once(state.mismatchWarnOnce, [installed = state.installedModule, module] {
			Log::Warn("MfgKernels::Install called for a different libxess_fg.dll module (installed={}, requested={}); returning false",
				Log::PathToUtf8(ModulePath(installed)), Log::PathToUtf8(ModulePath(module)));
		});
		return false;
	}

	return true;
}

std::filesystem::path MfgKernels::ProgramsDirectory()
{
	auto root = FindPrograms();
	EnsureBuildStampChecked(root);
	return root;
}

PluginDiagnostics::BuildStampResult MfgKernels::CheckProgramsBuildStamp()
{
	return EnsureBuildStampChecked(FindPrograms());
}

MfgKernels::ScopedBypassNativeReplacements::ScopedBypassNativeReplacements() noexcept
{
	ShaderPort::PushNativeReplacementBypass();
}

MfgKernels::ScopedBypassNativeReplacements::~ScopedBypassNativeReplacements() noexcept
{
	ShaderPort::PopNativeReplacementBypass();
}
