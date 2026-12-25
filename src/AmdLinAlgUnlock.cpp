#include "AmdLinAlgUnlock.h"
#include "AmdLinAlgUnlockPolicy.h"
#include "Log.h"
#include "XeFG.h"
#include "MfgPort/AdapterIdentity.h"
#include "MfgPort/Sha256.h"
#include "PeVersion.h"
#include "vulkan/VulkanPolicy.h"

#include <MinHook.h>

#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace
{
	using LoadLibraryExWFn = HMODULE(WINAPI*)(LPCWSTR, HANDLE, DWORD);
	using OpenAdapter12Fn = HRESULT(APIENTRY*)(void*);

	struct GetCapsArgs
	{
		int type;
		void* info;
		void* data;
		UINT size;
	};
	using GetCapsFn = HRESULT(APIENTRY*)(void*, const GetCapsArgs*);

	// Immortal mutexes: never destroyed during DLL unload so late driver/game threads cannot race a destroyed mutex.
	std::mutex& HookInstallMutex()
	{
		static auto* m = new std::mutex();
		return *m;
	}

	std::mutex& CapsHookMutex()
	{
		static auto* m = new std::mutex();
		return *m;
	}

	// Immortal target path string (written once before gRedirectActive is published with release semantics).
	std::wstring& TargetAmdxcPath()
	{
		static auto* p = new std::wstring();
		return *p;
	}

	std::atomic<LoadLibraryExWFn> gOrigLoadLibraryExW{ nullptr };
	std::atomic<bool> gLoadLibraryHookInstalled{ false };
	std::atomic<bool> gRedirectActive{ false };
	std::atomic<AmdLinAlgUnlock::LoadLibraryObserver> gObservers[4]{};
	std::atomic<AmdLinAlgUnlock::LoadLibraryRedirect> gRedirect{ nullptr };

	std::atomic_flag gOpenAdapterPatched = ATOMIC_FLAG_INIT;
	std::atomic_flag gRedirectLogged = ATOMIC_FLAG_INIT;
	std::atomic_flag gTierPromotedLogged = ATOMIC_FLAG_INIT;

	std::atomic<OpenAdapter12Fn> gOrigOpenAdapter12{ nullptr };
	std::atomic<GetCapsFn> gOrigGetCaps{ nullptr };

	std::filesystem::path ThisModulePath()
	{
		HMODULE mod = nullptr;
		if (!GetModuleHandleExW(
				GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
				reinterpret_cast<LPCWSTR>(&ThisModulePath), &mod) || !mod)
		{
			return {};
		}
		std::wstring buf(MAX_PATH, L'\0');
		for (;;)
		{
			const DWORD n = GetModuleFileNameW(mod, buf.data(), static_cast<DWORD>(buf.size()));
			if (n == 0)
				return {};
			if (n < buf.size() - 1)
			{
				buf.resize(n);
				return std::filesystem::path(buf);
			}
			buf.resize(buf.size() * 2);
		}
	}

	std::filesystem::path ExeDirPath()
	{
		std::wstring buf(MAX_PATH, L'\0');
		for (;;)
		{
			const DWORD n = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
			if (n == 0)
				return {};
			if (n < buf.size() - 1)
			{
				buf.resize(n);
				return std::filesystem::path(buf).parent_path();
			}
			buf.resize(buf.size() * 2);
		}
	}

	bool FileExistsNoThrow(const std::filesystem::path& p) noexcept
	{
		if (p.empty())
			return false;
		std::error_code ec;
		return std::filesystem::is_regular_file(p, ec);
	}

	std::filesystem::path DetectStandaloneAsi(const std::filesystem::path& dllDir, const std::filesystem::path& exeDir)
	{
		if (GetModuleHandleW(L"AmdLinAlgUnlock.asi") != nullptr)
			return std::filesystem::path(L"AmdLinAlgUnlock.asi (loaded)");

		std::vector<std::filesystem::path> candidates;
		if (!exeDir.empty())
			candidates.push_back(exeDir / L"plugins" / L"AmdLinAlgUnlock.asi");
		if (!dllDir.empty())
		{
			candidates.push_back(dllDir / L"AmdLinAlgUnlock.asi");
			candidates.push_back(dllDir / L".." / L".." / L"plugins" / L"AmdLinAlgUnlock.asi");
			candidates.push_back(dllDir / L".." / L".." / L".." / L"plugins" / L"AmdLinAlgUnlock.asi");
		}
		for (const auto& candidate : candidates)
		{
			if (FileExistsNoThrow(candidate))
				return candidate;
		}
		return {};
	}

	std::filesystem::path FindTargetAmdxc64(const std::filesystem::path& dllDir, const std::filesystem::path& exeDir)
	{
		std::vector<std::filesystem::path> candidates;
		if (!dllDir.empty())
			candidates.push_back(dllDir / L"amdxc64.dll");
		if (!exeDir.empty())
			candidates.push_back(exeDir / L"plugins" / L"amdxc64.dll");
		if (!dllDir.empty())
		{
			candidates.push_back(dllDir / L".." / L".." / L"plugins" / L"amdxc64.dll");
			candidates.push_back(dllDir / L".." / L".." / L".." / L"plugins" / L"amdxc64.dll");
		}
		for (const auto& candidate : candidates)
		{
			if (FileExistsNoThrow(candidate))
				return candidate;
		}
		return {};
	}

	AmdLinAlgUnlockPolicy::SessionLatchState ReadStateFile(const std::filesystem::path& statePath) noexcept
	{
		try
		{
			std::ifstream in(statePath, std::ios::binary);
			if (!in.is_open())
				return {};
			std::ostringstream ss;
			ss << in.rdbuf();
			return AmdLinAlgUnlockPolicy::ParseSessionState(ss.str());
		}
		catch (...)
		{
			return {};
		}
	}

	void WriteStateFile(const std::filesystem::path& statePath, const AmdLinAlgUnlockPolicy::SessionLatchState& state) noexcept
	{
		try
		{
			std::ofstream out(statePath, std::ios::binary | std::ios::trunc);
			if (!out.is_open())
				return;
			const std::string body = AmdLinAlgUnlockPolicy::FormatSessionState(state);
			out.write(body.data(), static_cast<std::streamsize>(body.size()));
		}
		catch (...)
		{
		}
	}

	// Real architecture of every AMD adapter, read through D3DKMT + adapter_identity (DXGI may be spoofed)
	void ProbeAmdArchitectures(AmdLinAlgUnlockPolicy::TargetChecks& t, std::string& summary) noexcept
	{
		struct KmtAdapterInfo { UINT hAdapter; LUID luid; ULONG numSources; BOOL precisePresent; };
		struct KmtEnumAdapters2 { ULONG numAdapters; KmtAdapterInfo* adapters; };
		struct KmtClose { UINT hAdapter; };
		using EnumFn = LONG(APIENTRY*)(KmtEnumAdapters2*);
		using CloseFn = LONG(APIENTRY*)(const KmtClose*);
		HMODULE gdi = GetModuleHandleW(L"gdi32.dll");
		if (!gdi)
			gdi = LoadLibraryW(L"gdi32.dll");
		const auto enumAdapters = gdi ? reinterpret_cast<EnumFn>(GetProcAddress(gdi, "D3DKMTEnumAdapters2")) : nullptr;
		const auto closeAdapter = gdi ? reinterpret_cast<CloseFn>(GetProcAddress(gdi, "D3DKMTCloseAdapter")) : nullptr;
		if (!enumAdapters)
		{
			summary = "no_d3dkmt";
			return;
		}
		KmtEnumAdapters2 e{};
		if (enumAdapters(&e) != 0 || e.numAdapters == 0)
		{
			summary = "enum_failed";
			return;
		}
		std::vector<KmtAdapterInfo> list(e.numAdapters);
		e.adapters = list.data();
		if (enumAdapters(&e) != 0)
		{
			summary = "enum_failed";
			return;
		}
		for (ULONG i = 0; i < e.numAdapters; ++i)
		{
			const auto probe = adapter_identity::Probe(list[i].luid);
			if (closeAdapter)
			{
				const KmtClose c{ list[i].hAdapter };
				closeAdapter(&c);
			}
			if (probe.vendorId != 0x1002u)
				continue;
			const auto arch = VulkanPolicy::ClassifyAmdArch(probe.vendorId, probe.deviceId, probe.description);
			t.hasRdna3 |= arch == VulkanPolicy::AmdArch::Rdna3;
			t.hasRdna4 |= arch == VulkanPolicy::AmdArch::Rdna4;
			char buf[32]{};
			std::snprintf(buf, sizeof(buf), "%s0x%04X:rdna%u", summary.empty() ? "" : ",", probe.deviceId,
				static_cast<unsigned>(arch));
			summary += buf;
		}
		if (summary.empty())
			summary = "no_amd";
	}

	bool IsX64Image(const std::filesystem::path& p) noexcept
	{
		try
		{
			std::ifstream in(p, std::ios::binary);
			IMAGE_DOS_HEADER dos{};
			if (!in.read(reinterpret_cast<char*>(&dos), sizeof(dos)) || dos.e_magic != IMAGE_DOS_SIGNATURE || dos.e_lfanew <= 0)
				return false;
			in.seekg(dos.e_lfanew);
			DWORD sig = 0;
			IMAGE_FILE_HEADER fh{};
			if (!in.read(reinterpret_cast<char*>(&sig), sizeof(sig)) || sig != IMAGE_NT_SIGNATURE ||
				!in.read(reinterpret_cast<char*>(&fh), sizeof(fh)))
				return false;
			return fh.Machine == IMAGE_FILE_MACHINE_AMD64 && (fh.Characteristics & 0x2000u) != 0 /* IMAGE_FILE_DLL */;
		}
		catch (...)
		{
			return false;
		}
	}

	std::string QueryFileSha256(const std::filesystem::path& p) noexcept
	{
		try
		{
			std::ifstream in(p, std::ios::binary);
			if (!in.is_open())
				return "unknown";
			sha256_util::Hasher hasher;
			std::array<char, 65536> buf{};
			while (in.read(buf.data(), static_cast<std::streamsize>(buf.size())) || in.gcount() > 0)
			{
				if (!hasher.Update(buf.data(), static_cast<size_t>(in.gcount())))
					return "unknown";
				if (in.eof())
					break;
			}
			if (in.bad())
				return "unknown";
			sha256_util::Digest digest{};
			if (!hasher.Finish(digest))
				return "unknown";
			return sha256_util::LowerHex(digest);
		}
		catch (...)
		{
			return "unknown";
		}
	}

	std::string QueryFileVersionString(const std::filesystem::path& p) noexcept
	{
		const HMODULE mod = LoadLibraryExW(p.wstring().c_str(), nullptr, LOAD_LIBRARY_AS_DATAFILE | LOAD_LIBRARY_AS_IMAGE_RESOURCE);
		if (!mod)
			return "unknown";
		std::string ver = PeVersion::QueryModuleFileVersionString(mod);
		FreeLibrary(mod);
		return ver;
	}

	HRESULT APIENTRY HookGetCaps(void* adapter, const GetCapsArgs* args)
	{
		const auto orig = gOrigGetCaps.load(std::memory_order_acquire);
		if (!orig)
			return E_FAIL;

		const HRESULT hr = orig(adapter, args);
		if (SUCCEEDED(hr) && args && args->data &&
			AmdLinAlgUnlockPolicy::ShouldOverrideLinAlgTierCap(args->type, args->size, *static_cast<UINT*>(args->data)))
		{
			*static_cast<UINT*>(args->data) = AmdLinAlgUnlockPolicy::kLinearAlgebraTier1_0;
			if (!gTierPromotedLogged.test_and_set(std::memory_order_acq_rel))
				Log::Info("AmdLinAlgUnlock: promoted D3D12 LinAlg tier 0 -> 1.0");
		}
		return hr;
	}

	// D3D12DDIARG_OPENADAPTER::pAdapterFuncs (4th pointer field) holds the adapter function table; GetCaps is entry [4].
	HRESULT APIENTRY HookOpenAdapter12(void* args)
	{
		const auto orig = gOrigOpenAdapter12.load(std::memory_order_acquire);
		if (!orig)
			return E_FAIL;

		const HRESULT hr = orig(args);
		if (SUCCEEDED(hr) && args)
		{
			void** functions = *reinterpret_cast<void***>(static_cast<BYTE*>(args) + 3 * sizeof(void*));
			if (functions && functions[4] && functions[4] != reinterpret_cast<void*>(&HookGetCaps))
			{
				std::lock_guard lock(CapsHookMutex());
				if (functions[4] && functions[4] != reinterpret_cast<void*>(&HookGetCaps))
				{
					gOrigGetCaps.store(reinterpret_cast<GetCapsFn>(functions[4]), std::memory_order_release);
					DWORD oldProtect = 0;
					if (VirtualProtect(&functions[4], sizeof(void*), PAGE_READWRITE, &oldProtect))
					{
						functions[4] = reinterpret_cast<void*>(&HookGetCaps);
						VirtualProtect(&functions[4], sizeof(void*), oldProtect, &oldProtect);
					}
				}
			}
		}
		return hr;
	}

	// Patches the PE export table entry for OpenAdapter12 in-place (no thread suspension required).
	// Stores the original function pointer into gOrigOpenAdapter12 BEFORE modifying the export RVA.
	bool PatchOpenAdapter12Export(HMODULE module) noexcept
	{
		if (!module)
			return false;

		auto* base = reinterpret_cast<BYTE*>(module);
		const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
		if (dos->e_magic != IMAGE_DOS_SIGNATURE || dos->e_lfanew <= 0)
			return false;

		const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
		if (nt->Signature != IMAGE_NT_SIGNATURE)
			return false;

		const auto& dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXPORT];
		if (!dir.VirtualAddress || !dir.Size)
			return false;

		const auto* exports = reinterpret_cast<const IMAGE_EXPORT_DIRECTORY*>(base + dir.VirtualAddress);
		const auto* names = reinterpret_cast<const DWORD*>(base + exports->AddressOfNames);
		const auto* ordinals = reinterpret_cast<const WORD*>(base + exports->AddressOfNameOrdinals);
		auto* functions = reinterpret_cast<DWORD*>(base + exports->AddressOfFunctions);

		for (DWORD i = 0; i < exports->NumberOfNames; ++i)
		{
			const char* exportName = reinterpret_cast<const char*>(base + names[i]);
			if (std::strcmp(exportName, "OpenAdapter12") != 0)
				continue;

			const WORD ordinal = ordinals[i];
			if (ordinal >= exports->NumberOfFunctions)
				return false;

			// Allocate a 12-byte absolute-jump stub within +2 GB of the module (export RVAs are 32-bit).
			BYTE* stub = nullptr;
			for (uint64_t offset = 0x10000ull; offset < 0x70000000ull && !stub; offset += 0x10000ull)
			{
				stub = static_cast<BYTE*>(VirtualAlloc(
					base + nt->OptionalHeader.SizeOfImage + offset,
					0x1000u,
					MEM_COMMIT | MEM_RESERVE,
					PAGE_EXECUTE_READWRITE));
			}
			if (!stub)
				return false;

			void* hookAddr = reinterpret_cast<void*>(&HookOpenAdapter12);
			stub[0] = 0x48;
			stub[1] = 0xB8;
			std::memcpy(stub + 2, &hookAddr, sizeof(void*));
			stub[10] = 0xFF;
			stub[11] = 0xE0;
			FlushInstructionCache(GetCurrentProcess(), stub, 12u);

			const auto origFn = reinterpret_cast<OpenAdapter12Fn>(base + functions[ordinal]);
			gOrigOpenAdapter12.store(origFn, std::memory_order_release);

			DWORD oldProtect = 0;
			if (!VirtualProtect(&functions[ordinal], sizeof(DWORD), PAGE_READWRITE, &oldProtect))
				return false;
			functions[ordinal] = static_cast<DWORD>(stub - base);
			VirtualProtect(&functions[ordinal], sizeof(DWORD), oldProtect, &oldProtect);
			return true;
		}
		return false;
	}

	HMODULE WINAPI HookLoadLibraryExW(LPCWSTR path, HANDLE file, DWORD flags)
	{
		const auto orig = gOrigLoadLibraryExW.load(std::memory_order_acquire);
		if (!orig)
			return nullptr;

		constexpr DWORD kNotCode =
			LOAD_LIBRARY_AS_DATAFILE | LOAD_LIBRARY_AS_DATAFILE_EXCLUSIVE | LOAD_LIBRARY_AS_IMAGE_RESOURCE;
		static thread_local bool tInside = false;

		if (!tInside && path && !(flags & kNotCode) &&
			gRedirectActive.load(std::memory_order_acquire) &&
			AmdLinAlgUnlockPolicy::IsInstalledAmdUmdPath(path))
		{
			tInside = true;
			SetEnvironmentVariableW(L"AMD_LINALG_UNLOCK", L"1");
			const std::wstring& target = TargetAmdxcPath();
			if (!gRedirectLogged.test_and_set(std::memory_order_acq_rel))
			{
				Log::Info("AmdLinAlgUnlock: redirecting {} -> {}",
					Log::PathToUtf8(std::filesystem::path(path)),
					Log::PathToUtf8(std::filesystem::path(target)));
			}

			// Call origLoadLibraryExW first, then patch OpenAdapter12 export entry once after it returns.
			const HMODULE loaded = orig(target.c_str(), file, flags);
			if (loaded && !gOpenAdapterPatched.test_and_set(std::memory_order_acq_rel))
			{
				if (PatchOpenAdapter12Export(loaded))
				{
					Log::Info("AmdLinAlgUnlock: patched OpenAdapter12 export ({:p})",
						reinterpret_cast<void*>(gOrigOpenAdapter12.load(std::memory_order_acquire)));
				}
				else
				{
					Log::Warn("AmdLinAlgUnlock: failed to patch OpenAdapter12 export on redirected amdxc64.dll");
				}
			}
			tInside = false;
			return loaded;
		}

		std::wstring instead;
		if (const auto redirect = gRedirect.load(std::memory_order_acquire); redirect && path && !(flags & kNotCode) && !tInside)
		{
			tInside = true;
			instead = redirect(path);
			tInside = false;
		}
		HMODULE module = instead.empty() ? nullptr : orig(instead.c_str(), file, flags);
		if (!module)
			module = orig(path, file, flags);
		if (module && path && !(flags & kNotCode) && !tInside)
		{
			tInside = true;
			for (const auto& observer : gObservers)
				if (const auto obs = observer.load(std::memory_order_acquire))
					obs(path, module);
			tInside = false;
		}
		return module;
	}

	bool EnsureLoadLibraryHookLocked(std::string& why)
	{
		if (gLoadLibraryHookInstalled.load(std::memory_order_acquire))
			return true;

		if (const auto status = MH_Initialize(); status != MH_OK && status != MH_ERROR_ALREADY_INITIALIZED)
		{
			why = std::string("MinHook can't start: ") + MH_StatusToString(status);
			return false;
		}

		LPVOID target = nullptr;
		LoadLibraryExWFn orig = nullptr;
		if (const auto status = MH_CreateHookApiEx(
				L"kernelbase",
				"LoadLibraryExW",
				reinterpret_cast<LPVOID>(&HookLoadLibraryExW),
				reinterpret_cast<LPVOID*>(&orig),
				&target);
			status != MH_OK || !orig)
		{
			why = std::string("Can't hook LoadLibraryExW: ") + MH_StatusToString(status);
			return false;
		}

		gOrigLoadLibraryExW.store(orig, std::memory_order_release);
		if (const auto status = MH_EnableHook(target); status != MH_OK)
		{
			MH_RemoveHook(target);
			gOrigLoadLibraryExW.store(nullptr, std::memory_order_release);
			why = std::string("Can't enable the LoadLibraryExW hook: ") + MH_StatusToString(status);
			return false;
		}

		gLoadLibraryHookInstalled.store(true, std::memory_order_release);
		return true;
	}
} // namespace

void AmdLinAlgUnlock::Start(const char* caller)
{
	static std::once_flag sStartOnce;
	std::call_once(sStartOnce, [caller]() {
		// Process-wide guard in case two copies of this DLL are ever loaded in the same process.
		const std::wstring guardName = L"Local\\XeFgAmdLinAlgUnlockGuard_" + std::to_wstring(GetCurrentProcessId());
		HANDLE guardMutex = CreateMutexW(nullptr, FALSE, guardName.c_str());
		if (guardMutex && GetLastError() == ERROR_ALREADY_EXISTS)
		{
			CloseHandle(guardMutex);
			return;
		}

		const std::filesystem::path selfPath = ThisModulePath();
		const std::filesystem::path dllDir = selfPath.parent_path();
		const std::filesystem::path exeDir = ExeDirPath();
		const std::filesystem::path statePath = selfPath.empty()
			? std::filesystem::path()
			: std::filesystem::path(selfPath).replace_extension(L".linalg_unlock.state");

		wchar_t envBuf[32]{};
		const DWORD envLen = GetEnvironmentVariableW(
			L"XEFG_AMD_LINALG_UNLOCK", envBuf, static_cast<DWORD>(std::size(envBuf)));
		const std::wstring_view envView = (envLen > 0 && envLen < std::size(envBuf))
			? std::wstring_view(envBuf, envLen)
			: std::wstring_view();
		const auto envCtrl = AmdLinAlgUnlockPolicy::ParseEnvControl(envView);

		const std::filesystem::path standaloneAsi = DetectStandaloneAsi(dllDir, exeDir);
		const std::filesystem::path targetDll = FindTargetAmdxc64(dllDir, exeDir);

		const auto stored = statePath.empty()
			? AmdLinAlgUnlockPolicy::SessionLatchState{}
			: ReadStateFile(statePath);
		const bool prevUnclean = Log::PreviousSessionUnclean();

		AmdLinAlgUnlockPolicy::SessionLatchState nextState{};
		auto decision = AmdLinAlgUnlockPolicy::EvaluateUnlockPolicy(
			!standaloneAsi.empty(),
			!targetDll.empty(),
			envCtrl,
			stored,
			prevUnclean,
			nextState);

		// RDNA 3 only, x64 file signed by AMD; checked once a target file exists, before anything is hooked
		std::string archSummary;
		std::string signer;
		if (decision == AmdLinAlgUnlockPolicy::UnlockDecision::Proceed ||
			decision == AmdLinAlgUnlockPolicy::UnlockDecision::ForceOverride)
		{
			AmdLinAlgUnlockPolicy::TargetChecks checks{};
			ProbeAmdArchitectures(checks, archSummary);
			checks.x64 = IsX64Image(targetDll);
			uint32_t trust = 0u;
			checks.amdSigned = XeFG::QueryFileAuthenticodeSigner(targetDll, signer, trust) &&
				AmdLinAlgUnlockPolicy::IsAmdSigner(signer);
			if (const auto targetDecision = AmdLinAlgUnlockPolicy::CheckTarget(checks);
				targetDecision != AmdLinAlgUnlockPolicy::UnlockDecision::Proceed)
			{
				decision = targetDecision;
				nextState.armed = false;
			}
		}

		const bool stateChanged = (stored.armed != nextState.armed) || (stored.uncleanStreak != nextState.uncleanStreak);
		if (!statePath.empty() && stateChanged)
			WriteStateFile(statePath, nextState);

		switch (decision)
		{
		case AmdLinAlgUnlockPolicy::UnlockDecision::DisabledByEnv:
			Log::Info("AmdLinAlgUnlock ({}): disabled by XEFG_AMD_LINALG_UNLOCK", caller ? caller : "early");
			return;
		case AmdLinAlgUnlockPolicy::UnlockDecision::YieldToStandaloneAsi:
			Log::Info("AmdLinAlgUnlock ({}): yielding to standalone AmdLinAlgUnlock.asi ({})",
				caller ? caller : "early", Log::PathToUtf8(standaloneAsi));
			return;
		case AmdLinAlgUnlockPolicy::UnlockDecision::MissingTargetDll:
			return;
		case AmdLinAlgUnlockPolicy::UnlockDecision::NotRdna3:
			Log::Info("AmdLinAlgUnlock ({}): not used, needs an RDNA 3 GPU and no RDNA 4 ({}); {} left alone",
				caller ? caller : "early", archSummary, Log::PathToUtf8(targetDll));
			return;
		case AmdLinAlgUnlockPolicy::UnlockDecision::BadTargetDll:
			Log::Warn("AmdLinAlgUnlock ({}): {} is not an x64 DLL signed by AMD (signer='{}'), not loading it",
				caller ? caller : "early", Log::PathToUtf8(targetDll), signer);
			return;
		case AmdLinAlgUnlockPolicy::UnlockDecision::LatchedOff:
			Log::Warn("AmdLinAlgUnlock ({}): auto-disabled after {} consecutive unclean sessions "
				"(delete {} or set XEFG_AMD_LINALG_UNLOCK=force to re-enable)",
				caller ? caller : "early",
				nextState.uncleanStreak,
				Log::PathToUtf8(statePath));
			return;
		case AmdLinAlgUnlockPolicy::UnlockDecision::ForceOverride:
			Log::Warn("AmdLinAlgUnlock ({}): overriding unclean-session latch (streak={}) via XEFG_AMD_LINALG_UNLOCK=force",
				caller ? caller : "early", nextState.uncleanStreak);
			break;
		case AmdLinAlgUnlockPolicy::UnlockDecision::Proceed:
			break;
		}

		std::lock_guard lock(HookInstallMutex());
		TargetAmdxcPath() = targetDll.wstring();
		std::string why;
		if (!EnsureLoadLibraryHookLocked(why))
		{
			Log::Error("AmdLinAlgUnlock ({}): {}", caller ? caller : "early", why);
			if (!statePath.empty())
				WriteStateFile(statePath, { nextState.uncleanStreak, false });
			return;
		}

		const std::string targetVersion = QueryFileVersionString(targetDll);
		const std::string targetSha256 = QueryFileSha256(targetDll);

		gRedirectActive.store(true, std::memory_order_release);
		Log::Info("AmdLinAlgUnlock ({}): armed, redirecting DriverStore amdxc64.dll -> {} (unclean_streak={}, gpus={}, signer='{}', version={}, sha256={})",
			caller ? caller : "early", Log::PathToUtf8(targetDll), nextState.uncleanStreak, archSummary, signer, targetVersion, targetSha256);
	});
}

bool AmdLinAlgUnlock::RegisterLoadLibraryObserver(LoadLibraryObserver observer, std::string& why)
{
	std::lock_guard lock(HookInstallMutex());
	bool there = false;
	for (const auto& o : gObservers)
		there |= o.load(std::memory_order_relaxed) == observer;
	for (auto& o : gObservers)
		if (!there && !o.load(std::memory_order_relaxed))
		{
			o.store(observer, std::memory_order_release);
			there = true;
		}
	if (!there)
	{
		why = "Too many LoadLibraryExW observers";
		return false;
	}
	return EnsureLoadLibraryHookLocked(why);
}

bool AmdLinAlgUnlock::SetLoadLibraryRedirect(LoadLibraryRedirect redirect, std::string& why)
{
	std::lock_guard lock(HookInstallMutex());
	gRedirect.store(redirect, std::memory_order_release);
	return EnsureLoadLibraryHookLocked(why);
}
