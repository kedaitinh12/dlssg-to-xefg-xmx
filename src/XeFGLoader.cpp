#include "XeFG.h"
#include "XeFGLoaderPolicy.h"
#include "InterpolationTimePolicy.h"
#include "Log.h"
#include "PeVersion.h"
#include "Util.h"
#include "WhyNotLoaded.h"

#include <Psapi.h>
#include <wintrust.h>
#include <softpub.h>
#include <wincrypt.h>

#include <array>
#include <atomic>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

namespace
{
	constexpr wchar_t XeFGDllName[] = L"libxess_fg.dll";

	std::mutex gDiagnosticMutex;
	std::string gLoadDiagnostic;

	void SetLoadDiagnostic(std::string msg)
	{
		std::scoped_lock lock(gDiagnosticMutex);
		gLoadDiagnostic = std::move(msg);
	}

	bool AllowUntrustedXeFGDll() noexcept
	{
		wchar_t buf[16]{};
		const DWORD len = GetEnvironmentVariableW(L"XEFG_ALLOW_UNTRUSTED_XEFG_DLL", buf, static_cast<DWORD>(std::size(buf)));
		if (len == 0 || len >= std::size(buf))
			return false;
		return buf[0] == L'1' || _wcsicmp(buf, L"on") == 0 || _wcsicmp(buf, L"true") == 0 || _wcsicmp(buf, L"yes") == 0;
	}

	std::string WideToUtf8(const wchar_t* wide)
	{
		if (!wide || !wide[0])
			return {};
		const int needed = WideCharToMultiByte(CP_UTF8, 0, wide, -1, nullptr, 0, nullptr, nullptr);
		if (needed <= 1)
			return {};
		std::string out(static_cast<size_t>(needed - 1), '\0');
		WideCharToMultiByte(CP_UTF8, 0, wide, -1, out.data(), needed - 1, nullptr, nullptr);
		return out;
	}

	// Offline-safe Intel Authenticode check via dynamically loaded wintrust.dll + crypt32.dll
	// (zero static .lib link dependencies, never triggers network CRL/OCSP lookups).
	XeFGLoaderPolicy::SignatureStatus VerifyFileAuthenticode(const std::filesystem::path& path,
		std::string& signerOut, uint32_t& trustStatusOut)
	{
		signerOut.clear();
		trustStatusOut = 0u;

		using WinVerifyTrustFn = LONG(WINAPI*)(HWND, GUID*, LPVOID);
		using CryptQueryObjectFn = BOOL(WINAPI*)(DWORD, const void*, DWORD, DWORD, DWORD, DWORD*, DWORD*, DWORD*, HCERTSTORE*, HCRYPTMSG*, const void**);
		using CryptMsgGetParamFn = BOOL(WINAPI*)(HCRYPTMSG, DWORD, DWORD, void*, DWORD*);
		using CertFindCertificateInStoreFn = PCCERT_CONTEXT(WINAPI*)(HCERTSTORE, DWORD, DWORD, DWORD, const void*, PCCERT_CONTEXT);
		using CertGetNameStringWFn = DWORD(WINAPI*)(PCCERT_CONTEXT, DWORD, DWORD, void*, LPWSTR, DWORD);
		using CertFreeCertificateContextFn = BOOL(WINAPI*)(PCCERT_CONTEXT);
		using CertCloseStoreFn = BOOL(WINAPI*)(HCERTSTORE, DWORD);
		using CryptMsgCloseFn = BOOL(WINAPI*)(HCRYPTMSG);

		struct ModGuard
		{
			HMODULE h{ nullptr };
			~ModGuard() { if (h) FreeLibrary(h); }
		};

		ModGuard wintrust{ LoadLibraryW(L"wintrust.dll") };
		if (!wintrust.h)
			return XeFGLoaderPolicy::SignatureStatus::VerifierUnavailable;
		const auto winVerifyTrust = reinterpret_cast<WinVerifyTrustFn>(GetProcAddress(wintrust.h, "WinVerifyTrust"));
		if (!winVerifyTrust)
			return XeFGLoaderPolicy::SignatureStatus::VerifierUnavailable;

		const std::wstring wpath = path.wstring();
		WINTRUST_FILE_INFO fileInfo{};
		fileInfo.cbStruct = sizeof(fileInfo);
		fileInfo.pcwszFilePath = wpath.c_str();

		WINTRUST_DATA wtd{};
		wtd.cbStruct = sizeof(wtd);
		wtd.dwUIChoice = WTD_UI_NONE;
		wtd.fdwRevocationChecks = WTD_REVOKE_NONE;
		wtd.dwUnionChoice = WTD_CHOICE_FILE;
		wtd.pFile = &fileInfo;
		wtd.dwStateAction = WTD_STATEACTION_VERIFY;
		wtd.dwProvFlags = WTD_REVOCATION_CHECK_NONE | WTD_CACHE_ONLY_URL_RETRIEVAL;

		GUID policyGuid = WINTRUST_ACTION_GENERIC_VERIFY_V2;
		const LONG status = winVerifyTrust(static_cast<HWND>(INVALID_HANDLE_VALUE), &policyGuid, &wtd);
		trustStatusOut = static_cast<uint32_t>(status);

		wtd.dwStateAction = WTD_STATEACTION_CLOSE;
		(void)winVerifyTrust(static_cast<HWND>(INVALID_HANDLE_VALUE), &policyGuid, &wtd);

		// Extract embedded Authenticode signer common name via crypt32.dll
		ModGuard crypt32{ LoadLibraryW(L"crypt32.dll") };
		if (crypt32.h)
		{
			const auto cryptQueryObject = reinterpret_cast<CryptQueryObjectFn>(GetProcAddress(crypt32.h, "CryptQueryObject"));
			const auto cryptMsgGetParam = reinterpret_cast<CryptMsgGetParamFn>(GetProcAddress(crypt32.h, "CryptMsgGetParam"));
			const auto certFind = reinterpret_cast<CertFindCertificateInStoreFn>(GetProcAddress(crypt32.h, "CertFindCertificateInStore"));
			const auto certGetName = reinterpret_cast<CertGetNameStringWFn>(GetProcAddress(crypt32.h, "CertGetNameStringW"));
			const auto certFree = reinterpret_cast<CertFreeCertificateContextFn>(GetProcAddress(crypt32.h, "CertFreeCertificateContext"));
			const auto certClose = reinterpret_cast<CertCloseStoreFn>(GetProcAddress(crypt32.h, "CertCloseStore"));
			const auto msgClose = reinterpret_cast<CryptMsgCloseFn>(GetProcAddress(crypt32.h, "CryptMsgClose"));

			if (cryptQueryObject && cryptMsgGetParam && certFind && certGetName && certFree && certClose && msgClose)
			{
				DWORD encoding = 0, contentType = 0, formatType = 0;
				HCERTSTORE store = nullptr;
				HCRYPTMSG msg = nullptr;
				if (cryptQueryObject(CERT_QUERY_OBJECT_FILE, wpath.c_str(),
						CERT_QUERY_CONTENT_FLAG_PKCS7_SIGNED_EMBED, CERT_QUERY_FORMAT_FLAG_BINARY,
						0, &encoding, &contentType, &formatType, &store, &msg, nullptr))
				{
					DWORD signerSize = 0;
					if (msg && store && cryptMsgGetParam(msg, CMSG_SIGNER_INFO_PARAM, 0, nullptr, &signerSize) && signerSize > 0)
					{
						std::vector<uint8_t> signerBuf(signerSize);
						if (cryptMsgGetParam(msg, CMSG_SIGNER_INFO_PARAM, 0, signerBuf.data(), &signerSize))
						{
							const auto* signerInfo = reinterpret_cast<const CMSG_SIGNER_INFO*>(signerBuf.data());
							CERT_INFO certInfo{};
							certInfo.Issuer = signerInfo->Issuer;
							certInfo.SerialNumber = signerInfo->SerialNumber;
							if (PCCERT_CONTEXT certCtx = certFind(store, X509_ASN_ENCODING | PKCS_7_ASN_ENCODING,
									0, CERT_FIND_SUBJECT_CERT, &certInfo, nullptr))
							{
								wchar_t nameBuf[256]{};
								if (certGetName(certCtx, CERT_NAME_SIMPLE_DISPLAY_TYPE, 0, nullptr,
										nameBuf, static_cast<DWORD>(std::size(nameBuf))) > 1)
								{
									signerOut = WideToUtf8(nameBuf);
								}
								certFree(certCtx);
							}
						}
					}
					if (store) certClose(store, 0);
					if (msg) msgClose(msg);
				}
			}
		}

		return XeFGLoaderPolicy::ClassifyTrustResult(trustStatusOut, signerOut);
	}

	bool PreflightCandidate(const std::filesystem::path& path, std::string& lastDiagnostic)
	{
		// 1. Read PE header (first 4 KB) without executing the DLL
		std::array<uint8_t, 4096> hdr{};
		size_t hdrBytes = 0;
		{
			std::ifstream f(path, std::ios::binary);
			if (f.is_open())
			{
				f.read(reinterpret_cast<char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
				hdrBytes = static_cast<size_t>(f.gcount());
			}
		}
		uint16_t machine = 0;
		const bool peOk = XeFGLoaderPolicy::ParsePeMachine(hdr.data(), hdrBytes, machine);

		// 2. Read PE FileVersion as a data file (never executes DllMain)
		PeVersion::FileVersion ver{};
		bool hasVersion = false;
		if (peOk && machine == XeFGLoaderPolicy::kPeMachineAmd64)
		{
			if (HMODULE dataMod = LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_AS_DATAFILE | LOAD_LIBRARY_AS_IMAGE_RESOURCE))
			{
				hasVersion = PeVersion::QueryModuleFileVersion(dataMod, ver);
				FreeLibrary(dataMod);
			}
		}

		// 3. Offline Authenticode check (Intel publisher)
		std::string signer;
		uint32_t trustStatus = 0;
		const auto sig = (peOk && machine == XeFGLoaderPolicy::kPeMachineAmd64)
			? VerifyFileAuthenticode(path, signer, trustStatus)
			: XeFGLoaderPolicy::SignatureStatus::Unsigned;

		const auto decision = XeFGLoaderPolicy::EvaluatePreflight(
			peOk, machine, hasVersion, ver, sig, signer, AllowUntrustedXeFGDll());

		const std::string pathUtf8 = Log::PathToUtf8(path);
		if (decision.outcome == XeFGLoaderPolicy::PreflightOutcome::Allow)
		{
			Log::Info("Preflight OK: {} (version={}, signer='{}')",
				pathUtf8, hasVersion ? PeVersion::Format(ver) : "unknown", signer);
			return true;
		}
		if (decision.outcome == XeFGLoaderPolicy::PreflightOutcome::AllowWithWarning)
		{
			Log::Warn("Preflight warning for {} ({}, trust={:#x}): {}",
				pathUtf8, decision.reason, trustStatus, decision.diagnostic);
			return true;
		}

		Log::Warn("Rejected {} before load ({}, trust={:#x}): {}",
			pathUtf8, decision.reason, trustStatus, decision.diagnostic);
		lastDiagnostic = decision.diagnostic;
		return false;
	}

	// Every libxess_fg.dll in the process, the game and Streamline plugins can bring their own copies
	std::vector<HMODULE> LoadedXeFGModules()
	{
		std::vector<HMODULE> modules(1024);
		DWORD needed = 0;

		if (!EnumProcessModules(GetCurrentProcess(), modules.data(), (DWORD)(modules.size() * sizeof(HMODULE)), &needed))
			return {};

		modules.resize(std::min<size_t>(modules.size(), needed / sizeof(HMODULE)));
		HMODULE selfMod = nullptr;
		GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
			reinterpret_cast<LPCWSTR>(&LoadedXeFGModules), &selfMod);
		std::erase_if(modules,
			[selfMod](HMODULE m) {
				return m == selfMod || _wcsicmp(ModulePath(m).filename().c_str(), XeFGDllName) != 0;
			});

		return modules;
	}

	bool ReuseBoundModule(HMODULE bound)
	{
		HMODULE pinned = nullptr;
		GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, reinterpret_cast<LPCWSTR>(bound), &pinned);
		const std::string ver = PeVersion::QueryModuleFileVersionString(bound);
		Log::Info("xefg_loader \"reuse_bound\":\"{}\"", ver.empty() ? "unknown" : ver);
		SetLoadDiagnostic({});
		return true;
	}

	bool TryModule(HMODULE module)
	{
		Log::Info("Trying {} (PE FileVersion={})", Log::PathToUtf8(ModulePath(module)), PeVersion::QueryModuleFileVersionString(module));

		if (XeFG::BindOrMatch(module))
			return true;

		if (HMODULE bound = XeFG::Module(); bound && bound != module)
			return false;

		Log::Warn("Incompatible libxess_fg.dll");
		return false;
	}

	// OptiScaler keeps libxess_fg.dll in its own folder, while this dll sits in custom\<name>\dlssg below it. Look
	// next to this dll first, then up to three folders up to cover the OptiScaler install layout
	std::vector<std::filesystem::path> CandidatePaths()
	{
		auto here = ThisModulePath();
		std::vector<std::filesystem::path> paths{ here.replace_filename(XeFGDllName) };

		auto directory = here.parent_path();
		for (int i = 0; i < 3 && directory.has_parent_path(); i++)
		{
			directory = directory.parent_path();
			paths.push_back(directory / XeFGDllName);
		}

		return paths;
	}

	bool Search()
	{
		if (HMODULE bound = XeFG::Module())
			return ReuseBoundModule(bound);

		std::string lastDiagnostic;
		const auto candidates = CandidatePaths();

		// Warn if multiple copies exist in the search hierarchy (common source of version mismatch)
		size_t existingCount = 0;
		for (const auto& path : candidates)
		{
			std::error_code ec;
			if (std::filesystem::exists(path, ec))
				++existingCount;
		}
		if (existingCount > 1u)
		{
			Log::Warn("Found {} copies of libxess_fg.dll in search folders; keep only one copy (>= 1.3.1) beside the mod or OptiScaler to avoid mismatches",
				existingCount);
		}

		// The port rewrites the model catalog and the program decoder, so it has to run before the library's first
		// context. A game's own libxess_fg.dll is usually loaded and initialized at startup, and OptiScaler can keep
		// a separate copy in its root that it initializes itself. The copies the install layout points at are tried
		// first, loaded or not, so the one that actually ends up driving XeFG is the one that gets patched
		const auto selfPath = ThisModulePath();
		for (const auto& path : candidates)
		{
			std::error_code ec;
			if (!std::filesystem::exists(path, ec))
				continue;
			if (!selfPath.empty() && std::filesystem::equivalent(path, selfPath, ec))
				continue;

			if (!PreflightCandidate(path, lastDiagnostic))
				continue;

			HMODULE module = LoadLibraryExW(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);

			if (!module)
			{
				const DWORD error = GetLastError();
				Log::Warn("{} can't be loaded (win32 error {}): {}", Log::PathToUtf8(path), error, WhyNotLoaded::Text(error));
				lastDiagnostic = "libxess_fg.dll could not be loaded (missing dependency or corrupted DLL). Re-copy the official Intel libxess_fg.dll (>= 1.3.1).";
				continue;
			}

			if (TryModule(module))
			{
				SetLoadDiagnostic({});
				return true;
			}

			if (HMODULE bound = XeFG::Module(); bound && bound != module)
			{
				FreeLibrary(module);
				return ReuseBoundModule(bound);
			}

			lastDiagnostic = "Found libxess_fg.dll (" + PeVersion::QueryModuleFileVersionString(module) +
				") but its internal API was not recognized. Update to XeSS SDK 3.0.2+ (libxess_fg.dll >= 1.3.1).";
			FreeLibrary(module);
		}

		Log::Info("No compatible libxess_fg.dll next to this dll or in its parent folders, trying the loaded copies");

		for (HMODULE module : LoadedXeFGModules())
		{
			const auto modPath = ModulePath(module);
			if (!modPath.empty() && !PreflightCandidate(modPath, lastDiagnostic))
				continue;

			if (!TryModule(module))
				continue;

			// Keeps it loaded even if its owner unloads it
			HMODULE pinned = nullptr;
			GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, reinterpret_cast<LPCWSTR>(module), &pinned);

			SetLoadDiagnostic({});
			return true;
		}

		if (lastDiagnostic.empty())
		{
			lastDiagnostic = "No libxess_fg.dll found beside this dll or in parent folders. "
				"Copy official Intel libxess_fg.dll (>= 1.3.1 from XeSS SDK 3.0.2+) next to the mod or OptiScaler (keep only one copy).";
		}
		SetLoadDiagnostic(lastDiagnostic);
		Log::Error("{}", lastDiagnostic);
		return false;
	}
} // namespace

static std::atomic<XeFG::LoadState> state = XeFG::LoadState::NotTried;

bool XeFG::ProbeInterpolationTime() noexcept try
{
	if (Module())
		return SupportsInterpolationTime();
	if (State() != LoadState::NotTried)
		return SupportsInterpolationTime();

	// Load() caches failures and may patch the live DLL. Keep the offline result
	// separate, even when no candidate exists at the time of the first query.
	static xefg_time::OfflineProbe offline;
	const bool supported = offline.Query([] {
		const auto self = ThisModulePath();
		std::string diagnostic;
		for (const auto& path : CandidatePaths())
		{
			std::error_code ec;
			if (!std::filesystem::exists(path, ec) ||
				(!self.empty() && std::filesystem::equivalent(path, self, ec)) ||
				!PreflightCandidate(path, diagnostic))
				continue;

			struct ImageGuard
			{
				HMODULE handle;
				~ImageGuard() { if (handle) FreeLibrary(handle); }
			} image{ LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_AS_IMAGE_RESOURCE) };
			if (!image.handle)
				return false;
			// Strip the image-resource tag for parsing only. FreeLibrary needs the original handle.
			const auto raw = reinterpret_cast<uintptr_t>(image.handle);
			return ImageSupportsInterpolationTime(reinterpret_cast<HMODULE>(raw & ~uintptr_t{3}));
		}
		return false;
	});
	return Module() ? SupportsInterpolationTime() : supported;
}
catch (...)
{
	// A wait or synchronization failure cannot escape the NGX capability query.
	return SupportsInterpolationTime();
}

bool XeFG::Load()
{
	static const bool loaded = []
		{
			const bool found = Search();
			state = found ? LoadState::Loaded : LoadState::Failed;
			return found;
		}();

	return loaded;
}

XeFG::LoadState XeFG::State() { return state; }

std::string XeFG::LoadDiagnostic()
{
	std::scoped_lock lock(gDiagnosticMutex);
	return gLoadDiagnostic;
}

bool XeFG::QueryFileAuthenticodeSigner(const std::filesystem::path& path, std::string& signer, uint32_t& trustStatus) noexcept
{
	try
	{
		return VerifyFileAuthenticode(path, signer, trustStatus) != XeFGLoaderPolicy::SignatureStatus::VerifierUnavailable;
	}
	catch (...)
	{
		return false;
	}
}

bool XeFG::VerifyModuleIntelAuthenticode(HMODULE module) noexcept
{
	if (!module)
		return false;
	if (AllowUntrustedXeFGDll())
		return true;
	try
	{
		const auto path = ModulePath(module);
		if (path.empty())
			return false;
		std::string signer;
		uint32_t trustStatus = 0;
		const auto sig = VerifyFileAuthenticode(path, signer, trustStatus);
		if (sig == XeFGLoaderPolicy::SignatureStatus::ValidIntel ||
			sig == XeFGLoaderPolicy::SignatureStatus::VerifierUnavailable)
		{
			return true;
		}
		Log::Warn("xefg_host Authenticode check rejected {} (signer='{}', trust={:#x})",
			Log::PathToUtf8(path), signer, trustStatus);
		return false;
	}
	catch (...)
	{
		return false;
	}
}
