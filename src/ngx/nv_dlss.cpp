// SPDX-License-Identifier: GPL-3.0-or-later

#include "nv_dlss.h"

#include "../PeVersion.h"
#include "../XeFG.h"

#include <MinHook.h>

#include <atomic>
#include <cwchar>
#include <cwctype>
#include <mutex>

#include <intrin.h>

namespace
{
	using dlss_sr::Kind;
	using Handle = dlss_sr::NVSDK_NGX_Handle;
	using Feature = dlss_sr::NVSDK_NGX_Feature;

	constexpr size_t kRoute = 0u, kRoute11 = dlss_sr::kD3D11Routes;
	constexpr const wchar_t* kNames[2] = { L"nvngx_dlss.dll", L"nvngx_dlssd.dll" };

	std::mutex gMutex; // everything below that isn't atomic. Never held in a call to anything of the game's or NVIDIA's
	std::filesystem::path gFolder;
	std::atomic<NvDlss::LogFn> gLog{ nullptr };
	NvDlss::Choice gChoice;
	std::atomic<bool> gOn{ false }, gAnySigner{ false }, gRuntime{ false };
	std::string gProblem;

	struct Own // the player's dll
	{
		bool looked = false, usable = false;
		std::filesystem::path path;
		PeVersion::FileVersion version;
	};
	Own gOwn[2];
	NvDlss::Dll gDlls[2];

	void Say(bool warning, const std::string& text) noexcept
	{
		if (const auto log = gLog.load(std::memory_order_acquire))
			log(warning, text);
	}
	void SayWide(const wchar_t* text) noexcept // dlss_sr's lines are plain ASCII
	{
		std::string narrow;
		for (; text && *text; ++text)
			narrow += *text < 128 ? static_cast<char>(*text) : '?';
		Say(false, narrow);
	}

	const wchar_t* NameOf(const wchar_t* path) noexcept
	{
		const wchar_t* name = path;
		for (const wchar_t* p = path; *p; ++p)
			if (*p == L'\\' || *p == L'/')
				name = p + 1;
		return name;
	}

	bool VersionOf(const std::filesystem::path& file, PeVersion::FileVersion& version) noexcept
	{
		const HMODULE data = LoadLibraryExW(file.c_str(), nullptr, LOAD_LIBRARY_AS_DATAFILE | LOAD_LIBRARY_AS_IMAGE_RESOURCE);
		if (!data)
			return false;
		const bool found = PeVersion::QueryModuleFileVersion(data, version);
		FreeLibrary(data);
		return found;
	}

	bool Newer(const PeVersion::FileVersion& a, const PeVersion::FileVersion& b) noexcept
	{
		const auto number = [](const PeVersion::FileVersion& v) {
			return static_cast<uint64_t>(v.major) << 48 | static_cast<uint64_t>(v.minor) << 32 | static_cast<uint64_t>(v.build) << 16 | v.revision;
		};
		return number(a) > number(b);
	}

	// With gMutex held. NVIDIA's runtime checks the signature of what it was going to load, so the player's is held to the same
	const Own& LookLocked(int kind)
	{
		Own& own = gOwn[kind];
		if (own.looked)
			return own;
		own.looked = true;
		std::error_code error;
		own.path = gFolder / kNames[kind];
		if (gFolder.empty() || !std::filesystem::is_regular_file(own.path, error))
			return own;
		std::string signer;
		uint32_t trust = 0u;
		if (!VersionOf(own.path, own.version))
			gDlls[kind].why = "it has no version";
		else if (!gAnySigner.load(std::memory_order_acquire) &&
			(!XeFG::QueryFileAuthenticodeSigner(own.path, signer, trust) || trust != 0u || signer.find("NVIDIA") == std::string::npos))
			gDlls[kind].why = "it isn't signed by NVIDIA";
		else
			own.usable = true;
		gDlls[kind].own = PeVersion::Format(own.version);
		return own;
	}

	// ---- NVIDIA's runtime

	using Create12 = dlss_sr::CreateFn;
	using Create11 = dlss_sr::D3D11CreateFn;
	using CreateVk = dlss_sr::VkCreateFn;
	using CreateVk1 = dlss_sr::VkCreate1Fn;
	using Release = dlss_sr::ReleaseFn;
	using Evaluate = NGXResult(__cdecl*)(void* recording, const Handle*, const NGXParameter*, void* progress);

	std::atomic<Create12> gCreate12{ nullptr };
	std::atomic<Create11> gCreate11{ nullptr };
	std::atomic<CreateVk> gCreateVk{ nullptr };
	std::atomic<CreateVk1> gCreateVk1{ nullptr };
	std::atomic<Evaluate> gEvaluate12{ nullptr }, gEvaluate11{ nullptr }, gEvaluateVk{ nullptr };
	std::atomic<Release> gRelease12{ nullptr }, gRelease11{ nullptr }, gReleaseVk{ nullptr };

	dlss_sr::CreateCall Call12(ID3D12GraphicsCommandList* list) noexcept
	{
		dlss_sr::CreateCall c{};
		c.api = dlss_sr::CreateApi::eD3D12;
		c.d3d12 = gCreate12.load(std::memory_order_acquire);
		c.command = list;
		return c;
	}
	dlss_sr::CreateCall Call11(ID3D11DeviceContext* context) noexcept
	{
		dlss_sr::CreateCall c{};
		c.api = dlss_sr::CreateApi::eD3D11;
		c.d3d11 = gCreate11.load(std::memory_order_acquire);
		c.command = context;
		return c;
	}
	dlss_sr::CreateCall CallVk(void* commands, void* device) noexcept
	{
		dlss_sr::CreateCall c{};
		c.api = device ? dlss_sr::CreateApi::eVulkan1 : dlss_sr::CreateApi::eVulkan;
		c.vulkan = gCreateVk.load(std::memory_order_acquire);
		c.vulkan1 = gCreateVk1.load(std::memory_order_acquire);
		c.device = device;
		c.command = commands;
		return c;
	}

	NGXResult __cdecl OnCreate12(ID3D12GraphicsCommandList* list, Feature feature, const NGXParameter* parameters, Handle** handle)
	{
		return dlss_sr::Handles(feature) ? dlss_sr::Create(kRoute, Call12(list), feature, parameters, handle) :
			gCreate12.load(std::memory_order_acquire)(list, feature, parameters, handle);
	}
	NGXResult __cdecl OnCreate11(ID3D11DeviceContext* context, Feature feature, const NGXParameter* parameters, Handle** handle)
	{
		return dlss_sr::Handles(feature) ? dlss_sr::Create(kRoute11, Call11(context), feature, parameters, handle) :
			gCreate11.load(std::memory_order_acquire)(context, feature, parameters, handle);
	}
	NGXResult __cdecl OnCreateVk(void* commands, Feature feature, const NGXParameter* parameters, Handle** handle)
	{
		return dlss_sr::Handles(feature) ? dlss_sr::Create(kRoute, CallVk(commands, nullptr), feature, parameters, handle) :
			gCreateVk.load(std::memory_order_acquire)(commands, feature, parameters, handle);
	}
	NGXResult __cdecl OnCreateVk1(void* device, void* commands, Feature feature, const NGXParameter* parameters, Handle** handle)
	{
		return dlss_sr::Handles(feature) ? dlss_sr::Create(kRoute, CallVk(commands, device), feature, parameters, handle) :
			gCreateVk1.load(std::memory_order_acquire)(device, commands, feature, parameters, handle);
	}

	NGXResult __cdecl OnEvaluate12(void* list, const Handle* handle, const NGXParameter* parameters, void* progress)
	{
		const Handle* const use = dlss_sr::Evaluate(kRoute, Call12(static_cast<ID3D12GraphicsCommandList*>(list)), gRelease12.load(std::memory_order_acquire), handle, parameters);
		return gEvaluate12.load(std::memory_order_acquire)(list, use, parameters, progress);
	}
	NGXResult __cdecl OnEvaluate11(void* context, const Handle* handle, const NGXParameter* parameters, void* progress)
	{
		const Handle* const use = dlss_sr::Evaluate(kRoute11, Call11(static_cast<ID3D11DeviceContext*>(context)), gRelease11.load(std::memory_order_acquire), handle, parameters);
		return gEvaluate11.load(std::memory_order_acquire)(context, use, parameters, progress);
	}
	NGXResult __cdecl OnEvaluateVk(void* commands, const Handle* handle, const NGXParameter* parameters, void* progress)
	{
		const Handle* const use = dlss_sr::Evaluate(kRoute, CallVk(commands, nullptr), gReleaseVk.load(std::memory_order_acquire), handle, parameters);
		return gEvaluateVk.load(std::memory_order_acquire)(commands, use, parameters, progress);
	}

	// A linker may have made one function of two that do the same, so a release looks in both places
	NGXResult Released(std::atomic<Release>& original, Handle* handle) noexcept
	{
		const Release release = original.load(std::memory_order_acquire);
		for (const size_t route : { kRoute, kRoute11 })
			dlss_sr::BeforeRelease(route, release, handle);
		const NGXResult result = release(handle);
		for (const size_t route : { kRoute, kRoute11 })
			dlss_sr::AfterRelease(route, handle, result);
		return result;
	}
	NGXResult __cdecl OnRelease12(Handle* handle) { return Released(gRelease12, handle); }
	NGXResult __cdecl OnRelease11(Handle* handle) { return Released(gRelease11, handle); }
	NGXResult __cdecl OnReleaseVk(Handle* handle) { return Released(gReleaseVk, handle); }

	// One of the runtime's functions. False: it's there and can't be hooked. What isn't there isn't used by a game either
	template <class Fn>
	bool Hook(HMODULE module, const char* name, Fn detour, std::atomic<Fn>& original, Fn alternative = nullptr) noexcept
	{
		void* const target = reinterpret_cast<void*>(GetProcAddress(module, name));
		if (!target || original.load(std::memory_order_acquire))
			return true;
		void* trampoline = nullptr;
		const MH_STATUS made = MH_CreateHook(target, reinterpret_cast<void*>(detour), &trampoline);
		if (made == MH_ERROR_ALREADY_CREATED && alternative) // the same function under another name, which is hooked already
		{
			original.store(alternative, std::memory_order_release);
			return true;
		}
		if (made != MH_OK || !trampoline)
			return false;
		original.store(reinterpret_cast<Fn>(trampoline), std::memory_order_release); // before the first call can come through it
		return MH_EnableHook(target) == MH_OK;
	}

	void HookRuntime(HMODULE module) noexcept
	{
		static std::mutex once;
		std::scoped_lock lock(once);
		if (gRuntime.load(std::memory_order_acquire))
			return;
		const MH_STATUS start = MH_Initialize();
		bool ok = start == MH_OK || start == MH_ERROR_ALREADY_INITIALIZED;
		HMODULE pinned = nullptr;
		ok = ok && GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN, reinterpret_cast<LPCWSTR>(module), &pinned);
		// Releases and evaluations first: a feature that is created from here on has them
		ok = ok && Hook<Release>(module, "NVSDK_NGX_D3D12_ReleaseFeature", &OnRelease12, gRelease12);
		ok = ok && Hook<Release>(module, "NVSDK_NGX_D3D11_ReleaseFeature", &OnRelease11, gRelease11, gRelease12.load());
		ok = ok && Hook<Release>(module, "NVSDK_NGX_VULKAN_ReleaseFeature", &OnReleaseVk, gReleaseVk, gRelease12.load());
		ok = ok && Hook<Evaluate>(module, "NVSDK_NGX_D3D12_EvaluateFeature", &OnEvaluate12, gEvaluate12);
		ok = ok && Hook<Evaluate>(module, "NVSDK_NGX_D3D11_EvaluateFeature", &OnEvaluate11, gEvaluate11);
		ok = ok && Hook<Evaluate>(module, "NVSDK_NGX_VULKAN_EvaluateFeature", &OnEvaluateVk, gEvaluateVk);
		ok = ok && Hook<Create12>(module, "NVSDK_NGX_D3D12_CreateFeature", &OnCreate12, gCreate12);
		ok = ok && Hook<Create11>(module, "NVSDK_NGX_D3D11_CreateFeature", &OnCreate11, gCreate11);
		ok = ok && Hook<CreateVk>(module, "NVSDK_NGX_VULKAN_CreateFeature", &OnCreateVk, gCreateVk);
		ok = ok && Hook<CreateVk1>(module, "NVSDK_NGX_VULKAN_CreateFeature1", &OnCreateVk1, gCreateVk1);
		gRuntime.store(ok, std::memory_order_release);
		if (!ok)
		{
			std::scoped_lock guard(gMutex);
			gProblem = "NVIDIA's runtime can't be hooked";
		}
		Say(!ok, ok ? "NVIDIA's DLSS runtime is hooked" : "NVIDIA's DLSS runtime can't be hooked, the presets stay the game's");
	}

	// ---- The NVIDIA app's preset, which each dll reads once when it starts and which counts more than any other

	using GetSetting = int32_t(__cdecl*)(void* session, void* profile, uint32_t id, dlssg_preset::Setting*);
	std::atomic<GetSetting> gGetSetting{ nullptr };

	int32_t __cdecl OnGetSetting(void* session, void* profile, uint32_t id, dlssg_preset::Setting* setting)
	{
		const int32_t result = gGetSetting.load(std::memory_order_acquire)(session, profile, id, setting);
		if (id != dlss_sr::kDrsPresetSetting && id != dlss_sr::kDrsRrPresetSetting)
			return result;
		HMODULE caller = nullptr;
		GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, static_cast<LPCWSTR>(_ReturnAddress()), &caller);
		return dlss_sr::FilterDrsRead(id, result, setting, setting != nullptr, caller);
	}

	bool HookSettings(ID3D12Device*) noexcept
	{
		static std::mutex once;
		static int done = 0; // 1: hooked, -1: not possible here
		std::scoped_lock lock(once);
		if (done != 0)
			return done > 0;
		done = -1;
		const HMODULE module = LoadLibraryExW(L"nvapi64.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32); // stays
		const auto query = module ? reinterpret_cast<void*(__cdecl*)(uint32_t)>(GetProcAddress(module, "nvapi_QueryInterface")) : nullptr;
		void* const target = query ? query(0x73BF8338u) : nullptr; // NvAPI_DRS_GetSetting
		void* trampoline = nullptr;
		if (target && MH_CreateHook(target, reinterpret_cast<void*>(&OnGetSetting), &trampoline) == MH_OK && trampoline)
		{
			gGetSetting.store(reinterpret_cast<GetSetting>(trampoline), std::memory_order_release);
			if (MH_EnableHook(target) == MH_OK)
				done = 1;
		}
		if (done < 0)
			Say(true, "the NVIDIA app's DLSS preset can't be read: if one is set there, it stays");
		return done > 0;
	}

	bool IsRuntime(HMODULE module) noexcept // OptiScaler answers for it under the same name
	{
		wchar_t path[1024]{};
		const DWORD length = module ? GetModuleFileNameW(module, path, static_cast<DWORD>(std::size(path))) : 0u;
		return length != 0u && length < std::size(path) && _wcsicmp(NameOf(path), L"_nvngx.dll") == 0 && GetProcAddress(module, "NVSDK_NGX_D3D12_CreateFeature") != nullptr;
	}

	void Look() noexcept // at what is there before the first load that is seen
	{
		if (const HMODULE runtime = GetModuleHandleW(L"_nvngx.dll"); IsRuntime(runtime))
			HookRuntime(runtime);
		for (const wchar_t* name : kNames)
			if (const HMODULE module = GetModuleHandleW(name))
				NvDlss::Loaded(name, module);
	}
} // namespace

int NvDlss::KindOf(const wchar_t* path) noexcept
{
	if (!path)
		return -1;
	const wchar_t* const name = NameOf(path);
	for (int i = 0; i < 2; ++i)
		if (_wcsicmp(name, kNames[i]) == 0)
			return i;
	const size_t length = std::wcslen(name);
	if (length < 5u || _wcsicmp(name + length - 4u, L".bin") != 0)
		return -1;
	std::wstring lower(path);
	for (wchar_t& c : lower)
		c = c == L'/' ? L'\\' : static_cast<wchar_t>(std::towlower(c));
	return lower.find(L"\\ngx\\models\\dlss\\") != std::wstring::npos ? 0 : lower.find(L"\\ngx\\models\\dlssd\\") != std::wstring::npos ? 1 : -1;
}

void NvDlss::Start(const std::filesystem::path& folder, LogFn log) noexcept
{
	gLog.store(log, std::memory_order_release);
	dlss_sr::SetLogCallback(&SayWide);
	dlss_sr::SetDrsHookInstaller(&HookSettings);
	std::scoped_lock lock(gMutex);
	gFolder = folder;
}

void NvDlss::Choose(const Choice& choice) noexcept
{
	bool first = false;
	{
		std::scoped_lock lock(gMutex);
		gChoice = choice;
		first = choice.on && !gOn.load(std::memory_order_relaxed);
	}
	dlss_sr::SetRequested(choice.on ? choice.sr : 0u);
	dlss_sr::SetRequestedRr(choice.on ? choice.rr : 0u);
	gOn.store(choice.on, std::memory_order_release);
	if (first)
		Look();
}

std::wstring NvDlss::Instead(const wchar_t* path) noexcept
{
	const int kind = gOn.load(std::memory_order_acquire) ? KindOf(path) : -1;
	if (kind < 0)
		return {};
	try
	{
		std::scoped_lock lock(gMutex);
		if (!gChoice.ownDlls)
			return {};
		const Own& own = LookLocked(kind);
		if (!own.usable)
			return {};
		std::error_code error;
		if (std::filesystem::equivalent(own.path, path, error))
			return {};
		PeVersion::FileVersion theirs;
		if (VersionOf(path, theirs) && !Newer(own.version, theirs))
		{
			gDlls[kind].why = "the game's is " + PeVersion::Format(theirs) + ", not older";
			return {};
		}
		gDlls[kind].why.clear();
		Say(false, std::string(kind == 0 ? "DLSS Super Resolution " : "DLSS Ray Reconstruction ") + gDlls[kind].own + " from the mod's folder instead of " + PeVersion::Format(theirs));
		return own.path.wstring();
	}
	catch (...)
	{
		return {};
	}
}

void NvDlss::Loaded(const wchar_t* path, HMODULE module) noexcept
{
	if (!module || !path || !gOn.load(std::memory_order_acquire))
		return;
	const wchar_t* const name = NameOf(path);
	if (_wcsicmp(name, L"_nvngx.dll") == 0 || _wcsicmp(name, L"_nvngx") == 0)
	{
		if (IsRuntime(module))
			HookRuntime(module);
		return;
	}
	const int kind = KindOf(path);
	if (kind < 0)
		return;
	dlss_sr::PrepareForVulkan(); // for any API: it reads the NVIDIA app's preset when it is started, which comes next
	try
	{
		wchar_t file[1024]{};
		GetModuleFileNameW(module, file, static_cast<DWORD>(std::size(file)));
		std::scoped_lock lock(gMutex);
		const Own& own = LookLocked(kind);
		std::error_code error;
		PeVersion::FileVersion version;
		PeVersion::QueryModuleFileVersion(module, version);
		gDlls[kind].running = PeVersion::Format(version);
		gDlls[kind].ours = !own.path.empty() && std::filesystem::equivalent(own.path, file, error);
		if (!gDlls[kind].ours && own.usable && gDlls[kind].why.empty())
			gDlls[kind].why = !Newer(own.version, version) ? "the game's is " + gDlls[kind].running + ", not older" :
				gChoice.ownDlls ? "the game had started DLSS before" : "this was off when the game started DLSS";
	}
	catch (...)
	{
	}
}

NvDlss::State NvDlss::Read()
{
	State s;
	s.runtime = gRuntime.load(std::memory_order_acquire);
	s.features = dlss_sr::Read();
	std::scoped_lock lock(gMutex);
	s.problem = gProblem;
	for (int i = 0; i < 2; ++i)
	{
		LookLocked(i);
		s.dll[i] = gDlls[i];
	}
	return s;
}

void NvDlss::testing::AcceptAnySigner(bool accept) noexcept
{
	gAnySigner.store(accept, std::memory_order_release);
}
