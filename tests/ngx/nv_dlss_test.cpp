// SPDX-License-Identifier: GPL-3.0-or-later
//
// src/ngx/nv_dlss.cpp with a runtime and dlls that are fake (fake_ngx.cpp): which dll is loaded, and which preset arrives, on Direct3D 11 and 12 and
// Vulkan. There is no NVIDIA card in CI, and none of its dlls here, so this says nothing about how NVIDIA's own behave.
//
// Beside the test: driver\_nvngx.dll; game\nvngx_dlss.dll 310.1 and nvngx_dlssd.dll 310.5; mod\nvngx_dlss.dll 310.6 and nvngx_dlssd.dll 310.2. Each case
// is a process of its own.

#include "fake_ngx.h"

#include "../../src/XeFG.h"
#include "../../src/ngx/nv_dlss.h"

#include <MinHook.h>

#include <cstdio>
#include <cstring>
#include <map>
#include <string>

// The mod's own is in XeFGLoader.cpp and asks Windows. The fake dlls have no signature
bool XeFG::QueryFileAuthenticodeSigner(const std::filesystem::path&, std::string& signer, uint32_t& trustStatus) noexcept
{
	signer.clear();
	trustStatus = 0x800B0100u; // TRUST_E_NOSIGNATURE
	return true;
}

namespace
{
int gFailed = 0;
void Check(bool ok, const char* what, const std::string& detail = {})
{
	std::printf("%s %s%s%s\n", ok ? "PASS" : "FAIL", what, detail.empty() ? "" : ": ", detail.c_str());
	gFailed += !ok;
}

class Parameters final : public NGXParameter
{
public:
	void Set(const char* n, unsigned long long v) override { values[n] = { 'q', v }; }
	void Set(const char* n, float) override { values[n] = { 'f', 0u }; }
	void Set(const char* n, double) override { values[n] = { 'd', 0u }; }
	void Set(const char* n, unsigned int v) override { values[n] = { 'u', v }; }
	void Set(const char* n, int v) override { values[n] = { 'i', static_cast<uint32_t>(v) }; }
	void Set(const char* n, ID3D11Resource*) override { values[n] = { 'p', 0u }; }
	void Set(const char* n, ID3D12Resource*) override { values[n] = { 'p', 0u }; }
	void Set(const char* n, void*) override { values[n] = { 'p', 0u }; }
	NGXResult Get(const char*, unsigned long long*) const override { return NGX_FAIL; }
	NGXResult Get(const char*, float*) const override { return NGX_FAIL; }
	NGXResult Get(const char*, double*) const override { return NGX_FAIL; }
	NGXResult Get(const char* n, unsigned int* v) const override { return Whole(n, 'u', v); }
	NGXResult Get(const char* n, int* v) const override { return Whole(n, 'i', v); }
	NGXResult Get(const char*, ID3D11Resource**) const override { return NGX_FAIL; }
	NGXResult Get(const char*, ID3D12Resource**) const override { return NGX_FAIL; }
	NGXResult Get(const char*, void**) const override { return NGX_FAIL; }
	void Reset() override { values.clear(); }
	bool operator==(const Parameters& o) const { return values == o.values; }

private:
	template <class T> NGXResult Whole(const char* n, char type, T* v) const
	{
		const auto it = values.find(n);
		if (it == values.end() || it->second.first != type)
			return NGX_FAIL_INVALID_PARAMETER;
		*v = static_cast<T>(it->second.second);
		return NGX_SUCCESS;
	}
	std::map<std::string, std::pair<char, unsigned long long>> values;
};

Parameters Asked(bool rr) // as a game does that wants Quality and has a preset of its own
{
	Parameters p;
	p.Set("Width", 1280u);
	p.Set("Height", 720u);
	p.Set("OutWidth", 1920u);
	p.Set("OutHeight", 1080u);
	p.Set("PerfQualityValue", 2);
	p.Set("DLSS.Feature.Create.Flags", 9);
	for (const char* mode : { "Performance", "Balanced", "Quality", "UltraPerformance", "UltraQuality", "DLAA" })
		p.Set((std::string(rr ? "RayReconstruction" : "DLSS") + ".Hint.Render.Preset." + mode).c_str(), rr ? 4u : 10u);
	if (rr)
	{
		p.Set("DLSS.Denoise.Mode", 1);
		p.Set("DLSS.Roughness.Mode", 0u);
		p.Set("DLSS.Use.HW.Depth", 1u);
	}
	return p;
}

// As src/AmdLinAlgUnlock.cpp does it in the mod
using LoadFn = HMODULE(WINAPI*)(LPCWSTR, HANDLE, DWORD);
LoadFn gLoad = nullptr;
HMODULE WINAPI OnLoad(LPCWSTR path, HANDLE file, DWORD flags)
{
	static thread_local bool inside = false;
	constexpr DWORD kNotCode = LOAD_LIBRARY_AS_DATAFILE | LOAD_LIBRARY_AS_DATAFILE_EXCLUSIVE | LOAD_LIBRARY_AS_IMAGE_RESOURCE;
	if (inside || !path || (flags & kNotCode))
		return gLoad(path, file, flags);
	inside = true;
	const std::wstring instead = NvDlss::Instead(path);
	inside = false;
	const HMODULE module = gLoad(instead.empty() ? path : instead.c_str(), file, flags);
	inside = true;
	if (module)
		NvDlss::Loaded(path, module);
	inside = false;
	return module;
}

struct Api
{
	const char* name;
	const char *create, *evaluate, *release;
	uint32_t id;
	bool device = false; // of Vulkan's second way to make a feature
};
constexpr Api kApis[] = {
	{ "Direct3D 12", "NVSDK_NGX_D3D12_CreateFeature", "NVSDK_NGX_D3D12_EvaluateFeature", "NVSDK_NGX_D3D12_ReleaseFeature", 12u },
	{ "Direct3D 11", "NVSDK_NGX_D3D11_CreateFeature", "NVSDK_NGX_D3D11_EvaluateFeature", "NVSDK_NGX_D3D11_ReleaseFeature", 11u },
	{ "Vulkan", "NVSDK_NGX_VULKAN_CreateFeature", "NVSDK_NGX_VULKAN_EvaluateFeature", "NVSDK_NGX_VULKAN_ReleaseFeature", 1u },
	{ "Vulkan with a device", "NVSDK_NGX_VULKAN_CreateFeature1", "NVSDK_NGX_VULKAN_EvaluateFeature", "NVSDK_NGX_VULKAN_ReleaseFeature", 1u, true },
};
using CreateFn = NGXResult(__cdecl*)(void*, uint32_t, const NGXParameter*, FakeHandle**);
using Create1Fn = NGXResult(__cdecl*)(void*, void*, uint32_t, const NGXParameter*, FakeHandle**);
using EvaluateFn = NGXResult(__cdecl*)(void*, const FakeHandle*, const NGXParameter*, void*);
using ReleaseFn = NGXResult(__cdecl*)(FakeHandle*);

HMODULE gRuntime = nullptr;
const FakeRuntime* gState = nullptr;
int gList = 0; // stands for a command list

bool OpenRuntime(const std::filesystem::path& here)
{
	SetEnvironmentVariableW(L"FAKE_NGX_GAME", (here / L"game").c_str());
	gRuntime = LoadLibraryW((here / L"driver" / L"_nvngx.dll").c_str());
	const auto read = gRuntime ? reinterpret_cast<FakeReadFn>(GetProcAddress(gRuntime, "FakeRead")) : nullptr;
	gState = read ? read() : nullptr;
	return gState != nullptr;
}
template <class Fn> Fn Get(const char* name) { return reinterpret_cast<Fn>(GetProcAddress(gRuntime, name)); }

FakeHandle* Create(const Api& api, uint32_t feature, const Parameters& p)
{
	FakeHandle* handle = nullptr;
	const NGXResult r = api.device ? Get<Create1Fn>(api.create)(&gList, &gList, feature, &p, &handle) : Get<CreateFn>(api.create)(&gList, feature, &p, &handle);
	return r == NGX_SUCCESS ? handle : nullptr;
}
// The preset of what was evaluated, 0xFF when it failed
uint32_t Evaluate(const Api& api, const FakeHandle* handle, const Parameters& p)
{
	return Get<EvaluateFn>(api.evaluate)(&gList, handle, &p, nullptr) == NGX_SUCCESS && gState->lastApi == api.id ? gState->lastPreset : 0xFFu;
}
std::string Folder(int kind) { return std::filesystem::path(gState->snippet[kind]).parent_path().filename().string(); }
std::string Said(const NvDlss::Dll& d) { return "running '" + d.running + "'" + (d.ours ? " (the mod's)" : "") + ", own '" + d.own + "', why '" + d.why + "'"; }

void HookLoad()
{
	MH_Initialize();
	LPVOID target = nullptr;
	const bool ok = MH_CreateHookApiEx(L"kernelbase", "LoadLibraryExW", reinterpret_cast<LPVOID>(&OnLoad), reinterpret_cast<LPVOID*>(&gLoad), &target) == MH_OK &&
		MH_EnableHook(target) == MH_OK;
	Check(ok, "loading libraries is hooked");
}
void Say(bool warning, const std::string& text) { std::printf("  %s%s\n", warning ? "warning: " : "", text.c_str()); }

void Presets(const Api& api)
{
	const std::string name = api.name;
	const int made = gState->created, gone = gState->released;
	for (const bool rr : { false, true })
	{
		const uint32_t feature = rr ? 13u : 1u, first = rr ? 5u : 11u, second = rr ? 6u : 13u;
		NvDlss::Choice c;
		c.on = true;
		(rr ? c.rr : c.sr) = first;
		NvDlss::Choose(c);
		const Parameters asked = Asked(rr);
		Parameters p = asked;
		FakeHandle* const game = Create(api, feature, p);
		const uint32_t atStart = game ? Evaluate(api, game, p) : 0xFFu;
		(rr ? c.rr : c.sr) = second;
		NvDlss::Choose(c);
		const uint32_t live = game ? Evaluate(api, game, p) : 0xFFu;
		const bool stillThere = game && game->preset == first;
		NvDlss::Choose({ true });
		const uint32_t games = game ? Evaluate(api, game, p) : 0xFFu;
		NvDlss::Choose({});
		const uint32_t off = game ? Evaluate(api, game, p) : 0xFFu;
		char text[120];
		std::snprintf(text, sizeof(text), "%u at the start, %u while it runs, %u without a choice, %u switched off", atStart, live, games, off);
		Check(atStart == first && live == second && games == (rr ? 4u : 10u) && off == games && stillThere,
			(name + (rr ? ": Ray Reconstruction's" : ": Super Resolution's") + " preset").c_str(), text);
		Check(p == asked, (name + ": the game's parameters are as they were").c_str());
		if (game)
			Get<ReleaseFn>(api.release)(game);
	}
	Check(gState->created - made == gState->released - gone && gState->wrongReleases == 0, (name + ": everything is released once").c_str(),
		std::to_string(gState->created - made) + " made, " + std::to_string(gState->released - gone) + " released, " + std::to_string(gState->wrongReleases) + " wrong");
}

int Case(const std::string& which, const std::filesystem::path& here)
{
	std::printf("== %s\n", which.c_str());
	HookLoad();
	NvDlss::Start(here / L"mod", &Say);
	NvDlss::testing::AcceptAnySigner(which != "unsigned");
	NvDlss::Choice c;
	c.on = true;
	c.sr = 11u;
	c.rr = 5u;
	c.ownDlls = which != "presets";
	const bool late = which == "late", off = which == "off";
	if (!late && !off)
		NvDlss::Choose(c);
	if (!OpenRuntime(here))
	{
		Check(false, "the fake runtime opens", std::to_string(GetLastError()));
		return gFailed;
	}
	const Parameters sr = Asked(false), rr = Asked(true);
	FakeHandle* one = Create(kApis[0], 1u, sr);
	FakeHandle* two = Create(kApis[0], 13u, rr);
	if (late)
		NvDlss::Choose(c);
	Check(one && two, "both features are made");
	if (!one || !two)
		return gFailed;
	const NvDlss::State state = NvDlss::Read();
	const std::string said = Said(state.dll[0]) + "; " + Said(state.dll[1]);
	if (which == "newer")
	{
		Check(Folder(0) == "mod" && Folder(1) == "game", "the newer dll is taken: the mod's for Super Resolution, the game's for Ray Reconstruction", said);
		Check(state.runtime && state.dll[0].ours && state.dll[0].running == "310.6.0.0" && state.dll[0].why.empty() && !state.dll[1].ours && state.dll[1].running == "310.5.0.0" &&
			state.dll[1].own == "310.2.0.0" && state.dll[1].why.find("310.5.0.0, not older") != std::string::npos, "and the menu can say so");
		Check(one->preset == 11u && two->preset == 5u, "with the presets that were picked");
		FakeHandle* const frames = Create(kApis[0], 11u, sr);
		Check(frames && Evaluate(kApis[0], frames, sr) == 0u && gState->lastId == frames->id, "frame generation goes its way");
		for (FakeHandle* h : { one, two, frames })
			Get<ReleaseFn>(kApis[0].release)(h);
		for (const Api& api : kApis)
			Presets(api);
	}
	else if (which == "presets")
		Check(Folder(0) == "game" && Folder(1) == "game" && one->preset == 11u && two->preset == 5u && state.dll[0].why == "this was off when the game started DLSS", "the presets without the mod's dlls", said);
	else if (which == "unsigned")
		Check(Folder(0) == "game" && state.dll[0].why == "it isn't signed by NVIDIA" && one->preset == 11u, "a dll that NVIDIA hasn't signed isn't taken", said);
	else if (which == "off")
	{
		Check(Folder(0) == "game" && Folder(1) == "game" && one->preset == 10u && two->preset == 4u && !state.runtime, "off: the game's dlls and presets, and no hook", said);
		const BYTE* const code = Get<const BYTE*>(kApis[0].create);
		Check(code[0] != 0xE9u || !state.runtime, "off: the runtime is as it was");
	}
	else // late
	{
		Check(Folder(0) == "game" && !state.dll[0].ours && state.dll[0].running == "310.1.0.0" && state.dll[0].why == "the game had started DLSS before" && state.dll[1].why == "the game's is 310.5.0.0, not older", "turned on while the game runs: its dll stays, and the menu says why", said);
		FakeHandle* const next = Create(kApis[0], 1u, sr);
		Check(one->preset == 10u && next && next->preset == 11u && Evaluate(kApis[0], next, sr) == 11u && Evaluate(kApis[0], one, sr) == 10u, "and the preset comes with the next feature");
	}
	return gFailed;
}
} // namespace

int main(int argc, char** argv)
{
	wchar_t self[MAX_PATH]{};
	GetModuleFileNameW(nullptr, self, MAX_PATH);
	const std::filesystem::path here = std::filesystem::path(self).parent_path();
	if (argc > 1)
	{
		const int failed = Case(argv[1], here);
		std::fflush(stdout);
		return failed;
	}
	Check(NvDlss::KindOf(L"C:\\Game\\nvngx_dlss.dll") == 0 && NvDlss::KindOf(L"nvngx_DLSSD.dll") == 1 && NvDlss::KindOf(L"C:\\Game\\nvngx_dlssg.dll") == -1 &&
		NvDlss::KindOf(L"C:\\ProgramData/NVIDIA/NGX/models/dlss/versions/20317442/files/160_E658700.bin") == 0 &&
		NvDlss::KindOf(L"C:\\ProgramData\\NVIDIA\\NGX\\models\\dlssd\\versions\\1\\files\\a.bin") == 1 && NvDlss::KindOf(L"C:\\ProgramData\\NVIDIA\\NGX\\models\\dlssg\\versions\\1\\files\\a.bin") == -1 &&
		NvDlss::KindOf(L"C:\\nvngx_dlss.dll\\other.dll") == -1 && NvDlss::KindOf(nullptr) == -1, "which dll a path is");
	for (const wchar_t* which : { L"newer", L"presets", L"unsigned", L"off", L"late" })
	{
		std::wstring line = L"\"" + std::wstring(self) + L"\" " + which;
		STARTUPINFOW start{ sizeof(start) };
		PROCESS_INFORMATION process{};
		DWORD code = 1u;
		std::fflush(stdout);
		if (CreateProcessW(nullptr, line.data(), nullptr, nullptr, TRUE, 0u, nullptr, nullptr, &start, &process))
		{
			if (WaitForSingleObject(process.hProcess, 60000u) != WAIT_OBJECT_0)
				TerminateProcess(process.hProcess, 99u);
			GetExitCodeProcess(process.hProcess, &code);
			CloseHandle(process.hThread);
			CloseHandle(process.hProcess);
		}
		gFailed += static_cast<int>(code);
	}
	std::printf("nv_dlss_test: %d failed\n", gFailed);
	return gFailed != 0;
}
