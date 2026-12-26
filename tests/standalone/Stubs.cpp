// SPDX-License-Identifier: GPL-3.0-or-later
//
// What the standalone host takes from the rest of the mod, for a dll without it: the log, and the exports it calls. The frames come from
// GeneratorTest.cpp here, so XeFG and Intel's dll aren't needed. In its own process the host gets the test's WARP from here.

#include "../../src/FrameGenerator.h"
#include "../../src/Log.h"
#include "../../src/NGX.h"
#include "../../src/XeFG.h"
#include "../../src/optiscaler_plugin.h"

#include <Windows.h>
#include <share.h>

#include <cstdio>
#include <mutex>
#include <string>

namespace
{
std::mutex gMutex;
const OptiPluginApi* gApi = nullptr;
OptiPlugin* gPlugin = nullptr;

std::wstring Folder()
{
	HMODULE self = nullptr;
	GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, reinterpret_cast<LPCWSTR>(&gMutex), &self);
	wchar_t path[MAX_PATH]{};
	GetModuleFileNameW(self, path, MAX_PATH);
	std::wstring name(path);
	name.resize(name.find_last_of(L'\\') + 1u);
	return name;
}

void DrawTab(void*)
{
	gApi->Section("A section");
	gApi->Text("A tab of the test's");
	bool on = gApi->GetBool(gPlugin, "Test", true);
	if (gApi->Checkbox("A checkbox", &on))
		gApi->SetBool(gPlugin, "Test", on);
	gApi->ItemTooltip("Its tooltip");
}
} // namespace

namespace Log
{
void Write(std::string_view level, std::string_view message)
{
	std::scoped_lock lock(gMutex);
	static std::FILE* file = [] {
		return _wfsopen((Folder() + L"host.log").c_str(), L"w", _SH_DENYWR); // the test reads it meanwhile
	}();
	if (!file)
		return;
	std::fprintf(file, "[%.*s] %.*s\n", static_cast<int>(level.size()), level.data(), static_cast<int>(message.size()), message.data());
	std::fflush(file);
}
} // namespace Log

bool XeFG::SupportsInterpolationTime() { return false; }
bool FrameGenerator::OnWmmaBridge() noexcept { return false; }

extern "C" __declspec(dllexport) bool OptiPluginInit(const OptiPluginApi* api, OptiPlugin* plugin)
{
	gApi = api;
	gPlugin = plugin;
	LoadLibraryW((Folder() + L"warp\\x64\\d3d10warp.dll").c_str()); // before the host makes its device. Not there: Windows' own
	// What the standalone keeps out of the mod's hands
	Log::Write("test", std::string("plugin: Overlap ") + std::to_string(api->GetInt(plugin, "Overlap", 7)) + ", VulkanHooks " +
		std::to_string(api->GetBool(plugin, "VulkanHooks", true)) + ", missing " + std::to_string(api->GetInt(plugin, "NotThere", 42)));
	return api->RegisterTab(plugin, "Test", "A tab", DrawTab, nullptr);
}

// XEMFG_STANDALONE_TEST=3: XeFG starts and then fails on every frame. Else it doesn't start
extern "C" __declspec(dllexport) NGXResult NVSDK_NGX_D3D12_CreateFeature(ID3D12GraphicsCommandList*, uint32_t, NGXParameter*, NGXHandle** handle)
{
	static NGXHandle one{};
	wchar_t text[8]{};
	if (GetEnvironmentVariableW(L"XEMFG_STANDALONE_TEST", text, 8u) != 1u || text[0] != L'3')
		return NGX_FAIL_FEATURE_NOT_SUPPORTED;
	*handle = &one;
	return NGX_SUCCESS;
}
extern "C" __declspec(dllexport) NGXResult NVSDK_NGX_D3D12_ReleaseFeature(NGXHandle*) { return NGX_SUCCESS; }
extern "C" __declspec(dllexport) NGXResult NVSDK_NGX_D3D12_EvaluateFeature(ID3D12GraphicsCommandList*, const NGXHandle*, NGXParameter*, void*) { return NGX_FAIL_FEATURE_NOT_SUPPORTED; }
