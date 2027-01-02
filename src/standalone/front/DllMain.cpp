// SPDX-License-Identifier: GPL-3.0-or-later
//
// XeMFG-Standalone64.asi and XeMFG-Standalone32.asi. An ASI loader loads it: Ultimate ASI Loader, or ReShade as an add-on folder does not.
// It does nothing in DllMain but start a thread, which waits for the loader lock like everyone else.

#include "Front.h"
#include "Scene.h"
#include "Upscaler.h"

#include "../../../third_party/minhook/include/MinHook.h"

namespace
{
HMODULE gSelf = nullptr;

DWORD WINAPI Begin(void*)
{
	using namespace xemfg_standalone;
	if (!Front::Get().Start(gSelf))
		return 0u;
	const MH_STATUS s = MH_Initialize();
	if (s != MH_OK && s != MH_ERROR_ALREADY_INITIALIZED)
	{
		FrontLog("MinHook: %s", MH_StatusToString(s));
		return 1u;
	}
	// Before the game makes its device, if it can be. Then the quick ones first. A game that uses another API than these goes on as it would
	if (Front::Get().WantsScene())
		StartScene();
	InstallOpenGlFront();
	InstallVulkanFront();
	InstallD3d8Front();
	InstallD3d9Front();
	InstallDxgiFront();
	return 0u;
}
} // namespace

// For the tests, and for a loader that wants to know when the hooks are in: 1 when they are
extern "C" __declspec(dllexport) int XeMFG_StandaloneReady();

namespace
{
HANDLE gThread = nullptr;
}

extern "C" __declspec(dllexport) int XeMFG_StandaloneReady()
{
	return gThread && WaitForSingleObject(gThread, 10'000) == WAIT_OBJECT_0 && xemfg_standalone::Front::Get().Active() ? 1 : 0;
}

BOOL WINAPI DllMain(HINSTANCE self, DWORD reason, LPVOID reserved)
{
	if (reason == DLL_PROCESS_ATTACH)
	{
		gSelf = self;
		DisableThreadLibraryCalls(self);
		HMODULE pinned = nullptr;
		GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_PIN | GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, reinterpret_cast<LPCWSTR>(&DllMain), &pinned);
		gThread = CreateThread(nullptr, 0, &Begin, nullptr, 0, nullptr);
	}
	else if (reason == DLL_PROCESS_DETACH && reserved)
	{
		xemfg_standalone::Front::Get().Stop(); // the process ends: the host's own process has to know, a thread here is gone already
		xemfg_standalone::Upscaler::ProcessEnds();
	}
	return TRUE;
}
