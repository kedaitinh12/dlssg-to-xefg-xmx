// SPDX-License-Identifier: GPL-3.0-or-later
//
// What the scene feed (third_party/scene_feed) asks of the rest of MFG-Unlocker, which isn't here: its own presentation chain, its
// Streamline, NGX and the frame generation that it takes over. All of that says no. Its log and its settings are the standalone's.

#include "../front/Front.h"

#include "single_module.h"
#include "ui_host.h"
#include "optiscaler_host.h"
#include "latency_probe.h"
#include "scene_feed/live_bridge.h"
#include "scene_feed/live_d3d11.h"
#include "scene_feed/opti_ngx.h"
#include "scene_feed/seat_dlssg.h"
#include "game_inputs/game_inputs.h"
#include "game_inputs/game_inputs_internal.h"

#include <cwchar>

namespace single_module
{
HMODULE Self() noexcept
{
	HMODULE self = nullptr;
	GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, reinterpret_cast<LPCWSTR>(&Self), &self);
	return self;
}
HMODULE LoadSystemModule(const wchar_t* basename) noexcept { return LoadLibraryExW(basename, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32); }
void Log(const wchar_t* text) noexcept { xemfg_standalone::FrontLog("%ls", text); }
} // namespace single_module

std::wstring standalone_ui::SettingsPath(const char*) { return xemfg_standalone::Front::Get().Folder() + L"XeMFG-Standalone.ini"; }

namespace optiscaler_host
{
// VS_VERSIONINFO is a tree of blocks: length, value length, type, key, value, children, each at a multiple of 4. The strings are found by
// their key, which is enough for the ones asked for here
bool ReadVersionString(HMODULE module, const wchar_t* name, wchar_t* text, size_t count) noexcept
{
	if (!module || !name || !text || count == 0u)
		return false;
	text[0] = 0;
	const HRSRC found = FindResourceW(module, MAKEINTRESOURCEW(1), MAKEINTRESOURCEW(16)); // RT_VERSION
	const HGLOBAL loaded = found ? LoadResource(module, found) : nullptr;
	const auto* words = loaded ? static_cast<const wchar_t*>(LockResource(loaded)) : nullptr;
	const size_t size = found ? SizeofResource(module, found) / sizeof(wchar_t) : 0u, length = std::wcslen(name);
	for (size_t at = 0u; words && at + length + 1u < size; ++at)
	{
		if (std::wmemcmp(words + at, name, length) != 0 || words[at + length] != 0)
			continue;
		size_t value = at + length + 1u;
		while (value < size && words[value] == 0)
			++value;
		size_t n = 0u;
		for (; value + n < size && words[value + n] != 0 && n + 1u < count; ++n)
			text[n] = words[value + n];
		text[n] = 0;
		return n != 0u;
	}
	return false;
}
} // namespace optiscaler_host

void latency_probe::WatchInput(HWND) noexcept {}

namespace scene_feed::bridge
{
bool Create(const Request&, IDXGISwapChain1**, const char*& why) noexcept { why = "not_built"; return false; }
bool Active() noexcept { return false; }
ID3D12Device* Device() noexcept { return nullptr; }
ID3D12CommandQueue* Queue() noexcept { return nullptr; }
bool Capture(live::SceneCapture&) noexcept { return false; }
bool Color(live::SceneColor&) noexcept { return false; }
uint64_t DirectPasses() noexcept { return 0u; }
void Describe(char* text, size_t count) noexcept { if (text && count) text[0] = 0; }
void SetSceneHandler(SceneHandler) noexcept {}
void SceneEvent() noexcept {}
void DescribeScene(char* text, size_t count) noexcept { if (text && count) text[0] = 0; }
const char* SceneWhy() noexcept { return ""; }
bool GameUpscale(const live11::TaaPass&) noexcept { return false; }
bool ScaleEvent(const live11::ColourPass&, ID3D11ShaderResourceView**) noexcept { return false; }
} // namespace scene_feed::bridge

namespace scene_feed::opti_ngx
{
bool Available() noexcept { return false; }
Session* Open(ID3D12Device*) noexcept { return nullptr; }
bool Changing(const Session&, const OptiUpscale&) noexcept { return false; }
const char* Evaluate(Session&, const OptiUpscale&, uint32_t, uint32_t) noexcept { return "not_built"; }
bool Release(Session&) noexcept { return true; }
void Close(Session*& session) noexcept { session = nullptr; }
} // namespace scene_feed::opti_ngx

namespace scene_feed::seat_dlssg
{
bool Available(const char*& why) noexcept { why = "not_built"; return false; }
bool ModelFromCache() noexcept { return false; }
void AnswerModelOverride(bool (*)() noexcept) noexcept {}
void PrepareModelOverride() noexcept {}
const wchar_t* Folder() noexcept { return L""; }
bool OwnsRuntime(HMODULE, const wchar_t*) noexcept { return false; }
void WatchDevice(ID3D12Device*, FirstQueue) noexcept {}
bool Start(ID3D12Device*, bool, const char*& why) noexcept { why = "not_built"; return false; }
bool Started() noexcept { return false; }
ID3D12Device* Device() noexcept { return nullptr; }
void ChainReleased() noexcept {}
void FirstSubmit() noexcept {}
void BeforePresent(ID3D12GraphicsCommandList*, const live::FeedFrame*) noexcept {}
void SubmissionFailed() noexcept {}
void AfterPresent(HRESULT) noexcept {}
void Resizing() noexcept {}
void Resized(uint32_t, uint32_t) noexcept {}
bool DlssAvailable(const char*& why) noexcept { why = "not_built"; return false; }
live_policy::RenderRange RenderLimits(live_policy::DlssQuality, uint32_t, uint32_t, bool) noexcept { return {}; }
bool Evaluate(ID3D12GraphicsCommandList*, const live::FeedFrame&, const Upscale&) noexcept { return false; }
void ReleaseDlss() noexcept {}
Status Snapshot() noexcept { return {}; }
} // namespace scene_feed::seat_dlssg

namespace game_inputs
{
void SetTakeoverQuery(TakeoverQuery) noexcept {}
Runtime TakenOver(IDXGISwapChain*) noexcept { return Runtime::eNone; }
bool Present(IDXGISwapChain*, ID3D12GraphicsCommandList*, FgFrame&) noexcept { return false; }
namespace internal
{
bool TakenFfx(void*) noexcept { return false; }
bool CreateFfx(void**, abi::ffx::Header*, uint32_t&) noexcept { return false; }
uint32_t DestroyFfx(void**) noexcept { return 0u; }
uint32_t ConfigureFfx(void*, const abi::ffx::Header*) noexcept { return 0u; }
uint32_t QueryFfx(void*, abi::ffx::Header*) noexcept { return 0u; }
uint32_t DispatchFfx(void*, const abi::ffx::Header*) noexcept { return 0u; }
void HookXefg(HMODULE) noexcept {}
bool TakeoverWanted(ID3D12Device*) noexcept { return false; }
void FgStatus(uint32_t& takenOver, const char*& why) noexcept { takenOver = 0u; why = ""; }
} // namespace internal
} // namespace game_inputs
