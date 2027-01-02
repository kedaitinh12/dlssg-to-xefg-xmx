#include "XeFgHost.h"
#include "HostFrameTime.h"
#include "HostHold.h"
#include "HostReadsDonePolicy.h"
#include "HostShown.h"
#include "ReflexQueue.h"
#include "XeFgHostPolicy.h"
#include "XeFgPatchTransaction.h"

#include "../CleanTrails.h"
#include "../CleanTrailsPolicy.h"
#include "../StepWatch.h"
#include "../HudTierPass.h"
#include "../HudTierPolicy.h"
#include "../HudByAlpha.h"
#include "../HudlessMatch.h"
#include "../LastView.h"
#include "../Log.h"
#include "../MfgKernels.h"
#include "../MfgPort/AdapterIdentity.h"
#include "../MfgPort/ExecuteGuard.h"
#include "../MfgPort/RuntimeLayout.h"
#include "../MfgPort/Cuda/CudaPolicy.h"
#include "../StallWatchdog.h"
#include "../MfgPort/Cuda/cuda_route.h"
#include "../MfgPort/Cuda/OverlayNative.h"
#include "../MfgPort/FallbackFlowScalePolicy.h"
#include "../MfgPort/SplatPaddedPolicy.h"
#include "../MfgPort/Dp4aPerformancePolicy.h"
#include "../MfgPort/Dp4aNetworkPort.h"
#include "../MfgPort/OpticalD3d12.h"
#include "../MfgPort/WaveMatrix.h"
#include "../MfgPort/Dp4aPort.h"
#include "../MfgPort/Wmma/wmma_route.h"
#include "../vulkan/VulkanPolicy.h"
#include "../PeVersion.h"
#include "../FineFlow.h"
#include "../Plugin.h"
#include "../Util.h"
#include "../WineCompat.h"
#include "../WarpProbe.h"
#include "../XeFG.h"
#include "../pacing/HostPresentWait.h"
#include "../QueueHooks.h"
#include "../Timing/FeatureMeasure.h"
#include "../warp/HostWarp.h"
#include "../xmx/XmxPasses.h"

#include <Windows.h>
#include <TlHelp32.h>
#include <intrin.h>
#include <MinHook.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cwchar>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#define XEFG_HOST_EXPORT extern "C" __declspec(dllexport)

// Minimal self-contained Intel XeSS-FG SwapChain C ABI types (matching XeSS SDK 3.0.2 / 3.1.x).
struct _xefg_swapchain_handle_t;
using xefg_swapchain_handle_t = _xefg_swapchain_handle_t*;
using xefg_swapchain_result_t = int32_t;
using xefg_swapchain_logging_level_t = int32_t;
using xefg_swapchain_ui_composition_state_t = int32_t;
using xefg_swapchain_debug_feature_t = int32_t;
using xefg_swapchain_app_log_callback_t = void (*)(const char* message, xefg_swapchain_logging_level_t level, void* userData);

constexpr xefg_swapchain_result_t XEFG_SWAPCHAIN_RESULT_SUCCESS = 0;
constexpr xefg_swapchain_result_t XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED = -1;
constexpr xefg_swapchain_result_t XEFG_SWAPCHAIN_RESULT_ERROR_INVALID_ARGUMENT = -3;
constexpr xefg_swapchain_result_t XEFG_SWAPCHAIN_RESULT_ERROR_UNKNOWN = -1000;

#pragma pack(push, 8)
struct xefg_swapchain_version_t
{
	uint16_t major;
	uint16_t minor;
	uint16_t patch;
	uint16_t reserved;
};
static_assert(sizeof(xefg_swapchain_version_t) == 8);

struct xefg_swapchain_properties_t
{
	uint32_t requiredDescriptorCount;
	uint64_t tempBufferHeapSize;
	uint64_t tempTextureHeapSize;
	uint64_t constantBufferSize;
	uint32_t maxSupportedInterpolations;
};
static_assert(offsetof(xefg_swapchain_properties_t, maxSupportedInterpolations) == 0x20);

struct xefg_swapchain_d3d12_init_params_t
{
	IDXGISwapChain* pApplicationSwapChain;
	uint32_t initFlags;
	uint32_t maxInterpolatedFrames;
	uint32_t creationNodeMask;
	uint32_t visibleNodeMask;
	ID3D12Heap* pTempBufferHeap;
	uint64_t bufferHeapOffset;
	ID3D12Heap* pTempTextureHeap;
	uint64_t textureHeapOffset;
	ID3D12PipelineLibrary* pPipelineLibrary;
	uint32_t uiMode;
	uint32_t reserved0;
};
static_assert(offsetof(xefg_swapchain_d3d12_init_params_t, pApplicationSwapChain) == 0x00);
static_assert(offsetof(xefg_swapchain_d3d12_init_params_t, initFlags) == 0x08);
static_assert(offsetof(xefg_swapchain_d3d12_init_params_t, maxInterpolatedFrames) == 0x0C);
static_assert(offsetof(xefg_swapchain_d3d12_init_params_t, uiMode) == 0x40);
static_assert(sizeof(xefg_swapchain_d3d12_init_params_t) == 0x48);
#pragma pack(pop)
struct xefg_swapchain_frame_constant_data_t
{
	float viewMatrix[16];
	float projectionMatrix[16];
	float jitterOffsetX;
	float jitterOffsetY;
	float motionVectorScaleX;
	float motionVectorScaleY;
	uint32_t resetHistory;
	float frameRenderTime;
};
static_assert(offsetof(xefg_swapchain_frame_constant_data_t, viewMatrix) == 0x00);
static_assert(offsetof(xefg_swapchain_frame_constant_data_t, resetHistory) == 0x90);
static_assert(sizeof(xefg_swapchain_frame_constant_data_t) == 152);
struct xefg_swapchain_present_status_t
{
	uint32_t framesPresented;
	xefg_swapchain_result_t frameGenResult;
	uint32_t isFrameGenEnabled;
};
static_assert(sizeof(xefg_swapchain_present_status_t) == 12);
// Exact ABI mirror of Intel XeSS SDK 3.0.1 inc/xess_fg/xefg_swapchain.h & xefg_swapchain_d3d12.h
enum xefg_swapchain_resource_type_t : uint32_t
{
	XEFG_SWAPCHAIN_RES_HUDLESS_COLOR = 0,
	XEFG_SWAPCHAIN_RES_DEPTH = 1,
	XEFG_SWAPCHAIN_RES_MOTION_VECTOR = 2,
	XEFG_SWAPCHAIN_RES_UI = 3,
	XEFG_SWAPCHAIN_RES_BACKBUFFER = 4,
	XEFG_SWAPCHAIN_RES_COUNT = 5
};
enum xefg_swapchain_resource_validity_t : uint32_t
{
	XEFG_SWAPCHAIN_RV_UNTIL_NEXT_PRESENT = 0,
	XEFG_SWAPCHAIN_RV_ONLY_NOW = 1,
	XEFG_SWAPCHAIN_RV_COUNT = 2
};
struct xefg_swapchain_2d_t
{
	uint32_t x;
	uint32_t y;
};
static_assert(sizeof(xefg_swapchain_2d_t) == 8);
struct xefg_swapchain_d3d12_resource_data_t
{
	xefg_swapchain_resource_type_t type;
	xefg_swapchain_resource_validity_t validity;
	xefg_swapchain_2d_t resourceBase;
	xefg_swapchain_2d_t resourceSize;
	ID3D12Resource* pResource;
	D3D12_RESOURCE_STATES incomingState;
};
static_assert(offsetof(xefg_swapchain_d3d12_resource_data_t, type) == 0);
static_assert(offsetof(xefg_swapchain_d3d12_resource_data_t, validity) == 4);
static_assert(offsetof(xefg_swapchain_d3d12_resource_data_t, resourceBase) == 8);
static_assert(offsetof(xefg_swapchain_d3d12_resource_data_t, resourceSize) == 16);
static_assert(offsetof(xefg_swapchain_d3d12_resource_data_t, pResource) == 24);
static_assert(offsetof(xefg_swapchain_d3d12_resource_data_t, incomingState) == 32);
static_assert(sizeof(xefg_swapchain_d3d12_resource_data_t) == 40);

// MASM PROC FRAME tail-jump stubs (src/host/XeFgHostTailJump.asm).
extern "C" void xefgSwapChainSetEnabled_Stub();
extern "C" void xefgSwapChainSetLatencyReduction_Stub();

namespace
{
// Self-contained ntdll LdrRegisterDllNotification ABI (avoids <winternl.h> collisions).
struct XefgUnicodeString
{
	USHORT Length;
	USHORT MaximumLength;
	PWSTR Buffer;
};
static_assert(sizeof(XefgUnicodeString) == 16);

struct XefgLdrDllLoadedNotificationData
{
	ULONG Flags;
	const XefgUnicodeString* FullDllName;
	const XefgUnicodeString* BaseDllName;
	PVOID DllBase;
	ULONG SizeOfImage;
};
static_assert(offsetof(XefgLdrDllLoadedNotificationData, BaseDllName) == 16);
static_assert(offsetof(XefgLdrDllLoadedNotificationData, DllBase) == 24);
static_assert(offsetof(XefgLdrDllLoadedNotificationData, SizeOfImage) == 32);

union XefgLdrDllNotificationData
{
	XefgLdrDllLoadedNotificationData Loaded;
	XefgLdrDllLoadedNotificationData Unloaded;
};

constexpr ULONG kLdrDllNotificationReasonLoaded = 1u;
using XefgLdrDllNotificationCallback = VOID(CALLBACK*)(ULONG notificationReason,
	const XefgLdrDllNotificationData* notificationData, PVOID context);
using XefgLdrRegisterDllNotificationFn = LONG(NTAPI*)(ULONG flags,
	XefgLdrDllNotificationCallback notificationFunction, PVOID context, PVOID* cookie);

struct RealXeFgApi
{
	xefg_swapchain_result_t (*GetVersion)(xefg_swapchain_version_t*) = nullptr;
	xefg_swapchain_result_t (*GetProperties)(xefg_swapchain_handle_t, xefg_swapchain_properties_t*) = nullptr;
	xefg_swapchain_result_t (*TagFrameConstants)(xefg_swapchain_handle_t, uint32_t, const xefg_swapchain_frame_constant_data_t*) = nullptr;
	xefg_swapchain_result_t (*SetEnabled)(xefg_swapchain_handle_t, uint32_t) = nullptr;
	xefg_swapchain_result_t (*SetPresentId)(xefg_swapchain_handle_t, uint32_t) = nullptr;
	xefg_swapchain_result_t (*GetLastPresentStatus)(xefg_swapchain_handle_t, xefg_swapchain_present_status_t*) = nullptr;
	xefg_swapchain_result_t (*SetLoggingCallback)(xefg_swapchain_handle_t, xefg_swapchain_logging_level_t, xefg_swapchain_app_log_callback_t, void*) = nullptr;
	xefg_swapchain_result_t (*Destroy)(xefg_swapchain_handle_t) = nullptr;
	xefg_swapchain_result_t (*SetLatencyReduction)(xefg_swapchain_handle_t, void*) = nullptr;
	xefg_swapchain_result_t (*SetSceneChangeThreshold)(xefg_swapchain_handle_t, float) = nullptr;
	xefg_swapchain_result_t (*GetPipelineBuildStatus)(xefg_swapchain_handle_t) = nullptr;
	xefg_swapchain_result_t (*SetNumInterpolatedFrames)(xefg_swapchain_handle_t, uint32_t) = nullptr;
	xefg_swapchain_result_t (*SetUiCompositionState)(xefg_swapchain_handle_t, xefg_swapchain_ui_composition_state_t) = nullptr;
	xefg_swapchain_result_t (*EnableDebugFeature)(xefg_swapchain_handle_t, xefg_swapchain_debug_feature_t, uint32_t, void*) = nullptr;
	xefg_swapchain_result_t (*D3D12CreateContext)(ID3D12Device*, xefg_swapchain_handle_t*) = nullptr;
	xefg_swapchain_result_t (*D3D12BuildPipelines)(xefg_swapchain_handle_t, ID3D12PipelineLibrary*, uint8_t, uint32_t) = nullptr;
	xefg_swapchain_result_t (*D3D12GetProperties)(xefg_swapchain_handle_t, const xefg_swapchain_d3d12_init_params_t*, uint32_t, uint32_t, DXGI_FORMAT, xefg_swapchain_properties_t*) = nullptr;
	xefg_swapchain_result_t (*D3D12InitFromSwapChain)(xefg_swapchain_handle_t, ID3D12CommandQueue*, const xefg_swapchain_d3d12_init_params_t*) = nullptr;
	xefg_swapchain_result_t (*D3D12InitFromSwapChainDesc)(xefg_swapchain_handle_t, HWND, const DXGI_SWAP_CHAIN_DESC1*, const DXGI_SWAP_CHAIN_FULLSCREEN_DESC*, ID3D12CommandQueue*, IDXGIFactory2*, const xefg_swapchain_d3d12_init_params_t*) = nullptr;
	xefg_swapchain_result_t (*D3D12GetSwapChainPtr)(xefg_swapchain_handle_t, REFIID, void**) = nullptr;
	xefg_swapchain_result_t (*D3D12TagFrameResource)(xefg_swapchain_handle_t, ID3D12CommandList*, uint32_t, const xefg_swapchain_d3d12_resource_data_t*) = nullptr;
	xefg_swapchain_result_t (*D3D12SetDescriptorHeap)(xefg_swapchain_handle_t, ID3D12DescriptorHeap*, uint32_t) = nullptr;
	xefg_swapchain_result_t (*D3D12UpdateExternalHeapOnResize)(xefg_swapchain_handle_t, ID3D12Heap*, uint64_t, ID3D12Heap*, uint64_t) = nullptr;
	xefg_swapchain_result_t (*D3D12GetInitializationParameters)(xefg_swapchain_handle_t, xefg_swapchain_d3d12_init_params_t*) = nullptr;
};

struct HostContextEntry
{
	xefg_swapchain_handle_t handle = nullptr;
	uint64_t generation = 0;
	ID3D12Device* device = nullptr;
	uint32_t vendorId = 0;
	int32_t activeModel = 0;
	uint32_t unlockedMax = 0;
	uint32_t currentInterpolated = 1;
	bool enabled = false;
	bool initialized = false;
	bool hostActive = false;
	bool asyncPipelineBuildActive = false;
	void* latencyReduction = nullptr;
};

struct HostState
{
	std::mutex mutex;
	RealXeFgApi api{};
	HMODULE fgModule = nullptr;
	bool apiResolved = false;

	bool unlockAttempted = false;
	bool unlockSucceeded = false;
	bool poisoned = false;
	bool mfgPortInstalled = false;
	bool hwRoutesProbed = false;
	bool hostWmmaD3D12Ready = false;
	uint32_t unlockedMax = 0;
	std::string unlockState = "none";
	std::string versionString;
	std::string routeState = "inactive";
	std::string attachMode;
	std::string attachReason;

	XeFgHost::Win32ImageBackend fgBackend{};
	XeFgHost::Win32ImageBackend llBackend{};
	std::vector<XeFgHost::Patch> appliedFgPatches;
	std::vector<XeFgHost::Patch> appliedLlPatches;

	uint64_t nextGeneration = 1;
	struct HostSplatLogState
	{
		bool logged = false;
		bool loggedReady = false;
	};
	std::unordered_map<xefg_swapchain_handle_t, HostContextEntry> contexts;
	std::unordered_map<xefgd_handle_t, HostSplatLogState> splatInputsLogged;
	uint32_t lastVendorId = 0;
	int32_t lastModel = 0;
	bool attachLogged = false;
};

HostState& State()
{
	static HostState s;
	return s;
}

// ---- Loader-lock-safe EAT auto-detour state ----
// Populated before publishing gEatAttached=true; never mutated afterwards so Detour_* and
// tail-jump Pre* handlers read gEatRealApi lock-free without calling GetProcAddress.
RealXeFgApi gEatRealApi{};
std::atomic<bool> gEatAttached{ false };
std::atomic<HMODULE> gEatModule{ nullptr };
std::atomic<bool> gEatPoisoned{ false };
std::atomic<bool> gProxyModeActive{ false };
std::atomic<bool> gAllAdaptersIntel{ false };
std::atomic<bool> gCachedForeignMod{ false };
std::atomic<bool> gEnvForceOffCached{ false };
std::atomic<bool> gEnvForceOnCached{ false };
std::atomic<HMODULE> gSelfModule{ nullptr };
std::atomic<void*> gDllNotifyCookie{ nullptr };
const char* gEatVersionLiteral = "unknown";

struct HookedPrologue
{
	uintptr_t addr = 0;
	uint8_t bytes[16]{};
	size_t size = 0;
};
std::array<HookedPrologue, 24> gHookedPrologues{};
std::atomic<uint32_t> gHookedPrologueCount{ 0u };

// Deferred one-time attach log (written with zero heap/Win32 calls, flushed outside loader lock).
struct PendingAttachRecord
{
	const char* attach = "";
	const char* reason = "";
	const char* version = "unknown";
	uint32_t hooks = 0u;
	uint32_t redirected = 0u;
	bool hasHookCounts = false;
};
PendingAttachRecord gAttachRecord{};
// 0 = empty, 1 = writing, 2 = ready to log, 3 = logged
std::atomic<uint32_t> gAttachRecordState{ 0u };

void RecordAttachOnce(
	const char* attach,
	const char* reason,
	const char* version,
	uint32_t hooks = 0u,
	uint32_t redirected = 0u,
	bool hasHookCounts = false) noexcept
{
	uint32_t expected = 0u;
	if (!gAttachRecordState.compare_exchange_strong(expected, 1u, std::memory_order_acq_rel))
		return;
	gAttachRecord.attach = attach ? attach : "skipped";
	gAttachRecord.reason = reason ? reason : "unknown";
	gAttachRecord.version = (version && version[0]) ? version : "unknown";
	gAttachRecord.hooks = hooks;
	gAttachRecord.redirected = redirected;
	gAttachRecord.hasHookCounts = hasHookCounts;
	gAttachRecordState.store(2u, std::memory_order_release);
}

std::once_flag gEatAuthenticodeOnce;
std::atomic<bool> gEatAuthenticodeOk{ true };
std::once_flag gEatResolveOnce;
std::atomic<bool> gEatBindOk{ false };

std::atomic<uint32_t> gActiveCallbacks{ 0 };

struct CallbackScope
{
	CallbackScope() noexcept { gActiveCallbacks.fetch_add(1u, std::memory_order_acq_rel); }
	~CallbackScope() noexcept { gActiveCallbacks.fetch_sub(1u, std::memory_order_release); }
};

HMODULE SelfModule() noexcept
{
	HMODULE cached = gSelfModule.load(std::memory_order_acquire);
	if (cached)
		return cached;
	HMODULE mod = nullptr;
	if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
		reinterpret_cast<LPCWSTR>(&SelfModule), &mod) && mod)
	{
		gSelfModule.store(mod, std::memory_order_release);
	}
	return mod;
}

bool EqualsAsciiInsensitive(std::wstring_view a, std::wstring_view b) noexcept
{
	if (a.size() != b.size())
		return false;
	for (size_t i = 0; i < a.size(); ++i)
	{
		wchar_t ca = a[i];
		wchar_t cb = b[i];
		if (ca >= L'A' && ca <= L'Z') ca = static_cast<wchar_t>(ca - L'A' + L'a');
		if (cb >= L'A' && cb <= L'Z') cb = static_cast<wchar_t>(cb - L'A' + L'a');
		if (ca != cb)
			return false;
	}
	return true;
}

XeFgHost::HostMode ReadUserHostMode() noexcept
{
	const int32_t raw = Plugin::options.xefgHostMode.load(std::memory_order_relaxed);
	// Stored values keep v17r74's meaning (0 = Auto, 1 = Off); On was added as 2.
	if (raw == 1)
		return XeFgHost::HostMode::Off;
	if (raw == 2)
		return XeFgHost::HostMode::On;
	return XeFgHost::HostMode::Auto;
}

bool IsHostRouteActiveState(const std::string& state) noexcept
{
	return state == "active" || state == "attached";
}

template <typename Fn>
void ResolveProc(HMODULE mod, const char* name, Fn& out) noexcept
{
	out = reinterpret_cast<Fn>(GetProcAddress(mod, name));
}

bool EnsureProxyRealApiLocked(HostState& s) noexcept
{
	if (s.apiResolved && s.fgModule)
		return true;

	if (!XeFG::Load())
		return false;

	HMODULE mod = XeFG::Module();
	if (!mod)
		return false;

	s.fgModule = mod;
	ResolveProc(mod, "xefgSwapChainGetVersion", s.api.GetVersion);
	ResolveProc(mod, "xefgSwapChainGetProperties", s.api.GetProperties);
	ResolveProc(mod, "xefgSwapChainTagFrameConstants", s.api.TagFrameConstants);
	ResolveProc(mod, "xefgSwapChainSetEnabled", s.api.SetEnabled);
	ResolveProc(mod, "xefgSwapChainSetPresentId", s.api.SetPresentId);
	ResolveProc(mod, "xefgSwapChainGetLastPresentStatus", s.api.GetLastPresentStatus);
	ResolveProc(mod, "xefgSwapChainSetLoggingCallback", s.api.SetLoggingCallback);
	ResolveProc(mod, "xefgSwapChainDestroy", s.api.Destroy);
	ResolveProc(mod, "xefgSwapChainSetLatencyReduction", s.api.SetLatencyReduction);
	ResolveProc(mod, "xefgSwapChainSetSceneChangeThreshold", s.api.SetSceneChangeThreshold);
	ResolveProc(mod, "xefgSwapChainGetPipelineBuildStatus", s.api.GetPipelineBuildStatus);
	ResolveProc(mod, "xefgSwapChainSetNumInterpolatedFrames", s.api.SetNumInterpolatedFrames);
	ResolveProc(mod, "xefgSwapChainSetUiCompositionState", s.api.SetUiCompositionState);
	ResolveProc(mod, "xefgSwapChainEnableDebugFeature", s.api.EnableDebugFeature);
	ResolveProc(mod, "xefgSwapChainD3D12CreateContext", s.api.D3D12CreateContext);
	ResolveProc(mod, "xefgSwapChainD3D12BuildPipelines", s.api.D3D12BuildPipelines);
	ResolveProc(mod, "xefgSwapChainD3D12GetProperties", s.api.D3D12GetProperties);
	ResolveProc(mod, "xefgSwapChainD3D12InitFromSwapChain", s.api.D3D12InitFromSwapChain);
	ResolveProc(mod, "xefgSwapChainD3D12InitFromSwapChainDesc", s.api.D3D12InitFromSwapChainDesc);
	ResolveProc(mod, "xefgSwapChainD3D12GetSwapChainPtr", s.api.D3D12GetSwapChainPtr);
	ResolveProc(mod, "xefgSwapChainD3D12TagFrameResource", s.api.D3D12TagFrameResource);
	ResolveProc(mod, "xefgSwapChainD3D12SetDescriptorHeap", s.api.D3D12SetDescriptorHeap);
	ResolveProc(mod, "xefgSwapChainD3D12UpdateExternalHeapOnResize", s.api.D3D12UpdateExternalHeapOnResize);
	ResolveProc(mod, "xefgSwapChainD3D12GetInitializationParameters", s.api.D3D12GetInitializationParameters);

	s.versionString = PeVersion::QueryModuleFileVersionString(mod);
	s.apiResolved = (s.api.D3D12CreateContext != nullptr && s.api.Destroy != nullptr);
	return s.apiResolved;
}

bool EnsureProxyRealApi(RealXeFgApi& outApi) noexcept
{
	gProxyModeActive.store(true, std::memory_order_release);
	if (gEatAttached.load(std::memory_order_acquire))
	{
		outApi = gEatRealApi;
		return true;
	}
	auto& s = State();
	std::lock_guard lock(s.mutex);
	if (!EnsureProxyRealApiLocked(s))
		return false;
	outApi = s.api;
	return true;
}

void ReadEnvHostFlags(bool& forceOff, bool& forceOn) noexcept
{
	forceOff = false;
	forceOn = false;
	wchar_t buf[16]{};
	const DWORD len = GetEnvironmentVariableW(L"XEFG_HOST", buf, static_cast<DWORD>(std::size(buf)));
	if (len == 0 || len >= std::size(buf))
		return;
	if (buf[0] == L'0' || _wcsicmp(buf, L"off") == 0 || _wcsicmp(buf, L"false") == 0)
		forceOff = true;
	else if (buf[0] == L'1' || _wcsicmp(buf, L"on") == 0 || _wcsicmp(buf, L"true") == 0 || _wcsicmp(buf, L"auto") == 0)
		forceOn = true;
}

// Returns true ONLY when at least one hardware adapter exists and EVERY hardware adapter is Intel.
// Hybrid laptops (Intel iGPU + NVIDIA/AMD dGPU) return false so we attach and check the real device in CreateContext.
bool AreAllHardwareAdaptersIntel() noexcept
{
	try
	{
		Microsoft::WRL::ComPtr<IDXGIFactory1> factory;
		if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) || !factory)
			return false;

		uint32_t totalHw = 0u;
		uint32_t intelHw = 0u;
		for (UINT i = 0; i < 16u; ++i)
		{
			Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
			if (FAILED(factory->EnumAdapters1(i, &adapter)) || !adapter)
				break;
			DXGI_ADAPTER_DESC1 desc{};
			if (FAILED(adapter->GetDesc1(&desc)))
				continue;
			// Skip WARP / software adapters (DXGI_ADAPTER_FLAG_SOFTWARE == 0x2).
			if ((desc.Flags & 0x2u) != 0u)
				continue;
			const auto probe = adapter_identity::Probe(desc.AdapterLuid);
			const uint32_t vid = (probe.vendorId != 0u) ? probe.vendorId
				: (probe.dxgiVendorId != 0u ? probe.dxgiVendorId : desc.VendorId);
			if (vid == 0u || vid == 0x1414u)
				continue;
			++totalHw;
			if (vid == XeFgHost::kVendorIntel)
				++intelHw;
		}
		return totalHw > 0u && intelHw == totalHw;
	}
	catch (...)
	{
		return false;
	}
}

uint32_t ProbeDeviceVendorId(ID3D12Device* device) noexcept
{
	if (!device)
		return 0u;
	try
	{
		const LUID luid = device->GetAdapterLuid();
		const auto probe = adapter_identity::Probe(luid);
		if (probe.vendorId != 0)
			return probe.vendorId;
		return probe.dxgiVendorId;
	}
	catch (...)
	{
		return 0u;
	}
}

bool QueryModuleImageSize(HMODULE mod, uint32_t& imageSizeOut) noexcept
{
	imageSizeOut = 0;
	if (!mod)
		return false;
	const auto* base = reinterpret_cast<const uint8_t*>(mod);
	IMAGE_DOS_HEADER dos{};
	SIZE_T read = 0;
	if (!ReadProcessMemory(GetCurrentProcess(), base, &dos, sizeof(dos), &read) || read != sizeof(dos) ||
		dos.e_magic != IMAGE_DOS_SIGNATURE || dos.e_lfanew <= 0 || dos.e_lfanew > 0x1000)
		return false;
	IMAGE_NT_HEADERS64 nt{};
	if (!ReadProcessMemory(GetCurrentProcess(), base + dos.e_lfanew, &nt, sizeof(nt), &read) || read != sizeof(nt) ||
		nt.Signature != IMAGE_NT_SIGNATURE || nt.FileHeader.Machine != IMAGE_FILE_MACHINE_AMD64 ||
		nt.OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC)
		return false;
	imageSizeOut = nt.OptionalHeader.SizeOfImage;
	return imageSizeOut >= 0x10000u;
}

XeFgHost::VendorGateMatch ScanVendorGateInModule(HMODULE mod, uint32_t& imageSizeOut) noexcept
{
	XeFgHost::VendorGateMatch result{};
	if (!QueryModuleImageSize(mod, imageSizeOut))
		return result;

	const auto* base = reinterpret_cast<const uint8_t*>(mod);
	IMAGE_DOS_HEADER dos{};
	IMAGE_NT_HEADERS64 nt{};
	SIZE_T read = 0;
	if (!ReadProcessMemory(GetCurrentProcess(), base, &dos, sizeof(dos), &read) || read != sizeof(dos))
		return result;
	if (!ReadProcessMemory(GetCurrentProcess(), base + dos.e_lfanew, &nt, sizeof(nt), &read) || read != sizeof(nt))
		return result;

	const uint32_t secTableRva = static_cast<uint32_t>(dos.e_lfanew) + static_cast<uint32_t>(sizeof(nt));
	const unsigned secCount = std::min<unsigned>(nt.FileHeader.NumberOfSections, 96u);
	std::vector<uint8_t> secBuf;

	for (unsigned i = 0; i < secCount; ++i)
	{
		IMAGE_SECTION_HEADER sec{};
		if (!ReadProcessMemory(GetCurrentProcess(), base + secTableRva + i * sizeof(sec), &sec, sizeof(sec), &read) ||
			read != sizeof(sec))
			continue;
		if ((sec.Characteristics & IMAGE_SCN_MEM_EXECUTE) == 0 || sec.Misc.VirtualSize == 0 ||
			sec.VirtualAddress >= imageSizeOut || sec.Misc.VirtualSize > imageSizeOut - sec.VirtualAddress)
			continue;

		secBuf.resize(sec.Misc.VirtualSize);
		if (!ReadProcessMemory(GetCurrentProcess(), base + sec.VirtualAddress, secBuf.data(), secBuf.size(), &read) ||
			read != secBuf.size())
			continue;

		const auto match = XeFgHost::FindVendorGateSite(secBuf, sec.VirtualAddress);
		if (match.ambiguous)
		{
			result.found = false;
			result.ambiguous = true;
			return result;
		}
		if (match.found)
		{
			if (result.found)
			{
				result.found = false;
				result.ambiguous = true;
				return result;
			}
			result = match;
		}
	}

	return result;
}

void ApplyHostUnlockLocked(HostState& s) noexcept
{
	if (s.unlockAttempted)
		return;
	s.unlockAttempted = true;

	if (s.poisoned || !s.fgModule)
	{
		s.unlockState = s.poisoned ? "poisoned" : "no_module";
		return;
	}

	try
	{
		const auto& fgLayout = xess_layout::Get(s.fgModule, true);
		uint32_t fgImageSize = 0;
		const auto vendorGate = ScanVendorGateInModule(s.fgModule, fgImageSize);
		if (!vendorGate.found || vendorGate.ambiguous)
		{
			s.unlockState = vendorGate.ambiguous ? "vendor_gate_ambiguous" : "vendor_gate_missing";
			return;
		}

		XeFgHost::UnlockRvas rvas{};
		rvas.overrideClamp = fgLayout.Rva(XeFgHost::kRefOverrideClamp);
		rvas.defaultCeiling = fgLayout.Rva(XeFgHost::kRefDefaultCeiling);
		rvas.reportedMax = fgLayout.Rva(XeFgHost::kRefReportedMax);
		if (fgLayout.addresses.contains(XeFgHost::kRefLiveCountNoReinit))
			rvas.liveCountNoReinit = fgLayout.Rva(XeFgHost::kRefLiveCountNoReinit);

		uint8_t targetGenerated = XeFgHost::kStockMaxGenerated;
		bool patchLl = false;
		HMODULE llMod = GetModuleHandleW(L"libxell.dll");
		uint32_t llImageSize = 0;
		if (llMod && QueryModuleImageSize(llMod, llImageSize))
		{
			try
			{
				const auto& llLayout = xess_layout::Get(llMod, false);
				if (llLayout.addresses.contains(XeFgHost::kRefLlGate))
				{
					rvas.llGate = llLayout.Rva(XeFgHost::kRefLlGate);
					patchLl = true;
					targetGenerated = XeFgHost::kMaxUnlockGenerated;
				}
				else if (llLayout.addresses.contains(0xD1B0u))
				{
					targetGenerated = XeFgHost::kMaxUnlockGenerated;
				}
			}
			catch (...)
			{
				patchLl = false;
				targetGenerated = XeFgHost::kStockMaxGenerated;
			}
		}

		std::vector<XeFgHost::Patch> fgPatches;
		std::vector<XeFgHost::Patch> llPatches;
		if (!XeFgHost::BuildXeFgUnlockPatches(
				targetGenerated,
				fgLayout.fields.overrideCount,
				rvas,
				vendorGate,
				patchLl,
				fgPatches,
				llPatches))
		{
			s.unlockState = "build_rejected";
			return;
		}

		XeFgHost::Win32ImageBackend fgBackend{ reinterpret_cast<uint8_t*>(s.fgModule), fgImageSize };
		const auto fgRes = XeFgHost::InstallPatches(std::span<XeFgHost::Patch>(fgPatches), fgBackend);
		if (fgRes != XeFgHost::PatchResult::Success)
		{
			if (fgRes == XeFgHost::PatchResult::Poisoned)
				s.poisoned = true;
			s.unlockState = (fgRes == XeFgHost::PatchResult::Poisoned) ? "poisoned"
				: (fgRes == XeFgHost::PatchResult::RolledBack) ? "rolled_back" : "rejected";
			return;
		}

		if (!llPatches.empty() && llMod)
		{
			XeFgHost::Win32ImageBackend llBackend{ reinterpret_cast<uint8_t*>(llMod), llImageSize };
			const auto llRes = XeFgHost::InstallPatches(std::span<XeFgHost::Patch>(llPatches), llBackend);
			if (llRes != XeFgHost::PatchResult::Success)
			{
				const bool fgRestored = XeFgHost::RestorePatches(std::span<const XeFgHost::Patch>(fgPatches), fgBackend);
				if (llRes == XeFgHost::PatchResult::Poisoned || !fgRestored)
					s.poisoned = true;
				s.unlockState = s.poisoned ? "poisoned" : "ll_rolled_back";
				return;
			}
			s.llBackend = llBackend;
			s.appliedLlPatches = std::move(llPatches);
		}

		s.fgBackend = fgBackend;
		s.appliedFgPatches = std::move(fgPatches);
		s.unlockSucceeded = true;
		s.unlockedMax = targetGenerated;
		s.unlockState = "ok";
	}
	catch (...)
	{
		s.unlockState = "layout_unsupported";
	}
}

std::atomic<bool> gHostAttached{ false };
std::atomic<int32_t> gHostActiveModel{ 0 };
std::atomic<bool> gHostCudaEnabled{ false };
std::atomic<bool> gHostWmmaEnabled{ false };
std::atomic<uint8_t> gHostDotSupportLevel{ static_cast<uint8_t>(xefg_dp4a_perf::DotSupportLevel::None) };
std::atomic<uint32_t> gHostDotPortWaveSize{ 32u };
std::atomic<bool> gHostLinAlgPrereqs{ false };
std::atomic<bool> gHostLinAlgK16Passed{ false };
std::atomic<bool> gHostLinAlgK32Passed{ false };
std::atomic<uint8_t> gHostLinAlgShapePref{ static_cast<uint8_t>(xefg_network_port::LinAlgShapePref::Auto) };
std::atomic<bool> gHostLinAlgRtx50{ false };
std::atomic<bool> gHostNetworkPortLogged{ false };

void StoreHostWaveMatrixProbe(const xefg_wave_matrix::ProbeResult& probe) noexcept
{
	gHostDotSupportLevel.store(static_cast<uint8_t>(probe.dot.level), std::memory_order_release);
	gHostDotPortWaveSize.store(probe.dot.waveSize != 0u ? probe.dot.waveSize : 32u, std::memory_order_release);
	gHostLinAlgPrereqs.store(probe.hasLinAlgPrereqs, std::memory_order_release);
	gHostLinAlgK16Passed.store(probe.selfTestK16Passed, std::memory_order_release);
	gHostLinAlgK32Passed.store(probe.selfTestK32Passed, std::memory_order_release);
	gHostLinAlgShapePref.store(static_cast<uint8_t>(probe.shapePref), std::memory_order_release);
	gHostLinAlgRtx50.store(probe.linAlgRtx50, std::memory_order_release);
}
std::atomic<uint64_t> gHostShareGeneration{ 1 };
std::atomic<uint64_t> gHostExecuteCount{ 0u };
std::atomic<uint8_t> gHostExecRouteKind{ 0 }; // 0=none, 1=cuda, 2=wmma, 3=dxil, 4=dp4a, 5=dp4a_share_flows, 6=intel_native

const char* HostExecRouteName(uint8_t kind) noexcept
{
	switch (kind)
	{
	case 1u: return "cuda";
	case 2u: return "wmma";
	case 3u: return "dxil";
	case 4u: return "dp4a";
	case 5u: return "dp4a_share_flows";
	case 6u: return "intel_native";
	default: return "";
	}
}

void HostRouteLog(const char* stage, const std::string& fields) noexcept
{
	Log::Info("{} {}", stage, fields);
}

std::vector<unsigned char> LoadHostCudaFatbin(const std::filesystem::path& path) noexcept
{
	try
	{
		std::ifstream file(path, std::ios::binary | std::ios::ate);
		if (!file)
			return {};
		const auto size = file.tellg();
		if (size <= 0)
			return {};
		std::vector<unsigned char> bytes(static_cast<size_t>(size));
		file.seekg(0);
		return file.read(reinterpret_cast<char*>(bytes.data()), size) ? bytes : std::vector<unsigned char>{};
	}
	catch (...)
	{
		return {};
	}
}

XeFgHost::HostPathPreference ToHostPathPreference(Plugin::Path path) noexcept
{
	switch (path)
	{
	case Plugin::Path::XmxPort: return XeFgHost::HostPathPreference::XmxPort;
	case Plugin::Path::Cuda: return XeFgHost::HostPathPreference::Cuda;
	case Plugin::Path::Fallback: return XeFgHost::HostPathPreference::Fallback;
	case Plugin::Path::XmxNative: return XeFgHost::HostPathPreference::XmxNative;
	case Plugin::Path::Wmma: return XeFgHost::HostPathPreference::Wmma;
	case Plugin::Path::Dp4aPerformance: return XeFgHost::HostPathPreference::Dp4aPerformance;
	default: return XeFgHost::HostPathPreference::Auto;
	}
}

// The mod's passes in the XMX network (src/xmx/XmxPasses.h) for the frames of XeFG's own swap chain, HostXmxPasses. Upstream has them for games with
// DLSS-G only. The swap chain calls Execute for each generated frame, as FrameGenerator does. Where one call makes them all, only the splat is the mod's
struct HostPasses
{
	struct Network
	{
		std::unique_ptr<XmxPasses::Context> passes;
		uint64_t pair = 0;
	};

	std::mutex mutex; // an Execute at a time
	ID3D12Device* device = nullptr; // that XeFG was given. Null: nothing is hooked
	XmxPasses::Seen before;         // from before XeFG made anything on it: a host can have the pipelines built ahead of Init
	std::map<xefgd_handle_t, Network> networks;
	bool logged = false;
};

HostPasses& Passes()
{
	static auto* const passes = new HostPasses; // the hook can run until the process ends
	return *passes;
}

// Of model's network, 0: not known
bool HostPassesWanted(int32_t model) noexcept
{
	return (model == 0 || model == 17 || (model == MfgKernels::Dp4aModel && XmxPasses::StandIn())) &&
		Plugin::options.hostXmxPasses.load(std::memory_order_relaxed) && XmxPasses::Wanted(Plugin::options.xmxPasses.load(std::memory_order_relaxed));
}

// XeFG is about to make its pipelines for a swap chain, or the last one is gone: what it had goes once the card is through with it
void RenewHostPasses(bool over) noexcept
{
	auto& p = Passes();
	const std::scoped_lock lock(p.mutex);
	for (auto& [handle, network] : p.networks)
		if (network.passes)
			DeferredDestroy::Add(std::shared_ptr<XmxPasses::Context>(std::move(network.passes)));
	p.networks.clear();
	p.logged = false;
	if (over && std::exchange(p.device, nullptr))
		XmxPasses::ClearStatus();
}

xefgd_result_t ExecuteWithHostPasses(xefgd_handle_t context, ID3D12GraphicsCommandList* list, const xefgd_exec_params_t* params)
{
	auto& p = Passes();
	const int32_t model = XeFG::ContextModel(context);
	const bool wanted = HostPassesWanted(model);
	const std::unique_lock lock(p.mutex);
	auto known = p.networks.find(context);
	// Once they ran the network's own state has to go on being told, also with the box off
	if (!list || !params || !p.device || (!wanted && known == p.networks.end()))
		return ExecuteGuard::Original(context, list, params);
	if (known == p.networks.end())
		known = p.networks.emplace(context, HostPasses::Network{ std::make_unique<XmxPasses::Context>(p.device, p.before) }).first;
	auto& network = known->second;

	const uint32_t total = std::max<uint32_t>(1u, params->numInterpolatedFrames);
	const bool one = total == 1u || params->frameCount == 1u;
	if (params->firstFrameIndex == 0u || network.pair == 0u)
	{
		++network.pair;
		DeferredDestroy::Collect();
	}
	const auto output = XeFgHost::ResolveHostOutputDimensions(params->next.backBuffer.size.x, params->next.backBuffer.size.y,
		params->next.outputResolution[0], params->next.outputResolution[1]);

	XmxPasses::Frame frame{ network.pair, one ? params->firstFrameIndex + 1u : 1u, total };
	frame.padSplat = wanted && xefg_splat_policy::ResolveHalfInputsAndPadSplat(output.width, output.height, params->next.depth.size.x, params->next.depth.size.y,
		params->next.motionVectors.size.x, params->next.motionVectors.size.y, /*halfInputsRequested=*/false, network.passes->CanPad(), xefg_splat_policy::ReadSplatPadOverride()).padSplat;
	frame.scaleFlows = wanted && one && XeFG::SupportsInterpolationTime();
	frame.shareFlows = Plugin::options.shareFlows.load(std::memory_order_relaxed);
	// Sharper motion composes no interface
	frame.sharp = wanted && one && Plugin::options.sharpMotion.load(std::memory_order_relaxed) &&
		(!params->uiCompositionEnabled || (!params->next.hudlessColor.pResource && !params->next.uiTexture.pResource));
	frame.width = output.width;
	frame.height = output.height;
	if (one && params->pOutputBases)
	{
		frame.baseX = params->pOutputBases[params->firstFrameIndex].x;
		frame.baseY = params->pOutputBases[params->firstFrameIndex].y;
	}
	if (!std::exchange(p.logged, true))
	{
		const auto now = XmxPasses::Count();
		Log::Info("xefg_host_passes \"model\":{},\"frames\":{},\"call_frames\":{},\"splats\":{},\"stems\":{},\"output\":\"{}x{}\",\"mv\":\"{}x{}\",\"ui\":{}", model, total,
			params->frameCount, now.scales - p.before.scales, now.stems - p.before.stems, output.width, output.height, params->next.motionVectors.size.x,
			params->next.motionVectors.size.y, params->uiCompositionEnabled);
	}

	XmxPasses::Scope passes(network.passes.get(), list, frame);
	const float asked = static_cast<float>(params->firstFrameIndex + 1u) / static_cast<float>(total + 1u);
	const float time = passes.Time(asked);
	xefgd_result_t result;
	{
		const XeFG::FrameTime at(*params, time != asked ? time : 0.0f);
		result = ExecuteGuard::Original(context, list, params);
	}
	passes.Finish(result == XEFGD_RESULT_SUCCESS);
	return result;
}

// XeFG's swap chain is about to be made on device
void AttachHostPasses(ID3D12Device* device, HMODULE xefg, bool intel) noexcept
{
	if (!device || !HostPassesWanted(intel ? 17 : MfgKernels::Dp4aModel))
		return;
	auto& p = Passes();
	const std::scoped_lock lock(p.mutex);
	if (!XeFG::ExecuteAddress() || !ExecuteGuard::Install(XeFG::ExecuteAddress()) || (intel && !XmxPasses::Watch(device, xefg)))
		return;
	p.device = device;
	p.before = XmxPasses::Count();
	ExecuteGuard::SetHostAround(&ExecuteWithHostPasses);
}

// The pair's depths where the game gives integers that are the bits of its floats, as Streamline's copies in Cyberpunk 2077: XeFG would read them
// through a view of integers. As FrameGenerator.cpp's MakeReadableDepth does for games with DLSS-G
struct HostDepthFloats
{
	Microsoft::WRL::ComPtr<ID3D12Resource> copies[2]; // older, newer
	ID3D12Resource* of[2]{};                          // only compared
	bool logged = false;

	static bool Fits(const xefgd_resource_t& depth) noexcept
	{
		if (!depth.pResource)
			return false;
		const auto desc = depth.pResource->GetDesc();
		return desc.Format == DXGI_FORMAT_R32_UINT && desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.SampleDesc.Count == 1u &&
			desc.DepthOrArraySize == 1u;
	}

	// Records the copies with a pair's first generated frame. false: the depths stay as they are
	bool Record(ID3D12GraphicsCommandList* cmdList, const xefgd_exec_params_t& params)
	{
		ID3D12Resource* const sources[2] = { params.prev.depth.pResource, params.next.depth.pResource };
		if (!Fits(params.prev.depth) || !Fits(params.next.depth))
		{
			of[0] = of[1] = nullptr;
			return false;
		}
		if (params.firstFrameIndex != 0u && of[0] == sources[0] && of[1] == sources[1])
			return true;
		of[0] = of[1] = nullptr;

		Microsoft::WRL::ComPtr<ID3D12Device> device;
		if (FAILED(cmdList->GetDevice(IID_PPV_ARGS(&device))) || !device)
			return false;
		constexpr D3D12_RESOURCE_STATES kInput = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
		for (uint32_t i = 0u; i < 2u; ++i)
		{
			const auto from = sources[i]->GetDesc();
			Microsoft::WRL::ComPtr<ID3D12Device> owner;
			if (copies[i])
			{
				const auto has = copies[i]->GetDesc();
				copies[i]->GetDevice(IID_PPV_ARGS(&owner));
				if (has.Width != from.Width || has.Height != from.Height || owner.Get() != device.Get())
					DeferredDestroy::Add(std::make_shared<Microsoft::WRL::ComPtr<ID3D12Resource>>(std::move(copies[i])));
			}
			if (copies[i])
				continue;
			const D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_DEFAULT };
			D3D12_RESOURCE_DESC desc{};
			desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
			desc.Width = from.Width;
			desc.Height = from.Height;
			desc.DepthOrArraySize = 1;
			desc.MipLevels = 1;
			desc.Format = DXGI_FORMAT_R32_FLOAT;
			desc.SampleDesc.Count = 1;
			if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, kInput, nullptr, IID_PPV_ARGS(&copies[i]))) || !copies[i])
				return false;
			copies[i]->SetName(L"Host depth as floats");
		}

		const bool one = sources[0] == sources[1];
		D3D12_RESOURCE_BARRIER barriers[4]{};
		const uint32_t count = one ? 3u : 4u;
		for (uint32_t i = 0u; i < count; ++i)
		{
			barriers[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
			barriers[i].Transition = i < 2u
				? D3D12_RESOURCE_TRANSITION_BARRIER{ copies[i].Get(), 0u, kInput, D3D12_RESOURCE_STATE_COPY_DEST }
				: D3D12_RESOURCE_TRANSITION_BARRIER{ sources[i - 2u], 0u, kInput, D3D12_RESOURCE_STATE_COPY_SOURCE };
		}
		cmdList->ResourceBarrier(count, barriers);
		for (uint32_t i = 0u; i < 2u; ++i)
		{
			D3D12_TEXTURE_COPY_LOCATION to{}, from{};
			to.pResource = copies[i].Get();
			from.pResource = sources[i];
			to.Type = from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
			cmdList->CopyTextureRegion(&to, 0u, 0u, 0u, &from, nullptr);
		}
		for (uint32_t i = 0u; i < count; ++i)
			std::swap(barriers[i].Transition.StateBefore, barriers[i].Transition.StateAfter);
		cmdList->ResourceBarrier(count, barriers);
		of[0] = sources[0];
		of[1] = sources[1];
		if (!std::exchange(logged, true))
			Log::Info("Host route: the depth is of integers (R32_UINT), XeFG gets it as the floats they are");
		return true;
	}
};

// As DepthReversed was told last
std::atomic_bool gHostDepthReversed{ false };

struct HostHudTierRuntime
{
	std::mutex mutex;
	HostDepthFloats depths;
	HudTierPass pass;
	HudTier::StateMachine state;
	HudTier::Decision lastDecision{};
	XeFgHost::HostHudExecutePlan lastPlan{};
	xefgd_handle_t lastContext = nullptr;
	uint32_t width = 0;
	uint32_t height = 0;
	uint32_t diffGuardCounter = 0;
	uint32_t matchedFrameSlot = 0;
	ID3D12Resource* matchedHudless = nullptr;
	bool rawRecheckRecorded = false;
	bool hasLoggedTier = false;
	HudTier::ActiveTier loggedTier = HudTier::ActiveTier::Interpolated;
	uint32_t cleanerUiRealPair = 0;
	OpticalD3d12Policy::HudBareWait cleanerUiWait;
	bool cleanerUiFeeds = false; // XeFG gets the pictures without interface in place of the shown ones in this pair
	bool cleanerUiWaits = false; // for the other picture without interface of the pair
	HudlessMatch match;
	HudByAlpha byAlpha;
	CleanTrails trails;
	StepWatch steps;
	Microsoft::WRL::ComPtr<ID3D12Resource> ofAlpha[2]; // the pair's pictures without interface by the shown ones' alphas, where there are no others
	Microsoft::WRL::ComPtr<ID3D12Resource> adapted[2]; // the pair's pictures with the shown ones' colors, where something changes them afterwards
	ID3D12Resource* adaptedOf = nullptr; // the shown picture of the newer one. Only compared
	FineFlow::OfPair flowSize;
	bool loggedOverlay = false;
	bool loggedOverlayBackbuffer = false;
};

// Never destroyed: a static's destructor would release HudTierPass's D3D12 objects at DLL unload, after the game
// may have torn its device down
HostHudTierRuntime& HostHudRuntime()
{
	static HostHudTierRuntime* rt = new HostHudTierRuntime();
	return *rt;
}

void LogPendingHostHudOverlayExitLocked(HostHudTierRuntime& rt) noexcept
{
	HudTier::OverlayExitInfo exitInfo{};
	if (!rt.state.ConsumeOverlayExit(exitInfo))
		return;
	const char* hudlessField = rt.loggedOverlayBackbuffer ? "backbuffer" : "kept";
	if (const char* reasonField = HudTier::OverlayExitReasonField(exitInfo.reason))
	{
		Log::Info("hud_tier \"host\":true,\"state\":\"overlay_exit\",\"frames\":{},\"ms\":{},\"hudless\":\"{}\",\"reason\":\"{}\"",
			exitInfo.frames, exitInfo.durationMs, hudlessField, reasonField);
	}
	else
	{
		Log::Info("hud_tier \"host\":true,\"state\":\"overlay_exit\",\"frames\":{},\"ms\":{},\"hudless\":\"{}\"",
			exitInfo.frames, exitInfo.durationMs, hudlessField);
	}
	rt.loggedOverlay = false;
	rt.loggedOverlayBackbuffer = false;
}

void ResetHostHudRuntime() noexcept
{
	if (Log::IsProcessShuttingDown())
		return;
	auto& rt = HostHudRuntime();
	std::lock_guard lock(rt.mutex);
	rt.state.EndOverlay(GetTickCount64());
	LogPendingHostHudOverlayExitLocked(rt);
	rt.pass.ReleaseTransientScratch();
	rt.state = HudTier::StateMachine{};
	rt.lastDecision = HudTier::Decision{};
	rt.lastPlan = XeFgHost::HostHudExecutePlan{};
	rt.lastContext = nullptr;
	rt.width = 0;
	rt.height = 0;
	rt.diffGuardCounter = 0;
	rt.matchedFrameSlot = 0;
	rt.matchedHudless = nullptr;
	rt.rawRecheckRecorded = false;
	rt.hasLoggedTier = false;
	rt.loggedTier = HudTier::ActiveTier::Interpolated;
	rt.loggedOverlay = false;
	rt.loggedOverlayBackbuffer = false;
}

void RestoreXeFgDescriptorHeap(ID3D12GraphicsCommandList* cmdList, ID3D12DescriptorHeap* heap) noexcept
{
	if (cmdList && heap)
	{
		ID3D12DescriptorHeap* heaps[1] = { heap };
		cmdList->SetDescriptorHeaps(1u, heaps);
	}
}

// The whole of a texture of this size and format
bool IsWholePicture(const xefgd_resource_t& picture, uint32_t width, uint32_t height, DXGI_FORMAT format) noexcept
{
	if (!picture.pResource)
		return false;
	const auto desc = picture.pResource->GetDesc();
	return desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.SampleDesc.Count == 1u &&
		desc.Width == width && desc.Height == height && desc.Format == format &&
		picture.base.x == 0u && picture.base.y == 0u && picture.size.x == width && picture.size.y == height;
}

void PrepareHostHudPreExecute(xefgd_handle_t context, ID3D12GraphicsCommandList* cmdList,
	const xefgd_exec_params_t* params, ExecuteGuard::CallContext& outCtx) noexcept
{
	if (!cmdList || !params || Log::IsProcessShuttingDown() || ExecuteGuard::IsYielded())
		return;

	const auto requestedHudMode = static_cast<HudTier::Mode>(
		std::clamp(Plugin::options.hudTierMode.load(std::memory_order_relaxed), 0, HudTier::kHudTierModeMax));
	const bool splitCompare = Plugin::options.hudSplitCompare.load(std::memory_order_relaxed);
	if (requestedHudMode == HudTier::Mode::Off && !splitCompare)
		return;

	ID3D12Resource* bbRes = params->next.backBuffer.pResource;
	ID3D12Resource* prevBbRes = params->prev.backBuffer.pResource;
	if (!bbRes || !prevBbRes)
		return;

	const auto bbDesc = bbRes->GetDesc();
	const bool hideHudless = Plugin::options.debugHideHudless.load(std::memory_order_relaxed);
	ID3D12Resource* rawHudless = params->next.hudlessColor.pResource;

	XeFgHost::HostHudResourceInput resIn{};
	resIn.hasBackbuffer = true;
	resIn.bbTexWidth = static_cast<uint32_t>(bbDesc.Width);
	resIn.bbTexHeight = bbDesc.Height;
	resIn.bbBaseX = params->next.backBuffer.base.x;
	resIn.bbBaseY = params->next.backBuffer.base.y;
	resIn.bbSizeX = params->next.backBuffer.size.x;
	resIn.bbSizeY = params->next.backBuffer.size.y;
	resIn.bbFormat = static_cast<uint32_t>(bbDesc.Format);
	resIn.bbSampleCount = bbDesc.SampleDesc.Count;
	resIn.bbIsTex2D = (bbDesc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D);
	resIn.hideHudless = hideHudless;

	if (rawHudless)
	{
		const auto hlDesc = rawHudless->GetDesc();
		resIn.hasHudless = true;
		resIn.hudlessAliasedToBackbuffer = (rawHudless == bbRes);
		resIn.hlTexWidth = static_cast<uint32_t>(hlDesc.Width);
		resIn.hlTexHeight = hlDesc.Height;
		resIn.hlBaseX = params->next.hudlessColor.base.x;
		resIn.hlBaseY = params->next.hudlessColor.base.y;
		resIn.hlSizeX = params->next.hudlessColor.size.x;
		resIn.hlSizeY = params->next.hudlessColor.size.y;
		resIn.hlFormat = static_cast<uint32_t>(hlDesc.Format);
		resIn.hlSampleCount = hlDesc.SampleDesc.Count;
		resIn.hlIsTex2D = (hlDesc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D);
	}

	const auto assessed = XeFgHost::AssessHostHudResources(resIn);
	if (!assessed.backbufferFullTexture)
		return;

	Microsoft::WRL::ComPtr<ID3D12Device> dev;
	if (FAILED(cmdList->GetDevice(IID_PPV_ARGS(&dev))) || !dev)
		return;

	const bool prevHudlessValid = assessed.hudlessStructurallyValid && params->prev.hudlessColor.pResource != prevBbRes &&
		IsWholePicture(params->prev.hudlessColor, resIn.bbTexWidth, resIn.bbTexHeight, bbDesc.Format);

	// Whether Cleaner UI can go by the pictures without interface
	const auto bareFits = [&](const xefgd_frame_t& frame) {
		return !hideHudless && frame.hudlessColor.pResource != frame.backBuffer.pResource &&
			xefg_optical_d3d12::IsCleanerUiPicture(frame.hudlessColor, resIn.bbTexWidth, resIn.bbTexHeight) &&
			xefg_optical_d3d12::IsCleanerUiPicture(frame.backBuffer, resIn.bbTexWidth, resIn.bbTexHeight);
	};
	const bool olderFits = bareFits(params->prev), newerFits = bareFits(params->next);

	const uint64_t nowMs = GetTickCount64();
	auto& rt = HostHudRuntime();
	std::lock_guard lock(rt.mutex);

	if (context != rt.lastContext)
	{
		rt.lastContext = context;
		rt.state.NotifyTransition(nowMs);
		LogPendingHostHudOverlayExitLocked(rt);
	}

	const bool hudComputeReady = rt.pass.EnsureInitialized(dev.Get(), resIn.bbTexWidth, resIn.bbTexHeight);
	rt.width = resIn.bbTexWidth;
	rt.height = resIn.bbTexHeight;

	const bool isPairStart = (params->firstFrameIndex == 0u);
	if (isPairStart)
	{
		if (hudComputeReady && requestedHudMode != HudTier::Mode::Off)
		{
			float diffFrac = 0.0f;
			bool fromToneMatched = false;
			if (rt.pass.PollDiffFraction(diffFrac, fromToneMatched))
				rt.state.FeedHudDiffFraction(diffFrac, fromToneMatched, false, nowMs);
			float staticFrac = 0.0f;
			if (rt.pass.PollStaticFraction(staticFrac))
				rt.state.FeedStaticHudFraction(staticFrac);
		}

		if (assessed.hasGameHudless && rawHudless)
		{
			rt.state.NotifyHudlessSource(
				static_cast<uint64_t>(reinterpret_cast<uintptr_t>(rawHudless)),
				resIn.hlTexWidth, resIn.hlTexHeight, resIn.hlFormat);
		}

		const bool tier4AutoOpt = Plugin::options.hudTier4Auto.load(std::memory_order_relaxed);
		// By the frame before: a game that gives its picture without the interface has no use for them
		if (rt.lastDecision.wantsCleanerUi)
			xefg_optical_d3d12::EnsureCleanerUiPsosStarted();
		const auto optStatus = xefg_optical_d3d12::GetStatus();
		const bool cleanerUiFrozen = xefg_measure::IsMeasuringOnRoute(xefg_measure::Route::Host);
		rt.cleanerUiRealPair = OpticalD3d12Policy::NextHudPair(rt.cleanerUiRealPair, params->next.resetHistory != 0u);
		{
			xefg_optical_d3d12::CleanerUiStatsSample statsSample{};
			while (xefg_optical_d3d12::ConsumeCleanerUiStats(statsSample))
			{
				rt.state.FeedCleanerUiStats(
					statsSample.hudTiles, statsSample.dragTiles, statsSample.totalTiles,
					statsSample.movingTiles, statsSample.layerTiles,
					statsSample.consecutivePair, optStatus.cleanerUiUsable, cleanerUiFrozen, nowMs, tier4AutoOpt);
			}
			rt.state.NotifyCleanerUiRealPair(params->next.resetHistory != 0u, nowMs);
		}

		HudTier::Inputs hudInputs{};
		hudInputs.mode = requestedHudMode;
		hudInputs.hudlessUiEnabled = Plugin::options.hudlessUi.load(std::memory_order_relaxed);
		hudInputs.hasGameHudless = assessed.hasGameHudless;
		hudInputs.hudlessStructurallyValid = assessed.hudlessStructurallyValid;
		hudInputs.hudlessFormatMismatch = assessed.hudlessFormatMismatch;
		hudInputs.hasSeparateUiPlane = !hideHudless && params->next.uiTexture.pResource != nullptr;
		hudInputs.gpuComputeAvailable = hudComputeReady;
		hudInputs.toneMapMatchAvailable = hudComputeReady && HudTierPass::IsToneMapMatchSupported(bbDesc.Format);
		hudInputs.hudAlpha = hudComputeReady && prevHudlessValid && Plugin::options.hudAlphaComposite.load(std::memory_order_relaxed) &&
			IsWholePicture(params->prev.backBuffer, resIn.bbTexWidth, resIn.bbTexHeight, bbDesc.Format) && rt.pass.CanBlendAlpha(bbDesc.Format);
		hudInputs.preferNativeForWmma = false;
		hudInputs.cleanerUiUsable = optStatus.cleanerUiUsable;
		hudInputs.cleanerUiReason = !optStatus.cleanerUiReason.empty() ? optStatus.cleanerUiReason.c_str() : "unavailable";
		hudInputs.tier4AutoEnabled = tier4AutoOpt;
		hudInputs.cleanerUiFirst = tier4AutoOpt;
		hudInputs.cleanerUiByImage = newerFits && optStatus.cleanerUiByPicture;
		hudInputs.cleanerUiJudges = optStatus.cleanerUiJudges;
		hudInputs.cleanerUiFrozen = cleanerUiFrozen;
		rt.lastDecision = rt.state.Evaluate(hudInputs);
		bool sameColors = true;
		{
			// Both pictures have the game's colors, or both the shown ones'
			auto& colors = xefg_optical_d3d12::CleanerUiColors();
			colors.SetAlone(false); // it's OptiScaler's here, wherever that has it from
			const bool goesOn = rt.adaptedOf == prevBbRes && params->next.resetHistory == 0u;
			rt.adapted[0] = rt.adaptedOf == prevBbRes ? std::move(rt.adapted[1]) : nullptr;
			rt.adapted[1].Reset();
			rt.adaptedOf = bbRes;
			if (newerFits)
			{
				bool recorded = false;
				rt.adapted[1] = rt.match.Record(dev.Get(), cmdList, bbRes, rawHudless, resIn.bbTexWidth, resIn.bbTexHeight, colors, recorded);
				if (recorded)
					RestoreXeFgDescriptorHeap(cmdList, params->pDescriptorHeap);
			}
			sameColors = (rt.adapted[0] != nullptr) == (rt.adapted[1] != nullptr);
			if (sameColors && rt.adapted[1])
				colors.MatchedPair();
			rt.ofAlpha[0] = goesOn ? std::move(rt.ofAlpha[1]) : nullptr;
			rt.ofAlpha[1].Reset();
			if (const auto& vectors = params->next.motionVectors; Plugin::options.hudByAlpha.load(std::memory_order_relaxed) && !rawHudless &&
				rt.lastDecision.runCleanerUi && vectors.pResource)
			{
				HudByAlpha::Input in{};
				in.shown = bbRes;
				in.shownBefore = rt.ofAlpha[0] ? prevBbRes : nullptr;
				in.before = rt.ofAlpha[0].Get();
				in.vectors = vectors.pResource;
				in.vectorBase[0] = vectors.base.x;
				in.vectorBase[1] = vectors.base.y;
				in.vectorSize[0] = in.rendered[0] = vectors.size.x;
				in.vectorSize[1] = in.rendered[1] = vectors.size.y;
				in.vectorScale[0] = params->next.motionVectorScale[0];
				in.vectorScale[1] = params->next.motionVectorScale[1];
				in.width = resIn.bbTexWidth;
				in.height = resIn.bbTexHeight;
				bool recorded = false;
				rt.ofAlpha[1] = rt.byAlpha.Record(dev.Get(), cmdList, in, recorded);
				if (recorded)
					RestoreXeFgDescriptorHeap(cmdList, params->pDescriptorHeap);
			}
		}
		rt.cleanerUiWaits = rt.cleanerUiWait.Wait(olderFits && sameColors, newerFits) && rt.lastDecision.cleanerUiByImage;
		// Once they are known to be of use, XeFG's networks work on them (as FrameGenerator)
		rt.cleanerUiFeeds = params->next.resetHistory == 0u && rt.lastDecision.runCleanerUi && rt.lastDecision.cleanerUiByImage &&
			!rt.cleanerUiWaits && olderFits && newerFits && sameColors && optStatus.cleanerUiCanFeed && hudComputeReady;

		if (!rt.hasLoggedTier || rt.lastDecision.activeTier != rt.loggedTier)
		{
			rt.hasLoggedTier = true;
			rt.loggedTier = rt.lastDecision.activeTier;
			Log::Info("HUD protection tier (host): {} (reason: {}, diff={:.2f}%, static={:.2f}%)",
				HudTier::ActiveTierShortName(rt.lastDecision.activeTier), rt.lastDecision.reason,
				rt.state.LastDiffFraction() * 100.0f, rt.state.LastStaticFraction() * 100.0f);
		}

		if (rt.state.ConsumeRecovered())
			Log::Info("hud_tier \"host\":true,\"state\":\"recovered\",\"diff\":{:.4f}", rt.state.LastDiffFraction());
		LogPendingHostHudOverlayExitLocked(rt);

		const bool nowOverlay = rt.state.IsInOverlay();
		if (nowOverlay && !rt.loggedOverlay)
		{
			rt.loggedOverlayBackbuffer = rt.lastDecision.substituteBackbufferForHudless && assessed.canSubstituteBackbuffer;
			if (rt.loggedOverlayBackbuffer)
				Log::Info("hud_tier \"host\":true,\"state\":\"overlay\",\"diff\":{:.4f},\"hudless\":\"backbuffer\"", rt.state.LastDiffFraction());
			else
				Log::Info("hud_tier \"host\":true,\"state\":\"overlay\",\"diff\":{:.4f},\"hudless\":\"kept\",\"reason\":\"format_mismatch\"", rt.state.LastDiffFraction());
		}
		rt.loggedOverlay = nowOverlay;
		if (!nowOverlay)
			rt.loggedOverlayBackbuffer = false;

		rt.matchedHudless = nullptr;
		rt.rawRecheckRecorded = false;
		if (hudComputeReady && requestedHudMode != HudTier::Mode::Off)
			rt.pass.BeginRealFrame();
	}

	const bool adapted = rt.adapted[0] && rt.adapted[1];
	if (rt.lastDecision.cleanerUiByImage && olderFits && newerFits && (rt.adapted[0] != nullptr) == (rt.adapted[1] != nullptr))
	{
		outCtx.cleanerUiPictures[0] = adapted ? rt.adapted[0].Get() : params->prev.hudlessColor.pResource;
		outCtx.cleanerUiPictures[1] = adapted ? rt.adapted[1].Get() : params->next.hudlessColor.pResource;
	}
	else if (rt.lastDecision.runCleanerUi && !rt.lastDecision.cleanerUiByImage && rt.ofAlpha[0] && rt.ofAlpha[1])
	{
		outCtx.cleanerUiPictures[0] = rt.ofAlpha[0].Get();
		outCtx.cleanerUiPictures[1] = rt.ofAlpha[1].Get();
		outCtx.cleanerUiPicturesByAlpha = true;
	}

	XeFgHost::HostHudPlanInput planIn{};
	planIn.yielded = false;
	planIn.modeOff = (requestedHudMode == HudTier::Mode::Off);
	planIn.splitCompare = splitCompare;
	planIn.backbufferFullTexture = assessed.backbufferFullTexture;
	planIn.hasPrevBackbuffer = (prevBbRes != nullptr);
	planIn.hudComputeReady = hudComputeReady;
	planIn.hasOutputs = (params->ppOutputs != nullptr);
	planIn.numInterpolatedFrames = params->numInterpolatedFrames;
	planIn.firstFrameIndex = params->firstFrameIndex;
	planIn.paramFrameCount = params->frameCount;
	planIn.uiCompositionEnabled = (params->uiCompositionEnabled != 0u);
	planIn.canSubstituteBackbuffer = assessed.canSubstituteBackbuffer;
	planIn.canUseHudlessAsScene = assessed.hudlessStructurallyValid && prevHudlessValid;
	planIn.hasCompositeHudless = assessed.hasGameHudless && (assessed.hudlessStructurallyValid || assessed.hudlessFormatMismatch);
	planIn.useXeFgNativeUi = rt.lastDecision.useXeFgNativeUi;
	planIn.useHudlessAsSceneSource = rt.lastDecision.useHudlessAsSceneSource || rt.cleanerUiFeeds;
	planIn.substituteBackbufferForHudless = rt.lastDecision.substituteBackbufferForHudless;
	planIn.runToneMapMatch = rt.lastDecision.runToneMapMatch;
	planIn.runHudDiffGuard = rt.lastDecision.runHudDiffGuard;
	planIn.runStaticHudUpdate = rt.lastDecision.runStaticHudUpdate;
	planIn.runHudDiffComposite = rt.lastDecision.runHudDiffComposite;
	planIn.runStaticHudComposite = rt.lastDecision.runStaticHudComposite;

	const auto plan = XeFgHost::PlanHostHudExecute(planIn);
	rt.lastPlan = plan;
	if (!plan.eligible)
		return;

	constexpr D3D12_RESOURCE_STATES kInputState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
	bool recordedPreCompute = false;
	if (plan.isPairStart && hudComputeReady)
	{
		if (plan.runToneMapMatch && rawHudless && !hideHudless)
		{
			rt.matchedFrameSlot ^= 1u;
			const int32_t tmMode = std::clamp(Plugin::options.toneMapMatchMode.load(std::memory_order_relaxed), 0, 2);
			rt.matchedHudless = rt.pass.RecordToneMapMatch(cmdList, rt.matchedFrameSlot, /*wantShared=*/false,
				bbRes, kInputState, rawHudless, kInputState, kInputState, tmMode, /*forceRefit=*/false);
			recordedPreCompute = true;
		}
		if (rt.lastDecision.runRawRecheck && rawHudless && !hideHudless && rt.state.ShouldRunRawRecheck(nowMs))
		{
			rt.pass.RecordHudDiffGuard(cmdList, bbRes, kInputState, rawHudless, kInputState);
			rt.rawRecheckRecorded = true;
			recordedPreCompute = true;
		}
		else if (plan.runHudDiffGuard && rawHudless && !hideHudless && rt.state.ShouldRunDiffGuard(++rt.diffGuardCounter))
		{
			rt.pass.RecordHudDiffGuard(cmdList, bbRes, kInputState, rawHudless, kInputState);
			recordedPreCompute = true;
		}
		if (plan.runStaticHudUpdate)
		{
			rt.pass.RecordStaticHudUpdate(cmdList, bbRes, kInputState, prevBbRes, kInputState, params->next.resetHistory != 0u);
			recordedPreCompute = true;
		}
	}
	if (recordedPreCompute)
		RestoreXeFgDescriptorHeap(cmdList, params->pDescriptorHeap);

	if (plan.patchDisableNativeUi || plan.patchSubstituteBackbufferForHudless || plan.patchUseHudlessAsScene)
	{
		outCtx.patchedExecParams = *params;
		outCtx.hasPatchedExecParams = true;
		if (plan.patchUseHudlessAsScene)
		{
			outCtx.patchedExecParams.prev.backBuffer = params->prev.hudlessColor;
			outCtx.patchedExecParams.next.backBuffer = params->next.hudlessColor;
			if (rt.cleanerUiFeeds && adapted)
			{
				outCtx.patchedExecParams.prev.backBuffer.pResource = rt.adapted[0].Get();
				outCtx.patchedExecParams.next.backBuffer.pResource = rt.adapted[1].Get();
			}
		}
		if (plan.patchDisableNativeUi)
			outCtx.patchedExecParams.uiCompositionEnabled = 0u;
		if (plan.patchSubstituteBackbufferForHudless)
		{
			outCtx.patchedExecParams.prev.hudlessColor = params->prev.backBuffer;
			outCtx.patchedExecParams.next.hudlessColor = params->next.backBuffer;
		}
	}

	if (rt.cleanerUiFeeds && plan.patchUseHudlessAsScene && outCtx.cleanerUiPictures[1])
	{
		outCtx.cleanerUiShown[0] = prevBbRes;
		outCtx.cleanerUiShown[1] = bbRes;
		outCtx.composedBefore = xefg_optical_d3d12::GetStatus().committed;
		outCtx.runHostHudPost = true;
	}
	if (plan.runHudDiffComposite || plan.runStaticHudComposite || plan.runSplitCompare)
		outCtx.runHostHudPost = true;
}

bool IsHostReadsDoneEligible() noexcept;

// Behind something that moves, and at the picture's edges, into the frames that a call made: what only one of the two real ones has (CleanTrails.h)
void CleanHostTrails(HostHudTierRuntime& rt, ID3D12GraphicsCommandList* cmdList, const xefgd_exec_params_t& params) noexcept
{
	if (!Plugin::options.cleanTrails.load(std::memory_order_relaxed) || params.next.resetHistory != 0u || !params.next.backBuffer.pResource)
		return;
	const auto desc = params.next.backBuffer.pResource->GetDesc();
	const auto width = static_cast<uint32_t>(desc.Width), height = desc.Height;
	const bool floats = rt.depths.of[0] && rt.depths.of[0] == params.prev.depth.pResource && rt.depths.of[1] == params.next.depth.pResource;
	const auto fits = [&](const xefgd_frame_t& f) {
		return IsWholePicture(f.backBuffer, width, height, desc.Format) && f.depth.pResource && f.depth.size.x && f.depth.size.y;
	};
	const auto& vectors = params.next.motionVectors;
	Microsoft::WRL::ComPtr<ID3D12Device> device;
	if (!fits(params.prev) || !fits(params.next) || !vectors.pResource || vectors.size.x != params.next.depth.size.x || vectors.size.y != params.next.depth.size.y ||
		FAILED(cmdList->GetDevice(IID_PPV_ARGS(&device))) || !device)
	{
		CleanTrails::Say(CleanTrails::State::NotHere);
		return;
	}
	const auto bare = [&](const xefgd_frame_t& f) {
		return !Plugin::options.debugHideHudless.load(std::memory_order_relaxed) && f.hudlessColor.pResource != f.backBuffer.pResource &&
			IsWholePicture(f.hudlessColor, width, height, desc.Format);
	};
	const bool alone = bare(params.prev) && bare(params.next);
	const auto side = [&](const xefgd_frame_t& f, uint32_t which) {
		CleanTrails::Side s{};
		s.picture = f.backBuffer.pResource;
		s.alone = alone ? f.hudlessColor.pResource : nullptr;
		s.vectors = which ? vectors.pResource : nullptr; // XeFG reads the newer frame's only, and the older one's needn't be good for anything
		s.depth = floats ? rt.depths.copies[which].Get() : f.depth.pResource;
		s.vectorBase[0] = which ? vectors.base.x : 0u;
		s.vectorBase[1] = which ? vectors.base.y : 0u;
		s.vectorSize[0] = f.depth.size.x;
		s.vectorSize[1] = f.depth.size.y;
		s.depthBase[0] = f.depth.base.x;
		s.depthBase[1] = f.depth.base.y;
		s.vectorScale[0] = params.next.motionVectorScale[0];
		s.vectorScale[1] = params.next.motionVectorScale[1];
		return s;
	};
	CleanTrails::Input in{};
	in.now = side(params.next, 1u);
	in.before = side(params.prev, 0u);
	in.inverted = gHostDepthReversed.load(std::memory_order_relaxed);
	in.nearPlane = 1.0f;
	in.farPlane = CleanTrailsPolicy::FarOf(params.next.projectionMatrix, in.inverted);
	in.width = width;
	in.height = height;
	in.show = Plugin::options.ghostBusterShow.load(std::memory_order_relaxed);
	if (!rt.trails.Record(device.Get(), cmdList, in))
		return;
	const uint32_t total = params.numInterpolatedFrames, end = params.frameCount ? std::min<uint32_t>(params.firstFrameIndex + params.frameCount, total) : total;
	for (uint32_t i = params.firstFrameIndex; i < end; ++i)
		rt.trails.Fill(cmdList, params.ppOutputs[i], static_cast<float>(i + 1u) / static_cast<float>(total + 1u));
	RestoreXeFgDescriptorHeap(cmdList, params.pDescriptorHeap);
}

// How far the picture goes in each of the steps, for the log (StepWatch.h)
void WatchHostSteps(HostHudTierRuntime& rt, ID3D12GraphicsCommandList* cmdList, const xefgd_exec_params_t& params) noexcept
{
	Microsoft::WRL::ComPtr<ID3D12Device> device;
	if (!rt.steps.Wants() || params.next.resetHistory != 0u || !params.next.backBuffer.pResource || FAILED(cmdList->GetDevice(IID_PPV_ARGS(&device))))
		return;
	const auto desc = params.next.backBuffer.pResource->GetDesc();
	const auto width = static_cast<uint32_t>(desc.Width), height = desc.Height;
	if (!IsWholePicture(params.prev.backBuffer, width, height, desc.Format) || !IsWholePicture(params.next.backBuffer, width, height, desc.Format))
		return;
	const uint32_t total = params.numInterpolatedFrames, end = params.frameCount ? std::min<uint32_t>(params.firstFrameIndex + params.frameCount, total) : total;
	for (uint32_t i = params.firstFrameIndex; i < end; ++i)
		rt.steps.Frame(device.Get(), cmdList, i + 1u, total, params.ppOutputs[i], params.prev.backBuffer.pResource, params.next.backBuffer.pResource);
}

void PostHostHudExecute(xefgd_handle_t /*context*/, ID3D12GraphicsCommandList* cmdList,
	const xefgd_exec_params_t* origParams, xefgd_result_t result, const ExecuteGuard::CallContext& ctx) noexcept
{
	if (result == XEFGD_RESULT_SUCCESS)
		xefg_cuda::NoteDeltaWarpD3d12Execute();
	if (ctx.hostPerfRequested)
	{
		const bool active = ctx.shareFlows || ctx.padSplat || ctx.dp4aDotPort;
		xefg_dp4a_perf::NoteExecuteOutcome(ctx.hostPerfActive, active, result != XEFGD_RESULT_SUCCESS, ctx.guardException);
	}
	if (ctx.runCleanerUi && !xefg_measure::IsMeasuringOnRoute(xefg_measure::Route::Host))
	{
		const bool committed = xefg_optical_d3d12::GetStatus().cleanerUiFrames > ctx.cleanerUiFramesBefore;
		auto& rt = HostHudRuntime();
		std::lock_guard lock(rt.mutex);
		rt.state.NotifyCleanerUiCommit(committed);
	}
	if (!ctx.runHostHudPost)
		return;
	if (QueueHooks::IsProbeEnabled() && origParams)
	{
		const uint32_t totalFrames = std::max<uint32_t>(1u, origParams->numInterpolatedFrames);
		const uint32_t idx1 = std::min<uint32_t>(origParams->firstFrameIndex + 1u, totalFrames);
		QueueHooks::OnEvalEnd(cmdList, idx1, totalFrames);
	}
	if (result != XEFGD_RESULT_SUCCESS || !cmdList || !origParams || !origParams->ppOutputs || Log::IsProcessShuttingDown())
		return;

	ID3D12Resource* bbRes = origParams->next.backBuffer.pResource;
	if (!bbRes)
		return;

	auto& rt = HostHudRuntime();
	std::lock_guard lock(rt.mutex);
	CleanHostTrails(rt, cmdList, *origParams);
	const struct AtTheEnd
	{
		HostHudTierRuntime& rt;
		ID3D12GraphicsCommandList* list;
		const xefgd_exec_params_t& params;
		~AtTheEnd() { WatchHostSteps(rt, list, params); }
	} watch{ rt, cmdList, *origParams };
	if (!rt.pass.Available() || !rt.lastPlan.eligible)
		return;

	const auto& plan = rt.lastPlan;
	const bool hideHudless = Plugin::options.debugHideHudless.load(std::memory_order_relaxed);
	ID3D12Resource* rawHudless = hideHudless ? nullptr : origParams->next.hudlessColor.pResource;
	const bool adapted = rt.cleanerUiFeeds && rt.adapted[0] && rt.adapted[1];
	ID3D12Resource* compositeHudless = (rt.lastDecision.runToneMapMatch && rt.matchedHudless)
		? rt.matchedHudless
		: adapted && rawHudless ? rt.adapted[1].Get() : rawHudless;
	const bool fromToneMatched = rt.lastDecision.runToneMapMatch && (rt.matchedHudless != nullptr);
	const bool debugMagenta = Plugin::options.hudDebugMagenta.load(std::memory_order_relaxed);
	// The frame before, for HUD alpha blending: only when the generated ones are of the scene without the interface
	const bool withBefore = plan.patchUseHudlessAsScene &&
		IsWholePicture(origParams->prev.backBuffer, rt.width, rt.height, bbRes->GetDesc().Format);
	const float splitPos = Plugin::options.hudSplitPos.load(std::memory_order_relaxed);

	constexpr D3D12_RESOURCE_STATES kInputState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
	constexpr D3D12_RESOURCE_STATES kOutputState = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

	// XeFG's own composition has no interface where it got the pictures without: it gets the newer frame's
	const bool interfaceMissing = ctx.cleanerUiShown[1] && xefg_optical_d3d12::GetStatus().committed < ctx.composedBefore + plan.outCount;

	bool didDispatch = false;
	const uint32_t outEnd = std::min<uint32_t>(plan.outFirst + plan.outCount, origParams->numInterpolatedFrames);
	for (uint32_t i = plan.outFirst; i < outEnd; ++i)
	{
		ID3D12Resource* outTex = origParams->ppOutputs[i];
		if (!outTex)
			continue;
		const auto outDesc = outTex->GetDesc();
		if (outDesc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D ||
			outDesc.SampleDesc.Count != 1u ||
			static_cast<uint32_t>(outDesc.Width) != rt.width ||
			outDesc.Height != rt.height ||
			!HudTierPass::IsUavCompatibleFormat(outDesc.Format))
			continue;

		const bool updateDiffCounter = (i == 0u) && !rt.rawRecheckRecorded;
		if (plan.runHudDiffComposite && plan.runStaticHudComposite && compositeHudless && rt.pass.HasHybridComposite())
		{
			rt.pass.RecordHybridHudComposite(cmdList, bbRes, kInputState,
				compositeHudless, kInputState, outTex, kOutputState,
				updateDiffCounter, debugMagenta, fromToneMatched);
			didDispatch = true;
		}
		else
		{
			if ((plan.runHudDiffComposite || interfaceMissing) && compositeHudless)
			{
				const bool useHudAlpha = Plugin::options.hudAlphaComposite.load(std::memory_order_relaxed);
				const bool debugAlphaGray = Plugin::options.hudDebugAlphaGray.load(std::memory_order_relaxed);
				rt.pass.RecordHudDiffComposite(cmdList, bbRes, kInputState,
					compositeHudless, kInputState, outTex, kOutputState,
					updateDiffCounter, debugMagenta, fromToneMatched,
					useHudAlpha, debugAlphaGray, withBefore ? origParams->prev.backBuffer.pResource : nullptr,
					!withBefore ? nullptr : adapted ? rt.adapted[0].Get() : origParams->prev.hudlessColor.pResource);
				didDispatch = true;
			}
			if (plan.runStaticHudComposite)
			{
				rt.pass.RecordStaticHudComposite(cmdList, bbRes, kInputState,
					outTex, kOutputState, debugMagenta);
				didDispatch = true;
			}
		}

		if (plan.runSplitCompare)
		{
			rt.pass.RecordSplitCompare(cmdList, bbRes, kInputState, outTex, kOutputState, splitPos);
			didDispatch = true;
		}
	}

	if (didDispatch)
		RestoreXeFgDescriptorHeap(cmdList, origParams->pDescriptorHeap);
}

bool PrepareHostExecute(xefgd_handle_t context, ID3D12GraphicsCommandList* cmdList,
	const xefgd_exec_params_t* params, ExecuteGuard::CallContext& outCtx) noexcept
{
	if (!cmdList || !params || !gHostAttached.load(std::memory_order_acquire))
		return false;

	gHostExecuteCount.fetch_add(1u, std::memory_order_relaxed);
	if (params->firstFrameIndex == 0u)
		Pacing::HostPresentWait::OnGamePicture();
	if (params->firstFrameIndex == 0u && xemfg_warp::host::Take(cmdList, *params))
		RestoreXeFgDescriptorHeap(cmdList, params->pDescriptorHeap);

	{
		const uint32_t mTotal = std::max<uint32_t>(1u, params->numInterpolatedFrames);
		const uint32_t mIdx1 = std::min<uint32_t>(params->firstFrameIndex + 1u, mTotal);
		if (mIdx1 == 1u && xefg_measure::WantsRealFrames())
		{
			static std::atomic<uint64_t> sHostMeasureFrameSeq{ 0u };
			xefg_ab::FeatureFrameInfo mInfo{};
			mInfo.realFrameId = sHostMeasureFrameSeq.fetch_add(1u, std::memory_order_relaxed) + 1u;
			mInfo.mult = mTotal + 1u;
			uint32_t bw = 0u, bh = 0u;
			if (params->next.backBuffer.pResource)
			{
				const auto d = params->next.backBuffer.pResource->GetDesc();
				bw = static_cast<uint32_t>(d.Width);
				bh = d.Height;
			}
			mInfo.width = bw;
			mInfo.height = bh;
			mInfo.resetHistory = (params->next.resetHistory != 0u);
			mInfo.fgActive = true;
			xefg_measure::SessionMeta mMeta{};
			mMeta.gpu = xefg_wmma::Snapshot().gpuName;
			Microsoft::WRL::ComPtr<ID3D12Device> mDevice;
			if (cmdList && SUCCEEDED(cmdList->GetDevice(IID_PPV_ARGS(&mDevice))))
			{
				mMeta.driver = xefg_measure::DriverVersion(mDevice.Get());
				mMeta.card = xefg_measure::CardOf(mDevice.Get());
			}
			mMeta.mult = mTotal + 1u;
			mMeta.width = bw;
			mMeta.height = bh;
			xefg_measure::OnRealFrame(xefg_measure::Route::Host, mInfo, mMeta);
		}
	}

	if (params->next.resetHistory != 0u || xefg_measure::IsOverlapSuspended())
		QueueHooks::NotifyOverlapSkipPair();
	if (QueueHooks::IsProbeOrOverlapActive())
	{
		const uint32_t totalFrames = std::max<uint32_t>(1u, params->numInterpolatedFrames);
		const uint32_t idx1 = std::min<uint32_t>(params->firstFrameIndex + 1u, totalFrames);
		bool hostInputsCaptured = false;
		if (params->next.backBuffer.pResource && params->next.depth.pResource && params->next.motionVectors.pResource)
		{
			const bool uiOk = (params->uiCompositionEnabled == 0u) ||
				(params->next.hudlessColor.pResource != nullptr || params->next.uiTexture.pResource != nullptr);
			if (uiOk)
			{
				hostInputsCaptured = IsHostReadsDoneEligible();
			}
		}
		Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> unwrapped;
		single_overlay::native::Unwrap<ID3D12GraphicsCommandList>(cmdList, unwrapped);
		QueueHooks::OnEvalStart(cmdList, unwrapped.Get(), idx1, totalFrames, /*isHost=*/true, hostInputsCaptured);
		outCtx.runHostHudPost = true;
	}

	int32_t model = context ? XeFG::ContextModel(context) : 0;
	if (model == 0)
		model = gHostActiveModel.load(std::memory_order_acquire);

	XeFgHost::HostExecuteInput in{};
	in.hostAttached = true;
	in.yielded = ExecuteGuard::IsYielded();
	in.model = model;
	in.cudaEnabled = gHostCudaEnabled.load(std::memory_order_acquire) && xefg_cuda::Enabled();
	in.wmmaEnabled = gHostWmmaEnabled.load(std::memory_order_acquire) && xefg_wmma::Enabled();
	in.wmmaUsesD3D12Override = xefg_wmma::NativeWmmaActive() || xefg_wmma::UsesD3D12Dot4Override();
	const auto hostPath = Plugin::options.path.load(std::memory_order_relaxed);
	const bool hostDp4aDegraded = (hostPath == Plugin::Path::Dp4aPerformance) && xefg_dp4a_perf::IsDegradedToFallback();
	const auto hostRuntimePath = hostDp4aDegraded ? Plugin::Path::Fallback : hostPath;
	const auto hostDp4aFeat = xefg_dp4a_perf::ResolveDp4aFeatures({
		static_cast<int32_t>(hostRuntimePath),
		Plugin::options.shareFlows.load(std::memory_order_relaxed),
		Plugin::options.shareFlowsExplicit.load(std::memory_order_relaxed),
		-1
	});
	const bool ownPasses = HostPassesWanted(model) && ExecuteGuard::HasHostAround(); // they share the flows and pad the splat themselves
	in.shareFlowsEnabled = hostDp4aFeat.wantShareFlows && !ownPasses;
	in.numInterpolatedFrames = params->numInterpolatedFrames;
	in.firstFrameIndex = params->firstFrameIndex;
	in.paramFrameCount = params->frameCount;

	const auto action = XeFgHost::SelectHostExecuteAction(in);
	static std::atomic<bool> firstExecuteLogged{ false };
	if (!firstExecuteLogged.exchange(true, std::memory_order_acq_rel))
	{
		Log::Info("xefg_host_execute \"first_call\":true,\"model\":{},\"action\":{},\"per_batch\":{},\"frames\":{},\"call_frames\":{}",
			model, static_cast<int>(action.kind), action.perBatch ? "true" : "false",
			in.numInterpolatedFrames, in.paramFrameCount);
	}

	// v17r76: Evaluate padded splat BEFORE branching on action.kind so HostExecuteKind::None
	// (e.g. DXIL fallback on NVIDIA/AMD when CUDA/WMMA is inactive) can open a padSplat-only recording.
	const auto outDims = XeFgHost::ResolveHostOutputDimensions(
		params->next.backBuffer.size.x, params->next.backBuffer.size.y,
		params->next.outputResolution[0], params->next.outputResolution[1]);
	const uint32_t depthW = params->next.depth.size.x;
	const uint32_t depthH = params->next.depth.size.y;
	const uint32_t mvW = params->next.motionVectors.size.x;
	const uint32_t mvH = params->next.motionVectors.size.y;
	const bool paddedReady = xefg_wmma::PaddedSplatReadyFor(model);
	const auto splatOverride = xefg_splat_policy::ReadSplatPadOverride();
	const auto splatDecision = xefg_splat_policy::ResolveHalfInputsAndPadSplat(
		outDims.width, outDims.height, depthW, depthH, mvW, mvH,
		/*halfInputsRequested=*/false, paddedReady, splatOverride);
	// Model 18 follows the DLSSG path's DP4A gate: it pads unless XEFG_SPLAT_PAD=0, and not where DP4A Performance fell back
	bool policyPadSplat = splatDecision.padSplat;
	if (model == MfgKernels::Dp4aModel)
	{
		const auto padFeat = xefg_dp4a_perf::ResolveDp4aFeatures({
			static_cast<int32_t>(hostRuntimePath),
			Plugin::options.shareFlows.load(std::memory_order_relaxed),
			Plugin::options.shareFlowsExplicit.load(std::memory_order_relaxed),
			static_cast<int8_t>(splatOverride),
			hostDp4aDegraded,
			xefg_optical_d3d12::WantsColumnSplat()
		});
		if (!padFeat.allowPaddedSplat)
			policyPadSplat = false;
	}
	const bool effectivePadSplat = !ownPasses && XeFgHost::ShouldApplyHostPadSplat(
		action.kind, policyPadSplat, in.yielded);

	if (context)
	{
		bool shouldLogSplat = false;
		{
			auto& s = State();
			std::lock_guard lock(s.mutex);
			auto& entry = s.splatInputsLogged[context];
			if (!entry.logged || (!entry.loggedReady && paddedReady))
			{
				entry.logged = true;
				entry.loggedReady = paddedReady;
				shouldLogSplat = true;
			}
		}
		if (shouldLogSplat)
		{
			const char* overrideStr = (splatOverride == xefg_splat_policy::SplatPadOverride::ForceOn) ? "on"
				: ((splatOverride == xefg_splat_policy::SplatPadOverride::ForceOff) ? "off" : "auto");
			Log::Info("splat_inputs \"backbuffer\":\"{}x{}\",\"depth\":\"{}x{}\",\"mv\":\"{}x{}\",\"smallInputs\":{},\"padSplat\":{},\"paddedReady\":{},\"cuda\":{},\"override\":\"{}\",\"path\":\"host\"",
				outDims.width, outDims.height, depthW, depthH, mvW, mvH,
				splatDecision.smallInputs ? "true" : "false",
				effectivePadSplat ? "true" : "false",
				paddedReady ? "true" : "false",
				(action.kind == XeFgHost::HostExecuteKind::AdoptCuda) ? "true" : "false",
				overrideStr);
		}
	}

	const auto hostNetPortPref = xefg_network_port::ClampBackendPref(
		Plugin::options.networkPortBackend.load(std::memory_order_relaxed));
	const bool hostModel16UNet = model == MfgKernels::MfgModel && Plugin::options.model16UNet.load(std::memory_order_relaxed);
	const auto hostNetPortDecision = xefg_network_port::ResolveNetworkPortBackend({
		static_cast<int32_t>(hostRuntimePath),
		model,
		/*isD3D12=*/true,
		hostDp4aDegraded,
		xefg_dp4a_perf::IsDisabledByEnv(),
		xefg_dp4a_perf::IsPortDisabledByEnv(),
		hostNetPortPref,
		static_cast<xefg_dp4a_perf::DotSupportLevel>(gHostDotSupportLevel.load(std::memory_order_acquire)),
		gHostDotPortWaveSize.load(std::memory_order_acquire),
		gHostLinAlgPrereqs.load(std::memory_order_acquire),
		gHostLinAlgK16Passed.load(std::memory_order_acquire),
		gHostLinAlgK32Passed.load(std::memory_order_acquire),
		static_cast<xefg_network_port::LinAlgShapePref>(gHostLinAlgShapePref.load(std::memory_order_acquire)),
		gHostLinAlgRtx50.load(std::memory_order_acquire),
		hostModel16UNet,
		hostModel16UNet && xefg_wmma::MatrixNetworksRun()
	});
	xefg_dp4a_port::SetTimed(hostNetPortPref == xefg_network_port::NetworkPortBackendPref::Auto);
	if ((model == MfgKernels::Dp4aModel || hostModel16UNet) && !gHostNetworkPortLogged.exchange(true, std::memory_order_acq_rel))
	{
		Log::Info("network_port {}", xefg_network_port::FormatNetworkPortLog(hostNetPortDecision, hostNetPortPref));
	}
	const bool hostDotPortActive =
		(hostNetPortDecision.backend != xefg_network_port::NetworkPortBackend::None);
	const uint32_t hostDotWaveSize = hostNetPortDecision.dotWaveSize;
	const uint8_t hostPortBackend = static_cast<uint8_t>(hostNetPortDecision.backend);
	const uint8_t hostLinAlgShape = static_cast<uint8_t>(hostNetPortDecision.linAlgShape);
	const bool hostLinAlgRtx50 = hostNetPortDecision.linAlgRtx50;

	outCtx = {};
	outCtx.model = static_cast<uint32_t>(model);
	outCtx.pairFirst = params->firstFrameIndex + 1u;
	outCtx.pairFrames = params->numInterpolatedFrames;
	const bool hostOpticalD3d12 = !in.yielded && xefg_optical_d3d12::IsEnabledOrProbe();
	bool hasRouteWork = false;

	if (action.kind == XeFgHost::HostExecuteKind::None)
	{
		if (model == MfgKernels::MfgModel)
			gHostExecRouteKind.store(3u, std::memory_order_relaxed);
		else if (model == MfgKernels::Dp4aModel)
			gHostExecRouteKind.store(4u, std::memory_order_relaxed);
		if (effectivePadSplat || hostDotPortActive || hostOpticalD3d12)
		{
			outCtx.frameIndex = params->firstFrameIndex;
			outCtx.frameCount = params->frameCount;
			outCtx.padSplat = effectivePadSplat;
			outCtx.dp4aDotPort = hostDotPortActive;
			outCtx.dp4aDotWaveSize = hostDotWaveSize;
			outCtx.dp4aPortBackend = hostPortBackend;
			outCtx.dp4aLinAlgShape = hostLinAlgShape;
			outCtx.dp4aLinAlgRtx50 = hostLinAlgRtx50;
			outCtx.opticalD3d12 = hostOpticalD3d12;
			outCtx.flowTime = 0.0f;
			hasRouteWork = true;
		}
	}
	else
	{
		outCtx.frameIndex = action.frameIndex;
		outCtx.frameCount = action.frameCount;
		switch (action.kind)
		{
		case XeFgHost::HostExecuteKind::AdoptCuda:
			outCtx.adoptCuda = true;
			outCtx.padSplat = effectivePadSplat;
			outCtx.opticalD3d12 = hostOpticalD3d12;
			gHostExecRouteKind.store(1u, std::memory_order_relaxed);
			hasRouteWork = true;
			break;
		case XeFgHost::HostExecuteKind::WmmaD3D12:
			outCtx.tryDot4 = true;
			outCtx.padSplat = effectivePadSplat;
			outCtx.dp4aDotPort = hostDotPortActive;
			outCtx.dp4aDotWaveSize = hostDotWaveSize;
			outCtx.dp4aPortBackend = hostPortBackend;
			outCtx.dp4aLinAlgShape = hostLinAlgShape;
			outCtx.dp4aLinAlgRtx50 = hostLinAlgRtx50;
			outCtx.opticalD3d12 = hostOpticalD3d12;
			gHostExecRouteKind.store(2u, std::memory_order_relaxed);
			hasRouteWork = true;
			break;
		case XeFgHost::HostExecuteKind::ShareFlows:
			outCtx.shareFlows = true;
			outCtx.shareFlowsMode = action.perBatch
				? ExecuteGuard::ShareFlowsMode::PerBatch
				: ExecuteGuard::ShareFlowsMode::PerFrame;
			outCtx.shareGeneration = gHostShareGeneration.load(std::memory_order_acquire);
			outCtx.flowTime = FallbackFlowScale::ComputeFlowTime(
				0.0f, action.frameIndex, action.frameCount, /*forceMultiGen=*/true);
			outCtx.dp4aDotPort = hostDotPortActive;
			outCtx.dp4aDotWaveSize = hostDotWaveSize;
			outCtx.dp4aPortBackend = hostPortBackend;
			outCtx.dp4aLinAlgShape = hostLinAlgShape;
			outCtx.dp4aLinAlgRtx50 = hostLinAlgRtx50;
			outCtx.opticalD3d12 = hostOpticalD3d12;
			gHostExecRouteKind.store(5u, std::memory_order_relaxed);
			hasRouteWork = (outCtx.flowTime > 0.0f) || outCtx.dp4aDotPort || hostOpticalD3d12;
			break;
		default:
			break;
		}
	}

	PrepareHostHudPreExecute(context, cmdList, params, outCtx);
	if (!in.yielded && Plugin::options.cleanTrails.load(std::memory_order_relaxed))
		outCtx.runHostHudPost = true;
	{
		auto& rt = HostHudRuntime();
		std::lock_guard lock(rt.mutex);
		if (params->firstFrameIndex == 0u && !in.yielded)
			rt.steps.Next();
		if (rt.steps.Wants() && !in.yielded)
			outCtx.runHostHudPost = true;
		if (const uint32_t scales = rt.flowSize.For(params->firstFrameIndex, Plugin::options.fineFlow.load(std::memory_order_relaxed), model); scales != 0u && params->networkScales == 0u)
		{
			if (!outCtx.hasPatchedExecParams)
				outCtx.patchedExecParams = *params;
			outCtx.hasPatchedExecParams = true;
			outCtx.patchedExecParams.networkScales = scales;
		}
		if (!in.yielded && rt.depths.Record(cmdList, *params))
		{
			if (!outCtx.hasPatchedExecParams)
				outCtx.patchedExecParams = *params;
			outCtx.hasPatchedExecParams = true;
			outCtx.patchedExecParams.prev.depth.pResource = rt.depths.copies[0].Get();
			outCtx.patchedExecParams.next.depth.pResource = rt.depths.copies[1].Get();
		}
		outCtx.realPair = rt.cleanerUiRealPair;
		outCtx.pairReset = (params->next.resetHistory != 0u);
		// With the protection off the last decision is an old one
		const bool hudOn = hostOpticalD3d12 && Plugin::options.hudTierMode.load(std::memory_order_relaxed) != static_cast<int32_t>(HudTier::Mode::Off);
		if (!hudOn) // nothing is counted then: what is known when it's turned on again would be of long ago
			rt.cleanerUiRealPair = OpticalD3d12Policy::NextHudPair(rt.cleanerUiRealPair, true);
		outCtx.runCleanerUi = hudOn && rt.lastDecision.runCleanerUi && !rt.cleanerUiWaits;
		outCtx.runCleanerUiProbe = hudOn && rt.lastDecision.runCleanerUiProbe;
		xefg_optical_d3d12::SetCleanerUiNeedsComposition(hudOn && rt.lastDecision.wantsCleanerUi);
		if (outCtx.runCleanerUi)
			outCtx.cleanerUiFramesBefore = xefg_optical_d3d12::GetStatus().cleanerUiFrames;
		outCtx.cleanerUiLayer = Plugin::options.cleanerUiLayer.load(std::memory_order_relaxed);
	}
	// Host calls Execute directly, bypassing FrameGenerator::Interpolate.
	outCtx.hostPerfRequested = model == MfgKernels::Dp4aModel && !in.yielded &&
		hostPath == Plugin::Path::Dp4aPerformance;
	outCtx.hostPerfActive = outCtx.hostPerfRequested && !hostDp4aDegraded;
	return hasRouteWork || outCtx.hasPatchedExecParams || outCtx.runHostHudPost || outCtx.hostPerfRequested;
}

void ProbeHostHardwareRoutesLocked(HostState& s, ID3D12Device* device, uint32_t vendorId) noexcept
{
	if (s.hwRoutesProbed || !device || !s.fgModule)
		return;
	s.hwRoutesProbed = true;

	static std::once_flag routeLogOnce;
	std::call_once(routeLogOnce, [] {
		ExecuteGuard::SetLog(HostRouteLog);
		xefg_cuda::SetLog(HostRouteLog);
		xefg_wmma::SetLog(HostRouteLog);
		xefg_dp4a_port::SetLog(HostRouteLog);
		xefg_dp4a_perf::SetLogFunction(HostRouteLog);
		xefg_wave_matrix::SetLog(HostRouteLog);
		xefg_optical_d3d12::SetLog(HostRouteLog);
	});
	ExecuteGuard::SetHostPrepare(&PrepareHostExecute);
	ExecuteGuard::SetHostPostExecute(&PostHostHudExecute);
	xefg_wmma::InitPaddedSplatPrograms(MfgKernels::ProgramsDirectory());

	{
		const LUID hagsLuid = device->GetAdapterLuid();
		xefg_dp4a_perf::InitCrashLatch(hagsLuid, adapter_identity::Probe(hagsLuid).deviceId);
		if (adapter_identity::MarkHagsLoggedForLuid(hagsLuid))
		{
			const auto hags = adapter_identity::ProbeHags(hagsLuid);
			Log::Info("hags {}", adapter_identity::FormatHagsJson(hags));
		}
	}

	Plugin::cudaSupport.store(Plugin::CudaSupport::Unsupported, std::memory_order_release);
	Plugin::wmmaSupport.store(Plugin::WmmaSupport::Unsupported, std::memory_order_release);
	s.hostWmmaD3D12Ready = false;

	xefg_cuda::SetDeltaWarpD3d12Config(
		Plugin::options.rewrittenWarpD3d12.load(std::memory_order_relaxed),
		Plugin::options.path.load(std::memory_order_relaxed) == Plugin::Path::XmxPort,
		MfgKernels::ProgramsDirectory().wstring().c_str(),
		Plugin::options.rewrittenWarpAll.load(std::memory_order_relaxed));
	const bool hostWantCleanerUiInit = Plugin::CleanerUiMayRun();
	xefg_optical_d3d12::Configure(
		Plugin::options.opticalComposeD3d12.load(std::memory_order_relaxed),
		/*isVulkanRoute=*/false,
		MfgKernels::ProgramsDirectory() / L"delta_fg",
		MfgKernels::ProgramsDirectory(),
		Plugin::options.columnSplatD3d12.load(std::memory_order_relaxed),
		Plugin::options.sharpMotion.load(std::memory_order_relaxed),
		hostWantCleanerUiInit,
		Plugin::options.cleanerUiLayer.load(std::memory_order_relaxed),
		Plugin::options.composeWave32.load(std::memory_order_relaxed));
	xefg_dp4a_port::SetUNetScale(Plugin::options.unetScale.load(std::memory_order_relaxed));
	xefg_dp4a_port::SetUNetSideHalf(Plugin::options.unetSideHalf.load(std::memory_order_relaxed));
	xefg_dp4a_port::SetDeepReuse(Plugin::options.deepReuse.load(std::memory_order_relaxed) + 1);
	xefg_dp4a_port::SetCoarseReuse(Plugin::options.coarseReuse.load(std::memory_order_relaxed) + 1);
	xefg_wmma::SetAcoUNet(Plugin::options.acoUNet.load(std::memory_order_relaxed));
	xefg_dp4a_port::SetAcoKernels(Plugin::options.acoUNet.load(std::memory_order_relaxed));
	xefg_wmma::SetAcoCompose(Plugin::options.acoCompose.load(std::memory_order_relaxed));
	xefg_dp4a_port::ConfigureFastNetworks(Plugin::options.fastNetworksD3d12.load(std::memory_order_relaxed),
		MfgKernels::ProgramsDirectory() / L"delta_fg");
	if (!s.mfgPortInstalled)
	{
		xefg_cuda::InstallBlobCacheOnly(device, s.fgModule);
		xefg_optical_d3d12::InitForDevice(device);
		const auto wmProbe = xefg_wave_matrix::Probe(device, vendorId, MfgKernels::ProgramsDirectory());
		StoreHostWaveMatrixProbe(wmProbe);
		return;
	}

	wchar_t tensorCores[16]{};
	const DWORD tensorLen = GetEnvironmentVariableW(L"XEFG_TENSOR_CORES", tensorCores, static_cast<DWORD>(std::size(tensorCores)));
	const bool tensorOff = tensorLen > 0 && tensorLen < std::size(tensorCores) &&
		(tensorCores[0] == L'0' || _wcsicmp(tensorCores, L"off") == 0 || _wcsicmp(tensorCores, L"false") == 0);
	if (tensorOff)
	{
		Log::Info("Host tensor-core route disabled by XEFG_TENSOR_CORES");
	}
	else
	{
		const auto fatbin = LoadHostCudaFatbin(MfgKernels::ProgramsDirectory() / L"xefg_cuda_layers.fatbin");
		std::string reason;
		if (xefg_cuda::Install(device, s.fgModule, fatbin, reason))
		{
			Plugin::cudaSupport.store(Plugin::CudaSupport::Supported, std::memory_order_release);
			xefg_cuda::SetEnabled(false);
			Log::Info("Host CUDA tensor-core route ready");
		}
		else
		{
			Log::Info("Host tensor-core route inactive: {}", reason);
		}
	}

	if (Plugin::cudaSupport.load(std::memory_order_acquire) != Plugin::CudaSupport::Supported)
	{
		if (xefg_cuda::InstallBlobCacheOnly(device, s.fgModule))
			Log::Info("Host D3D12 compute PSO blob cache active (disk-backed)");
	}
	xefg_optical_d3d12::InitForDevice(device);

	std::string wmmaReason;
	if (xefg_wmma::Install(device, s.fgModule, MfgKernels::ProgramsDirectory() / L"wmma", wmmaReason,
		Plugin::options.d3d12NativeWmmaMode.load(std::memory_order_relaxed)))
	{
		xefg_wmma::SetEnabled(false);
		// v17r122b: the DLSSG probe may have deferred the NVIDIA LinAlg init. Host mode picks WMMA later in
		// PrepareHostInit, where there is no device, so finish it here.
		if (xefg_wmma::IsNvidiaLinAlgDeferred())
			(void)xefg_wmma::EnsureNvidiaLinAlgReady(device);
		const auto st = xefg_wmma::Snapshot();
		if (st.nativeWmmaActive || st.arch == xefg_wmma::Arch::Rdna2 || st.preferD3D12Dot4)
		{
			s.hostWmmaD3D12Ready = true;
			Plugin::wmmaSupport.store(Plugin::WmmaSupport::Supported, std::memory_order_release);
			Log::Info("Host WMMA D3D12 route ready: {} (device 0x{:04X}, {} shaders, native={})",
				st.gpuName.empty() ? "AMD GPU" : st.gpuName, st.deviceId, st.overrideLayers,
				st.nativeWmmaActive ? "true" : "false");
		}
		else
		{
			Log::Info("Host WMMA D3D12 override inactive (native D3D12 WMMA not active; running XMX Port DXIL)");
		}
	}
	else
	{
		Log::Info("Host WMMA route inactive: {}", wmmaReason);
	}

	{
		const auto wmProbe = xefg_wave_matrix::Probe(device, vendorId, MfgKernels::ProgramsDirectory());
		const auto& dotDecision = wmProbe.dot;
		const auto wmmaSnap = xefg_wmma::Snapshot();
		if (wmmaSnap.arch != xefg_wmma::Arch::Unknown)
		{
			const bool dotIsRdna2 = dotDecision.archName && std::string_view(dotDecision.archName) == "rdna2";
			if (xefg_wmma::IsRdna2() != dotIsRdna2)
			{
				static std::atomic<bool> sHostArchMismatchLogged{ false };
				if (!sHostArchMismatchLogged.exchange(true, std::memory_order_relaxed))
				{
					Log::Warn("dot_port \"warning\":\"arch_mismatch\",\"adapter_arch\":\"{}\",\"wmma_rdna2\":{},\"device_hex\":\"0x{:04X}\"",
						dotDecision.archName ? dotDecision.archName : "other",
						xefg_wmma::IsRdna2() ? "true" : "false", dotDecision.deviceId & 0xFFFFu);
				}
			}
		}
		StoreHostWaveMatrixProbe(wmProbe);
	}

	const auto curPath = Plugin::options.path.load(std::memory_order_relaxed);
	const auto resolved = Plugin::ResolveEffectivePath(
		curPath,
		vendorId,
		Plugin::xmxSupport.load(std::memory_order_relaxed) == Plugin::XmxSupport::Supported,
		Plugin::cudaSupport.load(std::memory_order_acquire) == Plugin::CudaSupport::Supported,
		s.hostWmmaD3D12Ready,
		s.mfgPortInstalled);
	if (resolved != curPath)
	{
		if (Plugin::options.pathExplicit.load(std::memory_order_relaxed))
			Plugin::RecordPathFallback(curPath, resolved);
		Plugin::options.path.store(resolved, std::memory_order_relaxed);
		Log::Info("Host route normalized network path '{}' -> '{}' for vendor 0x{:04X}",
			Plugin::PathName(curPath), Plugin::PathName(resolved), vendorId);
	}
}

bool IsHostContextAttached(xefg_swapchain_handle_t hSwapChain) noexcept
{
	auto& s = State();
	std::lock_guard lock(s.mutex);
	if (!IsHostRouteActiveState(s.routeState) || s.poisoned)
		return false;
	const auto it = s.contexts.find(hSwapChain);
	return it != s.contexts.end() && it->second.hostActive;
}

void ClearHostAsyncPipelineBuild(xefg_swapchain_handle_t hSwapChain) noexcept
{
	bool wasActive = false;
	{
		auto& s = State();
		std::lock_guard lock(s.mutex);
		if (const auto it = s.contexts.find(hSwapChain); it != s.contexts.end() && it->second.asyncPipelineBuildActive)
		{
			it->second.asyncPipelineBuildActive = false;
			wasActive = true;
		}
	}
	if (wasActive)
		xefg_cuda::EndXeFgInit();
}

bool PrepareHostInit(xefg_swapchain_handle_t hSwapChain,
	const xefg_swapchain_d3d12_init_params_t* pInitParams,
	uint32_t outW, uint32_t outH) noexcept
{
	XeFgHost::HostInitModelInput in{};
	uint32_t vendorId = 0;
	{
		auto& s = State();
		std::lock_guard lock(s.mutex);
		if (const auto it = s.contexts.find(hSwapChain); it != s.contexts.end())
		{
			vendorId = it->second.vendorId;
			in.hostAttached = it->second.hostActive && IsHostRouteActiveState(s.routeState) && !s.poisoned;
			in.intelNative = it->second.hostActive && s.routeState == "intel_native";
		}
		else
		{
			vendorId = s.lastVendorId;
			in.hostAttached = (IsHostRouteActiveState(s.routeState) && !s.poisoned);
			in.intelNative = (s.routeState == "intel_native");
		}
		in.mfgPortInstalled = s.mfgPortInstalled;
		in.unlockSucceeded = s.unlockSucceeded;
		in.unlockedMax = s.unlockedMax;
		in.requestedMaxInterpolated = pInitParams ? pInitParams->maxInterpolatedFrames : 1u;
		in.cudaReady = (Plugin::cudaSupport.load(std::memory_order_acquire) == Plugin::CudaSupport::Supported);
		in.wmmaReady = s.hostWmmaD3D12Ready && xefg_wmma::Supported();

		const auto effPath = Plugin::ResolveEffectivePath(
			Plugin::options.path.load(std::memory_order_relaxed),
			vendorId,
			in.intelNative,
			in.cudaReady,
			in.wmmaReady,
			in.mfgPortInstalled);
		in.effectivePath = ToHostPathPreference(effPath);
	}

	const auto dec = XeFgHost::SelectHostInitModel(in);

	if (dec.overrideModel > 0)
		XeFG::OverrideModel(dec.overrideModel);
	else
		XeFG::ClearModelOverride();

	RenewHostPasses(false);
	xefg_wmma::ResetFallbackFlowShaderSetLog();
	xefg_wmma::ResetRsOverrideStats();
	xefg_cuda::ResetPsoHookStats();
	xefg_cuda::ResetResidencyPriorityStats();
	xefg_dp4a_port::ResetPipelineStats();
	xefg_wmma::SetActiveResolution(outW, outH);

	const bool cudaOn = dec.useCuda;
	const bool wmmaOn = dec.useWmma && xefg_wmma::ValidateContextBeforeInit(outW, outH);
	xefg_cuda::SetEnabled(cudaOn);
	xefg_wmma::SetEnabled(wmmaOn);

	gHostAttached.store(in.hostAttached, std::memory_order_release);
	gHostActiveModel.store(dec.model, std::memory_order_release);
	gHostCudaEnabled.store(cudaOn, std::memory_order_release);
	gHostWmmaEnabled.store(wmmaOn, std::memory_order_release);
	gHostShareGeneration.fetch_add(1u, std::memory_order_acq_rel);
	if (in.intelNative)
		gHostExecRouteKind.store(6u, std::memory_order_relaxed);
	else if (cudaOn)
		gHostExecRouteKind.store(1u, std::memory_order_relaxed);
	else if (wmmaOn)
		gHostExecRouteKind.store(2u, std::memory_order_relaxed);
	else if (dec.model == MfgKernels::MfgModel)
		gHostExecRouteKind.store(3u, std::memory_order_relaxed);
	else
		gHostExecRouteKind.store(4u, std::memory_order_relaxed);

	{
		auto& s = State();
		std::lock_guard lock(s.mutex);
		s.lastModel = dec.model;
		if (const auto it = s.contexts.find(hSwapChain); it != s.contexts.end())
			it->second.activeModel = dec.model;
	}

	Log::Info("xefg_host_init \"model\":{},\"max_interp\":{},\"res\":\"{}x{}\",\"cuda\":{},\"wmma\":{},\"reason\":\"{}\"",
		dec.model, dec.effectiveMaxInterpolated, outW, outH,
		cudaOn ? "true" : "false", wmmaOn ? "true" : "false", dec.reason);
	return in.hostAttached;
}

// ============================================================================
// Shared internal implementations (used by both auto-detour and proxy exports)
// ============================================================================

xefg_swapchain_result_t Impl_D3D12CreateContext(
	const RealXeFgApi& api, HMODULE fgMod, ID3D12Device* pDevice, xefg_swapchain_handle_t* phSwapChain, bool isAutoDetour) noexcept
{
	if (!api.D3D12CreateContext)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;

	int32_t modelForWmma = MfgKernels::Dp4aModel;
	uint32_t vendorId = 0;
	uint32_t unlockedMax = 0;
	bool hostActive = false;

	{
		auto& s = State();
		std::lock_guard lock(s.mutex);
		if (fgMod)
		{
			s.fgModule = fgMod;
			s.api = api;
			s.apiResolved = true;
			if (s.versionString.empty())
				s.versionString = isAutoDetour ? std::string(gEatVersionLiteral) : PeVersion::QueryModuleFileVersionString(fgMod);
		}
		if (gEatPoisoned.load(std::memory_order_acquire))
			s.poisoned = true;

		vendorId = ProbeDeviceVendorId(pDevice);
		if (vendorId != 0)
		{
			s.lastVendorId = vendorId;
			Plugin::gpuVendorId.store(vendorId, std::memory_order_relaxed);
		}

		bool envOff = false;
		bool envOn = false;
		ReadEnvHostFlags(envOff, envOn);
		const auto userMode = ReadUserHostMode();
		const bool foreignMod = ExecuteGuard::CheckForeignMods();

		XeFgHost::HostRouteInput routeIn{};
		routeIn.userMode = userMode;
		routeIn.envForceOff = envOff;
		routeIn.envForceOn = envOn;
		routeIn.vendorId = vendorId;
		routeIn.hasForeignMod = foreignMod;
		routeIn.versionSupported = XeFG::Library().knownBuild;
		routeIn.fgOutputIsXeFg = true;
		routeIn.poisoned = s.poisoned;

		const auto decision = XeFgHost::SelectHostRoute(routeIn);
		hostActive = decision.active;

		if (decision.active && decision.applyMfgPort)
		{
			const bool mfgOk = MfgKernels::Install(s.fgModule);
			s.mfgPortInstalled = mfgOk;
			modelForWmma = mfgOk ? MfgKernels::MfgModel : MfgKernels::Dp4aModel;
			if (void* execAddr = XeFG::ExecuteAddress())
				ExecuteGuard::Install(execAddr);
			if (decision.applyUnlock)
				ApplyHostUnlockLocked(s);
			s.attachMode = isAutoDetour ? "auto" : "proxy";
			s.attachReason = "ok";
			s.routeState = s.poisoned ? "poisoned" : "active";
			if (!s.poisoned)
				ProbeHostHardwareRoutesLocked(s, pDevice, vendorId);
			AttachHostPasses(pDevice, s.fgModule, false);
		}
		else if (decision.active && vendorId == XeFgHost::kVendorIntel)
		{
			modelForWmma = 17;
			s.unlockState = "skipped";
			s.attachMode = isAutoDetour ? "auto" : "proxy";
			s.attachReason = "intel_native";
			s.routeState = "intel_native";
			if (routeIn.versionSupported)
				AttachHostPasses(pDevice, s.fgModule, true);
		}
		else
		{
			modelForWmma = MfgKernels::Dp4aModel;
			s.unlockState = "skipped";
			s.attachMode = (std::strcmp(decision.reason, "user_disabled") == 0 || std::strcmp(decision.reason, "env_disabled") == 0)
				? "off" : "skipped";
			s.attachReason = decision.reason;
			s.routeState = decision.reason;
		}

		s.lastModel = modelForWmma;
		unlockedMax = s.unlockedMax;

		xefg_cuda::SetEnabled(false);
		xefg_wmma::SetEnabled(false);

		if (!s.attachLogged)
		{
			s.attachLogged = true;
			Log::Info("xefg_host \"state\":\"{}\",\"mode\":\"{}\",\"api\":\"d3d12\",\"version\":\"{}\",\"unlock\":\"{}\",\"model\":{}",
				s.routeState, s.attachMode.empty() ? "proxy" : s.attachMode,
				s.versionString.empty() ? "unknown" : s.versionString, s.unlockState, modelForWmma);
		}
	}

	xefg_swapchain_result_t res = XEFG_SWAPCHAIN_RESULT_ERROR_UNKNOWN;
	{
		// P2: libxess_fg's swapchain API was never measured for where it creates its pipelines (the 49 of the
		// DLSS-G route all come before Init returns), so context creation counts as part of this dll's Init too.
		xefg_cuda::ScopedXeFgInit createScope;
		res = api.D3D12CreateContext(pDevice, phSwapChain);
	}
	if (res == XEFG_SWAPCHAIN_RESULT_SUCCESS && phSwapChain && *phSwapChain)
	{
		Plugin::activeApi.store(Plugin::ActiveApi::D3D12, std::memory_order_release);
		auto& s = State();
		std::lock_guard lock(s.mutex);
		HostContextEntry entry{};
		entry.handle = *phSwapChain;
		entry.generation = s.nextGeneration++;
		entry.device = pDevice;
		entry.vendorId = vendorId;
		entry.activeModel = modelForWmma;
		entry.unlockedMax = unlockedMax;
		entry.enabled = false;
		entry.hostActive = hostActive;
		s.contexts[*phSwapChain] = entry;
	}
	return res;
}

xefg_swapchain_result_t Impl_GetProperties(
	const RealXeFgApi& api, xefg_swapchain_handle_t hSwapChain, xefg_swapchain_properties_t* pProperties) noexcept
{
	if (!api.GetProperties)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;

	const xefg_swapchain_result_t res = api.GetProperties(hSwapChain, pProperties);
	if (res == XEFG_SWAPCHAIN_RESULT_SUCCESS && pProperties)
	{
		auto& s = State();
		std::lock_guard lock(s.mutex);
		if (s.unlockSucceeded && pProperties->maxSupportedInterpolations < s.unlockedMax)
			pProperties->maxSupportedInterpolations = s.unlockedMax;
	}
	return res;
}

xefg_swapchain_result_t Impl_D3D12GetProperties(
	const RealXeFgApi& api,
	xefg_swapchain_handle_t hSwapChain,
	const xefg_swapchain_d3d12_init_params_t* pInitParams,
	uint32_t backBufferWidth,
	uint32_t backBufferHeight,
	DXGI_FORMAT backBufferFormat,
	xefg_swapchain_properties_t* pProperties) noexcept
{
	if (!api.D3D12GetProperties)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;

	const xefg_swapchain_result_t res = api.D3D12GetProperties(
		hSwapChain, pInitParams, backBufferWidth, backBufferHeight, backBufferFormat, pProperties);
	if (res == XEFG_SWAPCHAIN_RESULT_SUCCESS && pProperties)
	{
		auto& s = State();
		std::lock_guard lock(s.mutex);
		if (s.unlockSucceeded && pProperties->maxSupportedInterpolations < s.unlockedMax)
			pProperties->maxSupportedInterpolations = s.unlockedMax;
	}
	return res;
}

void OnHostProbeSummaryFinish(std::string& outTagValidityJson, std::string& outHostReadsDoneLine) noexcept;

void PostHostInitSuccess(xefg_swapchain_handle_t hSwapChain, ID3D12CommandQueue* pApplicationSwapChainCommandQueue) noexcept
{
	HMODULE fgMod = nullptr;
	uint32_t vendorId = 0u;
	uint32_t fgFactor = 2u;
	bool pace = false;
	{
		auto& s = State();
		std::lock_guard lock(s.mutex);
		fgMod = s.fgModule;
		if (const auto it = s.contexts.find(hSwapChain); it != s.contexts.end())
		{
			it->second.initialized = true;
			it->second.enabled = false;
			vendorId = it->second.vendorId;
			fgFactor = std::max(2u, it->second.currentInterpolated + 1u);
			pace = it->second.hostActive && IsHostRouteActiveState(s.routeState);
		}
	}
	Log::NotifyDlssgIdleHostActive();
	Pacing::HostPresentWait::SetFgEnabled(false);
	{
		const auto pipelines = xefg_cuda::PipelineCacheStats();
		Log::Info("Host XeFG context: pipelines kept from before {}, compiled {}", pipelines.hits, pipelines.misses);
		xefg_cuda::FlushBlobCache(true); // here nobody ever says that the game is over
	}
	const auto rsOv = xefg_wmma::GetRsOverrideStats();
	Log::Info("rs_override \"applied\":{},\"skipped_route_off\":{}", rsOv.applied, rsOv.skippedRouteOff);
	{
		const auto psoHook = xefg_cuda::GetPsoHookStats();
		const auto dp4aPso = xefg_dp4a_port::GetPipelineStats();
		xefg_cuda_policy::PsoHookDiagnosticFields psoDiag{};
		psoDiag.calls = psoHook.calls;
		psoDiag.providerStrict = psoHook.providerStrict;
		psoDiag.providerLayered = psoHook.providerLayered;
		psoDiag.other = psoHook.other;
		psoDiag.otherCallers = psoHook.otherCallers;
		psoDiag.originProviderHits = psoHook.originProviderHits;
		psoDiag.maxOriginFrames = psoHook.maxOriginFrames;
		psoDiag.dp4aCoarse = dp4aPso.coarse;
		psoDiag.dp4aRefine = dp4aPso.refine;
		psoDiag.dp4aUnet = dp4aPso.unet;
		psoDiag.dot4Tagged = xefg_wmma::GetDot4TaggedLayerCount();
		psoDiag.streamCalls = psoHook.streamCalls;
		psoDiag.streamCompute = psoHook.streamCompute;
		psoDiag.streamProvider = psoHook.streamProvider;
		psoDiag.streamRefused = psoHook.streamRefused;
		psoDiag.outsideInit = psoHook.outsideInit;
		Log::Info("pso_hook {}", xefg_cuda_policy::FormatPsoHookLogJson(psoDiag));
	}
	{
		const auto resStats = xefg_cuda::GetResidencyPriorityStats();
		xefg_cuda_policy::ResidencyPriorityDiagnosticFields resDiag{};
		resDiag.mode = static_cast<xefg_cuda_policy::ResidencyPriorityMode>(resStats.mode);
		resDiag.calls = resStats.calls;
		resDiag.objects = resStats.objects;
		resDiag.high = resStats.high;
		resDiag.maxRequested = resStats.maxRequested;
		Log::Info("residency_priority {}", xefg_cuda_policy::FormatResidencyPriorityLogJson(resDiag));
	}
	StallWatchdog::OnContextReady(
		[](const std::string& json) noexcept { Log::Info("stall {}", json); },
		[]() noexcept -> const char* { return xefg_cuda::Enabled() ? "cuda" : "dxil"; },
		[]() -> std::string { return xefg_cuda::WrappedOwner(); });
	xefg_wmma::InvalidateShareFlows(nullptr);
	gHostShareGeneration.fetch_add(1u, std::memory_order_acq_rel);
	if (pace)
		Pacing::HostPresentWait::Attach(fgMod, pApplicationSwapChainCommandQueue, vendorId, fgFactor, false);
	if ((QueueHooks::IsProbeEnabled() || QueueHooks::IsOverlapEnabled()) && pApplicationSwapChainCommandQueue)
	{
		Microsoft::WRL::ComPtr<ID3D12Device> hostDev;
		if (SUCCEEDED(pApplicationSwapChainCommandQueue->GetDevice(IID_PPV_ARGS(&hostDev))) && hostDev)
		{
			QueueHooks::SetHostProbeSummaryCallback(&OnHostProbeSummaryFinish);
			QueueHooks::EnsureProbeInstalled(hostDev.Get(), /*isHost=*/true, pApplicationSwapChainCommandQueue);
		}
	}
}

void PostHostInitFailure() noexcept
{
	StallWatchdog::OnContextInactive();
	gHostCudaEnabled.store(false, std::memory_order_release);
	gHostWmmaEnabled.store(false, std::memory_order_release);
	xefg_cuda::SetEnabled(false);
	xefg_wmma::SetEnabled(false);
}

// v17r85 Step 0 (diagnostic-only): thread-local scoped hook on system dxgi.dll CreateSwapChainForHwnd
// (and CreateSwapChain fallback) to verify real DXGI swapchain capture around XeFG D3D12InitFromSwapChain*.
// Outside the Init call on the calling thread, both hooks are pure passthroughs and never alter behavior.
using DxgiCreateSwapChainForHwndFn = HRESULT(STDMETHODCALLTYPE*)(
	IDXGIFactory2*, IUnknown*, HWND, const DXGI_SWAP_CHAIN_DESC1*,
	const DXGI_SWAP_CHAIN_FULLSCREEN_DESC*, IDXGIOutput*, IDXGISwapChain1**);
using DxgiCreateSwapChainFn = HRESULT(STDMETHODCALLTYPE*)(
	IDXGIFactory*, IUnknown*, DXGI_SWAP_CHAIN_DESC*, IDXGISwapChain**);

struct SwapChainCaptureScopeState
{
	Microsoft::WRL::ComPtr<IDXGISwapChain> captured;
	Microsoft::WRL::ComPtr<ID3D12CommandQueue> queue; // that it was made for: XeFG has one of its own
	XeFgHost::SwapChainCaptureVia via = XeFgHost::SwapChainCaptureVia::None;
	uint32_t captureCount = 0u;
};

thread_local SwapChainCaptureScopeState* t_scCapture = nullptr;

std::atomic<DxgiCreateSwapChainForHwndFn> gOrigDxgiCreateSwapChainForHwnd{ nullptr };
std::atomic<DxgiCreateSwapChainFn> gOrigDxgiCreateSwapChain{ nullptr };
std::mutex gDxgiProbeHookMutex;
bool gDxgiProbeHookAttempted = false;
const char* gDxgiProbeHookStatus = "uninitialized";

HRESULT STDMETHODCALLTYPE Detour_DxgiCreateSwapChainForHwnd(
	IDXGIFactory2* self,
	IUnknown* pDevice,
	HWND hWnd,
	const DXGI_SWAP_CHAIN_DESC1* pDesc,
	const DXGI_SWAP_CHAIN_FULLSCREEN_DESC* pFullscreenDesc,
	IDXGIOutput* pRestrictToOutput,
	IDXGISwapChain1** ppSwapChain) noexcept
{
	const auto orig = gOrigDxgiCreateSwapChainForHwnd.load(std::memory_order_acquire);
	if (!orig)
		return E_FAIL;
	const HRESULT hr = orig(self, pDevice, hWnd, pDesc, pFullscreenDesc, pRestrictToOutput, ppSwapChain);
	if (t_scCapture && SUCCEEDED(hr) && ppSwapChain && *ppSwapChain)
	{
		++t_scCapture->captureCount;
		if (!t_scCapture->captured)
		{
			t_scCapture->captured = *ppSwapChain;
			if (pDevice)
				(void)pDevice->QueryInterface(IID_PPV_ARGS(&t_scCapture->queue));
			t_scCapture->via = XeFgHost::SwapChainCaptureVia::Hwnd;
		}
	}
	return hr;
}

HRESULT STDMETHODCALLTYPE Detour_DxgiCreateSwapChain(
	IDXGIFactory* self,
	IUnknown* pDevice,
	DXGI_SWAP_CHAIN_DESC* pDesc,
	IDXGISwapChain** ppSwapChain) noexcept
{
	const auto orig = gOrigDxgiCreateSwapChain.load(std::memory_order_acquire);
	if (!orig)
		return E_FAIL;
	const HRESULT hr = orig(self, pDevice, pDesc, ppSwapChain);
	if (t_scCapture && SUCCEEDED(hr) && ppSwapChain && *ppSwapChain)
	{
		++t_scCapture->captureCount;
		if (!t_scCapture->captured)
		{
			t_scCapture->captured = *ppSwapChain;
			if (pDevice)
				(void)pDevice->QueryInterface(IID_PPV_ARGS(&t_scCapture->queue));
			t_scCapture->via = XeFgHost::SwapChainCaptureVia::Legacy;
		}
	}
	return hr;
}

std::string ModuleBasenameOfAddress(const void* addr) noexcept
{
	if (!addr)
		return "none";
	HMODULE mod = nullptr;
	if (!GetModuleHandleExW(
		GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
		reinterpret_cast<LPCWSTR>(addr), &mod) || !mod)
	{
		return "unknown";
	}
	wchar_t path[MAX_PATH]{};
	const DWORD len = GetModuleFileNameW(mod, path, static_cast<DWORD>(std::size(path)));
	if (len == 0u || len >= std::size(path))
		return "unknown";
	std::wstring_view sv(path, len);
	const size_t slash = sv.find_last_of(L"\\/");
	if (slash != std::wstring_view::npos)
		sv = sv.substr(slash + 1u);
	std::string out;
	out.reserve(sv.size());
	for (wchar_t ch : sv)
		out.push_back((ch >= 32 && ch < 127 && ch != '"' && ch != '\\') ? static_cast<char>(ch) : '_');
	return out.empty() ? std::string("unknown") : out;
}

std::string VtableModuleOfComObject(IUnknown* obj) noexcept
{
	if (!obj)
		return "none";
	const void* const* vtbl = *reinterpret_cast<const void* const* const*>(obj);
	return vtbl ? ModuleBasenameOfAddress(vtbl[0]) : std::string("unknown");
}

const char* EnsureDxgiSwapChainProbeHooks() noexcept
{
	std::lock_guard lock(gDxgiProbeHookMutex);
	if (gDxgiProbeHookAttempted)
		return gDxgiProbeHookStatus;
	gDxgiProbeHookAttempted = true;

	wchar_t sysDir[MAX_PATH]{};
	const UINT sysLen = GetSystemDirectoryW(sysDir, static_cast<UINT>(std::size(sysDir)));
	if (sysLen == 0u || sysLen >= std::size(sysDir) - 10u)
	{
		gDxgiProbeHookStatus = "no_sysdir";
		return gDxgiProbeHookStatus;
	}
	std::wstring sysDxgi(sysDir, sysLen);
	sysDxgi += L"\\dxgi.dll";
	HMODULE realDxgi = GetModuleHandleW(sysDxgi.c_str());
	if (!realDxgi)
		realDxgi = LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
	if (!realDxgi)
	{
		gDxgiProbeHookStatus = "no_sys_dxgi";
		return gDxgiProbeHookStatus;
	}

	using CreateFactory1Fn = HRESULT(WINAPI*)(REFIID, void**);
	const auto createFactory1 = reinterpret_cast<CreateFactory1Fn>(GetProcAddress(realDxgi, "CreateDXGIFactory1"));
	if (!createFactory1)
	{
		gDxgiProbeHookStatus = "no_factory_export";
		return gDxgiProbeHookStatus;
	}

	Microsoft::WRL::ComPtr<IDXGIFactory2> factory2;
	if (FAILED(createFactory1(IID_PPV_ARGS(&factory2))) || !factory2)
	{
		gDxgiProbeHookStatus = "factory_create_failed";
		return gDxgiProbeHookStatus;
	}

	// Standard DXGI COM vtable layout: IDXGIFactory::CreateSwapChain = 10, IDXGIFactory2::CreateSwapChainForHwnd = 15.
	constexpr size_t kSlotCreateSwapChain = 10u;
	constexpr size_t kSlotCreateSwapChainForHwnd = 15u;
	void* const* vtbl = *reinterpret_cast<void* const* const*>(factory2.Get());
	void* targetHwnd = vtbl ? vtbl[kSlotCreateSwapChainForHwnd] : nullptr;
	void* targetLegacy = vtbl ? vtbl[kSlotCreateSwapChain] : nullptr;
	if (!targetHwnd)
	{
		gDxgiProbeHookStatus = "no_vtable_slot";
		return gDxgiProbeHookStatus;
	}

	const MH_STATUS mhInit = MH_Initialize();
	if (mhInit != MH_OK && mhInit != MH_ERROR_ALREADY_INITIALIZED)
	{
		gDxgiProbeHookStatus = "mh_init_failed";
		return gDxgiProbeHookStatus;
	}

	void* trampHwnd = nullptr;
	const MH_STATUS stHwnd = MH_CreateHook(
		targetHwnd, reinterpret_cast<void*>(&Detour_DxgiCreateSwapChainForHwnd), &trampHwnd);
	if (stHwnd != MH_OK || !trampHwnd)
	{
		gDxgiProbeHookStatus = "mh_create_hwnd_failed";
		return gDxgiProbeHookStatus;
	}
	gOrigDxgiCreateSwapChainForHwnd.store(
		reinterpret_cast<DxgiCreateSwapChainForHwndFn>(trampHwnd), std::memory_order_release);

	bool legacyHooked = false;
	if (targetLegacy && targetLegacy != targetHwnd)
	{
		void* trampLegacy = nullptr;
		if (MH_CreateHook(targetLegacy, reinterpret_cast<void*>(&Detour_DxgiCreateSwapChain), &trampLegacy) == MH_OK && trampLegacy)
		{
			gOrigDxgiCreateSwapChain.store(
				reinterpret_cast<DxgiCreateSwapChainFn>(trampLegacy), std::memory_order_release);
			legacyHooked = true;
		}
	}

	if (MH_EnableHook(targetHwnd) != MH_OK)
	{
		gOrigDxgiCreateSwapChainForHwnd.store(nullptr, std::memory_order_release);
		(void)MH_RemoveHook(targetHwnd);
		if (legacyHooked)
		{
			gOrigDxgiCreateSwapChain.store(nullptr, std::memory_order_release);
			(void)MH_RemoveHook(targetLegacy);
		}
		gDxgiProbeHookStatus = "mh_enable_failed";
		return gDxgiProbeHookStatus;
	}
	if (legacyHooked && MH_EnableHook(targetLegacy) != MH_OK)
	{
		gOrigDxgiCreateSwapChain.store(nullptr, std::memory_order_release);
		(void)MH_RemoveHook(targetLegacy);
	}

	gDxgiProbeHookStatus = "ok";
	return gDxgiProbeHookStatus;
}

struct ScopedSwapChainCapture
{
	SwapChainCaptureScopeState state{};
	SwapChainCaptureScopeState* prev = nullptr;
	const char* hookStatus = "uninitialized";
	bool armed = false;

	explicit ScopedSwapChainCapture(bool enable) noexcept
	{
		if (!enable)
		{
			hookStatus = "off";
			return;
		}
		hookStatus = EnsureDxgiSwapChainProbeHooks();
		prev = t_scCapture;
		t_scCapture = &state;
		armed = true;
	}

	void Disarm() noexcept
	{
		if (armed)
		{
			t_scCapture = prev;
			armed = false;
		}
	}

	~ScopedSwapChainCapture() noexcept
	{
		Disarm();
	}
};

// Everything the probe reports about one swapchain, read while the caller is sure it is alive. Keeps no reference:
// XeFG's InitFromSwapChain may release the application swapchain (and DXGI allows one flip swapchain per window, so
// holding a reference across Init could make XeFG's own swapchain creation fail).
struct SwapChainSnapshot
{
	bool present = false;
	bool unwrapped = false;
	bool hasSc3 = false;
	uintptr_t canonical = 0u; // IUnknown identity of the unwrapped object, compared by value only
	std::string rawMod = "none";
	std::string realMod = "none";
};

SwapChainSnapshot SnapshotSwapChain(IDXGISwapChain* raw) noexcept
{
	SwapChainSnapshot snap{};
	if (!raw)
		return snap;
	snap.present = true;
	snap.rawMod = VtableModuleOfComObject(raw);
	Microsoft::WRL::ComPtr<IDXGISwapChain> unwrapped;
	snap.unwrapped = single_overlay::native::Unwrap<IDXGISwapChain>(raw, unwrapped) && unwrapped && unwrapped.Get() != raw;
	IDXGISwapChain* effective = snap.unwrapped ? unwrapped.Get() : raw;
	snap.realMod = VtableModuleOfComObject(effective);
	Microsoft::WRL::ComPtr<IDXGISwapChain3> sc3;
	snap.hasSc3 = SUCCEEDED(effective->QueryInterface(IID_PPV_ARGS(&sc3))) && sc3 != nullptr;
	Microsoft::WRL::ComPtr<IUnknown> unk;
	if (SUCCEEDED(effective->QueryInterface(IID_PPV_ARGS(&unk))) && unk)
		snap.canonical = reinterpret_cast<uintptr_t>(unk.Get());
	return snap;
}

// Step 0 hooks dxgi.dll only where r85 would use the result: AMD adapters, or any vendor with XEFG_SC_PROBE=1.
bool ShouldProbeSwapChain(xefg_swapchain_handle_t hSwapChain) noexcept
{
	static const bool envOn = []() noexcept {
		wchar_t buf[16]{};
		const DWORD n = GetEnvironmentVariableW(L"XEFG_SC_PROBE", buf, static_cast<DWORD>(std::size(buf)));
		return n > 0u && n < std::size(buf) && VulkanPolicy::IsOnWord(std::wstring_view(buf, n));
	}();
	if (envOn)
		return true;
	auto& s = State();
	std::lock_guard lock(s.mutex);
	const auto it = s.contexts.find(hSwapChain);
	const uint32_t vendorId = it != s.contexts.end() ? it->second.vendorId : s.lastVendorId;
	return vendorId == 0x1002u;
}

// ReflexQueue.h: only on NVIDIA's cards, and not where the game runs by Wine, whose NVAPI goes to Vulkan
bool WantsReflexQueue(xefg_swapchain_handle_t hSwapChain) noexcept
{
	if (!Plugin::options.hostReflexQueue.load(std::memory_order_relaxed) || WineCompat::IsWineOrProton())
		return false;
	auto& s = State();
	std::lock_guard lock(s.mutex);
	const auto it = s.contexts.find(hSwapChain);
	return (it != s.contexts.end() ? it->second.vendorId : s.lastVendorId) == 0x10DEu;
}
void TellReflex(ID3D12CommandQueue* shows, ID3D12CommandQueue* games) noexcept
{
	int32_t error = 0;
	const auto told = xemfg_reflex::TellOfQueue(shows, games, error);
	Log::Info("host_reflex \"queue\":\"{}\",\"error\":{}", told == xemfg_reflex::Told::Yes ? "told" : told == xemfg_reflex::Told::NotHere ? "no_nvapi" :
		told == xemfg_reflex::Told::GamesOwn ? "the_games_own" : "refused", error);
}

void LogRealSwapChainProbe(
	const RealXeFgApi& api,
	xefg_swapchain_handle_t hSwapChain,
	const char* initKind,
	const char* hookStatus,
	const SwapChainCaptureScopeState& cap,
	const SwapChainSnapshot& appInput) noexcept
{
	// The captured swapchain is held by cap.captured, so it is alive here; the application one was read before Init
	const SwapChainSnapshot snap = cap.captured ? SnapshotSwapChain(cap.captured.Get()) : appInput;

	Microsoft::WRL::ComPtr<IDXGISwapChain> xefgProxy;
	if (api.D3D12GetSwapChainPtr)
		(void)api.D3D12GetSwapChainPtr(hSwapChain, IID_PPV_ARGS(&xefgProxy));
	const std::string proxyMod = VtableModuleOfComObject(xefgProxy.Get());
	uintptr_t proxyCanonical = 0u;
	if (xefgProxy)
	{
		Microsoft::WRL::ComPtr<IUnknown> proxyUnk;
		if (SUCCEEDED(xefgProxy->QueryInterface(IID_PPV_ARGS(&proxyUnk))) && proxyUnk)
			proxyCanonical = reinterpret_cast<uintptr_t>(proxyUnk.Get());
	}
	const bool sameAsProxy = snap.canonical != 0u && snap.canonical == proxyCanonical;

	XeFgHost::SwapChainProbeInput pin{};
	pin.capturedVia = cap.via;
	pin.hasAppInput = appInput.present;
	pin.sameAsXeFgProxy = sameAsProxy;
	pin.hasSwapChain3 = snap.hasSc3;
	const auto dec = XeFgHost::ClassifySwapChainProbe(pin);

	Log::Info(
		"xefg_swapchain_probe \"init\":\"{}\",\"hook\":\"{}\",\"captured_via\":\"{}\",\"capture_count\":{},\"source\":\"{}\","
		"\"verdict\":\"{}\",\"same_as_proxy\":{},\"has_sc3\":{},\"unwrapped\":{},\"raw_mod\":\"{}\",\"real_mod\":\"{}\",\"proxy_mod\":\"{}\"",
		initKind, hookStatus, XeFgHost::SwapChainCaptureViaTag(cap.via), cap.captureCount, dec.source,
		dec.verdict, sameAsProxy ? "true" : "false", snap.hasSc3 ? "true" : "false", snap.unwrapped ? "true" : "false",
		snap.rawMod, snap.realMod, proxyMod);
}

// What the game told XeFG about its depth: 1 is near (XEFG_SWAPCHAIN_INIT_FLAG_INVERTED_DEPTH)
bool DepthReversed(const xefg_swapchain_d3d12_init_params_t* params) noexcept
{
	const bool reversed = params && (params->initFlags & 1u) != 0u;
	gHostDepthReversed.store(reversed, std::memory_order_relaxed);
	return reversed;
}

// The number of frames that Init asked for (CountAfterInit), told to XeFG
xefg_swapchain_result_t Impl_SetNumInterpolatedFrames(
	const RealXeFgApi& api, xefg_swapchain_handle_t hSwapChain, uint32_t numInterpolatedFrames) noexcept;
void AskForCountOfInit(
	const RealXeFgApi& api, xefg_swapchain_handle_t hSwapChain, const xefg_swapchain_d3d12_init_params_t* pInitParams) noexcept
{
	uint32_t count = 0u;
	{
		auto& s = State();
		std::lock_guard lock(s.mutex);
		const auto it = s.contexts.find(hSwapChain);
		if (it != s.contexts.end() && it->second.hostActive && IsHostRouteActiveState(s.routeState) && !s.poisoned)
			count = XeFgHost::CountAfterInit(pInitParams ? pInitParams->maxInterpolatedFrames : 1u, s.unlockSucceeded, s.unlockedMax,
				s.routeState == "intel_native");
	}
	if (count == 0u)
		return;
	const auto res = Impl_SetNumInterpolatedFrames(api, hSwapChain, count);
	Log::Info("xefg_host_init \"count\":{},\"set\":{}", count, static_cast<int32_t>(res));
}

// HostHold.h: the swap chain that the application gets, on this route
void AttachHold(const RealXeFgApi& api, xefg_swapchain_handle_t hSwapChain, ID3D12CommandQueue* queue) noexcept
{
	HMODULE module = nullptr;
	{
		auto& s = State();
		std::lock_guard lock(s.mutex);
		const auto it = s.contexts.find(hSwapChain);
		if (it == s.contexts.end() || !it->second.hostActive || !IsHostRouteActiveState(s.routeState) || s.poisoned)
			return;
		module = s.fgModule;
	}
	Microsoft::WRL::ComPtr<IDXGISwapChain> shown;
	if (!queue || !api.D3D12GetSwapChainPtr || api.D3D12GetSwapChainPtr(hSwapChain, IID_PPV_ARGS(&shown)) != XEFG_SWAPCHAIN_RESULT_SUCCESS || !shown)
		return;
	xemfg_hold::Want(Plugin::options.hostLowLatency.load(std::memory_order_relaxed));
	xemfg_hold::Attach(hSwapChain, shown.Get(), queue, module, [](const char* line) noexcept { Log::Info("{}", line); });
}

xefg_swapchain_result_t Impl_D3D12InitFromSwapChainDesc(
	const RealXeFgApi& api,
	xefg_swapchain_handle_t hSwapChain,
	HWND hWnd,
	const DXGI_SWAP_CHAIN_DESC1* pDesc,
	const DXGI_SWAP_CHAIN_FULLSCREEN_DESC* pFullscreenDesc,
	ID3D12CommandQueue* pApplicationSwapChainCommandQueue,
	IDXGIFactory2* pDxgiFactory,
	const xefg_swapchain_d3d12_init_params_t* pInitParams) noexcept
{
	if (!api.D3D12InitFromSwapChainDesc)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;

	const uint32_t outW = pDesc ? pDesc->Width : 0u;
	const uint32_t outH = pDesc ? pDesc->Height : 0u;
	const bool hostAttached = PrepareHostInit(hSwapChain, pInitParams, outW, outH);

	xefg_swapchain_result_t res = XEFG_SWAPCHAIN_RESULT_ERROR_UNKNOWN;
	{
		xefg_cuda::ScopedXeFgInit initScope(hostAttached);
		const bool probe = ShouldProbeSwapChain(hSwapChain);
		const bool warp = hostAttached && xemfg_warp::host::Wanted();
		const bool reflex = hostAttached && WantsReflexQueue(hSwapChain);
		ScopedSwapChainCapture scCapture(probe || warp || reflex);
		res = api.D3D12InitFromSwapChainDesc(
			hSwapChain, hWnd, pDesc, pFullscreenDesc, pApplicationSwapChainCommandQueue, pDxgiFactory, pInitParams);
		scCapture.Disarm();
		if (probe && res == XEFG_SWAPCHAIN_RESULT_SUCCESS)
			LogRealSwapChainProbe(api, hSwapChain, "desc", scCapture.hookStatus, scCapture.state, SwapChainSnapshot{});
		if (warp && res == XEFG_SWAPCHAIN_RESULT_SUCCESS)
			xemfg_warp::host::Attach(hSwapChain, scCapture.state.captured.Get(), scCapture.state.queue.Get(), DepthReversed(pInitParams));
		if (reflex && res == XEFG_SWAPCHAIN_RESULT_SUCCESS)
			TellReflex(scCapture.state.queue.Get(), pApplicationSwapChainCommandQueue);
	}
	ClearHostAsyncPipelineBuild(hSwapChain);
	if (res == XEFG_SWAPCHAIN_RESULT_SUCCESS)
	{
		AskForCountOfInit(api, hSwapChain, pInitParams);
		PostHostInitSuccess(hSwapChain, pApplicationSwapChainCommandQueue);
		AttachHold(api, hSwapChain, pApplicationSwapChainCommandQueue);
	}
	else
		PostHostInitFailure();
	return res;
}

xefg_swapchain_result_t Impl_D3D12InitFromSwapChain(
	const RealXeFgApi& api,
	xefg_swapchain_handle_t hSwapChain,
	ID3D12CommandQueue* pApplicationSwapChainCommandQueue,
	const xefg_swapchain_d3d12_init_params_t* pInitParams) noexcept
{
	if (!api.D3D12InitFromSwapChain)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;

	uint32_t outW = 0u;
	uint32_t outH = 0u;
	if (pInitParams && pInitParams->pApplicationSwapChain)
	{
		DXGI_SWAP_CHAIN_DESC scDesc{};
		if (SUCCEEDED(pInitParams->pApplicationSwapChain->GetDesc(&scDesc)))
		{
			outW = scDesc.BufferDesc.Width;
			outH = scDesc.BufferDesc.Height;
		}
	}
	const bool hostAttached = PrepareHostInit(hSwapChain, pInitParams, outW, outH);

	xefg_swapchain_result_t res = XEFG_SWAPCHAIN_RESULT_ERROR_UNKNOWN;
	{
		xefg_cuda::ScopedXeFgInit initScope(hostAttached);
		const bool probe = ShouldProbeSwapChain(hSwapChain);
		// Read before Init: XeFG may release the application swapchain inside it
		const SwapChainSnapshot appInput = probe && pInitParams
			? SnapshotSwapChain(pInitParams->pApplicationSwapChain) : SwapChainSnapshot{};
		const bool warp = hostAttached && xemfg_warp::host::Wanted();
		const bool reflex = hostAttached && WantsReflexQueue(hSwapChain);
		ScopedSwapChainCapture scCapture(probe || warp || reflex);
		res = api.D3D12InitFromSwapChain(
			hSwapChain, pApplicationSwapChainCommandQueue, pInitParams);
		scCapture.Disarm();
		if (probe && res == XEFG_SWAPCHAIN_RESULT_SUCCESS)
			LogRealSwapChainProbe(api, hSwapChain, "swapchain", scCapture.hookStatus, scCapture.state, appInput);
		if (warp && res == XEFG_SWAPCHAIN_RESULT_SUCCESS)
			xemfg_warp::host::Attach(hSwapChain, scCapture.state.captured.Get(), scCapture.state.queue.Get(), DepthReversed(pInitParams));
		if (reflex && res == XEFG_SWAPCHAIN_RESULT_SUCCESS)
			TellReflex(scCapture.state.queue.Get(), pApplicationSwapChainCommandQueue);
	}
	ClearHostAsyncPipelineBuild(hSwapChain);
	if (res == XEFG_SWAPCHAIN_RESULT_SUCCESS)
	{
		AskForCountOfInit(api, hSwapChain, pInitParams);
		PostHostInitSuccess(hSwapChain, pApplicationSwapChainCommandQueue);
		AttachHold(api, hSwapChain, pApplicationSwapChainCommandQueue);
	}
	else
		PostHostInitFailure();
	return res;
}

xefg_swapchain_result_t Impl_SetNumInterpolatedFrames(
	const RealXeFgApi& api, xefg_swapchain_handle_t hSwapChain, uint32_t numInterpolatedFrames) noexcept
{
	if (!api.SetNumInterpolatedFrames)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;

	const xefg_swapchain_result_t res = api.SetNumInterpolatedFrames(hSwapChain, numInterpolatedFrames);
	if (res == XEFG_SWAPCHAIN_RESULT_SUCCESS)
	{
		{
			auto& s = State();
			std::lock_guard lock(s.mutex);
			if (const auto it = s.contexts.find(hSwapChain); it != s.contexts.end())
				it->second.currentInterpolated = numInterpolatedFrames;
		}
		gHostShareGeneration.fetch_add(1u, std::memory_order_acq_rel);
		Pacing::HostPresentWait::SetFgFactor(numInterpolatedFrames + 1u);
	}
	return res;
}

// O0b: Host-mode tag validity counter (log-only; no behavior change).
struct HostReadsDoneState
{
	std::mutex mutex;
	host_reads_done::TagCounts counts{};
	bool fgEnabled = false;
	bool windowOpen = false;
	bool windowLogged = false;
	uint64_t windowStartMs = 0u;
};

HostReadsDoneState& HostReadsDone() noexcept
{
	static HostReadsDoneState* s = new HostReadsDoneState();
	return *s;
}

bool IsHostReadsDoneEligible() noexcept
{
	host_reads_done::TagCounts snap{};
	bool fgOn = false;
	{
		auto& st = HostReadsDone();
		std::lock_guard lock(st.mutex);
		snap = st.counts;
		fgOn = st.fgEnabled;
	}
	return host_reads_done::Decide(snap, fgOn).eligible;
}

host_reads_done::ResType MapSdkResType(xefg_swapchain_resource_type_t t) noexcept
{
	switch (t)
	{
	case XEFG_SWAPCHAIN_RES_DEPTH:         return host_reads_done::ResType::Depth;
	case XEFG_SWAPCHAIN_RES_MOTION_VECTOR: return host_reads_done::ResType::MotionVector;
	case XEFG_SWAPCHAIN_RES_UI:            return host_reads_done::ResType::Ui;
	case XEFG_SWAPCHAIN_RES_HUDLESS_COLOR: return host_reads_done::ResType::Hudless;
	case XEFG_SWAPCHAIN_RES_BACKBUFFER:    return host_reads_done::ResType::Backbuffer;
	default:                               return host_reads_done::ResType::Other;
	}
}

host_reads_done::Validity MapSdkValidity(xefg_swapchain_resource_validity_t v) noexcept
{
	switch (v)
	{
	case XEFG_SWAPCHAIN_RV_ONLY_NOW:           return host_reads_done::Validity::OnlyNow;
	case XEFG_SWAPCHAIN_RV_UNTIL_NEXT_PRESENT: return host_reads_done::Validity::UntilPresent;
	default:                                   return host_reads_done::Validity::Unknown;
	}
}

void ResetHostReadsDoneState() noexcept
{
	auto& st = HostReadsDone();
	std::lock_guard lock(st.mutex);
	st.counts.Reset();
	st.fgEnabled = false;
	st.windowOpen = false;
	st.windowLogged = false;
	st.windowStartMs = 0u;
}

void OnHostFgEnabledChanged(bool enabled) noexcept
{
	if (!enabled)
		QueueHooks::NotifyOverlapDisarm("reset");
	auto& st = HostReadsDone();
	std::lock_guard lock(st.mutex);
	st.fgEnabled = enabled;
	if (enabled && !QueueHooks::IsProbeEnabled() && !st.windowOpen && !st.windowLogged)
	{
		st.counts.Reset();
		st.windowOpen = true;
		st.windowStartMs = GetTickCount64();
	}
}

void OnHostProbeSummaryFinish(std::string& outTagValidityJson, std::string& outHostReadsDoneLine) noexcept
{
	host_reads_done::TagCounts snap{};
	bool fgOn = false;
	{
		auto& st = HostReadsDone();
		std::lock_guard lock(st.mutex);
		snap = st.counts;
		fgOn = st.fgEnabled;
		st.windowOpen = false;
		st.windowLogged = true;
	}
	outTagValidityJson = host_reads_done::FormatTagValidityJson(snap);
	const auto dec = host_reads_done::Decide(snap, fgOn);
	outHostReadsDoneLine = host_reads_done::FormatDecisionJson(dec, snap.TotalTags());
}

// For the log: when the game's camera for this frame is known at the latest
void TellFrameWarp(const xefg_swapchain_d3d12_resource_data_t* pResourceData, uint32_t frameId) noexcept
{
	if (pResourceData && (pResourceData->type == XEFG_SWAPCHAIN_RES_DEPTH || pResourceData->type == XEFG_SWAPCHAIN_RES_MOTION_VECTOR))
		xemfg_warp::host::Told(frameId);
}

void RecordHostTagFrameResource(const xefg_swapchain_d3d12_resource_data_t* pResourceData) noexcept
{
	if (!pResourceData)
		return;
	const bool probeMode = QueueHooks::IsProbeEnabled();
	if (probeMode)
	{
		if (!QueueHooks::IsProbeCapturing())
			return;
		auto& st = HostReadsDone();
		std::lock_guard lock(st.mutex);
		st.counts.Add(MapSdkResType(pResourceData->type), MapSdkValidity(pResourceData->validity));
		return;
	}

	std::string flushLine;
	{
		auto& st = HostReadsDone();
		std::lock_guard lock(st.mutex);
		if (!st.windowOpen)
			return;
		st.counts.Add(MapSdkResType(pResourceData->type), MapSdkValidity(pResourceData->validity));
		const uint64_t nowMs = GetTickCount64();
		if (nowMs >= st.windowStartMs && (nowMs - st.windowStartMs) >= host_reads_done::kDefaultWindowMs)
		{
			const auto dec = host_reads_done::Decide(st.counts, st.fgEnabled);
			flushLine = host_reads_done::FormatDecisionJson(dec, st.counts.TotalTags());
			st.windowOpen = false;
			st.windowLogged = true;
		}
	}
	if (!flushLine.empty())
		Log::Info("{}", flushLine);
}

xefg_swapchain_result_t Impl_D3D12BuildPipelines(
	const RealXeFgApi& api,
	xefg_swapchain_handle_t hSwapChain,
	ID3D12PipelineLibrary* pPipelineLibrary,
	uint8_t blocking,
	uint32_t initFlags) noexcept
{
	if (!api.D3D12BuildPipelines)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	const bool hostAttached = IsHostContextAttached(hSwapChain);
	xefg_swapchain_result_t res = XEFG_SWAPCHAIN_RESULT_ERROR_UNKNOWN;
	{
		xefg_cuda::ScopedXeFgInit buildScope(hostAttached);
		res = api.D3D12BuildPipelines(hSwapChain, pPipelineLibrary, blocking, initFlags);
	}
	if (hostAttached && blocking == 0u && res == XEFG_SWAPCHAIN_RESULT_SUCCESS)
	{
		bool started = false;
		{
			auto& s = State();
			std::lock_guard lock(s.mutex);
			if (const auto it = s.contexts.find(hSwapChain); it != s.contexts.end() && !it->second.asyncPipelineBuildActive)
			{
				it->second.asyncPipelineBuildActive = true;
				started = true;
			}
		}
		if (started)
			xefg_cuda::BeginXeFgInit();
	}
	return res;
}

xefg_swapchain_result_t Impl_GetPipelineBuildStatus(
	const RealXeFgApi& api,
	xefg_swapchain_handle_t hSwapChain) noexcept
{
	if (!api.GetPipelineBuildStatus)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	const xefg_swapchain_result_t res = api.GetPipelineBuildStatus(hSwapChain);
	if (res <= 0)
		ClearHostAsyncPipelineBuild(hSwapChain);
	return res;
}

xefg_swapchain_result_t Impl_Destroy(const RealXeFgApi& api, xefg_swapchain_handle_t hSwapChain) noexcept
{
	if (warp_probe::IsEnabled())
		warp_probe::NotifyHardReset();
	QueueHooks::NotifyOverlapDisarm("destroy");
	ResetHostReadsDoneState();
	ClearHostAsyncPipelineBuild(hSwapChain);
	if (!api.Destroy)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;

	xemfg_hold::Detach(hSwapChain);
	const xefg_swapchain_result_t res = api.Destroy(hSwapChain);
	xemfg_warp::host::Detach(hSwapChain);
	bool noMoreContexts = false;
	ID3D12Device* destroyedDevice = nullptr;
	bool deviceStillInUse = false;
	{
		auto& s = State();
		std::lock_guard lock(s.mutex);
		if (const auto it = s.contexts.find(hSwapChain); it != s.contexts.end())
		{
			destroyedDevice = it->second.device;
			s.contexts.erase(it);
		}
		if (destroyedDevice)
		{
			for (const auto& [h, entry] : s.contexts)
			{
				if (entry.device == destroyedDevice)
				{
					deviceStillInUse = true;
					break;
				}
			}
		}
		s.splatInputsLogged.clear();
		noMoreContexts = s.contexts.empty();
	}
	gHostShareGeneration.fetch_add(1u, std::memory_order_acq_rel);
	xefg_wmma::InvalidateShareFlows(nullptr);
	xefg_cuda::ContextRetired();
	if (destroyedDevice && !deviceStillInUse)
	{
		xefg_dp4a_port::Release(destroyedDevice);
		xefg_warp_times::Release();
		xefg_wave_matrix::Release(destroyedDevice);
		// P3: no context left on this device, so its padded splat pairs go even if something still holds XeFG's PSOs
		xefg_wmma::ReleasePaddedSplats(destroyedDevice);
		gHostNetworkPortLogged.store(false, std::memory_order_release);
	}
	if (noMoreContexts)
	{
		RenewHostPasses(true);
		xefg_measure::OnShutdown();
		xefg_optical_d3d12::OnCleanShutdown(false);
		xefg_cuda::NoteDeltaWarpAllCleanShutdown(false);
		xefg_wmma::NoteAcoUNetCleanShutdown(false);
		gHostAttached.store(false, std::memory_order_release);
		gHostCudaEnabled.store(false, std::memory_order_release);
		gHostWmmaEnabled.store(false, std::memory_order_release);
		gHostExecRouteKind.store(0u, std::memory_order_relaxed);
		xefg_cuda::SetEnabled(false);
		xefg_wmma::SetEnabled(false);
		xefg_cuda::InvalidateCache();
		ResetHostHudRuntime();
		QueueHooks::ShutdownOverlap(/*waitThread=*/true);
		Pacing::HostPresentWait::Detach(res == XEFG_SWAPCHAIN_RESULT_SUCCESS);
	}
	return res;
}

// ============================================================================
// Inline Auto-Detour helpers & handlers (MinHook inline hooks on libxess_fg.dll)
// ============================================================================

HMODULE FindOptiScalerModule(uint64_t& outBase, uint32_t& outSize) noexcept
{
	outBase = 0u;
	outSize = 0u;
	const HMODULE self = SelfModule();
	const HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, GetCurrentProcessId());
	if (snap == INVALID_HANDLE_VALUE)
		return nullptr;

	MODULEENTRY32W me{};
	me.dwSize = sizeof(me);
	HMODULE fallbackProxy = nullptr;
	uint64_t fallbackBase = 0u;
	uint32_t fallbackSize = 0u;

	if (Module32FirstW(snap, &me))
	{
		do
		{
			if (!me.hModule || me.hModule == self)
				continue;
			const std::wstring_view modName(me.szModule);
			const std::wstring_view exePath(me.szExePath);
			if (EqualsAsciiInsensitive(modName, L"OptiScaler.dll"))
			{
				outBase = reinterpret_cast<uint64_t>(me.modBaseAddr);
				outSize = static_cast<uint32_t>(me.modBaseSize);
				CloseHandle(snap);
				return me.hModule;
			}
			// Skip system directories when looking for renamed OptiScaler proxy DLLs.
			bool inWindows = false;
			for (size_t i = 0; i + 9u <= exePath.size(); ++i)
			{
				if ((exePath[i] == L'\\' || exePath[i] == L'/') &&
					_wcsnicmp(exePath.data() + i + 1u, L"windows", 7) == 0 &&
					(exePath[i + 8u] == L'\\' || exePath[i + 8u] == L'/'))
				{
					inWindows = true;
					break;
				}
			}
			if (inWindows || fallbackProxy != nullptr)
				continue;
			if (EqualsAsciiInsensitive(modName, L"dxgi.dll") ||
				EqualsAsciiInsensitive(modName, L"d3d12.dll") ||
				EqualsAsciiInsensitive(modName, L"winmm.dll") ||
				EqualsAsciiInsensitive(modName, L"version.dll") ||
				EqualsAsciiInsensitive(modName, L"winhttp.dll") ||
				EqualsAsciiInsensitive(modName, L"dbghelp.dll") ||
				EqualsAsciiInsensitive(modName, L"xinput1_3.dll") ||
				EqualsAsciiInsensitive(modName, L"dinput8.dll"))
			{
				fallbackProxy = me.hModule;
				fallbackBase = reinterpret_cast<uint64_t>(me.modBaseAddr);
				fallbackSize = static_cast<uint32_t>(me.modBaseSize);
			}
		} while (Module32NextW(snap, &me));
	}
	CloseHandle(snap);

	outBase = fallbackBase;
	outSize = fallbackSize;
	return fallbackProxy;
}

std::string ResolveCallerName(void* returnAddr) noexcept
{
	if (!returnAddr)
		return "unknown";
	HMODULE callerMod = nullptr;
	if (!GetModuleHandleExW(
			GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
			reinterpret_cast<LPCWSTR>(returnAddr),
			&callerMod) || !callerMod)
		return "unknown";

	uint64_t optiBase = 0u;
	uint32_t optiSize = 0u;
	const HMODULE optiMod = FindOptiScalerModule(optiBase, optiSize);
	if (optiMod && callerMod == optiMod)
		return "OptiScaler";

	wchar_t pathBuf[MAX_PATH]{};
	const DWORD len = GetModuleFileNameW(callerMod, pathBuf, static_cast<DWORD>(std::size(pathBuf)));
	if (len == 0u || len >= std::size(pathBuf))
		return "unknown";
	const std::wstring_view full(pathBuf, len);
	const size_t slash = full.find_last_of(L"\\/");
	const std::wstring_view file = (slash != std::wstring_view::npos) ? full.substr(slash + 1u) : full;
	std::string out;
	out.reserve(file.size());
	for (wchar_t ch : file)
		out.push_back((ch >= 0x20 && ch <= 0x7E) ? static_cast<char>(ch) : '?');
	return out.empty() ? "unknown" : out;
}

xefg_swapchain_result_t Detour_GetVersion(xefg_swapchain_version_t* pVersion) noexcept
{
	CallbackScope cb;
	return gEatRealApi.GetVersion ? gEatRealApi.GetVersion(pVersion) : XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
}

xefg_swapchain_result_t Detour_D3D12CreateContext(ID3D12Device* pDevice, xefg_swapchain_handle_t* phSwapChain) noexcept
{
	CallbackScope cb;
	XeFgHost::FlushPendingAttachLog();

	static std::once_flag sFirstCallOnce;
	void* const retAddr = _ReturnAddress();
	std::call_once(sFirstCallOnce, [retAddr]() noexcept {
		const std::string caller = ResolveCallerName(retAddr);
		Log::Info("xefg_host \"state\":\"first_call\",\"fn\":\"D3D12CreateContext\",\"caller\":\"{}\"", caller);
	});

	HMODULE mod = gEatModule.load(std::memory_order_acquire);
	if (!mod || !gEatRealApi.D3D12CreateContext)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;

	// Deferred Intel Authenticode check (MUST run outside loader lock, never in LdrRegisterDllNotification).
	std::call_once(gEatAuthenticodeOnce, [mod]() noexcept {
		if (XeFG::Module() == mod)
		{
			gEatAuthenticodeOk.store(true, std::memory_order_release);
			return;
		}
		gEatAuthenticodeOk.store(XeFG::VerifyModuleIntelAuthenticode(mod), std::memory_order_release);
	});
	if (!gEatAuthenticodeOk.load(std::memory_order_acquire))
	{
		{
			auto& s = State();
			std::lock_guard lock(s.mutex);
			s.attachMode = "skipped";
			s.attachReason = "untrusted_signer";
			s.routeState = "skipped";
		}
		return gEatRealApi.D3D12CreateContext(pDevice, phSwapChain);
	}

	// Bind XeFG internal RVAs to this exact module outside State().mutex (first-bound module wins).
	std::call_once(gEatResolveOnce, [mod]() noexcept {
		if (XeFG::BindOrMatch(mod))
		{
			gEatBindOk.store(true, std::memory_order_release);
			return;
		}
		HMODULE bound = XeFG::Module();
		if (bound && bound != mod)
		{
			const std::string boundVer = PeVersion::QueryModuleFileVersionString(bound);
			const std::string thisVer = PeVersion::QueryModuleFileVersionString(mod);
			Log::Info("xefg_host \"attach\":\"skipped\",\"reason\":\"second_xefg_module\",\"bound\":\"{} {}\",\"this\":\"{} {}\"",
				Log::PathToUtf8(ModulePath(bound)), boundVer.empty() ? "unknown" : boundVer,
				Log::PathToUtf8(ModulePath(mod)), thisVer.empty() ? "unknown" : thisVer);
			xefg_cuda::NotifySecondXeFgModule();
			auto& s = State();
			std::lock_guard lock(s.mutex);
			s.attachMode = "skipped";
			s.attachReason = "second_xefg_module";
			s.routeState = "skipped";
		}
		else
		{
			auto& s = State();
			std::lock_guard lock(s.mutex);
			s.attachMode = "skipped";
			s.attachReason = "resolve_failed";
			s.routeState = "skipped";
		}
	});

	if (!gEatBindOk.load(std::memory_order_acquire))
		return gEatRealApi.D3D12CreateContext(pDevice, phSwapChain);

	return Impl_D3D12CreateContext(gEatRealApi, mod, pDevice, phSwapChain, /*isAutoDetour=*/true);
}

xefg_swapchain_result_t Detour_GetProperties(xefg_swapchain_handle_t hSwapChain, xefg_swapchain_properties_t* pProperties) noexcept
{
	CallbackScope cb;
	return Impl_GetProperties(gEatRealApi, hSwapChain, pProperties);
}

xefg_swapchain_result_t Detour_D3D12GetProperties(
	xefg_swapchain_handle_t hSwapChain,
	const xefg_swapchain_d3d12_init_params_t* pInitParams,
	uint32_t backBufferWidth,
	uint32_t backBufferHeight,
	DXGI_FORMAT backBufferFormat,
	xefg_swapchain_properties_t* pProperties) noexcept
{
	CallbackScope cb;
	return Impl_D3D12GetProperties(gEatRealApi, hSwapChain, pInitParams, backBufferWidth, backBufferHeight, backBufferFormat, pProperties);
}

xefg_swapchain_result_t Detour_D3D12InitFromSwapChainDesc(
	xefg_swapchain_handle_t hSwapChain,
	HWND hWnd,
	const DXGI_SWAP_CHAIN_DESC1* pDesc,
	const DXGI_SWAP_CHAIN_FULLSCREEN_DESC* pFullscreenDesc,
	ID3D12CommandQueue* pApplicationSwapChainCommandQueue,
	IDXGIFactory2* pDxgiFactory,
	const xefg_swapchain_d3d12_init_params_t* pInitParams) noexcept
{
	CallbackScope cb;
	if (!gEatBindOk.load(std::memory_order_acquire))
		return gEatRealApi.D3D12InitFromSwapChainDesc
			? gEatRealApi.D3D12InitFromSwapChainDesc(
				hSwapChain, hWnd, pDesc, pFullscreenDesc, pApplicationSwapChainCommandQueue, pDxgiFactory, pInitParams)
			: XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	return Impl_D3D12InitFromSwapChainDesc(
		gEatRealApi, hSwapChain, hWnd, pDesc, pFullscreenDesc, pApplicationSwapChainCommandQueue, pDxgiFactory, pInitParams);
}

xefg_swapchain_result_t Detour_D3D12InitFromSwapChain(
	xefg_swapchain_handle_t hSwapChain,
	ID3D12CommandQueue* pApplicationSwapChainCommandQueue,
	const xefg_swapchain_d3d12_init_params_t* pInitParams) noexcept
{
	CallbackScope cb;
	if (!gEatBindOk.load(std::memory_order_acquire))
		return gEatRealApi.D3D12InitFromSwapChain
			? gEatRealApi.D3D12InitFromSwapChain(hSwapChain, pApplicationSwapChainCommandQueue, pInitParams)
			: XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	return Impl_D3D12InitFromSwapChain(gEatRealApi, hSwapChain, pApplicationSwapChainCommandQueue, pInitParams);
}

xefg_swapchain_result_t Detour_SetNumInterpolatedFrames(xefg_swapchain_handle_t hSwapChain, uint32_t numInterpolatedFrames) noexcept
{
	CallbackScope cb;
	return Impl_SetNumInterpolatedFrames(gEatRealApi, hSwapChain, numInterpolatedFrames);
}

xefg_swapchain_result_t Detour_Destroy(xefg_swapchain_handle_t hSwapChain) noexcept
{
	CallbackScope cb;
	return Impl_Destroy(gEatRealApi, hSwapChain);
}

// What Intel's swap chain is told of a frame: the view of the one before where this one came without (LastView.h), and its time without the game's hitches
// (HostFrameTime.h). into: where the changed constants are kept
const xefg_swapchain_frame_constant_data_t* SteadyConstants(
	xefg_swapchain_handle_t chain, const xefg_swapchain_frame_constant_data_t* told, xefg_swapchain_frame_constant_data_t& into) noexcept
{
	if (!told)
		return told;
	static std::mutex lock;
	static xefg_host_frame_time::Smoother smoother;
	static LastView view;
	static xefg_swapchain_handle_t viewOf = nullptr;
	static const double tick = [] { LARGE_INTEGER f{}; QueryPerformanceFrequency(&f); return 1000.0 / static_cast<double>(f.QuadPart); }();
	LARGE_INTEGER now{};
	QueryPerformanceCounter(&now);
	std::scoped_lock hold(lock);
	into = *told;
	if (std::exchange(viewOf, chain) != chain)
		view.Reset();
	const bool kept = view.Fill(into.viewMatrix);
	if (static bool said = false; kept && !std::exchange(said, true))
		Log::Info("xefg_host: a frame came without the game's camera, which the ones before it had. Such frames keep the view of the one before, or XeFG would take them for another scene");
	if (!Plugin::options.hostSteadyFrameTime.load(std::memory_order_relaxed))
		return kept ? &into : told;
	if (Pacing::HostPresentWait::Paces()) // the mod spaces the frames then, not Intel's code
	{
		smoother.Reset();
		return kept ? &into : told;
	}
	into.frameRenderTime = smoother.Next(into.frameRenderTime, static_cast<double>(now.QuadPart) * tick);
	return &into;
}

xefg_swapchain_result_t Detour_TagFrameConstants(
	xefg_swapchain_handle_t hSwapChain, uint32_t frameId, const xefg_swapchain_frame_constant_data_t* pConstants) noexcept
{
	CallbackScope cb;
	if (pConstants && warp_probe::IsEnabled())
		warp_probe::ObserveFrame(pConstants->viewMatrix, pConstants->resetHistory != 0u, GetTickCount64());
	xemfg_hold::Want(Plugin::options.hostLowLatency.load(std::memory_order_relaxed)); // turned on or off in the game
	xefg_swapchain_frame_constant_data_t steady;
	return gEatRealApi.TagFrameConstants ? gEatRealApi.TagFrameConstants(hSwapChain, frameId, SteadyConstants(hSwapChain, pConstants, steady)) : XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
}

// Before the next picture is shown: what Intel's swap chain made of the one before (HostShown.h)
struct Shown
{
	std::mutex mutex;
	xefg_host_shown::Counter counter;
	xefg_swapchain_handle_t of = nullptr;
}& gShown = *new Shown; // the process may end in a call

void CountShown(const RealXeFgApi& api, xefg_swapchain_handle_t chain) noexcept
{
	xefg_swapchain_present_status_t status{};
	if (!api.GetLastPresentStatus || static_cast<int32_t>(api.GetLastPresentStatus(chain, &status)) != 0)
		return;
	try
	{
		const std::scoped_lock lock(gShown.mutex);
		if (std::exchange(gShown.of, chain) != chain)
			gShown.counter.Reset();
		using Says = xefg_host_shown::Counter::Says;
		const Says says = gShown.counter.Add(status.framesPresented, static_cast<int32_t>(status.frameGenResult), status.isFrameGenEnabled != 0u);
		const auto& last = gShown.counter.Last();
		if (says == Says::First)
			Log::Info("XeFG host: Intel's swap chain showed {} frames for the first {} pictures of the game's, {} of them alone", last.shown, last.pictures, last.alone);
		else if (says == Says::Gaps)
			Log::Warn("XeFG host: {} of the last {} pictures of the game's were shown without generated frames (Intel's library gave {})", last.alone, last.pictures, last.why);
	}
	catch (...)
	{
	}
}

xefg_swapchain_result_t Detour_SetPresentId(xefg_swapchain_handle_t hSwapChain, uint32_t frameId) noexcept
{
	CallbackScope cb;
	CountShown(gEatRealApi, hSwapChain);
	return gEatRealApi.SetPresentId ? gEatRealApi.SetPresentId(hSwapChain, frameId) : XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
}

xefg_swapchain_result_t Detour_GetLastPresentStatus(
	xefg_swapchain_handle_t hSwapChain, xefg_swapchain_present_status_t* pPresentStatus) noexcept
{
	CallbackScope cb;
	return gEatRealApi.GetLastPresentStatus ? gEatRealApi.GetLastPresentStatus(hSwapChain, pPresentStatus) : XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
}

xefg_swapchain_result_t Detour_SetLoggingCallback(
	xefg_swapchain_handle_t hSwapChain,
	xefg_swapchain_logging_level_t loggingLevel,
	xefg_swapchain_app_log_callback_t loggingCallback,
	void* userData) noexcept
{
	CallbackScope cb;
	return gEatRealApi.SetLoggingCallback
		? gEatRealApi.SetLoggingCallback(hSwapChain, loggingLevel, loggingCallback, userData)
		: XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
}

xefg_swapchain_result_t Detour_SetSceneChangeThreshold(xefg_swapchain_handle_t hSwapChain, float threshold) noexcept
{
	CallbackScope cb;
	return gEatRealApi.SetSceneChangeThreshold
		? gEatRealApi.SetSceneChangeThreshold(hSwapChain, threshold)
		: XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
}

xefg_swapchain_result_t Detour_GetPipelineBuildStatus(xefg_swapchain_handle_t hSwapChain) noexcept
{
	CallbackScope cb;
	if (!gEatBindOk.load(std::memory_order_acquire))
		return gEatRealApi.GetPipelineBuildStatus
			? gEatRealApi.GetPipelineBuildStatus(hSwapChain)
			: XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	return Impl_GetPipelineBuildStatus(gEatRealApi, hSwapChain);
}

xefg_swapchain_result_t Detour_SetUiCompositionState(
	xefg_swapchain_handle_t hSwapChain, xefg_swapchain_ui_composition_state_t uiCompositionState) noexcept
{
	CallbackScope cb;
	return gEatRealApi.SetUiCompositionState
		? gEatRealApi.SetUiCompositionState(hSwapChain, uiCompositionState)
		: XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
}

xefg_swapchain_result_t Detour_EnableDebugFeature(
	xefg_swapchain_handle_t hSwapChain,
	xefg_swapchain_debug_feature_t featureId,
	uint32_t enable,
	void* argument) noexcept
{
	CallbackScope cb;
	return gEatRealApi.EnableDebugFeature
		? gEatRealApi.EnableDebugFeature(hSwapChain, featureId, enable, argument)
		: XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
}

xefg_swapchain_result_t Detour_D3D12BuildPipelines(
	xefg_swapchain_handle_t hSwapChain,
	ID3D12PipelineLibrary* pPipelineLibrary,
	uint8_t blocking,
	uint32_t initFlags) noexcept
{
	CallbackScope cb;
	if (!gEatBindOk.load(std::memory_order_acquire))
		return gEatRealApi.D3D12BuildPipelines
			? gEatRealApi.D3D12BuildPipelines(hSwapChain, pPipelineLibrary, blocking, initFlags)
			: XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	return Impl_D3D12BuildPipelines(gEatRealApi, hSwapChain, pPipelineLibrary, blocking, initFlags);
}

xefg_swapchain_result_t Detour_D3D12GetSwapChainPtr(
	xefg_swapchain_handle_t hSwapChain, REFIID riid, void** ppSwapChain) noexcept
{
	CallbackScope cb;
	return gEatRealApi.D3D12GetSwapChainPtr
		? gEatRealApi.D3D12GetSwapChainPtr(hSwapChain, riid, ppSwapChain)
		: XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
}

xefg_swapchain_result_t Detour_D3D12TagFrameResource(
	xefg_swapchain_handle_t hSwapChain,
	ID3D12CommandList* pCmdList,
	uint32_t frameId,
	const xefg_swapchain_d3d12_resource_data_t* pResourceData) noexcept
{
	CallbackScope cb;
	RecordHostTagFrameResource(pResourceData);
	TellFrameWarp(pResourceData, frameId);
	return gEatRealApi.D3D12TagFrameResource
		? gEatRealApi.D3D12TagFrameResource(hSwapChain, pCmdList, frameId, pResourceData)
		: XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
}

xefg_swapchain_result_t Detour_D3D12SetDescriptorHeap(
	xefg_swapchain_handle_t hSwapChain,
	ID3D12DescriptorHeap* pDescriptorHeap,
	uint32_t descriptorHeapOffsetInBytes) noexcept
{
	CallbackScope cb;
	return gEatRealApi.D3D12SetDescriptorHeap
		? gEatRealApi.D3D12SetDescriptorHeap(hSwapChain, pDescriptorHeap, descriptorHeapOffsetInBytes)
		: XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
}

xefg_swapchain_result_t Detour_D3D12UpdateExternalHeapOnResize(
	xefg_swapchain_handle_t hSwapChain,
	ID3D12Heap* pTempBufferHeap,
	uint64_t bufferHeapOffset,
	ID3D12Heap* pTempTextureHeap,
	uint64_t textureHeapOffset) noexcept
{
	CallbackScope cb;
	QueueHooks::NotifyOverlapDisarm("resize");
	return gEatRealApi.D3D12UpdateExternalHeapOnResize
		? gEatRealApi.D3D12UpdateExternalHeapOnResize(
			hSwapChain, pTempBufferHeap, bufferHeapOffset, pTempTextureHeap, textureHeapOffset)
		: XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
}

xefg_swapchain_result_t Detour_D3D12GetInitializationParameters(
	xefg_swapchain_handle_t hSwapChain, xefg_swapchain_d3d12_init_params_t* pInitParams) noexcept
{
	CallbackScope cb;
	return gEatRealApi.D3D12GetInitializationParameters
		? gEatRealApi.D3D12GetInitializationParameters(hSwapChain, pInitParams)
		: XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
}

// ============================================================================
// Loader-lock-safe EAT patcher (v17r75)
// ============================================================================

struct EatExportSpec
{
	const char* name;
	void* handler;
	void (*assignOriginal)(RealXeFgApi& api, void* fn) noexcept;
};

template <typename FnPtr>
void AssignApiMember(FnPtr& dst, void* fn) noexcept
{
	dst = reinterpret_cast<FnPtr>(fn);
}

constexpr size_t kEatExportCount = 24u;

const std::array<EatExportSpec, kEatExportCount>& EatExportTable() noexcept
{
	static const std::array<EatExportSpec, kEatExportCount> kTable = {{
		{ "xefgSwapChainGetVersion", reinterpret_cast<void*>(&Detour_GetVersion),
			[](RealXeFgApi& a, void* f) noexcept { AssignApiMember(a.GetVersion, f); } },
		{ "xefgSwapChainGetProperties", reinterpret_cast<void*>(&Detour_GetProperties),
			[](RealXeFgApi& a, void* f) noexcept { AssignApiMember(a.GetProperties, f); } },
		{ "xefgSwapChainTagFrameConstants", reinterpret_cast<void*>(&Detour_TagFrameConstants),
			[](RealXeFgApi& a, void* f) noexcept { AssignApiMember(a.TagFrameConstants, f); } },
		{ "xefgSwapChainSetEnabled", reinterpret_cast<void*>(&xefgSwapChainSetEnabled_Stub),
			[](RealXeFgApi& a, void* f) noexcept { AssignApiMember(a.SetEnabled, f); } },
		{ "xefgSwapChainSetPresentId", reinterpret_cast<void*>(&Detour_SetPresentId),
			[](RealXeFgApi& a, void* f) noexcept { AssignApiMember(a.SetPresentId, f); } },
		{ "xefgSwapChainGetLastPresentStatus", reinterpret_cast<void*>(&Detour_GetLastPresentStatus),
			[](RealXeFgApi& a, void* f) noexcept { AssignApiMember(a.GetLastPresentStatus, f); } },
		{ "xefgSwapChainSetLoggingCallback", reinterpret_cast<void*>(&Detour_SetLoggingCallback),
			[](RealXeFgApi& a, void* f) noexcept { AssignApiMember(a.SetLoggingCallback, f); } },
		{ "xefgSwapChainDestroy", reinterpret_cast<void*>(&Detour_Destroy),
			[](RealXeFgApi& a, void* f) noexcept { AssignApiMember(a.Destroy, f); } },
		{ "xefgSwapChainSetLatencyReduction", reinterpret_cast<void*>(&xefgSwapChainSetLatencyReduction_Stub),
			[](RealXeFgApi& a, void* f) noexcept { AssignApiMember(a.SetLatencyReduction, f); } },
		{ "xefgSwapChainSetSceneChangeThreshold", reinterpret_cast<void*>(&Detour_SetSceneChangeThreshold),
			[](RealXeFgApi& a, void* f) noexcept { AssignApiMember(a.SetSceneChangeThreshold, f); } },
		{ "xefgSwapChainGetPipelineBuildStatus", reinterpret_cast<void*>(&Detour_GetPipelineBuildStatus),
			[](RealXeFgApi& a, void* f) noexcept { AssignApiMember(a.GetPipelineBuildStatus, f); } },
		{ "xefgSwapChainSetNumInterpolatedFrames", reinterpret_cast<void*>(&Detour_SetNumInterpolatedFrames),
			[](RealXeFgApi& a, void* f) noexcept { AssignApiMember(a.SetNumInterpolatedFrames, f); } },
		{ "xefgSwapChainSetUiCompositionState", reinterpret_cast<void*>(&Detour_SetUiCompositionState),
			[](RealXeFgApi& a, void* f) noexcept { AssignApiMember(a.SetUiCompositionState, f); } },
		{ "xefgSwapChainEnableDebugFeature", reinterpret_cast<void*>(&Detour_EnableDebugFeature),
			[](RealXeFgApi& a, void* f) noexcept { AssignApiMember(a.EnableDebugFeature, f); } },
		{ "xefgSwapChainD3D12CreateContext", reinterpret_cast<void*>(&Detour_D3D12CreateContext),
			[](RealXeFgApi& a, void* f) noexcept { AssignApiMember(a.D3D12CreateContext, f); } },
		{ "xefgSwapChainD3D12BuildPipelines", reinterpret_cast<void*>(&Detour_D3D12BuildPipelines),
			[](RealXeFgApi& a, void* f) noexcept { AssignApiMember(a.D3D12BuildPipelines, f); } },
		{ "xefgSwapChainD3D12GetProperties", reinterpret_cast<void*>(&Detour_D3D12GetProperties),
			[](RealXeFgApi& a, void* f) noexcept { AssignApiMember(a.D3D12GetProperties, f); } },
		{ "xefgSwapChainD3D12InitFromSwapChain", reinterpret_cast<void*>(&Detour_D3D12InitFromSwapChain),
			[](RealXeFgApi& a, void* f) noexcept { AssignApiMember(a.D3D12InitFromSwapChain, f); } },
		{ "xefgSwapChainD3D12InitFromSwapChainDesc", reinterpret_cast<void*>(&Detour_D3D12InitFromSwapChainDesc),
			[](RealXeFgApi& a, void* f) noexcept { AssignApiMember(a.D3D12InitFromSwapChainDesc, f); } },
		{ "xefgSwapChainD3D12GetSwapChainPtr", reinterpret_cast<void*>(&Detour_D3D12GetSwapChainPtr),
			[](RealXeFgApi& a, void* f) noexcept { AssignApiMember(a.D3D12GetSwapChainPtr, f); } },
		{ "xefgSwapChainD3D12TagFrameResource", reinterpret_cast<void*>(&Detour_D3D12TagFrameResource),
			[](RealXeFgApi& a, void* f) noexcept { AssignApiMember(a.D3D12TagFrameResource, f); } },
		{ "xefgSwapChainD3D12SetDescriptorHeap", reinterpret_cast<void*>(&Detour_D3D12SetDescriptorHeap),
			[](RealXeFgApi& a, void* f) noexcept { AssignApiMember(a.D3D12SetDescriptorHeap, f); } },
		{ "xefgSwapChainD3D12UpdateExternalHeapOnResize", reinterpret_cast<void*>(&Detour_D3D12UpdateExternalHeapOnResize),
			[](RealXeFgApi& a, void* f) noexcept { AssignApiMember(a.D3D12UpdateExternalHeapOnResize, f); } },
		{ "xefgSwapChainD3D12GetInitializationParameters", reinterpret_cast<void*>(&Detour_D3D12GetInitializationParameters),
			[](RealXeFgApi& a, void* f) noexcept { AssignApiMember(a.D3D12GetInitializationParameters, f); } },
	}};
	return kTable;
}

bool SafeReadBytes(const void* addr, void* dst, size_t size) noexcept
{
	if (!addr || !dst || size == 0u)
		return false;
	SIZE_T bytesRead = 0;
	return ReadProcessMemory(GetCurrentProcess(), addr, dst, size, &bytesRead) != FALSE && bytesRead == size;
}

bool TryApplyFallbackUnlock(HMODULE mod, const char* knownVer) noexcept
{
	if (!mod)
		return false;
	auto& s = State();
	std::lock_guard lock(s.mutex);
	s.fgModule = mod;
	if (s.versionString.empty() && knownVer && knownVer[0])
		s.versionString = knownVer;
	ApplyHostUnlockLocked(s);
	return s.unlockState == "ok";
}

bool TryAttachInlineToModule(HMODULE mod, std::wstring_view baseName) noexcept
{
	if (!mod || mod == SelfModule())
		return false;

	const bool isIgxess = EqualsAsciiInsensitive(baseName, L"igxess_fg.dll");
	if (!isIgxess && !EqualsAsciiInsensitive(baseName, L"libxess_fg.dll"))
		return false;
	if (isIgxess)
		return false;

	const auto* base = reinterpret_cast<const uint8_t*>(mod);
	const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
	if (dos->e_magic != IMAGE_DOS_SIGNATURE || dos->e_lfanew <= 0 || dos->e_lfanew > 0x1000)
		return false;

	const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
	if (nt->Signature != IMAGE_NT_SIGNATURE ||
		nt->FileHeader.Machine != IMAGE_FILE_MACHINE_AMD64 ||
		nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC)
		return false;

	const uint32_t sizeOfImage = nt->OptionalHeader.SizeOfImage;
	if (sizeOfImage < 0x10000u)
		return false;

	const char* knownVer = nullptr;
	const bool isKnownBuild = XeFG::IsKnownBuildHeader(nt->FileHeader.TimeDateStamp, sizeOfImage, &knownVer);

	XeFgHost::HostAutoAttachInput policyIn{};
	policyIn.userMode = ReadUserHostMode();
	policyIn.envForceOff = gEnvForceOffCached.load(std::memory_order_acquire);
	policyIn.envForceOn = gEnvForceOnCached.load(std::memory_order_acquire);
	policyIn.allAdaptersIntel = gAllAdaptersIntel.load(std::memory_order_acquire);
	policyIn.hasForeignMod = gCachedForeignMod.load(std::memory_order_acquire);
	policyIn.isProxyMode = gProxyModeActive.load(std::memory_order_acquire);
	policyIn.alreadyAttached = gEatAttached.load(std::memory_order_acquire);
	policyIn.knownBuild = isKnownBuild;
	policyIn.isIgxessFg = isIgxess;
	policyIn.poisoned = gEatPoisoned.load(std::memory_order_acquire);

	const auto dec = XeFgHost::SelectAutoAttachDecision(policyIn);
	if (dec.outcome != XeFgHost::AutoAttachOutcome::AttachAutoDetour)
	{
		RecordAttachOnce(dec.attach, dec.reason, knownVer ? knownVer : "unknown");
		return false;
	}

	static std::atomic<bool> sAttaching{ false };
	if (sAttaching.exchange(true, std::memory_order_acq_rel))
		return false;
	struct AttachingReset
	{
		~AttachingReset() noexcept { sAttaching.store(false, std::memory_order_release); }
	} attachingReset;
	if (gEatAttached.load(std::memory_order_acquire))
		return false;

	// Parse Export Directory in memory to resolve all target export addresses.
	const auto& expDataDir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXPORT];
	const uint32_t expDirRva = expDataDir.VirtualAddress;
	const uint32_t expDirSize = expDataDir.Size;
	if (expDirRva == 0u || expDirSize < sizeof(IMAGE_EXPORT_DIRECTORY) ||
		expDirRva >= sizeOfImage || expDirSize > sizeOfImage - expDirRva)
	{
		RecordAttachOnce("skipped", "invalid_export_dir", knownVer);
		return false;
	}

	const auto* expDir = reinterpret_cast<const IMAGE_EXPORT_DIRECTORY*>(base + expDirRva);
	const uint32_t numFuncs = expDir->NumberOfFunctions;
	const uint32_t numNames = expDir->NumberOfNames;
	const uint32_t funcsRva = expDir->AddressOfFunctions;
	const uint32_t namesRva = expDir->AddressOfNames;
	const uint32_t ordsRva = expDir->AddressOfNameOrdinals;
	if (numFuncs == 0u || numNames == 0u ||
		funcsRva == 0u || namesRva == 0u || ordsRva == 0u ||
		funcsRva >= sizeOfImage || numFuncs > (sizeOfImage - funcsRva) / sizeof(uint32_t) ||
		namesRva >= sizeOfImage || numNames > (sizeOfImage - namesRva) / sizeof(uint32_t) ||
		ordsRva >= sizeOfImage || numNames > (sizeOfImage - ordsRva) / sizeof(uint16_t))
	{
		RecordAttachOnce("skipped", "invalid_export_dir", knownVer);
		return false;
	}

	const auto* functions = reinterpret_cast<const uint32_t*>(base + funcsRva);
	const auto* nameRvas = reinterpret_cast<const uint32_t*>(base + namesRva);
	const auto* ordinals = reinterpret_cast<const uint16_t*>(base + ordsRva);

	const auto& table = EatExportTable();
	std::array<XeFgHost::EatTargetCheck, kEatExportCount> checks{};
	for (size_t i = 0; i < kEatExportCount; ++i)
	{
		checks[i].name = table[i].name;
		for (uint32_t n = 0; n < numNames; ++n)
		{
			const uint32_t nRva = nameRvas[n];
			if (nRva == 0u || nRva >= sizeOfImage)
				continue;
			const char* expName = reinterpret_cast<const char*>(base + nRva);
			if (std::strcmp(expName, table[i].name) == 0)
			{
				const uint16_t ord = ordinals[n];
				if (ord < numFuncs)
				{
					checks[i].found = true;
					checks[i].slotIndex = ord;
					checks[i].rva = functions[ord];
				}
				break;
			}
		}
	}

	const auto validation = XeFgHost::ValidateEatTargets(
		std::span<const XeFgHost::EatTargetCheck>(checks), expDirRva, expDirSize, sizeOfImage);
	if (!validation.ok)
	{
		RecordAttachOnce("skipped", validation.reason, knownVer);
		return false;
	}

	const MH_STATUS mhInit = MH_Initialize();
	const bool mhInitOk = (mhInit == MH_OK || mhInit == MH_ERROR_ALREADY_INITIALIZED);

	uint64_t optiBase = 0u;
	uint32_t optiSize = 0u;
	(void)FindOptiScalerModule(optiBase, optiSize);

	RealXeFgApi savedApi{};
	std::array<void*, kEatExportCount> hookedTargets{};
	std::array<HookedPrologue, kEatExportCount> savedPrologues{};
	uint32_t hookedCount = 0u;
	uint32_t redirectedCount = 0u;
	uint32_t failedCount = 0u;

	if (mhInitOk)
	{
		for (size_t i = 0; i < kEatExportCount; ++i)
		{
			void* targetAddr = const_cast<uint8_t*>(base + checks[i].rva);
			const uint64_t entryAddr = reinterpret_cast<uint64_t>(targetAddr);

			std::array<uint8_t, 16> entryBytes{};
			const bool hasEntryBytes = SafeReadBytes(targetAddr, entryBytes.data(), entryBytes.size());
			if (hasEntryBytes)
			{
				const auto jmpDec = XeFgHost::DecodeEntryJump(entryBytes, entryAddr);
				uint64_t indirectTarget = 0u;
				bool hasIndirect = false;
				if (jmpDec.isJump && jmpDec.isRipIndirect && jmpDec.indirectSlotAddr != 0u)
				{
					hasIndirect = SafeReadBytes(
						reinterpret_cast<const void*>(jmpDec.indirectSlotAddr),
						&indirectTarget,
						sizeof(indirectTarget));
				}
				if (XeFgHost::IsHostRedirectedEntry(
						entryBytes, entryAddr, indirectTarget, hasIndirect, optiBase, optiSize))
				{
					table[i].assignOriginal(savedApi, targetAddr);
					++redirectedCount;
					continue;
				}
			}

			void* trampoline = nullptr;
			if (MH_CreateHook(targetAddr, table[i].handler, &trampoline) == MH_OK && trampoline != nullptr)
			{
				table[i].assignOriginal(savedApi, trampoline);
				auto& savedPrologue = savedPrologues[hookedCount];
				savedPrologue.addr = entryAddr;
				if (hasEntryBytes)
				{
					std::memcpy(savedPrologue.bytes, entryBytes.data(), entryBytes.size());
					savedPrologue.size = entryBytes.size();
				}
				hookedTargets[hookedCount++] = targetAddr;
				if (MH_QueueEnableHook(targetAddr) != MH_OK)
					++failedCount;
			}
			else
			{
				++failedCount;
			}
		}
	}

	// Publish the trampolines before any hook goes live: a caller entering a handler right after MH_ApplyQueued must
	// already see the originals (MFG Unlocker sets *entry.original before enabling for the same reason).
	// All or nothing, as MFG Unlocker: one export that cannot be hooked leaves the module to the fallback unlock.
	if (mhInitOk && hookedCount > 0u && failedCount == 0u)
	{
		for (uint32_t i = 0; i < hookedCount; ++i)
			gHookedPrologues[i] = savedPrologues[i];
		gHookedPrologueCount.store(hookedCount, std::memory_order_release);
		gEatRealApi = savedApi;
		gEatVersionLiteral = knownVer;
		gEatModule.store(mod, std::memory_order_release);
	}

	bool applyQueuedOk = false;
	if (mhInitOk && hookedCount > 0u && failedCount == 0u)
		applyQueuedOk = (MH_ApplyQueued() == MH_OK);

	XeFgHost::InlineAttachInput inlineIn{};
	inlineIn.mhInitOk = mhInitOk;
	inlineIn.hookedCount = hookedCount;
	inlineIn.redirectedCount = redirectedCount;
	inlineIn.failedCount = failedCount;
	inlineIn.applyQueuedOk = applyQueuedOk;

	auto outcome = XeFgHost::SelectInlineAttachDecision(inlineIn);
	if (outcome.outcome == XeFgHost::InlineAttachOutcome::InlineActive)
	{
		// Pin Intel's libxess_fg.dll so the module and MinHook trampolines stay valid for process lifetime.
		HMODULE pinnedFg = nullptr;
		(void)GetModuleHandleExW(
			GET_MODULE_HANDLE_EX_FLAG_PIN | GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
			reinterpret_cast<LPCWSTR>(base),
			&pinnedFg);

		gEatAttached.store(true, std::memory_order_release);
		RecordAttachOnce("inline", "ok", knownVer, hookedCount, redirectedCount, true);
		return true;
	}

	// Clean up un-enabled hooks before falling back to direct byte-patch unlock. A partially applied queue keeps its
	// trampolines (and the published originals) alive: some hooks may be live, so nothing they need is torn down.
	if (!applyQueuedOk)
	{
		for (uint32_t i = 0; i < hookedCount; ++i)
			(void)MH_RemoveHook(hookedTargets[i]);
		if (hookedCount > 0u && mhInitOk)
		{
			gHookedPrologueCount.store(0u, std::memory_order_release);
			gEatModule.store(nullptr, std::memory_order_release);
		}
	}

	inlineIn.fallbackUnlockOk = TryApplyFallbackUnlock(mod, knownVer);
	outcome = XeFgHost::SelectInlineAttachDecision(inlineIn);
	RecordAttachOnce(outcome.attach, outcome.reason, knownVer, 0u, redirectedCount, true);
	return inlineIn.fallbackUnlockOk;
}

bool ScanAndAttachHostModule() noexcept
{
	if (gEatAttached.load(std::memory_order_acquire) || gProxyModeActive.load(std::memory_order_acquire))
		return gEatAttached.load(std::memory_order_acquire);

	const HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, GetCurrentProcessId());
	if (snap == INVALID_HANDLE_VALUE)
		return false;

	std::vector<XeFgHost::HostModuleCandidate> candidates;
	std::vector<HMODULE> handles;
	std::vector<std::wstring> baseNames;

	const HMODULE self = SelfModule();
	MODULEENTRY32W me{};
	me.dwSize = sizeof(me);
	if (Module32FirstW(snap, &me))
	{
		do
		{
			if (!me.hModule)
				continue;
			const std::wstring_view modName(me.szModule);
			const bool isIgxess = EqualsAsciiInsensitive(modName, L"igxess_fg.dll");
			const bool isLibxess = EqualsAsciiInsensitive(modName, L"libxess_fg.dll");
			if (!isIgxess && !isLibxess)
				continue;

			bool knownBuild = false;
			if (isLibxess && me.hModule != self)
			{
				const auto* base = reinterpret_cast<const uint8_t*>(me.modBaseAddr);
				const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
				if (dos->e_magic == IMAGE_DOS_SIGNATURE && dos->e_lfanew > 0 && dos->e_lfanew <= 0x1000)
				{
					const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
					if (nt->Signature == IMAGE_NT_SIGNATURE &&
						nt->FileHeader.Machine == IMAGE_FILE_MACHINE_AMD64 &&
						nt->OptionalHeader.Magic == IMAGE_NT_OPTIONAL_HDR64_MAGIC)
					{
						knownBuild = XeFG::IsKnownBuildHeader(
							nt->FileHeader.TimeDateStamp, nt->OptionalHeader.SizeOfImage, nullptr);
					}
				}
			}

			XeFgHost::HostModuleCandidate cand{};
			cand.handle = reinterpret_cast<uint64_t>(me.hModule);
			cand.isSelf = (me.hModule == self);
			cand.isIgxessFg = isIgxess;
			cand.isLibxessFg = isLibxess;
			cand.inOptiScalerDir = XeFgHost::IsPathInOptiScalerDir(me.szExePath);
			cand.knownBuild = knownBuild;
			candidates.push_back(cand);
			handles.push_back(me.hModule);
			baseNames.emplace_back(modName);
		} while (Module32NextW(snap, &me));
	}
	CloseHandle(snap);

	const int32_t chosen = XeFgHost::SelectPreferredHostModule(candidates);
	if (chosen < 0 || static_cast<size_t>(chosen) >= handles.size())
		return false;

	const bool ok = TryAttachInlineToModule(handles[static_cast<size_t>(chosen)], baseNames[static_cast<size_t>(chosen)]);
	XeFgHost::FlushPendingAttachLog();
	return ok;
}

DWORD WINAPI DeferredScanThreadProc(LPVOID param) noexcept
{
	const DWORD delayMs = static_cast<DWORD>(reinterpret_cast<uintptr_t>(param));
	if (delayMs > 0u)
		Sleep(delayMs);
	(void)ScanAndAttachHostModule();
	return 0;
}

void ScheduleDeferredScan(DWORD delayMs) noexcept
{
	HANDLE h = CreateThread(
		nullptr, 0, &DeferredScanThreadProc,
		reinterpret_cast<LPVOID>(static_cast<uintptr_t>(delayMs)), 0, nullptr);
	if (h)
		CloseHandle(h);
}

VOID CALLBACK OnDllNotification(
	ULONG notificationReason,
	const XefgLdrDllNotificationData* notificationData,
	PVOID) noexcept
{
	if (notificationReason != kLdrDllNotificationReasonLoaded || !notificationData)
		return;
	const auto& loaded = notificationData->Loaded;
	if (!loaded.DllBase || !loaded.BaseDllName || !loaded.BaseDllName->Buffer || loaded.BaseDllName->Length == 0u)
		return;

	const std::wstring_view baseName(loaded.BaseDllName->Buffer, loaded.BaseDllName->Length / sizeof(wchar_t));
	if (ExecuteGuard::MatchForeignMfgModule(baseName))
	{
		gCachedForeignMod.store(true, std::memory_order_release);
		return;
	}

	if (EqualsAsciiInsensitive(baseName, L"libxess_fg.dll") &&
		!gEatAttached.load(std::memory_order_acquire) &&
		!gProxyModeActive.load(std::memory_order_acquire))
	{
		// Defer MinHook inline patching outside the Windows loader lock.
		ScheduleDeferredScan(0u);
	}
}

std::once_flag gStartAutoAttachOnce;
} // namespace

namespace XeFgHost
{
void StartAutoAttach(const char* caller) noexcept
{
	// Always refresh cached env flags in case caller ran after OptiPluginInit updated options.
	bool envOff = false;
	bool envOn = false;
	ReadEnvHostFlags(envOff, envOn);
	gEnvForceOffCached.store(envOff, std::memory_order_release);
	gEnvForceOnCached.store(envOn, std::memory_order_release);

	std::call_once(gStartAutoAttachOnce, [caller]() noexcept {
		(void)SelfModule();
		(void)PinThisModule();
		gAllAdaptersIntel.store(AreAllHardwareAdaptersIntel(), std::memory_order_release);
		gCachedForeignMod.store(ExecuteGuard::CheckForeignMods(), std::memory_order_release);

		if (HMODULE ntdll = GetModuleHandleW(L"ntdll.dll"))
		{
			const auto regFn = reinterpret_cast<XefgLdrRegisterDllNotificationFn>(
				GetProcAddress(ntdll, "LdrRegisterDllNotification"));
			if (regFn)
			{
				void* cookie = nullptr;
				const LONG st = regFn(0u, &OnDllNotification, nullptr, &cookie);
				if (st == 0 && cookie)
					gDllNotifyCookie.store(cookie, std::memory_order_release);
				else
					Log::Warn("xefg_host LdrRegisterDllNotification failed (status={:#x}, caller={})",
						static_cast<uint32_t>(st), caller ? caller : "?");
			}
		}

		// OptiScaler calls InitializeASI (and so this) from its own DllMain, under the loader lock: MinHook's thread
		// freeze and the Toolhelp walk run on a worker instead. The thread starts once the loader lock is released,
		// long before OptiScaler creates its XeFG swap chain. A second pass catches a missed notification.
		ScheduleDeferredScan(0u);
		ScheduleDeferredScan(250u);
	});

	if (!gEatAttached.load(std::memory_order_acquire))
		ScheduleDeferredScan(0u);

	FlushPendingAttachLog();
}

void FlushPendingAttachLog() noexcept
{
	uint32_t expected = 2u;
	if (!gAttachRecordState.compare_exchange_strong(expected, 3u, std::memory_order_acq_rel))
		return;
	if (gAttachRecord.hasHookCounts)
	{
		Log::Info(
			"xefg_host \"attach\":\"{}\",\"hooks\":{},\"redirected\":{},\"reason\":\"{}\",\"version\":\"{}\"",
			gAttachRecord.attach, gAttachRecord.hooks, gAttachRecord.redirected,
			gAttachRecord.reason, gAttachRecord.version);
	}
	else
	{
		Log::Info("xefg_host \"attach\":\"{}\",\"reason\":\"{}\",\"version\":\"{}\"",
			gAttachRecord.attach, gAttachRecord.reason, gAttachRecord.version);
	}
}

uint64_t GetHostExecuteCount() noexcept
{
	return gHostExecuteCount.load(std::memory_order_relaxed);
}

StatusSnapshot GetStatusSnapshot() noexcept
{
	FlushPendingAttachLog();

	StatusSnapshot snap{};
	{
		const std::scoped_lock lock(gShown.mutex);
		snap.shownEach = gShown.counter.Last().Each();
		snap.shownAlone = gShown.counter.Last().alone;
		snap.shownOf = gShown.counter.Last().pictures;
	}
	auto& s = State();
	std::lock_guard lock(s.mutex);

	const bool eatAttached = gEatAttached.load(std::memory_order_acquire);
	const bool eatPoisoned = gEatPoisoned.load(std::memory_order_acquire);
	const uint32_t recState = gAttachRecordState.load(std::memory_order_acquire);

	snap.poisoned = s.poisoned || eatPoisoned;
	snap.activeContexts = static_cast<uint32_t>(s.contexts.size());
	snap.vendorId = s.lastVendorId;
	snap.activeModel = s.lastModel;
	snap.unlockedMax = s.unlockedMax;
	snap.version = !s.versionString.empty() ? s.versionString
		: (eatAttached ? std::string(gEatVersionLiteral)
			: (recState >= 2u ? std::string(gAttachRecord.version) : std::string{}));
	snap.unlockState = s.unlockState;
	snap.execRoute = HostExecRouteName(gHostExecRouteKind.load(std::memory_order_relaxed));

	if (snap.poisoned)
	{
		snap.state = "poisoned";
		snap.attachMode = "poisoned";
		snap.attachReason = !s.attachReason.empty() ? s.attachReason : "poisoned";
		return snap;
	}

	if (IsHostRouteActiveState(s.routeState))
	{
		snap.active = true;
		snap.attached = true;
		snap.armed = eatAttached;
		snap.state = "active";
		snap.attachMode = !s.attachMode.empty() ? s.attachMode : (eatAttached ? "auto" : "proxy");
		snap.attachReason = "ok";
		return snap;
	}

	if (s.routeState == "intel_native")
	{
		snap.attached = true;
		snap.armed = eatAttached;
		snap.state = "intel_native";
		snap.attachMode = !s.attachMode.empty() ? s.attachMode : (eatAttached ? "auto" : "proxy");
		snap.attachReason = "intel_native";
		return snap;
	}

	if (s.routeState == "skipped" || s.routeState == "off")
	{
		snap.state = s.routeState;
		snap.attachMode = !s.attachMode.empty() ? s.attachMode : s.routeState;
		snap.attachReason = s.attachReason;
		return snap;
	}

	if (eatAttached)
	{
		snap.armed = true;
		snap.state = "armed";
		snap.attachMode = "auto";
		snap.attachReason = "ok";
		return snap;
	}

	if (recState >= 2u)
	{
		if (std::strcmp(gAttachRecord.attach, "late") == 0)
		{
			snap.state = "late";
			snap.attachMode = "late";
			snap.attachReason = gAttachRecord.reason;
		}
		else if (std::strcmp(gAttachRecord.attach, "rolled_back") == 0)
		{
			snap.state = "rolled_back";
			snap.attachMode = "rolled_back";
			snap.attachReason = gAttachRecord.reason;
		}
		else if (std::strcmp(gAttachRecord.reason, "user_disabled") == 0 ||
			std::strcmp(gAttachRecord.reason, "env_disabled") == 0)
		{
			snap.state = "off";
			snap.attachMode = "off";
			snap.attachReason = gAttachRecord.reason;
		}
		else if (std::strcmp(gAttachRecord.attach, "fallback_unlock") == 0)
		{
			snap.state = "fallback_unlock";
			snap.attachMode = "fallback_unlock";
			snap.attachReason = gAttachRecord.reason;
		}
		else if (std::strcmp(gAttachRecord.attach, "proxy") == 0)
		{
			snap.state = s.routeState;
			snap.attachMode = "proxy";
			snap.attachReason = gAttachRecord.reason;
		}
		else
		{
			snap.state = "skipped";
			snap.attachMode = "skipped";
			snap.attachReason = gAttachRecord.reason;
		}
		return snap;
	}

	if (ReadUserHostMode() == HostMode::Off || gEnvForceOffCached.load(std::memory_order_acquire))
	{
		snap.state = "off";
		snap.attachMode = "off";
		snap.attachReason = gEnvForceOffCached.load(std::memory_order_acquire) ? "env_disabled" : "user_disabled";
		return snap;
	}

	snap.state = s.routeState;
	snap.attachMode = s.attachMode;
	snap.attachReason = s.attachReason;
	return snap;
}
} // namespace XeFgHost

// ============================================================================
// Exported xefgSwapChain* entry points (legacy proxy: OptiScaler [Libraries] XeFGPath=...)
// ============================================================================

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainGetVersion(xefg_swapchain_version_t* pVersion)
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (!EnsureProxyRealApi(api) || !api.GetVersion)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	return api.GetVersion(pVersion);
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainD3D12CreateContext(
	ID3D12Device* pDevice, xefg_swapchain_handle_t* phSwapChain)
{
	CallbackScope cb;
	RealXeFgApi api{};
	HMODULE fgMod = nullptr;
	if (!EnsureProxyRealApi(api) || !api.D3D12CreateContext)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	{
		auto& s = State();
		std::lock_guard lock(s.mutex);
		fgMod = s.fgModule ? s.fgModule : gEatModule.load(std::memory_order_acquire);
	}
	return Impl_D3D12CreateContext(api, fgMod, pDevice, phSwapChain, /*isAutoDetour=*/false);
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainGetProperties(
	xefg_swapchain_handle_t hSwapChain, xefg_swapchain_properties_t* pProperties)
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (!EnsureProxyRealApi(api))
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	return Impl_GetProperties(api, hSwapChain, pProperties);
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainD3D12GetProperties(
	xefg_swapchain_handle_t hSwapChain,
	const xefg_swapchain_d3d12_init_params_t* pInitParams,
	uint32_t backBufferWidth,
	uint32_t backBufferHeight,
	DXGI_FORMAT backBufferFormat,
	xefg_swapchain_properties_t* pProperties)
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (!EnsureProxyRealApi(api))
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	return Impl_D3D12GetProperties(api, hSwapChain, pInitParams, backBufferWidth, backBufferHeight, backBufferFormat, pProperties);
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainD3D12InitFromSwapChainDesc(
	xefg_swapchain_handle_t hSwapChain,
	HWND hWnd,
	const DXGI_SWAP_CHAIN_DESC1* pDesc,
	const DXGI_SWAP_CHAIN_FULLSCREEN_DESC* pFullscreenDesc,
	ID3D12CommandQueue* pApplicationSwapChainCommandQueue,
	IDXGIFactory2* pDxgiFactory,
	const xefg_swapchain_d3d12_init_params_t* pInitParams)
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (!EnsureProxyRealApi(api))
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	return Impl_D3D12InitFromSwapChainDesc(
		api, hSwapChain, hWnd, pDesc, pFullscreenDesc, pApplicationSwapChainCommandQueue, pDxgiFactory, pInitParams);
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainD3D12InitFromSwapChain(
	xefg_swapchain_handle_t hSwapChain,
	ID3D12CommandQueue* pApplicationSwapChainCommandQueue,
	const xefg_swapchain_d3d12_init_params_t* pInitParams)
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (!EnsureProxyRealApi(api))
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	return Impl_D3D12InitFromSwapChain(api, hSwapChain, pApplicationSwapChainCommandQueue, pInitParams);
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainSetNumInterpolatedFrames(
	xefg_swapchain_handle_t hSwapChain, uint32_t numInterpolatedFrames)
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (!EnsureProxyRealApi(api))
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	return Impl_SetNumInterpolatedFrames(api, hSwapChain, numInterpolatedFrames);
}

// v17r59g / v17r75: Export xefgSwapChainSetEnabled and xefgSwapChainSetLatencyReduction directly to the
// MASM PROC FRAME tail-jump stubs (src/host/XeFgHostTailJump.asm) so _ReturnAddress() seen by
// real libxess_fg.dll remains inside the caller (OptiScaler's FromOptiScaler check).
// In auto-detour mode, the EAT stubs jump directly to these same MASM stubs and Pre* returns the saved original RVA.
#pragma comment(linker, "/EXPORT:xefgSwapChainSetEnabled=xefgSwapChainSetEnabled_Stub")
#pragma comment(linker, "/EXPORT:xefgSwapChainSetLatencyReduction=xefgSwapChainSetLatencyReduction_Stub")

extern "C" void* XeFgHost_PreSetEnabled(
	xefg_swapchain_handle_t hSwapChain, uint32_t enable) noexcept
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (gEatAttached.load(std::memory_order_acquire))
	{
		api = gEatRealApi;
	}
	else if (!EnsureProxyRealApi(api))
	{
		return nullptr;
	}
	if (!api.SetEnabled)
		return nullptr;

	{
		auto& s = State();
		std::lock_guard lock(s.mutex);
		if (const auto it = s.contexts.find(hSwapChain); it != s.contexts.end())
			it->second.enabled = (enable != 0u);
	}
	if (enable == 0u)
	{
		gHostShareGeneration.fetch_add(1u, std::memory_order_acq_rel);
		xemfg_warp::host::Pause();
	}
	Pacing::HostPresentWait::SetFgEnabled(enable != 0u);
	OnHostFgEnabledChanged(enable != 0u);
	return reinterpret_cast<void*>(api.SetEnabled);
}

extern "C" void* XeFgHost_PreSetLatencyReduction(
	xefg_swapchain_handle_t hSwapChain, void* hXeLLContext) noexcept
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (gEatAttached.load(std::memory_order_acquire))
	{
		api = gEatRealApi;
	}
	else if (!EnsureProxyRealApi(api))
	{
		return nullptr;
	}
	if (!api.SetLatencyReduction)
		return nullptr;

	{
		auto& s = State();
		std::lock_guard lock(s.mutex);
		if (const auto it = s.contexts.find(hSwapChain); it != s.contexts.end())
			it->second.latencyReduction = hXeLLContext;
	}
	return reinterpret_cast<void*>(api.SetLatencyReduction);
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainDestroy(xefg_swapchain_handle_t hSwapChain)
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (!EnsureProxyRealApi(api))
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	return Impl_Destroy(api, hSwapChain);
}

// ---- Legacy proxy pass-through exports ----

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainTagFrameConstants(
	xefg_swapchain_handle_t hSwapChain, uint32_t frameId, const xefg_swapchain_frame_constant_data_t* pConstants)
{
	CallbackScope cb;
	if (pConstants && warp_probe::IsEnabled())
		warp_probe::ObserveFrame(pConstants->viewMatrix, pConstants->resetHistory != 0u, GetTickCount64());
	RealXeFgApi api{};
	if (!EnsureProxyRealApi(api) || !api.TagFrameConstants)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	xefg_swapchain_frame_constant_data_t steady;
	return api.TagFrameConstants(hSwapChain, frameId, SteadyConstants(hSwapChain, pConstants, steady));
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainSetPresentId(
	xefg_swapchain_handle_t hSwapChain, uint32_t frameId)
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (!EnsureProxyRealApi(api) || !api.SetPresentId)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	CountShown(api, hSwapChain);
	return api.SetPresentId(hSwapChain, frameId);
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainGetLastPresentStatus(
	xefg_swapchain_handle_t hSwapChain, xefg_swapchain_present_status_t* pPresentStatus)
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (!EnsureProxyRealApi(api) || !api.GetLastPresentStatus)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	return api.GetLastPresentStatus(hSwapChain, pPresentStatus);
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainSetLoggingCallback(
	xefg_swapchain_handle_t hSwapChain,
	xefg_swapchain_logging_level_t loggingLevel,
	xefg_swapchain_app_log_callback_t loggingCallback,
	void* userData)
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (!EnsureProxyRealApi(api) || !api.SetLoggingCallback)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	return api.SetLoggingCallback(hSwapChain, loggingLevel, loggingCallback, userData);
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainSetSceneChangeThreshold(
	xefg_swapchain_handle_t hSwapChain, float threshold)
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (!EnsureProxyRealApi(api) || !api.SetSceneChangeThreshold)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	return api.SetSceneChangeThreshold(hSwapChain, threshold);
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainGetPipelineBuildStatus(xefg_swapchain_handle_t hSwapChain)
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (!EnsureProxyRealApi(api) || !api.GetPipelineBuildStatus)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	return Impl_GetPipelineBuildStatus(api, hSwapChain);
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainSetUiCompositionState(
	xefg_swapchain_handle_t hSwapChain, xefg_swapchain_ui_composition_state_t uiCompositionState)
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (!EnsureProxyRealApi(api) || !api.SetUiCompositionState)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	return api.SetUiCompositionState(hSwapChain, uiCompositionState);
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainEnableDebugFeature(
	xefg_swapchain_handle_t hSwapChain,
	xefg_swapchain_debug_feature_t featureId,
	uint32_t enable,
	void* argument)
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (!EnsureProxyRealApi(api) || !api.EnableDebugFeature)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	return api.EnableDebugFeature(hSwapChain, featureId, enable, argument);
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainD3D12BuildPipelines(
	xefg_swapchain_handle_t hSwapChain,
	ID3D12PipelineLibrary* pPipelineLibrary,
	uint8_t blocking,
	uint32_t initFlags)
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (!EnsureProxyRealApi(api) || !api.D3D12BuildPipelines)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	return Impl_D3D12BuildPipelines(api, hSwapChain, pPipelineLibrary, blocking, initFlags);
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainD3D12GetSwapChainPtr(
	xefg_swapchain_handle_t hSwapChain, REFIID riid, void** ppSwapChain)
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (!EnsureProxyRealApi(api) || !api.D3D12GetSwapChainPtr)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	return api.D3D12GetSwapChainPtr(hSwapChain, riid, ppSwapChain);
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainD3D12TagFrameResource(
	xefg_swapchain_handle_t hSwapChain,
	ID3D12CommandList* pCmdList,
	uint32_t frameId,
	const xefg_swapchain_d3d12_resource_data_t* pResourceData)
{
	CallbackScope cb;
	RecordHostTagFrameResource(pResourceData);
	TellFrameWarp(pResourceData, frameId);
	RealXeFgApi api{};
	if (!EnsureProxyRealApi(api) || !api.D3D12TagFrameResource)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	return api.D3D12TagFrameResource(hSwapChain, pCmdList, frameId, pResourceData);
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainD3D12SetDescriptorHeap(
	xefg_swapchain_handle_t hSwapChain,
	ID3D12DescriptorHeap* pDescriptorHeap,
	uint32_t descriptorHeapOffsetInBytes)
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (!EnsureProxyRealApi(api) || !api.D3D12SetDescriptorHeap)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	return api.D3D12SetDescriptorHeap(hSwapChain, pDescriptorHeap, descriptorHeapOffsetInBytes);
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainD3D12UpdateExternalHeapOnResize(
	xefg_swapchain_handle_t hSwapChain,
	ID3D12Heap* pTempBufferHeap,
	uint64_t bufferHeapOffset,
	ID3D12Heap* pTempTextureHeap,
	uint64_t textureHeapOffset)
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (!EnsureProxyRealApi(api) || !api.D3D12UpdateExternalHeapOnResize)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	return api.D3D12UpdateExternalHeapOnResize(
		hSwapChain, pTempBufferHeap, bufferHeapOffset, pTempTextureHeap, textureHeapOffset);
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainD3D12GetInitializationParameters(
	xefg_swapchain_handle_t hSwapChain, xefg_swapchain_d3d12_init_params_t* pInitParams)
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (!EnsureProxyRealApi(api) || !api.D3D12GetInitializationParameters)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	return api.D3D12GetInitializationParameters(hSwapChain, pInitParams);
}

namespace XeFgHost
{
	FARPROC OriginalXeFgExport(HMODULE module, const char* name) noexcept
	{
		if (module != nullptr && name != nullptr && gEatAttached.load(std::memory_order_acquire) &&
			gEatModule.load(std::memory_order_acquire) == module &&
			std::strcmp(name, "xefgSwapChainGetVersion") == 0 && gEatRealApi.GetVersion != nullptr)
			return reinterpret_cast<FARPROC>(gEatRealApi.GetVersion);
		return module != nullptr && name != nullptr ? GetProcAddress(module, name) : nullptr;
	}

	void RestoreHookedBytes(uintptr_t addr, void* buf, size_t n) noexcept
	{
		const uint32_t count = gHookedPrologueCount.load(std::memory_order_acquire);
		if (count == 0u || buf == nullptr || n == 0u)
			return;
		const uintptr_t readStart = addr;
		const uintptr_t readEnd = (n <= UINTPTR_MAX - addr) ? (addr + n) : UINTPTR_MAX;
		auto* out = static_cast<uint8_t*>(buf);
		for (uint32_t i = 0; i < count; ++i)
		{
			const auto& entry = gHookedPrologues[i];
			if (entry.size == 0u)
				continue;
			const uintptr_t hookStart = entry.addr;
			const uintptr_t hookEnd = hookStart + entry.size;
			const uintptr_t overlapStart = (readStart > hookStart) ? readStart : hookStart;
			const uintptr_t overlapEnd = (readEnd < hookEnd) ? readEnd : hookEnd;
			if (overlapStart < overlapEnd)
			{
				std::memcpy(
					out + (overlapStart - readStart),
					entry.bytes + (overlapStart - hookStart),
					static_cast<size_t>(overlapEnd - overlapStart));
			}
		}
	}
}
