#include "XeFgHost.h"
#include "XeFgHostPolicy.h"
#include "XeFgPatchTransaction.h"

#include "../Log.h"
#include "../MfgKernels.h"
#include "../MfgPort/AdapterIdentity.h"
#include "../MfgPort/ExecuteGuard.h"
#include "../MfgPort/RuntimeLayout.h"
#include "../MfgPort/Wmma/wmma_route.h"
#include "../PeVersion.h"
#include "../Plugin.h"
#include "../XeFG.h"
#include "../pacing/HostPresentWait.h"

#include <Windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cwchar>
#include <mutex>
#include <string>
#include <unordered_map>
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
#pragma pack(pop)

struct xefg_swapchain_d3d12_init_params_t;
struct xefg_swapchain_frame_constant_data_t;
struct xefg_swapchain_present_status_t;
struct xefg_swapchain_d3d12_resource_data_t;

namespace
{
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
	uint32_t unlockedMax = 0;
	std::string unlockState = "none";
	std::string versionString;
	std::string routeState = "inactive";

	XeFgHost::Win32ImageBackend fgBackend{};
	XeFgHost::Win32ImageBackend llBackend{};
	std::vector<XeFgHost::Patch> appliedFgPatches;
	std::vector<XeFgHost::Patch> appliedLlPatches;

	uint64_t nextGeneration = 1;
	std::unordered_map<xefg_swapchain_handle_t, HostContextEntry> contexts;
	uint32_t lastVendorId = 0;
	int32_t lastModel = 0;
	bool attachLogged = false;
};

HostState& State()
{
	static HostState s;
	return s;
}

std::atomic<uint32_t> gActiveCallbacks{ 0 };

struct CallbackScope
{
	CallbackScope() noexcept { gActiveCallbacks.fetch_add(1u, std::memory_order_acq_rel); }
	~CallbackScope() noexcept { gActiveCallbacks.fetch_sub(1u, std::memory_order_release); }
};

template <typename Fn>
void ResolveProc(HMODULE mod, const char* name, Fn& out) noexcept
{
	out = reinterpret_cast<Fn>(GetProcAddress(mod, name));
}

bool EnsureRealApiLocked(HostState& s) noexcept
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

bool EnsureRealApi(RealXeFgApi& outApi) noexcept
{
	auto& s = State();
	std::lock_guard lock(s.mutex);
	if (!EnsureRealApiLocked(s))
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

		// Determine safe unlock ceiling:
		//   - Up to 5 (6x) if libxell.dll is loaded and either ungated (SDK 2.1.x) or has verified 0xD1C9 gate.
		//   - Otherwise 3 (4x), which libxell allows without patching libxell.dll.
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
					// Ungated XeLL setter (SDK 2.1.x): supports up to 6x without patching libxell.dll.
					targetGenerated = XeFgHost::kMaxUnlockGenerated;
				}
			}
			catch (...)
			{
				// Unknown libxell build: stay safely at 4x (3 interpolated frames) without touching libxell.dll.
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
				// Roll back fgPatches so the process never runs half-patched.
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

void ApplyWmmaGateBeforeInit(int32_t model) noexcept
{
	const bool wmmaReady = (Plugin::wmmaSupport.load(std::memory_order_acquire) == Plugin::WmmaSupport::Supported);
	const bool wmmaRequested = (Plugin::options.path.load(std::memory_order_relaxed) == Plugin::Path::Wmma);
	const bool useWmma = XeFgHost::ShouldEnableWmmaForHostModel(model, wmmaReady, wmmaRequested);
	xefg_wmma::SetEnabled(useWmma);
}
} // namespace

namespace XeFgHost
{
StatusSnapshot GetStatusSnapshot() noexcept
{
	StatusSnapshot snap{};
	auto& s = State();
	std::lock_guard lock(s.mutex);
	snap.attached = (s.routeState == "attached" || s.routeState == "intel_native");
	snap.poisoned = s.poisoned;
	snap.activeContexts = static_cast<uint32_t>(s.contexts.size());
	snap.vendorId = s.lastVendorId;
	snap.activeModel = s.lastModel;
	snap.unlockedMax = s.unlockedMax;
	snap.state = s.routeState;
	snap.version = s.versionString;
	snap.unlockState = s.unlockState;
	return snap;
}
} // namespace XeFgHost

// ============================================================================
// Exported xefgSwapChain* entry points (OptiScaler [Libraries] XeFGPath=...)
// ============================================================================

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainGetVersion(xefg_swapchain_version_t* pVersion)
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (!EnsureRealApi(api) || !api.GetVersion)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	return api.GetVersion(pVersion);
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainD3D12CreateContext(
	ID3D12Device* pDevice, xefg_swapchain_handle_t* phSwapChain)
{
	CallbackScope cb;
	RealXeFgApi api{};
	int32_t modelForWmma = MfgKernels::Dp4aModel;
	uint32_t vendorId = 0;
	uint32_t unlockedMax = 0;
	bool hostActive = false;

	{
		auto& s = State();
		std::lock_guard lock(s.mutex);
		if (!EnsureRealApiLocked(s) || !s.api.D3D12CreateContext)
			return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;

		vendorId = ProbeDeviceVendorId(pDevice);
		if (vendorId != 0)
		{
			s.lastVendorId = vendorId;
			Plugin::gpuVendorId.store(vendorId, std::memory_order_relaxed);
		}

		bool envOff = false;
		bool envOn = false;
		ReadEnvHostFlags(envOff, envOn);
		const auto userMode = (Plugin::options.xefgHostMode.load(std::memory_order_relaxed) == 1)
			? XeFgHost::HostMode::Off
			: XeFgHost::HostMode::Auto;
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
			modelForWmma = mfgOk ? MfgKernels::MfgModel : MfgKernels::Dp4aModel;
			if (void* execAddr = XeFG::ExecuteAddress())
				ExecuteGuard::Install(execAddr);
			if (decision.applyUnlock)
				ApplyHostUnlockLocked(s);
			s.routeState = s.poisoned ? "poisoned" : "attached";
		}
		else if (decision.active && vendorId == XeFgHost::kVendorIntel)
		{
			modelForWmma = 17;
			s.unlockState = "skipped";
			s.routeState = "intel_native";
		}
		else
		{
			modelForWmma = MfgKernels::Dp4aModel;
			s.unlockState = "skipped";
			s.routeState = decision.reason;
		}

		s.lastModel = modelForWmma;
		unlockedMax = s.unlockedMax;
		api = s.api;

		// Critical v17r58s invariant: set WMMA enabled state BEFORE original XeFG CreateContext/Init.
		ApplyWmmaGateBeforeInit(modelForWmma);

		if (!s.attachLogged)
		{
			s.attachLogged = true;
			Log::Info("xefg_host \"state\":\"{}\",\"api\":\"d3d12\",\"version\":\"{}\",\"unlock\":\"{}\",\"model\":{}",
				s.routeState, s.versionString.empty() ? "unknown" : s.versionString, s.unlockState, modelForWmma);
		}
	}

	const xefg_swapchain_result_t res = api.D3D12CreateContext(pDevice, phSwapChain);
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
		entry.hostActive = hostActive;
		s.contexts[*phSwapChain] = entry;
	}
	return res;
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainGetProperties(
	xefg_swapchain_handle_t hSwapChain, xefg_swapchain_properties_t* pProperties)
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (!EnsureRealApi(api) || !api.GetProperties)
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
	if (!EnsureRealApi(api) || !api.D3D12GetProperties)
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
	int32_t modelForWmma = MfgKernels::Dp4aModel;
	{
		auto& s = State();
		std::lock_guard lock(s.mutex);
		if (!EnsureRealApiLocked(s) || !s.api.D3D12InitFromSwapChainDesc)
			return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
		api = s.api;
		if (const auto it = s.contexts.find(hSwapChain); it != s.contexts.end())
			modelForWmma = it->second.activeModel;
		else
			modelForWmma = s.lastModel;
	}

	// Ensure WMMA RS override gate matches active model strictly BEFORE original Init.
	ApplyWmmaGateBeforeInit(modelForWmma);

	const xefg_swapchain_result_t res = api.D3D12InitFromSwapChainDesc(
		hSwapChain, hWnd, pDesc, pFullscreenDesc, pApplicationSwapChainCommandQueue, pDxgiFactory, pInitParams);
	if (res == XEFG_SWAPCHAIN_RESULT_SUCCESS)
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
				vendorId = it->second.vendorId;
				fgFactor = std::max(2u, it->second.currentInterpolated + 1u);
				// Only the attached host route paces: host Off, foreign FG mods, Intel native and unknown
				// builds leave libxess_fg's thunks untouched.
				pace = it->second.hostActive && s.routeState == "attached";
			}
		}
		if (pace)
			Pacing::HostPresentWait::Attach(fgMod, pApplicationSwapChainCommandQueue, vendorId, fgFactor, false);
	}
	return res;
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainD3D12InitFromSwapChain(
	xefg_swapchain_handle_t hSwapChain,
	ID3D12CommandQueue* pApplicationSwapChainCommandQueue,
	const xefg_swapchain_d3d12_init_params_t* pInitParams)
{
	CallbackScope cb;
	RealXeFgApi api{};
	int32_t modelForWmma = MfgKernels::Dp4aModel;
	{
		auto& s = State();
		std::lock_guard lock(s.mutex);
		if (!EnsureRealApiLocked(s) || !s.api.D3D12InitFromSwapChain)
			return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
		api = s.api;
		if (const auto it = s.contexts.find(hSwapChain); it != s.contexts.end())
			modelForWmma = it->second.activeModel;
		else
			modelForWmma = s.lastModel;
	}

	ApplyWmmaGateBeforeInit(modelForWmma);

	const xefg_swapchain_result_t res = api.D3D12InitFromSwapChain(
		hSwapChain, pApplicationSwapChainCommandQueue, pInitParams);
	if (res == XEFG_SWAPCHAIN_RESULT_SUCCESS)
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
				vendorId = it->second.vendorId;
				fgFactor = std::max(2u, it->second.currentInterpolated + 1u);
				// Only the attached host route paces: host Off, foreign FG mods, Intel native and unknown
				// builds leave libxess_fg's thunks untouched.
				pace = it->second.hostActive && s.routeState == "attached";
			}
		}
		if (pace)
			Pacing::HostPresentWait::Attach(fgMod, pApplicationSwapChainCommandQueue, vendorId, fgFactor, false);
	}
	return res;
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainSetNumInterpolatedFrames(
	xefg_swapchain_handle_t hSwapChain, uint32_t numInterpolatedFrames)
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (!EnsureRealApi(api) || !api.SetNumInterpolatedFrames)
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
		Pacing::HostPresentWait::SetFgFactor(numInterpolatedFrames + 1u);
	}
	return res;
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainSetEnabled(
	xefg_swapchain_handle_t hSwapChain, uint32_t enable)
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (!EnsureRealApi(api) || !api.SetEnabled)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;

	const xefg_swapchain_result_t res = api.SetEnabled(hSwapChain, enable);
	if (res == XEFG_SWAPCHAIN_RESULT_SUCCESS)
	{
		{
			auto& s = State();
			std::lock_guard lock(s.mutex);
			if (const auto it = s.contexts.find(hSwapChain); it != s.contexts.end())
				it->second.enabled = (enable != 0u);
		}
		Pacing::HostPresentWait::SetFgEnabled(enable != 0u);
	}
	return res;
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainSetLatencyReduction(
	xefg_swapchain_handle_t hSwapChain, void* hXeLLContext)
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (!EnsureRealApi(api) || !api.SetLatencyReduction)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;

	const xefg_swapchain_result_t res = api.SetLatencyReduction(hSwapChain, hXeLLContext);
	if (res == XEFG_SWAPCHAIN_RESULT_SUCCESS)
	{
		auto& s = State();
		std::lock_guard lock(s.mutex);
		if (const auto it = s.contexts.find(hSwapChain); it != s.contexts.end())
			it->second.latencyReduction = hXeLLContext;
	}
	return res;
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainDestroy(xefg_swapchain_handle_t hSwapChain)
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (!EnsureRealApi(api) || !api.Destroy)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;

	const xefg_swapchain_result_t res = api.Destroy(hSwapChain);
	bool noMoreContexts = false;
	{
		auto& s = State();
		std::lock_guard lock(s.mutex);
		s.contexts.erase(hSwapChain);
		noMoreContexts = s.contexts.empty();
	}
	if (noMoreContexts)
		Pacing::HostPresentWait::Detach(res == XEFG_SWAPCHAIN_RESULT_SUCCESS);
	return res;
}

// ---- Pass-through exports ----

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainTagFrameConstants(
	xefg_swapchain_handle_t hSwapChain, uint32_t frameId, const xefg_swapchain_frame_constant_data_t* pConstants)
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (!EnsureRealApi(api) || !api.TagFrameConstants)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	return api.TagFrameConstants(hSwapChain, frameId, pConstants);
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainSetPresentId(
	xefg_swapchain_handle_t hSwapChain, uint32_t frameId)
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (!EnsureRealApi(api) || !api.SetPresentId)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	return api.SetPresentId(hSwapChain, frameId);
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainGetLastPresentStatus(
	xefg_swapchain_handle_t hSwapChain, xefg_swapchain_present_status_t* pPresentStatus)
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (!EnsureRealApi(api) || !api.GetLastPresentStatus)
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
	if (!EnsureRealApi(api) || !api.SetLoggingCallback)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	return api.SetLoggingCallback(hSwapChain, loggingLevel, loggingCallback, userData);
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainSetSceneChangeThreshold(
	xefg_swapchain_handle_t hSwapChain, float threshold)
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (!EnsureRealApi(api) || !api.SetSceneChangeThreshold)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	return api.SetSceneChangeThreshold(hSwapChain, threshold);
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainGetPipelineBuildStatus(xefg_swapchain_handle_t hSwapChain)
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (!EnsureRealApi(api) || !api.GetPipelineBuildStatus)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	return api.GetPipelineBuildStatus(hSwapChain);
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainSetUiCompositionState(
	xefg_swapchain_handle_t hSwapChain, xefg_swapchain_ui_composition_state_t uiCompositionState)
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (!EnsureRealApi(api) || !api.SetUiCompositionState)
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
	if (!EnsureRealApi(api) || !api.EnableDebugFeature)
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
	if (!EnsureRealApi(api) || !api.D3D12BuildPipelines)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	return api.D3D12BuildPipelines(hSwapChain, pPipelineLibrary, blocking, initFlags);
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainD3D12GetSwapChainPtr(
	xefg_swapchain_handle_t hSwapChain, REFIID riid, void** ppSwapChain)
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (!EnsureRealApi(api) || !api.D3D12GetSwapChainPtr)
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
	RealXeFgApi api{};
	if (!EnsureRealApi(api) || !api.D3D12TagFrameResource)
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
	if (!EnsureRealApi(api) || !api.D3D12SetDescriptorHeap)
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
	if (!EnsureRealApi(api) || !api.D3D12UpdateExternalHeapOnResize)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	return api.D3D12UpdateExternalHeapOnResize(
		hSwapChain, pTempBufferHeap, bufferHeapOffset, pTempTextureHeap, textureHeapOffset);
}

XEFG_HOST_EXPORT xefg_swapchain_result_t xefgSwapChainD3D12GetInitializationParameters(
	xefg_swapchain_handle_t hSwapChain, xefg_swapchain_d3d12_init_params_t* pInitParams)
{
	CallbackScope cb;
	RealXeFgApi api{};
	if (!EnsureRealApi(api) || !api.D3D12GetInitializationParameters)
		return XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED;
	return api.D3D12GetInitializationParameters(hSwapChain, pInitParams);
}
