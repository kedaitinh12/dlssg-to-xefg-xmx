#include "Plugin.h"
// The nvngx_dlssg exports for DX12. XeFG has no Vulkan API, the Vulkan exports are in ExportsVulkan.cpp and hand
// the calls to MFG-Unlocker's provider
#include "D3D12QueueFence.h"
#include "FrameGenerator.h"
#include "HangWatchdog.h"
#include "AsyncFrameTimer.h"
#include "DisableSentinel.h"
#include "Log.h"
#include "MfgPort/Cuda/cuda_route.h"
#include "Util.h"

#include <dxgi.h>

#include <atomic>

#define NGX_EXPORT extern "C" __declspec(dllexport)

// The handle given out is ours, the caller hands it back untouched
struct FeatureHandle : NGXHandle
{
	std::shared_ptr<FrameGenerator> generator;
};

static NGXResult Init(ID3D12Device* device)
{
	if (DisableSentinel::IsDisabled())
	{
		static std::atomic<bool> sLogged{ false };
		if (!sLogged.exchange(true, std::memory_order_relaxed))
			Log::Info("dlssg_to_xefg.disabled detected beside DLL; D3D12 NGX init skipped");
		return NGX_FAIL_FEATURE_NOT_SUPPORTED;
	}
	static const bool logged = []
		{
			Log::Info("dlssg-to-xefg, XeFG replacing DLSS Frame Generation. Free software under GPLv3, if you paid for "
				"it you've been scammed");
			return true;
		}();

	if (!XeFG::Load())
		return NGX_FAIL_FEATURE_NOT_SUPPORTED;

	// Probe XMX (native) and CUDA support now, so the menu can disable paths that would fail before the first FG
	// context. The device is the earliest reliable one, and a null one leaves the probe to CreateContext.
	FrameGenerator::ProbeSupport(device);

	return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_Init(unsigned long long, const wchar_t*, ID3D12Device* device, const void*,
	uint32_t)
{
	return Init(device);
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_Init_Ext(unsigned long long, const wchar_t*, ID3D12Device* device, uint32_t,
	const void*)
{
	return Init(device);
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_Shutdown()
{
	// Skip blocking GPU fence waits and D3D12/XeFG COM teardown while the OS loader is shutting down the process
	// (avoids loader-lock deadlocks and late driver-detach aborts such as amdxc64.dll 0xC0000409 / 0x40000015).
	if (Log::IsProcessShuttingDown())
		return NGX_SUCCESS;
	AsyncFrameTimer::Shutdown();
	HangWatchdog::Shutdown();
	D3D12QueueFence::WaitAllPending(1000);
	DeferredDestroy::Collect(true);
	xefg_cuda::FlushBlobCache();
	return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_Shutdown1(ID3D12Device*) { return NVSDK_NGX_D3D12_Shutdown(); }

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_GetScratchBufferSize(uint32_t, const NGXParameter*, size_t* size)
{
	if (!size)
		return NGX_FAIL_INVALID_PARAMETER;

	*size = 0;
	return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_GetFeatureRequirements(IDXGIAdapter*, const void*,
	NGXFeatureRequirement* requirement)
{
	if (!requirement)
		return NGX_FAIL_INVALID_PARAMETER;

	requirement->FeatureSupported = 0;
	requirement->MinHWArchitecture = 0;
	strcpy_s(requirement->MinOSVersion, "10.0.0");

	return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_CreateFeature(ID3D12GraphicsCommandList* cmdList, uint32_t feature,
	NGXParameter* params, NGXHandle** handle)
{
	if (!cmdList || !params || !handle)
		return NGX_FAIL_INVALID_PARAMETER;

	if (feature != NGX_FEATURE_FRAME_GENERATION)
		return NGX_FAIL_FEATURE_NOT_SUPPORTED;

	ComPtr<ID3D12Device> device;
	if (FAILED(cmdList->GetDevice(IID_PPV_ARGS(&device))))
		return NGX_FAIL_PLATFORM_ERROR;

	if (Init(device.Get()) != NGX_SUCCESS)
		return NGX_FAIL_FEATURE_NOT_SUPPORTED;

	Plugin::activeApi.store(Plugin::ActiveApi::D3D12, std::memory_order_release);
	Log::WarnForeignFgMods(false, false);

	// The XeFG context is created on the first evaluation, once the resources are known. Api distinguishes D3D12 from
	// Vulkan handles while both share a single 1-based counter strictly below 1,000,000.
	*handle = new FeatureHandle{ { AllocateSharedNGXHandleId(), NGXHandleApi::D3D12 }, std::make_shared<FrameGenerator>(device.Get()) };

	return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_ReleaseFeature(NGXHandle* handle)
{
	if (!handle)
		return NGX_FAIL_INVALID_PARAMETER;

	// A Vulkan feature isn't ours to read as a D3D12 one
	if (IsVulkanHandle(handle))
		return NGX_FAIL_FEATURE_NOT_FOUND;

	auto feature = static_cast<FeatureHandle*>(handle);
	std::vector<std::shared_ptr<DeferredDestroy::FenceSignal>> signals;
	if (feature->generator)
		signals = feature->generator->ActiveGpuSignals();
	DeferredDestroy::Add(std::move(feature->generator), /*heavy=*/true, std::move(signals));
	delete feature;

	return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_EvaluateFeature(ID3D12GraphicsCommandList* cmdList, const NGXHandle* handle,
	NGXParameter* params, void*)
{
	if (!cmdList || !handle || !params)
		return NGX_FAIL_INVALID_PARAMETER;

	if (IsVulkanHandle(handle))
		return NGX_FAIL_FEATURE_NOT_FOUND;

	DeferredDestroy::Collect();

	return static_cast<const FeatureHandle*>(handle)->generator->Evaluate(cmdList, *params);
}

static NGXResult GetCurrentSettingsCallback(NGXHandle* handle, NGXParameter* params)
{
	if (!handle || !params)
		return NGX_FAIL_INVALID_PARAMETER;

	params->Set("DLSSG.MustCallEval", 1);
	params->Set("DLSSG.BurstCaptureRunning", 0);

	return NGX_SUCCESS;
}

static NGXResult EstimateVRAMCallback(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
	uint32_t, size_t* estimatedSize)
{
	// A guess, same as dlssg-to-fsr3
	if (estimatedSize)
		*estimatedSize = 300 * 1024 * 1024;

	return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_PopulateParameters_Impl(NGXParameter* params)
{
	if (!params)
		return NGX_FAIL_INVALID_PARAMETER;

	params->Set("DLSSG.GetCurrentSettingsCallback", reinterpret_cast<void*>(&GetCurrentSettingsCallback));
	params->Set("DLSSG.EstimateVRAMCallback", reinterpret_cast<void*>(&EstimateVRAMCallback));
	params->Set("DLSSG.MultiFrameCountMax", (int)FrameGenerator::MaxFrames);
	params->Set("DLSSG.SupportsInterpolationTime", XeFG::SupportsInterpolationTime() ? 1 : 0);

	return NGX_SUCCESS;
}
