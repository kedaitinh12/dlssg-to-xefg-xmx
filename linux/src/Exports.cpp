// The exports of a DLSSG library for Linux, as NativeScaler calls them (its plugin_sdk/DLSSG.md). XeFG runs on D3D12OnVk, a D3D12 device
// over the game's Vulkan device
#include "D3D12OnVk.h"
#include "FrameGenerator.h"
#include "Log.h"
#include "NetworkPort.h"
#include "NGX.h"
#include "Plugin.h"
#include "Settings.h"
#include "SpeedTest.h"
#include "Util.h"

#include <dlfcn.h>

#include <atomic>
#include <cstring>
#include <shared_mutex>
#include <string_view>
#include <vector>

#define NGX_EXPORT extern "C" __attribute__((visibility("default")))

// The handle given out is ours, the caller hands it back untouched
struct FeatureHandle : NGXHandle
{
	std::shared_ptr<FrameGenerator> generator;
};

// Calls into the library never run at the same time
static D3D12OnVk::DeviceInfo vulkanInfo;
static ComPtr<ID3D12Device> vulkanDevice;

static void ReleaseVulkanDevice()
{
	// What stands on it may just be going
	std::scoped_lock wait(DeferredDestroy::destroying);
	if (vulkanDevice)
	{
		NetworkPort::Release(vulkanDevice.Get());
		XeFG::Release(vulkanDevice.Get());
		D3D12OnVk::ReleaseHeld(vulkanDevice.Get());
	}

	vulkanDevice.Reset();
}

static NGXResult Shutdown()
{
	SpeedTest::Shutdown();
	NetworkPort::Shutdown();
	DeferredDestroy::Collect(true);
	NetworkPort::DropReleased();
	ReleaseVulkanDevice();
	vulkanInfo = {};
	return NGX_SUCCESS;
}

// Takes some seconds the first time, NativeScaler calls it on a thread the game doesn't wait for
static NGXResult Init(VkInstance instance, VkPhysicalDevice physicalDevice, VkDevice device,
	PFN_vkGetInstanceProcAddr getInstanceProcAddr, PFN_vkGetDeviceProcAddr getDeviceProcAddr)
{
	static const bool logged = []
		{
			Log::Info("XeMFG for Linux, XeFG replacing DLSS Frame Generation, after dlssg-to-xefg by FakeMichau. Free software under GPLv3, if you paid for "
				"it you've been scammed");
			if (const auto variables = Settings::Variables(); !variables.empty())
				Log::Info("Set by environment variables (DLSSG_TO_XEFG_): {}", variables);
			if (Plugin::options.stock)
				Log::Info("Plain XeFG, everything of XeMFG's is off (DLSSG_TO_XEFG_STOCK=1)");
			return true;
		}();
	(void)logged;

	if (!instance || !physicalDevice || !device)
		return NGX_FAIL_INVALID_PARAMETER;
	if (!XeFG::Load())
		return NGX_FAIL_FEATURE_NOT_SUPPORTED;

	if (!getInstanceProcAddr)
		if (void* vulkan = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL))
			getInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(vulkan, "vkGetInstanceProcAddr"));
	if (!getInstanceProcAddr)
		return NGX_FAIL_PLATFORM_ERROR;

	if (vulkanDevice && vulkanInfo.device == device)
		return NGX_SUCCESS;
	if (vulkanDevice)
		Shutdown();

	vulkanInfo = { getInstanceProcAddr, getDeviceProcAddr, instance, physicalDevice, device };
	vulkanDevice.Attach(D3D12OnVk::CreateDevice(vulkanInfo));
	if (!vulkanDevice)
		return NGX_FAIL_PLATFORM_ERROR;

	XeFG::Prepare(vulkanDevice.Get(), Plugin::options.multiFrame);
	return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_Init_Ext2(unsigned long long, const wchar_t*, VkInstance instance,
	VkPhysicalDevice physicalDevice, VkDevice device, PFN_vkGetInstanceProcAddr getInstanceProcAddr,
	PFN_vkGetDeviceProcAddr getDeviceProcAddr, uint32_t, const NGXParameter*)
{
	return Init(instance, physicalDevice, device, getInstanceProcAddr, getDeviceProcAddr);
}

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_Init_Ext(unsigned long long, const wchar_t*, VkInstance instance,
	VkPhysicalDevice physicalDevice, VkDevice device, uint32_t, const NGXParameter*)
{
	return Init(instance, physicalDevice, device, nullptr, nullptr);
}

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_Init(unsigned long long, const wchar_t*, VkInstance instance,
	VkPhysicalDevice physicalDevice, VkDevice device, uint32_t)
{
	return Init(instance, physicalDevice, device, nullptr, nullptr);
}

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_Shutdown() { return Shutdown(); }

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_Shutdown1(VkDevice device)
{
	return !device || device == vulkanInfo.device ? Shutdown() : NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_GetScratchBufferSize(uint32_t, const NGXParameter*, size_t* size)
{
	if (!size)
		return NGX_FAIL_INVALID_PARAMETER;

	*size = 0;
	return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_GetFeatureRequirements(VkInstance, VkPhysicalDevice, const void*,
	NGXFeatureRequirement* requirement)
{
	if (!requirement)
		return NGX_FAIL_INVALID_PARAMETER;

	*requirement = {};
	return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_CreateFeature1(VkDevice, VkCommandBuffer cmdBuffer, uint32_t feature,
	const NGXParameter*, NGXHandle** handle)
{
	if (!cmdBuffer || !handle)
		return NGX_FAIL_INVALID_PARAMETER;
	if (feature != NGX_FEATURE_FRAME_GENERATION || !vulkanDevice)
		return NGX_FAIL_FEATURE_NOT_SUPPORTED;

	// XeFG's context is created on the first evaluation, once the resources are known
	static std::atomic_uint32_t nextId = 1;
	auto made = new FeatureHandle{ { nextId++, NGX_FEATURE_FRAME_GENERATION } };
	made->generator = std::make_shared<FrameGenerator>(vulkanDevice.Get());
	*handle = made;
	return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_CreateFeature(VkCommandBuffer cmdBuffer, uint32_t feature, const NGXParameter* params,
	NGXHandle** handle)
{
	return NVSDK_NGX_VULKAN_CreateFeature1(vulkanInfo.device, cmdBuffer, feature, params, handle);
}

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_ReleaseFeature(NGXHandle* handle)
{
	if (!handle)
		return NGX_FAIL_INVALID_PARAMETER;

	// It goes with the next evaluation or the shutdown
	auto feature = static_cast<FeatureHandle*>(handle);
	FrameGenerator::Retire(std::move(feature->generator));
	delete feature;
	return NGX_SUCCESS;
}

// FrameGenerator's view of the parameters: the caller's images become the device's resources, alive until the evaluation returns
class VulkanParameters : public NGXParameter
{
public:
	VulkanParameters(const NGXParameter& params, ID3D12Device* device)
		: params(params), device(device), inputs(FrameGenerator::InputLayout(params))
	{
	}

	// Nothing here writes them
	void Set(const char*, unsigned long long) override {}
	void Set(const char*, float) override {}
	void Set(const char*, double) override {}
	void Set(const char*, unsigned int) override {}
	void Set(const char*, int) override {}
	void Set(const char*, ID3D11Resource*) override {}
	void Set(const char*, ID3D12Resource*) override {}
	void Set(const char*, void*) override {}
	void Reset() override {}

	NGXResult Get(const char* name, unsigned long long* value) const override { return params.Get(name, value); }
	NGXResult Get(const char* name, float* value) const override { return params.Get(name, value); }
	NGXResult Get(const char* name, double* value) const override { return params.Get(name, value); }
	NGXResult Get(const char* name, unsigned int* value) const override { return params.Get(name, value); }
	NGXResult Get(const char* name, int* value) const override { return params.Get(name, value); }
	NGXResult Get(const char*, ID3D11Resource**) const override { return NGX_FAIL; }
	NGXResult Get(const char* name, void** value) const override { return params.Get(name, value); }

	NGXResult Get(const char* name, ID3D12Resource** value) const override
	{
		void* pointer = nullptr;
		if (params.Get(name, &pointer) != NGX_SUCCESS || !pointer)
			return NGX_FAIL;

		auto resource = static_cast<const NGXResourceVK*>(pointer);
		if (resource->Type != NGX_RESOURCE_VK_TYPE_IMAGE_VIEW)
			return NGX_FAIL;

		const auto& info = resource->Resource.ImageViewInfo;
		const std::string_view what = name;
		const VkImageLayout layout = what == "DLSSG.Backbuffer" ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
			: what.starts_with("DLSSG.Output") ? VK_IMAGE_LAYOUT_GENERAL : inputs;
		ComPtr<ID3D12Resource> wrapped;
		wrapped.Attach(D3D12OnVk::WrapImage(device, info.Image, info.Format, info.Width, info.Height, resource->ReadWrite, layout));
		if (!wrapped)
			return NGX_FAIL;

		*value = wrapped.Get();
		resources.push_back(std::move(wrapped));
		return NGX_SUCCESS;
	}

private:
	const NGXParameter& params;
	ID3D12Device* device;
	VkImageLayout inputs;
	mutable std::vector<ComPtr<ID3D12Resource>> resources;
};

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_EvaluateFeature(VkCommandBuffer cmdBuffer, const NGXHandle* handle,
	const NGXParameter* params, void*)
{
	if (!cmdBuffer || !handle || !params || !vulkanDevice)
		return NGX_FAIL_INVALID_PARAMETER;

	const std::shared_lock evaluating(DeferredDestroy::destroying);
	DeferredDestroy::Collect();

	ComPtr<ID3D12GraphicsCommandList> cmdList;
	cmdList.Attach(D3D12OnVk::WrapCommandBuffer(vulkanDevice.Get(), cmdBuffer));

	const VulkanParameters vulkanParams(*params, vulkanDevice.Get());
	auto& generator = *static_cast<const FeatureHandle*>(handle)->generator;
	const NGXResult result = generator.Evaluate(cmdList.Get(), vulkanParams);

	// The output has the real frame again: better nothing of the set is shown
	void* skip = nullptr;
	if (result == NGX_SUCCESS && !generator.Generated() && params->Get("DLSSG.OutputDisableInterpolation", &skip) == NGX_SUCCESS && skip)
		if (const auto& resource = *static_cast<const NGXResourceVK*>(skip); resource.Type == NGX_RESOURCE_VK_TYPE_BUFFER)
			D3D12OnVk::FillBuffer(cmdList.Get(), resource.Resource.BufferInfo.Buffer, sizeof(uint32_t), 1);
	return result;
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

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_PopulateParameters_Impl(NGXParameter* params)
{
	if (!params)
		return NGX_FAIL_INVALID_PARAMETER;

	params->Set("DLSSG.GetCurrentSettingsCallback", reinterpret_cast<void*>(&GetCurrentSettingsCallback));
	params->Set("DLSSG.EstimateVRAMCallback", reinterpret_cast<void*>(&EstimateVRAMCallback));
	params->Set("DLSSG.MultiFrameCountMax", FrameGenerator::MaxFrames);
	// Asked before Init too, libxess_fg.dll is read once
	const bool loaded = XeFG::Load();
	params->Set("FrameInterpolation.SupportsInterpolationTime", loaded ? 1 : 0);
	params->Set("FrameGeneration.Available", loaded ? 1 : 0);

	return NGX_SUCCESS;
}

// What NVIDIA's own library says
NGX_EXPORT uint32_t NVSDK_NGX_GetSnippetVersion() { return 310u << 16 | 9 << 8 | 16; }
NGX_EXPORT uint32_t NVSDK_NGX_GetAPIVersion() { return 0x13; }
NGX_EXPORT unsigned long long NVSDK_NGX_GetApplicationId() { return 0xE658703; }
NGX_EXPORT uint32_t NVSDK_NGX_GetGPUArchitecture() { return 0x190; }
