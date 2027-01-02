#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// A Vulkan driver for the test. Machines without a graphics card have Vulkan's loader and nothing behind it, so the program brings a driver of its own
// and hands it to the loader (VK_LUNARG_direct_driver_loading). It does what the test's game and the standalone ask for on Direct3D 12's software renderer,
// textures of Direct3D 12 included, and nothing else. It keeps an eye on what a real driver relies on without telling: usages, layouts, extensions.
// Its shaders are the game's own of scene_games.h and the copy of the scene feed, by the order in which their pipelines are made. 64-bit. Vulkan's headers
// come before it.

namespace stand_in
{
struct Image
{
	ComPtr<ID3D12Resource> resource;
	D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;
	VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
	VkFormat format = VK_FORMAT_UNDEFINED;
	VkImageUsageFlags usage = 0u;
	UINT width = 0u, height = 0u;
	bool shared = false; // a texture of Direct3D 12 that was opened: it has no states
	uint64_t shown = 0u;
};
struct Memory
{
	ComPtr<ID3D12Resource> resource;
};
struct View
{
	Image* image;
};
struct Fence
{
	uint64_t value;
};
struct Pipeline
{
	ComPtr<ID3D12PipelineState> pso;
};
struct RenderPass
{
	std::vector<VkAttachmentDescription> attachments;
	std::vector<uint32_t> colors;
	uint32_t depth = VK_ATTACHMENT_UNUSED;
};
struct Framebuffer
{
	std::vector<View*> views;
};
struct Swapchain
{
	std::vector<Image*> images;
	uint32_t next = 0u;
};
struct Object // what the loader finds its own table by
{
	VK_LOADER_DATA loader{};
};
struct Commands : Object
{
	ComPtr<ID3D12CommandAllocator> allocator;
	ComPtr<ID3D12GraphicsCommandList> list;
	const RenderPass* pass = nullptr;
	const Framebuffer* frame = nullptr;
	bool inside = false;     // a pass
	Image* gone = nullptr;   // a depth image that isn't to be kept behind it
	View* from = nullptr;
	View* to = nullptr;
	uint32_t constants[16]{};
};

struct Driver
{
	ComPtr<ID3D12Device> device;
	ComPtr<ID3D12CommandQueue> queue;
	ComPtr<ID3D12Fence> fence;
	uint64_t value = 0u;
	ComPtr<ID3D12RootSignature> graphics, compute;
	ComPtr<ID3D12DescriptorHeap> views, targets, depths;
	UINT viewsUsed = 0u, targetsUsed = 0u, depthsUsed = 0u;
	LUID luid{};
	Object instance{}, physical{}, logical{}, line{};
	std::set<std::string> wrong; // what the callers did that a driver needn't stand
	std::set<std::string> enabled;
	bool formats = false; // the feature shaderStorageImageExtendedFormats
	int computes = 0, draws = 0, copies = 0, dispatches = 0;
	uint64_t shown = 0u, waitedFor = 0u; // the last picture by its number (VK_KHR_present_id), and the last one that was waited for (VK_KHR_present_wait)
};
inline Driver& It() noexcept
{
	static Driver& driver = *new Driver;
	return driver;
}
inline void Wrong(bool is, const char* what)
{
	if (is && It().wrong.insert(what).second)
		std::printf("the driver: %s\n", what);
}
template <class T, class H>
T* Of(H handle) noexcept { return reinterpret_cast<T*>(handle); }
template <class H, class T>
H To(T* object) noexcept { return reinterpret_cast<H>(object); }
template <class H, class T>
void Free(H handle) noexcept { delete Of<T>(handle); }

constexpr UINT kViews = 4096u, kTargets = 1024u;
constexpr char kCopyShader[] = R"(
cbuffer Sizes : register(b0) { uint4 size; }; Texture2D<float4> From : register(t0); RWTexture2D<float2> To : register(u0);
[numthreads(8, 8, 1)] void Cs(uint2 at : SV_DispatchThreadID) { if (all(at < size.xy)) To[at] = From[at].xy; }
)";

inline DXGI_FORMAT Dxgi(VkFormat f) noexcept
{
	switch (f)
	{
	case VK_FORMAT_R8G8B8A8_UNORM: return DXGI_FORMAT_R8G8B8A8_UNORM;
	case VK_FORMAT_R16G16_SFLOAT: return DXGI_FORMAT_R16G16_FLOAT;
	case VK_FORMAT_R32G32_SFLOAT: return DXGI_FORMAT_R32G32_FLOAT;
	case VK_FORMAT_R32_SFLOAT: return DXGI_FORMAT_R32_FLOAT;
	case VK_FORMAT_D32_SFLOAT: return DXGI_FORMAT_R32_TYPELESS;
	default: return DXGI_FORMAT_UNKNOWN;
	}
}
inline DXGI_FORMAT Readable(VkFormat f) noexcept { return f == VK_FORMAT_D32_SFLOAT ? DXGI_FORMAT_R32_FLOAT : Dxgi(f); }

// Before anything hooks Direct3D 12: a driver doesn't come that way either
inline bool Start()
{
	Driver& d = It();
	ComPtr<IDXGIFactory4> factory;
	if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))) || FAILED(D3D12CreateDevice(Warp(factory.Get()).Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&d.device))))
		return false;
	d.luid = d.device->GetAdapterLuid();
	const D3D12_COMMAND_QUEUE_DESC q{};
	const D3D12_DESCRIPTOR_HEAP_DESC views{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kViews, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 }, targets{ D3D12_DESCRIPTOR_HEAP_TYPE_RTV, kTargets, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0 },
		depths{ D3D12_DESCRIPTOR_HEAP_TYPE_DSV, kTargets, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0 };
	D3D12_ROOT_PARAMETER p[2]{};
	p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
	p[0].Constants = { 0, 0, 16 };
	const D3D12_DESCRIPTOR_RANGE ranges[2] = { { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, 0 }, { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, 1 } };
	p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
	p[1].DescriptorTable = { 2, ranges };
	const D3D12_ROOT_SIGNATURE_DESC one{ 1, p, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE }, both{ 2, p, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE };
	const auto root = [&](const D3D12_ROOT_SIGNATURE_DESC& desc, ComPtr<ID3D12RootSignature>& to) {
		ComPtr<ID3DBlob> blob, error;
		return SUCCEEDED(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &error)) &&
			SUCCEEDED(d.device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&to)));
	};
	for (Object* const o : { &d.instance, &d.physical, &d.logical, &d.line })
		set_loader_magic_value(o);
	return SUCCEEDED(d.device->CreateCommandQueue(&q, IID_PPV_ARGS(&d.queue))) && SUCCEEDED(d.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&d.fence))) &&
		SUCCEEDED(d.device->CreateDescriptorHeap(&views, IID_PPV_ARGS(&d.views))) && SUCCEEDED(d.device->CreateDescriptorHeap(&targets, IID_PPV_ARGS(&d.targets))) &&
		SUCCEEDED(d.device->CreateDescriptorHeap(&depths, IID_PPV_ARGS(&d.depths))) && root(one, d.graphics) && root(both, d.compute);
}

inline bool Wait(uint64_t value, DWORD ms)
{
	Driver& d = It();
	if (d.fence->GetCompletedValue() >= value)
		return true;
	const HANDLE e = CreateEventW(nullptr, TRUE, FALSE, nullptr);
	d.fence->SetEventOnCompletion(value, e);
	const bool ok = WaitForSingleObject(e, ms) == WAIT_OBJECT_0;
	CloseHandle(e);
	return ok;
}

// ---- The instance and the graphics card ----------------------------------------------------------------------------------------------

inline VkResult Listed(const std::vector<const char*>& names, uint32_t* count, VkExtensionProperties* all)
{
	if (!all)
	{
		*count = static_cast<uint32_t>(names.size());
		return VK_SUCCESS;
	}
	const uint32_t n = (std::min)(*count, static_cast<uint32_t>(names.size()));
	for (uint32_t i = 0; i < n; ++i)
	{
		all[i] = {};
		strcpy_s(all[i].extensionName, names[i]);
		all[i].specVersion = 1u;
	}
	*count = n;
	return n < names.size() ? VK_INCOMPLETE : VK_SUCCESS;
}
inline VKAPI_ATTR VkResult VKAPI_CALL EnumerateInstanceExtensionProperties(const char*, uint32_t* count, VkExtensionProperties* all)
{
	return Listed({ VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_WIN32_SURFACE_EXTENSION_NAME, VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME, VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME }, count, all);
}
inline VKAPI_ATTR VkResult VKAPI_CALL EnumerateDeviceExtensionProperties(VkPhysicalDevice, const char*, uint32_t* count, VkExtensionProperties* all)
{
	return Listed({ VK_KHR_SWAPCHAIN_EXTENSION_NAME, VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME, VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME, VK_KHR_GET_MEMORY_REQUIREMENTS_2_EXTENSION_NAME,
		VK_KHR_DEDICATED_ALLOCATION_EXTENSION_NAME, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME, VK_KHR_PRESENT_ID_EXTENSION_NAME, VK_KHR_PRESENT_WAIT_EXTENSION_NAME }, count, all);
}
inline VKAPI_ATTR VkResult VKAPI_CALL EnumerateInstanceVersion(uint32_t* version)
{
	*version = VK_API_VERSION_1_3;
	return VK_SUCCESS;
}
inline VKAPI_ATTR VkResult VKAPI_CALL CreateInstance(const VkInstanceCreateInfo*, const VkAllocationCallbacks*, VkInstance* instance)
{
	*instance = To<VkInstance>(&It().instance);
	return VK_SUCCESS;
}
inline VKAPI_ATTR void VKAPI_CALL DestroyInstance(VkInstance, const VkAllocationCallbacks*) {}
inline VKAPI_ATTR VkResult VKAPI_CALL EnumeratePhysicalDevices(VkInstance, uint32_t* count, VkPhysicalDevice* all)
{
	if (all && *count)
		all[0] = To<VkPhysicalDevice>(&It().physical);
	*count = 1u;
	return VK_SUCCESS;
}
inline VKAPI_ATTR void VKAPI_CALL GetPhysicalDeviceProperties(VkPhysicalDevice, VkPhysicalDeviceProperties* p)
{
	*p = {};
	p->apiVersion = VK_API_VERSION_1_3;
	p->deviceType = VK_PHYSICAL_DEVICE_TYPE_CPU;
	strcpy_s(p->deviceName, "the test's stand-in");
	p->limits.maxImageDimension2D = 16384u;
	p->limits.maxPushConstantsSize = 128u;
}
template <class T>
T* Next(void* chain, VkStructureType type) noexcept
{
	for (auto* s = static_cast<VkBaseOutStructure*>(chain); s; s = s->pNext)
		if (s->sType == type)
			return reinterpret_cast<T*>(s);
	return nullptr;
}
inline VKAPI_ATTR void VKAPI_CALL GetPhysicalDeviceProperties2(VkPhysicalDevice physical, VkPhysicalDeviceProperties2* p)
{
	GetPhysicalDeviceProperties(physical, &p->properties);
	if (auto* const id = Next<VkPhysicalDeviceIDProperties>(p->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES))
	{
		std::memcpy(id->deviceLUID, &It().luid, VK_LUID_SIZE);
		id->deviceLUIDValid = VK_TRUE;
	}
}
inline VKAPI_ATTR void VKAPI_CALL GetPhysicalDeviceFeatures(VkPhysicalDevice, VkPhysicalDeviceFeatures* f)
{
	*f = {};
	f->shaderStorageImageExtendedFormats = VK_TRUE;
}
inline VKAPI_ATTR void VKAPI_CALL GetPhysicalDeviceFeatures2(VkPhysicalDevice physical, VkPhysicalDeviceFeatures2* f) { GetPhysicalDeviceFeatures(physical, &f->features); }
inline VKAPI_ATTR void VKAPI_CALL GetPhysicalDeviceFormatProperties(VkPhysicalDevice, VkFormat, VkFormatProperties* p) { *p = { ~0u, ~0u, ~0u }; }
inline VKAPI_ATTR VkResult VKAPI_CALL GetPhysicalDeviceImageFormatProperties(VkPhysicalDevice, VkFormat f, VkImageType, VkImageTiling, VkImageUsageFlags, VkImageCreateFlags, VkImageFormatProperties* p)
{
	*p = { { 16384u, 16384u, 1u }, 1u, 1u, VK_SAMPLE_COUNT_1_BIT, 1ull << 31 };
	return Dxgi(f) == DXGI_FORMAT_UNKNOWN ? VK_ERROR_FORMAT_NOT_SUPPORTED : VK_SUCCESS;
}
inline VKAPI_ATTR VkResult VKAPI_CALL GetPhysicalDeviceImageFormatProperties2(VkPhysicalDevice physical, const VkPhysicalDeviceImageFormatInfo2* i, VkImageFormatProperties2* p)
{
	if (auto* const shared = Next<VkExternalImageFormatProperties>(p->pNext, VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES))
		shared->externalMemoryProperties = { VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT | VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT, 0u, VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT };
	return GetPhysicalDeviceImageFormatProperties(physical, i->format, i->type, i->tiling, i->usage, i->flags, &p->imageFormatProperties);
}
inline VKAPI_ATTR void VKAPI_CALL GetPhysicalDeviceSparseImageFormatProperties(VkPhysicalDevice, VkFormat, VkImageType, VkSampleCountFlagBits, VkImageUsageFlags, VkImageTiling, uint32_t* count, VkSparseImageFormatProperties*) { *count = 0u; }
inline VKAPI_ATTR void VKAPI_CALL GetPhysicalDeviceQueueFamilyProperties(VkPhysicalDevice, uint32_t* count, VkQueueFamilyProperties* all)
{
	if (all && *count)
		all[0] = { VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT, 1u, 0u, { 1u, 1u, 1u } };
	*count = 1u;
}
inline VKAPI_ATTR void VKAPI_CALL GetPhysicalDeviceMemoryProperties(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties* p)
{
	*p = {};
	p->memoryTypeCount = p->memoryHeapCount = 1u;
	p->memoryTypes[0] = { VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0u };
	p->memoryHeaps[0] = { 1ull << 32, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT };
}
inline VKAPI_ATTR VkResult VKAPI_CALL GetPhysicalDeviceSurfaceSupportKHR(VkPhysicalDevice, uint32_t, VkSurfaceKHR, VkBool32* yes)
{
	*yes = VK_TRUE;
	return VK_SUCCESS;
}
inline VKAPI_ATTR VkResult VKAPI_CALL GetPhysicalDeviceSurfaceCapabilitiesKHR(VkPhysicalDevice, VkSurfaceKHR, VkSurfaceCapabilitiesKHR* c)
{
	*c = {};
	c->minImageCount = 2u;
	c->maxImageCount = 8u;
	c->currentExtent = { UINT32_MAX, UINT32_MAX };
	c->minImageExtent = { 1u, 1u };
	c->maxImageExtent = { 16384u, 16384u };
	c->maxImageArrayLayers = 1u;
	c->supportedTransforms = c->currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
	c->supportedCompositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
	c->supportedUsageFlags = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
	return VK_SUCCESS;
}
inline VKAPI_ATTR VkResult VKAPI_CALL GetPhysicalDeviceSurfaceFormatsKHR(VkPhysicalDevice, VkSurfaceKHR, uint32_t* count, VkSurfaceFormatKHR* all)
{
	if (all && *count)
		all[0] = { VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR };
	*count = 1u;
	return VK_SUCCESS;
}
inline VKAPI_ATTR VkResult VKAPI_CALL GetPhysicalDeviceSurfacePresentModesKHR(VkPhysicalDevice, VkSurfaceKHR, uint32_t* count, VkPresentModeKHR* all)
{
	if (all && *count)
		all[0] = VK_PRESENT_MODE_FIFO_KHR;
	*count = 1u;
	return VK_SUCCESS;
}

// ---- The device and its objects --------------------------------------------------------------------------------------------------------

inline VKAPI_ATTR VkResult VKAPI_CALL CreateDevice(VkPhysicalDevice, const VkDeviceCreateInfo* info, const VkAllocationCallbacks*, VkDevice* device)
{
	Driver& d = It();
	d.enabled.clear();
	for (uint32_t i = 0; i < info->enabledExtensionCount; ++i)
		Wrong(!d.enabled.insert(info->ppEnabledExtensionNames[i]).second, "the device was asked for an extension twice");
	const auto* const two = Next<VkPhysicalDeviceFeatures2>(const_cast<void*>(info->pNext), VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
	Wrong(two && info->pEnabledFeatures, "the device was told of its features twice");
	d.formats = (two ? two->features : info->pEnabledFeatures ? *info->pEnabledFeatures : VkPhysicalDeviceFeatures{}).shaderStorageImageExtendedFormats != VK_FALSE;
	*device = To<VkDevice>(&d.logical);
	return VK_SUCCESS;
}
inline VKAPI_ATTR void VKAPI_CALL DestroyDevice(VkDevice, const VkAllocationCallbacks*) {}
inline VKAPI_ATTR void VKAPI_CALL GetDeviceQueue(VkDevice, uint32_t, uint32_t, VkQueue* queue) { *queue = To<VkQueue>(&It().line); }
inline VKAPI_ATTR VkResult VKAPI_CALL DeviceWaitIdle(VkDevice) { return Wait(It().value, 5000u) ? VK_SUCCESS : VK_ERROR_DEVICE_LOST; }
inline VKAPI_ATTR VkResult VKAPI_CALL QueueWaitIdle(VkQueue) { return DeviceWaitIdle(VK_NULL_HANDLE); }

inline Image* Make(VkFormat format, UINT w, UINT h, VkImageUsageFlags usage, bool shared)
{
	auto* const image = new Image;
	image->format = format;
	image->usage = usage;
	image->width = w;
	image->height = h;
	image->shared = shared;
	if (shared)
		return image;
	const D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_DEFAULT };
	D3D12_RESOURCE_DESC r{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, w, h, 1, 1, Dxgi(format), { 1, 0 }, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE };
	if (usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)
		r.Flags |= D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
	if (usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)
		r.Flags |= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
	if (usage & VK_IMAGE_USAGE_STORAGE_BIT)
		r.Flags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
	if (FAILED(It().device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &r, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&image->resource))))
	{
		delete image;
		return nullptr;
	}
	return image;
}
inline VKAPI_ATTR VkResult VKAPI_CALL CreateImage(VkDevice, const VkImageCreateInfo* i, const VkAllocationCallbacks*, VkImage* image)
{
	const auto* const external = Next<VkExternalMemoryImageCreateInfo>(const_cast<void*>(i->pNext), VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO);
	Wrong((i->usage & VK_IMAGE_USAGE_STORAGE_BIT) && i->format == VK_FORMAT_R16G16_SFLOAT && !It().formats, "an image of two halves that shaders write, without the feature for it");
	Image* const made = Dxgi(i->format) == DXGI_FORMAT_UNKNOWN ? nullptr : Make(i->format, i->extent.width, i->extent.height, i->usage, external && external->handleTypes != 0u);
	*image = To<VkImage>(made);
	return made ? VK_SUCCESS : VK_ERROR_FORMAT_NOT_SUPPORTED;
}
inline VKAPI_ATTR void VKAPI_CALL DestroyImage(VkDevice, VkImage image, const VkAllocationCallbacks*) { Free<VkImage, Image>(image); }
inline VKAPI_ATTR void VKAPI_CALL GetImageMemoryRequirements(VkDevice, VkImage image, VkMemoryRequirements* r)
{
	const Image& i = *Of<Image>(image);
	*r = { (static_cast<VkDeviceSize>(i.width) * i.height * 8u + 0xFFFFu) & ~VkDeviceSize{ 0xFFFFu }, 0x10000u, 1u };
}
inline VKAPI_ATTR VkResult VKAPI_CALL GetMemoryWin32HandlePropertiesKHR(VkDevice, VkExternalMemoryHandleTypeFlagBits, HANDLE, VkMemoryWin32HandlePropertiesKHR* p)
{
	p->memoryTypeBits = 1u;
	return VK_SUCCESS;
}
inline VKAPI_ATTR VkResult VKAPI_CALL AllocateMemory(VkDevice, const VkMemoryAllocateInfo* a, const VkAllocationCallbacks*, VkDeviceMemory* memory)
{
	auto* const made = new Memory;
	if (const auto* const from = Next<VkImportMemoryWin32HandleInfoKHR>(const_cast<void*>(a->pNext), VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR))
		if (FAILED(It().device->OpenSharedHandle(from->handle, IID_PPV_ARGS(&made->resource))))
		{
			delete made;
			return VK_ERROR_INVALID_EXTERNAL_HANDLE;
		}
	*memory = To<VkDeviceMemory>(made);
	return VK_SUCCESS;
}
inline VKAPI_ATTR void VKAPI_CALL FreeMemory(VkDevice, VkDeviceMemory memory, const VkAllocationCallbacks*) { Free<VkDeviceMemory, Memory>(memory); }
inline VKAPI_ATTR VkResult VKAPI_CALL BindImageMemory(VkDevice, VkImage image, VkDeviceMemory memory, VkDeviceSize)
{
	Image& i = *Of<Image>(image);
	if (!i.shared)
		return VK_SUCCESS;
	i.resource = Of<Memory>(memory)->resource;
	const D3D12_RESOURCE_DESC d = i.resource ? i.resource->GetDesc() : D3D12_RESOURCE_DESC{};
	Wrong(d.Width < i.width || d.Height < i.height || d.Format != Dxgi(i.format), "an image over a Direct3D 12 texture that is another one");
	return VK_SUCCESS;
}
inline VKAPI_ATTR VkResult VKAPI_CALL CreateImageView(VkDevice, const VkImageViewCreateInfo* i, const VkAllocationCallbacks*, VkImageView* view)
{
	*view = To<VkImageView>(new View{ Of<Image>(i->image) });
	return VK_SUCCESS;
}
inline VKAPI_ATTR void VKAPI_CALL DestroyImageView(VkDevice, VkImageView view, const VkAllocationCallbacks*) { Free<VkImageView, View>(view); }

// Nothing is behind these
template <class Info, class H>
VKAPI_ATTR VkResult VKAPI_CALL CreateNothing(VkDevice, const Info*, const VkAllocationCallbacks*, H* handle)
{
	*handle = To<H>(new char);
	return VK_SUCCESS;
}
template <class H>
VKAPI_ATTR void VKAPI_CALL DestroyNothing(VkDevice, H handle, const VkAllocationCallbacks*) { delete Of<char>(handle); }

inline VKAPI_ATTR VkResult VKAPI_CALL CreateFence(VkDevice, const VkFenceCreateInfo* i, const VkAllocationCallbacks*, VkFence* fence)
{
	*fence = To<VkFence>(new Fence{ (i->flags & VK_FENCE_CREATE_SIGNALED_BIT) ? 0u : UINT64_MAX });
	return VK_SUCCESS;
}
inline VKAPI_ATTR void VKAPI_CALL DestroyFence(VkDevice, VkFence fence, const VkAllocationCallbacks*) { Free<VkFence, Fence>(fence); }
inline VKAPI_ATTR VkResult VKAPI_CALL ResetFences(VkDevice, uint32_t count, const VkFence* fences)
{
	for (uint32_t i = 0; i < count; ++i)
		Of<Fence>(fences[i])->value = UINT64_MAX;
	return VK_SUCCESS;
}
inline VKAPI_ATTR VkResult VKAPI_CALL WaitForFences(VkDevice, uint32_t count, const VkFence* fences, VkBool32, uint64_t ns)
{
	for (uint32_t i = 0; i < count; ++i)
		if (Of<Fence>(fences[i])->value == UINT64_MAX || !Wait(Of<Fence>(fences[i])->value, static_cast<DWORD>((std::min)(ns / 1'000'000ull, 10'000ull))))
			return VK_TIMEOUT;
	return VK_SUCCESS;
}
inline VKAPI_ATTR VkResult VKAPI_CALL CreateRenderPass(VkDevice, const VkRenderPassCreateInfo* i, const VkAllocationCallbacks*, VkRenderPass* pass)
{
	auto* const made = new RenderPass;
	made->attachments.assign(i->pAttachments, i->pAttachments + i->attachmentCount);
	for (uint32_t c = 0; c < i->pSubpasses[0].colorAttachmentCount; ++c)
		made->colors.push_back(i->pSubpasses[0].pColorAttachments[c].attachment);
	if (i->pSubpasses[0].pDepthStencilAttachment)
		made->depth = i->pSubpasses[0].pDepthStencilAttachment->attachment;
	*pass = To<VkRenderPass>(made);
	return VK_SUCCESS;
}
inline VKAPI_ATTR void VKAPI_CALL DestroyRenderPass(VkDevice, VkRenderPass pass, const VkAllocationCallbacks*) { Free<VkRenderPass, RenderPass>(pass); }
inline VKAPI_ATTR VkResult VKAPI_CALL CreateFramebuffer(VkDevice, const VkFramebufferCreateInfo* i, const VkAllocationCallbacks*, VkFramebuffer* frame)
{
	auto* const made = new Framebuffer;
	for (uint32_t a = 0; a < i->attachmentCount; ++a)
		made->views.push_back(Of<View>(i->pAttachments[a]));
	*frame = To<VkFramebuffer>(made);
	return VK_SUCCESS;
}
inline VKAPI_ATTR void VKAPI_CALL DestroyFramebuffer(VkDevice, VkFramebuffer frame, const VkAllocationCallbacks*) { Free<VkFramebuffer, Framebuffer>(frame); }

// The first is the scene's, the others the panel's
inline VKAPI_ATTR VkResult VKAPI_CALL CreateGraphicsPipelines(VkDevice, VkPipelineCache, uint32_t count, const VkGraphicsPipelineCreateInfo* infos, const VkAllocationCallbacks*, VkPipeline* pipelines)
{
	Driver& v = It();
	const auto vs = SceneCode("Vs", "vs_5_0");
	for (uint32_t i = 0; i < count; ++i)
	{
		const bool scene = i == 0u;
		const auto ps = SceneCode(scene ? "Ps" : "PanelPs", "ps_5_0");
		D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
		d.pRootSignature = v.graphics.Get();
		d.VS = { vs->GetBufferPointer(), vs->GetBufferSize() };
		d.PS = { ps->GetBufferPointer(), ps->GetBufferSize() };
		d.BlendState.RenderTarget[0].RenderTargetWriteMask = d.BlendState.RenderTarget[1].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
		if (auto& b = d.BlendState.RenderTarget[0]; infos[i].pColorBlendState->pAttachments[0].blendEnable) // one and zero, whatever it says
			b.BlendEnable = TRUE, b.SrcBlend = b.SrcBlendAlpha = D3D12_BLEND_ONE, b.DestBlend = b.DestBlendAlpha = D3D12_BLEND_ZERO, b.BlendOp = b.BlendOpAlpha = D3D12_BLEND_OP_ADD;
		d.SampleMask = UINT_MAX;
		d.RasterizerState = { D3D12_FILL_MODE_SOLID, D3D12_CULL_MODE_NONE };
		d.RasterizerState.DepthClipEnable = TRUE;
		d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
		d.NumRenderTargets = scene ? 2u : 1u;
		d.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
		if (scene)
		{
			d.DepthStencilState.DepthEnable = TRUE;
			d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
			d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
			d.RTVFormats[1] = DXGI_FORMAT_R16G16_FLOAT;
			d.DSVFormat = DXGI_FORMAT_D32_FLOAT;
		}
		d.SampleDesc.Count = 1;
		auto* const made = new Pipeline;
		if (FAILED(v.device->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&made->pso))))
			return VK_ERROR_INITIALIZATION_FAILED;
		pipelines[i] = To<VkPipeline>(made);
	}
	return VK_SUCCESS;
}
inline VKAPI_ATTR VkResult VKAPI_CALL CreateShaderModule(VkDevice, const VkShaderModuleCreateInfo* i, const VkAllocationCallbacks*, VkShaderModule* module)
{
	Wrong(i->codeSize < 200u || i->pCode[0] != 0x07230203u, "a shader that isn't SPIR-V");
	*module = To<VkShaderModule>(new char);
	return VK_SUCCESS;
}
inline VKAPI_ATTR VkResult VKAPI_CALL CreateComputePipelines(VkDevice, VkPipelineCache, uint32_t count, const VkComputePipelineCreateInfo*, const VkAllocationCallbacks*, VkPipeline* pipelines)
{
	Driver& v = It();
	const auto cs = ShaderCode(kCopyShader, sizeof(kCopyShader) - 1u, "Cs", "cs_5_0");
	for (uint32_t i = 0; i < count; ++i)
	{
		D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
		d.pRootSignature = v.compute.Get();
		d.CS = { cs->GetBufferPointer(), cs->GetBufferSize() };
		auto* const made = new Pipeline;
		if (FAILED(v.device->CreateComputePipelineState(&d, IID_PPV_ARGS(&made->pso))))
			return VK_ERROR_INITIALIZATION_FAILED;
		pipelines[i] = To<VkPipeline>(made);
		++v.computes;
	}
	return VK_SUCCESS;
}
inline VKAPI_ATTR void VKAPI_CALL DestroyPipeline(VkDevice, VkPipeline pipeline, const VkAllocationCallbacks*) { Free<VkPipeline, Pipeline>(pipeline); }

// ---- What is recorded ------------------------------------------------------------------------------------------------------------------

inline VKAPI_ATTR VkResult VKAPI_CALL AllocateCommandBuffers(VkDevice, const VkCommandBufferAllocateInfo* a, VkCommandBuffer* all)
{
	for (uint32_t i = 0; i < a->commandBufferCount; ++i)
	{
		auto* const made = new Commands;
		set_loader_magic_value(made);
		if (FAILED(It().device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&made->allocator))) ||
			FAILED(It().device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, made->allocator.Get(), nullptr, IID_PPV_ARGS(&made->list))))
			return VK_ERROR_OUT_OF_DEVICE_MEMORY;
		made->list->Close();
		all[i] = To<VkCommandBuffer>(made);
	}
	return VK_SUCCESS;
}
inline VKAPI_ATTR VkResult VKAPI_CALL BeginCommandBuffer(VkCommandBuffer commands, const VkCommandBufferBeginInfo*)
{
	Commands& c = *Of<Commands>(commands);
	return SUCCEEDED(c.allocator->Reset()) && SUCCEEDED(c.list->Reset(c.allocator.Get(), nullptr)) ? VK_SUCCESS : VK_ERROR_DEVICE_LOST;
}
inline VKAPI_ATTR VkResult VKAPI_CALL EndCommandBuffer(VkCommandBuffer commands) { return SUCCEEDED(Of<Commands>(commands)->list->Close()) ? VK_SUCCESS : VK_ERROR_DEVICE_LOST; }

// The lists are run in the order in which they are recorded, all on one queue, so an image is always in the state that the last call left it in
inline void Need(Commands& c, Image& i, D3D12_RESOURCE_STATES state)
{
	if (i.shared || i.state == state)
		return;
	D3D12_RESOURCE_BARRIER b{};
	b.Transition = { i.resource.Get(), 0, i.state, state };
	c.list->ResourceBarrier(1, &b);
	i.state = state;
}
template <class Barrier>
void Moved(VkCommandBuffer commands, uint32_t count, const Barrier* all)
{
	Wrong(Of<Commands>(commands)->inside, "a barrier inside a pass");
	for (uint32_t n = 0; n < count; ++n)
	{
		Image& i = *Of<Image>(all[n].image);
		Wrong(all[n].oldLayout != VK_IMAGE_LAYOUT_UNDEFINED && all[n].oldLayout != i.layout, "a barrier from a layout that the image isn't in");
		Wrong(((all[n].subresourceRange.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0u) != (i.format == VK_FORMAT_D32_SFLOAT), "a barrier on another aspect than the image has");
		i.layout = all[n].newLayout;
	}
}
inline VKAPI_ATTR void VKAPI_CALL CmdPipelineBarrier(VkCommandBuffer commands, VkPipelineStageFlags, VkPipelineStageFlags, VkDependencyFlags, uint32_t, const VkMemoryBarrier*, uint32_t, const VkBufferMemoryBarrier*,
	uint32_t count, const VkImageMemoryBarrier* all)
{
	Moved(commands, count, all);
}
inline VKAPI_ATTR void VKAPI_CALL CmdPipelineBarrier2(VkCommandBuffer commands, const VkDependencyInfo* info) { Moved(commands, info->imageMemoryBarrierCount, info->pImageMemoryBarriers); }
inline VKAPI_ATTR void VKAPI_CALL CmdCopyImage(VkCommandBuffer commands, VkImage from, VkImageLayout fromLayout, VkImage to, VkImageLayout toLayout, uint32_t, const VkImageCopy* region)
{
	Commands& c = *Of<Commands>(commands);
	Image &a = *Of<Image>(from), &b = *Of<Image>(to);
	Wrong(c.inside, "a copy inside a pass");
	Wrong(!(a.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) || !(b.usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT), "a copy of an image that wasn't made for it");
	Wrong(a.layout != fromLayout || b.layout != toLayout || fromLayout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL || toLayout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, "a copy in another layout");
	Need(c, a, D3D12_RESOURCE_STATE_COPY_SOURCE);
	Need(c, b, D3D12_RESOURCE_STATE_COPY_DEST);
	D3D12_TEXTURE_COPY_LOCATION s{}, d{};
	s.pResource = a.resource.Get();
	d.pResource = b.resource.Get();
	const D3D12_BOX box{ 0, 0, 0, region->extent.width, region->extent.height, 1 };
	c.list->CopyTextureRegion(&d, 0, 0, 0, &s, a.format == VK_FORMAT_D32_SFLOAT ? nullptr : &box);
	++It().copies;
}
inline VKAPI_ATTR void VKAPI_CALL CmdBindPipeline(VkCommandBuffer commands, VkPipelineBindPoint, VkPipeline pipeline) { Of<Commands>(commands)->list->SetPipelineState(Of<Pipeline>(pipeline)->pso.Get()); }
inline VKAPI_ATTR void VKAPI_CALL CmdPushConstants(VkCommandBuffer commands, VkPipelineLayout, VkShaderStageFlags, uint32_t offset, uint32_t size, const void* values)
{
	std::memcpy(reinterpret_cast<char*>(Of<Commands>(commands)->constants) + offset, values, size);
}
inline VKAPI_ATTR void VKAPI_CALL CmdPushDescriptorSetKHR(VkCommandBuffer commands, VkPipelineBindPoint, VkPipelineLayout, uint32_t, uint32_t count, const VkWriteDescriptorSet* writes)
{
	Commands& c = *Of<Commands>(commands);
	Wrong(!It().enabled.contains(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME), "descriptors were pushed without the extension");
	for (uint32_t i = 0; i < count; ++i)
	{
		View* const view = Of<View>(writes[i].pImageInfo->imageView);
		Wrong(view->image->layout != writes[i].pImageInfo->imageLayout, "a shader has an image in another layout");
		(writes[i].dstBinding == 0u ? c.from : c.to) = view;
	}
}
inline VKAPI_ATTR void VKAPI_CALL CmdDispatch(VkCommandBuffer commands, uint32_t x, uint32_t y, uint32_t z)
{
	Driver& v = It();
	Commands& c = *Of<Commands>(commands);
	Wrong(!c.from || !c.to, "a shader without its images");
	if (!c.from || !c.to)
		return;
	Need(c, *c.from->image, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
	Need(c, *c.to->image, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	const UINT step = v.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV), at = v.viewsUsed;
	v.viewsUsed = (v.viewsUsed + 2u) % kViews;
	auto cpu = v.views->GetCPUDescriptorHandleForHeapStart();
	auto gpu = v.views->GetGPUDescriptorHandleForHeapStart();
	cpu.ptr += static_cast<SIZE_T>(at) * step;
	gpu.ptr += static_cast<UINT64>(at) * step;
	D3D12_SHADER_RESOURCE_VIEW_DESC s{};
	s.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
	s.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
	s.Texture2D.MipLevels = 1;
	s.Format = Readable(c.from->image->format);
	v.device->CreateShaderResourceView(c.from->image->resource.Get(), &s, cpu);
	cpu.ptr += step;
	D3D12_UNORDERED_ACCESS_VIEW_DESC u{};
	u.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
	u.Format = Readable(c.to->image->format);
	v.device->CreateUnorderedAccessView(c.to->image->resource.Get(), nullptr, &u, cpu);
	ID3D12DescriptorHeap* const heaps[] = { v.views.Get() };
	c.list->SetDescriptorHeaps(1, heaps);
	c.list->SetComputeRootSignature(v.compute.Get());
	c.list->SetComputeRoot32BitConstants(0, 16, c.constants, 0);
	c.list->SetComputeRootDescriptorTable(1, gpu);
	c.list->Dispatch(x, y, z);
	++v.dispatches;
}
struct Attachment
{
	Image* image = nullptr;
	bool clear = false, kept = true;
	VkClearValue value{};
};
inline D3D12_CPU_DESCRIPTOR_HANDLE DepthView(Image& i)
{
	Driver& v = It();
	auto at = v.depths->GetCPUDescriptorHandleForHeapStart();
	at.ptr += static_cast<SIZE_T>(v.depthsUsed++ % kTargets) * v.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
	const D3D12_DEPTH_STENCIL_VIEW_DESC view{ DXGI_FORMAT_D32_FLOAT, D3D12_DSV_DIMENSION_TEXTURE2D };
	v.device->CreateDepthStencilView(i.resource.Get(), &view, at);
	return at;
}
inline void Begins(Commands& c, const std::vector<Attachment>& colors, const Attachment& depth)
{
	Driver& v = It();
	Wrong(c.inside, "a pass inside another");
	c.inside = true;
	c.gone = nullptr;
	const UINT step = v.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
	D3D12_CPU_DESCRIPTOR_HANDLE targets[8]{}, z{};
	for (size_t n = 0; n < colors.size(); ++n)
	{
		Need(c, *colors[n].image, D3D12_RESOURCE_STATE_RENDER_TARGET);
		targets[n] = v.targets->GetCPUDescriptorHandleForHeapStart();
		targets[n].ptr += static_cast<SIZE_T>(v.targetsUsed++ % kTargets) * step;
		v.device->CreateRenderTargetView(colors[n].image->resource.Get(), nullptr, targets[n]);
		if (colors[n].clear)
			c.list->ClearRenderTargetView(targets[n], colors[n].value.color.float32, 0, nullptr);
	}
	if (depth.image)
	{
		Need(c, *depth.image, D3D12_RESOURCE_STATE_DEPTH_WRITE);
		z = DepthView(*depth.image);
		if (depth.clear)
			c.list->ClearDepthStencilView(z, D3D12_CLEAR_FLAG_DEPTH, depth.value.depthStencil.depth, 0, 0, nullptr);
		if (!depth.kept)
			c.gone = depth.image;
	}
	c.list->OMSetRenderTargets(static_cast<UINT>(colors.size()), targets, FALSE, depth.image ? &z : nullptr);
	c.list->SetGraphicsRootSignature(v.graphics.Get());
	c.list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
}
// What isn't to be kept is gone, as it is on a card that draws in tiles
inline void Ends(Commands& c)
{
	Wrong(!c.inside, "the end of a pass that hasn't begun");
	if (c.gone)
		c.list->ClearDepthStencilView(DepthView(*c.gone), D3D12_CLEAR_FLAG_DEPTH, 0.5f, 0, 0, nullptr);
	c.gone = nullptr;
	c.inside = false;
}
inline VKAPI_ATTR void VKAPI_CALL CmdBeginRenderPass(VkCommandBuffer commands, const VkRenderPassBeginInfo* info, VkSubpassContents)
{
	Commands& c = *Of<Commands>(commands);
	c.pass = Of<RenderPass>(info->renderPass);
	c.frame = Of<Framebuffer>(info->framebuffer);
	const auto attachment = [&](uint32_t n) {
		const VkAttachmentDescription& a = c.pass->attachments[n];
		Image* const i = c.frame->views[n]->image;
		Wrong(a.initialLayout != VK_IMAGE_LAYOUT_UNDEFINED && a.initialLayout != i->layout, "a pass begins with an image in another layout");
		return Attachment{ i, a.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR, a.storeOp == VK_ATTACHMENT_STORE_OP_STORE, n < info->clearValueCount ? info->pClearValues[n] : VkClearValue{} };
	};
	std::vector<Attachment> colors;
	for (const uint32_t n : c.pass->colors)
		colors.push_back(attachment(n));
	Begins(c, colors, c.pass->depth != VK_ATTACHMENT_UNUSED ? attachment(c.pass->depth) : Attachment{});
}
inline VKAPI_ATTR void VKAPI_CALL CmdEndRenderPass(VkCommandBuffer commands)
{
	Commands& c = *Of<Commands>(commands);
	Ends(c);
	for (size_t n = 0; n < c.pass->attachments.size(); ++n)
		c.frame->views[n]->image->layout = c.pass->attachments[n].finalLayout;
}
inline VKAPI_ATTR void VKAPI_CALL CmdBeginRendering(VkCommandBuffer commands, const VkRenderingInfo* info)
{
	const auto attachment = [](const VkRenderingAttachmentInfo& a) {
		Image* const i = Of<View>(a.imageView)->image;
		Wrong(a.imageLayout != i->layout, "an image is drawn into in another layout");
		return Attachment{ i, a.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR, a.storeOp == VK_ATTACHMENT_STORE_OP_STORE, a.clearValue };
	};
	std::vector<Attachment> colors;
	for (uint32_t n = 0; n < info->colorAttachmentCount; ++n)
		colors.push_back(attachment(info->pColorAttachments[n]));
	Begins(*Of<Commands>(commands), colors, info->pDepthAttachment && info->pDepthAttachment->imageView ? attachment(*info->pDepthAttachment) : Attachment{});
}
inline VKAPI_ATTR void VKAPI_CALL CmdEndRendering(VkCommandBuffer commands) { Ends(*Of<Commands>(commands)); }
inline VKAPI_ATTR void VKAPI_CALL CmdSetViewport(VkCommandBuffer commands, uint32_t, uint32_t count, const VkViewport* viewports)
{
	static_assert(sizeof(VkViewport) == sizeof(D3D12_VIEWPORT));
	Of<Commands>(commands)->list->RSSetViewports(count, reinterpret_cast<const D3D12_VIEWPORT*>(viewports));
}
inline VKAPI_ATTR void VKAPI_CALL CmdSetScissor(VkCommandBuffer commands, uint32_t, uint32_t, const VkRect2D* r)
{
	const D3D12_RECT rect{ r->offset.x, r->offset.y, r->offset.x + static_cast<LONG>(r->extent.width), r->offset.y + static_cast<LONG>(r->extent.height) };
	Of<Commands>(commands)->list->RSSetScissorRects(1, &rect);
}
inline VKAPI_ATTR void VKAPI_CALL CmdDraw(VkCommandBuffer commands, uint32_t vertices, uint32_t instances, uint32_t, uint32_t)
{
	Commands& c = *Of<Commands>(commands);
	Wrong(!c.inside, "a draw outside a pass");
	c.list->SetGraphicsRoot32BitConstants(0, 16, c.constants, 0);
	c.list->DrawInstanced(vertices, instances, 0, 0);
	++It().draws;
}

// ---- The queue and the window ------------------------------------------------------------------------------------------------------------

inline void Run(VkCommandBuffer commands)
{
	ID3D12CommandList* const lists[] = { Of<Commands>(commands)->list.Get() };
	It().queue->ExecuteCommandLists(1, lists);
}
inline VkResult Submitted(VkFence fence)
{
	Driver& v = It();
	v.queue->Signal(v.fence.Get(), ++v.value);
	if (fence)
		Of<Fence>(fence)->value = v.value;
	return SUCCEEDED(v.device->GetDeviceRemovedReason()) ? VK_SUCCESS : VK_ERROR_DEVICE_LOST;
}
inline VKAPI_ATTR VkResult VKAPI_CALL QueueSubmit(VkQueue, uint32_t count, const VkSubmitInfo* submits, VkFence fence)
{
	for (uint32_t s = 0; s < count; ++s)
		for (uint32_t i = 0; i < submits[s].commandBufferCount; ++i)
			Run(submits[s].pCommandBuffers[i]);
	return Submitted(fence);
}
inline VKAPI_ATTR VkResult VKAPI_CALL QueueSubmit2(VkQueue, uint32_t count, const VkSubmitInfo2* submits, VkFence fence)
{
	for (uint32_t s = 0; s < count; ++s)
		for (uint32_t i = 0; i < submits[s].commandBufferInfoCount; ++i)
			Run(submits[s].pCommandBufferInfos[i].commandBuffer);
	return Submitted(fence);
}
inline VKAPI_ATTR VkResult VKAPI_CALL CreateSwapchainKHR(VkDevice, const VkSwapchainCreateInfoKHR* i, const VkAllocationCallbacks*, VkSwapchainKHR* chain)
{
	auto* const made = new Swapchain;
	for (uint32_t n = 0; n < (std::max)(i->minImageCount, 3u); ++n)
		made->images.push_back(Make(i->imageFormat, i->imageExtent.width, i->imageExtent.height, i->imageUsage, false));
	*chain = To<VkSwapchainKHR>(made);
	return VK_SUCCESS;
}
inline VKAPI_ATTR void VKAPI_CALL DestroySwapchainKHR(VkDevice, VkSwapchainKHR chain, const VkAllocationCallbacks*)
{
	if (Swapchain* const c = Of<Swapchain>(chain))
		for (Image* const i : c->images)
			delete i;
	Free<VkSwapchainKHR, Swapchain>(chain);
}
inline VKAPI_ATTR VkResult VKAPI_CALL GetSwapchainImagesKHR(VkDevice, VkSwapchainKHR chain, uint32_t* count, VkImage* all)
{
	const Swapchain& c = *Of<Swapchain>(chain);
	for (uint32_t i = 0; all && i < (std::min)(*count, static_cast<uint32_t>(c.images.size())); ++i)
		all[i] = To<VkImage>(c.images[i]);
	*count = static_cast<uint32_t>(c.images.size());
	return VK_SUCCESS;
}
inline VKAPI_ATTR VkResult VKAPI_CALL AcquireNextImageKHR(VkDevice, VkSwapchainKHR chain, uint64_t, VkSemaphore, VkFence, uint32_t* index)
{
	Swapchain& c = *Of<Swapchain>(chain);
	*index = c.next++ % static_cast<uint32_t>(c.images.size());
	return Wait(c.images[*index]->shown, 5000u) ? VK_SUCCESS : VK_TIMEOUT;
}
inline VKAPI_ATTR VkResult VKAPI_CALL QueuePresentKHR(VkQueue, const VkPresentInfoKHR* p)
{
	for (uint32_t i = 0; i < p->swapchainCount; ++i)
	{
		Image& image = *Of<Swapchain>(p->pSwapchains[i])->images[p->pImageIndices[i]];
		Wrong(image.layout != VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, "an image is shown in another layout");
		image.shown = It().value;
	}
	if (const auto* const numbers = Next<VkPresentIdKHR>(const_cast<void*>(p->pNext), VK_STRUCTURE_TYPE_PRESENT_ID_KHR))
	{
		Wrong(!It().enabled.contains(VK_KHR_PRESENT_ID_EXTENSION_NAME), "a picture has a number without the extension");
		Wrong(numbers->pPresentIds[0] <= It().shown, "the pictures' numbers don't go up");
		It().shown = numbers->pPresentIds[0];
	}
	return VK_SUCCESS;
}
inline VKAPI_ATTR VkResult VKAPI_CALL WaitForPresentKHR(VkDevice, VkSwapchainKHR, uint64_t number, uint64_t)
{
	Wrong(!It().enabled.contains(VK_KHR_PRESENT_WAIT_EXTENSION_NAME), "a picture was waited for without the extension");
	Wrong(number > It().shown, "a picture was waited for that wasn't shown yet");
	It().waitedFor = number;
	return VK_SUCCESS;
}

// ---- What the loader asks for ------------------------------------------------------------------------------------------------------------

inline VKAPI_ATTR VkResult VKAPI_CALL Negotiate(uint32_t* version)
{
	*version = (std::min)(*version, 7u);
	return VK_SUCCESS;
}
inline VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetDeviceProcAddr(VkDevice, const char* name);
inline VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetInstanceProcAddr(VkInstance, const char* name)
{
#define X(function) { "vk" #function, reinterpret_cast<PFN_vkVoidFunction>(&function) }
	static const std::pair<const char*, PFN_vkVoidFunction> kAll[] = { { "vk_icdNegotiateLoaderICDInterfaceVersion", reinterpret_cast<PFN_vkVoidFunction>(&Negotiate) },
		X(EnumerateInstanceExtensionProperties), X(EnumerateInstanceVersion), X(CreateInstance), X(DestroyInstance), X(EnumeratePhysicalDevices), X(GetPhysicalDeviceProperties), X(GetPhysicalDeviceProperties2),
		{ "vkGetPhysicalDeviceProperties2KHR", reinterpret_cast<PFN_vkVoidFunction>(&GetPhysicalDeviceProperties2) }, X(GetPhysicalDeviceFeatures), X(GetPhysicalDeviceFeatures2), X(GetPhysicalDeviceFormatProperties),
		X(GetPhysicalDeviceImageFormatProperties), X(GetPhysicalDeviceImageFormatProperties2), X(GetPhysicalDeviceSparseImageFormatProperties), X(GetPhysicalDeviceQueueFamilyProperties), X(GetPhysicalDeviceMemoryProperties),
		X(EnumerateDeviceExtensionProperties), X(GetPhysicalDeviceSurfaceSupportKHR), X(GetPhysicalDeviceSurfaceCapabilitiesKHR), X(GetPhysicalDeviceSurfaceFormatsKHR), X(GetPhysicalDeviceSurfacePresentModesKHR),
		X(CreateDevice), X(GetDeviceProcAddr) };
	for (const auto& [has, function] : kAll)
		if (std::strcmp(name, has) == 0)
			return function;
	return GetDeviceProcAddr(VK_NULL_HANDLE, name);
}
inline VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetDeviceProcAddr(VkDevice, const char* name)
{
#define N(function, info, handle) { "vkCreate" #function, reinterpret_cast<PFN_vkVoidFunction>(&CreateNothing<info, handle>) }, { "vkDestroy" #function, reinterpret_cast<PFN_vkVoidFunction>(&DestroyNothing<handle>) }
	static const std::pair<const char*, PFN_vkVoidFunction> kAll[] = { X(GetDeviceProcAddr), X(DestroyDevice), X(GetDeviceQueue), X(DeviceWaitIdle), X(QueueWaitIdle), X(CreateImage), X(DestroyImage), X(GetImageMemoryRequirements),
		X(GetMemoryWin32HandlePropertiesKHR), X(AllocateMemory), X(FreeMemory), X(BindImageMemory), X(CreateImageView), X(DestroyImageView), X(CreateFence), X(DestroyFence), X(ResetFences), X(WaitForFences),
		X(CreateRenderPass), X(DestroyRenderPass), X(CreateFramebuffer), X(DestroyFramebuffer), X(CreateGraphicsPipelines), X(CreateComputePipelines), X(DestroyPipeline), X(CreateShaderModule),
		{ "vkDestroyShaderModule", reinterpret_cast<PFN_vkVoidFunction>(&DestroyNothing<VkShaderModule>) }, N(Semaphore, VkSemaphoreCreateInfo, VkSemaphore), N(CommandPool, VkCommandPoolCreateInfo, VkCommandPool),
		N(Sampler, VkSamplerCreateInfo, VkSampler), N(DescriptorSetLayout, VkDescriptorSetLayoutCreateInfo, VkDescriptorSetLayout), N(PipelineLayout, VkPipelineLayoutCreateInfo, VkPipelineLayout),
		X(AllocateCommandBuffers), X(BeginCommandBuffer), X(EndCommandBuffer), X(CmdPipelineBarrier), X(CmdPipelineBarrier2), X(CmdCopyImage), X(CmdBindPipeline), X(CmdPushConstants), X(CmdPushDescriptorSetKHR), X(CmdDispatch),
		X(CmdBeginRenderPass), X(CmdEndRenderPass), X(CmdBeginRendering), X(CmdEndRendering), X(CmdSetViewport), X(CmdSetScissor), X(CmdDraw), X(QueueSubmit), X(QueueSubmit2), X(CreateSwapchainKHR), X(DestroySwapchainKHR), X(GetSwapchainImagesKHR), X(AcquireNextImageKHR), X(QueuePresentKHR), X(WaitForPresentKHR) };
#undef N
#undef X
	for (const auto& [has, function] : kAll)
		if (std::strcmp(name, has) == 0)
			return function;
	return nullptr;
}
} // namespace stand_in
