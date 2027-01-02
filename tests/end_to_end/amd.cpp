// SPDX-License-Identifier: GPL-3.0-or-later
//
// In place of AMD's dlls, for ray_reconstruction.cpp: a denoiser that gives the light back as it is, and an upscaler that copies the picture into the
// output's corner. Through the FidelityFX API (third_party/ffx_api, MIT). It notes what it is asked, for the test to look at.
// By the name OpenNrRrRuntime.dll it is OpenRR's runtime (third_party/openrr), which gives the picture as it is too, and by the name sl.interposer.dll it is
// the one function of Streamline's that says something of the camera.

#include "amd.h"

#include <d3d12.h>
#ifdef END_TO_END_VULKAN
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#endif

#include <cstdio>
#include <cstring>
#include <vector>

namespace
{
Seen seen;
int denoiser, upscaler; // their addresses are the contexts

ID3D12Resource* Of(const FfxApiResource& r) { return static_cast<ID3D12Resource*>(r.resource); }
void Go(ID3D12GraphicsCommandList* list, ID3D12Resource* r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to)
{
	D3D12_RESOURCE_BARRIER b{};
	b.Transition = { r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, from, to };
	list->ResourceBarrier(1u, &b);
}
// The states are those that the mod has to say it has them in; the debug layer hears it if they aren't
void Copy(ID3D12GraphicsCommandList* list, const FfxApiResource& from, const FfxApiResource& to, uint32_t w, uint32_t h, uint32_t x = 0u, uint32_t y = 0u)
{
	if (from.state != FFX_API_RESOURCE_STATE_COMPUTE_READ || to.state != FFX_API_RESOURCE_STATE_UNORDERED_ACCESS)
	{
		seen.wrong = "a texture's state";
		return;
	}
	Go(list, Of(from), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE);
	Go(list, Of(to), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
	const D3D12_TEXTURE_COPY_LOCATION source{ Of(from), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX }, target{ Of(to), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
	const D3D12_BOX box{ 0u, 0u, 0u, w, h, 1u };
	list->CopyTextureRegion(&target, x, y, 0u, &source, &box);
	Go(list, Of(from), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
	Go(list, Of(to), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	list->ClearState(nullptr); // whatever the caller had set isn't there any more
}
} // namespace

extern "C" __declspec(dllexport) Seen* WhatWasAsked() { return &seen; }

FFX_API_ENTRY ffxReturnCode_t ffxCreateContext(ffxContext* context, ffxCreateContextDescHeader* desc, const ffxAllocationCallbacks*)
{
	bool device = false;
	for (const ffxApiHeader* h = desc; h; h = h->pNext)
		if (h->type == FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12) device = reinterpret_cast<const ffxCreateBackendDX12Desc*>(h)->device != nullptr;
	if (!device) return FFX_API_RETURN_ERROR_PARAMETER;
	if (desc->type == FFX_API_CREATE_CONTEXT_DESC_TYPE_DENOISER)
	{
		seen.denoiser = *reinterpret_cast<const ffxCreateContextDescDenoiser*>(desc);
		*context = &denoiser;
	}
	else if (desc->type == FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE)
	{
		seen.upscaler = *reinterpret_cast<const ffxCreateContextDescUpscale*>(desc);
		*context = &upscaler;
	}
	else return FFX_API_RETURN_ERROR_UNKNOWN_DESCTYPE;
	++seen.made;
	return FFX_API_RETURN_OK;
}
FFX_API_ENTRY ffxReturnCode_t ffxDestroyContext(ffxContext* context, const ffxAllocationCallbacks*)
{
	++seen.gone;
	*context = nullptr;
	return FFX_API_RETURN_OK;
}
FFX_API_ENTRY ffxReturnCode_t ffxConfigure(ffxContext*, const ffxConfigureDescHeader* desc)
{
	if (desc->type != FFX_API_CONFIGURE_DESC_TYPE_DENOISER_KEYVALUE) return FFX_API_RETURN_OK;
	const auto& k = *reinterpret_cast<const ffxConfigureDescDenoiserKeyValue*>(desc);
	if (k.key == FFX_API_CONFIGURE_DENOISER_KEY_STABILITY_BIAS && k.count == 1u) seen.stability = *static_cast<const float*>(k.data);
	return FFX_API_RETURN_OK;
}
FFX_API_ENTRY ffxReturnCode_t ffxQuery(ffxContext*, ffxQueryDescHeader* desc)
{
	static const char* const name = "the test's own";
	if (desc->type == FFX_API_QUERY_DESC_TYPE_GET_VERSIONS)
	{
		auto& q = *reinterpret_cast<ffxQueryDescGetVersions*>(desc);
		if (q.createDescType != FFX_API_CREATE_CONTEXT_DESC_TYPE_DENOISER || !q.device) return FFX_API_RETURN_ERROR_PARAMETER;
		*q.outputCount = 1u;
		if (q.versionIds) q.versionIds[0] = 7u;
		if (q.versionNames) q.versionNames[0] = name;
	}
	else if (desc->type == FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION) reinterpret_cast<ffxQueryGetProviderVersion*>(desc)->versionName = name;
	else if (desc->type == FFX_API_QUERY_DESC_TYPE_DENOISER_GET_DEFAULT_KEYVALUE) *static_cast<float*>(reinterpret_cast<ffxQueryDescDenoiserGetDefaultKeyValue*>(desc)->data) = 1.0f;
	else return FFX_API_RETURN_ERROR_UNKNOWN_DESCTYPE;
	return FFX_API_RETURN_OK;
}
FFX_API_ENTRY ffxReturnCode_t ffxDispatch(ffxContext* context, const ffxDispatchDescHeader* desc)
{
	if (desc->type == FFX_API_DISPATCH_DESC_TYPE_DENOISER && *context == &denoiser)
	{
		const auto& d = seen.denoise = *reinterpret_cast<const ffxDispatchDescDenoiser*>(desc);
		int n = 0;
		for (const ffxApiHeader* h = desc->pNext; h && n < 2; h = h->pNext, ++n)
		{
			seen.signalType[n] = h->type;
			seen.light[n] = reinterpret_cast<const ffxDispatchDescDenoiserDirectDiffuse*>(h)->signal; // all of them have it there
			Copy(static_cast<ID3D12GraphicsCommandList*>(d.commandList), seen.light[n].input, seen.light[n].output, d.renderSize.width, d.renderSize.height);
			if (seen.spoiled) Copy(static_cast<ID3D12GraphicsCommandList*>(d.commandList), ffxApiGetResourceDX12(seen.spoiled, FFX_API_RESOURCE_STATE_COMPUTE_READ), seen.light[n].output, 8u, 8u, n ? 20u : 16u, 16u);
		}
		if (n != 2) seen.wrong = "how many signals there are";
		++seen.denoised;
		return FFX_API_RETURN_OK;
	}
	if (desc->type == FFX_API_DISPATCH_DESC_TYPE_UPSCALE && *context == &upscaler)
	{
		const auto& d = seen.upscale = *reinterpret_cast<const ffxDispatchDescUpscale*>(desc);
		Copy(static_cast<ID3D12GraphicsCommandList*>(d.commandList), d.color, d.output, d.renderSize.width, d.renderSize.height);
		++seen.upscaled;
		return FFX_API_RETURN_OK;
	}
	return FFX_API_RETURN_ERROR_PARAMETER;
}

// ---- OpenRR's runtime -----------------------------------------------------------------------------------------------------------------------

namespace
{
SeenOpenRr openRr;
#ifdef END_TO_END_VULKAN
void TakeDevice(const OnrRrVkDevice& device);
#endif

int32_t OrCheck(const void* card, const wchar_t* network)
{
	if (!card) return ONR_RR_INVALID_ARGUMENT;
	if (!network) return ONR_RR_OK;
	char first[4]{};
	FILE* file = nullptr;
	if (_wfopen_s(&file, network, L"rb") != 0 || !file) return ONR_RR_UNSUPPORTED;
	(void)std::fread(first, 1u, 3u, file);
	std::fclose(file);
	if (std::strcmp(first, "new") == 0) return ONR_RR_OK;
	++openRr.refused;
	return ONR_RR_UNSUPPORTED;
}
int32_t OrCreate(const OnrRrCreateInfo* info, void** context)
{
#ifdef END_TO_END_VULKAN
	if (info->vk_device) TakeDevice(*info->vk_device);
#endif
	openRr.create = *info;
	wcsncpy_s(openRr.network, info->dlssd_path, _TRUNCATE);
	++openRr.made;
	*context = &openRr;
	return ONR_RR_OK;
}
int32_t OrDestroy(void* context) { return context == &openRr ? ++openRr.gone, ONR_RR_OK : ONR_RR_INVALID_ARGUMENT; }
int32_t OrGetInfo(void*, OnrRrInfo* info)
{
	info->state = openRr.recorded > 1u ? ONR_RR_STATE_READY : ONR_RR_STATE_BUILDING;
	info->frames = openRr.recorded;
	info->gpu_ms_average = 2.5f;
	std::snprintf(info->message, sizeof(info->message), "making the kernels");
	std::snprintf(info->backend_message, sizeof(info->backend_message), "a kernel that this driver doesn't take");
	return ONR_RR_OK;
}
int32_t OrError(char* text, uint32_t size) { return std::snprintf(text, size, "that is why"), ONR_RR_OK; }
int32_t OrBackend(void*, uint32_t* backend) { return *backend = openRr.backend, ONR_RR_OK; }
int32_t OrRecord(void* context, const OnrRrFrame* frame, void* list, uint32_t edit, OnrRrDenoisedImage* image, void** job)
{
	if (context != &openRr || !frame || !list || !job || edit != ONR_RR_EDIT_OFF || image) return ONR_RR_INVALID_ARGUMENT;
	const OnrRrFrame& f = openRr.frame = *frame;
	auto* const from = static_cast<ID3D12Resource*>(f.color.resource);
	auto* const to = static_cast<ID3D12Resource*>(f.output.resource);
	auto* const l = static_cast<ID3D12GraphicsCommandList*>(list);
	const auto was = static_cast<D3D12_RESOURCE_STATES>(f.color.state), then = static_cast<D3D12_RESOURCE_STATES>(f.output.state);
	Go(l, from, was, D3D12_RESOURCE_STATE_COPY_SOURCE);
	Go(l, to, then, D3D12_RESOURCE_STATE_COPY_DEST);
	const D3D12_TEXTURE_COPY_LOCATION source{ from, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX }, target{ to, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
	const D3D12_BOX box{ f.color.x, f.color.y, 0u, f.color.x + f.render_width, f.color.y + f.render_height, 1u };
	l->CopyTextureRegion(&target, f.output.x, f.output.y, 0u, &source, &box);
	Go(l, from, D3D12_RESOURCE_STATE_COPY_SOURCE, was);
	Go(l, to, D3D12_RESOURCE_STATE_COPY_DEST, then);
	l->ClearState(nullptr);
	*job = nullptr;
	++openRr.recorded;
	return ONR_RR_OK;
}
} // namespace

extern "C" __declspec(dllexport) SeenOpenRr* WhatOpenRrWasAsked() { return &openRr; }

#ifdef END_TO_END_VULKAN
// In a Vulkan game. What the real one asks of the device is much more than here: one extension, by which the test sees that the game's device has what was
// asked for, and a queue for itself
namespace
{
SeenOpenRrVk vk;
struct Setup
{
	std::vector<const char*> extensions;
	std::vector<VkDeviceQueueCreateInfo> queues;
	std::vector<float> ones = std::vector<float>(64u, 1.0f);
};

template <class F> F InLoader(const char* name) { return reinterpret_cast<F>(reinterpret_cast<void*>(GetProcAddress(GetModuleHandleA("vulkan-1.dll"), name))); }

int32_t OrPrepare(void* physical, const void* info, void* out, void** setup)
{
	++vk.asked;
	const auto& game = *static_cast<const VkDeviceCreateInfo*>(info);
	auto& with = *static_cast<VkDeviceCreateInfo*>(out) = game;
	*setup = nullptr;
	const auto families = InLoader<PFN_vkGetPhysicalDeviceQueueFamilyProperties>("vkGetPhysicalDeviceQueueFamilyProperties");
	uint32_t n = 0u;
	families(static_cast<VkPhysicalDevice>(physical), &n, nullptr);
	std::vector<VkQueueFamilyProperties> has(n);
	families(static_cast<VkPhysicalDevice>(physical), &n, has.data());
	auto* const s = new Setup;
	s->queues.assign(game.pQueueCreateInfos, game.pQueueCreateInfos + game.queueCreateInfoCount);
	bool found = false;
	for (uint32_t i = 0u; i < n && !found; ++i)
	{
		VkDeviceQueueCreateInfo* takes = nullptr;
		for (auto& q : s->queues)
			if (q.queueFamilyIndex == i) takes = &q;
		const uint32_t taken = takes ? takes->queueCount : 0u;
		std::printf("queue family %u: %u of %u taken%s\n", i, taken, has[i].queueCount, has[i].queueFlags & VK_QUEUE_COMPUTE_BIT ? "" : ", can't compute");
		if (!(has[i].queueFlags & VK_QUEUE_COMPUTE_BIT) || taken >= has[i].queueCount) continue;
		if (!takes)
		{
			s->queues.push_back({ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO });
			takes = &s->queues.back();
			takes->queueFamilyIndex = i;
		}
		takes->queueCount = taken + 1u;
		takes->pQueuePriorities = s->ones.data();
		vk.family = i;
		vk.index = taken;
		found = true;
	}
	if (!found && !vk.share) return delete s, ONR_RR_UNSUPPORTED;
	with.queueCreateInfoCount = static_cast<uint32_t>(s->queues.size());
	with.pQueueCreateInfos = s->queues.data();
	s->extensions.assign(game.ppEnabledExtensionNames, game.ppEnabledExtensionNames + game.enabledExtensionCount);
	s->extensions.push_back(VK_EXT_LINE_RASTERIZATION_EXTENSION_NAME);
	with.enabledExtensionCount = static_cast<uint32_t>(s->extensions.size());
	with.ppEnabledExtensionNames = s->extensions.data();
	*setup = s;
	++vk.prepared;
	return ONR_RR_OK;
}
int32_t OrFinish(void* setup, void* device, uint32_t* family, uint32_t* index)
{
	delete static_cast<Setup*>(setup);
	++vk.finished;
	if (!device) return ++vk.failed, ONR_RR_UNSUPPORTED;
	*family = vk.family;
	*index = vk.index;
	return ONR_RR_OK;
}
void TakeDevice(const OnrRrVkDevice& device) { vk.given = device; }

int32_t OrRecordVk(void* context, const OnrRrFrame* frame, void* command)
{
	if (context != &openRr || !frame || !command || frame->size != sizeof(OnrRrFrame)) return ONR_RR_INVALID_ARGUMENT;
	const OnrRrFrame& f = vk.frame = *frame;
	const auto keep = [](OnrRrVkImage& to, const OnrRrTexture& from) { to = from.resource ? *static_cast<const OnrRrVkImage*>(from.resource) : OnrRrVkImage{}; };
	keep(vk.color, f.color);
	keep(vk.depth, f.depth);
	keep(vk.motion, f.motion);
	keep(vk.normals, f.normals);
	keep(vk.diffuse, f.diffuse_albedo);
	keep(vk.specular, f.specular_albedo);
	keep(vk.output, f.output);
	const auto of = InLoader<PFN_vkGetDeviceProcAddr>("vkGetDeviceProcAddr");
	const auto device = static_cast<VkDevice>(vk.given.device);
	const auto barrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(of(device, "vkCmdPipelineBarrier"));
	const auto copy = reinterpret_cast<PFN_vkCmdCopyImage>(of(device, "vkCmdCopyImage"));
	const auto list = static_cast<VkCommandBuffer>(command);
	const VkImage from = reinterpret_cast<VkImage>(vk.color.image), to = reinterpret_cast<VkImage>(vk.output.image);
	const auto was = static_cast<VkImageLayout>(f.color.state), then = static_cast<VkImageLayout>(f.output.state);
	// The layouts are those that the mod has to say it has them in; Vulkan's validation hears it if they aren't
	const auto turn = [&](bool back) {
		VkImageMemoryBarrier b[2]{};
		for (auto& one : b)
		{
			one.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
			one.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
			one.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
			one.srcQueueFamilyIndex = one.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			one.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
		}
		b[0].image = from;
		b[0].oldLayout = back ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : was;
		b[0].newLayout = back ? was : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
		b[1].image = to;
		b[1].oldLayout = back ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL : then;
		b[1].newLayout = back ? then : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
		barrier(list, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0u, 0u, nullptr, 0u, nullptr, 2u, b);
	};
	turn(false);
	VkImageCopy c{};
	c.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, vk.color.mip, vk.color.layer, 1u };
	c.srcOffset = { static_cast<int32_t>(f.color.x), static_cast<int32_t>(f.color.y), 0 };
	c.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, vk.output.mip, vk.output.layer, 1u };
	c.dstOffset = { static_cast<int32_t>(f.output.x), static_cast<int32_t>(f.output.y), 0 };
	c.extent = { f.render_width, f.render_height, 1u };
	copy(list, from, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, to, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &c);
	turn(true);
	++vk.recorded;
	++openRr.recorded;
	return ONR_RR_OK;
}
} // namespace
extern "C" __declspec(dllexport) SeenOpenRrVk* WhatOpenRrWasAskedOnVulkan() { return &vk; }
#pragma comment(linker, "/EXPORT:OnrRrNotifyVkCommandBufferReset /EXPORT:OnrRrNotifyVkDeviceDestroyed")
void OnrRrNotifyVkCommandBufferReset(void* command)
{
	++vk.over;
	vk.command = command;
}
void OnrRrNotifyVkDeviceDestroyed(void* device)
{
	++vk.ended;
	vk.device = device;
	vk.madeAtEnd = openRr.made;
	vk.goneAtEnd = openRr.gone;
}
#endif
#pragma comment(linker, "/EXPORT:OnrRrGetApi /EXPORT:OnrRrSetFastMode")
int32_t OnrRrGetApi(uint32_t version, OnrRrApi* api)
{
#ifdef END_TO_END_VULKAN
	if (version == ONR_RR_ABI_VERSION_5)
	{
		auto& five = *reinterpret_cast<OnrRrApi5*>(api);
		five = {};
		(void)OnrRrGetApi(ONR_RR_ABI_VERSION_4, api);
		five.PrepareVkDevice = &OrPrepare;
		five.FinishVkDevice = &OrFinish;
		five.RecordVk = &OrRecordVk;
		return ONR_RR_OK;
	}
#endif
	if (version != ONR_RR_ABI_VERSION_4) return ONR_RR_UNSUPPORTED;
	auto& a = *reinterpret_cast<OnrRrApi4*>(api);
	a = {};
	a.v3.v2.v1 = { version, &OrCheck, &OrCreate, &OrDestroy, nullptr, nullptr, nullptr, nullptr, nullptr, &OrGetInfo, &OrError };
	a.GetBackend = &OrBackend;
	a.Record = &OrRecord;
	return ONR_RR_OK;
}
int32_t OnrRrSetFastMode(void*, int32_t on) { return openRr.mode = on, ONR_RR_OK; }

// ---- Streamline's interposer ----------------------------------------------------------------------------------------------------------------

namespace
{
SeenStreamline streamline;
}
extern "C" __declspec(dllexport) SeenStreamline* WhatStreamlineWasTold() { return &streamline; }
extern "C" __declspec(dllexport) uint32_t slSetConstants(const void* values, const void* frame, const void* viewport)
{
	++streamline.told;
	streamline.values = values;
	streamline.frame = frame;
	streamline.viewport = viewport;
	return SeenStreamline::kAnswer;
}
