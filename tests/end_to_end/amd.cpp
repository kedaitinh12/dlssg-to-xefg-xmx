// SPDX-License-Identifier: GPL-3.0-or-later
//
// In place of AMD's dlls, for ray_reconstruction.cpp: a denoiser that gives the light back as it is, and an upscaler that copies the picture into the
// output's corner. Through the FidelityFX API (third_party/ffx_api, MIT). It notes what it is asked, for the test to look at.

#include "amd.h"

#include <d3d12.h>

#include <cstring>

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
void Copy(ID3D12GraphicsCommandList* list, const FfxApiResource& from, const FfxApiResource& to, uint32_t w, uint32_t h)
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
	list->CopyTextureRegion(&target, 0u, 0u, 0u, &source, &box);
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
