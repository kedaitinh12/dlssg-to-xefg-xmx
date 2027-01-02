// SPDX-License-Identifier: GPL-3.0-or-later
//
// Super resolution with AMD's FSR, through the FidelityFX API (third_party/ffx_api, MIT) of the dlls that AMD gives out: the loader and the
// upscaler of SDK 2, or the one dll of SDK 1.

#include "FsrCards.h"
#include "Upscaler.h"

#include "../../vulkan/VulkanPolicy.h"

#include "../../../third_party/ffx_api/api/include/dx12/ffx_api_dx12.h"
#include "../../../third_party/ffx_api/upscalers/include/ffx_upscale.h"

#include <dxgi1_4.h>
#include <wrl/client.h>

#include <algorithm>
#include <cstdio>
#include <cwchar>
#include <initializer_list>
#include <string>
#include <vector>

namespace xemfg_standalone
{
namespace
{
// Fsr4Files for the card of this device. Only what somebody has put there where Windows doesn't say which one it is
std::vector<std::wstring> ForCard(ID3D12Device* device, bool lossy)
{
	Microsoft::WRL::ComPtr<IDXGIFactory4> factory;
	Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
	DXGI_ADAPTER_DESC1 d{};
	const HMODULE dxgi = GetModuleHandleW(L"dxgi.dll"); // the front doesn't import it
	const auto make = reinterpret_cast<HRESULT(WINAPI*)(REFIID, void**)>(dxgi ? reinterpret_cast<void*>(GetProcAddress(dxgi, "CreateDXGIFactory1")) : nullptr);
	if (!make || FAILED(make(IID_PPV_ARGS(&factory))) || FAILED(factory->EnumAdapterByLuid(device->GetAdapterLuid(), IID_PPV_ARGS(&adapter))) || FAILED(adapter->GetDesc1(&d)))
		return Fsr4Files(0u, 0u, {}, lossy, false);
	char name[160]{};
	WideCharToMultiByte(CP_UTF8, 0, d.Description, -1, name, static_cast<int>(sizeof(name) - 1u), nullptr, nullptr);
	return Fsr4Files(d.VendorId, static_cast<uint32_t>(VulkanPolicy::ClassifyAmdArch(d.VendorId, d.DeviceId, name)), name, lossy);
}

struct Api
{
	decltype(&ffxCreateContext) create = nullptr;
	decltype(&ffxDestroyContext) destroy = nullptr;
	decltype(&ffxDispatch) dispatch = nullptr;
	decltype(&ffxQuery) query = nullptr;

	// alone: only the upscaler, which answers these calls by itself, too. That is so with a file from another folder than the loader's: the loader takes the
	// one that is loaded first, and that may be AMD's by then
	bool Load(const std::wstring& folder, bool alone) noexcept
	{
		// The loader asks for the upscaler by its name alone, and gets the one that is loaded. They stay loaded
		const bool one = folder.ends_with(L".dll");
		if (!one && !alone)
			LoadLibraryExW((folder + L"amd_fidelityfx_upscaler_dx12.dll").c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
		for (const wchar_t* const file : { L"amd_fidelityfx_loader_dx12.dll", L"amd_fidelityfx_dx12.dll", L"amd_fidelityfx_upscaler_dx12.dll" })
		{
			if (alone && std::wcscmp(file, L"amd_fidelityfx_upscaler_dx12.dll") != 0)
				continue;
			const HMODULE dll = LoadLibraryExW((one ? folder : folder + file).c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
			if (!dll)
				continue;
			create = reinterpret_cast<decltype(create)>(GetProcAddress(dll, "ffxCreateContext"));
			destroy = reinterpret_cast<decltype(destroy)>(GetProcAddress(dll, "ffxDestroyContext"));
			dispatch = reinterpret_cast<decltype(dispatch)>(GetProcAddress(dll, "ffxDispatch"));
			query = reinterpret_cast<decltype(query)>(GetProcAddress(dll, "ffxQuery"));
			if (create && destroy && dispatch)
				return true;
		}
		return false;
	}
};

class Fsr final : public SrBackend
{
public:
	~Fsr() override
	{
		if (context)
			api.destroy(&context, nullptr);
	}
	const char* Name() const noexcept override { return name; }
	bool Fits(const OptiUpscale& u) const noexcept override
	{
		const bool same = u.renderWidth == made.maxRenderSize.width && u.renderHeight == made.maxRenderSize.height;
		const bool within = u.renderWidth <= made.maxRenderSize.width && u.renderHeight <= made.maxRenderSize.height;
		return u.output.width == made.maxUpscaleSize.width && u.output.height == made.maxUpscaleSize.height &&
			((made.flags & FFX_UPSCALE_ENABLE_DYNAMIC_RESOLUTION) ? within : same) && Flags(u) == (made.flags & ~uint32_t{ FFX_UPSCALE_ENABLE_DYNAMIC_RESOLUTION });
	}

	bool Open(ID3D12Device* device, const OptiUpscale& first, const std::wstring& folder, bool sizesChange, uint32_t shaders, std::string& why)
	{
		if (shaders == 0u)
		{
			if (api.Load(folder, false))
				return Create(device, first, sizesChange, why);
			why = "amd_fidelityfx_loader_dx12.dll and amd_fidelityfx_upscaler_dx12.dll aren't in the folder XeMFG-SR";
			return false;
		}
		std::string none = shaders == 1u ? "amd_fidelityfx_upscaler_dx12.dll isn't in the folder XeMFG-SR\\exact, nor one for this graphics card in XeMFG-SR\\fsr4" :
										   "amd_fidelityfx_upscaler_dx12.dll isn't in the folder XeMFG-SR\\lossy, nor one for this graphics card in XeMFG-SR\\fsr4";
		// One that doesn't run on this card, as the one for an Arc's matrix units on Intel's graphics without them, leaves it to the next
		for (const std::wstring& file : ForCard(device, shaders == 2u))
			if (api.Load(folder + file, true) && Create(device, first, sizesChange, none))
				return true;
		why = none;
		return false;
	}
	bool Create(ID3D12Device* device, const OptiUpscale& first, bool sizesChange, std::string& why)
	{
		ffxCreateBackendDX12Desc backend{};
		backend.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12;
		backend.device = device;
		made.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
		made.header.pNext = &backend.header;
		made.flags = Flags(first) | (sizesChange ? uint32_t{ FFX_UPSCALE_ENABLE_DYNAMIC_RESOLUTION } : 0u);
		made.maxUpscaleSize = { first.output.width, first.output.height };
		made.maxRenderSize = sizesChange ? made.maxUpscaleSize : FfxApiDimensions2D{ first.renderWidth, first.renderHeight };
		const ffxReturnCode_t r = api.create(&context, &made.header, nullptr);
		made.header.pNext = nullptr;
		if (r != FFX_API_RETURN_OK)
		{
			context = nullptr;
			return Failed("ffxCreateContext", r, why);
		}
		ffxQueryGetProviderVersion version{};
		version.header.type = FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION;
		if (api.query && api.query(&context, &version.header) == FFX_API_RETURN_OK && version.versionName)
			std::snprintf(name, sizeof(name), "FSR %s", version.versionName);
		return true;
	}

	uint32_t Record(const OptiUpscale& u, std::string& why) override
	{
		ffxDispatchDescUpscale d{};
		d.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE;
		d.commandList = u.commandList;
		d.color = Texture(u.color);
		d.depth = Texture(u.depth);
		d.motionVectors = Texture(u.motion);
		if (!(made.flags & FFX_UPSCALE_ENABLE_AUTO_EXPOSURE) && u.exposure.resource)
			d.exposure = Texture(u.exposure);
		d.output = Texture(u.output);
		d.jitterOffset = { u.jitterX, u.jitterY };
		d.motionVectorScale = { u.motionScaleX, u.motionScaleY };
		d.renderSize = { u.renderWidth, u.renderHeight };
		d.upscaleSize = made.maxUpscaleSize;
		d.frameTimeDelta = u.frameTimeMs > 0.0f ? u.frameTimeMs : 16.7f;
		d.preExposure = u.preExposure > 0.0f ? u.preExposure : 1.0f;
		d.reset = (u.flags & OptiUpscale_Reset) != 0u;
		// Near and far the other way round for an inverted depth is FSR's own convention
		const bool inverted = (u.flags & OptiUpscale_InvertedDepth) != 0u;
		d.cameraNear = inverted ? (std::max)(u.cameraNear, u.cameraFar) : (std::min)(u.cameraNear, u.cameraFar);
		d.cameraFar = inverted ? (std::min)(u.cameraNear, u.cameraFar) : (std::max)(u.cameraNear, u.cameraFar);
		d.cameraFovAngleVertical = u.cameraVerticalFov;
		d.viewSpaceToMetersFactor = 1.0f;
		d.flags = (u.flags & OptiUpscale_Hdr) ? 0u : uint32_t{ FFX_UPSCALE_FLAG_NON_LINEAR_COLOR_SRGB };
		const ffxReturnCode_t r = api.dispatch(&context, &d.header);
		return r == FFX_API_RETURN_OK ? OptiUpscaleResult_Evaluated : (Failed("ffxDispatch", r, why), OptiUpscaleResult_Failed);
	}

private:
	static uint32_t Flags(const OptiUpscale& u) noexcept
	{
		uint32_t f = (u.flags & OptiUpscale_Hdr) ? uint32_t{ FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE } : uint32_t{ FFX_UPSCALE_ENABLE_NON_LINEAR_COLORSPACE };
		if (u.flags & OptiUpscale_InvertedDepth)
			f |= FFX_UPSCALE_ENABLE_DEPTH_INVERTED;
		if (u.flags & OptiUpscale_JitteredMV)
			f |= FFX_UPSCALE_ENABLE_MOTION_VECTORS_JITTER_CANCELLATION;
		if ((u.flags & OptiUpscale_AutoExposure) || !u.exposure.resource)
			f |= FFX_UPSCALE_ENABLE_AUTO_EXPOSURE;
		return f;
	}
	// It makes the barriers itself, from the state it is told and back
	static FfxApiResource Texture(const OptiFgTexture& t) noexcept
	{
		const auto state = static_cast<D3D12_RESOURCE_STATES>(t.state);
		constexpr auto kBoth = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
		uint32_t told = FFX_API_RESOURCE_STATE_COMMON;
		if (state & D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
			told = FFX_API_RESOURCE_STATE_UNORDERED_ACCESS;
		else if (state & D3D12_RESOURCE_STATE_RENDER_TARGET)
			told = FFX_API_RESOURCE_STATE_RENDER_TARGET;
		else if (state & D3D12_RESOURCE_STATE_COPY_DEST)
			told = FFX_API_RESOURCE_STATE_COPY_DEST;
		else if ((state & kBoth) == kBoth)
			told = FFX_API_RESOURCE_STATE_PIXEL_COMPUTE_READ;
		else if (state & D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)
			told = FFX_API_RESOURCE_STATE_COMPUTE_READ;
		else if (state & D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE)
			told = FFX_API_RESOURCE_STATE_PIXEL_READ;
		else if (state & D3D12_RESOURCE_STATE_COPY_SOURCE)
			told = FFX_API_RESOURCE_STATE_COPY_SRC;
		return ffxApiGetResourceDX12(static_cast<ID3D12Resource*>(t.resource), told);
	}
	static bool Failed(const char* what, ffxReturnCode_t r, std::string& why)
	{
		char text[64];
		std::snprintf(text, sizeof(text), "%s gave %u", what, r);
		why = text;
		return false;
	}

	Api api;
	ffxContext context = nullptr;
	ffxCreateContextDescUpscale made{};
	char name[48] = "FSR";
};
} // namespace

std::unique_ptr<SrBackend> MakeFsr(ID3D12Device* device, const OptiUpscale& first, const std::wstring& folder, bool sizesChange, std::string& why, uint32_t shaders)
{
	auto made = std::make_unique<Fsr>();
	return made->Open(device, first, folder, sizesChange, (std::min)(shaders, kFsrShaders - 1u), why) ? std::move(made) : nullptr;
}

} // namespace xemfg_standalone
