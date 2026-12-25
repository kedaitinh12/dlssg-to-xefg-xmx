// SPDX-License-Identifier: GPL-3.0-or-later
//
// Super resolution with Intel's libxess.dll, and libxess_dx11.dll on their own graphics cards in Direct3D 11. What they are called with is written
// down here from their documentation (XeSS SDK 2, xess.h, xess_d3d12.h and xess_d3d11.h), so the SDK isn't needed to build this.

#include "UpscalerXess.h"

#include <cstdio>
#include <initializer_list>
#include <type_traits>

namespace xemfg_standalone
{
namespace
{
using namespace xess;

template <class Device, class Init, class Execute>
bool Load(xess::Api<Device, Init, Execute>& api, const std::wstring& file, const char* createName, const char* initName, const char* executeName) noexcept
{
	// It stays loaded: the driver's part of it may have threads
	const HMODULE dll = LoadLibraryExW(file.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
	const auto get = [&](auto& f, const char* name) {
		f = dll ? reinterpret_cast<std::remove_reference_t<decltype(f)>>(GetProcAddress(dll, name)) : nullptr;
		return f != nullptr;
	};
	get(api.inputSizes, "xessGetOptimalInputResolution");
	return get(api.version, "xessGetVersion") && get(api.create, createName) && get(api.init, initName) && get(api.execute, executeName) && get(api.destroy, "xessDestroyContext") &&
		get(api.motionScale, "xessSetVelocityScale") && get(api.inputSize, "xessGetInputResolution");
}

// The first quality that takes a picture as large as this one, from the smallest up. A game may change how much it draws from one picture to the
// next: within `least` and `most` it stays the same one
template <class Api>
int32_t QualityOf(const Api& api, Handle context, const Size& output, const Size& render, Size& least, Size& most) noexcept
{
	int32_t found = AntiAliasing;
	for (const int32_t quality : { UltraPerformance, Performance, Balanced, QualityMode, UltraQuality, UltraQualityPlus })
	{
		Size size{};
		if (api.inputSize(context, &output, quality, &size) >= 0 && size.x >= render.x && size.y >= render.y)
		{
			found = quality;
			break;
		}
	}
	Size best{};
	if (!api.inputSizes || api.inputSizes(context, &output, found, &best, &least, &most) < 0)
		least = most = render;
	return found;
}

bool Failed(const char* what, int32_t r, std::string& why)
{
	char text[96];
	std::snprintf(text, sizeof(text), "%s gave %d%s", what, r, r == -1 ? ", it doesn't run on this graphics card" : r == -2 ? ", the driver is too old for it" : "");
	why = text;
	return false;
}

uint32_t FlagsOf(const OptiUpscale& u, bool exposed) noexcept
{
	const bool hdr = (u.flags & OptiUpscale_Hdr) != 0u;
	return ((u.flags & OptiUpscale_InvertedDepth) ? InvertedDepth : 0u) | ((u.flags & OptiUpscale_JitteredMV) ? JitteredMotion : 0u) | (hdr ? 0u : LdrColor) |
		(hdr && (u.flags & OptiUpscale_AutoExposure) ? AutoExposure : hdr && exposed ? ExposureTexture : 0u);
}

bool Takes(const OptiUpscale& u, const Size& output, const Size& render, const Size& least, const Size& most) noexcept
{
	const bool same = u.renderWidth == render.x && u.renderHeight == render.y;
	const bool within = u.renderWidth >= least.x && u.renderHeight >= least.y && u.renderWidth <= most.x && u.renderHeight <= most.y;
	return u.output.width == output.x && u.output.height == output.y && (same || within);
}

class Xess final : public SrBackend
{
public:
	~Xess() override
	{
		if (context)
			api.destroy(context);
	}
	const char* Name() const noexcept override { return name; }
	bool Fits(const OptiUpscale& u) const noexcept override
	{
		return Takes(u, made.output, render, least, most) && FlagsOf(u, u.exposure.resource != nullptr) == made.flags;
	}

	bool Open(ID3D12Device* device, const OptiUpscale& first, const std::wstring& folder, std::string& why)
	{
		if (!Load(api, folder + L"libxess.dll", "xessD3D12CreateContext", "xessD3D12Init", "xessD3D12Execute"))
		{
			why = "libxess.dll isn't in the folder XeMFG-SR";
			return false;
		}
		Version v{};
		api.version(&v);
		std::snprintf(name, sizeof(name), "XeSS %u.%u.%u", v.major, v.minor, v.patch);
		int32_t r = api.create(device, &context);
		if (r < 0)
			return Failed("xessD3D12CreateContext", r, why);
		render = { first.renderWidth, first.renderHeight };
		made.output = { first.output.width, first.output.height };
		made.flags = FlagsOf(first, first.exposure.resource != nullptr);
		made.quality = QualityOf(api, context, made.output, render, least, most);
		r = api.init(context, &made);
		return r >= 0 || Failed("xessD3D12Init", r, why);
	}

	uint32_t Record(const OptiUpscale& u, std::string& why) override
	{
		auto* const list = static_cast<ID3D12GraphicsCommandList*>(u.commandList);
		Borrowed borrowed;
		constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
		ExecuteParams p{};
		p.color = borrowed.Take(u.color, kRead);
		p.depth = borrowed.Take(u.depth, kRead);
		p.motion = borrowed.Take(u.motion, kRead);
		p.exposure = (made.flags & ExposureTexture) != 0u ? borrowed.Take(u.exposure, kRead) : nullptr;
		p.output = borrowed.Take(u.output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		p.jitterX = u.jitterX;
		p.jitterY = u.jitterY;
		p.exposureScale = 1.0f;
		p.reset = (u.flags & OptiUpscale_Reset) != 0u;
		p.width = u.renderWidth;
		p.height = u.renderHeight;
		api.motionScale(context, u.motionScaleX, u.motionScaleY);
		borrowed.Begin(list);
		const int32_t r = api.execute(context, list, &p);
		borrowed.End(list);
		return r >= 0 ? OptiUpscaleResult_Evaluated : (Failed("xessD3D12Execute", r, why), OptiUpscaleResult_Failed);
	}

private:
	Api12 api;
	Handle context = nullptr;
	InitParams made{};
	Size render{}, least{}, most{};
	char name[32] = "XeSS";
};

class Xess11 final : public SrBackend11
{
public:
	~Xess11() override
	{
		if (context)
			api.destroy(context);
	}
	const char* Name() const noexcept override { return name; }
	bool Fits(const OptiUpscale& u, bool exposed) const noexcept override
	{
		return Takes(u, made.output, render, least, most) && FlagsOf(u, exposed) == made.flags;
	}

	bool Open(ID3D11Device* device, const OptiUpscale& first, bool exposed, const Api11& calls, std::string& why)
	{
		api = calls;
		Version v{};
		api.version(&v);
		std::snprintf(name, sizeof(name), "XeSS %u.%u.%u in Direct3D 11", v.major, v.minor, v.patch);
		int32_t r = api.create(device, &context);
		if (r < 0)
			return Failed("xessD3D11CreateContext", r, why);
		render = { first.renderWidth, first.renderHeight };
		made.output = { first.output.width, first.output.height };
		made.flags = FlagsOf(first, exposed);
		made.quality = QualityOf(api, context, made.output, render, least, most);
		r = api.init(context, &made);
		return r >= 0 || Failed("xessD3D11Init", r, why);
	}

	bool Run(const OptiUpscale& u, const Textures11& t, std::string& why) override
	{
		ExecuteParams11 p{};
		p.color = t.color;
		p.depth = t.depth;
		p.motion = t.motion;
		p.exposure = (made.flags & ExposureTexture) != 0u ? t.exposure : nullptr;
		p.output = t.output;
		p.jitterX = u.jitterX;
		p.jitterY = u.jitterY;
		p.exposureScale = 1.0f;
		p.reset = (u.flags & OptiUpscale_Reset) != 0u;
		p.width = u.renderWidth;
		p.height = u.renderHeight;
		api.motionScale(context, u.motionScaleX, u.motionScaleY);
		const int32_t r = api.execute(context, &p);
		return r >= 0 || Failed("xessD3D11Execute", r, why);
	}

private:
	Api11 api;
	Handle context = nullptr;
	InitParams11 made{};
	Size render{}, least{}, most{};
	char name[48] = "XeSS";
};
} // namespace

std::unique_ptr<SrBackend> MakeXess(ID3D12Device* device, const OptiUpscale& first, const std::wstring& folder, std::string& why)
{
	auto made = std::make_unique<Xess>();
	return made->Open(device, first, folder, why) ? std::move(made) : nullptr;
}

std::unique_ptr<SrBackend11> MakeXess11(ID3D11Device* device, const OptiUpscale& first, bool exposed, const Api11& api, std::string& why)
{
	auto made = std::make_unique<Xess11>();
	return made->Open(device, first, exposed, api, why) ? std::move(made) : nullptr;
}

std::unique_ptr<SrBackend11> MakeXess11(ID3D11Device* device, const OptiUpscale& first, bool exposed, const std::wstring& folder, std::string& why)
{
	Api11 api;
	if (Load(api, folder + L"libxess_dx11.dll", "xessD3D11CreateContext", "xessD3D11Init", "xessD3D11Execute"))
		return MakeXess11(device, first, exposed, api, why);
	why = "libxess_dx11.dll isn't in the folder XeMFG-SR";
	return nullptr;
}

} // namespace xemfg_standalone
