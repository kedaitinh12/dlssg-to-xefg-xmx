// SPDX-License-Identifier: GPL-3.0-or-later
//
// Super resolution with Intel's libxess.dll. What it is called with is written down here from its documentation (XeSS SDK 2, xess.h and
// xess_d3d12.h), so the SDK isn't needed to build this.

#include "Upscaler.h"

#include <cstddef>
#include <cstdio>
#include <initializer_list>
#include <type_traits>

namespace xemfg_standalone
{
namespace
{
using Handle = struct XessContext*;
struct Size
{
	uint32_t x, y;
};
struct Version
{
	uint16_t major, minor, patch, reserved;
};

enum Quality : int32_t
{
	UltraPerformance = 100, Performance = 101, Balanced = 102, QualityMode = 103, UltraQuality = 104, UltraQualityPlus = 105, AntiAliasing = 106,
};
enum InitFlag : uint32_t
{
	InvertedDepth = 1u << 1, ExposureTexture = 1u << 2, LdrColor = 1u << 6, JitteredMotion = 1u << 7, AutoExposure = 1u << 8,
};

struct InitParams
{
	Size output;
	int32_t quality;
	uint32_t flags;
	uint32_t creationNodes, visibleNodes;
	ID3D12Heap* buffers;
	uint64_t bufferOffset;
	ID3D12Heap* textures;
	uint64_t textureOffset;
	void* pipelines;
};
static_assert(sizeof(InitParams) == 64u && offsetof(InitParams, buffers) == 24u);

struct ExecuteParams
{
	ID3D12Resource* color;
	ID3D12Resource* motion;
	ID3D12Resource* depth;
	ID3D12Resource* exposure;
	ID3D12Resource* responsive;
	ID3D12Resource* output;
	float jitterX, jitterY, exposureScale;
	uint32_t reset, width, height;
	Size colorAt, motionAt, depthAt, responsiveAt, reserved, outputAt;
	ID3D12DescriptorHeap* heap;
	uint32_t heapOffset;
};
static_assert(sizeof(ExecuteParams) == 136u && offsetof(ExecuteParams, jitterX) == 48u && offsetof(ExecuteParams, heap) == 120u);

struct Api
{
	int32_t (*version)(Version*) = nullptr;
	int32_t (*create)(ID3D12Device*, Handle*) = nullptr;
	int32_t (*init)(Handle, const InitParams*) = nullptr;
	int32_t (*execute)(Handle, ID3D12GraphicsCommandList*, const ExecuteParams*) = nullptr;
	int32_t (*destroy)(Handle) = nullptr;
	int32_t (*motionScale)(Handle, float, float) = nullptr;
	int32_t (*inputSize)(Handle, const Size*, int32_t, Size*) = nullptr;
	int32_t (*inputSizes)(Handle, const Size*, int32_t, Size*, Size*, Size*) = nullptr; // the best, the least and the most. From XeSS 1.2 on

	bool Load(const std::wstring& file) noexcept
	{
		// It stays loaded: the driver's part of it may have threads
		const HMODULE dll = LoadLibraryExW(file.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
		const auto get = [&](auto& f, const char* name) {
			f = dll ? reinterpret_cast<std::remove_reference_t<decltype(f)>>(GetProcAddress(dll, name)) : nullptr;
			return f != nullptr;
		};
		get(inputSizes, "xessGetOptimalInputResolution");
		return get(version, "xessGetVersion") && get(create, "xessD3D12CreateContext") && get(init, "xessD3D12Init") && get(execute, "xessD3D12Execute") &&
			get(destroy, "xessDestroyContext") && get(motionScale, "xessSetVelocityScale") && get(inputSize, "xessGetInputResolution");
	}
};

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
		const bool same = u.renderWidth == render.x && u.renderHeight == render.y;
		const bool within = u.renderWidth >= least.x && u.renderHeight >= least.y && u.renderWidth <= most.x && u.renderHeight <= most.y;
		return u.output.width == made.output.x && u.output.height == made.output.y && (same || within) && Flags(u) == made.flags;
	}

	bool Open(ID3D12Device* device, const OptiUpscale& first, const std::wstring& folder, std::string& why)
	{
		if (!api.Load(folder + L"libxess.dll"))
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
		made.flags = Flags(first);
		// The first that takes a picture as large as this one, from the smallest up
		made.quality = AntiAliasing;
		for (const int32_t quality : { UltraPerformance, Performance, Balanced, QualityMode, UltraQuality, UltraQualityPlus })
		{
			Size size{};
			if (api.inputSize(context, &made.output, quality, &size) >= 0 && size.x >= render.x && size.y >= render.y)
			{
				made.quality = quality;
				break;
			}
		}
		// A game may change how much it draws from one picture to the next. Within these it stays the same one
		Size best{};
		if (!api.inputSizes || api.inputSizes(context, &made.output, made.quality, &best, &least, &most) < 0)
			least = most = render;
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
	static uint32_t Flags(const OptiUpscale& u) noexcept
	{
		const bool hdr = (u.flags & OptiUpscale_Hdr) != 0u;
		return ((u.flags & OptiUpscale_InvertedDepth) ? InvertedDepth : 0u) | ((u.flags & OptiUpscale_JitteredMV) ? JitteredMotion : 0u) | (hdr ? 0u : LdrColor) |
			(hdr && (u.flags & OptiUpscale_AutoExposure) ? AutoExposure : hdr && u.exposure.resource ? ExposureTexture : 0u);
	}
	static bool Failed(const char* what, int32_t r, std::string& why)
	{
		char text[96];
		std::snprintf(text, sizeof(text), "%s gave %d%s", what, r, r == -1 ? ", it doesn't run on this graphics card" : r == -2 ? ", the driver is too old for it" : "");
		why = text;
		return false;
	}

	Api api;
	Handle context = nullptr;
	InitParams made{};
	Size render{}, least{}, most{};
	char name[32] = "XeSS";
};
} // namespace

std::unique_ptr<SrBackend> MakeXess(ID3D12Device* device, const OptiUpscale& first, const std::wstring& folder, std::string& why)
{
	auto made = std::make_unique<Xess>();
	return made->Open(device, first, folder, why) ? std::move(made) : nullptr;
}

} // namespace xemfg_standalone
