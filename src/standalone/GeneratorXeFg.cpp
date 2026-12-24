// SPDX-License-Identifier: GPL-3.0-or-later
//
// The standalone host's frames, made by this mod itself: it calls the exports that stand in for nvngx_dlssg.dll the way Streamline does.
// So everything the DLSS-G route has works here too, and there is one place where XeFG is run.

#include "Generator.h"

#include "../FrameGenerator.h"
#include "../NGX.h"
#include "../XeFG.h"

#include <cstdio>
#include <string>
#include <unordered_map>

extern "C" __declspec(dllexport) NGXResult NVSDK_NGX_D3D12_CreateFeature(ID3D12GraphicsCommandList*, uint32_t, NGXParameter*, NGXHandle**);
extern "C" __declspec(dllexport) NGXResult NVSDK_NGX_D3D12_ReleaseFeature(NGXHandle*);
extern "C" __declspec(dllexport) NGXResult NVSDK_NGX_D3D12_EvaluateFeature(ID3D12GraphicsCommandList*, const NGXHandle*, NGXParameter*, void*);

namespace xemfg_standalone
{
namespace
{
class Parameters final : public NGXParameter
{
public:
	void Set(const char* name, unsigned long long v) override { Number(name, static_cast<double>(v), v); }
	void Set(const char* name, float v) override { Number(name, v, static_cast<unsigned long long>(static_cast<long long>(v))); }
	void Set(const char* name, double v) override { Number(name, v, static_cast<unsigned long long>(static_cast<long long>(v))); }
	void Set(const char* name, unsigned int v) override { Number(name, v, v); }
	void Set(const char* name, int v) override { Number(name, v, static_cast<unsigned long long>(static_cast<long long>(v))); }
	void Set(const char* name, ID3D11Resource* v) override { Pointer(name, v); }
	void Set(const char* name, ID3D12Resource* v) override { Pointer(name, v); }
	void Set(const char* name, void* v) override { Pointer(name, v); }

	NGXResult Get(const char* name, unsigned long long* v) const override { return Whole(name, v); }
	NGXResult Get(const char* name, float* v) const override { return Real(name, v); }
	NGXResult Get(const char* name, double* v) const override { return Real(name, v); }
	NGXResult Get(const char* name, unsigned int* v) const override { return Whole(name, v); }
	NGXResult Get(const char* name, int* v) const override { return Whole(name, v); }
	NGXResult Get(const char* name, ID3D11Resource** v) const override { return Object(name, v); }
	NGXResult Get(const char* name, ID3D12Resource** v) const override { return Object(name, v); }
	NGXResult Get(const char* name, void** v) const override { return Object(name, v); }
	void Reset() override { values.clear(); }

private:
	struct Value
	{
		double real = 0.0;
		unsigned long long whole = 0u;
		void* object = nullptr;
		bool isObject = false;
	};
	void Number(const char* name, double real, unsigned long long whole) { values[name] = { real, whole, nullptr, false }; }
	void Pointer(const char* name, void* p) { values[name] = { 0.0, 0u, p, true }; }
	const Value* Find(const char* name) const
	{
		const auto it = values.find(name);
		return it == values.end() ? nullptr : &it->second;
	}
	template <class T> NGXResult Whole(const char* name, T* v) const
	{
		const Value* x = Find(name);
		if (!x || x->isObject)
			return NGX_FAIL_INVALID_PARAMETER;
		*v = static_cast<T>(x->whole);
		return NGX_SUCCESS;
	}
	template <class T> NGXResult Real(const char* name, T* v) const
	{
		const Value* x = Find(name);
		if (!x || x->isObject)
			return NGX_FAIL_INVALID_PARAMETER;
		*v = static_cast<T>(x->real);
		return NGX_SUCCESS;
	}
	template <class T> NGXResult Object(const char* name, T** v) const
	{
		const Value* x = Find(name);
		if (!x || !x->isObject)
			return NGX_FAIL_INVALID_PARAMETER;
		*v = static_cast<T*>(x->object);
		return NGX_SUCCESS;
	}
	std::unordered_map<std::string, Value> values;
};

class XeFgGenerator final : public Generator
{
public:
	~XeFgGenerator() override { Destroy(); }
	const char* Name() const noexcept override { return "XeFG"; }

	bool Create(ID3D12GraphicsCommandList* list, uint32_t width, uint32_t height, std::string& error) override
	{
		params.Reset();
		params.Set("Width", width);
		params.Set("Height", height);
		const NGXResult r = NVSDK_NGX_D3D12_CreateFeature(list, NGX_FEATURE_FRAME_GENERATION, &params, &feature);
		if (r != NGX_SUCCESS || !feature)
		{
			char text[128];
			std::snprintf(text, sizeof(text), "CreateFeature gave 0x%08x. libxess_fg.dll has to be next to the mod's dll", r);
			error = text;
			feature = nullptr;
			return false;
		}
		return true;
	}

	void Destroy() noexcept override
	{
		if (feature)
			NVSDK_NGX_D3D12_ReleaseFeature(feature);
		feature = nullptr;
	}

	const char* OnlyEvenSteps() noexcept override
	{
		if (!feature || !XeFG::SupportsInterpolationTime())
			return "this libxess_fg.dll only makes frames in even steps";
		// The bridge makes a picture's frames in one go, in even steps. With a share the frame generator goes past it, to XeFG's own shaders,
		// which take longer on these cards than the bridge does
		return FrameGenerator::OnWmmaBridge() ? "the WMMA route through Vulkan only makes frames in even steps" : nullptr;
	}

	bool Make(ID3D12GraphicsCommandList* list, const GeneratorInputs& in, ID3D12Resource* frame, uint32_t index, uint32_t count, float share) override
	{
		if (!feature)
			return false;
		if (index == 1u)
		{
			params.Reset();
			params.Set("DLSSG.Backbuffer", in.picture);
			params.Set("DLSSG.MVecs", in.motion);
			params.Set("DLSSG.Depth", in.depth);
			// The vectors are in the picture's pixels, XeFG wants them in those of their own texture
			params.Set("DLSSG.MvecScaleX", static_cast<float>(in.motionWidth) / static_cast<float>(in.width));
			params.Set("DLSSG.MvecScaleY", static_cast<float>(in.motionHeight) / static_cast<float>(in.height));
			params.Set("DLSSG.DepthInverted", 1u);
			params.Set("DLSSG.CameraMotionIncluded", 1u);
			params.Set("DLSSG.EnableInterp", 1u);
			params.Set("DLSSG.Reset", in.restart ? 1u : 0u);
			params.Set("DLSSG.MultiFrameCount", count);
			// A camera that stands still: the motion has all of it
			params.Set("DLSSG.CameraNear", in.nearPlane);
			params.Set("DLSSG.CameraFar", in.farPlane);
			params.Set("DLSSG.CameraFOV", in.verticalFov);
			params.Set("DLSSG.CameraAspectRatio", static_cast<float>(in.width) / static_cast<float>(in.height));
			const char* const axes[4] = { "Pos", "Up", "Right", "Fwd" };
			const float vectors[4][3] = { { 0, 0, 0 }, { 0, 1, 0 }, { 1, 0, 0 }, { 0, 0, 1 } };
			for (int a = 0; a < 4; ++a)
				for (int c = 0; c < 3; ++c)
					params.Set((std::string("DLSSG.Camera") + axes[a] + "XYZ"[c]).c_str(), vectors[a][c]);
		}
		if (share > 0.0f)
			params.Set("DLSSG.InterpolationTime", share);
		params.Set("DLSSG.MultiFrameIndex", index);
		params.Set("DLSSG.OutputInterpolated", frame);
		return NVSDK_NGX_D3D12_EvaluateFeature(list, feature, &params, nullptr) == NGX_SUCCESS;
	}

private:
	Parameters params;
	NGXHandle* feature = nullptr;
};
} // namespace

std::unique_ptr<Generator> MakeXeFgGenerator() { return std::make_unique<XeFgGenerator>(); }

} // namespace xemfg_standalone
