// SPDX-License-Identifier: GPL-3.0-or-later
//
// What the bridge calls was read in its ngx.cpp at commit 7b2adea: Init_Ext, AllocateParameters, CreateFeature, EvaluateFeature and ReleaseFeature
// of NVSDK_NGX_D3D11_* or NVSDK_NGX_D3D12_*, on Unity's render thread. It turns itself off for the rest of the game when a call to evaluate fails.
#include "UnityBridge.h"

#include "Hooks.h"
#include "Scene.h"
#include "SceneParts.h"
#include "../NgxParameters.h"

#include "optiscaler_host.h"

#include "XemfgUnityTake.h"

#include <d3d11_4.h>
#include <intrin.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cwchar>
#include <memory>
#include <mutex>
#include <unordered_map>

using Microsoft::WRL::ComPtr;

namespace xemfg_standalone
{
namespace
{
constexpr uint32_t kSuperSampling = 1u;
constexpr int32_t kHdr = 1, kMotionAtRenderSize = 2, kJitteredMotion = 4, kInvertedDepth = 8, kAutoExposure = 64; // DLSS.Feature.Create.Flags
constexpr uint32_t kTurns = 4u; // what the graphics card may still be at

// ---- A Direct3D 11 game's textures, for Direct3D 12 -------------------------------------------------------------------------------------

// What a copy of it is made as. The values of an sRGB texture are taken as they are, in the picture and in what comes out
DXGI_FORMAT Plain(DXGI_FORMAT f) noexcept
{
	switch (f)
	{
	case DXGI_FORMAT_R8G8B8A8_TYPELESS:
	case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: return DXGI_FORMAT_R8G8B8A8_UNORM;
	case DXGI_FORMAT_B8G8R8A8_TYPELESS:
	case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: return DXGI_FORMAT_B8G8R8A8_UNORM;
	case DXGI_FORMAT_B8G8R8X8_TYPELESS:
	case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB: return DXGI_FORMAT_B8G8R8X8_UNORM;
	case DXGI_FORMAT_R10G10B10A2_TYPELESS: return DXGI_FORMAT_R10G10B10A2_UNORM;
	case DXGI_FORMAT_R16G16B16A16_TYPELESS: return DXGI_FORMAT_R16G16B16A16_FLOAT;
	case DXGI_FORMAT_R32G32B32A32_TYPELESS: return DXGI_FORMAT_R32G32B32A32_FLOAT;
	case DXGI_FORMAT_R32G32_TYPELESS: return DXGI_FORMAT_R32G32_FLOAT;
	case DXGI_FORMAT_R16G16_TYPELESS: return DXGI_FORMAT_R16G16_FLOAT;
	case DXGI_FORMAT_R32_TYPELESS: return DXGI_FORMAT_R32_FLOAT;
	default: return f;
	}
}
// And what depth or motion vectors are read as
DXGI_FORMAT Read(DXGI_FORMAT f) noexcept
{
	switch (f)
	{
	case DXGI_FORMAT_R32G8X24_TYPELESS:
	case DXGI_FORMAT_D32_FLOAT_S8X24_UINT: return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
	case DXGI_FORMAT_D32_FLOAT: return DXGI_FORMAT_R32_FLOAT;
	case DXGI_FORMAT_R24G8_TYPELESS:
	case DXGI_FORMAT_D24_UNORM_S8_UINT: return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
	case DXGI_FORMAT_R16_TYPELESS:
	case DXGI_FORMAT_D16_UNORM: return DXGI_FORMAT_R16_UNORM;
	default: return Plain(f);
	}
}

// Direct3D 12 on the game's graphics card, for the upscalers. The same for all of the game's cameras
struct Beside
{
	ComPtr<ID3D11Device5> device11;
	ComPtr<ID3D11DeviceContext4> context;
	ComPtr<ID3DDeviceContextState> state; // of our own, so that the game's is as it was behind us
	ComPtr<ID3D11ComputeShader> take;
	ComPtr<ID3D11Buffer> constants;
	ComPtr<ID3D12Device> device;
	ComPtr<ID3D12CommandQueue> queue;
	ComPtr<ID3D12CommandAllocator> allocators[kTurns];
	ComPtr<ID3D12GraphicsCommandList> list;
	ComPtr<ID3D12Fence> fence; // up by two for a call: the game's textures are there, and the picture is
	ComPtr<ID3D11Fence> fence11;
	uint64_t value = 0u, used[kTurns]{}, count = 0u;

	bool Open(ID3D11Device* game) noexcept
	{
		ComPtr<IDXGIDevice> dx;
		ComPtr<IDXGIAdapter> adapter;
		ComPtr<ID3D11DeviceContext> immediate;
		game->GetImmediateContext(&immediate);
		HRESULT hr = game->QueryInterface(IID_PPV_ARGS(&device11));
		if (SUCCEEDED(hr)) hr = immediate.As(&context);
		if (SUCCEEDED(hr)) hr = game->QueryInterface(IID_PPV_ARGS(&dx));
		if (SUCCEEDED(hr)) hr = dx->GetAdapter(&adapter);
		if (DXGI_ADAPTER_DESC is{}; SUCCEEDED(hr) && SUCCEEDED(adapter->GetDesc(&is)))
			intel = is.VendorId == 0x8086u;
		const CreateDeviceFn create = PlainCreateDevice();
		if (SUCCEEDED(hr)) hr = create ? create(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)) : E_NOINTERFACE;
		D3D12_COMMAND_QUEUE_DESC q{};
		q.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
		if (SUCCEEDED(hr)) hr = device->CreateCommandQueue(&q, IID_PPV_ARGS(&queue));
		for (auto& a : allocators)
			if (SUCCEEDED(hr)) hr = device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&a));
		if (SUCCEEDED(hr)) hr = device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocators[0].Get(), nullptr, IID_PPV_ARGS(&list));
		if (SUCCEEDED(hr)) hr = list->Close();
		if (SUCCEEDED(hr)) hr = device->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&fence));
		HANDLE handle = nullptr;
		if (SUCCEEDED(hr)) hr = device->CreateSharedHandle(fence.Get(), nullptr, GENERIC_ALL, nullptr, &handle);
		if (SUCCEEDED(hr)) hr = device11->OpenSharedFence(handle, IID_PPV_ARGS(&fence11));
		if (handle)
			CloseHandle(handle);
		const D3D_FEATURE_LEVEL level = game->GetFeatureLevel();
		if (SUCCEEDED(hr)) hr = device11->CreateDeviceContextState(0, &level, 1, D3D11_SDK_VERSION, __uuidof(ID3D11Device1), nullptr, &state);
		if (SUCCEEDED(hr)) hr = device11->CreateComputeShader(g_XemfgUnityTake, sizeof(g_XemfgUnityTake), nullptr, &take);
		const D3D11_BUFFER_DESC b{ 16u, D3D11_USAGE_DEFAULT, D3D11_BIND_CONSTANT_BUFFER, 0u, 0u, 0u };
		if (SUCCEEDED(hr)) hr = device11->CreateBuffer(&b, nullptr, &constants);
		if (FAILED(hr))
		{
			FrontLog("Unity bridge: no Direct3D 12 beside the game's Direct3D 11 (0x%08lx)", static_cast<unsigned long>(hr));
			return false;
		}
		queue->SetName(L"XeMFG standalone, Unity");
		return true;
	}
	void Finish() noexcept { WaitFor(fence.Get(), value, 2000u); }
	bool intel = false;
};

struct Crossing // a texture of both
{
	ComPtr<ID3D12Resource> twelve;
	ComPtr<ID3D11Texture2D> eleven;
	uint32_t width = 0u, height = 0u;
	DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;

	bool Fit(Beside& beside, uint32_t w, uint32_t h, DXGI_FORMAT f, bool written) noexcept
	{
		if (twelve && width == w && height == h && format == f)
			return true;
		beside.Finish(); // the graphics card may still be at the last one
		*this = {};
		HRESULT hr = S_OK;
		// Direct3D 11 opens only a render target, a texture that shaders write without being one is E_INVALIDARG
		twelve = SharedTexture(beside.device.Get(), w, h, f,
			D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | (written ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE), hr);
		HANDLE handle = nullptr;
		if (SUCCEEDED(hr)) hr = beside.device->CreateSharedHandle(twelve.Get(), nullptr, GENERIC_ALL, nullptr, &handle);
		if (SUCCEEDED(hr)) hr = beside.device11->OpenSharedResource1(handle, IID_PPV_ARGS(&eleven));
		if (handle)
			CloseHandle(handle);
		if (FAILED(hr))
		{
			FrontLog("Unity bridge: a texture of %ux%u in format %u for both: 0x%08lx", w, h, static_cast<unsigned>(f), static_cast<unsigned long>(hr));
			*this = {};
			return false;
		}
		width = w;
		height = h;
		format = f;
		return true;
	}
	OptiFgTexture Given(uint32_t w, uint32_t h) const noexcept { return { twelve.Get(), D3D12_RESOURCE_STATE_COMMON, w, h }; }
};

// ---- What the bridge has made -----------------------------------------------------------------------------------------------------------

struct Feature // one for each of the game's cameras
{
	NGXHandle handle{};
	int32_t flags = 0;
	uint32_t width = 0u, height = 0u;
	Upscaler upscaler;
	Crossing color, depth, motion, exposure, output;
	double at = 0.0; // of the last call
	uint64_t calls = 0u;
	std::unique_ptr<SrBackend11> eleven; // XeSS in the game's Direct3D 11
	bool tried = false;                  // and whether it is worth another try
};

struct Call
{
	uint32_t left = 0u, top = 0u, width = 0u, height = 0u; // of the picture, in its texture
	float jitter[2]{}, scale[2]{}, preExposure = 1.0f, nearPlane = 0.0f, farPlane = 0.0f, fov = 0.0f, ms = 0.0f;
	bool reset = false;
};

std::mutex gMutex; // the calls, which all come on one thread, against the menu's line
struct
{
	ComPtr<ID3D12Device> device; // the game's
	std::unique_ptr<Beside> beside;
	std::unordered_map<const NGXHandle*, std::unique_ptr<Feature>> features;
	Sr sr = Sr::Off;
	uint32_t preset = 0u, sharpness = 0u;
	SrExtras extras;
	double askedAt = 0.0;
	std::string says;
}& gState = *new std::remove_reference_t<decltype(gState)>; // the process may end in a call
std::atomic<bool> gCalls{ false };
std::mutex gHudlessMutex;
Hudless& gHudless = *new Hudless;

void AskSettings() noexcept
{
	const double now = Milliseconds();
	if (gState.askedAt != 0.0 && now - gState.askedAt < 1000.0)
		return;
	gState.askedAt = now;
	// Off would turn the bridge off for the rest of the game, so that one counts at the next start
	if (const Sr wanted = WantedSr(); wanted != Sr::Off)
		gState.sr = wanted;
	gState.preset = WantedPreset();
	gState.sharpness = WantedSharpness();
	gState.extras = WantedExtras();
	for (auto& [handle, f] : gState.features)
		f->upscaler.Select(gState.sr, gState.preset, gState.sharpness, gState.extras);
}

Call ReadCall(const NGXParameter& p) noexcept
{
	Call c{};
	c.left = p.GetOr("DLSS.Input.Color.Subrect.Base.X", 0u);
	c.top = p.GetOr("DLSS.Input.Color.Subrect.Base.Y", 0u);
	c.width = p.GetOr("DLSS.Render.Subrect.Dimensions.Width", 0u);
	c.height = p.GetOr("DLSS.Render.Subrect.Dimensions.Height", 0u);
	c.jitter[0] = p.GetOr("Jitter.Offset.X", 0.0f);
	c.jitter[1] = p.GetOr("Jitter.Offset.Y", 0.0f);
	c.scale[0] = p.GetOr("MV.Scale.X", 1.0f);
	c.scale[1] = p.GetOr("MV.Scale.Y", 1.0f);
	c.preExposure = p.GetOr("DLSS.Pre.Exposure", 1.0f);
	const float one = p.GetOr("FSR.cameraNear", 0.0f), other = p.GetOr("FSR.cameraFar", 0.0f); // the other way round for an inverted depth
	c.nearPlane = (std::min)(one, other);
	c.farPlane = (std::max)(one, other);
	c.fov = p.GetOr("FSR.cameraFovAngleVertical", 0.0f);
	c.ms = p.GetOr("FrameTimeDeltaInMsec", 0.0f);
	c.reset = p.GetOr("Reset", 0) != 0;
	if (!(c.preExposure > 0.0f) || !std::isfinite(c.preExposure))
		c.preExposure = 1.0f;
	if (!(c.nearPlane > 0.0f) || !(c.farPlane > c.nearPlane) || !std::isfinite(c.farPlane))
	{
		c.nearPlane = 0.1f; // the bridge has no camera for some of Unity's ways
		c.farPlane = 1000.0f;
	}
	if (!(c.fov > 0.05f && c.fov < 3.0f))
		c.fov = 1.0f;
	return c;
}

OptiUpscale Ask(const Feature& f, const Call& c, ID3D12GraphicsCommandList* list, bool exposure) noexcept
{
	OptiUpscale u{};
	u.size = sizeof(u);
	u.flags = (c.reset || f.calls == 0u ? OptiUpscale_Reset : 0u) | ((f.flags & kInvertedDepth) ? OptiUpscale_InvertedDepth : 0u) |
		((f.flags & kJitteredMotion) ? OptiUpscale_JitteredMV : 0u) | ((f.flags & kHdr) ? OptiUpscale_Hdr : 0u) |
		((f.flags & kAutoExposure) || !exposure ? OptiUpscale_AutoExposure : 0u);
	u.commandList = list;
	u.renderWidth = c.width;
	u.renderHeight = c.height;
	u.quality = c.width == f.width ? OptiUpscaleQuality_Native : OptiUpscaleQuality_Quality;
	u.motionScaleX = c.scale[0];
	u.motionScaleY = c.scale[1];
	u.jitterX = c.jitter[0];
	u.jitterY = c.jitter[1];
	u.preExposure = c.preExposure;
	u.cameraNear = c.nearPlane;
	u.cameraFar = c.farPlane;
	u.cameraVerticalFov = c.fov;
	u.frameTimeMs = c.ms;
	return u;
}

NGXResult Refuse(const char* why) noexcept
{
	static const char* said = nullptr;
	if (said != why)
		FrontLog("Unity bridge: %s. The game goes on with its own", why);
	said = why;
	gState.says = why;
	return NGX_FAIL_INVALID_PARAMETER;
}

bool Upscaled(Feature& f, const OptiUpscale& u, const Call& c) noexcept
{
	OptiUpscaleInfo info{};
	info.size = sizeof(info);
	const bool ok = Upscaler::Upscale(&f.upscaler, &u, &info) == OptiUpscaleResult_Evaluated;
	char text[160];
	std::snprintf(text, sizeof(text), "%s, called by UnityUpscalerBridge: %ux%u to %ux%u", info.upscaler, c.width, c.height, f.width, f.height);
	gState.says = ok ? text : info.why;
	if (!ok)
		FrontLog("Unity bridge: %s: %s", info.upscaler, info.why);
	return ok;
}

// The camera that fills the most of the screen is the one that the frames are made for: a mirror or a portrait has a call of its own
bool Largest(const Feature& f) noexcept
{
	const double now = Milliseconds();
	for (const auto& [handle, other] : gState.features)
		if (other.get() != &f && now - other->at < 500.0 && uint64_t{ other->width } * other->height > uint64_t{ f.width } * f.height)
			return false;
	return true;
}

void KeepHudless(const NGXParameter& p, bool twelve)
{
	IUnknown* texture = nullptr;
	if (twelve)
		texture = p.GetOr<ID3D12Resource*>("Opti.Hudless", nullptr);
	else
		texture = p.GetOr<ID3D11Resource*>("Opti.Hudless", nullptr);
	std::scoped_lock lock(gHudlessMutex);
	gHudless.texture = texture;
	gHudless.state = p.GetOr("Opti.Hudless.State", 0u);
	gHudless.bottomUp = p.GetOr("Opti.Hudless.Flip", 0u) != 0u;
}

// What both have to have. Null: go on
const char* Wrong(const Feature& f, const Call& c, uint64_t motionWidth, uint32_t motionHeight) noexcept
{
	if (c.width == 0u || c.height == 0u || c.width > f.width || c.height > f.height)
		return "the call has no size, or one over the output's";
	if (!(f.flags & kMotionAtRenderSize) && (c.width != f.width || c.height != f.height))
		return "the motion vectors aren't of the picture's size";
	return motionWidth < c.width || motionHeight < c.height ? "the motion vectors are smaller than the picture" : nullptr;
}

NGXResult Evaluate12(ID3D12GraphicsCommandList* list, Feature& f, const NGXParameter& p)
{
	auto* const color = p.GetOr<ID3D12Resource*>("Color", nullptr);
	auto* const depth = p.GetOr<ID3D12Resource*>("Depth", nullptr);
	auto* const motion = p.GetOr<ID3D12Resource*>("MotionVectors", nullptr);
	auto* const output = p.GetOr<ID3D12Resource*>("Output", nullptr);
	auto* const exposure = p.GetOr<ID3D12Resource*>("ExposureTexture", nullptr);
	if (!list || !color || !depth || !motion || !output)
		return Refuse("a texture is missing in the call");
	const Call c = ReadCall(p);
	if (const char* const wrong = Wrong(f, c, motion->GetDesc().Width, motion->GetDesc().Height))
		return Refuse(wrong);
	if (c.left != 0u || c.top != 0u)
		return Refuse("the picture isn't in the corner of its texture");
	constexpr uint32_t kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
	OptiUpscale u = Ask(f, c, list, exposure != nullptr);
	u.color = { color, kRead, c.width, c.height };
	u.depth = { depth, kRead, c.width, c.height };
	u.motion = { motion, kRead, c.width, c.height };
	if (exposure)
		u.exposure = { exposure, kRead, 1u, 1u };
	u.output = { output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, f.width, f.height };
	f.at = Milliseconds();
	if (Largest(f))
	{
		// The block that the bridge has is for all of its cameras, so what it says of this one's feature is what the last one was made with
		NgxParameters own;
		own.Set("Color", color);
		own.Set("Depth", depth);
		own.Set("MotionVectors", motion);
		own.Set("Output", output);
		own.Set("DLSS.Feature.Create.Flags", f.flags | kMotionAtRenderSize);
		own.Set("DLSS.Render.Subrect.Dimensions.Width", c.width);
		own.Set("DLSS.Render.Subrect.Dimensions.Height", c.height);
		own.Set("OutWidth", f.width);
		own.Set("OutHeight", f.height);
		own.Set("MV.Scale.X", c.scale[0]);
		own.Set("MV.Scale.Y", c.scale[1]);
		own.Set("Jitter.Offset.X", c.jitter[0]);
		own.Set("Jitter.Offset.Y", c.jitter[1]);
		own.Set("Reset", c.reset ? 1 : 0);
		SceneCalled(list, own);
		KeepHudless(p, true);
	}
	if (!Upscaled(f, u, c))
		return NGX_FAIL;
	++f.calls;
	return NGX_SUCCESS;
}

bool Describe(ID3D11Resource* r, ComPtr<ID3D11Texture2D>& texture, D3D11_TEXTURE2D_DESC& d) noexcept
{
	if (!r || FAILED(r->QueryInterface(IID_PPV_ARGS(&texture))))
		return false;
	texture->GetDesc(&d);
	return d.SampleDesc.Count == 1u;
}

// XeSS in the game's own Direct3D 11, if this is Intel's graphics card and their dll for it is there. What sharpens and steadies it is in Direct3D 12
#ifdef _WIN64
bool In11(const Beside& b, Feature& f, const OptiUpscale& u, bool exposed)
{
	if (gState.sr != Sr::Xess || gState.sharpness != 0u || gState.extras.Any() || !b.intel)
		return false;
	if (f.eleven && f.eleven->Fits(u, exposed))
		return true;
	if (!f.eleven && f.tried)
		return false;
	f.tried = true;
	std::string why;
	f.eleven = MakeXess11(b.device11.Get(), u, exposed, Front::Get().Folder() + L"XeMFG-SR\\", why);
	if (!f.eleven)
		FrontLog("Unity bridge: XeSS goes through Direct3D 12: %s", why.c_str());
	return f.eleven != nullptr;
}
#else
bool In11(const Beside&, Feature&, const OptiUpscale&, bool) { return false; }
#endif

NGXResult Evaluate11(ID3D11DeviceContext* context, Feature& f, const NGXParameter& p)
{
	Beside& b = *gState.beside;
	ComPtr<ID3D11Texture2D> color, depth, motion, output, exposure;
	D3D11_TEXTURE2D_DESC colorIs{}, depthIs{}, motionIs{}, outputIs{}, exposureIs{};
	if (!Describe(p.GetOr<ID3D11Resource*>("Color", nullptr), color, colorIs) || !Describe(p.GetOr<ID3D11Resource*>("Depth", nullptr), depth, depthIs) ||
		!Describe(p.GetOr<ID3D11Resource*>("MotionVectors", nullptr), motion, motionIs) || !Describe(p.GetOr<ID3D11Resource*>("Output", nullptr), output, outputIs))
		return Refuse("a texture is missing in the call");
	if (!context || context->GetType() != D3D11_DEVICE_CONTEXT_IMMEDIATE)
		return Refuse("the call isn't on the immediate context");
	const bool exposed = Describe(p.GetOr<ID3D11Resource*>("ExposureTexture", nullptr), exposure, exposureIs) && exposureIs.Width == 1u && exposureIs.Height == 1u;
	const Call c = ReadCall(p);
	if (const char* const wrong = Wrong(f, c, motionIs.Width, motionIs.Height))
		return Refuse(wrong);
	if (c.left + c.width > colorIs.Width || c.top + c.height > colorIs.Height || depthIs.Width < c.width || depthIs.Height < c.height || outputIs.Width != f.width ||
		outputIs.Height != f.height)
		return Refuse("a texture is smaller than the picture");
	if (!f.color.Fit(b, c.width, c.height, Plain(colorIs.Format), false) || !f.depth.Fit(b, c.width, c.height, DXGI_FORMAT_R32_FLOAT, true) ||
		!f.motion.Fit(b, c.width, c.height, DXGI_FORMAT_R16G16_FLOAT, true) || !f.output.Fit(b, f.width, f.height, Plain(outputIs.Format), true) ||
		(exposed && !f.exposure.Fit(b, 1u, 1u, Plain(exposureIs.Format), false)))
		return Refuse("a texture for Direct3D 11 and 12 couldn't be made");

	ComPtr<ID3D11ShaderResourceView> reads[2];
	ComPtr<ID3D11UnorderedAccessView> writes[2];
	D3D11_SHADER_RESOURCE_VIEW_DESC v{};
	v.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
	v.Texture2D.MipLevels = 1u;
	v.Format = Read(depthIs.Format);
	HRESULT hr = b.device11->CreateShaderResourceView(depth.Get(), &v, &reads[0]);
	v.Format = Read(motionIs.Format);
	if (SUCCEEDED(hr)) hr = b.device11->CreateShaderResourceView(motion.Get(), &v, &reads[1]);
	if (SUCCEEDED(hr)) hr = b.device11->CreateUnorderedAccessView(f.depth.eleven.Get(), nullptr, &writes[0]);
	if (SUCCEEDED(hr)) hr = b.device11->CreateUnorderedAccessView(f.motion.eleven.Get(), nullptr, &writes[1]);
	const uint32_t turn = static_cast<uint32_t>(b.count % kTurns);
	if (FAILED(hr))
		return Refuse("the depth or the motion vectors can't be read");
	OptiUpscale u = Ask(f, c, nullptr, exposed);
	u.output = f.output.Given(f.width, f.height);
	const bool in11 = In11(b, f, u, exposed);
	if (!in11 && (!WaitFor(b.fence.Get(), b.used[turn], 2000u) || FAILED(b.allocators[turn]->Reset()) || FAILED(b.list->Reset(b.allocators[turn].Get(), nullptr))))
		return Refuse("the graphics card didn't get through with the last pictures");

	// The game's textures into those of both. Nothing of the game's is bound while that is done
	ComPtr<ID3DDeviceContextState> games;
	b.context->SwapDeviceContextState(b.state.Get(), &games);
	const uint32_t size[4] = { c.width, c.height, 0u, 0u };
	b.context->UpdateSubresource(b.constants.Get(), 0u, nullptr, size, 0u, 0u);
	ID3D11ShaderResourceView* const in[2] = { reads[0].Get(), reads[1].Get() };
	ID3D11UnorderedAccessView* const out[2] = { writes[0].Get(), writes[1].Get() };
	ID3D11UnorderedAccessView* const nothing[2]{};
	ID3D11ShaderResourceView* const none[2]{};
	b.context->CSSetShader(b.take.Get(), nullptr, 0u);
	b.context->CSSetConstantBuffers(0u, 1u, b.constants.GetAddressOf());
	b.context->CSSetShaderResources(0u, 2u, in);
	b.context->CSSetUnorderedAccessViews(0u, 2u, out, nullptr);
	b.context->Dispatch((c.width + 7u) / 8u, (c.height + 7u) / 8u, 1u);
	b.context->CSSetUnorderedAccessViews(0u, 2u, nothing, nullptr);
	b.context->CSSetShaderResources(0u, 2u, none);
	const D3D11_BOX box{ c.left, c.top, 0u, c.left + c.width, c.top + c.height, 1u };
	b.context->CopySubresourceRegion(f.color.eleven.Get(), 0u, 0u, 0u, 0u, color.Get(), 0u, &box);
	if (exposed)
		b.context->CopySubresourceRegion(f.exposure.eleven.Get(), 0u, 0u, 0u, 0u, exposure.Get(), 0u, nullptr);
	bool made11 = false;
	if (in11)
	{
		if (Milliseconds() - f.at > 500.0)
			u.flags |= OptiUpscale_Reset; // a menu or a loading screen was in between
		std::string why;
		made11 = f.eleven->Run(u, { f.color.eleven.Get(), f.depth.eleven.Get(), f.motion.eleven.Get(), exposed ? f.exposure.eleven.Get() : nullptr, f.output.eleven.Get() }, why);
		char text[160];
		std::snprintf(text, sizeof(text), "%s, called by UnityUpscalerBridge: %ux%u to %ux%u", f.eleven->Name(), c.width, c.height, f.width, f.height);
		gState.says = made11 ? std::string(text) : why;
		if (made11)
			b.context->CopySubresourceRegion(output.Get(), 0u, 0u, 0u, 0u, f.output.eleven.Get(), 0u, nullptr);
		else
		{
			FrontLog("Unity bridge: %s", why.c_str());
			f.eleven.reset(); // the next picture goes through Direct3D 12
		}
	}
	b.context->SwapDeviceContextState(games.Get(), nullptr);

	f.at = Milliseconds();
	if (Largest(f))
	{
		SceneCalled(f.depth.eleven.Get(), f.motion.eleven.Get(), c.width, c.height, c.scale, c.jitter, c.reset, (f.flags & kInvertedDepth) != 0);
		KeepHudless(p, false);
	}

	if (in11)
	{
		f.calls += made11;
		return made11 ? NGX_SUCCESS : NGX_FAIL;
	}
	u.commandList = b.list.Get();
	u.color = f.color.Given(c.width, c.height);
	u.depth = f.depth.Given(c.width, c.height);
	u.motion = f.motion.Given(c.width, c.height);
	if (exposed)
		u.exposure = f.exposure.Given(1u, 1u);
	const bool ok = Upscaled(f, u, c);
	if (FAILED(b.list->Close()) || !ok)
		return NGX_FAIL;
	hr = b.context->Signal(b.fence11.Get(), b.value + 1u);
	b.context->Flush();
	if (SUCCEEDED(hr)) hr = b.queue->Wait(b.fence.Get(), b.value + 1u);
	if (FAILED(hr))
		return Refuse("the two devices can't wait for each other");
	ID3D12CommandList* lists[] = { b.list.Get() };
	b.queue->ExecuteCommandLists(1u, lists);
	b.value += 2u;
	b.queue->Signal(b.fence.Get(), b.value);
	b.used[turn] = b.value;
	++b.count;
	b.context->Wait(b.fence11.Get(), b.value);
	b.context->CopySubresourceRegion(output.Get(), 0u, 0u, 0u, 0u, f.output.eleven.Get(), 0u, nullptr);
	++f.calls;
	return NGX_SUCCESS;
}

// ---- The calls --------------------------------------------------------------------------------------------------------------------------

template <class Do>
NGXResult Guarded(Do&& what) noexcept
{
	try
	{
		std::scoped_lock lock(gMutex);
		return what();
	}
	catch (...)
	{
		return NGX_FAIL_PLATFORM_ERROR; // out of memory
	}
}

NGXResult Start(ID3D11Device* eleven, ID3D12Device* twelve) noexcept
{
	return Guarded([&] {
		AskSettings();
		gState.features.clear();
		gState.beside.reset();
		gState.device = twelve;
		if (eleven)
		{
			auto beside = std::make_unique<Beside>();
			if (!beside->Open(eleven))
				return NGX_FAIL_PLATFORM_ERROR;
			gState.beside = std::move(beside);
		}
		else if (!twelve)
			return NGX_FAIL_INVALID_PARAMETER;
		gCalls.store(true, std::memory_order_release);
		FrontLog("Unity bridge: UnityUpscalerBridge calls DLSS in a Direct3D %d game, and gets %s", eleven ? 11 : 12, NameOf(gState.sr));
		return NGX_SUCCESS;
	});
}

NGXResult Allocate(NGXParameter** out) noexcept
{
	if (!out)
		return NGX_FAIL_INVALID_PARAMETER;
	*out = new (std::nothrow) NgxParameters;
	return *out ? NGX_SUCCESS : NGX_FAIL_PLATFORM_ERROR;
}

NGXResult Create(uint32_t feature, NGXParameter* p, NGXHandle** out) noexcept
{
	return Guarded([&] {
		ID3D12Device* const device = gState.beside ? gState.beside->device.Get() : gState.device.Get();
		if (!device)
			return NGX_FAIL_NOT_INITIALIZED;
		if (feature != kSuperSampling)
			return NGX_FAIL_FEATURE_NOT_SUPPORTED;
		if (!p || !out)
			return NGX_FAIL_INVALID_PARAMETER;
		auto f = std::make_unique<Feature>();
		f->handle.Id = AllocateSharedNGXHandleId();
		f->flags = p->GetOr("DLSS.Feature.Create.Flags", 0);
		f->width = p->GetOr("OutWidth", 0u);
		f->height = p->GetOr("OutHeight", 0u);
		if (f->width == 0u || f->height == 0u)
			return NGX_FAIL_INVALID_PARAMETER;
		AskSettings();
		f->upscaler.Open(device, Front::Get().Folder() + L"XeMFG-SR\\", gState.sr, gState.preset, gState.sharpness, gState.extras);
		*out = &f->handle;
		FrontLog("Unity bridge: a camera, %ux%u to %ux%u, flags 0x%x", p->GetOr("Width", 0u), p->GetOr("Height", 0u), f->width, f->height, static_cast<unsigned>(f->flags));
		gState.features.emplace(*out, std::move(f));
		return NGX_SUCCESS;
	});
}

NGXResult Release(const NGXHandle* handle) noexcept
{
	return Guarded([&] {
		const auto it = gState.features.find(handle);
		if (it == gState.features.end())
			return NGX_FAIL_INVALID_PARAMETER;
		if (gState.beside)
			gState.beside->Finish(); // with Direct3D 12 the bridge waits itself
		gState.features.erase(it);
		return NGX_SUCCESS;
	});
}

template <class Do>
NGXResult Evaluate(const NGXHandle* handle, const NGXParameter* p, Do&& what) noexcept
{
	return Guarded([&] {
		const auto it = gState.features.find(handle);
		if (it == gState.features.end() || !p)
			return NGX_FAIL_INVALID_PARAMETER;
		AskSettings();
		return what(*it->second);
	});
}

// ---- Its way here -----------------------------------------------------------------------------------------------------------------------

using LoadLibraryFn = HMODULE(WINAPI*)(LPCWSTR);
LoadLibraryFn gLoadLibrary = nullptr;

HMODULE Self() noexcept
{
	HMODULE self = nullptr;
	GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, reinterpret_cast<LPCWSTR>(&Self), &self); // counted, as LoadLibrary would
	return self;
}

// The game itself may have DLSS of its own, and that stays as it is
bool FromBridge(const void* caller) noexcept
{
	static constexpr wchar_t kName[] = L"UnityUpscalerBridge";
	HMODULE dll = nullptr;
	if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, static_cast<LPCWSTR>(caller), &dll))
		return false;
	wchar_t text[MAX_PATH]{};
	const DWORD n = GetModuleFileNameW(dll, text, MAX_PATH);
	const wchar_t* const slash = n != 0u && n < MAX_PATH ? std::wcsrchr(text, L'\\') : nullptr;
	if (slash && _wcsnicmp(slash + 1, kName, std::size(kName) - 1u) == 0)
		return true;
	return optiscaler_host::ReadVersionString(dll, L"ProductName", text, std::size(text)) && _wcsicmp(text, kName) == 0;
}

HMODULE WINAPI HookLoadLibrary(LPCWSTR name)
{
	if (name && (_wcsicmp(name, L"_nvngx.dll") == 0 || _wcsicmp(name, L"nvngx.dll") == 0) && FromBridge(_ReturnAddress()))
	{
		static std::atomic<int> said{ -1 };
		const bool wanted = WantedSr() != Sr::Off;
		if (said.exchange(wanted) != static_cast<int>(wanted))
			FrontLog("Unity bridge: UnityUpscalerBridge looks for DLSS and %s", wanted ? "finds it here" : "doesn't find it here, SuperResolution is 0");
		if (wanted)
			return Self();
	}
	return gLoadLibrary(name);
}
} // namespace

void StartUnityBridge() noexcept
{
	// The one that kernel32's goes on to, so the caller is still the last one on the stack
	const auto load = Export<LoadLibraryFn>(GetModuleHandleW(L"kernelbase.dll"), "LoadLibraryW");
	HookFunction(reinterpret_cast<void*>(load), &HookLoadLibrary, gLoadLibrary, "LoadLibraryW");
}

bool UnityBridgeThere() noexcept { return gCalls.load(std::memory_order_acquire) || GetModuleHandleW(L"UnityUpscalerBridge.asi") != nullptr; }

bool UnityBridgeSays(std::string& text) noexcept
{
	if (!UnityBridgeThere() || (!gCalls.load(std::memory_order_acquire) && WantedSr() == Sr::Off))
		return false;
	text = "Super resolution: UnityUpscalerBridge hasn't called for it yet. Its log says why";
	Guarded([&] {
		if (gState.says.empty())
			return NGX_SUCCESS;
		text = gState.says;
		return NGX_SUCCESS;
	});
	return true;
}

Hudless TakeHudless() noexcept
{
	std::scoped_lock lock(gHudlessMutex);
	return std::exchange(gHudless, Hudless{});
}

} // namespace xemfg_standalone

// ---- The exports, with the names and the arguments of NVIDIA's ---------------------------------------------------------------------------

using namespace xemfg_standalone;

#define XEMFG_NGX extern "C" __declspec(dllexport) NGXResult

XEMFG_NGX NVSDK_NGX_D3D11_Init_Ext(unsigned long long, const wchar_t*, ID3D11Device* device, uint32_t, const void*)
{
	return device ? Start(device, nullptr) : NGX_FAIL_INVALID_PARAMETER;
}
XEMFG_NGX NVSDK_NGX_D3D12_Init_Ext(unsigned long long, const wchar_t*, ID3D12Device* device, uint32_t, const void*) { return Start(nullptr, device); }
XEMFG_NGX NVSDK_NGX_D3D11_AllocateParameters(NGXParameter** out) { return Allocate(out); }
XEMFG_NGX NVSDK_NGX_D3D12_AllocateParameters(NGXParameter** out) { return Allocate(out); }
XEMFG_NGX NVSDK_NGX_D3D11_CreateFeature(ID3D11DeviceContext*, uint32_t feature, NGXParameter* p, NGXHandle** out) { return Create(feature, p, out); }
XEMFG_NGX NVSDK_NGX_D3D12_CreateFeature(ID3D12GraphicsCommandList*, uint32_t feature, NGXParameter* p, NGXHandle** out) { return Create(feature, p, out); }
XEMFG_NGX NVSDK_NGX_D3D11_EvaluateFeature(ID3D11DeviceContext* context, const NGXHandle* handle, const NGXParameter* p, void*)
{
	return Evaluate(handle, p, [&](Feature& f) { return gState.beside ? Evaluate11(context, f, *p) : NGX_FAIL_NOT_INITIALIZED; });
}
XEMFG_NGX NVSDK_NGX_D3D12_EvaluateFeature(ID3D12GraphicsCommandList* list, const NGXHandle* handle, const NGXParameter* p, void*)
{
	return Evaluate(handle, p, [&](Feature& f) { return Evaluate12(list, f, *p); });
}
XEMFG_NGX NVSDK_NGX_D3D11_ReleaseFeature(NGXHandle* handle) { return Release(handle); }
XEMFG_NGX NVSDK_NGX_D3D12_ReleaseFeature(NGXHandle* handle) { return Release(handle); }
